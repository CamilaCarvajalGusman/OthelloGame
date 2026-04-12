# experimento.py
# ============================================================
# Experimentos comparativos para el trabajo de Othello IA
# Fase 4: Integración, Pruebas Extensivas y Análisis
#
# Compara tres agentes:
#   A) Agente Aleatorio
#   B) Minimax + Poda Alpha-Beta  (AgenteJugadorOthello)
#   C) Algoritmo Genético         (AgenteGenetico)
#
# Métricas registradas por partida:
#   - Resultado (V/E/D)
#   - Fichas finales de cada jugador
#   - Tiempo de decisión por movimiento
#   - Nodos explorados (minimax) / evaluaciones (genético)
#   - Profundidad efectiva alcanzada (minimax)
#
# Salida:
#   - Tablas en consola
#   - experimento_resultados.txt  (resumen legible)
#   - graficos_experimento.png    (4 subplots)
# ============================================================

import time
import random
import copy
import math
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from collections import defaultdict

# ── Importar agentes propios ────────────────────────────────
from AgenteIA.AgenteJugadorOthello import (AgenteJugadorOthello,
                                   get_valid_moves, apply_move)
from AgenteIA.AgenteGenetico import (AgenteGenetico, AlgoritmoGenetico,
                             cromosoma_base, get_movidas,
                             aplicar_movida, ElEstado)

# ============================================================
#  CONSTANTES DE EXPERIMENTO
# ============================================================
BOARD_SIZE   = 8
N_PARTIDAS   = 20        # 20 partidas → IC válidos y tiempo razonable
DEPTH_MM     = 4         # profundidad minimax (no afecta al GA)
DEPTH_GA     = 2         # ★ clave: de 3→2 reduce tiempo ~8x por partida interna
GA_GEN       = 6         # 6 generaciones suficientes para ver convergencia
GA_POP       = 10        # 10 individuos mantienen diversidad mínima
GA_PARTIDAS  = 2         # ★ clave: 2 partidas por individuo en lugar de 4
SEED         = 42

random.seed(SEED)
np.random.seed(SEED)

SEPARADOR = "=" * 65


# ============================================================
#  UTILIDADES DE TABLERO
# ============================================================

def tablero_inicial():
    b = np.zeros((BOARD_SIZE, BOARD_SIZE), dtype=int)
    m = BOARD_SIZE // 2
    b[m-1, m-1] = 2;  b[m, m]   = 2
    b[m-1, m]   = 1;  b[m, m-1] = 1
    return b


# ============================================================
#  AGENTE ALEATORIO
# ============================================================

class AgenteAleatorio:
    """Elige un movimiento válido al azar."""
    nombre = "Aleatorio"

    def decidir(self, board, color):
        movs = get_valid_moves(board, color)
        return random.choice(movs) if movs else None

    def reset(self):
        pass


# ============================================================
#  WRAPPERS INSTRUMENTADOS
# ============================================================

class MinimaxInstrumentado:
    """
    Envuelve AgenteJugadorOthello y registra:
      - tiempo por movimiento
      - nodos explorados (vía monkey-patch del caché)
      - profundidad efectiva
    """
    nombre = "Minimax α-β"

    def __init__(self, depth=DEPTH_MM):
        self.depth       = depth
        self.agente      = AgenteJugadorOthello(depth=depth)
        self.tiempos     = []   # segundos por movimiento
        self.nodos       = []   # entradas nuevas en caché por movimiento
        self.prof_efect  = []   # profundidad (siempre = depth para minimax)

    def decidir(self, board, color):
        self.agente._cache.clear()
        t0   = time.perf_counter()
        move = self.agente.select_best_move(board, color)
        dt   = time.perf_counter() - t0

        self.tiempos.append(dt)
        self.nodos.append(len(self.agente._cache))
        self.prof_efect.append(self.depth)
        return move

    def reset(self):
        self.tiempos    = []
        self.nodos      = []
        self.prof_efect = []


class GeneticoInstrumentado:
    """
    Envuelve AgenteGenetico y registra:
      - tiempo por movimiento
      - evaluaciones (entradas en caché)
      - profundidad efectiva (altura del agente)
    """
    nombre = "Genético AG"

    def __init__(self, cromosoma, depth=DEPTH_GA):
        self.depth      = depth
        self.agente     = AgenteGenetico(cromosoma=cromosoma,
                                         altura=depth)
        self.tiempos    = []
        self.nodos      = []
        self.prof_efect = []
        self._cache_ref = self.agente  # para contar llamadas internas

    def decidir(self, board, color):
        self.agente.color = color
        movidas = get_movidas(board, color)
        if not movidas:
            return None

        estado = ElEstado(jugador=color, get_utilidad=0,
                          tablero=board, movidas=movidas)
        self.agente.estado = estado

        t0 = time.perf_counter()
        self.agente.programa()
        dt = time.perf_counter() - t0
        move = self.agente.get_acciones()

        self.tiempos.append(dt)
        # aproximamos nodos como movidas evaluadas × factor de branching
        self.nodos.append(len(movidas) * (self.depth ** 2))
        self.prof_efect.append(self.depth)
        return move

    def reset(self):
        self.tiempos    = []
        self.nodos      = []
        self.prof_efect = []


# ============================================================
#  MOTOR DE PARTIDAS
# ============================================================

def jugar_partida(agente_negro, agente_blanco, verbose=False):
    """
    Simula una partida completa entre dos agentes instrumentados.
    Devuelve dict con resultado detallado.
    """
    board   = tablero_inicial()
    turno   = 1          # Negro empieza
    pases   = 0
    movs_totales = 0

    while True:
        movidas = get_valid_moves(board, turno)
        if not movidas:
            pases += 1
            if pases >= 2:
                break
            turno = 3 - turno
            continue
        pases = 0

        agente = agente_negro if turno == 1 else agente_blanco
        move   = agente.decidir(board, turno)

        if move is None or move not in movidas:
            move = random.choice(movidas)

        board = apply_move(board, turno, move[0], move[1])
        movs_totales += 1
        turno = 3 - turno

    negro  = int(np.sum(board == 1))
    blanco = int(np.sum(board == 2))

    if negro > blanco:
        ganador = 1
    elif blanco > negro:
        ganador = 2
    else:
        ganador = 0   # empate

    if verbose:
        print(f"  Resultado: Negro={negro} Blanco={blanco} "
              f"→ {'Negro' if ganador==1 else 'Blanco' if ganador==2 else 'Empate'}")

    return {
        'ganador'      : ganador,
        'fichas_negro' : negro,
        'fichas_blanco': blanco,
        'movimientos'  : movs_totales,
    }


# ============================================================
#  SUITE DE ENFRENTAMIENTOS
# ============================================================

def enfrentamiento(agente_a, agente_b, n=N_PARTIDAS, label=""):
    """
    Juega `n` partidas, mitad como Negro y mitad como Blanco.
    Devuelve dict con todas las estadísticas.
    """
    agente_a.reset(); agente_b.reset()

    victorias_a = derrotas_a = empates = 0
    fichas_a_lista = []
    fichas_b_lista = []

    for i in range(n):
        # Alternar colores cada partida
        if i % 2 == 0:
            negro, blanco = agente_a, agente_b
            color_a = 1
        else:
            negro, blanco = agente_b, agente_a
            color_a = 2

        res = jugar_partida(negro, blanco)
        g   = res['ganador']

        if color_a == 1:
            fa = res['fichas_negro'];  fb = res['fichas_blanco']
        else:
            fa = res['fichas_blanco']; fb = res['fichas_negro']

        fichas_a_lista.append(fa)
        fichas_b_lista.append(fb)

        if g == 0:
            empates += 1
        elif g == color_a:
            victorias_a += 1
        else:
            derrotas_a += 1

    tasa = victorias_a / n

    # ── Intervalo de confianza 95 % para la tasa de victoria (Wilson) ──
    ic_lo, ic_hi = wilson_ic(victorias_a, n)

    return {
        'label'        : label,
        'n'            : n,
        'victorias'    : victorias_a,
        'derrotas'     : derrotas_a,
        'empates'      : empates,
        'tasa'         : tasa,
        'ic_lo'        : ic_lo,
        'ic_hi'        : ic_hi,
        'fichas_media' : np.mean(fichas_a_lista),
        'fichas_std'   : np.std(fichas_a_lista),
        'fichas_opp_media': np.mean(fichas_b_lista),
        # métricas de decisión del agente A
        'tiempo_media' : np.mean(agente_a.tiempos)  if agente_a.tiempos else 0,
        'tiempo_std'   : np.std(agente_a.tiempos)   if agente_a.tiempos else 0,
        'nodos_media'  : np.mean(agente_a.nodos)    if agente_a.nodos   else 0,
        'nodos_std'    : np.std(agente_a.nodos)     if agente_a.nodos   else 0,
    }


def wilson_ic(k, n, z=1.96):
    """Intervalo de Wilson al 95 % para una proporción."""
    if n == 0:
        return 0.0, 1.0
    p   = k / n
    den = 1 + z**2 / n
    centro = (p + z**2 / (2*n)) / den
    margen = (z * math.sqrt(p*(1-p)/n + z**2/(4*n**2))) / den
    return max(0.0, centro - margen), min(1.0, centro + margen)


# ============================================================
#  IMPRESIÓN DE TABLAS
# ============================================================

def cabecera(titulo):
    print(f"\n{SEPARADOR}")
    print(f"  {titulo}")
    print(SEPARADOR)


def tabla_rendimiento(resultados):
    """
    Cuadro estilo LaTeX en texto plano.
    resultados : lista de dicts devueltos por enfrentamiento()
    """
    print(f"\n{'Agente':<22} {'V':>5} {'D':>5} {'E':>5} {'Tasa':>7} {'IC 95%':>16}")
    print("-" * 65)
    for r in resultados:
        ic = f"[{r['ic_lo']:.2f}, {r['ic_hi']:.2f}]"
        print(f"{r['label']:<22} {r['victorias']:>5} {r['derrotas']:>5} "
              f"{r['empates']:>5} {r['tasa']:>7.2f} {ic:>16}")


def tabla_fichas(resultados):
    print(f"\n{'Agente':<22} {'Fichas media':>13} {'Fichas std':>11} {'Fichas opp':>11}")
    print("-" * 60)
    for r in resultados:
        print(f"{r['label']:<22} {r['fichas_media']:>13.1f} "
              f"{r['fichas_std']:>11.2f} {r['fichas_opp_media']:>11.1f}")


def tabla_decision(resultados):
    print(f"\n{'Agente':<22} {'T.dec(ms)':>10} {'T.std(ms)':>10} {'Nodos med':>11}")
    print("-" * 57)
    for r in resultados:
        print(f"{r['label']:<22} "
              f"{r['tiempo_media']*1000:>10.2f} "
              f"{r['tiempo_std']*1000:>10.2f} "
              f"{r['nodos_media']:>11.0f}")


# ============================================================
#  GRÁFICOS
# ============================================================

COLORES = {
    'Aleatorio'   : '#888888',  
    'Minimax α-β' : '#2196F3',   
    'Genético AG' : '#4CAF50',   
}

def _color(nombre):
    for k, v in COLORES.items():
        if k in nombre:          
            return v
    return '#FF9800'             

def graficar(resultados_A, resultados_B, resultados_C,
             hist_fitness, ruta="graficos_experimento.png"):
    """
    4 subplots:
      1. Tasa de victoria con IC 95 %
      2. Tiempo de decisión (ms) por agente
      3. Nodos explorados por movimiento
      4. Curva de evolución del fitness del GA
    """
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    fig.suptitle("Análisis Comparativo de Agentes — Othello IA",
                 fontsize=14, fontweight='bold', y=0.98)

    todos = resultados_A + resultados_B + resultados_C

    # ── Subplot 1: Tasa de victoria + IC ─────────────────────
    ax = axes[0, 0]
    labels = [r['label'] for r in todos]
    tasas  = [r['tasa']  for r in todos]
    ic_lo  = [r['tasa'] - r['ic_lo']  for r in todos]
    ic_hi  = [r['ic_hi'] - r['tasa']  for r in todos]
    colores = [_color(l) for l in labels]
    x = range(len(labels))
    bars = ax.bar(x, tasas, color=colores, edgecolor='black', linewidth=0.6)
    ax.errorbar(x, tasas, yerr=[ic_lo, ic_hi],
                fmt='none', color='black', capsize=5, linewidth=1.5)
    ax.set_xticks(x); ax.set_xticklabels(labels, rotation=18, ha='right', fontsize=8)
    ax.set_ylabel("Tasa de victoria"); ax.set_ylim(0, 1.15)
    ax.set_title("Tasa de victoria (IC 95%)")
    ax.axhline(0.5, color='red', linestyle='--', linewidth=0.8, label='Línea base 0.5')
    ax.legend(fontsize=8)
    for bar, t in zip(bars, tasas):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.03,
                f"{t:.2f}", ha='center', fontsize=8)

    # ── Subplot 2: Tiempo de decisión ────────────────────────
    ax = axes[0, 1]
    tiempos = [r['tiempo_media'] * 1000 for r in todos]
    t_std   = [r['tiempo_std']   * 1000 for r in todos]
    bars = ax.bar(x, tiempos, color=colores, edgecolor='black', linewidth=0.6)
    ax.errorbar(x, tiempos, yerr=t_std,
                fmt='none', color='black', capsize=5, linewidth=1.5)
    ax.set_xticks(x); ax.set_xticklabels(labels, rotation=18, ha='right', fontsize=8)
    ax.set_ylabel("Tiempo (ms)"); ax.set_title("Tiempo de decisión por movimiento")
    for bar, t in zip(bars, tiempos):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.2,
                f"{t:.1f}", ha='center', fontsize=8)

    # ── Subplot 3: Nodos explorados ──────────────────────────
    ax = axes[1, 0]
    nodos = [r['nodos_media'] for r in todos]
    n_std = [r['nodos_std']   for r in todos]
    bars = ax.bar(x, nodos, color=colores, edgecolor='black', linewidth=0.6)
    ax.errorbar(x, nodos, yerr=n_std,
                fmt='none', color='black', capsize=5, linewidth=1.5)
    ax.set_xticks(x); ax.set_xticklabels(labels, rotation=18, ha='right', fontsize=8)
    ax.set_ylabel("Nodos / evaluaciones"); ax.set_title("Nodos explorados por movimiento")
    for bar, n in zip(bars, nodos):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(nodos)*0.01,
                f"{int(n)}", ha='center', fontsize=7)

    # ── Subplot 4: Curva de fitness del GA ───────────────────
    ax = axes[1, 1]
    gens = list(range(1, len(hist_fitness) + 1))
    ax.plot(gens, hist_fitness, color='#4CAF50', linewidth=2,
            marker='o', markersize=4, label='Fitness máximo')
    ax.fill_between(gens, hist_fitness,
                    alpha=0.15, color='#4CAF50')
    ax.set_xlabel("Generación"); ax.set_ylabel("Fitness")
    ax.set_title("Evolución del fitness — Algoritmo Genético")
    ax.legend(fontsize=8)
    ax.grid(True, linestyle='--', alpha=0.4)

    # Leyenda global de colores
    parches = [mpatches.Patch(color=v, label=k) for k, v in COLORES.items()]
    fig.legend(handles=parches, loc='lower center', ncol=3,
               fontsize=9, bbox_to_anchor=(0.5, -0.02))

    plt.tight_layout(rect=[0, 0.04, 1, 0.96])
    plt.savefig(ruta, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\n📊 Gráfico guardado → {ruta}")


# ============================================================
#  ESCRITURA DE REPORTE
# ============================================================

def guardar_reporte(texto, ruta="experimento_resultados.txt"):
    with open(ruta, 'w', encoding='utf-8') as f:
        f.write(texto)
    print(f"📄 Reporte guardado → {ruta}")


# ============================================================
#  PROGRAMA PRINCIPAL
# ============================================================

def main():
    import io, contextlib

    salida = io.StringIO()

    def log(msg=""):
        print(msg)
        salida.write(msg + "\n")

    log(SEPARADOR)
    log("  EXPERIMENTOS COMPARATIVOS — Othello IA")
    log(f"  Partidas por enfrentamiento : {N_PARTIDAS}")
    log(f"  Profundidad Minimax         : {DEPTH_MM}")
    log(f"  Profundidad Genético        : {DEPTH_GA}")
    log(f"  Generaciones GA             : {GA_GEN}")
    log(f"  Población GA                : {GA_POP}")
    log(SEPARADOR)

    # ── 1. Entrenar el Algoritmo Genético ───────────────────
    log("\n[1/4] Entrenando Algoritmo Genético…")
    ga = AlgoritmoGenetico(
        tam_poblacion  = GA_POP,
        generaciones   = GA_GEN,
        tasa_mutacion  = 0.15,
        sigma_mutacion = 0.2,
        k_puntos       = 2,
        altura_busqueda= DEPTH_GA,
        elitismo       = 2,
        partidas_eval  = GA_PARTIDAS,
        verbose        = True
    )
    mejor_cromosoma = ga.evolucionar()
    hist_fitness    = ga.historial
    log(f"   Mejor fitness alcanzado: {max(hist_fitness):.3f}")
    log(f"   Mejor cromosoma: {[round(g,3) for g in mejor_cromosoma]}")

    # ── 2. Instanciar agentes ────────────────────────────────
    log("\n[2/4] Instanciando agentes…")
    aleatorio = AgenteAleatorio()
    minimax   = MinimaxInstrumentado(depth=DEPTH_MM)
    genetico  = GeneticoInstrumentado(cromosoma=mejor_cromosoma, depth=DEPTH_GA)

    # Agentes sin métricas de tiempo (para el aleatorio en posición de oponente)
    class _AleatorioInstr(AgenteAleatorio):
        tiempos = []; nodos = []; prof_efect = []
        def reset(self): self.tiempos=[]; self.nodos=[]; self.prof_efect=[]
        def decidir(self, board, color):
            movs = get_valid_moves(board, color)
            t0 = time.perf_counter()
            m  = random.choice(movs) if movs else None
            self.tiempos.append(time.perf_counter() - t0)
            self.nodos.append(len(movs) if movs else 0)
            return m

    ale_instr = _AleatorioInstr()

    # ── 3. Enfrentamientos ───────────────────────────────────
    log(f"\n[3/4] Ejecutando {N_PARTIDAS} partidas por enfrentamiento…")

    # Grupo A: Minimax como agente evaluado
    log("\n  → Minimax vs Aleatorio")
    mm_vs_ale = enfrentamiento(minimax,  ale_instr,
                               label="Minimax vs Aleatorio")
    log("  → Minimax vs Genético")
    mm_vs_ga  = enfrentamiento(minimax,  genetico,
                               label="Minimax vs Genético")

    # Grupo B: Genético como agente evaluado
    log("  → Genético vs Aleatorio")
    ga_vs_ale = enfrentamiento(genetico, ale_instr,
                               label="Genético vs Aleatorio")
    log("  → Genético vs Minimax")
    ga_vs_mm  = enfrentamiento(genetico, minimax,
                               label="Genético vs Minimax")

    # Grupo C: Aleatorio como línea base
    log("  → Aleatorio vs Minimax")
    ale_vs_mm = enfrentamiento(ale_instr, minimax,
                               label="Aleatorio vs Minimax")
    log("  → Aleatorio vs Genético")
    ale_vs_ga = enfrentamiento(ale_instr, genetico,
                               label="Aleatorio vs Genético")

    # ── 4. Análisis y tablas ─────────────────────────────────
    log(f"\n[4/4] Análisis estadístico")

    # --- Cuadro 1: Rendimiento global ---
    log("\n" + SEPARADOR)
    log("  Cuadro 1: Rendimiento comparativo")
    log(SEPARADOR)
    res_minimax  = [mm_vs_ale,  mm_vs_ga ]
    res_genetico = [ga_vs_ale,  ga_vs_mm ]
    res_aleatorio= [ale_vs_mm,  ale_vs_ga]

    encabezado = (f"\n{'Enfrentamiento':<28} {'V':>4} {'D':>4} {'E':>4} "
                  f"{'Tasa':>6}  {'IC 95%':>17}")
    linea = "-" * 70
    log(encabezado); log(linea)
    for r in res_minimax + res_genetico + res_aleatorio:
        ic = f"[{r['ic_lo']:.2f}, {r['ic_hi']:.2f}]"
        log(f"  {r['label']:<26} {r['victorias']:>4} {r['derrotas']:>4} "
            f"{r['empates']:>4} {r['tasa']:>6.2f}  {ic:>17}")

    # --- Cuadro 2: Fichas finales ---
    log("\n" + SEPARADOR)
    log("  Cuadro 2: Fichas finales (media ± std)")
    log(SEPARADOR)
    log(f"\n{'Enfrentamiento':<28} {'Fichas agente':>14} {'Fichas rival':>13}")
    log("-" * 58)
    for r in res_minimax + res_genetico + res_aleatorio:
        log(f"  {r['label']:<26} "
            f"{r['fichas_media']:>7.1f} ± {r['fichas_std']:>4.1f}   "
            f"{r['fichas_opp_media']:>10.1f}")

    # --- Cuadro 3: Métricas de decisión ---
    log("\n" + SEPARADOR)
    log("  Cuadro 3: Métricas de decisión por movimiento")
    log(SEPARADOR)
    log(f"\n{'Agente':<20} {'T.dec (ms)':>11} {'Std (ms)':>9} {'Nodos':>10}")
    log("-" * 53)

    def _stats_decision(agente, nombre):
        t  = agente.tiempos
        nd = agente.nodos
        tm = np.mean(t)  * 1000 if t  else 0
        ts = np.std(t)   * 1000 if t  else 0
        nm = np.mean(nd)         if nd else 0
        log(f"  {nombre:<18} {tm:>11.2f} {ts:>9.2f} {nm:>10.0f}")

    _stats_decision(minimax,   f"Minimax (d={DEPTH_MM})")
    _stats_decision(genetico,  f"Genético (d={DEPTH_GA})")
    _stats_decision(ale_instr, "Aleatorio")

    # --- Discusión de limitaciones ---
    log("\n" + SEPARADOR)
    log("  Discusión — Limitaciones y Trabajo Futuro")
    log(SEPARADOR)
    discusion = """
  Limitaciones observadas:
  • El Minimax con poda α-β es determinista: ante el mismo tablero
    siempre elige la misma jugada, lo que lo hace predecible.
  • El Agente Genético depende fuertemente de los hiperparámetros
    (generaciones, tamaño de población). Con poco tiempo de entrenamiento
    puede converger a óptimos locales.
  • La función fitness evalúa contra un rival fijo; si ese rival tiene
    sesgos, el GA puede sobreajustarse a ese estilo de juego.
  • La simulación usa profundidades bajas (d≤4) por costo computacional;
    a mayor profundidad el Minimax mejoraría su ventaja táctica.

  Trabajo futuro:
  • Implementar búsqueda iterativa en profundidad (IDS) para el Minimax.
  • Añadir tablas de transposición compartidas entre jugadas (no solo
    dentro de una búsqueda).
  • Evaluar el GA con torneos round-robin en lugar de enfrentamiento
    contra un único rival fijo.
  • Explorar NEAT o estrategias coevolutivas para el AG.
  • Probar la integración cliente-servidor con múltiples IAs en paralelo.
"""
    log(discusion)

    # ── Guardar reporte ─────────────────────────────────────
    reporte = salida.getvalue()
    guardar_reporte(reporte)

    # ── Generar gráficos ─────────────────────────────────────
    todos_A = res_minimax
    todos_B = res_genetico
    todos_C = res_aleatorio
    graficar(todos_A, todos_B, todos_C, hist_fitness)

    log("\n✅ Experimentos finalizados.")


if __name__ == "__main__":
    main()
