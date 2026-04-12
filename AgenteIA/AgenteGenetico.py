# AgenteGenetico.py
#
# Agente que usa un Algoritmo Genético para evolucionar los PESOS
# de una función de evaluación heurística para Othello.
#
# Hereda de AgenteJugador y sobreescribe:
#   - funcion_evaluacion  → usa el cromosoma (pesos) del individuo actual
#   - programa            → elige el mejor movimiento con podaAlphaBeta_eval
#
# El GA vive en la clase AlgoritmoGenetico, que entrena una población de
# AgenteGenetico enfrentándolos entre sí y evoluciona sus pesos.
#
# Estructura del cromosoma (16 genes, valores float en [-1, 1]):
#   [0]  peso diferencia de piezas (endgame)
#   [1]  peso diferencia de piezas (opening/midgame)
#   [2]  peso movilidad
#   [3]  peso esquinas capturadas
#   [4]  peso casillas adyacentes a esquinas (penalización)
#   [5]  peso bordes no peligrosos
#   [6]  peso estabilidad (fichas no volteables)
#   [7]  peso paridad (quién tiene el último movimiento)
#   [8-15] pesos posicionales por zona del tablero (cuadrantes)

import random
import copy
import numpy as np
from collections import namedtuple

from AgenteIA.AgenteJugador import AgenteJugador, ElEstado

# ---------------------------------------------------------------------------
# Constantes del tablero
# ---------------------------------------------------------------------------
BOARD_SIZE = 8
DIRECTIONS = [(-1,-1),(-1,0),(-1,1),(0,-1),(0,1),(1,-1),(1,0),(1,1)]

CORNERS      = [(0,0),(0,7),(7,0),(7,7)]
ADJ_CORNERS  = [(0,1),(1,0),(1,1),   # adyacentes a (0,0)
                (0,6),(1,6),(1,7),   # adyacentes a (0,7)
                (6,0),(6,1),(7,1),   # adyacentes a (7,0)
                (6,6),(6,7),(7,6)]   # adyacentes a (7,7)

# Zonas para los genes 8-15 (cuadrantes de 2×2 en cada esquina del tablero)
ZONE_MASKS = [
    [(r, c) for r in range(2) for c in range(2)],           # zona 0: esquina TL interior
    [(r, c) for r in range(2) for c in range(6, 8)],        # zona 1: esquina TR interior
    [(r, c) for r in range(6, 8) for c in range(2)],        # zona 2: esquina BL interior
    [(r, c) for r in range(6, 8) for c in range(6, 8)],     # zona 3: esquina BR interior
    [(r, c) for r in range(2, 4) for c in range(2, 4)],     # zona 4: centro TL
    [(r, c) for r in range(2, 4) for c in range(4, 6)],     # zona 5: centro TR
    [(r, c) for r in range(4, 6) for c in range(2, 4)],     # zona 6: centro BL
    [(r, c) for r in range(4, 6) for c in range(4, 6)],     # zona 7: centro BR
]

NUM_GENES = 16


# ---------------------------------------------------------------------------
# Utilidades de tablero (sin depender del servidor)
# ---------------------------------------------------------------------------

def _es_valido(board, player, row, col):
    if board[row, col] != 0:
        return False
    opp = 3 - player
    for dr, dc in DIRECTIONS:
        r, c = row + dr, col + dc
        found = False
        while 0 <= r < BOARD_SIZE and 0 <= c < BOARD_SIZE and board[r, c] == opp:
            found = True
            r += dr; c += dc
        if found and 0 <= r < BOARD_SIZE and 0 <= c < BOARD_SIZE and board[r, c] == player:
            return True
    return False


def get_movidas(board, player):
    return [(r, c) for r in range(BOARD_SIZE)
                   for c in range(BOARD_SIZE)
                   if _es_valido(board, player, r, c)]


def aplicar_movida(board, player, row, col):
    nb = board.copy()
    nb[row, col] = player
    opp = 3 - player
    for dr, dc in DIRECTIONS:
        r, c = row + dr, col + dc
        flip = []
        while 0 <= r < BOARD_SIZE and 0 <= c < BOARD_SIZE and nb[r, c] == opp:
            flip.append((r, c)); r += dr; c += dc
        if flip and 0 <= r < BOARD_SIZE and 0 <= c < BOARD_SIZE and nb[r, c] == player:
            for fr, fc in flip:
                nb[fr, fc] = player
    return nb


def contar_estables(board, player):
    """
    Cuenta fichas que nunca podrán ser volteadas:
    una ficha es estable si en las 4 ejes (H, V, D1, D2)
    cada extremo del eje está ocupado (borde o ficha propia/estable).
    Aproximación rápida: solo contamos esquinas y bordes completos.
    """
    estables = 0
    # Esquinas propias
    for r, c in CORNERS:
        if board[r, c] == player:
            estables += 1
    # Bordes completos horizontales
    for r in [0, 7]:
        fila = [board[r, c] for c in range(BOARD_SIZE)]
        if all(x == player for x in fila):
            estables += BOARD_SIZE
    # Bordes completos verticales
    for c in [0, 7]:
        col_ = [board[r, c] for r in range(BOARD_SIZE)]
        if all(x == player for x in col_):
            estables += BOARD_SIZE
    return estables


# ---------------------------------------------------------------------------
# Cromosoma
# ---------------------------------------------------------------------------

def cromosoma_aleatorio():
    """Genera un vector de NUM_GENES valores en [-1, 1]."""
    return [random.uniform(-1, 1) for _ in range(NUM_GENES)]


def cromosoma_base():
    """
    Cromosoma heurístico 'experto' como punto de partida.
    Los pesos están normalizados a [-1, 1].
    """
    return [
        0.8,   # [0]  diferencia piezas endgame
        0.1,   # [1]  diferencia piezas opening
        0.4,   # [2]  movilidad
        1.0,   # [3]  esquinas
       -0.8,   # [4]  adyacentes a esquinas (penalizar)
        0.3,   # [5]  bordes
        0.5,   # [6]  estabilidad
        0.2,   # [7]  paridad
        # zonas posicionales (esquinas interiores valen mucho, centro poco)
        0.9,   # [8]  zona 0 TL
        0.9,   # [9]  zona 1 TR
        0.9,   # [10] zona 2 BL
        0.9,   # [11] zona 3 BR
        0.05,  # [12] zona 4 centro TL
        0.05,  # [13] zona 5 centro TR
        0.05,  # [14] zona 6 centro BL
        0.05,  # [15] zona 7 centro BR
    ]


# ---------------------------------------------------------------------------
# AgenteGenetico
# ---------------------------------------------------------------------------

class AgenteGenetico(AgenteJugador):
    """
    Agente que evalúa posiciones usando una función heurística
    cuyos pesos están definidos por un cromosoma (lista de NUM_GENES floats).

    En cada generación el AlgoritmoGenetico:
      1. Evalúa el fitness de cada individuo jugando partidas.
      2. Selecciona padres por ruleta.
      3. Genera hijos por crossover en k puntos.
      4. Aplica mutación gaussiana.
      5. Elitismo: los dos mejores pasan directamente.
    """

    def __init__(self, cromosoma=None, altura=3, color=1):
        super().__init__(altura=altura)
        self.cromosoma = cromosoma if cromosoma else cromosoma_base()
        self.color = color          # 1=Negro, 2=Blanco
        self.fitness_score = 0.0

    # ------------------------------------------------------------------
    # Métodos requeridos por AgenteJugador
    # ------------------------------------------------------------------

    def jugadas(self, estado):
        return list(estado.movidas)

    def testTerminal(self, estado):
        return not estado.movidas

    def getResultado(self, estado, movida):
        """Aplica `movida` y devuelve el nuevo ElEstado para el oponente."""
        nuevo_tablero = aplicar_movida(estado.tablero, estado.jugador, movida[0], movida[1])
        sig_jugador   = 3 - estado.jugador
        sig_movidas   = get_movidas(nuevo_tablero, sig_jugador)

        # Si el siguiente jugador no tiene movidas, pasa turno
        if not sig_movidas:
            sig_jugador = estado.jugador
            sig_movidas = get_movidas(nuevo_tablero, sig_jugador)

        utilidad = self.get_utilidad(
            ElEstado(sig_jugador, 0, nuevo_tablero, sig_movidas), self.color
        )
        return ElEstado(sig_jugador, utilidad, nuevo_tablero, sig_movidas)

    def get_utilidad(self, estado, jugador):
        mis_piezas  = int(np.sum(estado.tablero == jugador))
        opp_piezas  = int(np.sum(estado.tablero == (3 - jugador)))
        return mis_piezas - opp_piezas

    def funcion_evaluacion(self, estado):
        """
        Función de evaluación ponderada por el cromosoma del individuo.
        Combina 8 características estratégicas del tablero.
        """
        board   = estado.tablero
        jugador = self.color
        opp     = 3 - jugador
        w       = self.cromosoma

        total_piezas = int(np.sum(board != 0))
        endgame      = total_piezas >= 48  # últimas 16 casillas

        # --- Característica 0/1: diferencia de piezas ---
        mis_p  = int(np.sum(board == jugador))
        opp_p  = int(np.sum(board == opp))
        total  = mis_p + opp_p
        if total > 0:
            piece_diff = (mis_p - opp_p) / total  # normalizado [-1,1]
        else:
            piece_diff = 0.0
        peso_piezas = w[0] if endgame else w[1]
        f_piezas    = peso_piezas * piece_diff

        # --- Característica 2: movilidad ---
        mis_mov  = len(get_movidas(board, jugador))
        opp_mov  = len(get_movidas(board, opp))
        if mis_mov + opp_mov > 0:
            movilidad = (mis_mov - opp_mov) / (mis_mov + opp_mov)
        else:
            movilidad = 0.0
        f_movilidad = w[2] * movilidad

        # --- Característica 3: esquinas ---
        mis_esq  = sum(1 for r, c in CORNERS if board[r, c] == jugador)
        opp_esq  = sum(1 for r, c in CORNERS if board[r, c] == opp)
        if mis_esq + opp_esq > 0:
            esquinas = (mis_esq - opp_esq) / (mis_esq + opp_esq)
        else:
            esquinas = 0.0
        f_esquinas = w[3] * esquinas

        # --- Característica 4: adyacentes a esquinas ---
        mis_adj  = sum(1 for r, c in ADJ_CORNERS if board[r, c] == jugador)
        opp_adj  = sum(1 for r, c in ADJ_CORNERS if board[r, c] == opp)
        if mis_adj + opp_adj > 0:
            adj = (mis_adj - opp_adj) / (mis_adj + opp_adj)
        else:
            adj = 0.0
        f_adj = w[4] * adj  # w[4] suele ser negativo → penaliza ocupar adj

        # --- Característica 5: bordes (excluye esquinas y adyacentes) ---
        bordes = ([(0, c) for c in range(2, 6)] +
                  [(7, c) for c in range(2, 6)] +
                  [(r, 0) for r in range(2, 6)] +
                  [(r, 7) for r in range(2, 6)])
        mis_b  = sum(1 for r, c in bordes if board[r, c] == jugador)
        opp_b  = sum(1 for r, c in bordes if board[r, c] == opp)
        if mis_b + opp_b > 0:
            borde_score = (mis_b - opp_b) / (mis_b + opp_b)
        else:
            borde_score = 0.0
        f_bordes = w[5] * borde_score

        # --- Característica 6: estabilidad ---
        mis_est  = contar_estables(board, jugador)
        opp_est  = contar_estables(board, opp)
        if mis_est + opp_est > 0:
            estabilidad = (mis_est - opp_est) / (mis_est + opp_est)
        else:
            estabilidad = 0.0
        f_estabilidad = w[6] * estabilidad

        # --- Característica 7: paridad (quién hace el último movimiento) ---
        vacias   = int(np.sum(board == 0))
        paridad  = 1.0 if vacias % 2 == (1 if jugador == 1 else 0) else -1.0
        f_paridad = w[7] * paridad

        # --- Características 8-15: zonas posicionales ---
        f_zonas = 0.0
        for idx, zona in enumerate(ZONE_MASKS):
            mis_z  = sum(1 for r, c in zona if board[r, c] == jugador)
            opp_z  = sum(1 for r, c in zona if board[r, c] == opp)
            if mis_z + opp_z > 0:
                f_zonas += w[8 + idx] * (mis_z - opp_z) / (mis_z + opp_z)

        return (f_piezas + f_movilidad + f_esquinas + f_adj +
                f_bordes + f_estabilidad + f_paridad + f_zonas)

    def programa(self):
        """
        Sobreescribe AgenteJugador.programa:
        elige la mejor movida usando podaAlphaBeta_eval con funcion_evaluacion.
        """
        if not self.estado or not self.estado.movidas:
            self.set_acciones(None)
            return
        mejor = self.podaAlphaBeta_eval(self.estado)
        self.set_acciones(mejor)

    def clonar(self):
        return AgenteGenetico(
            cromosoma=copy.deepcopy(self.cromosoma),
            altura=self.altura,
            color=self.color
        )


# ---------------------------------------------------------------------------
# AlgoritmoGenetico
# ---------------------------------------------------------------------------

class AlgoritmoGenetico:
    """
    Evoluciona una población de cromosomas para AgenteGenetico.

    Parámetros
    ----------
    tam_poblacion   : número de individuos (par, recomendado >= 10)
    generaciones    : número de generaciones a evolucionar
    tasa_mutacion   : probabilidad de mutar cada gen (0.0 – 1.0)
    sigma_mutacion  : desviación estándar de la mutación gaussiana
    k_puntos        : número de puntos de corte en el crossover
    altura_busqueda : profundidad de podaAlphaBeta en cada agente
    elitismo        : nº de mejores individuos que pasan sin cambios
    partidas_eval   : partidas que juega cada individuo para medir fitness
    verbose         : si True imprime progreso en cada generación
    """

    def __init__(self,
                 tam_poblacion=20,
                 generaciones=30,
                 tasa_mutacion=0.15,
                 sigma_mutacion=0.2,
                 k_puntos=2,
                 altura_busqueda=3,
                 elitismo=2,
                 partidas_eval=4,
                 verbose=True):

        self.tam_poblacion  = tam_poblacion
        self.generaciones   = generaciones
        self.tasa_mutacion  = tasa_mutacion
        self.sigma_mutacion = sigma_mutacion
        self.k_puntos       = k_puntos
        self.altura         = altura_busqueda
        self.elitismo       = elitismo
        self.partidas_eval  = partidas_eval
        self.verbose        = verbose

        self.poblacion      = []   # lista de cromosomas (listas de NUM_GENES floats)
        self.historial      = []   # fitness máximo por generación

    # ------------------------------------------------------------------
    # Inicialización
    # ------------------------------------------------------------------

    def _inicializar_poblacion(self):
        """
        Mezcla entre individuos base (conocimiento experto) y aleatorios
        para diversidad inicial controlada.
        """
        self.poblacion = []
        # La mitad son variaciones del cromosoma experto
        for _ in range(self.tam_poblacion // 2):
            base = cromosoma_base()
            ruido = [random.gauss(0, 0.15) for _ in range(NUM_GENES)]
            cromo = [max(-1.0, min(1.0, base[i] + ruido[i])) for i in range(NUM_GENES)]
            self.poblacion.append(cromo)
        # La otra mitad es aleatoria
        for _ in range(self.tam_poblacion - len(self.poblacion)):
            self.poblacion.append(cromosoma_aleatorio())

    # ------------------------------------------------------------------
    # Simulación de partida
    # ------------------------------------------------------------------

    def _jugar_partida(self, agente1, agente2):
        """
        Simula una partida completa entre agente1 (Negro=1) y agente2 (Blanco=2).
        Devuelve (score_negro, score_blanco).
        """
        tablero   = np.zeros((BOARD_SIZE, BOARD_SIZE), dtype=int)
        mid       = BOARD_SIZE // 2
        tablero[mid-1, mid-1] = 2
        tablero[mid,   mid  ] = 2
        tablero[mid-1, mid  ] = 1
        tablero[mid,   mid-1] = 1

        jugador_actual = 1  # Negro empieza
        pases_consecutivos = 0

        while True:
            movidas = get_movidas(tablero, jugador_actual)

            if not movidas:
                pases_consecutivos += 1
                if pases_consecutivos >= 2:
                    break   # ambos sin movidas → fin
                jugador_actual = 3 - jugador_actual
                continue

            pases_consecutivos = 0
            agente = agente1 if jugador_actual == 1 else agente2

            # Preparar estado y dejar que el agente decida
            sig_jug    = 3 - jugador_actual
            sig_movidas = get_movidas(tablero, sig_jug) or []
            estado = ElEstado(
                jugador     = jugador_actual,
                get_utilidad= 0,
                tablero     = tablero,
                movidas     = movidas
            )
            agente.estado = estado
            agente.programa()
            movida = agente.get_acciones()

            if movida is None or movida not in movidas:
                movida = random.choice(movidas)  # fallback

            tablero = aplicar_movida(tablero, jugador_actual, movida[0], movida[1])
            jugador_actual = 3 - jugador_actual

        negro  = int(np.sum(tablero == 1))
        blanco = int(np.sum(tablero == 2))
        return negro, blanco

    # ------------------------------------------------------------------
    # Fitness
    # ------------------------------------------------------------------

    def _calcular_fitness(self, cromosoma):
        """
        Función fitness multi-objetivo:
          +3  por cada victoria
          +1  por cada empate
           0  por cada derrota
          +diferencia normalizada de piezas (bonus continuo)

        El agente se evalúa contra:
          a) Un oponente con cromosoma_base (heurística experta)
          b) Un oponente aleatorio
        jugando como Negro y como Blanco para eliminar sesgo de color.
        """
        agente = AgenteGenetico(cromosoma=cromosoma, altura=self.altura)
        rival_experto  = AgenteGenetico(cromosoma=cromosoma_base(), altura=self.altura)
        rival_aleatorio = AgenteGenetico(cromosoma=cromosoma_aleatorio(), altura=1)

        puntos = 0.0
        partidas = 0

        for rival in [rival_experto, rival_aleatorio]:
            for _ in range(self.partidas_eval // 2):
                # Juega como Negro
                agente.color = 1; rival.color = 2
                n, b = self._jugar_partida(agente, rival)
                puntos += self._puntuar(n, b, 1)
                partidas += 1

                # Juega como Blanco
                agente.color = 2; rival.color = 1
                n, b = self._jugar_partida(rival, agente)
                puntos += self._puntuar(b, n, 2)  # agente es blanco
                partidas += 1

        return puntos / max(partidas, 1)

    def _puntuar(self, mis_fichas, opp_fichas, color):
        """Devuelve puntuación normalizada para una partida."""
        total = mis_fichas + opp_fichas
        diff  = (mis_fichas - opp_fichas) / max(total, 1)  # [-1, 1]
        if mis_fichas > opp_fichas:
            return 3.0 + diff          # victoria + bonus diferencia
        elif mis_fichas == opp_fichas:
            return 1.0                 # empate
        else:
            return max(0.0, 1.0 + diff)  # derrota (parcial si fue cercana)

    # ------------------------------------------------------------------
    # Selección por ruleta
    # ------------------------------------------------------------------

    def _seleccion_ruleta(self, fitnesses):
        """
        Selección proporcional al fitness (ruleta).
        Desplaza los valores si hay negativos para que todos sean ≥ 0.
        Devuelve el índice del individuo seleccionado.
        """
        min_fit = min(fitnesses)
        ajustados = [f - min_fit + 1e-6 for f in fitnesses]
        total = sum(ajustados)
        punto = random.uniform(0, total)
        acumulado = 0.0
        for idx, val in enumerate(ajustados):
            acumulado += val
            if acumulado >= punto:
                return idx
        return len(fitnesses) - 1

    # ------------------------------------------------------------------
    # Crossover en k puntos
    # ------------------------------------------------------------------

    def _crossover(self, padre1, padre2):
        """
        Crossover en k puntos.
        Genera DOS hijos intercalando segmentos de ambos padres.
        """
        puntos = sorted(random.sample(range(1, NUM_GENES), self.k_puntos))
        hijo1, hijo2 = [], []
        swap = False
        prev = 0
        for punto in puntos + [NUM_GENES]:
            seg1 = padre1[prev:punto]
            seg2 = padre2[prev:punto]
            if swap:
                hijo1.extend(seg2); hijo2.extend(seg1)
            else:
                hijo1.extend(seg1); hijo2.extend(seg2)
            swap = not swap
            prev = punto
        return hijo1, hijo2

    # ------------------------------------------------------------------
    # Mutación gaussiana
    # ------------------------------------------------------------------

    def _mutar(self, cromosoma, generacion, total_generaciones):
        sigma = self.sigma_mutacion * (1 - generacion / total_generaciones)
        sigma = max(sigma, 0.02)  # mínimo para no estancarse
        return [
            max(-1.0, min(1.0, gen + random.gauss(0, sigma)))
            if random.random() < self.tasa_mutacion else gen
            for gen in cromosoma
        ]

    # ------------------------------------------------------------------
    # Bucle principal del GA
    # ------------------------------------------------------------------

    def evolucionar(self):
        """
        Ejecuta el GA completo y devuelve el mejor cromosoma encontrado.
        """
        self._inicializar_poblacion()

        mejor_cromosoma  = None
        mejor_fitness_global = -float('inf')

        for gen in range(self.generaciones):
            # --- Evaluación ---
            fitnesses = [self._calcular_fitness(c) for c in self.poblacion]

            # --- Estadísticas ---
            max_fit  = max(fitnesses)
            mean_fit = sum(fitnesses) / len(fitnesses)
            self.historial.append(max_fit)

            idx_mejor = fitnesses.index(max_fit)
            if max_fit > mejor_fitness_global:
                mejor_fitness_global = max_fit
                mejor_cromosoma = copy.deepcopy(self.poblacion[idx_mejor])

            if self.verbose:
                print(f"  Gen {gen+1:3d}/{self.generaciones} | "
                      f"fitness máx={max_fit:.3f}  media={mean_fit:.3f}")

            if gen == self.generaciones - 1:
                break  # última generación: no hace falta crear nueva

            # --- Elitismo: conservar los `elitismo` mejores ---
            elite_idx = sorted(range(len(fitnesses)),
                               key=lambda i: fitnesses[i], reverse=True)[:self.elitismo]
            nueva_poblacion = [copy.deepcopy(self.poblacion[i]) for i in elite_idx]

            # --- Rellenar el resto con hijos ---
            while len(nueva_poblacion) < self.tam_poblacion:
                p1 = self.poblacion[self._seleccion_ruleta(fitnesses)]
                p2 = self.poblacion[self._seleccion_ruleta(fitnesses)]
                hijo1, hijo2 = self._crossover(p1, p2)
                nueva_poblacion.append(self._mutar(hijo1, generacion=gen, total_generaciones=self.generaciones))
                if len(nueva_poblacion) < self.tam_poblacion:
                    nueva_poblacion.append(self._mutar(hijo2, generacion=gen, total_generaciones=self.generaciones))

            self.poblacion = nueva_poblacion

        if self.verbose:
            print(f"\n✅ Evolución completa. Mejor fitness: {mejor_fitness_global:.3f}")
            print(f"   Mejor cromosoma: {[round(g,4) for g in mejor_cromosoma]}")

        return mejor_cromosoma

    def mejor_agente(self, altura=3):
        """
        Ejecuta la evolución y devuelve un AgenteGenetico listo para jugar
        con el mejor cromosoma encontrado.
        """
        mejor = self.evolucionar()
        agente = AgenteGenetico(cromosoma=mejor, altura=altura)
        return agente


# ---------------------------------------------------------------------------
# Demo / punto de entrada
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("=== Algoritmo Genético para Othello ===\n")

    ga = AlgoritmoGenetico(
        tam_poblacion  = 20,
        generaciones   = 15,
        tasa_mutacion  = 0.15,
        sigma_mutacion = 0.2,
        k_puntos       = 2,
        altura_busqueda= 3,
        elitismo       = 2,
        partidas_eval  = 4,
        verbose        = True
    )

    mejor_cromosoma = ga.evolucionar()

    print("\n--- Verificación: el mejor agente vs heurística base ---")
    agente_ga   = AgenteGenetico(cromosoma=mejor_cromosoma, altura=3, color=1)
    agente_base = AgenteGenetico(cromosoma=cromosoma_base(), altura=3, color=2)

    n, b = ga._jugar_partida(agente_ga, agente_base)
    print(f"Resultado → Negro (GA): {n}  |  Blanco (Base): {b}")
    if n > b:
        print("🏆 El agente GA ganó.")
    elif n == b:
        print("🤝 Empate.")
    else:
        print("❌ El agente base ganó.")
