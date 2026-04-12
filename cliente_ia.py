# cliente_ia.py
# Cliente IA para Othello.
# Soporta dos motores de decisión:
#   1. Minimax + Poda Alpha-Beta  (AgenteJugadorOthello)
#   2. Algoritmo Genético         (AgenteGenetico / AlgoritmoGenetico)
#
# USO DIRECTO:
#   python cliente_ia.py              → menú interactivo
#   python cliente_ia.py <host> <puerto> <método> [opciones]
#     método 1 (minimax):   python cliente_ia.py localhost 5555 1 --depth 4
#     método 2 (genético):  python cliente_ia.py localhost 5555 2 --generaciones 20 --poblacion 16

import sys
import time
import numpy as np

from cliente_base import ClienteBase
from AgenteIA.AgenteJugadorOthello import AgenteJugadorOthello
from AgenteIA.AgenteGenetico import (AgenteGenetico, AlgoritmoGenetico,
                             cromosoma_base, get_movidas, aplicar_movida,
                             ElEstado)

METODO_MINIMAX  = 1
METODO_GENETICO = 2


# =========================================================
#  CLASE PRINCIPAL
# =========================================================

class ClienteIA(ClienteBase):
    """
    Cliente que juega automáticamente.
    El motor de decisión se elige en el constructor mediante `metodo`:
      METODO_MINIMAX  (1) → AgenteJugadorOthello  (Minimax + Alpha-Beta)
      METODO_GENETICO (2) → AgenteGenetico entrenado con AlgoritmoGenetico
    """

    def __init__(self, host='localhost', port=5555,
                 metodo=METODO_MINIMAX,
                 depth=4,
                 cromosoma=None):
        super().__init__(host, port)
        self.metodo = metodo

        if metodo == METODO_MINIMAX:
            self.motor = AgenteJugadorOthello(depth=depth)
            self._desc = f"Minimax α-β (profundidad={depth})"

        elif metodo == METODO_GENETICO:
            # Si ya tenemos un cromosoma entrenado lo usamos,
            # si no usamos el cromosoma base experto directamente.
            cromo = cromosoma if cromosoma is not None else cromosoma_base()
            self.motor = AgenteGenetico(cromosoma=cromo, altura=depth)
            self._desc = f"Algoritmo Genético (altura={depth})"

        else:
            raise ValueError(f"Método desconocido: {metodo}. Use 1=Minimax o 2=Genético.")

        self.on_message_received = self._on_message

    # ------------------------------------------------------------------
    # Callbacks de red
    # ------------------------------------------------------------------

    def _on_message(self, message):
        msg_type = message.get('type')
        if msg_type in ('game_start', 'game_update'):
            self._try_play()

    def _try_play(self):
        """Calcula y envía el mejor movimiento cuando es nuestro turno."""
        if not self.game_state:
            return
        if self.game_state.get('game_over'):
            return
        if self.game_state.get('current_player') != self.player_color:
            return

        board = np.array(self.game_state['board'], dtype=int)

        print(f"🤖 [{self._desc}] pensando… (color={'Negro' if self.player_color == 1 else 'Blanco'})")
        t0   = time.time()
        move = self._decidir(board)
        elapsed = time.time() - t0

        if move:
            print(f"   ↳ elige {move} en {elapsed:.2f}s")
            self.send_move(move[0], move[1])
        else:
            print("   ↳ sin movimientos disponibles.")

    def _decidir(self, board):
        """Delega la decisión al motor correspondiente."""
        if self.metodo == METODO_MINIMAX:
            return self.motor.select_best_move(board, self.player_color)

        elif self.metodo == METODO_GENETICO:
            # Sincronizar el color del agente con el asignado por el servidor
            self.motor.color = self.player_color
            movidas = get_movidas(board, self.player_color)
            if not movidas:
                return None
            # Construir ElEstado y dejar que el agente decida
            estado = ElEstado(
                jugador      = self.player_color,
                get_utilidad = 0,
                tablero      = board,
                movidas      = movidas
            )
            self.motor.estado = estado
            self.motor.programa()
            return self.motor.get_acciones()

    # ------------------------------------------------------------------
    # Bucle principal
    # ------------------------------------------------------------------

    def run(self):
        if not self.connect():
            print("❌ No se pudo conectar al servidor.")
            return

        color_str = 'Negro' if self.player_color == 1 else 'Blanco'
        print(f"✅ Conectado | Jugador: {color_str} | Motor: {self._desc}")
        try:
            while self.connected:
                time.sleep(0.1)
        except KeyboardInterrupt:
            pass
        finally:
            self.disconnect("fin de partida")


# =========================================================
#  MENÚ INTERACTIVO
# =========================================================

def _pedir_int(prompt, minimo, maximo, defecto):
    """Lee un entero del usuario con valor por defecto."""
    while True:
        raw = input(f"{prompt} [{defecto}]: ").strip()
        if raw == "":
            return defecto
        if raw.isdigit() and minimo <= int(raw) <= maximo:
            return int(raw)
        print(f"   ⚠  Ingresa un número entre {minimo} y {maximo}.")


def menu_interactivo():
    print("\n" + "═" * 50)
    print("   🎮  CLIENTE IA — Othello")
    print("═" * 50)

    # Conexión
    host = input("🌐 Host del servidor [localhost]: ").strip() or "localhost"
    port = _pedir_int("🔌 Puerto", 1024, 65535, 5555)

    print("\n┌─────────────────────────────────┐")
    print("│  Método de decisión             │")
    print("│  1 → Minimax + Alpha-Beta       │")
    print("│  2 → Algoritmo Genético         │")
    print("└─────────────────────────────────┘")
    metodo = _pedir_int("   Elige método", 1, 2, 1)

    cromosoma = None

    if metodo == METODO_MINIMAX:
        depth = _pedir_int("🔍 Profundidad de búsqueda (1-8)", 1, 8, 4)
        ia = ClienteIA(host, port, metodo=METODO_MINIMAX, depth=depth)

    else:  # METODO_GENETICO
        print("\n┌─────────────────────────────────────────┐")
        print("│  Configuración del Algoritmo Genético   │")
        print("└─────────────────────────────────────────┘")
        entrenar = input("   ¿Entrenar nueva población? (s/n) [n]: ").strip().lower()

        if entrenar == 's':
            tam_pob  = _pedir_int("   Tamaño de población (4-50)", 4, 50, 20)
            generac  = _pedir_int("   Número de generaciones (1-100)", 1, 100, 15)
            partidas = _pedir_int("   Partidas por evaluación (2-10)", 2, 10, 4)
            depth    = _pedir_int("   Profundidad del agente (1-5)", 1, 5, 3)

            print(f"\n🧬 Iniciando entrenamiento genético…")
            print(f"   Población={tam_pob} | Generaciones={generac} | "
                  f"Partidas/eval={partidas} | Profundidad={depth}\n")

            ga = AlgoritmoGenetico(
                tam_poblacion  = tam_pob,
                generaciones   = generac,
                tasa_mutacion  = 0.15,
                sigma_mutacion = 0.2,
                k_puntos       = 2,
                altura_busqueda= depth,
                elitismo       = 2,
                partidas_eval  = partidas,
                verbose        = True
            )
            cromosoma = ga.evolucionar()
            print("\n✅ Entrenamiento finalizado.")

        else:
            print("   ℹ  Usando cromosoma heurístico base (sin entrenamiento).")
            depth    = _pedir_int("   Profundidad del agente (1-5)", 1, 5, 3)
            cromosoma = None  # ClienteIA usará cromosoma_base()

        ia = ClienteIA(host, port, metodo=METODO_GENETICO,
                       depth=depth, cromosoma=cromosoma)

    print()
    ia.run()


# =========================================================
#  PUNTO DE ENTRADA
# =========================================================

if __name__ == "__main__":
    # ── Modo con argumentos ──────────────────────────────
    # python cliente_ia.py <host> <puerto> <método> [--depth N]
    #                                                [--generaciones N]
    #                                                [--poblacion N]
    if len(sys.argv) >= 4:
        host   = sys.argv[1]
        port   = int(sys.argv[2])
        metodo = int(sys.argv[3])

        # Parseo manual de flags opcionales
        args = sys.argv[4:]
        depth       = 4
        generaciones = 15
        poblacion   = 20

        for i, arg in enumerate(args):
            if arg == "--depth"        and i + 1 < len(args): depth        = int(args[i+1])
            if arg == "--generaciones" and i + 1 < len(args): generaciones = int(args[i+1])
            if arg == "--poblacion"    and i + 1 < len(args): poblacion    = int(args[i+1])

        cromosoma = None
        if metodo == METODO_GENETICO:
            print(f"🧬 Entrenando GA (gen={generaciones}, pop={poblacion})…")
            ga = AlgoritmoGenetico(
                tam_poblacion  = poblacion,
                generaciones   = generaciones,
                altura_busqueda= depth,
                verbose        = True
            )
            cromosoma = ga.evolucionar()

        ia = ClienteIA(host, port, metodo=metodo, depth=depth, cromosoma=cromosoma)
        ia.run()

    # ── Modo interactivo (sin argumentos) ────────────────
    else:
        menu_interactivo()
