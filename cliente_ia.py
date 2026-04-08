# cliente_ia.py
# Agente IA para Othello con Minimax + Poda Alpha-Beta y heurística avanzada.
# Se conecta al servidor igual que cliente_humano.py.
#
# USO: python cliente_ia.py [host] [puerto] [profundidad]
# Ejemplo: python cliente_ia.py localhost 5555 4

import sys
import time
import numpy as np

# ---- Importar la base de red ----
from cliente_base import ClienteBase

# =========================================================
#  LÓGICA DEL JUEGO (independiente del servidor)
# =========================================================
BOARD_SIZE = 8
DIRECTIONS = [(-1, -1), (-1, 0), (-1, 1),
              (0,  -1),           (0,  1),
              (1,  -1), (1,  0), (1,  1)]


def _is_valid_move(board, player, row, col):
    """Devuelve True si (row,col) es un movimiento legal para `player`."""
    if board[row, col] != 0:
        return False
    opponent = 3 - player
    for dr, dc in DIRECTIONS:
        r, c = row + dr, col + dc
        found_opponent = False
        while 0 <= r < BOARD_SIZE and 0 <= c < BOARD_SIZE and board[r, c] == opponent:
            found_opponent = True
            r += dr
            c += dc
        if found_opponent and 0 <= r < BOARD_SIZE and 0 <= c < BOARD_SIZE and board[r, c] == player:
            return True
    return False


def get_valid_moves(board, player):
    """Devuelve lista de (row, col) válidos para `player`."""
    return [(r, c)
            for r in range(BOARD_SIZE)
            for c in range(BOARD_SIZE)
            if _is_valid_move(board, player, r, c)]


def apply_move(board, player, row, col):
    """Devuelve un nuevo tablero tras aplicar el movimiento."""
    new_board = board.copy()
    new_board[row, col] = player
    opponent = 3 - player
    for dr, dc in DIRECTIONS:
        r, c = row + dr, col + dc
        to_flip = []
        while 0 <= r < BOARD_SIZE and 0 <= c < BOARD_SIZE and new_board[r, c] == opponent:
            to_flip.append((r, c))
            r += dr
            c += dc
        if to_flip and 0 <= r < BOARD_SIZE and 0 <= c < BOARD_SIZE and new_board[r, c] == player:
            for fr, fc in to_flip:
                new_board[fr, fc] = player
    return new_board


# =========================================================
#  HEURÍSTICA
# =========================================================

# Tabla de pesos posicionales clásica para Othello 8×8
# Esquinas = máximo valor; casillas adyacentes a esquinas = penalización
POSITION_WEIGHTS = np.array([
    [100, -20,  10,   5,   5,  10, -20, 100],
    [-20, -40,  -5,  -5,  -5,  -5, -40, -20],
    [ 10,  -5,   3,   2,   2,   3,  -5,  10],
    [  5,  -5,   2,   1,   1,   2,  -5,   5],
    [  5,  -5,   2,   1,   1,   2,  -5,   5],
    [ 10,  -5,   3,   2,   2,   3,  -5,  10],
    [-20, -40,  -5,  -5,  -5,  -5, -40, -20],
    [100, -20,  10,   5,   5,  10, -20, 100],
], dtype=float)

CORNERS = [(0, 0), (0, 7), (7, 0), (7, 7)]


def compute_heuristic(board, color):
    """
    Heurística combinada con cuatro factores ponderados:
      1. Diferencia de piezas (peso bajo al inicio, alto al final)
      2. Movilidad  — diferencia en nº de movimientos disponibles
      3. Esquinas capturadas
      4. Valor posicional ponderado por POSITION_WEIGHTS
    """
    opponent = 3 - color

    my_tiles      = int(np.sum(board == color))
    opp_tiles     = int(np.sum(board == opponent))
    total_tiles   = my_tiles + opp_tiles

    # --- 1. Diferencia de piezas ---
    # Al principio importa poco; al final (>48 piezas) importa mucho
    piece_diff = my_tiles - opp_tiles
    piece_weight = 5 if total_tiles < 48 else 20

    # --- 2. Movilidad ---
    my_moves  = len(get_valid_moves(board, color))
    opp_moves = len(get_valid_moves(board, opponent))
    if my_moves + opp_moves > 0:
        mobility = 100 * (my_moves - opp_moves) / (my_moves + opp_moves)
    else:
        mobility = 0

    # --- 3. Esquinas ---
    my_corners  = sum(1 for r, c in CORNERS if board[r, c] == color)
    opp_corners = sum(1 for r, c in CORNERS if board[r, c] == opponent)
    if my_corners + opp_corners > 0:
        corner_score = 100 * (my_corners - opp_corners) / (my_corners + opp_corners)
    else:
        corner_score = 0

    # --- 4. Valor posicional ---
    pos_score = float(np.sum(POSITION_WEIGHTS * (board == color)) -
                      np.sum(POSITION_WEIGHTS * (board == opponent)))

    return (piece_weight * piece_diff
            + 5  * mobility
            + 30 * corner_score
            + 1  * pos_score)


def compute_utility(board, color):
    """Utilidad terminal: simple diferencia de piezas."""
    my_tiles  = int(np.sum(board == color))
    opp_tiles = int(np.sum(board == (3 - color)))
    return my_tiles - opp_tiles


# =========================================================
#  MINIMAX CON PODA ALPHA-BETA + CACHÉ
# =========================================================
_cache = {}


def _board_key(board):
    return board.tobytes()


def _alphabeta(board, color, maximizing_player, alpha, beta, depth, root_color):
    """
    Nodo genérico de alpha-beta.
    `maximizing_player` indica si este nivel maximiza (True) o minimiza (False).
    `root_color` es el color del agente raíz (siempre el mismo durante toda la búsqueda).
    """
    key = (_board_key(board), color, maximizing_player, depth)
    if key in _cache:
        return _cache[key]

    current_moves = get_valid_moves(board, color)

    # Estado terminal o límite de profundidad
    if depth == 0 or not current_moves:
        if not current_moves:
            # Comprobar si el oponente tampoco tiene movimientos → juego terminado
            opp_moves = get_valid_moves(board, 3 - color)
            if not opp_moves:
                val = compute_utility(board, root_color)
            else:
                # El jugador actual pasa turno → recursión con turno invertido
                val = _alphabeta(board, 3 - color,
                                 not maximizing_player,
                                 alpha, beta, depth - 1, root_color)
        else:
            val = compute_heuristic(board, root_color)
        _cache[key] = val
        return val

    if maximizing_player:
        val = -float('inf')
        for r, c in current_moves:
            new_board = apply_move(board, color, r, c)
            val = max(val, _alphabeta(new_board, 3 - color,
                                      False, alpha, beta, depth - 1, root_color))
            alpha = max(alpha, val)
            if beta <= alpha:
                break  # poda beta
    else:
        val = float('inf')
        for r, c in current_moves:
            new_board = apply_move(board, color, r, c)
            val = min(val, _alphabeta(new_board, 3 - color,
                                      True, alpha, beta, depth - 1, root_color))
            beta = min(beta, val)
            if beta <= alpha:
                break  # poda alpha

    _cache[key] = val
    return val


def select_best_move(board, color, depth=4):
    """
    Devuelve la mejor jugada (row, col) para `color` usando
    Minimax con poda Alpha-Beta hasta `depth` niveles.
    """
    _cache.clear()   # limpiar caché por partida (opcional; actívalo para más velocidad)

    moves = get_valid_moves(board, color)
    if not moves:
        return None

    best_move  = moves[0]
    best_score = -float('inf')
    alpha      = -float('inf')
    beta       =  float('inf')

    for r, c in moves:
        new_board = apply_move(board, color, r, c)
        score = _alphabeta(new_board, 3 - color,
                           False, alpha, beta, depth - 1, color)
        if score > best_score:
            best_score = score
            best_move  = (r, c)
        alpha = max(alpha, best_score)

    return best_move


# =========================================================
#  CLIENTE IA  (hereda la capa de red de ClienteBase)
# =========================================================

class ClienteIA(ClienteBase):
    """
    Cliente que juega automáticamente usando Minimax + Alpha-Beta.
    Se conecta y actúa exactamente igual que ClienteHumano,
    pero en lugar de esperar clics del usuario, calcula el mejor movimiento.
    """

    def __init__(self, host='localhost', port=5555, depth=4):
        super().__init__(host, port)
        self.depth = depth
        self.on_message_received = self._on_message   # registrar callback

    def _on_message(self, message):
        """Se ejecuta cada vez que llega un mensaje del servidor."""
        msg_type = message.get('type')

        if msg_type in ('game_start', 'game_update'):
            self._try_play()

    def _try_play(self):
        """Si es nuestro turno, calcula y envía el mejor movimiento."""
        if not self.game_state:
            return
        if self.game_state.get('game_over'):
            return
        if self.game_state.get('current_player') != self.player_color:
            return   # no es nuestro turno

        board = np.array(self.game_state['board'], dtype=int)

        print(f"🤖 IA pensando (profundidad={self.depth}, color={self.player_color})…")
        t0 = time.time()
        move = select_best_move(board, self.player_color, self.depth)
        elapsed = time.time() - t0

        if move:
            print(f"🤖 IA elige {move} en {elapsed:.2f}s")
            self.send_move(move[0], move[1])
        else:
            print("🤖 IA no tiene movimientos disponibles.")

    def run(self):
        """Conectar y esperar mensajes (bloqueante)."""
        if not self.connect():
            print("❌ No se pudo conectar al servidor.")
            return

        print(f"🤖 IA conectada | color={self.player_color} | profundidad={self.depth}")
        try:
            while self.connected:
                time.sleep(0.1)   # el hilo receptor maneja todo
        except KeyboardInterrupt:
            pass
        finally:
            self.disconnect("fin de partida")


# =========================================================
#  PUNTO DE ENTRADA
# =========================================================

if __name__ == "__main__":
    host  = sys.argv[1] if len(sys.argv) > 1 else 'localhost'
    port  = int(sys.argv[2]) if len(sys.argv) > 2 else 5555
    depth = int(sys.argv[3]) if len(sys.argv) > 3 else 4

    print(f"Iniciando IA Othello → {host}:{port} | profundidad={depth}")
    ia = ClienteIA(host, port, depth)
    ia.run()
