# AgenteJugadorOthello.py
# Contiene toda la lógica del juego Othello:
#   - Movimientos válidos y aplicación de jugadas
#   - Heurística combinada (piezas, movilidad, esquinas, posición)
#   - Minimax con poda Alpha-Beta y caché

import time
import numpy as np

from AgenteIA.AgenteJugador import AgenteJugador

# =========================================================
#  CONSTANTES
# =========================================================
BOARD_SIZE = 8
DIRECTIONS = [(-1, -1), (-1, 0), (-1, 1),
              (0,  -1),           (0,  1),
              (1,  -1), (1,  0), (1,  1)]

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


# =========================================================
#  LÓGICA DEL TABLERO
# =========================================================

def _is_valid_move(board, player, row, col):
    """Devuelve True si (row, col) es un movimiento legal para `player`."""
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

def compute_heuristic(board, color):
    """
    Heurística combinada con cuatro factores ponderados:
      1. Diferencia de piezas  (peso bajo al inicio, alto al final)
      2. Movilidad             (diferencia en nº de movimientos disponibles)
      3. Esquinas capturadas
      4. Valor posicional ponderado por POSITION_WEIGHTS
    """
    opponent    = 3 - color
    my_tiles    = int(np.sum(board == color))
    opp_tiles   = int(np.sum(board == opponent))
    total_tiles = my_tiles + opp_tiles

    # 1. Diferencia de piezas
    piece_diff   = my_tiles - opp_tiles
    piece_weight = 5 if total_tiles < 48 else 20

    # 2. Movilidad
    my_moves  = len(get_valid_moves(board, color))
    opp_moves = len(get_valid_moves(board, opponent))
    if my_moves + opp_moves > 0:
        mobility = 100 * (my_moves - opp_moves) / (my_moves + opp_moves)
    else:
        mobility = 0

    # 3. Esquinas
    my_corners  = sum(1 for r, c in CORNERS if board[r, c] == color)
    opp_corners = sum(1 for r, c in CORNERS if board[r, c] == opponent)
    if my_corners + opp_corners > 0:
        corner_score = 100 * (my_corners - opp_corners) / (my_corners + opp_corners)
    else:
        corner_score = 0

    # 4. Valor posicional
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

class _TiempoAgotado(Exception):
    """
    Se lanza desde dentro de _alphabeta cuando se supera el límite
    de tiempo. Permite abortar la búsqueda en cualquier nivel de
    recursión sin usar señales ni hilos adicionales.
    """
    pass

# =========================================================
#  MINIMAX CON PODA ALPHA-BETA + CACHÉ
# =========================================================

class AgenteJugadorOthello(AgenteJugador):
    """
    Agente que decide el mejor movimiento en Othello
    usando Minimax con poda Alpha-Beta y caché por búsqueda.
    """

    def __init__(self, depth=4, tiempo_limite=1.5):
        self.depth         = depth        # profundidad fija para select_best_move
        self.tiempo_limite = tiempo_limite # segundos para IDS
        self._cache        = {}
        self._deadline     = None         # tiempo límite absoluto (perf_counter)

    # ----------------------------------------------------------
    #  Utilidades internas
    # ----------------------------------------------------------

    def _board_key(self, board):
        return board.tobytes()

    def _ordenar_movidas(self, board, color, moves):
        """
        Move ordering: ordena las jugadas por su valor heurístico
        inmediato (shallow evaluation) de mayor a menor.
        Mejora la poda α-β porque los mejores movimientos se exploran
        primero, lo que permite cortar más ramas.
        Coste: una evaluación heurística por movimiento (O(moves)).
        """
        def score_rapido(m):
            nb = apply_move(board, color, m[0], m[1])
            return compute_heuristic(nb, color)
        return sorted(moves, key=score_rapido, reverse=True)

    # ----------------------------------------------------------
    #  Núcleo alpha-beta (compartido por ambos métodos)
    # ----------------------------------------------------------

    def _alphabeta(self, board, color, maximizing_player,
                   alpha, beta, depth, root_color):
        """
        Alpha-beta con:
          - caché de transposición
          - comprobación de deadline (lanza _TiempoAgotado si se supera)
          - move ordering en cada nodo interno
        """
        # ── Comprobar tiempo antes de cada nodo ──────────────
        if self._deadline is not None:
            if time.perf_counter() >= self._deadline:
                raise _TiempoAgotado()

        # ── Consultar caché ───────────────────────────────────
        key = (self._board_key(board), color, maximizing_player, depth)
        if key in self._cache:
            return self._cache[key]

        current_moves = get_valid_moves(board, color)

        # ── Caso base ─────────────────────────────────────────
        if depth == 0 or not current_moves:
            if not current_moves:
                opp_moves = get_valid_moves(board, 3 - color)
                if not opp_moves:
                    val = compute_utility(board, root_color)
                else:
                    val = self._alphabeta(board, 3 - color,
                                         not maximizing_player,
                                         alpha, beta, depth - 1, root_color)
            else:
                val = compute_heuristic(board, root_color)
            self._cache[key] = val
            return val

        # ── Move ordering ─────────────────────────────────────
        current_moves = self._ordenar_movidas(board, color, current_moves)

        # ── Recursión ─────────────────────────────────────────
        if maximizing_player:
            val = -float('inf')
            for r, c in current_moves:
                new_board = apply_move(board, color, r, c)
                val = max(val, self._alphabeta(new_board, 3 - color,
                                               False, alpha, beta,
                                               depth - 1, root_color))
                alpha = max(alpha, val)
                if beta <= alpha:
                    break
        else:
            val = float('inf')
            for r, c in current_moves:
                new_board = apply_move(board, color, r, c)
                val = min(val, self._alphabeta(new_board, 3 - color,
                                               True, alpha, beta,
                                               depth - 1, root_color))
                beta = min(beta, val)
                if beta <= alpha:
                    break

        self._cache[key] = val
        return val

    # ----------------------------------------------------------
    #  Búsqueda a profundidad fija (interfaz original)
    # ----------------------------------------------------------

    def select_best_move(self, board, color):
        """
        Minimax α-β a profundidad fija self.depth.
        Compatible con el código existente (cliente_ia, experimento, etc.)
        """
        self._cache.clear()
        self._deadline = None  # sin límite de tiempo

        moves = get_valid_moves(board, color)
        if not moves:
            return None

        moves      = self._ordenar_movidas(board, color, moves)
        best_move  = moves[0]
        best_score = -float('inf')
        alpha      = -float('inf')
        beta       =  float('inf')

        for r, c in moves:
            new_board = apply_move(board, color, r, c)
            score = self._alphabeta(new_board, 3 - color,
                                    False, alpha, beta,
                                    self.depth - 1, color)
            if score > best_score:
                best_score = score
                best_move  = (r, c)
            alpha = max(alpha, best_score)

        return best_move

    # ----------------------------------------------------------
    #  Búsqueda Iterativa en Profundidad (IDS) con tiempo límite
    # ----------------------------------------------------------

    def select_best_move_ids(self, board, color, tiempo_limite=None):
        """
        IDS: itera desde profundidad 1 hasta MAX_DEPTH, usando el
        tiempo disponible para llegar tan profundo como sea posible.

        Garantías:
          - Siempre devuelve un movimiento válido (el de d=1 como mínimo).
          - Nunca supera `tiempo_limite` segundos en total.
          - El move ordering usa los resultados de d-1 para ordenar d,
            lo que mejora la poda α-β progresivamente.

        Parámetros
        ----------
        tiempo_limite : float, segundos totales disponibles.
                        Si es None usa self.tiempo_limite.
        """
        MAX_DEPTH = 12   # techo para no iterar infinito en tableros simples
        limite    = tiempo_limite if tiempo_limite is not None else self.tiempo_limite
        inicio    = time.perf_counter()

        moves = get_valid_moves(board, color)
        if not moves:
            return None

        # Resultado seguro: movimiento de profundidad 1
        # (se sobreescribirá con búsquedas más profundas)
        mejor_movimiento  = moves[0]
        mejor_score       = -float('inf')
        profundidad_alcanzada = 0

        # Orden inicial: heurística superficial
        moves_ordenados = self._ordenar_movidas(board, color, moves)

        for d in range(1, MAX_DEPTH + 1):

            # ── Verificar si queda tiempo antes de empezar d ──
            tiempo_usado = time.perf_counter() - inicio
            if tiempo_usado >= limite:
                break

            # Asignar deadline para esta iteración.
            # Damos el tiempo restante completo: si se agota a mitad,
            # _TiempoAgotado abortará y conservamos el mejor de d-1.
            self._deadline = inicio + limite
            self._cache.clear()

            candidato_movimiento = moves_ordenados[0]  # fallback si se interrumpe
            candidato_score      = -float('inf')
            alpha                = -float('inf')
            beta                 =  float('inf')
            busqueda_completa    = True

            try:
                for r, c in moves_ordenados:
                    new_board = apply_move(board, color, r, c)
                    score = self._alphabeta(new_board, 3 - color,
                                            False, alpha, beta,
                                            d - 1, color)
                    if score > candidato_score:
                        candidato_score      = score
                        candidato_movimiento = (r, c)
                    alpha = max(alpha, candidato_score)

            except _TiempoAgotado:
                # La búsqueda en profundidad d fue interrumpida.
                # El resultado es PARCIAL → NO actualizar mejor_movimiento.
                busqueda_completa = False
                print(f"  ⏱ IDS: profundidad {d} interrumpida "
                      f"(usados {time.perf_counter()-inicio:.2f}s). "
                      f"Usando resultado de d={profundidad_alcanzada}.")
                break

            # Solo actualizar si la búsqueda se completó
            if busqueda_completa:
                mejor_movimiento       = candidato_movimiento
                mejor_score            = candidato_score
                profundidad_alcanzada  = d

                # Reordenar para la siguiente iteración poniendo el
                # mejor movimiento encontrado al frente (killer move)
                moves_ordenados = sorted(
                    moves_ordenados,
                    key=lambda m: (0 if m == mejor_movimiento else 1)
                )

                print(f"  🔍 IDS d={d}: mejor={mejor_movimiento} "
                      f"score={mejor_score:.1f} "
                      f"({time.perf_counter()-inicio:.2f}s)")

                # Si encontramos victoria segura, no hace falta seguir
                if mejor_score >= 60:
                    break

        self._deadline = None  # limpiar para no afectar llamadas futuras
        print(f"  ✅ IDS: profundidad alcanzada={profundidad_alcanzada}, "
              f"movimiento={mejor_movimiento}")
        return mejor_movimiento
