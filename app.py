import math
import time
import numpy as np
import onnxruntime as ort
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

MODEL_PATH = "/app/maia3-23m.fp16.onnx"

SELF_MAP = {"P": 0, "N": 1, "B": 2, "R": 3, "Q": 4, "K": 5}
OPPO_MAP = {"P": 6, "N": 7, "B": 8, "R": 9, "Q": 10, "K": 11}
KNIGHT_DIRS = [(-2, -1), (-2, 1), (-1, -2), (-1, 2), (1, -2), (1, 2), (2, -1), (2, 1)]
BISHOP_DIRS = [(-1, -1), (-1, 1), (1, -1), (1, 1)]
ROOK_DIRS = [(-1, 0), (1, 0), (0, -1), (0, 1)]
QUEEN_DIRS = BISHOP_DIRS + ROOK_DIRS

app = FastAPI(title="VESPERA Maia-3 Server")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

opts = ort.SessionOptions()
opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
opts.intra_op_num_threads = 2
opts.inter_op_num_threads = 1

session = ort.InferenceSession(MODEL_PATH, sess_options=opts, providers=["CPUExecutionProvider"])


class PredictRequest(BaseModel):
    fen: str
    elo: int = 1900
    lineDensity: int = 3


def clamp_elo(elo: int) -> float:
    return float(max(600, min(2600, int(elo or 1900))))


def idx_to_square(idx: int) -> str:
    return chr(97 + (idx & 7)) + str((idx >> 3) + 1)


def square_to_idx(sq: str) -> int:
    if not sq or sq == "-" or len(sq) < 2:
        return -1
    f = ord(sq[0]) - 97
    r = int(sq[1]) - 1 if sq[1].isdigit() else -1
    if f < 0 or f > 7 or r < 0 or r > 7:
        return -1
    return r * 8 + f


def mirror_index(idx: int) -> int:
    return (7 - (idx >> 3)) * 8 + (idx & 7)


def is_white_char(ch: str) -> bool:
    return bool(ch) and ch == ch.upper()


def parse_board_grid(fen: str):
    grid = [""] * 64
    placement = (fen or "").split(" ")[0]
    rows = placement.split("/")
    for r in range(min(8, len(rows))):
        rank_from_bottom = 7 - r
        file_idx = 0
        for ch in rows[r]:
            if "1" <= ch <= "8":
                file_idx += int(ch)
            else:
                if file_idx < 8:
                    grid[rank_from_bottom * 8 + file_idx] = ch
                file_idx += 1
    return grid


def encode_fen_to_tokens(fen: str):
    tokens = np.zeros((1, 64, 12), dtype=np.float32)
    parts = (fen or "").split(" ")
    placement = parts[0] if len(parts) > 0 else ""
    is_black = (parts[1] if len(parts) > 1 else "w") == "b"

    rows = placement.split("/")
    for r in range(min(8, len(rows))):
        rank_from_bottom = 7 - r
        file_idx = 0
        for ch in rows[r]:
            if "1" <= ch <= "8":
                file_idx += int(ch)
            else:
                white_piece = is_white_char(ch)
                is_self = (not white_piece) if is_black else white_piece
                channel = (SELF_MAP if is_self else OPPO_MAP).get(ch.upper())
                if channel is not None and file_idx < 8:
                    raw_sq = rank_from_bottom * 8 + file_idx
                    sq = mirror_index(raw_sq) if is_black else raw_sq
                    tokens[0, sq, channel] = 1.0
                file_idx += 1
    return tokens, is_black


def is_square_attacked(grid, sq: int, by_white: bool) -> bool:
    r = sq >> 3
    c = sq & 7

    pawn_char = "P" if by_white else "p"
    pawn_row = r - 1 if by_white else r + 1
    if 0 <= pawn_row < 8:
        if c > 0 and grid[pawn_row * 8 + c - 1] == pawn_char:
            return True
        if c < 7 and grid[pawn_row * 8 + c + 1] == pawn_char:
            return True

    knight_char = "N" if by_white else "n"
    for dr, dc in KNIGHT_DIRS:
        nr, nc = r + dr, c + dc
        if 0 <= nr < 8 and 0 <= nc < 8 and grid[nr * 8 + nc] == knight_char:
            return True

    king_char = "K" if by_white else "k"
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            if dr == 0 and dc == 0:
                continue
            kr, kc = r + dr, c + dc
            if 0 <= kr < 8 and 0 <= kc < 8 and grid[kr * 8 + kc] == king_char:
                return True

    bishop_char = "B" if by_white else "b"
    queen_char = "Q" if by_white else "q"
    for dr, dc in BISHOP_DIRS:
        nr, nc = r + dr, c + dc
        while 0 <= nr < 8 and 0 <= nc < 8:
            pc = grid[nr * 8 + nc]
            if pc:
                if pc == bishop_char or pc == queen_char:
                    return True
                break
            nr += dr
            nc += dc

    rook_char = "R" if by_white else "r"
    for dr, dc in ROOK_DIRS:
        nr, nc = r + dr, c + dc
        while 0 <= nr < 8 and 0 <= nc < 8:
            pc = grid[nr * 8 + nc]
            if pc:
                if pc == rook_char or pc == queen_char:
                    return True
                break
            nr += dr
            nc += dc

    return False


def generate_legal_moves(fen: str):
    parts = (fen or "").split(" ")
    is_white = (parts[1] if len(parts) > 1 else "w") == "w"
    castling = parts[2] if len(parts) > 2 else "-"
    ep_idx = square_to_idx(parts[3] if len(parts) > 3 else "-")
    grid = parse_board_grid(fen)

    own_king_char = "K" if is_white else "k"
    try:
        own_king_idx = grid.index(own_king_char)
    except ValueError:
        return []

    pseudo = []

    def add_move(fr, to, promo="", is_ep=False):
        pseudo.append({"from": fr, "to": to, "promo": promo, "is_ep": is_ep})

    for sq in range(64):
        pc = grid[sq]
        if not pc or is_white_char(pc) != is_white:
            continue
        t = pc.lower()
        r = sq >> 3
        c = sq & 7

        if t == "p":
            direction = 1 if is_white else -1
            start_rank = 1 if is_white else 6
            promo_rank = 7 if is_white else 0
            nr = r + direction
            if 0 <= nr < 8:
                fwd = nr * 8 + c
                if not grid[fwd]:
                    if nr == promo_rank:
                        add_move(sq, fwd, "q", False)
                    else:
                        add_move(sq, fwd, "", False)
                        if r == start_rank:
                            dbl = (r + direction * 2) * 8 + c
                            if not grid[dbl]:
                                add_move(sq, dbl, "", False)
                for dc in (-1, 1):
                    nc = c + dc
                    if nc < 0 or nc > 7:
                        continue
                    cap = nr * 8 + nc
                    target = grid[cap]
                    if target and is_white_char(target) != is_white:
                        add_move(sq, cap, "q" if nr == promo_rank else "", False)
                    elif cap == ep_idx:
                        add_move(sq, cap, "", True)
        elif t == "n":
            for dr, dc in KNIGHT_DIRS:
                nr, nc = r + dr, c + dc
                if 0 <= nr < 8 and 0 <= nc < 8:
                    to = nr * 8 + nc
                    if not grid[to] or is_white_char(grid[to]) != is_white:
                        add_move(sq, to)
        elif t in ("b", "r", "q"):
            dirs = BISHOP_DIRS if t == "b" else (ROOK_DIRS if t == "r" else QUEEN_DIRS)
            for dr, dc in dirs:
                nr, nc = r + dr, c + dc
                while 0 <= nr < 8 and 0 <= nc < 8:
                    to = nr * 8 + nc
                    if not grid[to]:
                        add_move(sq, to)
                    else:
                        if is_white_char(grid[to]) != is_white:
                            add_move(sq, to)
                        break
                    nr += dr
                    nc += dc
        elif t == "k":
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    if dr == 0 and dc == 0:
                        continue
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < 8 and 0 <= nc < 8:
                        to = nr * 8 + nc
                        if not grid[to] or is_white_char(grid[to]) != is_white:
                            add_move(sq, to)

    legal = []
    for m in pseudo:
        moved = grid[m["from"]]
        captured = grid[m["to"]]
        ep_cap_idx = (m["to"] - 8 if is_white else m["to"] + 8) if m["is_ep"] else -1
        ep_captured = grid[ep_cap_idx] if ep_cap_idx >= 0 else ""

        grid[m["to"]] = (m["promo"].upper() if is_white else m["promo"]) if m["promo"] else moved
        grid[m["from"]] = ""
        if ep_cap_idx >= 0:
            grid[ep_cap_idx] = ""

        check_king_idx = m["to"] if moved.lower() == "k" else own_king_idx
        safe = not is_square_attacked(grid, check_king_idx, not is_white)

        grid[m["from"]] = moved
        grid[m["to"]] = captured
        if ep_cap_idx >= 0:
            grid[ep_cap_idx] = ep_captured

        if safe:
            legal.append(m)

    if is_white:
        if (
            "K" in castling and grid[4] == "K" and grid[7] == "R"
            and not grid[5] and not grid[6]
            and not is_square_attacked(grid, 4, False)
            and not is_square_attacked(grid, 5, False)
            and not is_square_attacked(grid, 6, False)
        ):
            legal.append({"from": 4, "to": 6, "promo": "", "is_ep": False})
        if (
            "Q" in castling and grid[4] == "K" and grid[0] == "R"
            and not grid[1] and not grid[2] and not grid[3]
            and not is_square_attacked(grid, 4, False)
            and not is_square_attacked(grid, 3, False)
            and not is_square_attacked(grid, 2, False)
        ):
            legal.append({"from": 4, "to": 2, "promo": "", "is_ep": False})
    else:
        if (
            "k" in castling and grid[60] == "k" and grid[63] == "r"
            and not grid[61] and not grid[62]
            and not is_square_attacked(grid, 60, True)
            and not is_square_attacked(grid, 61, True)
            and not is_square_attacked(grid, 62, True)
        ):
            legal.append({"from": 60, "to": 62, "promo": "", "is_ep": False})
        if (
            "q" in castling and grid[60] == "k" and grid[56] == "r"
            and not grid[57] and not grid[58] and not grid[59]
            and not is_square_attacked(grid, 60, True)
            and not is_square_attacked(grid, 59, True)
            and not is_square_attacked(grid, 58, True)
        ):
            legal.append({"from": 60, "to": 58, "promo": "", "is_ep": False})

    return legal


def decode_top_moves(logits_move, fen: str, is_black: bool, max_moves: int):
    legal_moves = generate_legal_moves(fen)
    if not legal_moves:
        return []

    flat = logits_move.reshape(-1)
    scored = []
    for m in legal_moves:
        raw_from = mirror_index(m["from"]) if is_black else m["from"]
        raw_to = mirror_index(m["to"]) if is_black else m["to"]
        idx = raw_from * 64 + raw_to
        if idx < 0 or idx >= flat.shape[0]:
            continue
        logit = float(flat[idx])
        if not math.isfinite(logit):
            continue
        scored.append({"move": idx_to_square(m["from"]) + idx_to_square(m["to"]) + m["promo"], "logit": logit})

    if not scored:
        return []

    scored.sort(key=lambda x: x["logit"], reverse=True)
    max_logit = scored[0]["logit"]
    exp_sum = 0.0
    for s in scored:
        e = math.exp(s["logit"] - max_logit)
        s["exp"] = e
        exp_sum += e

    seen = set()
    picked = []
    for s in scored:
        if len(picked) >= max_moves:
            break
        base = s["move"][:4]
        if base in seen:
            continue
        seen.add(base)
        picked.append({
            "move": s["move"],
            "prob": (s["exp"] / exp_sum) if exp_sum > 0 else 0.0
        })
    return picked


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(req: PredictRequest):
    start = time.perf_counter()
    tokens, is_black = encode_fen_to_tokens(req.fen)
    elo_val = clamp_elo(req.elo)
    max_moves = max(1, min(3, int(req.lineDensity or 3)))

    outputs = session.run(
        ["logits_move"],
        {
            "tokens": tokens,
            "elo_self": np.array([elo_val], dtype=np.float32),
            "elo_oppo": np.array([elo_val], dtype=np.float32),
        },
    )
    moves = decode_top_moves(outputs[0], req.fen, is_black, max_moves)
    latency_ms = max(1, round((time.perf_counter() - start) * 1000))
    return {"moves": moves, "latencyMs": latency_ms}
