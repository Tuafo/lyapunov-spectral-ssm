"""Benchmarks for NC^1 / non-Abelian state tracking & ultra-long length extrapolation (v1 + v2).

v2 Core Benchmarks:
- ``s5_trans_5cyc``: S_5 word problem (120 states) over transpositions U 5-cycles (4 adjacent Coxeter
  transpositions + 2 five-cycles; covers det=-1 transpositions & Cartan-Dieudonne rank-4 5-cycles with
  non-zero Schur character alpha_4 = +0.25), supporting dense (m=1) and sparse supervision (m in {1,2,4,8}),
  plus zero-shot 256x length extrapolation (T_train = 64 -> T_eval = 4,096 & 16,384) and explicit Z_2
  sign-bit parity labels (S_5 / A_5 = Z_2).
- ``s5_coxeter``: S_5 over the 4 adjacent Coxeter transpositions {s_1, s_2, s_3, s_4} for the explicit
  L_train = 4 vs L_train >= 6 Coxeter braid-relator ((s_i s_{i+1})^3 = e) identifiability ablation.

Retained v1 Benchmarks:
- ``ripple_carry``: 8-digit -> 16-digit LSB-first Ripple-Carry Addition (exact match).
- ``dyck2``: Dyck-2 (depth <= 4 -> OOD d=5, d=6) closing-bracket accuracy.
- ``s5`` / ``noisy_s5``: Full 120-symbol S_5 word problem (v1 compatibility).
"""

from __future__ import annotations

import functools
import itertools
import random
from dataclasses import dataclass, field

import numpy as np
import torch

Split = tuple[torch.Tensor, torch.Tensor, torch.Tensor]  # (x [N,T] long, y [N,T] long, mask [N,T] bool)


@dataclass
class Task:
    name: str
    vocab: int
    n_out: int
    metric: str  # "exact" | "close" | "token"
    train: Split
    evals: dict[str, Split] = field(default_factory=dict)


def _full(x, y) -> Split:
    return x, y, torch.ones_like(x, dtype=torch.bool)


# ---------------------------------------------------------------- ripple-carry addition
def gen_addition(n: int, n_digits: int, seed: int, ripple: bool = False) -> Split:
    rng = np.random.default_rng(seed)
    if ripple:  # a = 99..9xx, b = 00..0xxx -> carries propagate across all digits without int64 overflow
        da = np.full((n, n_digits), 9, dtype=np.int64)
        db = np.zeros((n, n_digits), dtype=np.int64)
        k_a, k_b = min(2, n_digits), min(3, n_digits)
        da[:, :k_a] = rng.integers(0, 10, (n, k_a), dtype=np.int64)
        db[:, :k_b] = rng.integers(0, 10, (n, k_b), dtype=np.int64)
        db[:, 0] = rng.integers(1, 10, n, dtype=np.int64)
    else:
        da = rng.integers(0, 10, (n, n_digits), dtype=np.int64)
        db = rng.integers(0, 10, (n, n_digits), dtype=np.int64)
    x = np.concatenate([10 * da + db, np.full((n, 1), 100)], 1)
    y = np.zeros((n, n_digits + 1), dtype=np.int64)
    carry = np.zeros(n, dtype=np.int64)
    for t in range(n_digits):
        s = da[:, t] + db[:, t] + carry
        y[:, t], carry = s % 10, s // 10
    y[:, n_digits] = carry
    return _full(torch.from_numpy(x).long(), torch.from_numpy(y).long())


# ---------------------------------------------------------------- Dyck-2 (kill_test_1 generators)
def gen_dyck2(n: int, T: int, max_depth: int, seed: int, target_depth: int = 0) -> Split:
    """``target_depth > 0`` -> every sequence is guaranteed to reach that (OOD) depth."""
    rng = random.Random(seed + (999 if target_depth else 0))
    X, Y = torch.zeros((n, T), dtype=torch.long), torch.zeros((n, T), dtype=torch.long)
    i, dmax = 0, (target_depth or max_depth)
    p_push, p_pop = (0.35, 0.65) if target_depth else (0.30, 0.62)
    while i < n:
        toks: list[int] = []
        stack: list[int] = []
        hit = not target_depth
        while len(toks) < T + 1:
            rem = T + 1 - len(toks)
            if len(stack) >= rem:
                toks.append(1 if stack.pop() == 0 else 3)
                continue
            r = rng.random()
            if not hit and len(stack) < dmax and rem >= (dmax - len(stack)) + dmax + 1 and r < 0.65:
                op = 0 if rng.random() < 0.5 else 2
                stack.append(op)
                toks.append(op)
                hit = len(stack) >= dmax
            elif not stack:
                if r < 0.55 and rem >= 3:
                    op = 0 if rng.random() < 0.5 else 2
                    stack.append(op)
                    toks.append(op)
                else:
                    toks.append(rng.randint(4, 9))
            elif r < p_push and len(stack) < dmax and rem >= len(stack) + 2:
                op = 0 if rng.random() < 0.5 else 2
                stack.append(op)
                toks.append(op)
                hit = hit or len(stack) >= dmax
            elif r < p_pop:
                toks.append(1 if stack.pop() == 0 else 3)
            else:
                toks.append(rng.randint(4, 9))
        if not hit:
            continue
        s = torch.tensor(toks[: T + 1])
        X[i], Y[i] = s[:-1], s[1:]
        i += 1
    return X, Y, (Y == 1) | (Y == 3)


def gen_dyck_deep_stress(n: int, T: int, seed: int) -> torch.Tensor:
    """T/2 pushes (depth T/2 = 512 at T = 1024) then matching pops -- worst case for stack operators."""
    rng = np.random.default_rng(seed)
    X = torch.zeros((n, T), dtype=torch.long)
    for i in range(n):
        ops = (rng.random(T // 2) < 0.5) * 2
        X[i, : T // 2] = torch.from_numpy(ops)
        X[i, T // 2: T // 2 + len(ops)] = torch.from_numpy(ops[::-1] + 1)
    return X


# ---------------------------------------------------------------- symmetric-group word problems
@functools.lru_cache(maxsize=None)
def perm_table(n: int) -> np.ndarray:
    perms = list(itertools.permutations(range(n)))  # perms[0] = identity
    idx = {p: i for i, p in enumerate(perms)}
    return np.array([[idx[tuple(g[h[k]] for k in range(n))] for h in perms] for g in perms], dtype=np.int64)


@functools.lru_cache(maxsize=None)
def s5_parity_table() -> torch.Tensor:
    """Exact Z_2 sign-bit parity for all 120 elements of S_5 (0 = even in A_5, 1 = odd in S_5 \\ A_5)."""
    perms = list(itertools.permutations(range(5)))
    par = [sum(p[i] > p[j] for i in range(5) for j in range(i + 1, 5)) % 2 for p in perms]
    return torch.tensor(par, dtype=torch.long)


@functools.lru_cache(maxsize=None)
def s5_generators(kind: str = "trans_5cyc") -> np.ndarray:
    """Generator subsets of S_5 mapped to indices in ``perm_table(5)``.

    - ``"trans_5cyc"``: 4 adjacent Coxeter transpositions + 2 five-cycles (6 tokens; covers det=-1
      transpositions and Cartan-Dieudonne rank-4 5-cycles with Schur character alpha_4 = +0.25).
    - ``"coxeter"``: 4 adjacent Coxeter transpositions {s_1, s_2, s_3, s_4} (shortest braid relator
      (s_i s_{i+1})^3 = e has length 6).
    - ``"all_trans_5cyc"``: all 10 transpositions U 24 five-cycles (34 tokens).
    """
    perms = list(itertools.permutations(range(5)))
    idx = {p: i for i, p in enumerate(perms)}
    adj = [idx[tuple(j + 1 if k == j else (j if k == j + 1 else k) for k in range(5))] for j in range(4)]
    if kind == "coxeter":
        return np.array(adj, dtype=np.int64)
    if kind == "trans_5cyc":
        c5 = [idx[(1, 2, 3, 4, 0)], idx[(4, 0, 1, 2, 3)]]
        return np.array(adj + c5, dtype=np.int64)
    if kind == "all_trans_5cyc":
        def ctype(p):
            seen, cs = set(), []
            for i in range(5):
                if i not in seen:
                    c, x = 0, i
                    while x not in seen:
                        seen.add(x)
                        x = p[x]
                        c += 1
                    if c > 1:
                        cs.append(c)
            return tuple(sorted(cs))

        return np.array([i for i, p in enumerate(perms) if ctype(p) in ((2,), (5,))], dtype=np.int64)
    raise ValueError(f"Unknown S_5 generator kind: {kind}")


def gen_s5_v2(n: int, L: int, seed: int | np.random.Generator, kind: str = "trans_5cyc",
              stride: int = 1, skip_prefix: int = 0) -> Split:
    """Generate ``n`` length-``L`` S_5 words over ``s5_generators(kind)`` with supervision stride ``m``."""
    rng = np.random.default_rng(seed) if isinstance(seed, (int, np.integer)) else seed
    gens = s5_generators(kind)
    tab = perm_table(5)
    tok = rng.integers(0, len(gens), (n, L), dtype=np.int64)
    g_tok = gens[tok]
    state = np.zeros(n, dtype=np.int64)
    y = np.zeros((n, L), dtype=np.int64)
    for t in range(L):
        state = tab[g_tok[:, t], state]
        y[:, t] = state
    mask = torch.zeros((n, L), dtype=torch.bool)
    mask[:, stride - 1::stride] = True
    if skip_prefix > 0:
        mask[:, :skip_prefix] = False
    return torch.from_numpy(tok).long(), torch.from_numpy(y).long(), mask


def gen_coxeter_braid_test(n: int, seed: int) -> Split:
    """Diagnostic S_5 sequences embedding explicit 6-step Coxeter braids (s_i s_{i+1})^3 = e."""
    rng = np.random.default_rng(seed)
    gens = s5_generators("coxeter")  # 0..3 -> s1..s4
    tab = perm_table(5)
    L = 24
    tok = rng.integers(0, 4, (n, L), dtype=np.int64)
    # Inject a length-6 braid (s_i, s_{i+1})^3 at t=6..11 and another at t=15..20
    for i in range(n):
        b1 = int(rng.integers(0, 3))
        b2 = int(rng.integers(0, 3))
        tok[i, 6:12] = [b1, b1 + 1, b1, b1 + 1, b1, b1 + 1]
        tok[i, 15:21] = [b2, b2 + 1, b2, b2 + 1, b2, b2 + 1]
    g_tok = gens[tok]
    state = np.zeros(n, dtype=np.int64)
    y = np.zeros((n, L), dtype=np.int64)
    for t in range(L):
        state = tab[g_tok[:, t], state]
        y[:, t] = state
    mask = torch.zeros((n, L), dtype=torch.bool)
    mask[:, 11] = True
    mask[:, 20] = True
    mask[:, 23] = True
    return torch.from_numpy(tok).long(), torch.from_numpy(y).long(), mask


def gen_group_word(n: int, L: int, table: np.ndarray, seed: int, eta: float = 0.0, n_noise: int = 8) -> Split:
    rng = np.random.default_rng(seed)
    G = table.shape[0]
    tok = rng.integers(0, G, (n, L))
    if eta > 0:
        noisy = rng.random((n, L)) < eta
        tok = np.where(noisy, G + rng.integers(0, n_noise, (n, L)), tok)
    state, y = np.zeros(n, dtype=np.int64), np.zeros((n, L), dtype=np.int64)
    for t in range(L):
        act = tok[:, t] < G
        state = np.where(act, table[np.minimum(tok[:, t], G - 1), state], state)
        y[:, t] = state
    return _full(torch.from_numpy(tok).long(), torch.from_numpy(y).long())


TASKS = ("ripple_carry", "dyck2", "s5", "noisy_s5")


def make_task(name: str, seed: int, n_train: int, n_eval: int) -> Task:
    s = 1000 * seed
    if name == "ripple_carry":
        return Task(name, 101, 10, "exact", gen_addition(n_train, 8, s), {
            "id_8digit": gen_addition(n_eval, 8, s + 1), "ripple_8digit": gen_addition(n_eval, 8, s + 2, True),
            "ood_16digit": gen_addition(n_eval, 16, s + 3), "ripple_16digit": gen_addition(n_eval, 16, s + 4, True)})
    if name == "dyck2":
        return Task(name, 10, 10, "close", gen_dyck2(n_train, 36, 4, s), {
            "id_d4": gen_dyck2(n_eval, 36, 4, s + 1), "ood_d5": gen_dyck2(n_eval, 36, 5, s + 2, target_depth=5),
            "ood_d6": gen_dyck2(n_eval, 44, 6, s + 3, target_depth=6)})
    if name in ("s5", "noisy_s5"):
        tab, eta = perm_table(5), (0.10 if name == "noisy_s5" else 0.0)
        lens = (16, 32, 64, 160) if name == "s5" else (16, 64, 160)
        return Task(name, 120 + (8 if eta else 0), 120, "token", gen_group_word(n_train, 16, tab, s, eta),
                    {f"L{L}": gen_group_word(n_eval, L, tab, s + L, eta) for L in lens})
    raise ValueError(name)


def long_inputs(n: int, seed: int) -> dict[str, torch.Tensor]:
    """T = 1024 audit streams (inputs only) for the unclamped state-norm audit."""
    add = gen_addition(n, 1023, seed)[0]
    return {"dyck_long": gen_dyck2(n, 1024, 8, seed)[0], "dyck_deep": gen_dyck_deep_stress(n, 1024, seed),
            "add_long": add, "s5_long": gen_group_word(n, 1024, perm_table(5), seed)[0]}


# ---------------------------------------------------------------- v3 S_6 (720 states, b=5) word problem
@functools.lru_cache(maxsize=None)
def s6_parity_table() -> torch.Tensor:
    """Exact Z_2 sign-bit parity for all 720 elements of S_6 (0 = even in A_6, 1 = odd in S_6 \\ A_6)."""
    perms = list(itertools.permutations(range(6)))
    par = [sum(p[i] > p[j] for i in range(6) for j in range(i + 1, 6)) % 2 for p in perms]
    return torch.tensor(par, dtype=torch.long)


@functools.lru_cache(maxsize=None)
def s6_generators(kind: str = "trans_6cyc") -> np.ndarray:
    """Generator subsets of S_6 mapped to indices in ``perm_table(6)``.

    - ``"trans_6cyc"``: 5 adjacent Coxeter transpositions + 2 six-cycles (7 tokens; 6-cycles have
      Cartan-Dieudonne rank 5 in V_std(5), exceeding DeltaProduct n_h=4).
    - ``"coxeter"``: 5 adjacent Coxeter transpositions {s_1..s_5}.
    """
    perms = list(itertools.permutations(range(6)))
    idx = {p: i for i, p in enumerate(perms)}
    adj = [idx[tuple(j + 1 if k == j else (j if k == j + 1 else k) for k in range(6))] for j in range(5)]
    if kind == "coxeter":
        return np.array(adj, dtype=np.int64)
    if kind == "trans_6cyc":
        c6 = [idx[(1, 2, 3, 4, 5, 0)], idx[(5, 0, 1, 2, 3, 4)]]
        return np.array(adj + c6, dtype=np.int64)
    raise ValueError(f"Unknown S_6 generator kind: {kind}")


def gen_s6(n: int, L: int, seed: int | np.random.Generator, kind: str = "trans_6cyc",
           stride: int = 1, skip_prefix: int = 0) -> Split:
    """Generate ``n`` length-``L`` S_6 words (720 states) over ``s6_generators(kind)``."""
    rng = np.random.default_rng(seed) if isinstance(seed, (int, np.integer)) else seed
    gens = s6_generators(kind)
    tab = perm_table(6)
    tok = rng.integers(0, len(gens), (n, L), dtype=np.int64)
    g_tok = gens[tok]
    state = np.zeros(n, dtype=np.int64)
    y = np.zeros((n, L), dtype=np.int64)
    for t in range(L):
        state = tab[g_tok[:, t], state]
        y[:, t] = state
    mask = torch.zeros((n, L), dtype=torch.bool)
    mask[:, stride - 1::stride] = True
    if skip_prefix > 0:
        mask[:, :skip_prefix] = False
    return torch.from_numpy(tok).long(), torch.from_numpy(y).long(), mask


# ---------------------------------------------------------------- v3 SR-PHA KV pointer + RESET stream
def gen_sr_pha_kv_stream(n: int, L: int, seed: int | np.random.Generator, n_boxes: int = 5,
                         n_vals: int = 16, filler_prob: float = 0.80,
                         reset_prob: float = 0.015) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate 5-box non-Abelian KV pointer tracking with 80%-filler and mid-stream RESET.

    Token encoding (vocab = 6 swaps + 1 RESET + 16 filler tokens + n_boxes*n_vals writes + n_boxes queries):
      - ``0..5``: S_5 ``trans_5cyc`` permutation applied to the 5 boxes
      - ``6``: ``RESET`` (clears box permutation back to identity and resets register values)
      - ``7..22``: 16 distractor filler tokens (exact identity / no-op)
      - ``23 .. 23 + n_boxes*n_vals - 1``: ``WRITE(box, val)`` assigns ``val`` to current slot ``box``
      - ``23 + n_boxes*n_vals .. + n_boxes - 1``: ``QUERY(box)`` predicts current value inside ``box``
    Returns ``(tokens [n, L], targets [n, L], query_mask [n, L], op_types [n, L])`` where
    ``op_types`` is ``0`` for filler, ``1..6`` for S_5 swaps, ``7`` for RESET, ``8`` for WRITE, ``9`` for QUERY.
    """
    assert n_boxes == 5, "S_5 KV stream uses 5 boxes"
    rng = np.random.default_rng(seed) if isinstance(seed, (int, np.integer)) else seed
    perms = list(itertools.permutations(range(5)))
    gens = s5_generators("trans_5cyc")
    gen_perms = [perms[int(g)] for g in gens]
    write_base = 23
    query_base = write_base + n_boxes * n_vals

    toks = np.zeros((n, L), dtype=np.int64)
    targets = np.zeros((n, L), dtype=np.int64)
    qmask = np.zeros((n, L), dtype=bool)
    op_types = np.zeros((n, L), dtype=np.int64)

    for i in range(n):
        boxes = np.zeros(n_boxes, dtype=np.int64)
        # Initialize all 5 boxes with distinct random values in steps 0..4
        init_vals = rng.choice(n_vals, size=n_boxes, replace=False)
        for b in range(min(n_boxes, L)):
            boxes[b] = init_vals[b]
            toks[i, b] = write_base + b * n_vals + init_vals[b]
            op_types[i, b] = 8
        t = n_boxes
        while t < L:
            # Periodic query near the end and sporadically throughout the stream
            if t == L - 1 or (t >= n_boxes + 4 and t % max(12, L // 8) == 0):
                qb = int(rng.integers(0, n_boxes))
                toks[i, t] = query_base + qb
                targets[i, t] = boxes[qb]
                qmask[i, t] = True
                op_types[i, t] = 9
                t += 1
                continue
            r = rng.random()
            if r < reset_prob and t + n_boxes + 2 < L:
                toks[i, t] = 6
                op_types[i, t] = 7
                boxes[:] = 0
                t += 1
                new_vals = rng.choice(n_vals, size=n_boxes, replace=False)
                for b in range(n_boxes):
                    boxes[b] = new_vals[b]
                    toks[i, t] = write_base + b * n_vals + new_vals[b]
                    op_types[i, t] = 8
                    t += 1
                continue
            if r < reset_prob + filler_prob:
                toks[i, t] = int(rng.integers(7, 23))
                op_types[i, t] = 0
            else:
                g_id = int(rng.integers(0, 6))
                p = gen_perms[g_id]
                # Left permutation action: new_boxes[p[k]] = boxes[k]  (matches perm_table composition)
                new_b = np.empty_like(boxes)
                for k in range(5):
                    new_b[p[k]] = boxes[k]
                boxes = new_b
                toks[i, t] = g_id
                op_types[i, t] = g_id + 1
            t += 1
    return (
        torch.from_numpy(toks).long(),
        torch.from_numpy(targets).long(),
        torch.from_numpy(qmask),
        torch.from_numpy(op_types).long(),
    )


# ---------------------------------------------------------------- v5 Natural-Language Narrative Clauses (W3)
# v5: the TRAIN bank is a rich frame x entity-pair grammar (18 swap frames x 4 adjacent pairs + 12 forward/
# backward rotation frames + fillers + entity-mentioning non-swap distractors). It is STRICTLY lexically
# disjoint from the untouched held-out bank below: apart from the five entity names, the two direction words
# ``forward``/``backward`` and a closed list of function words, NOT ONE content word of any held-out
# swap/filler template ever appears in any train clause (see ``lexical_disjointness_report``), and no word
# 4-gram is shared with held-out templates or ``NEUTRAL_PROSE_AUDIT_PASSAGES``. The held-out templates,
# held-out fillers and neutral audit passages are byte-identical to v4 (the test set is unchanged).
_ENTITIES = ("Alice", "Bob", "Carol", "Dave", "Eve")
_PRON = {  # (subject, object, possessive determiner, possessive pronoun)
    "Alice": ("she", "her", "her", "hers"), "Bob": ("he", "him", "his", "his"),
    "Carol": ("she", "her", "her", "hers"), "Dave": ("he", "him", "his", "his"),
    "Eve": ("she", "her", "her", "hers"),
}
_ADJ_PAIRS = (("Alice", "Bob"), ("Bob", "Carol"), ("Carol", "Dave"), ("Dave", "Eve"))

_TRAIN_SWAP_FRAMES = (
    "{A} and {B} swap their sealed envelopes.",
    "{B} trades {Bd} folder directly with {A}.",
    "{A} and {B} switch their numbered keys with each other.",
    "{B} gives {Bd} index card to {A} and receives {Ap} in return.",
    "{A} and {B} trade stools at the long table.",
    "After lunch, {B} and {A} quietly trade notebooks.",
    "{A} swaps lanterns with {B}.",
    "It was {A} and {B} who traded their tickets.",
    "{B} took {A}'s mug, and {A} took {B}'s.",
    "{A}'s badge goes to {B}, and {B}'s badge goes to {A}.",
    "Neighbors {A} and {B} switch their lunch boxes.",
    "The clerk notes that {A} and {B} have swapped their stamps.",
    "{A} gives {B} {Ad} umbrella, and in return {B} gives {A} {Bd} scarf.",
    "Now {B} holds what {A} held, and {A} holds what {B} held.",
    "A quick trade: {A} receives {B}'s coin while {B} receives {A}'s.",
    "{B} and {A} decide to swap jackets before the meeting.",
    "Smiling, {A} offers {Ad} pen to {B}, who passes {Bd} own pen back.",
    "Both neighbors, {A} and {B}, switch cards.",
)

_TRAIN_CYCLE_FRAMES = (
    ("Everyone passes their envelope one desk forward, from Alice toward Eve, and Eve gives hers to Alice.",
     "Everyone passes their envelope one desk backward, from Eve toward Alice, and Alice gives hers to Eve."),
    ("All five couriers rotate their parcels clockwise: Alice to Bob, Bob to Carol, Carol to Dave, Dave to Eve, Eve to Alice.",
     "All five couriers rotate their parcels counter-clockwise: Bob to Alice, Carol to Bob, Dave to Carol, Eve to Dave, Alice to Eve."),
    ("A forward cyclic rotation moves each object along Alice -> Bob -> Carol -> Dave -> Eve -> Alice.",
     "A backward cyclic rotation moves each object along Eve -> Dave -> Carol -> Bob -> Alice -> Eve."),
    ("Each courier slides their badge right by one slot, and Eve's badge loops back to Alice.",
     "Each courier slides their badge left by one slot, and Alice's badge loops back to Eve."),
    ("Every clerk sends their folder forward by one desk, cycling Eve's folder back to Alice.",
     "Every clerk sends their folder backward by one desk, cycling Alice's folder back to Eve."),
    ("All five staff members pass keys clockwise so that Eve passes hers to Alice.",
     "All five staff members pass keys counter-clockwise so that Alice passes hers to Eve."),
    ("The group rotates forward: what Alice held now belongs to Bob, and what Eve held now belongs to Alice.",
     "The group rotates backward: what Bob held now belongs to Alice, and what Alice held now belongs to Eve."),
    ("In a forward rotation, Bob receives Alice's card, Carol receives Bob's, Dave receives Carol's, Eve receives Dave's, and Alice receives Eve's.",
     "In a backward rotation, Alice receives Bob's card, Bob receives Carol's, Carol receives Dave's, Dave receives Eve's, and Eve receives Alice's."),
    ("Every token travels one desk forward, and the last one, Eve's, loops back to Alice.",
     "Every token travels one desk backward, and the first one, Alice's, loops back to Eve."),
    ("Each person gives their cup to the next person forward, Eve's cup going to Alice.",
     "Each person gives their cup to the previous person backward, Alice's cup going to Eve."),
    ("The whole row of five rotates one place forward, so Alice's coin reaches Bob and Eve's coin reaches Alice.",
     "The whole row of five rotates one place backward, so Bob's coin reaches Alice and Alice's coin reaches Eve."),
    ("Moving clockwise, all five friends pass their notebooks to the right, with Eve's notebook landing with Alice.",
     "Moving counter-clockwise, all five friends pass their notebooks to the left, with Alice's notebook landing with Eve."),
    ("All five participants pass their folder one spot forward from Alice to Eve.",
     "All five participants pass their folder one spot backward from Eve to Alice."),
    ("The circle of five turns forward by one clerk, from Alice toward Eve.",
     "The circle of five turns backward by one clerk, from Eve toward Alice."),
    ("Together, the five colleagues send their badges forward one slot from Alice toward Eve.",
     "Together, the five colleagues send their badges backward one slot from Eve toward Alice."),
    ("Every parcel moves one place forward across the five clerks, from Alice to Eve, and Eve's goes to Alice.",
     "Every parcel moves one place backward across the five clerks, from Eve to Alice, and Alice's goes to Eve."),
    ("A single forward cycle carries each mug from Alice toward Eve and brings Eve's back to Alice.",
     "A single backward cycle carries each mug from Eve toward Alice and brings Alice's back to Eve."),
    ("All five tickets travel forward by one desk, starting from Alice toward Eve.",
     "All five tickets travel backward by one desk, starting from Eve toward Alice."),
)


def _fill_swap_frame(frame: str, a: str, b: str) -> str:
    pa, pb = _PRON[a], _PRON[b]
    return frame.format(A=a, B=b, As=pa[0], Ao=pa[1], Ad=pa[2], Ap=pa[3], Bs=pb[0], Bo=pb[1], Bd=pb[2], Bp=pb[3])


def _build_train_swap_templates() -> dict[int, list[str]]:
    bank: dict[int, list[str]] = {}
    for g, (a, b) in enumerate(_ADJ_PAIRS):
        bank[g] = [_fill_swap_frame(fr, a, b) for fr in _TRAIN_SWAP_FRAMES]
    bank[4] = [fw for fw, _ in _TRAIN_CYCLE_FRAMES]
    bank[5] = [bw for _, bw in _TRAIN_CYCLE_FRAMES]
    return bank


_TRAIN_SWAP_TEMPLATES = _build_train_swap_templates()
# Frame id per train template (same frame across pairs) -> leave-one-FRAME-out CV mirrors held-out templates.
_TRAIN_SWAP_FRAME_IDS = {
    g: list(range(len(_TRAIN_SWAP_FRAMES))) if g < 4 else list(range(len(_TRAIN_CYCLE_FRAMES)))
    for g in range(6)
}

_HELDOUT_SWAP_TEMPLATES = {
    0: [
        "Without hesitation, Alice exchanges items with Bob.",
        "Between Alice and Bob, the two packages change hands.",
    ],
    1: [
        "Without hesitation, Bob exchanges items with Carol.",
        "Between Bob and Carol, the two packages change hands.",
    ],
    2: [
        "Without hesitation, Carol exchanges items with Dave.",
        "Between Carol and Dave, the two packages change hands.",
    ],
    3: [
        "Without hesitation, Dave exchanges items with Eve.",
        "Between Dave and Eve, the two packages change hands.",
    ],
    4: [
        "In unison, the entire line shifts items forward by one seat so Eve wraps around to Alice.",
        "The five-person ring advances forward by one position from Alice through Eve.",
    ],
    5: [
        "In unison, the entire line shifts items backward by one seat so Alice wraps around to Eve.",
        "The five-person ring steps backward by one position from Eve through Alice.",
    ],
}

_TRAIN_FILLERS = [
    "Rain drummed steadily against the tall library windows.",
    "The archival clock chimed softly from the far corridor.",
    "A courier checked the weather forecast on a laminated chart.",
    "Several visitors paused to read the historical plaque near the lobby.",
    "Sunlight filtered across the marble tiles during the midday lull.",
    "The building superintendent verified that the heating vents were clear.",
    "Notes from yesterday's seminar remained stacked neatly on the side table.",
    "Outside the courtyard, sparrows hopped along the stone balustrade.",
]

# Entity-mentioning NON-swap distractors (label 0): force the probe to read the *event*, not name presence.
_TRAIN_ENTITY_DISTRACTORS = [
    "Alice glanced at the clock above the reception desk.",
    "Bob and Carol discussed the weather over coffee.",
    "Dave wrote a short memo about the budget.",
    "Eve and Alice both waited quietly for the elevator.",
    "Carol kept her own folder and read it twice.",
    "Bob and Dave each kept their keys in their pockets.",
    "Dave and Eve nodded politely to the security guard.",
    "Nobody moved anything, and Alice, Bob, Carol, Dave and Eve kept what they had.",
]

# Train-only neutral prose (label 0); disjoint (zero shared 4-grams) from NEUTRAL_PROSE_AUDIT_PASSAGES.
_TRAIN_NEUTRAL_PASSAGES = [
    "Geological strata along the basin reveal alternating layers of sandstone and shale deposited over millions of years.",
    "The observatory telescope recorded spectral emission bands from several faraway binary star systems.",
    "Agricultural output increased following the construction of stone irrigation canals across the eastern plain.",
    "Marine biologists cataloged juvenile coral colonies growing near the sheltered volcanic reef.",
    "Archival tax records from the seventeenth century document grain shipments along the northern canal.",
    "Atmospheric pressure readings are calibrated daily against mercury barometer standards at sea level.",
    "Every autumn, migratory geese gather along the marshland before heading south toward warmer coasts.",
    "A carpenter measured the oak planks carefully before cutting the joints for the new dining table.",
    "Morning commuters waited quietly under the station awning as the express coach pulled into bay four.",
    "At sunset, hikers pitched their tents next to a clear mountain stream below the timberline.",
    "The chemistry department published a detailed report on catalytic reactions in porous ceramics.",
    "Medieval monks copied manuscripts by candlelight in the cold scriptorium of the abbey.",
    "A gentle drizzle kept the tourists indoors, where they browsed postcards in the gift shop.",
    "Census records indicate that the town's population doubled within a single generation.",
    "The orchestra rehearsed the final movement of the symphony until well after midnight.",
    "Wind turbines along the ridge generate electricity for roughly four thousand homes.",
]

_HELDOUT_FILLERS = [
    "Meanwhile, an unrelated announcement echoed over the distant intercom.",
    "Footsteps faded down the stairwell while nothing on the ledger changed.",
    "A breeze rustled the curtains beside the empty conference chairs.",
    "The afternoon train rumbled past the embankment two blocks away.",
]


# Held-out neutral passages for the trigger audit (disjoint from every train/eval filler & train_neutral row).
# Byte-identical to v4 (moved here from ``sr_pha.py`` so the lexical audit can see every bank; re-exported).
NEUTRAL_PROSE_AUDIT_PASSAGES = [
    "The river valley was formed during the late Pleistocene epoch by retreating glacial ice sheets that carved deep channels through sedimentary limestone.",
    "In 1924, the municipal railway expanded its northern line by twelve kilometers, connecting three agricultural towns to the central freight depot.",
    "Acoustic resonance inside a cylindrical pipe depends primarily on the effective tube length and the ambient speed of sound in air.",
    "Botanical surveys conducted between May and August recorded forty-two native grass species along the coastal dune ridge.",
    "The old lighthouse keeper climbed the spiral stairs at dusk and trimmed the wick before the fog rolled in.",
    "By the time the market opened, the baker had already stacked warm loaves in neat rows behind the glass counter.",
    "A quiet snowfall covered the village square overnight, muffling the bells of the small stone chapel.",
    "The fishing boats returned late that evening, their lanterns swaying gently above the dark harbor water.",
    "She spent the long summer afternoon reading on the porch while the cicadas hummed in the orchard.",
    "Across the valley, shepherds guided their flocks down the terraced hillside toward the winter pastures.",
    "The museum curator carefully labeled each fossil drawer before the visiting students arrived on Monday.",
    "Thunder rolled over the plains as the farmers hurried to cover the freshly harvested wheat.",
]

# Closed list of function words (+ the five entity names and the two direction words) that MAY be shared
# between the train bank and the held-out templates. Every other held-out token is reserved for test only.
_LEXICAL_SHARED_ALLOWED = frozenset({
    "a", "an", "the", "and", "or", "but", "so", "to", "from", "of", "in", "on", "at", "by", "with", "for",
    "into", "over", "down", "up", "away", "past", "while", "as", "that", "it", "its", "is", "are", "was",
    "one", "he", "she", "his", "her", "him", "hers", "their", "they", "each", "every",
    "alice", "bob", "carol", "dave", "eve", "forward", "backward",
})


def _lex_tokens(text: str) -> list[str]:
    import re
    return re.findall(r"[a-z]+(?:-[a-z]+)*", text.lower().replace("'s", ""))


def _lex_variants(tok: str) -> set[str]:
    """Crude inflection-insensitive variants (items~item, changed~change, swapping~swap) for strict matching."""
    out = {tok}
    for suf in ("ing", "es", "ed", "s", "d"):
        if tok.endswith(suf) and len(tok) - len(suf) >= 3:
            out.add(tok[: -len(suf)])
    return out


def _ngrams(text: str, n: int) -> set[tuple[str, ...]]:
    t = _lex_tokens(text)
    return {tuple(t[i:i + n]) for i in range(len(t) - n + 1)}


def train_clause_bank() -> tuple[list[str], list[int], list[int]]:
    """All unique train-only clauses ``(texts, labels, frame_group)`` (labels: 0 filler, 1..6 generator + 1).

    ``frame_group`` identifies the syntactic frame (shared across entity pairs), so that cross-validation can
    hold out whole frames -- mirroring the held-out test templates, which are unseen frames over all pairs.
    Label-0 rows get unique negative groups so they are spread over folds.
    """
    texts: list[str] = []
    labels: list[int] = []
    groups: list[int] = []
    seen: set[str] = set()
    for g in range(6):
        for txt, fr in zip(_TRAIN_SWAP_TEMPLATES[g], _TRAIN_SWAP_FRAME_IDS[g]):
            if txt not in seen:
                seen.add(txt)
                texts.append(txt)
                labels.append(g + 1)
                groups.append(fr if g < 4 else 100 + fr)
    neg = _TRAIN_FILLERS + _TRAIN_ENTITY_DISTRACTORS + _TRAIN_NEUTRAL_PASSAGES
    for k, txt in enumerate(neg):
        if txt not in seen:
            seen.add(txt)
            texts.append(txt)
            labels.append(0)
            groups.append(-1 - k)
    return texts, labels, groups


def lexical_disjointness_report() -> dict:
    """Audit strict lexical disjointness of the train bank vs the untouched held-out bank & neutral audit prose.

    Checks (all must be zero for ``pass``): exact-sentence overlap; shared word 4-grams; and held-out swap /
    filler content words (inflection-insensitive) that also occur anywhere in the train bank, excluding only
    ``_LEXICAL_SHARED_ALLOWED`` (function words, the 5 entity names and ``forward``/``backward``).
    """
    train_txt, _, _ = train_clause_bank()
    held_txt = [t for ts in _HELDOUT_SWAP_TEMPLATES.values() for t in ts] + list(_HELDOUT_FILLERS)
    neu_txt = list(NEUTRAL_PROSE_AUDIT_PASSAGES)
    tr_set, he_set, ne_set = set(train_txt), set(held_txt), set(neu_txt)
    exact = len(tr_set & he_set) + len(tr_set & ne_set) + len(he_set & ne_set)
    tr4 = set().union(*[_ngrams(t, 4) for t in train_txt])
    he4 = set().union(*[_ngrams(t, 4) for t in held_txt])
    ne4 = set().union(*[_ngrams(t, 4) for t in neu_txt])
    shared4 = sorted(" ".join(g) for g in (tr4 & he4) | (tr4 & ne4))
    tr_var = set().union(*[_lex_variants(w) for t in train_txt for w in _lex_tokens(t)])
    he_content = sorted({w for t in held_txt for w in _lex_tokens(t) if w not in _LEXICAL_SHARED_ALLOWED})
    shared_content = sorted(w for w in he_content if _lex_variants(w) & tr_var)
    return {
        "n_train_clauses": len(train_txt),
        "n_heldout_templates": len(held_txt),
        "n_neutral_audit_passages": len(neu_txt),
        "n_heldout_content_words": len(he_content),
        "exact_sentence_overlap": exact,
        "shared_word_4grams": shared4,
        "shared_heldout_content_words": shared_content,
        "pass": exact == 0 and not shared4 and not shared_content,
    }


def gen_narrative_clauses(n_stories: int, n_clauses: int, seed: int, filler_prob: float = 0.60,
                          heldout_templates: bool = False) -> dict:
    """Generate realistic natural-language 5-entity swap + distractor narratives (Audit Fix W3).

    Labels: ``0`` = filler (identity no-op), ``1..6`` = S_5 ``trans_5cyc`` generator ``(op - 1)``.
    Returns dict with ``clauses`` (list[list[str]]), ``op_ids`` (int64 [N, T]), ``perm_targets``
    (int64 [N, T] in 0..119), and ``is_filler`` (bool [N, T]).
    """
    rng = np.random.default_rng(seed)
    swap_bank = _HELDOUT_SWAP_TEMPLATES if heldout_templates else _TRAIN_SWAP_TEMPLATES
    filler_bank = _HELDOUT_FILLERS if heldout_templates else _TRAIN_FILLERS
    gens = s5_generators("trans_5cyc")
    tab = perm_table(5)

    clauses: list[list[str]] = []
    op_ids = np.zeros((n_stories, n_clauses), dtype=np.int64)
    perm_targets = np.zeros((n_stories, n_clauses), dtype=np.int64)
    is_filler = np.zeros((n_stories, n_clauses), dtype=bool)

    for i in range(n_stories):
        story: list[str] = []
        state = 0
        for t in range(n_clauses):
            if rng.random() < filler_prob:
                story.append(filler_bank[int(rng.integers(0, len(filler_bank)))])
                op_ids[i, t] = 0
                is_filler[i, t] = True
            else:
                g_local = int(rng.integers(0, 6))
                bank = swap_bank[g_local]
                story.append(bank[int(rng.integers(0, len(bank)))])
                op_ids[i, t] = g_local + 1
                state = int(tab[gens[g_local], state])
            perm_targets[i, t] = state
        clauses.append(story)

    return {
        "clauses": clauses,
        "op_ids": torch.from_numpy(op_ids).long(),
        "perm_targets": torch.from_numpy(perm_targets).long(),
        "is_filler": torch.from_numpy(is_filler),
    }
