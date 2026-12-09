"""r6: stability-aware re-splitting of the coefficients over a FIXED embedding.

The embedding, the qubits, the scale and the sum rules stay as they are. Only the way a logical coefficient is divided among
the qubits of its chain (the field h_i) and among the couplers between two chains (the coupling J_ij) changes. The level
procedure of r2 divides by counting (as few pieces as the largest allowed piece demands, on the least loaded places); here the
division is chosen to make the chains as stable as possible.

Why the sign matters. A piece S of a chain can break away only if the problem terms on S gain more than the bonds it cuts cost:
        spin_i * (sum over q in S of the local field f_q)  >  bond * cut(S),      f_q = h_q + sum of J_qr * spin_of_the_chain_of_r
At a given reference state the logical sum over the whole chain is fixed by the problem, but how it is spread over the qubits is
free. Put the pieces so that every qubit is "satisfied" at the reference states (spin_i * f_q <= 0) and no bond is needed. The
need of chain i is   need_i = max over S, over the states, of  spin_i * sum_{q in S} f_q / cut(S)   (>= 0), and it is LINEAR in
the pieces, so the best split is a linear program:

    minimise  t                      (the largest need of any chain, over the training states)
    subject to  spin_i * sum_{q in S} f_q(state)  <=  t_i * cut(S)        every chain i, piece S, training state
                t_i <= t
                sum of the field pieces of a chain = h_i,   sum of the pieces on the couplers of a pair = J_ij      (S1, S2)
                |field piece| <= rho * level,   |coupling piece| <= level                                           (the range)
    then, with t held at its optimum, minimise the sum of the t_i (the chains that are not the bottleneck get stable too).

level = level_factor * psi_star: at level_factor 1 the scale is exactly the embedding's best (psi_star), and the level split is
a feasible point, so the LP is never worse than it on the training states. A larger level_factor buys stability with scale.

What the LP does NOT know: states outside the training set. The study at the bottom measures the need on states the LP did not
see (the next best feasible ones, the lowest infeasible ones, one-flip neighbours of the best state).

DAC. A piece below half a DAC step is rounded to zero. min_piece merges such pieces into the largest piece of their group (the
sum rule stays exact) as long as the largest piece stays within the range.

Contents:  chain_subsets, needs_at_states (the exact need, independent of the LP), resplit (the LP), Resplitter (a drop-in for the
emulator's embed_bqm), and below the checks and the test:  python r6_resplit.py  (set the profile in the last block).
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix

try:
    from .r1_core import Embedding, LogicalProblem, Ratios, psi_star
    from .r2_builder import Programmed, build_target_bqm, chain_coupler_list, check_programmed, place_pieces
except ImportError:                                  # run directly as a script inside the package folder
    from r1_core import Embedding, LogicalProblem, Ratios, psi_star
    from r2_builder import Programmed, build_target_bqm, chain_coupler_list, check_programmed, place_pieces


# ============================================================================================ the chain's pieces
def _link(graph, chain: tuple) -> np.ndarray:
    """Symmetric 0/1 matrix of the chain couplers between the qubits of a chain (all of them, as the embedded model has)."""
    index = {q: k for k, q in enumerate(chain)}
    link = np.zeros((len(chain), len(chain)))
    for u, v in chain_coupler_list(graph, chain, "all"):
        link[index[u], index[v]] = link[index[v], index[u]] = 1.0
    return link


def _connected(link: np.ndarray, member: np.ndarray) -> bool:
    """Is the set of qubits (boolean mask) connected through the chain couplers inside it?"""
    nodes = np.flatnonzero(member)
    seen, stack = {nodes[0]}, [nodes[0]]
    while stack:
        u = stack.pop()
        for v in nodes:
            if v not in seen and link[u, v] > 0:
                seen.add(v)
                stack.append(v)
    return len(seen) == len(nodes)


def chain_subsets(link: np.ndarray, rng) -> tuple:
    """(S, cut): the pieces S of a chain that can break away, as 0/1 rows, and the number of chain couplers each cuts.
    Up to 10 qubits: every connected proper subset (a disconnected one is implied by its connected parts). Longer chains:
    the single qubits and random subsets. Subsets that cut nothing are dropped."""
    n = len(link)
    if n <= 10:
        masks = ((np.arange(1, 2 ** n - 1)[:, None] >> np.arange(n)) & 1).astype(float)
        S = masks[[k for k, m in enumerate(masks) if _connected(link, m.astype(bool))]]
    else:
        random = (rng.random((200, n)) < rng.random((200, 1))).astype(float)
        S = np.vstack([np.eye(n), random[(random.sum(1) > 0) & (random.sum(1) < n)]])
    cut = np.einsum("ki,ij,kj->k", S, link, 1.0 - S)
    return S[cut > 0], cut[cut > 0]


def in_problem_order(problem: LogicalProblem, variables: list, S: np.ndarray) -> np.ndarray:
    """Columns of the spin matrix S (order `variables`) rearranged to the order of problem.variables."""
    pos = {v: i for i, v in enumerate(variables)}
    return np.asarray(S)[:, [pos[v] for v in problem.variables]]


def needs_at_states(problem: LogicalProblem, structure, graph, prog: Programmed, states: np.ndarray, seed: int = 0) -> np.ndarray:
    """(n_states, n_chains): the bond each chain needs at each state to keep every piece of it from breaking away, in the units
    of the pieces (0 for a chain that is stable with no bond, and for chains of one qubit). states: spins, columns in the order
    of problem.variables, chains intact. This does not use the LP."""
    owner = {q: i for i, chain in enumerate(structure.chains) for q in chain}
    neighbours = {}
    for (u, v), w in prog.J.items():
        neighbours.setdefault(u, []).append((v, w))
        neighbours.setdefault(v, []).append((u, w))

    out = np.zeros((len(states), problem.n))
    for i, chain in enumerate(structure.chains):
        if len(chain) < 2:
            continue
        S, cut = chain_subsets(_link(graph, chain), np.random.default_rng([seed, i]))
        for s, x in enumerate(states):
            f = np.array([prog.h.get(q, 0.0) + sum(w * x[owner[r]] for r, w in neighbours.get(q, ())) for q in chain])
            out[s, i] = max(0.0, float(np.max(x[i] * (S @ f) / cut))) if len(cut) else 0.0
    return out


def bound_needs(problem: LogicalProblem, structure, graph, prog: Programmed, seed: int = 0) -> np.ndarray:
    """(n_chains,): the state-free bound on the bond each chain needs, max over its pieces S of load(S) / cut(S), with
    load(q) = |h_q| + sum of |J_qr| of the couplers at q. It is an upper bound of needs_at_states at every state."""
    load = {}
    for q, w in prog.h.items():
        load[q] = load.get(q, 0.0) + abs(w)
    for (u, v), w in prog.J.items():
        load[u] = load.get(u, 0.0) + abs(w)
        load[v] = load.get(v, 0.0) + abs(w)
    out = np.zeros(problem.n)
    for i, chain in enumerate(structure.chains):
        if len(chain) < 2:
            continue
        S, cut = chain_subsets(_link(graph, chain), np.random.default_rng([seed, i]))
        if len(cut):
            out[i] = float(np.max((S @ np.array([load.get(q, 0.0) for q in chain])) / cut))
    return out


# ================================================================================================== the LP
def _fix_group(values: dict, keys: list, target: float, cap: float, minimum: float) -> None:
    """In place. The pieces of one group sum exactly to target (the rounding residue of the LP goes onto the largest piece);
    then every nonzero piece below `minimum` is merged into the largest piece, if that piece stays within cap."""
    if not keys:
        return
    big = max(keys, key=lambda k: abs(values[k]))
    values[big] += target - sum(values[k] for k in keys)
    if minimum > 0:
        for k in keys:
            big = max(keys, key=lambda k2: abs(values[k2]))
            if k != big and 0.0 < abs(values[k]) < minimum and abs(values[big] + values[k]) <= cap:
                values[big] += values[k]
                values[k] = 0.0


def resplit(problem: LogicalProblem, structure, graph, states, rho: float, level_factor: float = 1.0,
            min_piece: tuple = (0.0, 0.0), seed: int = 0) -> tuple:
    """The stability-optimal split of every coefficient over the embedding's qubits and couplers (the LP in the module doc).
    states: the training states (spins, columns in the order of problem.variables), or None for the STATE-FREE version: then
    the need of a chain piece is replaced by its load bound, sum of |h_q| and |J_qr| over the piece (no cancellation assumed),
    which holds at every state, and the LP minimises the largest bound. min_piece = (smallest field piece, smallest
    coupling piece) in problem units, 0 = off. Returns (Programmed, info)."""
    free = states is None
    unit = psi_star(problem, structure, rho)                       # the LP is solved in units of psi_star
    cap_j, cap_h = level_factor, rho * level_factor
    n = problem.n

    # the variables: one per qubit (field piece), one per coupler between chains (coupling piece), then t_i per chain and t
    qubits = [q for chain in structure.chains for q in chain]
    col_h = {q: k for k, q in enumerate(qubits)}
    couplers = [(k, u, v) for k, pairs in enumerate(structure.couplers) for u, v in pairs]
    col_j = {(u, v): len(qubits) + k for k, (_, u, v) in enumerate(couplers)}
    n_pieces = len(qubits) + len(couplers)
    n_abs = n_pieces if free else 0                                # state-free: one |piece| variable per piece
    col_ti = n_pieces + n_abs + np.arange(n)
    col_t = n_pieces + n_abs + n
    n_cols = col_t + 1
    shift = n_pieces if free else 0                                # the rows use the |piece| columns when state-free

    owner = {q: i for i, chain in enumerate(structure.chains) for q in chain}
    incident = {q: [] for q in qubits}                             # per qubit: (column of the coupler, chain of the other end)
    for _, u, v in couplers:
        incident[u].append((col_j[(u, v)], owner[v]))
        incident[v].append((col_j[(u, v)], owner[u]))

    # the stability rows:  spin_i * sum_{q in S} f_q  -  cut(S) * t_i  <=  0
    rows, cols, vals, n_rows = [], [], [], 0
    for i, chain in enumerate(structure.chains):
        if len(chain) < 2:
            continue
        S, cut = chain_subsets(_link(graph, chain), np.random.default_rng([seed, i]))
        for x in ([None] if free else states):
            for member, c in zip(S, cut):
                for a in np.flatnonzero(member):
                    q = chain[a]
                    rows.append(n_rows)
                    cols.append(col_h[q] + shift)
                    vals.append(1.0 if free else float(x[i]))
                    for col, other in incident[q]:
                        rows.append(n_rows)
                        cols.append(col + shift)
                        vals.append(1.0 if free else float(x[i] * x[other]))
                rows.append(n_rows)
                cols.append(col_ti[i])
                vals.append(-float(c))
                n_rows += 1
    for i in range(n):                                             # t_i <= t
        rows += [n_rows, n_rows]
        cols += [col_ti[i], col_t]
        vals += [1.0, -1.0]
        n_rows += 1
    if free:                                                       # |piece| <= its variable:  piece - a <= 0  and  -piece - a <= 0
        for k in range(n_pieces):
            rows += [n_rows, n_rows, n_rows + 1, n_rows + 1]
            cols += [k, k + n_pieces, k, k + n_pieces]
            vals += [1.0, -1.0, -1.0, -1.0]
            n_rows += 2
    A_ub = coo_matrix((vals, (rows, cols)), shape=(n_rows, n_cols)).tocsr()
    b_ub = np.zeros(n_rows)

    # the sum rules S1 (fields) and S2 (couplings)
    eq_rows, eq_cols, b_eq = [], [], []
    for i, chain in enumerate(structure.chains):
        eq_rows += [len(b_eq)] * len(chain)
        eq_cols += [col_h[q] for q in chain]
        b_eq.append(problem.h[i] / unit)
    for k, pairs in enumerate(structure.couplers):
        eq_rows += [len(b_eq)] * len(pairs)
        eq_cols += [col_j[uv] for uv in pairs]
        b_eq.append(problem.J[k] / unit)
    A_eq = coo_matrix((np.ones(len(eq_rows)), (eq_rows, eq_cols)), shape=(len(b_eq), n_cols)).tocsr()

    bounds = [(-cap_h, cap_h)] * len(qubits) + [(-cap_j, cap_j)] * len(couplers) + [(0, None)] * (n_abs + n + 1)

    # stage 1: the smallest possible largest need
    c = np.zeros(n_cols)
    c[col_t] = 1.0
    first = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")
    if not first.success:
        raise RuntimeError(f"re-splitting LP failed: {first.message}")
    t_star = float(first.x[col_t])

    # stage 2: that largest need held, every chain's own need as small as possible
    c = np.zeros(n_cols)
    c[col_ti] = 1.0
    bounds[col_t] = (0, t_star * (1 + 1e-7) + 1e-12)
    second = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")
    x = (second if second.success else first).x

    # back to problem units, exact sum rules, the DAC's minimum piece
    h = {q: float(x[col_h[q]]) * unit for q in qubits}
    J = {(u, v): float(x[col_j[(u, v)]]) * unit for _, u, v in couplers}
    for i, chain in enumerate(structure.chains):
        _fix_group(h, list(chain), float(problem.h[i]), rho * level_factor * unit, min_piece[0])
    for k, pairs in enumerate(structure.couplers):
        _fix_group(J, list(pairs), float(problem.J[k]), level_factor * unit, min_piece[1])
    prog = Programmed(h={q: v for q, v in h.items() if v != 0.0}, J={uv: v for uv, v in J.items() if v != 0.0}, level=level_factor * unit)

    errors = check_programmed(problem, structure, prog, rho, tol=1e-6)
    if errors:
        raise RuntimeError("re-split pieces violate the rules: " + "; ".join(errors[:3]))
    info = {"unit": unit, "level": level_factor * unit, "t_star": t_star * unit, "n_rows": n_rows, "n_states": 0 if free else len(states),
            "n_pieces": len(prog.h) + len(prog.J)}
    return prog, info


class Resplitter:
    """A re-splitting builder with the call shape the emulator's embed_bqm has (plus nothing else), so that
    demonstration.swapped_embed_function can put it in. The LP is solved once per embedding (cached); it does not depend on the
    chain strengths, which only set the bonds."""

    def __init__(self, ratios: Ratios, variables: list, train_states: np.ndarray, level_factor: float = 1.0,
                 min_piece: tuple = (0.0, 0.0), seed: int = 0):
        self.ratios, self.variables = ratios, list(variables)
        self.train_states = None if train_states is None else np.asarray(train_states)     # None: the state-free version
        self.level_factor, self.min_piece, self.seed = level_factor, min_piece, seed
        self._cache = {}

    def pieces(self, logical_bqm, embedding: dict, adjacency) -> tuple:
        """(problem, structure, Programmed, info) of this embedding."""
        spin = logical_bqm.change_vartype("SPIN", inplace=False)
        problem = LogicalProblem.from_bqm(spin)
        structure = Embedding.from_dict(embedding).structure(problem, adjacency)
        key = tuple(sorted((str(v), tuple(ch)) for v, ch in embedding.items()))
        if key not in self._cache:
            states = None if self.train_states is None else in_problem_order(problem, self.variables, self.train_states)
            self._cache[key] = resplit(problem, structure, adjacency, states, self.ratios.rho, self.level_factor, self.min_piece, self.seed)
        prog, info = self._cache[key]
        return problem, structure, prog, info

    def __call__(self, logical_bqm, embedding: dict, adjacency, chain_strength):
        """The embedded spin model: the re-split pieces plus the chain bonds (a number, or {variable: strength})."""
        problem, structure, prog, _ = self.pieces(logical_bqm, embedding, adjacency)
        if isinstance(chain_strength, dict):
            j_f = np.array([float(chain_strength[v]) for v in problem.variables])
        else:
            j_f = float(chain_strength)
        spin = logical_bqm.change_vartype("SPIN", inplace=False)
        return build_target_bqm(structure, adjacency, prog, j_f, offset=spin.offset)


# ============================================================================================ the checks (no emulator)
def _checks() -> bool:
    """The LP, the evaluator and the helpers on hand-made cases (seconds)."""
    import networkx as nx

    results = []

    def check(name, cond):
        results.append(bool(cond))
        print(f"[{'PASS' if cond else 'FAIL'}] {name}")

    # subsets of a path of 3 qubits: {0} {1} {2} {0,1} {1,2}; the disconnected {0,2} and the whole chain are left out
    path = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], dtype=float)
    S, cut = chain_subsets(path, np.random.default_rng(0))
    check("chain subsets of a path of 3: 5 connected proper subsets with cuts 1 1 1 1 2", len(S) == 5 and sorted(cut.tolist()) == [1.0, 1.0, 1.0, 1.0, 2.0])

    # the minimum piece: a small piece merges into the largest, unless that would break the cap
    v = {"a": 0.5, "b": 0.01, "c": 0.0}
    _fix_group(v, ["a", "b", "c"], 0.51, 1.0, 0.05)
    w = {"a": 0.5, "b": 0.04}
    _fix_group(w, ["a", "b"], 0.54, 0.52, 0.05)
    check("minimum piece: 0.01 merges into 0.5 (sum kept); 0.04 stays when the merge would exceed the cap",
          abs(v["a"] - 0.51) < 1e-12 and v["b"] == 0.0 and w["b"] == 0.04 and abs(sum(w.values()) - 0.54) < 1e-12)

    # a hand-made embedding: chain a = (0, 1), b = (2,), c = (3,); couplers 0-1 (the chain), 0-2, 1-2, 0-3
    g = nx.Graph([(0, 1), (0, 2), (1, 2), (0, 3)])
    problem = LogicalProblem.from_dicts({"a": 0.0, "b": 0.0, "c": 0.0}, {("a", "b"): 0.8, ("a", "c"): -0.8})
    structure = Embedding.from_dict({"a": (0, 1), "b": (2,), "c": (3,)}).structure(problem, g)
    rho = 4.0
    states = np.array([[1, 1, 1]])                                  # all up: J_ab frustrated, J_ac satisfied

    # the even split puts +0.4 on both a-b couplers: qubit 1 feels +0.4 and could break away, needing a bond of 0.4
    even = place_pieces(problem, structure, rho, None)
    need_even = needs_at_states(problem, structure, g, even, states)[0, 0]
    check("evaluator by hand: the even split needs a bond of 0.4 on chain a", abs(need_even - 0.4) < 1e-9)

    # the LP puts the whole +0.8 on coupler 0-2, where it is cancelled by the -0.8 of coupler 0-3: no bond needed
    prog, info = resplit(problem, structure, g, states, rho)
    need_lp = needs_at_states(problem, structure, g, prog, states)[0, 0]
    check("LP by hand: it finds the sign-aware split, need 0 against 0.4 of the even split",
          need_lp < 1e-7 and abs(info["t_star"]) < 1e-7 and abs(prog.J.get((0, 2), 0.0) - 0.8) < 1e-7)
    check("LP: the sum rules and the range hold", check_programmed(problem, structure, prog, rho, tol=1e-6) == [])

    # a second state that wants the opposite (a down, b and c up) changes what is stable: the LP covers both states
    both = np.array([[1, 1, 1], [-1, 1, 1]])
    prog2, info2 = resplit(problem, structure, g, both, rho)
    worst2 = needs_at_states(problem, structure, g, prog2, both).max()
    even_worst = needs_at_states(problem, structure, g, even, both).max()
    check("LP over two states: its worst need is the LP's t and not above the even split's", abs(worst2 - info2["t_star"]) < 1e-7 and worst2 <= even_worst + 1e-9)

    # the state-free bound: the even split loads qubit 0 with 0.4 + 0.8 and qubit 1 with 0.4, so the bound is 1.2 (the real need 0.4);
    # the state-free LP puts the 0.8 on coupler 1-2, both qubits carry 0.8, the bound is 0.8
    bound_even = bound_needs(problem, structure, g, even)[0]
    free_prog, free_info = resplit(problem, structure, g, None, rho)
    check("state-free bound by hand: the even split's bound is 1.2 and covers the real need",
          abs(bound_even - 1.2) < 1e-9 and bound_even >= need_even)
    check("state-free LP by hand: its bound is 0.8, its own t agrees, and the real need at every sign pattern stays below it",
          abs(bound_needs(problem, structure, g, free_prog)[0] - 0.8) < 1e-7 and abs(free_info["t_star"] - 0.8) < 1e-7
          and needs_at_states(problem, structure, g, free_prog, np.array([[a, b, c] for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)])).max() <= 0.8 + 1e-9)

    print(f"\n{sum(results)} of {len(results)} checks of the re-splitting passed")
    return all(results)


# ============================================================================================== the test (emulator)
def group_indices(st, n_train: int, n_infeasible: int = 20, seed: int = 0) -> dict:
    """Rows of the StateSet used by the test. best4: the best feasible state and the next three (the bench's oracle set);
    train: the first n_train feasible ones; heldout_top: the other feasible ones; infeasible: the lowest infeasible ones;
    flips: one-flip neighbours of the best state; all: every state except the random ones (the sampler never visits those);
    half_a / half_b: a random half and the other half of `all` (train on one, test on the other)."""
    feasible = np.flatnonzero(np.isin(st.group, ("best", "top")))
    everything = np.flatnonzero(st.group != "random")
    shuffled = np.random.default_rng(seed).permutation(everything)
    half = len(shuffled) // 2
    return {"best4": feasible[:4], "train": feasible[:n_train], "heldout_top": feasible[n_train:],
            "infeasible": np.flatnonzero(st.group == "infeasible")[:n_infeasible], "flips": np.flatnonzero(st.group == "flip"),
            "all": everything, "half_a": np.sort(shuffled[:half]), "half_b": np.sort(shuffled[half:])}


def study(D, ctx, inst, kinds: dict, st, rep, taus: tuple, level_factors: tuple, n_train: int) -> bool:
    """Sampler-free. For every embedding and every way of splitting the coefficients: the largest piece psi, the bond the chains need
    over the reference states, and the effective range psi_eff(tau) = max(psi, need / (tau * kappa)): what the programmed range must
    cover once every chain has a safety margin 1 / tau. psi_eff / psi is the chain tax. The splits:
      even, level   what the emulator and the level procedure do today
      lpall         LP that sees every state: the lowest need any split can reach over these states (a floor, not a method)
      lphalf        LP that sees a random half of the states: tested on the other half (does it generalise?)
      lpbound       LP that sees no state: it minimises the state-free bound of the need (a real method)"""
    rho, kappa, graph = ctx.ratios.rho, ctx.ratios.kappa, ctx.hw.graph
    spin = inst.bqm.change_vartype("SPIN", inplace=False)
    problem = LogicalProblem.from_bqm(spin)
    S = in_problem_order(problem, st.variables, st.S)
    groups = group_indices(st, n_train)
    rep.say(f"states: {len(st.S)} reference states; 'all' = {len(groups['all'])} of them (no random ones), split at random into "
            f"{len(groups['half_a'])} (half_a, what lphalf sees) and {len(groups['half_b'])} (half_b, unseen); {len(groups['infeasible'])} infeasible, "
            f"{len(groups['flips'])} one-flip states")

    # every split of every embedding
    pieces = {}
    for kind, k in kinds.items():
        structure = Embedding.from_dict(k["embedding"]).structure(problem, graph)
        unit = psi_star(problem, structure, rho)
        variants = {"even": (place_pieces(problem, structure, rho, None), None), "level": (place_pieces(problem, structure, rho, unit), None)}
        for lf in level_factors:
            variants[f"lpall@{lf:g}"] = resplit(problem, structure, graph, S[groups["all"]], rho, lf)
            variants[f"lphalf@{lf:g}"] = resplit(problem, structure, graph, S[groups["half_a"]], rho, lf)
            variants[f"lpbound@{lf:g}"] = resplit(problem, structure, graph, None, rho, lf)
        pieces[kind] = (structure, unit, variants)

    # the numbers
    rows, held, over = [], [], []
    for kind, (structure, unit, variants) in pieces.items():
        for name, (prog, _) in variants.items():
            psi = prog.psi(rho)
            need = {g: needs_at_states(problem, structure, graph, prog, S[idx]).max(axis=0) for g, idx in groups.items() if len(idx)}
            bound = float(bound_needs(problem, structure, graph, prog).max())
            row = {"embedding": kind, "split": name, "psi": psi, "need_all/kappa_psi": float(need["all"].max()) / (kappa * psi),
                   "bound/kappa_psi": bound / (kappa * psi)}
            for tau in taus:
                row[f"psi_eff@t{tau:g}"] = max(psi, float(need["all"].max()) / (tau * kappa))
                row[f"psi_eff_free@t{tau:g}"] = max(psi, bound / (tau * kappa))
            rows.append(row)
            held.append({"embedding": kind, "split": name, **{g: float(v.max()) / (kappa * psi) for g, v in need.items()}})
            over.append({"embedding": kind, "split": name, **{g: int((v > taus[0] * kappa * psi).sum()) for g, v in need.items()}})

    # gains against the standard embedding: with its even split (what the emulator does today) and with its own best split (equal footing)
    ref_even = next(r for r in rows if r["embedding"] == "standard" and r["split"] == "even")
    ref_best = next(r for r in rows if r["embedding"] == "standard" and r["split"].startswith("lpall@"))
    psi_even_std = ref_even["psi"]
    for row in rows:
        row["objective_gain"] = psi_even_std / row["psi"]
        for tau in taus:
            t = f"t{tau:g}"
            row[f"gain@{t}"] = ref_even[f"psi_eff@{t}"] / row[f"psi_eff@{t}"]
            row[f"gain_vs_std_best@{t}"] = ref_best[f"psi_eff@{t}"] / row[f"psi_eff@{t}"]
            row[f"gain_free@{t}"] = ref_even[f"psi_eff@{t}"] / row[f"psi_eff_free@{t}"]
    keep = ["embedding", "split", "psi", "need_all/kappa_psi", "bound/kappa_psi", "objective_gain"] + \
           [f"{c}@t{tau:g}" for tau in taus for c in ("psi_eff", "gain", "gain_vs_std_best", "psi_eff_free", "gain_free")]
    rep.table(pd_frame(rows)[keep],
              "A. The chain tax over all reference states (not the random ones). psi = largest piece; need_all/kappa_psi = the largest bond any chain needs at any of the "
              "states, in units of kappa*psi (<= t: no range is lost at margin 1/t); bound/kappa_psi = the same for the state-free bound (no states needed); "
              "psi_eff@t = max(psi, need/(t*kappa)) = the range that must be covered; objective_gain = psi of the standard's even split / psi (what psi_star alone "
              "promises); gain@t = the standard's even-split psi_eff / psi_eff (what is left once chains must hold); gain_vs_std_best@t = the same against the standard's "
              "own best split (lpall@1), equal footing; psi_eff_free / gain_free = with the bound instead of the real need (what a method that knows no states can promise)")
    rep.table(pd_frame(held),
              "B. The need per state group, in units of kappa * psi (the most the chain range allows; at margin 1/t a chain is safe if this is <= t, "
              f"i.e. <= {taus[0]:g}). lpall sees 'all', lphalf sees half_a and is tested on half_b, lpbound sees nothing, even / level see nothing")
    rep.table(pd_frame(over), f"C. The number of chains whose need exceeds {taus[0]:g} * kappa * psi (they would force a larger range), per state group")

    return _real_checks(D, ctx, inst, kinds, st, pieces, problem, S, groups, rep)


def pd_frame(rows: list):
    import pandas as pd
    return pd.DataFrame(rows)


def _real_checks(D, ctx, inst, kinds, st, pieces, problem, S, groups, rep) -> bool:
    rho, graph = ctx.ratios.rho, ctx.hw.graph
    results = []

    def check(name, cond):
        results.append(bool(cond))
        rep.say(f"[{'PASS' if cond else 'FAIL'}] {name}")

    rep.say("\nD. Checks of the re-splitting on the real embeddings")
    limit = float(max(abs(x) for x in ctx.hw.extended_j_range))
    for kind, (structure, unit, variants) in pieces.items():
        all_names = [n for n in variants if n.startswith("lpall@")]
        bound_name = next(n for n in variants if n.startswith("lpbound@"))
        prog, info = variants[all_names[0]]
        tol = 1e-6 * unit
        every = S[groups["all"]]

        # the rules, the LP against the level split and against the independent evaluator
        check(f"{kind}: sum rules and range hold ({info['n_pieces']} pieces, {info['n_rows']} LP rows)",
              check_programmed(problem, structure, prog, rho, tol=1e-6) == [])
        lp_max = needs_at_states(problem, structure, graph, prog, every).max()
        level_max = needs_at_states(problem, structure, graph, variants["level"][0], every).max()
        check(f"{kind}: over all states the LP's worst need ({lp_max:.4g}) is not above the level split's ({level_max:.4g}) [level factor 1 only]",
              all_names[0] != "lpall@1" or lp_max <= level_max + tol)
        check(f"{kind}: the LP's own optimum t ({info['t_star']:.4g}) equals the evaluator's worst need ({lp_max:.4g})", abs(lp_max - info["t_star"]) <= tol)

        # the state-free bound: its LP agrees with the evaluator, and it covers the real need of every split at every state, chain by chain
        free_prog, free_info = variants[bound_name]
        free_max = bound_needs(problem, structure, graph, free_prog).max()
        check(f"{kind}: the state-free LP's optimum ({free_info['t_star']:.4g}) equals the bound of its pieces ({free_max:.4g})", abs(free_max - free_info["t_star"]) <= tol)
        covered = all(np.all(needs_at_states(problem, structure, graph, p, every).max(axis=0) <= bound_needs(problem, structure, graph, p) + tol)
                      for p in (variants["level"][0], prog, free_prog))
        check(f"{kind}: the state-free bound covers the real need of every chain at every state (level, lpall, lpbound)", covered)

        # the independent chain-stability routine of demonstration.py agrees with the evaluator (chains of up to 8 qubits)
        rs = Resplitter(ctx.ratios, st.variables, st.S[groups["all"]], float(all_names[0].split("@")[1]))
        embedded = rs(inst.bqm, kinds[kind]["embedding"], graph, 1.0)
        ideal = D.IsingArrays.from_bqm(embedded)
        own, is_chain = D._ownership(ideal, kinds[kind]["embedding"], st.variables)
        pm = D.ProgrammedModel(None, st.variables, own, ideal, ideal, 1.0, is_chain, limit)
        ref = D.chain_stability(pm, st, indices=groups["best4"], vectors=True)
        mine = needs_at_states(problem, structure, graph, rs.pieces(inst.bqm, kinds[kind]["embedding"], graph)[2], S[groups["best4"]]).max(axis=0)
        by_label = {pm.variables[v]: x for v, x in zip(ref["chain_vars"], ref["need_vec"])}
        short = [i for i, ch in enumerate(structure.chains) if 2 <= len(ch) <= 8]
        worst = max((abs(by_label[problem.variables[i]] - mine[i]) for i in short), default=0.0)
        check(f"{kind}: needs agree with D.chain_stability on {len(short)} chains of 2..8 qubits (largest difference {worst:.3g})", worst <= tol)
        check(f"{kind}: with intact chains the re-split model has exactly the logical energy", D.intact_chains_ok(inst, kinds[kind]["embedding"], embedded))
    rep.say(f"\n{sum(results)} of {len(results)} checks passed")
    return all(results)


def sampler_part(D, ctx, inst, kinds: dict, st, prof: dict, out, rep, taus: tuple, level_factors: tuple, n_train: int, rungs: tuple) -> None:
    """The emulator at the DAC bits of the profile. Every arm has iso-stability strengths = the bond its chains need / tau, with the
    need taken from what the method knows:
      references (std_even, std_level, our level split): the 4 best feasible states (the bench's oracle; the most favourable to them)
      lpall:   all states, split trained on all of them (a ceiling: it has seen the states it is tested on)
      lphalf:  half_a, split trained on half_a (the other half is unseen)
      lpbound: no states at all, split and strengths from the state-free bound (a real method)"""
    import pandas as pd

    bprof = D.bench_profile(prof)
    dac = prof["dac_bits"][0]
    graph, rho = ctx.hw.graph, ctx.ratios.rho
    groups = group_indices(st, n_train)
    train_rows = {"lpall": groups["all"], "lphalf": groups["half_a"], "lpbound": None}

    refs = [a for a in D.bench_arms(kinds, prof) if a.rule == "oracle" and a.tau in taus]
    D.add_bench_programs(ctx, inst, kinds, st, refs, bprof)
    models = {a.name: D.programmed_model(ctx, inst, kinds, a, dac, bprof) for a in refs}
    std_factor = D.programmed_model(ctx, inst, kinds, D.Arm("standard", "standard", None, None), dac, bprof).factor
    arms, basis = list(refs), {a.name: "best4 states" for a in refs}

    for tau in taus:
        for kind in kinds:
            label = "std" if kind == "standard" else kind
            for variant, rows in train_rows.items():
                for lf in level_factors:
                    key = f"{variant}:{kind}:{tau:g}:{lf:g}"
                    rs = Resplitter(ctx.ratios, st.variables, None if rows is None else st.S[rows], lf)
                    ctx.builders[key] = rs
                    arm = D.Arm(f"{label}_{variant}{lf:g}@t{tau:g}", kind, "level", None, "oracle", tau=tau, variant=key)
                    problem, structure, prog, info = rs.pieces(inst.bqm, kinds[kind]["embedding"], graph)
                    if rows is None:
                        need = bound_needs(problem, structure, graph, prog)
                    else:
                        need = needs_at_states(problem, structure, graph, prog, in_problem_order(problem, st.variables, st.S[rows])).max(axis=0)
                    psi = prog.psi(rho)
                    strengths = dict(zip(problem.variables, D.margin_strengths(need, psi, tau, prof["bench_floor"]).tolist()))
                    kinds[kind]["programs"][arm.key] = {"psi": psi, "psi_star": info["unit"], "chain_strength": max(strengths.values()),
                                                        "chain_strengths": strengths, "max_load": max(prog.qubit_loads().values()), "intact_ok": True}
                    models[arm.name] = D.programmed_model(ctx, inst, kinds, arm, dac, bprof)
                    arms.append(arm)
                    basis[arm.name] = "no states (bound)" if rows is None else f"{len(rows)} states"

    # what each arm programs
    out_rows = []
    for arm in arms:
        pm = models[arm.name]
        stability = D.chain_stability(pm, st)
        fid = D.fidelity(pm, st)
        out_rows.append({"arm": arm.name, "strengths_from": basis[arm.name], "scale_vs_std": pm.factor / std_factor,
                         "needed_fraction": stability["needed_fraction"], "lam_max": stability["lam_max"], "n_unstable": stability["n_unstable"],
                         "rank_opt": fid["rank_opt"], "n_pref_infeasible": fid["n_preferred_infeasible"]})
    rep.table(pd.DataFrame(out_rows),
              f"E. What each arm programs at {dac} DAC bits (no sampler). scale_vs_std = programmed scale / the standard's; needed_fraction = the bond the "
              "worst chain needs at the best state / the device's chain limit (the strengths of the lp arms were set from the states named in strengths_from); "
              "lam_max > 1: some chain breaks at the best state; rank_opt / n_pref_infeasible = 1 / 0 is a faithful landscape")

    # the ladder (L3: chains free, no DAC; L4: with the DAC; L5: the full emulator)
    path = out / "resplit_rows.jsonl"
    path.unlink(missing_ok=True)
    for seed in range(prof["seeds"]):
        for arm in arms:
            for rung in rungs:
                D.append_jsonl(path, D.bench_run(ctx, inst, kinds, arm, models[arm.name], st, rung, seed, prof))
            print(f"      seed {seed} {arm.name}")
    R = pd.DataFrame(D.read_jsonl(path))

    # do we program what we think we program? the emulator's own scale factor against the one of the model computed here
    ours = pd.DataFrame([{"arm": name, "scale_ours": m.factor} for name, m in models.items()])
    both = R[R["rung"] != "L1"].merge(ours, on="arm")
    rel = (both["scale_factor"] - both["scale_ours"]).abs() / both["scale_ours"]
    rep.say(f"\n[{'PASS' if len(both) and (rel < 1e-9).all() else 'FAIL'}] the emulator's reported scale factor equals the model computed here in every run "
            f"({len(both)} runs, largest relative difference {float(rel.max()):.1e}; the emulator called the swapped embed_bqm in every run, or the run would have stopped)")
    order = [a.name for a in arms]
    wide = R.pivot_table(index="arm", columns="rung", values="raw_good10_pct", aggfunc="mean").reindex(order)
    summary = wide.add_prefix("good10_")
    L = R[R["rung"] == rungs[-1]].groupby("arm").agg(opt=("raw_opt_pct", "mean"), feasible=("raw_feasible_pct", "mean"), intact=("raw_intact_pct", "mean"),
                                                    n_unique=("raw_n_unique", "mean"), after_good10=("both_good10_pct", "mean"),
                                                    after_opt=("both_opt_pct", "mean")).reindex(order)
    rep.table(pd.concat([summary, L], axis=1).reset_index(),
              f"F. The results (mean over {prof['seeds']} seeds, % of reads, {dac} DAC bits). good10_L3 = chains free, no DAC; good10_L4 = with the DAC; "
              f"good10_L5 = the full emulator. The last columns are for {rungs[-1]}: opt, feasible, intact (reads without a broken chain), "
              "n_unique, and the good reads and optimal reads after both descents")


def reading_guide(rep, taus: tuple) -> None:
    rep.say(f"""
Reading guide
  * Table A, the objective. objective_gain is what psi_star promises. gain@t is what is left once every chain must hold with margin 1/t.
    The lpall rows are the floor (the best any split can do over these states); lphalf shows what a split trained on half the states does on
    the other half (table B, column half_b); lpbound is the state-free method (no states, only the bound).
      - gain_vs_std_best@t of our lpall rows is the honest gain at equal footing (both embeddings split as well as possible).
      - gain_free@t of our lpbound rows is what a method that knows no states can promise.
    If these stay well above 1 the embedding is worth having, but they are lower than objective_gain: the objective should be psi_eff
    = max(psi_star, need / (t * kappa)) and not psi_star.
  * Table B / C: lphalf must be close to lpall on half_b for the training-state idea to work; lpbound must cover every group (its need can
    never exceed its bound, which is checked in D).
  * Table E / F: the arms in the emulator. lpall is a ceiling, lphalf and lpbound are the realistic ones. Compare good10_L4 / L5 and the
    after-descent columns with std_even_oracle, std_level_oracle and the embedding's level oracle at the same tau; check intact and
    n_unique (an arm whose reads collapse onto a few states is lying about its landscape).
  * Tau values used: {', '.join(f'{t:g}' for t in taus)}.""")


if __name__ == "__main__":
    try:
        from . import demonstration as D
    except ImportError:
        import demonstration as D

    # ---- WHAT TO DO ----------------------------------------------------------------------------------------------------
    STEPS = dict(
        checks=True,        # the LP, the bound and the evaluator on hand-made cases (seconds, no emulator)
        study=True,         # sampler-free: the chain tax, generalisation, the state-free bound, checks on the real embeddings (a minute)
        sampler=True,       # the emulator on the references and the re-split arms (minutes)
    )

    # ---- SETTINGS of this test; every other key is a profile key (D.show_settings lists them) --------------------------
    FULL = False                              # False: the quick profile and the embeddings the bench froze in out/quick
    TAUS = (0.7, 0.5)                         # safety margins 1 / tau of the iso-stability arms
    LEVEL_FACTORS = (1.0, 1.25, 1.5, 2.0)     # study: the pieces may be this multiple of psi_star (1 = the embedding's own best scale)
    SAMPLER_LEVEL_FACTORS = (1.0, 1.5)        # the same, for the arms that run in the emulator (each one adds 3 arms per tau and embedding)
    N_TRAIN = 8                               # the first N_TRAIN feasible states form the group 'train' (table B)
    RUNGS = ("L3", "L4", "L5")                # chains free without DAC / with DAC / full emulator
    PROFILE = dict(dac_bits=(5,), seeds=3, num_reads=1000, bench_taus=TAUS)

    if STEPS["checks"]:
        _checks()

    if STEPS["study"] or STEPS["sampler"]:
        profile, prof = D.make_profile(FULL, PROFILE)
        out = D.HERE / "out" / profile
        out.mkdir(parents=True, exist_ok=True)
        ctx = D.make_context(prof)
        for case in prof["cases"]:
            for formulation in prof["formulations"]:
                for encoding in prof["encodings"]:
                    for precision in prof["mw_precisions"]:
                        inst = D.build_instance(case, formulation, encoding, precision, prof)
                        kinds = D.frozen_kinds(inst, ctx, D.bench_profile(prof), out)
                        st = D.logical_states(inst, prof)
                        rep = D.Report(out / "resplit_report.txt")
                        rep.say(f"=== re-splitting test: {inst.key}, {prof['dac_bits'][0]} DAC bits, taus {TAUS} ===")
                        if STEPS["study"]:
                            study(D, ctx, inst, kinds, st, rep, TAUS, LEVEL_FACTORS, N_TRAIN)
                        if STEPS["sampler"]:
                            sampler_part(D, ctx, inst, kinds, st, prof, out, rep, TAUS, SAMPLER_LEVEL_FACTORS, N_TRAIN, RUNGS)
                        reading_guide(rep, TAUS)
                        rep.save()