"""r1: core of the range_embedding package: data types and the range evaluator in one file.

Types (formerly r0)
  Ratios         rho = field range / coupler range, kappa = chain range / coupler range
  LogicalProblem the Ising problem (h, J) in a fixed integer indexing
  Embedding      chains of hardware qubits, one per logical variable (plain dict at the boundary)
  Structure      numbers read off an embedding (chain lengths, coupler multiplicities)

Evaluator (formerly r1), pure functions, no search
  psi_star, leximin_key       best achievable largest coefficient, and the finer sorted-ratio comparison
  demands, meets_level        what a level M asks of an embedding
  level_ladder                the levels where some demand changes (the aggressiveness knob)
  min_chain_length_bound      cheap necessary condition on chain lengths
  piece_sizes, dynamic_range  sizes of the programmed pieces and D, even split vs level procedure
  even_split_qubit_loads      per-qubit load when every coefficient is split evenly

Depends only on numpy and networkx. The emulator's Hardware object is read by attribute name, never imported.
Run this file directly to execute the checks at the bottom.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

import networkx as nx
import numpy as np


class EmbeddingError(ValueError):
    pass


# ---------------------------------------------------------------------------------------------- ratios
@dataclass(frozen=True)
class Ratios:
    """rho = field range / coupler range, kappa = chain-coupler range / coupler range (defaults: Advantage2-like)."""
    rho: float = 4.0
    kappa: float = 2.0

    @classmethod
    def from_hardware(cls, hw) -> "Ratios":
        """Reads h_range, j_range and extended_j_range from any object that has them (e.g. the emulator's Hardware)."""
        j_max = max(abs(x) for x in hw.j_range)
        h_max = max(abs(x) for x in hw.h_range)
        c_max = max(abs(x) for x in getattr(hw, "extended_j_range", hw.j_range))
        return cls(rho=h_max / j_max, kappa=c_max / j_max)


# ---------------------------------------------------------------------------------------- logical problem
@dataclass(frozen=True, eq=False)
class LogicalProblem:
    """Ising problem H = sum_i h_i s_i + sum_(i,j) J_ij s_i s_j with variables indexed 0..n-1."""
    variables: tuple          # original labels, position = index
    h: np.ndarray             # (n,)
    edges: np.ndarray         # (m, 2) int, edges[:, 0] < edges[:, 1], sorted
    J: np.ndarray             # (m,)

    @classmethod
    def from_dicts(cls, h: dict, J: dict, variables=None, drop_zero: bool = True) -> "LogicalProblem":
        if variables is None:
            seen = dict.fromkeys(h)                    # first-seen order, deterministic
            for a, b in J:
                seen.setdefault(a)
                seen.setdefault(b)
            variables = tuple(seen)
        index = {v: i for i, v in enumerate(variables)}
        h_arr = np.array([float(h.get(v, 0.0)) for v in variables])

        # (a, b) and (b, a) are the same coupling, so they are summed
        merged: dict = {}
        for (a, b), val in J.items():
            i, j = index[a], index[b]
            if i == j:
                raise ValueError(f"self-coupling on {a!r} is not an Ising coupling")
            key = (min(i, j), max(i, j))
            merged[key] = merged.get(key, 0.0) + float(val)

        keys = sorted(k for k, v in merged.items() if v != 0.0 or not drop_zero)
        edges = np.array(keys, dtype=int).reshape(-1, 2)
        J_arr = np.array([merged[k] for k in keys], dtype=float)
        return cls(tuple(variables), h_arr, edges, J_arr)

    @classmethod
    def from_bqm(cls, bqm) -> "LogicalProblem":
        spin = bqm.change_vartype("SPIN", inplace=False)
        return cls.from_dicts(dict(spin.linear), {(u, v): b for (u, v), b in spin.quadratic.items()},
                              variables=tuple(spin.variables))

    @property
    def n(self) -> int:
        return len(self.variables)

    @property
    def m(self) -> int:
        return len(self.J)

    @cached_property
    def index(self) -> dict:
        return {v: i for i, v in enumerate(self.variables)}

    @cached_property
    def incident(self) -> list:
        """For every variable, the array of edge indices that touch it."""
        inc = [[] for _ in range(self.n)]
        for k, (a, b) in enumerate(self.edges):
            inc[a].append(k)
            inc[b].append(k)
        return [np.array(x, dtype=int) for x in inc]

    def graph(self) -> nx.Graph:
        g = nx.Graph()
        g.add_nodes_from(range(self.n))
        g.add_edges_from((int(a), int(b)) for a, b in self.edges)
        return g

    def smallest_coefficient(self) -> float:
        """Smallest nonzero |h_i| or |J_ij| (c_min of the report)."""
        vals = np.concatenate([np.abs(self.h), np.abs(self.J)])
        vals = vals[vals > 0]
        return float(vals.min()) if len(vals) else 0.0


# ------------------------------------------------------------------------------------------------ structure
@dataclass(frozen=True, eq=False)
class Structure:
    """What the evaluator needs from an embedding, aligned with the indexing of a LogicalProblem."""
    chains: tuple             # per variable index: tuple of qubits
    lengths: np.ndarray       # (n,) int, l_i
    multiplicity: np.ndarray  # (m,) int, m_ij for every logical edge
    couplers: list            # per logical edge: list of (u, v), u in chain of edges[k,0], v in chain of edges[k,1]

    @property
    def n_qubits(self) -> int:
        return int(self.lengths.sum())

    @property
    def mean_length(self) -> float:
        return float(self.lengths.mean()) if len(self.lengths) else 0.0

    @property
    def max_length(self) -> int:
        return int(self.lengths.max()) if len(self.lengths) else 0


def _couplers_per_edge(problem: LogicalProblem, chains: dict, graph: nx.Graph) -> list:
    """For every logical edge the hardware couplers between its two chains. Assumes chains are disjoint."""
    owner = {q: i for i, v in enumerate(problem.variables) for q in chains[v]}
    edge_id = {(int(a), int(b)): k for k, (a, b) in enumerate(problem.edges)}
    found = [[] for _ in range(problem.m)]

    for u, i in owner.items():
        for v in graph.neighbors(u):
            j = owner.get(v)
            # j == i is a coupler inside a chain; j < i is counted from the other end, so every coupler is seen once
            if j is None or j <= i:
                continue
            k = edge_id.get((i, j))
            if k is not None:
                found[k].append((u, v))
    return found


# ------------------------------------------------------------------------------------------------ embedding
@dataclass(frozen=True, eq=False)
class Embedding:
    """chains[variable] = tuple of hardware qubits. Same dict format the emulator already uses."""
    chains: dict

    @classmethod
    def from_dict(cls, d: dict) -> "Embedding":
        return cls({v: tuple(c) for v, c in d.items()})

    def to_dict(self) -> dict:
        return {v: list(c) for v, c in self.chains.items()}

    @property
    def n_qubits(self) -> int:
        return sum(len(c) for c in self.chains.values())

    def check(self, problem: LogicalProblem, graph: nx.Graph) -> list:
        """Returns a list of human-readable problems; an empty list means the embedding is valid."""
        errors = []

        missing = [v for v in problem.variables if v not in self.chains]
        if missing:
            errors.append(f"no chain for variables {missing[:5]}")
        extra = [v for v in self.chains if v not in problem.index]
        if extra:
            errors.append(f"chains for unknown variables {extra[:5]}")
        if missing:
            return errors                       # nothing below makes sense without a chain per variable

        owner: dict = {}
        for v in problem.variables:
            chain = self.chains[v]
            if len(chain) == 0:
                errors.append(f"empty chain for {v!r}")
            if len(set(chain)) != len(chain):
                errors.append(f"chain of {v!r} repeats a qubit")
            for q in chain:
                if q not in graph:
                    errors.append(f"qubit {q!r} of chain {v!r} is not in the hardware graph")
                elif q in owner and owner[q] != v:
                    errors.append(f"qubit {q!r} is used by both {owner[q]!r} and {v!r}")
                else:
                    owner[q] = v
        if errors:
            return errors

        for v in problem.variables:
            if not nx.is_connected(graph.subgraph(self.chains[v])):
                errors.append(f"chain of {v!r} is not connected")

        found = _couplers_per_edge(problem, self.chains, graph)
        for k, (a, b) in enumerate(problem.edges):
            if not found[k]:
                errors.append(f"logical edge ({problem.variables[a]!r}, {problem.variables[b]!r}) has no coupler")
        return errors

    def assert_valid(self, problem: LogicalProblem, graph: nx.Graph) -> None:
        errors = self.check(problem, graph)
        if errors:
            raise EmbeddingError("; ".join(errors[:5]) + (f" (+{len(errors) - 5} more)" if len(errors) > 5 else ""))

    def structure(self, problem: LogicalProblem, graph: nx.Graph, validate: bool = True) -> Structure:
        if validate:
            self.assert_valid(problem, graph)
        chains = tuple(tuple(self.chains[v]) for v in problem.variables)
        found = _couplers_per_edge(problem, self.chains, graph)
        return Structure(
            chains=chains,
            lengths=np.array([len(c) for c in chains], dtype=int),
            multiplicity=np.array([len(f) for f in found], dtype=int),
            couplers=found,
        )


_EPS = 1e-12


def _ceil(x: np.ndarray) -> np.ndarray:
    """Integer ceiling that ignores float noise (2.0000000000001 -> 2, not 3)."""
    return np.ceil(np.asarray(x, dtype=float) * (1.0 - _EPS)).astype(int)


def _max(a: np.ndarray) -> float:
    return float(a.max()) if len(a) else 0.0


# ------------------------------------------------------------------------------------ psi_star and ratios
def coefficient_ratios(problem: LogicalProblem, structure: Structure, rho: float):
    """r_edge = |J|/m per logical edge, r_spin = |h|/(rho * l) per spin. Their maximum is psi_star."""
    r_edge = np.abs(problem.J) / structure.multiplicity
    r_spin = np.abs(problem.h) / (rho * structure.lengths)
    return r_edge, r_spin


def psi_star(problem: LogicalProblem, structure: Structure, rho: float) -> float:
    r_edge, r_spin = coefficient_ratios(problem, structure, rho)
    return max(_max(r_edge), _max(r_spin))


def leximin_key(problem: LogicalProblem, structure: Structure, rho: float) -> np.ndarray:
    """All ratios sorted in decreasing order. Smaller is better, compared lexicographically."""
    r_edge, r_spin = coefficient_ratios(problem, structure, rho)
    return np.sort(np.concatenate([r_edge, r_spin]))[::-1]


def leximin_compare(a: np.ndarray, b: np.ndarray, rel_tol: float = 1e-9) -> int:
    """-1 if a is better (smaller) than b, +1 if worse, 0 if equal within tolerance."""
    for x, y in zip(a, b):
        if abs(x - y) > rel_tol * max(abs(x), abs(y), 1e-300):
            return -1 if x < y else 1
    return 0


def top_offenders(problem: LogicalProblem, structure: Structure, rho: float, k: int = 5) -> list:
    """The k coefficients that currently sit highest, with what would reduce each one."""
    r_edge, r_spin = coefficient_ratios(problem, structure, rho)
    rows = []
    for e, r in enumerate(r_edge):
        a, b = problem.edges[e]
        rows.append({"kind": "coupling", "name": (problem.variables[a], problem.variables[b]), "ratio": float(r),
                     "value": float(problem.J[e]), "couplers": int(structure.multiplicity[e])})
    for i, r in enumerate(r_spin):
        rows.append({"kind": "field", "name": problem.variables[i], "ratio": float(r),
                     "value": float(problem.h[i]), "qubits": int(structure.lengths[i])})
    rows.sort(key=lambda x: -x["ratio"])
    return rows[:k]


# ---------------------------------------------------------------------------------------- demands, levels
def demands(problem: LogicalProblem, level: float, rho: float):
    """d[e] couplers needed by every logical edge and t[i] qubits needed by every spin so that all pieces are <= level."""
    d = np.maximum(1, _ceil(np.abs(problem.J) / level))
    t = np.maximum(1, _ceil(np.abs(problem.h) / (rho * level)))
    return d, t


def meets_level(problem: LogicalProblem, structure: Structure, level: float, rho: float) -> bool:
    d, t = demands(problem, level, rho)
    return bool(np.all(structure.multiplicity >= d) and np.all(structure.lengths >= t))


def top_level(problem: LogicalProblem, rho: float) -> float:
    """Highest rung of the ladder: the largest coefficient itself (nothing needs dividing)."""
    return max(_max(np.abs(problem.J)), _max(np.abs(problem.h)) / rho)


def level_floor(problem: LogicalProblem, rho: float) -> float:
    """Lowest sensible level: 2*c_min, so that no piece of a divided coefficient falls below the smallest coefficient.
    Fields are divided by rho on the common scale, hence the division by min(1, rho)."""
    return 2.0 * problem.smallest_coefficient() / min(1.0, rho)


def level_ladder(problem: LogicalProblem, rho: float, floor: float | None = None, max_pieces: int = 64) -> np.ndarray:
    """Levels at which some demand changes, from the top rung down to the floor (descending, no duplicates).
    These are a/k for every coefficient a (fields divided by rho) and k = 1..max_pieces."""
    lo = level_floor(problem, rho) if floor is None else floor
    hi = top_level(problem, rho)

    sizes = np.concatenate([np.abs(problem.J), np.abs(problem.h) / rho])
    sizes = sizes[sizes > 0]

    cands = []
    for a in sizes:
        k = np.arange(1, max_pieces + 1)
        vals = a / k
        cands.append(vals[(vals >= lo * (1 - 1e-9)) & (vals <= hi * (1 + 1e-9))])
    if not cands:
        return np.zeros(0)

    vals = np.sort(np.concatenate(cands))[::-1]
    keep = np.concatenate([[True], np.abs(np.diff(vals)) > 1e-9 * vals[:-1]])   # drop numerically equal levels
    return vals[keep]


def min_chain_length_bound(problem: LogicalProblem, d: np.ndarray, t: np.ndarray, max_degree: int) -> np.ndarray:
    """Necessary lower bound on every chain length. A connected chain of l qubits has at most (delta-2)*l + 2
    couplers leaving it, and spin i needs sum_j d_ij of them. Also at least t_i. Ignores the chip's geometry."""
    if max_degree <= 2:
        raise ValueError("max_degree must be larger than 2")
    out = np.zeros(problem.n)
    np.add.at(out, problem.edges[:, 0], d)
    np.add.at(out, problem.edges[:, 1], d)
    by_degree = _ceil((out - 2.0) / (max_degree - 2.0))
    return np.maximum.reduce([np.ones(problem.n, dtype=int), t, by_degree])


# ----------------------------------------------------------------------------------- pieces and dynamic range
def piece_sizes(problem: LogicalProblem, structure: Structure, rho: float, level: float | None = None) -> dict:
    """Size of the equal pieces each coefficient is divided into.
    level=None : standard even split over every coupler of the pair / every qubit of the chain
    level=M    : level procedure, a coefficient only gets as many pieces as M demands (needs the embedding to meet M)"""
    if level is None:
        j_count, h_count = structure.multiplicity, structure.lengths
    else:
        d, t = demands(problem, level, rho)
        if not (np.all(structure.multiplicity >= d) and np.all(structure.lengths >= t)):
            raise ValueError(f"embedding does not meet level {level}: psi_star is {psi_star(problem, structure, rho)}")
        j_count, h_count = d, t

    return {"j_count": j_count, "h_count": h_count,
            "j_piece": np.abs(problem.J) / j_count, "h_piece": np.abs(problem.h) / h_count}


def dynamic_range(pieces: dict, rho: float, kappa: float, f: float = 1.0) -> dict:
    """Largest and smallest nonzero piece and the resulting D, with J_F = f * Psi.
    D_raw  : fields and couplers on their raw scale, as in the report (J_F included in the numerator)
    D_norm : fields divided by rho and J_F by kappa, i.e. each class measured against its own hardware range"""
    jp, hp = pieces["j_piece"], pieces["h_piece"]

    psi = max(_max(jp), _max(hp) / rho)
    j_f = f * psi

    nz_j, nz_h = jp[jp > 0], hp[hp > 0]
    if len(nz_j) + len(nz_h) == 0:
        return {"psi": psi, "J_F": j_f, "D_raw": float("nan"), "D_norm": float("nan")}

    min_raw = min(nz_j.min() if len(nz_j) else np.inf, nz_h.min() if len(nz_h) else np.inf)
    min_norm = min(nz_j.min() if len(nz_j) else np.inf, nz_h.min() / rho if len(nz_h) else np.inf)
    max_raw = max(_max(jp), _max(hp), j_f)
    max_norm = max(psi, j_f / kappa)

    return {"psi": psi, "J_F": j_f, "D_raw": max_raw / min_raw, "D_norm": max_norm / min_norm,
            "smallest_piece": float(min_raw), "largest_piece": float(max_raw)}


# ---------------------------------------------------------------------------------------------- chain load
def even_split_qubit_loads(problem: LogicalProblem, structure: Structure) -> dict:
    """load[u] = |h_u| + sum of |J_uv| over the problem couplers of qubit u, when everything is split evenly."""
    load: dict = {}
    for i, chain in enumerate(structure.chains):
        for q in chain:
            load[q] = abs(problem.h[i]) / structure.lengths[i]

    for k, pairs in enumerate(structure.couplers):
        piece = abs(problem.J[k]) / structure.multiplicity[k]
        for u, v in pairs:
            load[u] += piece
            load[v] += piece
    return load


# ----------------------------------------------------------------------------------------------- summary
def evaluate(problem: LogicalProblem, structure: Structure, ratios: Ratios, level: float | None = None,
             f: float = 1.0) -> dict:
    """One flat dict of the static metrics. The level procedure is evaluated at `level`, default psi_star itself."""
    psi = psi_star(problem, structure, ratios.rho)
    lvl = psi if level is None else level

    even = dynamic_range(piece_sizes(problem, structure, ratios.rho), ratios.rho, ratios.kappa, f)
    capped = dynamic_range(piece_sizes(problem, structure, ratios.rho, lvl), ratios.rho, ratios.kappa, f)
    loads = even_split_qubit_loads(problem, structure)

    return {
        "n_qubits": structure.n_qubits,
        "mean_chain_length": structure.mean_length,
        "max_chain_length": structure.max_length,
        "psi_star": psi,
        "level": lvl,
        "D_raw_even": even["D_raw"], "D_norm_even": even["D_norm"], "J_F_even": even["J_F"],
        "D_raw_capped": capped["D_raw"], "D_norm_capped": capped["D_norm"], "J_F_capped": capped["J_F"],
        "max_load_even": max(loads.values()) if loads else 0.0,
        "max_load_over_J_F_even": (max(loads.values()) / even["J_F"]) if loads and even["J_F"] > 0 else float("nan"),
    }


# ================================================================================================ checks
def _run_checks():
    results = []

    def section(title):
        print(f"\n=== {title} ===")


    def check(name, cond, detail=""):
        results.append(bool(cond))
        print(f"[{'PASS' if cond else 'FAIL'}] {name}" + (f"   ({detail})" if detail else ""))

    # ----------------------------------------------------------------------------------------------- hand case
    # Logical: two spins, J01 = 6, h0 = 8, h1 = 1.  Hardware: chain of spin 0 = {0,1}, chain of spin 1 = {2,3},
    # couplers (0,1), (2,3) inside the chains and (0,2), (1,3) between them.
    hw = nx.Graph([(0, 1), (2, 3), (0, 2), (1, 3)])
    prob = LogicalProblem.from_dicts({"a": 8.0, "b": 1.0}, {("a", "b"): 6.0})
    emb = Embedding.from_dict({"a": [0, 1], "b": [2, 3]})
    ratios = Ratios(rho=4.0, kappa=2.0)

    section("1. LogicalProblem")
    p2 = LogicalProblem.from_dicts({"x": 1.0}, {("x", "y"): 2.0, ("y", "x"): 3.0, ("y", "z"): 0.0})
    check("(x,y) and (y,x) are merged by summing", p2.m == 1 and p2.J[0] == 5.0, f"J={p2.J}")
    check("zero coupling is dropped", p2.m == 1)
    check("variables in first-seen order", p2.variables == ("x", "y", "z"), str(p2.variables))
    check("smallest coefficient", p2.smallest_coefficient() == 1.0)
    check("hand-case smallest coefficient is 1", prob.smallest_coefficient() == 1.0)
    try:
        LogicalProblem.from_dicts({}, {("x", "x"): 1.0})
        check("self-coupling rejected", False)
    except ValueError:
        check("self-coupling rejected", True)

    section("2. Embedding validity")
    check("hand embedding is valid", emb.check(prob, hw) == [], str(emb.check(prob, hw)))
    bad = {
        "missing chain": Embedding.from_dict({"a": [0, 1]}),
        "overlap": Embedding.from_dict({"a": [0, 1], "b": [1, 3]}),
        "disconnected chain": Embedding.from_dict({"a": [0, 3], "b": [2]}),
        "unknown qubit": Embedding.from_dict({"a": [0, 1], "b": [2, 99]}),
        "no coupler between chains": Embedding.from_dict({"a": [0], "b": [3]}),
    }
    for name, e in bad.items():
        errs = e.check(prob, hw)
        check(f"invalid detected: {name}", len(errs) > 0, errs[0] if errs else "no error found")
    try:
        bad["overlap"].assert_valid(prob, hw)
        check("assert_valid raises", False)
    except EmbeddingError:
        check("assert_valid raises", True)

    section("3. Structure")
    st = emb.structure(prob, hw)
    check("chain lengths", list(st.lengths) == [2, 2], str(st.lengths))
    check("multiplicity of (a,b) is 2", list(st.multiplicity) == [2], str(st.multiplicity))
    check("couplers between chains", sorted(st.couplers[0]) == [(0, 2), (1, 3)], str(st.couplers[0]))
    check("n_qubits, mean, max", st.n_qubits == 4 and st.mean_length == 2.0 and st.max_length == 2)

    section("4. Evaluator on the hand case (expected values worked out by hand)")
    psi = psi_star(prob, st, ratios.rho)
    check("psi_star = max(6/2, 8/(4*2), 1/(4*2)) = 3", np.isclose(psi, 3.0), f"got {psi}")
    key = leximin_key(prob, st, ratios.rho)
    check("leximin key is [3, 1, 0.125]", np.allclose(key, [3.0, 1.0, 0.125]), str(key))
    check("leximin compare: key beats a worse key", leximin_compare(key, np.array([3.0, 1.0, 0.5])) == -1)
    check("leximin compare: equal keys", leximin_compare(key, key.copy()) == 0)
    off = top_offenders(prob, st, ratios.rho, k=1)[0]
    check("top offender is the coupling (a,b)", off["kind"] == "coupling" and off["name"] == ("a", "b"), str(off))

    d3, t3 = demands(prob, 3.0, ratios.rho)
    check("demands at level 3: d=2, t=[1,1]", list(d3) == [2] and list(t3) == [1, 1], f"d={d3} t={t3}")
    check("meets level 3", meets_level(prob, st, 3.0, ratios.rho))
    check("does not meet level 2.9", not meets_level(prob, st, 2.9, ratios.rho))
    check("level equal to psi_star is met (float tolerance)", meets_level(prob, st, psi, ratios.rho))

    ladder = level_ladder(prob, ratios.rho)
    check("ladder is [6, 3, 2]", np.allclose(ladder, [6.0, 3.0, 2.0]), str(ladder))
    check("top level 6 and floor 2", top_level(prob, ratios.rho) == 6.0 and level_floor(prob, ratios.rho) == 2.0)

    d1, t1 = demands(prob, 1.0, ratios.rho)
    bound = min_chain_length_bound(prob, d1, t1, max_degree=4)
    check("length bound at level 1 with degree 4 is [2, 2]", list(bound) == [2, 2], str(bound))

    even = dynamic_range(piece_sizes(prob, st, ratios.rho), ratios.rho, ratios.kappa)
    cap = dynamic_range(piece_sizes(prob, st, ratios.rho, 3.0), ratios.rho, ratios.kappa)
    check("even split: D_raw = 4/0.5 = 8", np.isclose(even["D_raw"], 8.0), f"got {even['D_raw']}")
    check("even split: D_norm = 3/0.125 = 24", np.isclose(even["D_norm"], 24.0), f"got {even['D_norm']}")
    check("level 3: D_raw = 8/1 = 8", np.isclose(cap["D_raw"], 8.0), f"got {cap['D_raw']}")
    check("level 3: D_norm = 3/0.25 = 12", np.isclose(cap["D_norm"], 12.0), f"got {cap['D_norm']}")
    try:
        piece_sizes(prob, st, ratios.rho, 2.0)
        check("level 2 is refused (needs 3 couplers, has 2)", False)
    except ValueError:
        check("level 2 is refused (needs 3 couplers, has 2)", True)

    loads = even_split_qubit_loads(prob, st)
    check("even-split loads [7, 7, 3.5, 3.5]", np.allclose([loads[0], loads[1], loads[2], loads[3]], [7, 7, 3.5, 3.5]), str(loads))

    summary = evaluate(prob, st, ratios)
    print("evaluate():", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in summary.items()})

    # ------------------------------------------------------------------------------------ real hardware table
    section("5. Random embeddings on Zephyr (needs dwave_networkx and minorminer)")
    try:
        import dwave_networkx as dnx
        import minorminer
    except ImportError as exc:
        print(f"skipped: {exc}")
    else:
        graph = dnx.zephyr_graph(2, 3)
        max_deg = max(dict(graph.degree).values())
        print(f"hardware: {graph.number_of_nodes()} qubits, {graph.number_of_edges()} couplers, max degree {max_deg}")

        # synthetic OPF-like coefficients: J_ij = 225 k_i k_j, h_i = 675 k_i
        k = np.array([1, 2, 4, 8, 1, 2, 4, 3, 1, 2, 4, 8])
        h = {i: 675.0 * k[i] for i in range(12)}
        J = {(i, j): 225.0 * k[i] * k[j] for i in range(12) for j in range(i + 1, 12)}
        opf = LogicalProblem.from_dicts(h, J)

        rng = np.random.default_rng(0)
        rand = LogicalProblem.from_dicts({i: rng.normal() * 50 for i in range(8)},
                                         {(i, j): rng.normal() * 100 for i in range(8) for j in range(i + 1, 8)})

        for name, p in (("opf-like K12", opf), ("random K8", rand)):
            print(f"\n{name}: top level {top_level(p, ratios.rho):.1f}, floor {level_floor(p, ratios.rho):.1f}, "
                  f"ladder has {len(level_ladder(p, ratios.rho))} levels")
            print(f"{'seed':>4} {'q':>3} {'maxL':>4} {'psi*':>9} {'D_raw even':>10} {'D_raw cap':>9} {'D_norm even':>11} "
                  f"{'D_norm cap':>10} {'load/J_F':>8}")

            ok_all = True
            for seed in range(8):
                raw = minorminer.find_embedding(list(p.graph().edges), graph, random_seed=seed)
                e = Embedding.from_dict({p.variables[v]: c for v, c in raw.items()})
                errs = e.check(p, graph)
                ok_all &= not errs
                s = e.structure(p, graph)
                r = evaluate(p, s, ratios)

                # the two views must agree at every rung: "meets level M" <=> "psi_star <= M"
                psi_s = psi_star(p, s, ratios.rho)
                for lvl in level_ladder(p, ratios.rho):
                    ok_all &= meets_level(p, s, lvl, ratios.rho) == (psi_s <= lvl * (1 + 1e-9))

                # pieces must add back up to the logical coefficient (sum rules S1/S2)
                pc = piece_sizes(p, s, ratios.rho, psi_s)
                ok_all &= np.allclose(pc["j_piece"] * pc["j_count"], np.abs(p.J))
                ok_all &= np.allclose(pc["h_piece"] * pc["h_count"], np.abs(p.h))

                print(f"{seed:>4} {r['n_qubits']:>3} {r['max_chain_length']:>4} {r['psi_star']:>9.1f} "
                      f"{r['D_raw_even']:>10.1f} {r['D_raw_capped']:>9.1f} {r['D_norm_even']:>11.1f} "
                      f"{r['D_norm_capped']:>10.1f} {r['max_load_over_J_F_even']:>8.2f}")
            check(f"{name}: all embeddings valid, demand view agrees with psi_star, pieces sum back", ok_all)

    # ---------------------------------------------------------------------------------------------- summary
    print(f"\n{sum(results)} of {len(results)} checks passed")


if __name__ == "__main__":
    _run_checks()