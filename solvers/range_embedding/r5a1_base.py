"""r5a1: base template for coefficient-aware embedding by rip-up and reroute ("negotiated congestion").

HOW THE METHOD WORKS (read this first)
  A normal embedder finds chains by repeating one step: take a spin, throw its chain away, and build a new one that
  touches the chains of all its neighbours as cheaply as possible. Chains are ALLOWED TO OVERLAP while this goes on, but
  using a qubit that another chain already uses costs extra, and that extra price grows every round. Spins that can
  still find free qubits move there, spins that cannot keep paying, and after a few rounds the overlaps disappear and
  what is left is a valid embedding. This is the idea behind minorminer, and the reason it finds compact embeddings.

  What we add is that the numbers of the problem take part in the routing:
    1. DEMANDS. A coefficient that is too big for one coupler asks for several: for a level M, edge (i,j) needs
       d_ij(M) couplers between its chains and spin i needs t_i(M) qubits (r1.demands). After a chain is routed it is
       GROWN until the demands towards its neighbours are met.
    2. PRICES. A qubit costs alpha_i for spin i, and alpha_i is lower for heavy spins. Overlaps cost the same for
       everybody, so when two chains collide the heavy spin finds a detour cheaper: the long chains of a minimal
       embedding end up on the heavy spins.
    3. LEVEL LADDER INSIDE. The user never sets M. First a plain embedding is found (no division needed), then the
       level is lowered one rung below what was achieved, the existing chains are kept, and only the spins whose
       demands are now unmet are re-routed. The loop stops when it fails or runs out of qubits or time.

WHAT IS IN THIS FILE (the engines live in other files and only decide WHICH spin to re-route next and with what prices)
  Objective        the one scoring function every engine and test uses; verify() recomputes it from the programmed model
  VertexModel      chains that may overlap, with an occupancy count per qubit
  Router           builds one chain: cheapest tree to the neighbours (Dijkstra), then grows it to meet the demands
  EmbeddingEnv     reset / step / status around the three above (the interface a learned policy will also use)
  Engine           base class; RoundRobinEngine is the simplest reference engine
  anytime          the level ladder loop with a time limit; returns the best embedding and a quality-versus-time trace
  rounding_distortion   independent check on small problems: how much does rounding the programmed pieces to a DAC grid
                   distort the energies of all 2^n states (used only in the execution block, never by the search)

Run the checks at the bottom with `python r5a1_base.py` from this folder.
"""
from __future__ import annotations

import heapq
import itertools
import time
from dataclasses import dataclass, field, replace

import networkx as nx
import numpy as np

try:
    from .r1_core import (Embedding, LogicalProblem, Ratios, Structure, demands, dynamic_range, leximin_compare,
                          leximin_key, level_ladder, piece_sizes, psi_star, top_level)
    from .r3_seeds import Candidate, make_candidate
except ImportError:                                  # run directly as a script inside the package folder
    from r1_core import (Embedding, LogicalProblem, Ratios, Structure, demands, dynamic_range, leximin_compare,
                         leximin_key, level_ladder, piece_sizes, psi_star, top_level)
    from r3_seeds import Candidate, make_candidate


# ================================================================================================= objective
@dataclass(frozen=True, eq=False)
class Objective:
    """THE metric. Everything is a function of the problem definition and the embedding, nothing else.
    Search score: the sorted list of ratios |J|/m and |h|/(rho*l) (leximin, smaller is better), ties by fewer qubits.
    Its first entry is psi_star. The dynamic range D and the question 'did splitting create pieces smaller than the
    smallest original coefficient?' are reported next to it by record(), so we always see whether small coefficients
    get cut. The search itself never reads record(); verify() checks the formulas against the programmed model."""
    problem: LogicalProblem
    ratios: Ratios
    q_budget: int | None = None

    def psi(self, structure: Structure) -> float:
        return psi_star(self.problem, structure, self.ratios.rho)

    def key(self, structure: Structure) -> np.ndarray:
        return leximin_key(self.problem, structure, self.ratios.rho)

    def within_budget(self, structure: Structure) -> bool:
        return self.q_budget is None or structure.n_qubits <= self.q_budget

    def better(self, a: Structure, b: Structure) -> bool:
        c = leximin_compare(self.key(a), self.key(b))
        return c < 0 or (c == 0 and a.n_qubits < b.n_qubits)

    def record(self, structure: Structure, f: float = 1.0) -> dict:
        """psi_star, dynamic range of the standard even split and of the level procedure (at psi_star), and the
        'cut' flags: True if the smallest programmed piece is smaller than the smallest original coefficient."""
        P, r = self.problem, self.ratios
        psi = self.psi(structure)
        capped = dynamic_range(piece_sizes(P, structure, r.rho, psi), r.rho, r.kappa, f)
        even = dynamic_range(piece_sizes(P, structure, r.rho), r.rho, r.kappa, f)
        c_min = P.smallest_coefficient()
        small_capped = capped.get("smallest_piece", float("nan"))
        small_even = even.get("smallest_piece", float("nan"))
        return {"psi_star": psi, "n_qubits": structure.n_qubits, "c_min": c_min,
                "D_norm_capped": capped["D_norm"], "D_norm_even": even["D_norm"],
                "smallest_piece_capped": small_capped, "smallest_piece_even": small_even,
                "cut_small_capped": bool(small_capped < c_min * (1 - 1e-9)),
                "cut_small_even": bool(small_even < c_min * (1 - 1e-9))}

    def verify(self, graph: nx.Graph, cand: Candidate, tol: float = 1e-9) -> dict:
        """Independent check: build the programmed model with r2 (a different code path from r1's formulas), read the
        largest problem coefficient and the smallest piece straight off that model, and compare with the formulas."""
        import dimod
        try:
            from .r2_builder import build
        except ImportError:
            from r2_builder import build

        P, rho = self.problem, self.ratios.rho
        bqm = dimod.BinaryQuadraticModel.from_ising(
            {P.variables[i]: float(P.h[i]) for i in range(P.n)},
            {(P.variables[int(a)], P.variables[int(b)]): float(P.J[k]) for k, (a, b) in enumerate(P.edges)})
        model, _ = build(bqm, cand.embedding.to_dict(), graph, self.ratios, split="level")

        owner = {q: v for v, chain in cand.embedding.chains.items() for q in chain}
        h_pieces = [abs(x) for x in model.linear.values() if x != 0]
        j_pieces = [abs(x) for (u, v), x in model.quadratic.items() if owner[u] != owner[v] and x != 0]
        psi_model = max(max(j_pieces, default=0.0), max(h_pieces, default=0.0) / rho)
        smallest_model = min(h_pieces + j_pieces) if (h_pieces or j_pieces) else float("nan")

        rec = self.record(cand.structure)
        return {"psi_model": psi_model, "psi_formula": rec["psi_star"],
                "psi_agree": bool(abs(psi_model - rec["psi_star"]) <= tol * max(1.0, rec["psi_star"])),
                "smallest_model": smallest_model, "smallest_formula": rec["smallest_piece_capped"],
                "smallest_agree": bool(abs(smallest_model - rec["smallest_piece_capped"]) <= tol * max(1.0, smallest_model))}


# ============================================================================================== vertex model
class VertexModel:
    """One chain per spin, chains may overlap. occ[q] says how many chains use qubit q."""

    def __init__(self, n: int):
        self.chains = [set() for _ in range(n)]
        self.occ: dict = {}

    def set_chain(self, i: int, chain) -> None:
        self.clear(i)
        self.chains[i] = set(chain)
        for q in self.chains[i]:
            self.occ[q] = self.occ.get(q, 0) + 1

    def clear(self, i: int) -> None:
        for q in self.chains[i]:
            self.occ[q] -= 1
            if self.occ[q] == 0:
                del self.occ[q]
        self.chains[i] = set()

    def overlap_qubits(self) -> list:
        return [q for q, c in self.occ.items() if c > 1]

    def n_used(self) -> int:
        return len(self.occ)


# ====================================================================================================== router
@dataclass
class CostParams:
    beta: float = 1.0     # extra price of a qubit that another chain already uses; engines raise it round by round
    gamma: float = 1.0    # how much cheaper a heavy spin's qubits are than a light spin's (0: all spins pay the same)
    noise: float = 0.0    # random jitter on qubit prices, so different seeds break ties differently (0: deterministic)


class Router:
    """Builds the chain of one spin. Needs only the hardware and the logical neighbours."""

    def __init__(self, graph: nx.Graph, nbrs: list):
        self.adj = {q: tuple(graph.neighbors(q)) for q in graph}
        self.qubits = list(graph.nodes)
        self.nbrs = nbrs                                                     # per spin: [(neighbour spin, edge index)]
        # a mild preference for central qubits when the prices tie (the first spin has no neighbours to guide it)
        self.close = nx.closeness_centrality(graph) if graph.number_of_nodes() <= 3000 else {q: len(a) for q, a in self.adj.items()}

    def _dijkstra(self, sources, cost):
        """Cheapest cost from the source set to every qubit, where entering a qubit costs cost(q); sources are free."""
        dist = {q: 0.0 for q in sources}
        parent = {q: None for q in sources}
        count = itertools.count()
        heap = [(0.0, next(count), q) for q in sources]
        heapq.heapify(heap)
        while heap:
            d, _, q = heapq.heappop(heap)
            if d > dist[q]:
                continue
            for w in self.adj[q]:
                nd = d + cost(w)
                if nd < dist.get(w, float("inf")):
                    dist[w] = nd
                    parent[w] = q
                    heapq.heappush(heap, (nd, next(count), w))
        return dist, parent

    def _path_to_touch(self, chain: set, target: set, cost):
        """Cheapest list of new qubits that extends `chain` to a qubit adjacent to `target` (None if impossible)."""
        dist, parent = self._dijkstra(chain, cost)
        best = None
        for q, dq in dist.items():
            if q not in chain and any(x in target for x in self.adj[q]):
                if best is None or dq < best[0]:
                    best = (dq, q)
        if best is None:
            return None
        path, q = [], best[1]
        while parent[q] is not None:
            path.append(q)
            q = parent[q]
        return path

    def route(self, i: int, model: VertexModel, d: np.ndarray, t_i: int, alpha: float, params: CostParams, rng):
        """New chain for spin i given everybody else. Step 1: the cheapest tree touching all placed neighbours.
        Step 2: grow it until the coupler demands d and the length demand t_i are met."""
        model.clear(i)                     # from here on model.occ counts the OTHER chains only
        adj = self.adj
        prices: dict = {}

        def cost(q):                       # price of using qubit q for spin i: base price + overlap penalty (+ jitter)
            c = prices.get(q)
            if c is None:
                c = alpha + params.beta * model.occ.get(q, 0) + (params.noise * rng.random() if params.noise else 0.0)
                prices[q] = c
            return c

        placed = [(j, k) for j, k in self.nbrs[i] if model.chains[j]]

        # ---- step 1: root qubit + shortest paths from the root to every placed neighbour's chain ----------------
        if not placed:
            root = min(self.qubits, key=lambda q: cost(q) - 1e-6 * self.close[q])
            chain = {root}
        else:
            searches = [self._dijkstra(model.chains[j], cost) for j, _ in placed]
            inf = float("inf")
            root = min(self.qubits, key=lambda q: cost(q) + sum(s[0].get(q, inf) for s in searches) - 1e-6 * self.close[q])
            chain = {root}
            for dist, parent in searches:
                q = root
                while parent.get(q) is not None:       # walk back until we reach the neighbour's chain (its parent is None)
                    chain.add(q)
                    q = parent[q]

        # ---- step 2: grow the chain until the demands are met -------------------------------------------------
        guard = 4 * max(int(t_i), 1) + 4 * sum(int(d[k]) for _, k in placed) + 10
        for _ in range(guard):
            unmet = {}
            for j, k in placed:
                have = sum(1 for q in chain for w in adj[q] if w in model.chains[j])
                if have < d[k]:
                    unmet[j] = int(d[k]) - have
            if not unmet and len(chain) >= t_i:
                break
            frontier = {w for q in chain for w in adj[q] if w not in chain}
            if not frontier:
                break

            if unmet:
                # take the qubit that closes the most missing couplers per unit price
                def gain(w):
                    return sum(min(u, sum(1 for x in adj[w] if x in model.chains[j])) for j, u in unmet.items())
                best = max(frontier, key=lambda w: gain(w) / cost(w))
                if gain(best) > 0:
                    chain.add(best)
                    continue
                # no single qubit helps: build a path to the neighbour with the largest missing demand
                j_star = max(unmet, key=lambda j: (unmet[j], -j))
                path = self._path_to_touch(chain, model.chains[j_star], cost)
                if path is None:
                    break
                chain.update(path)
            else:
                chain.add(min(frontier, key=cost))          # only the length is short: the cheapest neighbouring qubit

        model.set_chain(i, chain)
        return chain


# ======================================================================================== environment
class EmbeddingEnv:
    """reset(level) -> step(spin) -> step(spin) ... until is_solved(). An engine (rule-based, random, or a learned
    policy) only chooses the spin and, if it wants, the prices. Everything else is fixed here."""

    def __init__(self, problem: LogicalProblem, graph: nx.Graph, ratios: Ratios, objective: Objective | None = None,
                 seed: int = 0):
        P = problem
        self.problem, self.graph, self.ratios = P, graph, ratios
        self.objective = objective or Objective(P, ratios)
        self.rng = np.random.default_rng(seed)

        self.nbrs = [[] for _ in range(P.n)]
        for k, (a, b) in enumerate(P.edges):
            self.nbrs[int(a)].append((int(b), k))
            self.nbrs[int(b)].append((int(a), k))
        self.router = Router(graph, self.nbrs)

        # weight of a spin = its largest coefficient on the common scale, normalised to [0, 1]
        w = np.abs(P.h) / ratios.rho
        for i in range(P.n):
            if len(P.incident[i]):
                w[i] = max(w[i], np.abs(P.J[P.incident[i]]).max())
        self.wn = w / w.max() if len(w) and w.max() > 0 else np.zeros(P.n)

        self.deadline: float | None = None
        self.model = VertexModel(P.n)
        self.params = CostParams()
        self.level = None
        self.d = np.ones(P.m, dtype=int)
        self.t = np.ones(P.n, dtype=int)
        self.steps = 0

    # ---- control ------------------------------------------------------------------------------------------
    def reset(self, level: float, init_chains=None, params: CostParams | None = None) -> None:
        """Start (or continue) at a level. init_chains (one qubit set per spin) are kept as they are."""
        self.level = float(level)
        self.d, self.t = demands(self.problem, self.level, self.ratios.rho)
        self.model = VertexModel(self.problem.n)
        if init_chains is not None:
            for i, c in enumerate(init_chains):
                self.model.set_chain(i, c)
        self.params = params or CostParams()
        self.steps = 0

    def alpha(self, i: int, params: CostParams) -> float:
        return 1.0 / (1.0 + params.gamma * self.wn[i])

    def step(self, i: int, params: CostParams | None = None) -> dict:
        p = params or self.params
        self.router.route(i, self.model, self.d, int(self.t[i]), self.alpha(i, p), p, self.rng)
        self.steps += 1
        return self.status()

    def try_reroute(self, i: int, params: CostParams) -> bool:
        """Polish move: re-route spin i and keep the new chain only if everything stays valid and fewer qubits are used."""
        old, before = set(self.model.chains[i]), self.model.n_used()
        self.router.route(i, self.model, self.d, int(self.t[i]), self.alpha(i, params), params, self.rng)
        self.steps += 1
        if self.model.n_used() < before and self.local_ok(i):
            return True
        self.model.set_chain(i, old)                 # undo
        return False

    def local_ok(self, i: int) -> bool:
        """Is spin i's new chain valid, given that everything else was valid before? Only spin i and its own couplings can
        have changed, so this is much cheaper than checking the whole embedding."""
        c = self.model.chains[i]
        if not c or len(c) < self.t[i]:
            return False
        if any(self.model.occ[q] > 1 for q in c):
            return False
        if not nx.is_connected(self.graph.subgraph(c)):
            return False
        return all(self._have(k) >= self.d[k] for _, k in self.nbrs[i])

    def polish(self, beta: float = 50.0, max_rounds: int = 8) -> int:
        """Once a solution exists, keep re-routing spins (longest chains first) at a high overlap price, which forbids overlap,
        until a whole round saves nothing. Returns the number of qubits saved. A first solution found by negotiation is
        valid but wasteful; this is what turns it into a compact one."""
        start = self.model.n_used()
        params = CostParams(beta=beta, gamma=self.params.gamma, noise=0.0)
        for _ in range(max_rounds):
            saved = False
            for i in sorted(range(self.problem.n), key=lambda i: -len(self.model.chains[i])):
                if self.time_left() <= 0:
                    return start - self.model.n_used()
                saved |= self.try_reroute(i, params)
            if not saved:
                break
        return start - self.model.n_used()

    def time_left(self) -> float:
        return float("inf") if self.deadline is None else self.deadline - time.perf_counter()

    # ---- looking at the state -------------------------------------------------------------------------------
    def _have(self, k: int) -> int:
        a, b = (int(x) for x in self.problem.edges[k])
        A, B = self.model.chains[a], self.model.chains[b]
        if len(A) > len(B):
            A, B = B, A
        return sum(1 for q in A for w in self.router.adj[q] if w in B)

    def unmet_edges(self) -> list:
        return [k for k in range(self.problem.m) if self._have(k) < self.d[k]]

    def spins_in_trouble(self) -> list:
        """Spins with an empty chain, a chain on an overlapped qubit, a too short chain or an unmet coupler demand."""
        over = set(self.model.overlap_qubits())
        bad = set()
        for i, c in enumerate(self.model.chains):
            if not c or len(c) < self.t[i] or (c & over):
                bad.add(i)
        for k in self.unmet_edges():
            bad.update(int(x) for x in self.problem.edges[k])
        return sorted(bad)

    def status(self) -> dict:
        return {"n_overlap": len(self.model.overlap_qubits()), "n_used": self.model.n_used(),
                "n_trouble": len(self.spins_in_trouble()), "steps": self.steps}

    def is_solved(self) -> bool:
        if self.model.overlap_qubits() or any(not c for c in self.model.chains) or self.spins_in_trouble():
            return False
        chains = {v: tuple(self.model.chains[i]) for i, v in enumerate(self.problem.variables)}
        return Embedding.from_dict(chains).check(self.problem, self.graph) == []

    def candidate(self, source: str = "anytime", seed: int | None = None) -> Candidate:
        chains = {v: tuple(sorted(self.model.chains[i])) for i, v in enumerate(self.problem.variables)}
        return make_candidate(self.problem, self.graph, chains, source, seed)

    def observation(self) -> dict:
        """Plain arrays for a learned policy: per spin and global."""
        over = set(self.model.overlap_qubits())
        n = self.problem.n
        unmet = np.zeros(n)
        for k in self.unmet_edges():
            for x in self.problem.edges[k]:
                unmet[int(x)] += self.d[k] - self._have(k)
        return {"length": np.array([len(c) for c in self.model.chains], dtype=float),
                "length_demand": self.t.astype(float), "unmet_couplers": unmet,
                "overlap_qubits": np.array([len(c & over) for c in self.model.chains], dtype=float),
                "weight": self.wn.copy(),
                "global": np.array([self.params.beta, float(len(over)), float(self.model.n_used()), self.steps])}


# ============================================================================================= engines
class Engine:
    """An engine decides which spins to re-route and how the prices move. solve() returns True if the environment ends up solved."""
    name = "base"

    def solve(self, env: EmbeddingEnv, max_steps: int = 2000) -> bool:
        raise NotImplementedError

    def variant(self, k: int) -> "Engine":
        """The k-th restart setting (k = 0 is the engine as it is). Engines override this to randomise ordering and prices."""
        return self


@dataclass
class RoundRobinEngine(Engine):
    """Reference engine: every round, re-route all spins that are in trouble in index order, then raise the overlap price."""
    beta0: float = 1.0
    growth: float = 1.4
    max_rounds: int = 60
    shuffle: bool = False       # visit the spins in a random order each round (breaks the index-order bias)
    noise: float = 0.0          # random jitter on qubit prices (breaks ties differently on every restart)
    name: str = "round-robin"

    def variant(self, k: int) -> "RoundRobinEngine":
        if k == 0:
            return self
        return replace(self, shuffle=True, noise=0.3, beta0=(0.5, 1.0, 2.0)[k % 3], growth=(1.4, 1.2, 1.7)[(k // 3) % 3])

    def solve(self, env: EmbeddingEnv, max_steps: int = 2000) -> bool:
        env.params.beta, env.params.noise = self.beta0, self.noise
        for _ in range(self.max_rounds):
            if env.time_left() <= 0 or env.steps >= max_steps:
                return False
            todo = env.spins_in_trouble()
            if not todo:
                if not env.is_solved():
                    return False
                env.polish()
                return env.is_solved()
            if self.shuffle:
                env.rng.shuffle(todo)
            for i in todo:
                env.step(i)
            if env.is_solved():
                env.polish()
                return env.is_solved()
            env.params.beta *= self.growth
        return False


# ============================================================================================= anytime driver
@dataclass
class AnytimeResult:
    best: Candidate | None
    trace: list = field(default_factory=list)       # one dict per accepted level: time, level, psi_star, qubits, ...
    seconds: float = 0.0
    steps: int = 0
    reason: str = ""
    tries: list = field(default_factory=list)       # one dict per try: level, k, warm/cold, solved, qubits, fits the budget


def solve_level(env: EmbeddingEnv, obj: Objective, engine: Engine, level: float, init, max_tries: int,
                deadline: float, seed: int, max_steps: int, log: list | None = None):
    """Try to solve one level, several times, and return (best candidate or None, number of tries).
    init is a list of chains to warm-start from, or None. Try 0 is warm and deterministic; odd tries are warm with a
    randomised engine variant; even tries from 2 on are COLD: they start from nothing, with this level's demands known
    from the first step, which is the real 'construct with the coefficients in mind' route. Stops at the first try that
    fits the budget; otherwise keeps the one with the fewest qubits."""
    outer = env.deadline
    env.deadline = deadline if outer is None else min(deadline, outer)
    best, tries = None, 0
    for k in range(max_tries):
        if env.time_left() <= 0:
            break
        tries += 1
        warm = init is not None and (k == 0 or k % 2 == 1)
        env.rng = np.random.default_rng(seed + 1000 * k)
        env.reset(level, init if warm else None)
        solved = engine.variant(k).solve(env, max_steps)
        cand = env.candidate() if solved else None
        if log is not None:
            log.append({"level": level, "k": k, "warm": warm, "solved": solved, "n_qubits": cand.n_qubits if cand else None,
                        "fits": bool(cand and obj.within_budget(cand.structure))})
        if solved:
            if best is None or cand.n_qubits < best.n_qubits:
                best = cand
            if obj.within_budget(best.structure):
                break
    env.deadline = outer
    return best, tries


def anytime(problem: LogicalProblem, graph: nx.Graph, ratios: Ratios, engine: Engine, q_budget: int | None = None,
            time_limit: float = 60.0, seed: int = 0, max_steps: int = 2000, max_restarts: int = 40,
            tries_per_level: int = 6) -> AnytimeResult:
    """1) find a plain embedding (restarts, up to half of the time); 2) bisect over the level ladder for the deepest level
    that fits the budget, trying warm and cold starts at every probed level. Every level that fits is recorded, so the
    best result so far is always available."""
    t0 = time.perf_counter()
    obj = Objective(problem, ratios, q_budget)
    env = EmbeddingEnv(problem, graph, ratios, obj, seed)
    env.deadline = t0 + time_limit
    ladder = level_ladder(problem, ratios.rho)
    result = AnytimeResult(None)

    def finish(reason):
        result.seconds, result.steps, result.reason = time.perf_counter() - t0, env.steps, reason
        return result

    def record(cand, level):
        result.best = cand
        result.trace.append({"t": time.perf_counter() - t0, "level": level, "psi_star": obj.psi(cand.structure),
                             "n_qubits": cand.n_qubits, "steps": env.steps})

    # ---- 1. first embedding: the top level asks for nothing to be divided, so this is a plain embedding problem
    top = top_level(problem, ratios.rho)
    best, tried = solve_level(env, obj, engine, top, None, max_restarts, t0 + 0.5 * time_limit, seed, max_steps, result.tries)
    if best is None:
        return finish(f"no plain embedding found in {tried} tries")
    if not obj.within_budget(best.structure):
        return finish(f"first embedding needs {best.n_qubits} qubits after {tried} tries, budget is {q_budget}")
    record(best, top)

    # ---- 2. bisection over the levels below the first embedding's psi (lower[0] is the highest of them)
    psi = obj.psi(best.structure)
    lower = ladder[ladder < psi * (1 - 1e-9)]
    lo, hi, probes, failed = 0, len(lower) - 1, 0, []
    while lo <= hi:
        if env.time_left() <= 0:
            return finish("time limit")
        mid = (lo + hi) // 2
        probes += 1
        cand, _ = solve_level(env, obj, engine, float(lower[mid]), [set(c) for c in best.structure.chains],
                              tries_per_level, time.perf_counter() + 0.25 * env.time_left(), seed + 7919 * probes, max_steps, result.tries)
        if cand is not None and obj.within_budget(cand.structure):
            best = cand
            record(best, float(lower[mid]))
            lo = mid + 1
            while lo < len(lower) and lower[lo] >= obj.psi(best.structure) * (1 - 1e-9):
                lo += 1                       # the result may already be below several levels: skip those
        else:
            failed.append(float(lower[mid]))
            hi = mid - 1
    if failed:
        return finish(f"{len(failed)} deeper level(s) did not fit; the shallowest failure was level {max(failed):.4g}")
    return finish("reached the floor of the ladder")


# ====================================================================================== independent check
def rounding_distortion(problem: LogicalProblem, structure: Structure, ratios: Ratios, bits: int = 5,
                        split: str = "level", max_spins: int = 16):
    """For small problems only: how much does rounding the programmed pieces to a DAC-like grid distort the logical energies?
    Assumes intact chains. The grid step is psi / 2^(bits-1), with psi the largest piece on the common scale (fields
    divided by rho); a stand-in for the emulator's DAC, not a copy of it. Compares all 2^n states: the rounded model
    against the exact one. Returns None if n > max_spins."""
    P = problem
    if P.n > max_spins:
        return None
    try:
        from .r2_builder import place_pieces
    except ImportError:
        from r2_builder import place_pieces

    rho = ratios.rho
    prog = place_pieces(P, structure, rho, None if split == "even" else psi_star(P, structure, rho))
    step = prog.psi(rho) / 2 ** (bits - 1)

    h_eff = np.zeros(P.n)
    for i, chain in enumerate(structure.chains):
        h_eff[i] = sum(np.round(prog.h.get(q, 0.0) / (rho * step)) * rho * step for q in chain)
    J_eff = np.zeros((P.n, P.n))
    for k, pairs in enumerate(structure.couplers):
        a, b = (int(x) for x in P.edges[k])
        J_eff[a, b] = J_eff[b, a] = sum(np.round(prog.J.get(uv, 0.0) / step) * step for uv in pairs)
    J_true = np.zeros((P.n, P.n))
    for k, (a, b) in enumerate(P.edges):
        J_true[int(a), int(b)] = J_true[int(b), int(a)] = P.J[k]

    states = (((np.arange(2 ** P.n)[:, None] >> np.arange(P.n)) & 1) * 2 - 1).astype(float)

    def energies(h, Jm):
        return states @ h + 0.5 * np.einsum("ij,ij->i", states @ Jm, states)

    e_true, e_round = energies(P.h, J_true), energies(h_eff, J_eff)
    span = e_true.max() - e_true.min()
    rank = lambda x: np.argsort(np.argsort(x)).astype(float)
    r1_, r2_ = rank(e_true), rank(e_round)
    corr = float(np.corrcoef(r1_, r2_)[0, 1]) if span > 0 and r1_.std() > 0 and r2_.std() > 0 else float("nan")
    return {"step": step, "max_error_over_range": float(np.abs(e_round - e_true).max() / span) if span > 0 else 0.0,
            "rank_corr": corr, "ground_state_kept": bool(np.argmin(e_round) == np.argmin(e_true))}


# ================================================================================================ checks
def _run_checks():
    results = []

    def section(title):
        print(f"\n=== {title} ===")

    def check(name, cond, detail=""):
        results.append(bool(cond))
        print(f"[{'PASS' if cond else 'FAIL'}] {name}" + (f"   ({detail})" if detail else ""))

    ratios = Ratios(rho=4.0, kappa=2.0)

    # ------------------------------------------------------------------------------------------ hand case
    # Spins a (h=8), b (h=1), J_ab = 6. Hardware: couplers (0,1) (2,3) (0,2) (1,3) (1,4) (4,2).
    hw = nx.Graph([(0, 1), (2, 3), (0, 2), (1, 3), (1, 4), (4, 2)])
    prob = LogicalProblem.from_dicts({"a": 8.0, "b": 1.0}, {("a", "b"): 6.0})
    start = make_candidate(prob, hw, {"a": [0, 1], "b": [2, 3]}, "given")
    obj = Objective(prob, ratios, q_budget=5)

    section("1. Objective (expected values worked out by hand)")
    check("psi_star = 3", np.isclose(obj.psi(start.structure), 3.0))
    rec = obj.record(start.structure)
    check("level procedure: D_norm = 12, even split: D_norm = 24", np.isclose(rec["D_norm_capped"], 12.0) and np.isclose(rec["D_norm_even"], 24.0), str(rec))
    # b has two qubits, so an even split halves h_b = 1 into 0.5 (cut); the level procedure leaves it whole
    check("level procedure cuts nothing below c_min = 1, the even split does", not rec["cut_small_capped"] and rec["cut_small_even"])

    # K4 between the chains gives 4 couplers: the even split cuts J = 1 into pieces of 0.25, the level procedure does not
    k4 = nx.Graph([(0, 1), (2, 3), (0, 2), (1, 3), (0, 3), (1, 2)])
    cutty = LogicalProblem.from_dicts({"a": 100.0, "b": 1.0}, {("a", "b"): 1.0})
    c4 = make_candidate(cutty, k4, {"a": [0, 1], "b": [2, 3]}, "given")
    rc = Objective(cutty, ratios).record(c4.structure)
    check("even split cuts a small coefficient, the level procedure does not", rc["cut_small_even"] and not rc["cut_small_capped"], str(rc))

    bigger = make_candidate(prob, hw, {"a": [0, 1, 4], "b": [2, 3]}, "given")
    check("better(): 3 couplers beats 2 couplers", obj.better(bigger.structure, start.structure) and not obj.better(start.structure, bigger.structure))
    try:
        v = obj.verify(hw, start)
        check("verify: psi from the programmed model equals the formula", v["psi_agree"], str(v))
        check("verify: smallest piece from the programmed model equals the formula", v["smallest_agree"])
    except ImportError as exc:
        print(f"verify skipped: {exc}")

    section("2. Vertex model")
    vm = VertexModel(3)
    vm.set_chain(0, {1, 2})
    vm.set_chain(1, {2, 3})
    check("overlap detected on qubit 2", vm.overlap_qubits() == [2] and vm.n_used() == 3)
    vm.clear(1)
    check("clearing a chain removes its overlap", vm.overlap_qubits() == [] and vm.n_used() == 2)

    section("3. Environment and router on the hand case")
    env = EmbeddingEnv(prob, hw, ratios, seed=0)
    env.reset(6.0, params=CostParams(beta=10.0, gamma=1.0))
    env.step(0)
    check("first spin gets a one-qubit chain", len(env.model.chains[0]) == 1)
    env.step(1)
    check("level 6: two steps solve it with 2 qubits", env.is_solved() and env.model.n_used() == 2, str(env.status()))
    obs = env.observation()
    check("observation has one entry per spin", all(len(obs[k]) == 2 for k in ("length", "length_demand", "unmet_couplers", "overlap_qubits", "weight")))

    env.reset(3.0, params=CostParams(beta=10.0, gamma=1.0))
    env.step(0)
    env.step(1)
    check("level 3 needs two couplers: the second chain is grown to get them", env.is_solved() and env.candidate().n_qubits <= 5, str(env.status()))
    check("and the result has psi_star <= 3", obj.psi(env.candidate().structure) <= 3.0 + 1e-9)

    section("4. Anytime loop on the hand case")
    res = anytime(prob, hw, ratios, RoundRobinEngine(), q_budget=5, time_limit=10)
    print("trace:", [(round(r["level"], 2), round(r["psi_star"], 2), r["n_qubits"]) for r in res.trace], "| stopped:", res.reason)
    check("a first embedding is found and the loop improves on it or stops with a reason", res.best is not None and len(res.trace) >= 1)
    check("psi_star decreases along the trace", all(b["psi_star"] < a["psi_star"] for a, b in zip(res.trace, res.trace[1:])))
    check("final embedding is valid and within the budget", res.best.embedding.check(prob, hw) == [] and res.best.n_qubits <= 5)
    check("final embedding reaches psi_star <= 3", obj.psi(res.best.structure) <= 3.0 + 1e-9)

    section("5. Rounding distortion on the hand case")
    hi = rounding_distortion(prob, start.structure, ratios, bits=16)
    lo = rounding_distortion(prob, start.structure, ratios, bits=1)
    check("with 16 bits the distortion is negligible", hi["max_error_over_range"] < 1e-3 and hi["ground_state_kept"], str(hi))
    check("with 1 bit it is much larger", lo["max_error_over_range"] > hi["max_error_over_range"] + 0.05, str(lo))
    check("problems above the size limit are skipped", rounding_distortion(prob, start.structure, ratios, max_spins=1) is None)

    # ------------------------------------------------------------------------------------ real hardware
    section("6. Anytime rip-up and reroute on Zephyr (needs dwave_networkx, minorminer)")
    try:
        import dwave_networkx as dnx
        import minorminer  # noqa: F401
    except ImportError as exc:
        print(f"skipped: {exc}")
        print(f"\n{sum(results)} of {len(results)} checks passed")
        return
    try:
        from .r3_seeds import make_pool
        from .r4_stage1 import run_stage1
    except ImportError:
        from r3_seeds import make_pool
        from r4_stage1 import run_stage1

    zep = dnx.zephyr_graph(2, 3)
    k = np.array([1, 2, 4, 8, 1, 2, 4, 3, 1, 2, 4, 8])
    opf = LogicalProblem.from_dicts({i: 675.0 * k[i] for i in range(12)},
                                    {(i, j): 225.0 * k[i] * k[j] for i in range(12) for j in range(i + 1, 12)})
    rng = np.random.default_rng(0)
    rand = LogicalProblem.from_dicts({i: rng.normal() * 50 for i in range(8)},
                                     {(i, j): rng.normal() * 100 for i in range(8) for j in range(i + 1, 8)})
    reg = nx.random_regular_graph(3, 20, seed=1)
    sparse = LogicalProblem.from_dicts({i: rng.normal() * 50 for i in range(20)},
                                       {(a, b): rng.normal() * 100 for a, b in reg.edges})

    def best_of(p, cands):
        return min(cands, key=lambda c: (psi_star(p, c.structure, ratios.rho), c.n_qubits))

    for name, p in (("opf-like K12", opf), ("random K8", rand), ("sparse 3-regular, 20 spins", sparse)):
        pool, info = make_pool(p, zep, n_minorminer=6)
        q0 = info["q_ref"]
        std = best_of(p, pool)
        s1, _ = run_stage1(pool, p, zep, ratios, slack=3, kicks=2)
        s1_best = best_of(p, s1)
        budget = q0 + 3
        print(f"\n{name}: standard best psi_star {psi_star(p, std.structure, ratios.rho):.1f} (q_ref {q0}); "
              f"stage 1 at +3 qubits {psi_star(p, s1_best.structure, ratios.rho):.1f}")

        res = anytime(p, zep, ratios, RoundRobinEngine(), q_budget=budget, time_limit=40, seed=0)
        print(f"rip-up and reroute, budget {budget}: stopped because '{res.reason}' after {res.seconds:.1f}s, {res.steps} steps")
        for r in res.trace:
            print(f"    t={r['t']:>5.1f}s  level {r['level']:>9.1f}  psi_star {r['psi_star']:>9.1f}  q {r['n_qubits']}")

        check(f"{name}: a valid first embedding is found", res.best is not None, res.reason)
        if res.best is None:
            continue
        check(f"{name}: psi_star decreases along the trace", all(b["psi_star"] < a["psi_star"] for a, b in zip(res.trace, res.trace[1:])))
        check(f"{name}: the result is within the budget", res.best.n_qubits <= budget)
        v = Objective(p, ratios).verify(zep, res.best)
        check(f"{name}: psi and smallest piece agree with the programmed model", v["psi_agree"] and v["smallest_agree"], str(v))
        rec = Objective(p, ratios).record(res.best.structure)
        print(f"    first embedding {res.trace[0]['n_qubits']} qubits vs q_ref {q0}; D_norm (level procedure) {rec['D_norm_capped']:.1f}, "
              f"cut small coefficients: {rec['cut_small_capped']}")

        if p.n <= 16:
            for label, cand, split in (("standard, even split", std, "even"), ("standard, level procedure", std, "level"),
                                       ("rip-up result, level procedure", res.best, "level")):
                d = rounding_distortion(p, cand.structure, ratios, bits=5, split=split)
                print(f"    5-bit rounding, {label:<30} psi {psi_star(p, cand.structure, ratios.rho):>9.1f}: "
                      f"max energy error {100 * d['max_error_over_range']:.2f}% of range, rank corr {d['rank_corr']:.4f}, "
                      f"ground state kept {d['ground_state_kept']}")

    print(f"\n{sum(results)} of {len(results)} checks passed")


if __name__ == "__main__":
    _run_checks()