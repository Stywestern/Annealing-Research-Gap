"""Shared minimization loop for allocation and layout searches.

    result = search(model.logical, model.hardware, objective=score,
                    method=[model.ocean(), model.allocate()], budget=2)
    result = search(logical, hardware, objective=score, method=MinorEmbeddingBeamSearch(),
                    max_chain_length=6, max_qubits=2*len(logical.variables),
                    budget=32, seed=7)
    if result.embedding is not None:
        method = RefineEmbedding(result.embedding, policy="adaptive")
        improved = search(logical, hardware, objective=score, method=method,
                          budget=64, max_chain_length=6, seed=8)

A method is an iterable of complete EmbeddedProblems or a generator function
method(state). After each yield the generator can inspect state.best_problem,
state.best_loss and state.history[-1]. Partial layouts stay inside the method.
Treat submitted candidates as immutable. Ties keep the first candidate.
"""
from __future__ import annotations

import math
from collections import Counter, deque
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from heapq import heappop, heappush
from itertools import islice
from numbers import Integral
from time import perf_counter

import dimod
import networkx as nx
import numpy as np

if __name__ == "__main__" and not __package__:
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from solvers.range_embedding.r1_model import PhysicalModel
from solvers.simulated_quantum_annealing.s1_hardware import Hardware
from solvers.simulated_quantum_annealing.s2_embedding import EmbeddedProblem, source_graph


Objective = Callable[[EmbeddedProblem], float | tuple[float, Mapping[str, float]]]


def _positive(name, value):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
        raise ValueError(f"{name} must be a positive integer")


@dataclass(frozen=True)
class SearchLimits:
    max_qubits: int | None = None
    max_chain_length: int | None = None

    def __post_init__(self):
        for name, value in vars(self).items():
            if value is not None:
                _positive(name, value)

    def allows(self, qubits: int, longest: int) -> bool:
        """Also usable by construction methods before building a complete model."""
        return ((self.max_qubits is None or qubits <= self.max_qubits)
                and (self.max_chain_length is None or longest <= self.max_chain_length))


@dataclass(frozen=True, slots=True)
class Trial:
    qubits: int
    longest: int
    loss: float | None  # None = resource limit, +inf = rejected by objective
    best_loss: float
    seconds: float = field(default=0., compare=False)
    move: str = "construct"


@dataclass
class SearchState:
    logical: dimod.BinaryQuadraticModel
    hardware: Hardware
    limits: SearchLimits
    budget: int
    rng: np.random.Generator
    best_problem: EmbeddedProblem | None = None
    best_loss: float = math.inf
    history: list[Trial] = field(default_factory=list)
    diagnostics: Counter = field(default_factory=Counter)
    move: str = "construct"

    def model(self, embedding) -> PhysicalModel:
        """Validate a complete layout and prepare its available allocation sites."""
        return PhysicalModel(self.logical, self.hardware, embedding)

    @property
    def remaining(self):
        return self.budget - len(self.history)


@dataclass(frozen=True)
class SearchResult:
    problem: EmbeddedProblem | None
    loss: float
    components: dict[str, float]
    history: tuple[Trial, ...]
    evaluations: int
    seconds: float
    diagnostics: dict = field(default_factory=dict)

    @property
    def embedding(self):
        return None if self.problem is None else self.problem.embedding


Candidates = Iterable[EmbeddedProblem]


def _order(graph, logical, rng, weighted=True):
    """Place the most constrained frontier variable first, breaking ties by load."""
    remaining = dict.fromkeys(graph, 0)
    load = {v: sum(abs(logical.get_quadratic(v, u)) for u in graph[v]) if weighted else 0 for v in graph}
    while remaining:
        v = max(remaining, key=lambda u: (remaining[u], len(graph[u]), load[u], rng.random()))
        del remaining[v]
        for u in graph[v]:
            if u in remaining:
                remaining[u] += 1
        yield v


def _roots(adj, chains, linked, used, count, rng):
    """Prefer sites touching several required chains. Reserve a random alternative."""
    if not linked:
        sites = [q for q in adj if q not in used]
        rng.shuffle(sites)
        return sites[:count]
    contacts = {}
    for v in linked:
        free = {r for q in chains[v] for r in adj[q] if r not in used}
        for r in sorted(free):
            contacts[r] = contacts.get(r, 0) + 1

    def priority(q):
        return -contacts[q], -sum(r not in used for r in adj[q]), rng.random()

    sites = sorted(contacts, key=priority)
    if len(sites) > count and count > 1:
        sites[count-1] = sites[rng.integers(count-1, len(sites))]
    return sites[:count]


def _bridge(adj, start, target, used, spare):
    """Shortest free path between chains, excluding both endpoints."""
    ends = {r for q in target for r in adj[q]}
    if ends.intersection(start):
        return ()
    if spare < 1:
        return None
    queue = deque((q, 0) for q in start)
    parent = dict.fromkeys(start)
    while queue:
        q, depth = queue.popleft()
        for r in adj[q]:
            if r in used or r in parent:
                continue
            if r in ends:
                path = [r]
                while parent[q] is not None:
                    path.append(q)
                    q = parent[q]
                return tuple(reversed(path))
            if depth + 1 < spare:
                parent[r] = q
                queue.append((r, depth+1))
    return None


def _extend(adj, chains, used, v, root, linked, spare, cap, rng, *, shared=False, balanced=False):
    """Route one vertex. A bridge may grow either incident chain."""
    result = dict(chains)
    result[v] = (root,)
    occupied = used | {root}
    if shared:
        # Grow one shared branch when it can connect two or more missing neighbours.
        while spare and len(result[v]) < cap:
            boundary = {r for q in result[v] for r in adj[q]}
            contacts = Counter()
            for u in linked:
                if boundary.isdisjoint(result[u]):
                    touches = {r for q in result[u] for r in adj[q]}
                    contacts.update((boundary & touches) - occupied)
            if not contacts or max(contacts.values()) < 2:
                break
            site = max(sorted(contacts), key=lambda q: (contacts[q], rng.random()))
            result[v] += (site,)
            occupied.add(site)
            spare -= 1
    for u in linked:
        left, right = cap-len(result[v]), cap-len(result[u])
        path = _bridge(adj, result[v], result[u], occupied, min(spare, left+right))
        if path is None:
            return None
        if not path:
            continue
        # Any split leaves both chains connected and a hardware coupler between them.
        low, high = max(0, len(path)-right), min(left, len(path))
        if balanced:
            # Minimize the larger resulting chain, breaking ties by future access.
            def cost(i):
                size = max(len(result[v])+i, len(result[u])+len(path)-i)
                touches = {r for q in path[:i] for r in adj[q]}
                return size, -sum(not touches.isdisjoint(result[w]) for w in linked)
            split = min(range(low, high+1), key=cost)
        else:
            split = int(rng.integers(low, high+1))
        result[v] += path[:split]
        result[u] += path[split:]
        occupied.update(path)
        spare -= len(path)
    return result, occupied


def _trim(graph, adj, chains):
    """Drop redundant leaves while retaining a contact for every logical edge."""
    layout = dict(chains)
    for v, chain in chains.items():
        sites = set(chain)
        while len(sites) > 1:
            for q in chain:
                if q not in sites or sum(r in sites for r in adj[q]) != 1:
                    continue
                boundary = {r for p in sites if p != q for r in adj[p]}
                if all(not boundary.isdisjoint(layout[u]) for u in graph[v]):
                    sites.remove(q)
                    break
            else:
                break
        layout[v] = tuple(q for q in chain if q in sites)
    return layout


def _priority(frontier, adj, chains, used, future=None):
    """Penalize crowded frontiers and prune chains sealed off from future neighbours."""
    deficit = 0
    boundaries = {}
    for v, need in frontier.items():
        free = {r for q in chains[v] for r in adj[q] if r not in used}
        if not free:
            return None
        boundaries[v] = free
        deficit += max(0, need-len(free))
    if future is not None:
        # Estimate how many extra sites future variables need if their placed
        # neighbours have no common free site. A heuristic, not a lower bound.
        for links in future.values():
            if len(links) > 1:
                common = set.intersection(*(boundaries[u] for u in links))
                deficit += int(not common)
        return len(used) + .5*deficit, len(used), sum(len(c)>1 for c in chains.values())
    return len(used), deficit, sum(len(chain) > 1 for chain in chains.values())


@dataclass(frozen=True)
class MinorEmbeddingBeamSearch:
    """Construct minor embeddings from scratch using a randomized beam.

    Each restart grows a fresh beam. Failed partial layouts never reach the
    final objective. Restarts bound construction work even if nothing can be embedded.
    A custom priority(state, chains) returns a lower-is-better number for partial
    layouts. Treat chains as read-only. Completed layouts are scored by search().
    Optional guide accepts an EmbeddedProblem on an induced logical subgraph.
    Its extra calls are counted separately from complete candidate evaluations.
    """
    width: int = 6
    branches: int = 4
    restarts: int = 8
    allocations: tuple[str, ...] = ("ocean",)
    priority: Callable[[SearchState, Mapping], float] | None = None
    lookahead: bool = False
    shared: bool = False
    balanced: bool = False
    diverse: bool = False
    stratified: bool = False
    guide: Objective | None = None
    guide_steps: int = 3
    weighted_order: bool = True
    trim: bool = False
    route_retries: int = 0

    def __post_init__(self):
        for name in ("width", "branches", "restarts", "guide_steps"):
            _positive(name, getattr(self, name))
        if not isinstance(self.route_retries, Integral) or self.route_retries < 0:
            raise ValueError("route_retries must be a nonnegative integer")
        rules = {"ocean", "uniform", "level", "concentrated", "random"}
        if not self.allocations or not set(self.allocations) <= rules:
            raise ValueError(f"Choose allocation rules from {sorted(rules)}")

    def __call__(self, state):
        graph = source_graph(state.logical)
        adj = {q: tuple(sorted(neighbours)) for q, neighbours in state.hardware.graph.adj.items()}
        limit = min(len(adj), state.limits.max_qubits or len(adj))
        cap = state.limits.max_chain_length or limit
        if not graph or len(graph) > limit:
            return
        # Allocation choices must not change which layouts a seed generates.
        rng = np.random.default_rng(state.rng.integers(2**32))
        seen, reserve = set(), []
        depths = {len(graph)*k//(self.guide_steps+1) for k in range(1, self.guide_steps+1)}
        for restart in range(self.restarts):
            state.diagnostics["restarts"] += 1
            beam = [({}, set())]
            frontier, future = {}, {}
            for v in _order(graph, state.logical, rng, self.weighted_order):
                next_beam = {}
                # Every member of a beam has placed the same logical variables.
                placed, _ = beam[0]
                neighbours = [u for u in graph[v] if u in placed]
                if self.lookahead:
                    future.pop(v, None)
                    for u in graph[v]:
                        if u not in placed:
                            future.setdefault(u, []).append(v)
                for u in neighbours:
                    frontier[u] -= 1
                    if not frontier[u]:
                        del frontier[u]
                if len(graph[v]) > len(neighbours):
                    frontier[v] = len(graph[v]) - len(neighbours)
                for parent, (chains, used) in enumerate(beam):
                    linked = neighbours.copy()
                    # Keep at least one site for each remaining logical variable.
                    spare = limit - len(used) - (len(graph)-len(chains))
                    for q in _roots(adj, chains, linked, used, self.branches, rng):
                        rng.shuffle(linked)
                        state.diagnostics["extensions"] += 1
                        child = _extend(adj, chains, used, v, q, linked, spare, cap, rng,
                                        shared=self.shared, balanced=self.balanced)
                        if child is None and len(linked) > 1:
                            # Retry the blocked vertex with a different order before
                            # discarding its parent. Alternate shared and direct paths.
                            for retry in range(self.route_retries):
                                state.diagnostics["route_retries"] += 1
                                rng.shuffle(linked)
                                child = _extend(adj, chains, used, v, q, linked, spare, cap, rng,
                                                shared=self.shared and retry % 2 == 1, balanced=self.balanced)
                                if child is not None:
                                    state.diagnostics["recovered"] += 1
                                    break
                        if child is None:
                            state.diagnostics["routing_failures"] += 1
                            continue
                        layout, occupied = child
                        rank = _priority(frontier, adj, layout, occupied, future if self.lookahead else None)
                        if rank is None:
                            state.diagnostics["sealed"] += 1
                            continue
                        if self.priority is not None and len(layout) < len(graph):
                            rank = float(self.priority(state, layout))
                            if not math.isfinite(rank):
                                continue
                        key = tuple(tuple(sorted(chain)) for chain in layout.values())
                        next_beam[key] = ((rank, rng.random()), parent, child)
                if not next_beam:
                    state.diagnostics["dead_ends"] += 1
                    state.diagnostics["deepest_failure"] = max(len(placed), state.diagnostics["deepest_failure"])
                    beam = []
                    break
                # Shuffle complete layouts so a short budget does not favour compact ones.
                if len(placed) + 1 == len(graph):
                    beam = [child for _, _, child in next_beam.values()]
                    rng.shuffle(beam)
                    if self.trim:
                        beam.sort(key=lambda child: len(child[1]))
                    break
                pool = sorted(next_beam.values(), key=lambda item: item[0])
                if self.guide is not None and len(placed)+1 in depths and len(pool) > self.width:
                    pool = self._guide(state, pool)
                if self.diverse:
                    # Round robin by sibling rank, retaining the best child first.
                    counts = Counter()
                    def sibling(item):
                        counts[item[1]] += 1
                        return counts[item[1]]
                    pool.sort(key=sibling)
                beam = [child for _, _, child in pool[:self.width]]

            quota = math.ceil(state.remaining/(self.restarts-restart)) if self.stratified else state.remaining
            for layout, occupied in beam:
                if self.trim:
                    layout = _trim(graph, adj, layout)
                    state.diagnostics["trimmed"] += len(occupied) - sum(map(len, layout.values()))
                signature = tuple(tuple(sorted(layout[v])) for v in graph)
                if signature in seen:
                    continue
                seen.add(signature)
                for rule in self.allocations:
                    if quota:
                        yield self._allocate(state, layout, rule)
                        quota -= 1
                    else:
                        reserve.append((layout, rule))
        for layout, rule in reserve:
            yield self._allocate(state, layout, rule)

    @staticmethod
    def _allocate(state, layout, rule):
        model = state.model(layout)
        if rule == "ocean":
            return model.ocean()
        return model.allocate(fields=rule, couplers=rule, seed=int(state.rng.integers(2**32)))

    def _guide(self, state, pool):
        """Rank partial layouts on their common induced Ising problem, without sampling."""
        layout = pool[0][2][0]
        partial = state.logical.copy()
        for v in list(partial.variables):
            if v not in layout:
                partial.remove_variable(v)
        if not partial.num_interactions:
            return pool
        ranked = []
        for rank, parent, child in pool:
            model = PhysicalModel(partial, state.hardware, child[0])
            value = self.guide(model.ocean())
            state.diagnostics["guide_calls"] += 1
            loss = float(value[0] if isinstance(value, tuple) else value)
            if math.isnan(loss) or loss == -math.inf:
                raise ValueError("Invalid partial objective")
            ranked.append(((loss, rank), parent, child))
        return sorted(ranked, key=lambda item: item[0])


def diverse_lookahead_beam():
    """OPF v1 'Previous' constructor. Select the minimum post-DAC distortion
    among 12 Ocean layouts (chain cap 8), breaking ties by qubits then length.
    The caller supplies the objective, budget and limits.
    """
    return MinorEmbeddingBeamSearch(width=6, branches=4, restarts=6, shared=True,
                                    balanced=True, stratified=True, diverse=True, lookahead=True)


def _route_tree(adj, terminals, price, rng):
    """Grow a connected chain touching all neighbour chains at hardware edges."""
    if not terminals:
        return (min(adj, key=lambda q: (price(q), rng.random())),)
    contacts = {}
    for i, chain in enumerate(terminals):
        for p in chain:
            for q in adj[p]:
                contacts[q] = contacts.get(q, 0) | (1 << i)
    if not contacts:
        return None
    root = min(contacts, key=lambda q: (price(q)/contacts[q].bit_count(), rng.random()))
    if not math.isfinite(price(root)):
        return None
    tree = {root}
    missing = ((1 << len(terminals))-1) & ~contacts[root]
    while missing:
        # Multi-source Dijkstra to the nearest as-yet uncovered terminal.
        queue = [(0., q) for q in sorted(tree)]
        dist = dict.fromkeys(tree, 0.)
        parent = {}
        while queue:
            cost, q = heappop(queue)
            if cost > dist[q]:
                continue
            if contacts.get(q, 0) & missing:
                break
            for r in adj[q]:
                if r in tree:
                    continue
                via = cost + price(r)
                if via < dist.get(r, math.inf):
                    dist[r], parent[r] = via, q
                    heappush(queue, (via, r))
        else:
            return None
        while q not in tree:
            tree.add(q)
            missing &= ~contacts.get(q, 0)
            q = parent[q]
    return tuple(sorted(tree))


@dataclass(frozen=True)
class NegotiatedCongestionSearch:
    """Rip up and reroute entire chains with increasing penalties for shared sites.

    Temporary overlaps are private to the router. Only disjoint, validated layouts
    reach the caller's objective. A supplied initial layout can exceed the desired
    footprint. For a fresh construction, omit initial.
    """
    initial: Mapping | None = None
    restarts: int = 6
    sweeps: int = 16
    weighted_order: bool = True
    builder: Callable = PhysicalModel.ocean

    def __post_init__(self):
        _positive("restarts", self.restarts)
        _positive("sweeps", self.sweeps)

    def __call__(self, state):
        graph = source_graph(state.logical)
        adj = {q: tuple(sorted(ns)) for q, ns in state.hardware.graph.adj.items()}
        if not graph or len(graph) > min(len(adj), state.limits.max_qubits or len(adj)):
            return
        initial = state.model(self.initial).embedding if self.initial is not None else {}
        rng, stats = state.rng, state.diagnostics
        seen = set()
        for restart in range(self.restarts):
            stats["restarts"] += 1
            layout = dict(initial)
            used = Counter(q for c in layout.values() for q in c)
            history = Counter()
            quota = math.ceil(state.remaining/(self.restarts-restart))
            for sweep in range(self.sweeps):
                stats["sweeps"] += 1
                penalty = min(128., 1.65**sweep)
                legal = len(layout) == len(graph) and max(used.values(), default=0) <= 1
                # Alternate conservative and exploratory sweeps from a valid seed.
                polish = legal and (sweep >= 2 or (initial and restart % 2 == 0))
                if not layout:
                    order = list(_order(graph, state.logical, rng, self.weighted_order))
                else:
                    def priority(v):
                        conflict = sum(used[q] > 1 for q in layout[v])
                        return -conflict, -len(layout[v]), rng.random()
                    order = sorted(graph, key=priority)

                def price(q):
                    if polish and used[q]:
                        return math.inf
                    return 1. + penalty*used[q]**2 + .5*history[q]

                for v in order:
                    old = layout.pop(v, ())
                    used.subtract(old)
                    terminals = [layout[u] for u in graph[v] if u in layout]
                    new = _route_tree(adj, terminals, price, rng)
                    if new is None or (polish and len(new) > len(old)):
                        new = old
                    if not new:
                        break
                    layout[v] = new
                    used.update(new)
                if len(layout) != len(graph):
                    stats["disconnected"] += 1
                    break
                conflicts = {q: n-1 for q, n in used.items() if n > 1}
                if conflicts:
                    history.update(conflicts)
                    stats["conflicted_sweeps"] += 1
                    continue
                size = sum(map(len, layout.values()))
                if not state.limits.allows(size, max(map(len, layout.values()))):
                    stats["over_budget"] += 1
                    continue
                signature = tuple(tuple(sorted(layout[v])) for v in graph)
                if signature in seen:
                    continue
                seen.add(signature)
                state.move = "reroute"
                yield self.builder(state.model(dict(layout)))
                quota -= 1
                if not quota:
                    break


MOVES = ("prune", "relocate", "transfer", "reroute", "reinsert", "expand")
POLICIES = ("fixed", "greedy", "anneal", "tabu", "momentum", "adaptive")


class _Neighbourhood:
    """Generate connected disjoint edits, keeping one qubit per logical variable."""

    def __init__(self, state):
        self.graph = source_graph(state.logical)
        self.hw = state.hardware.graph
        self.adj = {q: tuple(sorted(self.hw[q])) for q in self.hw}
        self.limit = min(len(self.hw), state.limits.max_qubits or len(self.hw))
        self.cap = state.limits.max_chain_length or self.limit
        self.rng = state.rng

    def pick(self, items):
        return items[int(self.rng.integers(len(items)))]

    def _rebuild(self, chains, removed):
        layout = {v: qs for v, qs in chains.items() if v not in removed}
        used = {q for qs in layout.values() for q in qs}
        for v in removed:
            linked = [u for u in self.graph[v] if u in layout]
            self.rng.shuffle(linked)
            roots = _roots(self.adj, layout, linked, used, 5, self.rng)
            self.rng.shuffle(roots)
            spare = self.limit-len(used)-(len(chains)-len(layout))
            for q in roots:
                child = _extend(self.adj, layout, used, v, q, linked, spare, self.cap,
                                self.rng, shared=True, balanced=True)
                if child is not None:
                    layout, used = child
                    break
            else:
                return None
        return layout

    def propose(self, chains, move, v):
        chain = chains[v]
        if move == "reinsert":
            return self._rebuild(chains, [v])
        if move == "block":
            neighbours = list(self.graph[v])
            self.rng.shuffle(neighbours)
            return self._rebuild(chains, [v, *neighbours[:int(self.rng.integers(1, 4))]])

        owner = {q: u for u, qs in chains.items() for q in qs}
        q = self.pick(chain)
        rest = tuple(r for r in chain if r != q)
        changes = {v: rest}
        if move == "prune":
            if not rest:
                return None
        elif move == "transfer":
            targets = [owner[r] for r in self.adj[q] if r in owner and owner[r] != v
                       and len(chains[owner[r]]) < self.cap]
            if not targets or not rest:
                return None
            u = self.pick(targets)
            changes[u] = chains[u] + (q,)
        elif move == "reroute":
            if len(rest) < 2:
                return None
            parts = list(nx.connected_components(self.hw.subgraph(rest)))
            if len(parts) != 2:
                return None
            room = min(self.cap-len(rest), self.limit-len(owner)+1)
            bridge = _bridge(self.adj, sorted(parts[0]), parts[1], set(owner), room)
            if not bridge:
                return None
            changes[v] = rest + bridge
        else:
            if move == "expand":
                if len(chain) >= self.cap or len(owner) >= self.limit:
                    return None
                rest = chain
            free = sorted({r for p in (rest or chain) for r in self.adj[p] if r not in owner})
            if not free:
                return None
            changes[v] = rest + (self.pick(free),)

        updated = {**chains, **changes}
        for u, sites in changes.items():
            if len(sites) > 1 and not nx.is_connected(self.hw.subgraph(sites)):
                return None
            boundary = {r for p in sites for r in self.adj[p]}
            if any(boundary.isdisjoint(updated[w]) for w in self.graph[u]):
                return None
        return updated


@dataclass(frozen=True)
class RefineEmbedding:
    """Search a supplied embedding's neighbourhood using the caller's objective.

    The first proposal is the starting layout. Every proposal uses the same
    allocation builder. 'fixed' probes one-step neighbours of the start only.
    """
    initial: Mapping
    policy: str = "greedy"
    moves: tuple[str, ...] = MOVES
    builder: Callable[[PhysicalModel], EmbeddedProblem] = PhysicalModel.ocean
    attempts: int = 48
    tenure: int = 5
    temperature: float = .05

    def __post_init__(self):
        if self.policy not in POLICIES or not self.moves or not set(self.moves) <= set(MOVES):
            raise ValueError("Unknown policy or move set")
        for name in ("attempts", "tenure"):
            _positive(name, getattr(self, name))
        if not np.isfinite(self.temperature) or self.temperature <= 0:
            raise ValueError("Temperature must be finite and positive")

    def __call__(self, state):
        space = _Neighbourhood(state)
        rng = state.rng
        model = state.model(self.initial)
        current = model.embedding
        state.move = "initial"
        yield self.builder(model)
        cost = state.history[-1].loss
        if cost is None or not math.isfinite(cost):
            return
        start_temp = self.temperature * max(1., abs(cost))
        moves = self.moves + (("block",) if self.policy == "adaptive" else ())
        weights = np.ones(len(moves))
        tabu = deque(maxlen=self.tenure)
        batch, momentum = [], None
        variables = list(space.graph)

        def signature(layout):
            return tuple(tuple(sorted(layout[v])) for v in variables)

        visited = {signature(current)}
        while state.remaining:
            for attempt in range(self.attempts):
                if momentum and attempt < 4:
                    index, v = momentum
                else:
                    index = int(rng.choice(len(moves), p=weights/weights.sum()))
                    v = space.pick(variables)
                move = moves[index]
                state.diagnostics["tried_"+move] += 1
                candidate = space.propose(current, move, v)
                if candidate is None:
                    continue
                key = signature(candidate)
                if key not in visited:
                    visited.add(key)
                    break
            else:
                state.diagnostics["stalled"] += 1
                return

            previous_best = state.best_loss
            state.move = move
            yield self.builder(state.model(candidate))
            loss = state.history[-1].loss
            if loss is None or not math.isfinite(loss) or self.policy == "fixed":
                continue
            delta = loss-cost
            accept = delta < 0
            if self.policy == "tabu":
                # Choose the best admissible neighbour of a short batch, even uphill.
                if v not in tabu or loss < previous_best:
                    batch.append((loss, candidate, v, move))
                if len(batch) < 4:
                    continue
                loss, candidate, v, move = min(batch, key=lambda row: row[0])
                batch.clear()
                tabu.append(v)
                accept = True
            elif self.policy in ("anneal", "adaptive"):
                temp = start_temp * .01**(len(state.history)/state.budget)
                accept = accept or rng.random() < math.exp(-max(delta, 0.)/temp)
                if self.policy == "adaptive":
                    reward = 8 if loss < previous_best else 4 if delta < 0 else 2 if accept else 1
                    weights[index] = .8*weights[index] + .2*reward
            elif self.policy == "momentum":
                momentum = (index, v) if accept else None
            if accept:
                state.diagnostics["accepted_"+move] += 1
                current, cost = candidate, loss


def search(logical, hardware: Hardware, *, objective: Objective,
           method: Candidates | Callable[[SearchState], Candidates], budget: int,
           max_qubits=None, max_chain_length=None, seed=None) -> SearchResult:
    """Minimize a supplied score over validated candidates from a proposal method.

    Budget counts proposals, including resource rejections, to bound generation.
    Evaluations count actual objective calls. Return a scalar or (loss, components)
    from the objective. With no finite solution the result has problem=None and
    loss=+inf. Invalid scores and programming errors propagate to the caller.
    """
    _positive("budget", budget)
    limits = SearchLimits(max_qubits, max_chain_length)
    original = logical.change_vartype(dimod.SPIN, inplace=False)
    spin = original.copy()
    # Ocean removes zero interactions. Keep prebuilt candidates valid as well.
    for u, v, bias in list(spin.iter_quadratic()):
        if bias == 0:
            spin.remove_interaction(u, v)
    state = SearchState(spin, hardware, limits, budget, np.random.default_rng(seed))
    start = perf_counter()
    proposals = method(state) if callable(method) else method
    evaluations, components = 0, {}
    for problem in islice(proposals, int(budget)):
        if not isinstance(problem, EmbeddedProblem) or not (
                spin.is_equal(problem.logical) or original.is_equal(problem.logical)):
            raise ValueError("Each candidate must embed the search's logical BQM")
        qubits = len(problem.owner)
        longest = max(map(len, problem.embedding.values()), default=0)
        loss = None
        if limits.allows(qubits, longest):
            graph = hardware.graph
            if (any(q not in graph for q in problem.ideal.labels)
                    or any(not graph.has_edge(u, v) for u, v in problem.physical.quadratic)):
                raise ValueError("Candidate uses unavailable hardware sites or couplers")
            value = objective(problem)
            evaluations += 1
            raw, details = value if isinstance(value, tuple) else (value, {})
            loss = float(raw)
            if math.isnan(loss) or loss == -math.inf:
                raise ValueError("An objective must return a finite loss or +inf")
            if loss < state.best_loss:
                state.best_problem, state.best_loss = problem, loss
                components = dict(details)
        state.history.append(Trial(qubits, longest, loss, state.best_loss, perf_counter()-start, state.move))

    return SearchResult(state.best_problem, state.best_loss, components, tuple(state.history),
                        evaluations, perf_counter() - start, dict(state.diagnostics))


if __name__ == "__main__":
    hw = Hardware.ideal_zephyr(m=2)
    a, b = next(iter(hw.graph.edges))
    logical = dimod.BinaryQuadraticModel.from_ising({"s": 1.}, {})
    small = PhysicalModel(logical, hw, {"s": [a]}).allocate(chain_strength=1.)
    large = PhysicalModel(logical, hw, {"s": [a, b]}).allocate(chain_strength=1.)

    def propose(state):
        yield large
        assert state.history[-1].loss is None and state.remaining == 1
        yield small
        raise AssertionError("Exceeded proposal budget")

    def size(problem):
        n = len(problem.owner)
        return n, {"size": n}

    for cap in (dict(max_qubits=1), dict(max_chain_length=1)):
        result = search(logical, hw, objective=size, method=propose, budget=2, **cap)
        assert result.problem is small and result.evaluations == 1
        assert result.loss == 1 and result.components == {"size": 1}
    result = search(logical, hw, objective=lambda p: math.inf, method=[small], budget=1)
    assert result.problem is None and result.loss == math.inf
    result = search(logical, hw, objective=lambda p: 0., method=[large, small], budget=2)
    assert result.problem is large

    # A triangle minor on a four-cycle needs one extra qubit. Retain Zephyr metadata.
    from dataclasses import replace
    from itertools import combinations

    graph = hw.graph
    u, v = next((u, v) for u, v in combinations(graph, 2)
                if len(set(graph[u]).intersection(graph[v])) >= 2)
    x, y = sorted(set(graph[u]).intersection(graph[v]))[:2]
    square = replace(hw, graph=graph.edge_subgraph([(u, x), (x, v), (v, y), (y, u)]))
    triangle = dimod.BinaryQuadraticModel.from_ising({}, {("a", "b"): 1., ("b", "c"): 2., ("a", "c"): -3.})
    method = MinorEmbeddingBeamSearch(width=3, branches=3, restarts=2, allocations=("ocean", "level"))
    options = dict(objective=size, method=method, budget=4, seed=17)
    result = search(triangle, square, max_qubits=4, max_chain_length=2, **options)
    assert result.loss == 4 and result.evaluations == 4
    assert all(t.longest == 2 for t in result.history)
    again = search(triangle, square, max_qubits=4, max_chain_length=2, **options)
    assert result.embedding == again.embedding and result.history == again.history
    for cap in (dict(max_qubits=3), dict(max_chain_length=1)):
        failed = search(triangle, square, **cap, **options)
        assert failed.problem is None and failed.evaluations == 0

    # Bridge length and endpoint ownership are independent of the hardware model.
    path = {0: (1,), 1: (0, 2), 2: (1, 3), 3: (2,)}
    assert _bridge(path, (0,), (3,), {0, 3}, 2) == (1, 2)
    assert _bridge(path, (0,), (3,), {0, 3}, 1) is None
    assert _bridge(path, (0,), (3,), {0, 2, 3}, 2) is None
    guided = MinorEmbeddingBeamSearch(width=2, branches=3, restarts=2, guide=size,
                                     stratified=True, balanced=True, shared=True,
                                     diverse=True, lookahead=True)
    result = search(triangle, square, objective=size, method=guided, budget=2,
                    max_chain_length=2, max_qubits=4, seed=17)
    assert result.loss == 4 and result.diagnostics["guide_calls"] > 0
    assert result.diagnostics["restarts"] == 2

    for policy in POLICIES:
        method = RefineEmbedding(large.embedding, policy=policy, moves=("prune",),
                                 builder=lambda m: m.allocate(chain_strength=1.))
        result = search(logical, hw, objective=size, method=method, budget=4, seed=7)
        assert result.loss == 1 and result.history[0].loss == 2
        assert all(t.qubits <= 2 for t in result.history)
    for move in MOVES:
        result = search(triangle, hw, objective=size, method=RefineEmbedding(
            again.embedding, moves=(move,)), budget=5, max_qubits=6, max_chain_length=3, seed=16)
        assert result.problem is not None and result.loss <= 4
        assert all(t.loss is not None for t in result.history)
    print("All r3_search checks passed.")
