"""range_aware_embedding: the one file the rest of the project imports from the range_embedding package.

Everything else in the package (r1 .. r5c) is machinery; this file collects it behind one class and one method:

    from range_embedding.range_aware_embedding import RangeAwareEmbedder

    embedder = RangeAwareEmbedder(hardware)               # hardware: networkx graph, emulator Hardware, dwave sampler
    result = embedder.embed(problem)                      # problem: dimod BQM, LogicalProblem, (h, J), QUBO dict, ...
    result.embedding                                      # {variable: (qubits, ...)}, the format embed_bqm expects
    bqm, info = result.program(f=1.0)                     # the programmed model, chain strength set as J_F = f * psi

WHAT embed() DOES
  1. POOL. The standard embedder (minorminer, optionally clique templates and embeddings you hand in) gives a pool of
     valid embeddings. The smallest one defines q_ref, and the qubit budget is q_ref + slack (or the q_budget you give).
     The best pool member that fits the budget is the first incumbent, so the result is never worse than it.
  2. STAGES. A list of improvers, each starting from the incumbent and replacing it only if it is better (leximin on the
     coefficient ratios, ties by fewer qubits, always inside the budget):
         "stage1"      local search: extend, transfer, swap chains, kicks, relabelling (r4)
         "negotiated"  rip-up and reroute with growing overlap prices, bisecting over the level ladder (r5a1, r5a2)
         "roundrobin"  the simpler reference engine of the same kind (r5a1)
         "anneal"      simulated annealing over valid embeddings (r5a3)
         "exact"       the MILP of r5c, only for tiny hardware; proves optimality when it finishes
     `method` names a ready-made list; `stages` gives your own (see METHODS). The default is "pipeline":
     pool, negotiated, anneal.
  3. SEEDS. The stage list runs once per seed (optionally in parallel processes); the best result wins.

INPUTS ARE FORGIVING. The problem may be a LogicalProblem, any dimod binary quadratic model (SPIN or BINARY), a pair
(h, J) or triple (h, J, offset) of dicts, a QUBO dict {(i, j): value}, or any object with a .to_bqm() method or a .bqm
attribute. The hardware may be a networkx graph, an object with a .graph attribute (the emulator's Hardware; its
h_range / j_range / extended_j_range then also give the ratios rho and kappa), or a dwave-style sampler. Nothing from
the emulator or the formulator is imported here.

Not included: the learned policy (r5a4); it did not beat the annealer at the longer horizons, see the r5a4 results.
Run the checks at the bottom with `python range_aware_embedding.py` from this folder (`quick` shortens them).
"""
from __future__ import annotations

import time
from collections.abc import Mapping
from dataclasses import dataclass

import networkx as nx
import numpy as np

try:
    from .r1_core import Embedding, EmbeddingError, LogicalProblem, Ratios, evaluate, psi_star
    from .r2_builder import build, embed_bqm_range_aware
    from .r3_seeds import Candidate, make_candidate, make_pool
    from .r4_stage1 import improve_candidate
    from .r5a1_base import Objective, RoundRobinEngine, anytime
    from .r5a2_negotiated import NegotiatedEngine
    from .r5a3_anneal import AnnealParams, anneal
except ImportError:                                  # run directly as a script inside the package folder
    from r1_core import Embedding, EmbeddingError, LogicalProblem, Ratios, evaluate, psi_star
    from r2_builder import build, embed_bqm_range_aware
    from r3_seeds import Candidate, make_candidate, make_pool
    from r4_stage1 import improve_candidate
    from r5a1_base import Objective, RoundRobinEngine, anytime
    from r5a2_negotiated import NegotiatedEngine
    from r5a3_anneal import AnnealParams, anneal

__all__ = ["RangeAwareEmbedder", "EmbeddingResult", "embed", "embed_bqm", "METHODS", "STAGES", "DEFAULTS",
           "LogicalProblem", "Ratios", "Embedding", "EmbeddingError", "AnnealParams", "as_problem", "as_hardware"]

# ---------------------------------------------------------------------------------------------- vocabulary
STAGES = ("pool", "stage1", "negotiated", "roundrobin", "anneal", "exact")

METHODS = {
    "standard": ("pool",),                                    # the standard embedder only (budget slack 0 unless given)
    "stage1": ("pool", "stage1"),                             # local search over the pool
    "negotiated": ("pool", "negotiated"),                     # constructive engine only
    "roundrobin": ("pool", "roundrobin"),
    "anneal": ("pool", "anneal"),                             # annealing from the best pool embedding
    "stage2_stage1": ("pool", "negotiated", "stage1"),
    "pipeline": ("pool", "negotiated", "anneal"),             # the recommended default
    "exact": ("pool", "exact"),                               # tiny hardware only
}

DEFAULT_SLACK = 3                                             # extra qubits over q_ref when slack is not given
TIME_WEIGHTS = {"negotiated": 0.3, "roundrobin": 0.3, "anneal": 0.6, "stage1": 0.2, "exact": 0.5}

DEFAULTS = {
    "method": "pipeline",       # key of METHODS
    "stages": None,             # explicit stage list; overrides method
    "slack": None,              # budget = q_ref + slack; None: 0 for pool-only methods, DEFAULT_SLACK otherwise
    "q_budget": None,           # absolute qubit budget; overrides slack
    "time_limit": 60.0,         # seconds per seed, shared by the stages after the pool (unused time moves to later stages)
    "seeds": 1,                 # independent runs of the stage list; the best wins
    "seed": 0,                  # first seed
    "workers": 1,               # processes for the seeds (spawned); 1 runs them one after the other
    "n_pool": 10,               # standard embedder runs that form the pool
    "pool_timeout": 30.0,       # seconds the standard embedder may spend on each of those runs
    "clique_variants": 0,       # clique templates added to the pool (Zephyr cliques, any size)
    "given": (),                # embeddings (dicts) added to the pool, e.g. the one the emulator already uses
    "region": None,             # big chips: the improving stages work on about this many qubits around the incumbent
    "anneal": None,             # AnnealParams or a dict of its fields
    "anneal_steps": None,       # run the annealer for this many steps instead of for time (repeatable for a seed)
    "time_split": None,         # dict stage -> weight, overrides TIME_WEIGHTS
    "verbose": False,
}


# ================================================================================================ adapters
def as_problem(source, _depth: int = 0):
    """Anything that describes an Ising / QUBO problem -> (LogicalProblem, logical bqm or None, offset).
    The offset is the constant of the Ising form (it does not matter for the embedding, but programming keeps it)."""
    if _depth > 3:
        raise TypeError("could not turn the object into a binary quadratic model")

    if isinstance(source, LogicalProblem):
        return source, None, 0.0

    if hasattr(source, "change_vartype") and hasattr(source, "linear") and hasattr(source, "quadratic"):
        spin = source.change_vartype("SPIN", inplace=False)
        return LogicalProblem.from_bqm(source), source, float(spin.offset)

    if isinstance(source, Mapping):                              # a QUBO {(i, j): value}, linear terms as (i, i)
        if source and all(isinstance(k, tuple) and len(k) == 2 for k in source):
            import dimod
            return as_problem(dimod.BinaryQuadraticModel.from_qubo(dict(source)), _depth + 1)
        raise TypeError("a dict is read as a QUBO {(i, j): value}; give Ising problems as a pair (h, J)")

    if isinstance(source, (tuple, list)) and len(source) in (2, 3) and isinstance(source[0], Mapping) \
            and isinstance(source[1], Mapping):
        offset = float(source[2]) if len(source) == 3 else 0.0
        return LogicalProblem.from_dicts(dict(source[0]), dict(source[1])), None, offset

    if callable(getattr(source, "to_bqm", None)):
        return as_problem(source.to_bqm(), _depth + 1)
    if getattr(source, "bqm", None) is not None:
        return as_problem(source.bqm, _depth + 1)

    raise TypeError(f"cannot read a problem from {type(source).__name__}: give a LogicalProblem, a dimod bqm, (h, J), "
                    "a QUBO dict, or an object with .to_bqm() or .bqm")


def as_hardware(hardware, ratios=None):
    """Anything that describes the hardware -> (networkx graph, Ratios). Ratios come from `ratios` (a Ratios or a
    (rho, kappa) pair), else from the hardware's h_range / j_range, else the Advantage2-like defaults."""
    graph, from_hw = None, None

    if isinstance(hardware, nx.Graph):
        graph = hardware
    else:
        candidate = getattr(hardware, "graph", None)
        if isinstance(candidate, nx.Graph):
            graph = candidate
        elif callable(getattr(hardware, "to_networkx_graph", None)):
            graph = hardware.to_networkx_graph()
        elif hasattr(hardware, "nodelist") and hasattr(hardware, "edgelist"):
            graph = nx.Graph()
            graph.add_nodes_from(hardware.nodelist)
            graph.add_edges_from(hardware.edgelist)
        if graph is None:
            raise TypeError(f"cannot read hardware from {type(hardware).__name__}: give a networkx graph, an object with "
                            "a .graph attribute, or a dwave-style sampler")
        if hasattr(hardware, "h_range") and hasattr(hardware, "j_range"):
            from_hw = Ratios.from_hardware(hardware)

    if isinstance(ratios, Ratios):
        return graph, ratios
    if ratios is not None:
        return graph, Ratios(*ratios)
    return graph, (from_hw if from_hw is not None else Ratios())


def _working_region(graph: nx.Graph, core, target: int) -> nx.Graph:
    """Induced subgraph on about `target` qubits: the qubits of `core` plus the neighbouring qubits that touch the most of
    what is already inside, added until the target is reached. A chain that is connected inside the region is connected
    on the whole chip, so what the stages find there is valid on the full graph."""
    inside = set(core)
    while len(inside) < target:
        border: dict = {}
        for q in inside:
            for nb in graph.neighbors(q):
                if nb not in inside:
                    border[nb] = border.get(nb, 0) + 1
        if not border:
            break
        pick = sorted(border, key=lambda nb: (-border[nb], repr(nb)))[:target - len(inside)]
        inside.update(pick)
    return graph.subgraph(inside).copy()


# ================================================================================================== one seed
@dataclass
class _Job:
    """Everything one seed needs, as plain picklable data (seeds may run in other processes)."""
    problem: LogicalProblem
    graph: nx.Graph
    ratios: Ratios
    pool: list                  # pool candidates that fit the budget
    incumbent: Candidate | None
    stages: tuple               # without "pool"
    q_budget: int | None
    seed: int
    time_limit: float
    weights: dict
    anneal_params: AnnealParams | None
    anneal_steps: int | None


def _improves(obj: Objective, new: Candidate | None, old: Candidate | None) -> bool:
    """True if `new` should replace `old`: a candidate inside the budget beats one outside, then leximin, then fewer qubits."""
    if new is None:
        return False
    if old is None:
        return True
    fits_new, fits_old = obj.within_budget(new.structure), obj.within_budget(old.structure)
    if fits_new != fits_old:
        return fits_new
    return obj.better(new.structure, old.structure)


def _stage_engine(job: _Job, engine, seconds: float):
    res = anytime(job.problem, job.graph, job.ratios, engine, job.q_budget, seconds, job.seed)
    return res.best, res.reason


def _stage_stage1(job: _Job, obj: Objective, inc: Candidate, improved_before: bool, seconds: float):
    """Stage 1 over the pool (first improver) or over the incumbent (later); at least one pass over the candidates,
    then further restarts with new seeds until the time is used."""
    cands = [inc] if (improved_before or not job.pool) else list(job.pool)
    limit = job.q_budget if job.q_budget is not None else inc.n_qubits
    t_end = time.perf_counter() + seconds
    best, k = None, 0
    while True:
        out, _ = improve_candidate(job.problem, job.graph, cands[k % len(cands)], job.ratios, limit, seed=job.seed * 7919 + k)
        if _improves(obj, out, best):
            best = out
        k += 1
        if k >= len(cands) and time.perf_counter() >= t_end:
            break
    return best, f"{k} runs over {len(cands)} start(s)"


def _stage_anneal(job: _Job, inc: Candidate, seconds: float):
    limit = job.q_budget if job.q_budget is not None else inc.n_qubits
    cand, log = anneal(job.problem, job.graph, job.ratios, inc, limit, time_limit=seconds, seed=job.seed,
                       params=job.anneal_params, steps=job.anneal_steps)
    return cand, f"{log.steps} steps, accept rate {log.accept_rate:.2f}"


def _stage_exact(job: _Job, inc: Candidate, seconds: float):
    try:
        from .r5c_exact import solve_exact
    except ImportError:
        from r5c_exact import solve_exact
    limit = job.q_budget if job.q_budget is not None else inc.n_qubits
    res = solve_exact(job.problem, job.graph, job.ratios, limit, time_limit=seconds, incumbent=inc, strategy="descend")
    return res.candidate, f"{res.status}, proven lower bound {res.psi_lower:.4g}"


def _run_seed(job: _Job) -> dict:
    """The stage list for one seed. Returns {'candidate', 'stages' (log per stage), 'seconds', 'seed'}."""
    t0 = time.perf_counter()
    obj = Objective(job.problem, job.ratios, job.q_budget)
    inc = job.incumbent
    logs, improved_before = [], False

    for idx, stage in enumerate(job.stages):
        remaining = job.time_limit - (time.perf_counter() - t0)
        w_rest = sum(job.weights[s] for s in job.stages[idx:])
        seconds = remaining * job.weights[stage] / w_rest
        t_stage = time.perf_counter()
        note, new = "", None

        if inc is None and stage in ("stage1", "anneal", "exact"):
            note = "skipped: nothing to improve yet (no embedding from the pool)"
        elif seconds < 0.05 and stage != "stage1":
            note = "skipped: no time left"
        elif stage == "negotiated":
            new, note = _stage_engine(job, NegotiatedEngine(), seconds)
        elif stage == "roundrobin":
            new, note = _stage_engine(job, RoundRobinEngine(), seconds)
        elif stage == "stage1":
            new, note = _stage_stage1(job, obj, inc, improved_before, max(seconds, 0.0))
        elif stage == "anneal":
            new, note = _stage_anneal(job, inc, seconds)
        elif stage == "exact":
            new, note = _stage_exact(job, inc, seconds)
        else:
            raise ValueError(f"unknown stage {stage!r}")

        took = _improves(obj, new, inc)
        if took:
            inc = new
        improved_before = improved_before or new is not None
        logs.append({"stage": stage, "improved": bool(took), "seconds": time.perf_counter() - t_stage, "note": note,
                     "psi_star": obj.psi(inc.structure) if inc is not None else float("inf"),
                     "n_qubits": inc.n_qubits if inc is not None else None})

    return {"candidate": inc, "stages": logs, "seconds": time.perf_counter() - t0, "seed": job.seed}


# ================================================================================================== result
@dataclass
class EmbeddingResult:
    candidate: Candidate
    problem: LogicalProblem
    graph: nx.Graph
    ratios: Ratios
    logical_bqm: object | None          # the bqm the problem came from, if it came from one
    offset: float
    method: str
    stages: tuple
    q_ref: int | None
    q_budget: int | None
    baseline: dict                      # the standard embedding with the fewest qubits: {'psi_star', 'n_qubits'}
    seeds: list                         # one dict per seed: seed, psi_star, n_qubits, seconds, stages
    best_seed: int
    stage_log: list                     # pool entry followed by the stages of the winning seed
    seconds: float

    @property
    def embedding(self) -> dict:
        """{variable: tuple of qubits}, with the variables of the problem as given."""
        return dict(self.candidate.embedding.chains)

    @property
    def psi_star(self) -> float:
        return psi_star(self.problem, self.candidate.structure, self.ratios.rho)

    @property
    def n_qubits(self) -> int:
        return self.candidate.n_qubits

    @property
    def within_budget(self) -> bool:
        return self.q_budget is None or self.n_qubits <= self.q_budget

    @property
    def gain(self) -> float:
        """psi_star of the standard embedding divided by ours: how many times smaller the largest coefficient became."""
        return self.baseline["psi_star"] / self.psi_star if self.psi_star > 0 else float("nan")

    # -------------------------------------------------------------------------------- programming
    def _logical(self, bqm=None):
        if bqm is not None:
            return bqm
        if self.logical_bqm is not None:
            return self.logical_bqm
        import dimod
        P = self.problem
        return dimod.BinaryQuadraticModel.from_ising(
            {P.variables[i]: float(P.h[i]) for i in range(P.n)},
            {(P.variables[int(a)], P.variables[int(b)]): float(P.J[k]) for k, (a, b) in enumerate(P.edges)}, self.offset)

    def program(self, bqm=None, *, chain_strength: float | dict | None = None, f: float = 1.0, split: str = "level",
                level: float | None = None, chain_couplers: str = "all", chain_rule: str = "uniform", alpha: float = 1.0,
                floor: float = 1.0, placement: str = "load"):
        """(embedded spin bqm, info dict). The chain strength is set afterwards as J_F = f * psi unless given.
        split="level" divides only what the level needs; split="even" is the standard even split (the baseline).
        chain_rule="a_priori": one strength per chain from the placed pieces (see r2_builder), alpha * need kept between
        floor * psi and kappa * psi; placement="chain_aware" puts less load on qubits held by few chain couplers.
        `bqm` defaults to the problem this result was made for."""
        return build(self._logical(bqm), self.embedding, self.graph, self.ratios, split=split, level=level, f=f,
                     chain_strength=chain_strength, chain_couplers=chain_couplers, chain_rule=chain_rule, alpha=alpha,
                     floor=floor, placement=placement)

    def embedded_bqm(self, bqm=None, **kwargs):
        """Only the embedded model; same keyword arguments as program()."""
        return self.program(bqm, **kwargs)[0]

    # ------------------------------------------------------------------------------------- reports
    def evaluate(self, f: float = 1.0) -> dict:
        """Static metrics (r1.evaluate) plus the 'did splitting cut below the smallest coefficient' flags."""
        rec = evaluate(self.problem, self.candidate.structure, self.ratios, None, f)
        rec.update({k: v for k, v in Objective(self.problem, self.ratios).record(self.candidate.structure, f).items()
                    if k.startswith(("cut_small", "c_min", "smallest_piece"))})
        return rec

    def footprint(self) -> dict:
        """A plain JSON-ready dict other modules can stamp into their result files."""
        rec = self.evaluate()
        out = {"method": self.method, "stages": list(self.stages), "n_logical": int(self.problem.n),
               "n_couplings": int(self.problem.m), "q_ref": self.q_ref, "q_budget": self.q_budget,
               "baseline_psi_star": float(self.baseline["psi_star"]), "baseline_n_qubits": int(self.baseline["n_qubits"]),
               "gain": float(self.gain), "seconds": float(self.seconds), "seeds_run": len(self.seeds),
               "rho": float(self.ratios.rho), "kappa": float(self.ratios.kappa)}
        for k, v in rec.items():
            out[k] = bool(v) if isinstance(v, (bool, np.bool_)) else (int(v) if isinstance(v, (int, np.integer)) else float(v))
        return out

    def summary(self) -> str:
        lines = [f"method {self.method} {list(self.stages)}: psi_star {self.psi_star:.5g} with {self.n_qubits} qubits "
                 f"(standard embedding: {self.baseline['psi_star']:.5g} with {self.baseline['n_qubits']}; "
                 f"{self.gain:.2f}x smaller), budget {self.q_budget}, {self.seconds:.1f} s"]
        for s in self.stage_log:
            lines.append(f"  {s['stage']:>10}: psi_star {s['psi_star']:.5g}, {s['n_qubits']} qubits"
                         f"{', improved' if s.get('improved') else ''}  [{s.get('seconds', 0.0):.1f} s] {s.get('note', '')}")
        return "\n".join(lines)


# ============================================================================================ the embedder
class RangeAwareEmbedder:
    """Holds the hardware and the ratios; embed() does the work. Constructor keywords set defaults for embed()."""

    def __init__(self, hardware, ratios=None, **defaults):
        self.graph, self.ratios = as_hardware(hardware, ratios)
        self.defaults = self._merge(DEFAULTS, defaults)

    @classmethod
    def zephyr(cls, m: int = 6, t: int = 4, ratios=None, **defaults) -> "RangeAwareEmbedder":
        """Convenience: a Zephyr(m, t) graph from dwave_networkx (m=12, t=4 is the Advantage2 size class)."""
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            import dwave_networkx as dnx
        return cls(dnx.zephyr_graph(m, t), ratios, **defaults)

    @staticmethod
    def _merge(base: dict, extra: dict) -> dict:
        unknown = set(extra) - set(DEFAULTS)
        if unknown:
            raise TypeError(f"unknown option(s) {sorted(unknown)}; the options are {sorted(DEFAULTS)}")
        return {**base, **extra}

    @staticmethod
    def _stages(opts: dict) -> tuple:
        if opts["stages"] is not None:
            stages = tuple(opts["stages"])
        elif opts["method"] in METHODS:
            stages = METHODS[opts["method"]]
        else:
            raise ValueError(f"unknown method {opts['method']!r}; choose from {sorted(METHODS)} or give stages=")
        bad = [s for s in stages if s not in STAGES]
        if bad:
            raise ValueError(f"unknown stage(s) {bad}; the stages are {list(STAGES)}")
        return ("pool",) + tuple(s for s in stages if s != "pool")

    # ------------------------------------------------------------------------------------------ embed
    def embed(self, problem, **options) -> EmbeddingResult:
        """Find an embedding of `problem` with a small largest coefficient psi_star. All keywords are listed in DEFAULTS;
        the ones given here override the defaults of the embedder for this call."""
        t0 = time.perf_counter()
        opts = self._merge(self.defaults, options)
        P, bqm, offset = as_problem(problem)
        if P.n == 0:
            raise ValueError("the problem has no variables")
        stages = self._stages(opts)
        later = stages[1:]
        graph, ratios = self.graph, self.ratios

        # ---- 1. the pool and the budget
        pool, info = make_pool(P, graph, n_minorminer=int(opts["n_pool"]), clique_variants=int(opts["clique_variants"]),
                               given=tuple(opts["given"]), timeout=float(opts["pool_timeout"]))
        q_ref = info["q_ref"]
        slack = opts["slack"] if opts["slack"] is not None else (0 if not later else DEFAULT_SLACK)
        budget = opts["q_budget"] if opts["q_budget"] is not None else (q_ref + int(slack) if q_ref is not None else None)

        if not pool:
            if budget is None:
                raise EmbeddingError("the standard embedder found no embedding on this hardware; give q_budget and use "
                                     "a constructive stage ('negotiated' or 'roundrobin') to try anyway")
            if not any(s in ("negotiated", "roundrobin") for s in later):
                raise EmbeddingError("the standard embedder found no embedding and the stages have nothing to build from")

        obj = Objective(P, ratios, budget)
        fitting = [c for c in pool if obj.within_budget(c.structure)]
        incumbent = None
        for c in (fitting or pool):                       # nothing fits: start from the smallest one, flagged by within_budget
            if incumbent is None or (_improves(obj, c, incumbent) if fitting else c.n_qubits < incumbent.n_qubits):
                incumbent = c

        baseline = None
        if pool:
            std = min(pool, key=lambda c: (c.n_qubits, obj.psi(c.structure)))
            baseline = {"psi_star": obj.psi(std.structure), "n_qubits": std.n_qubits}
        else:
            baseline = {"psi_star": float("nan"), "n_qubits": 0}
        pool_log = {"stage": "pool", "improved": False, "seconds": time.perf_counter() - t0,
                    "psi_star": obj.psi(incumbent.structure) if incumbent is not None else float("inf"),
                    "n_qubits": incumbent.n_qubits if incumbent is not None else None,
                    "note": f"{len(pool)} embeddings, q_ref {q_ref}, budget {budget}"
                                  + (f", working region {int(opts['region'])} qubits" if opts["region"] is not None else "")}

        # ---- 2. the stage list, once per seed
        anneal_params = opts["anneal"]
        if isinstance(anneal_params, Mapping):
            anneal_params = AnnealParams(**anneal_params)
        weights = {**TIME_WEIGHTS, **(opts["time_split"] or {})}
        wgraph, usable = graph, fitting
        if opts["region"] is not None and incumbent is not None and graph.number_of_nodes() > int(opts["region"]):
            wgraph = _working_region(graph, [q for ch in incumbent.structure.chains for q in ch], int(opts["region"]))
            usable = [c for c in fitting if all(q in wgraph for ch in c.structure.chains for q in ch)]
        jobs = [_Job(P, wgraph, ratios, usable, incumbent, tuple(later), budget, int(opts["seed"]) + s,
                     float(opts["time_limit"]), weights, anneal_params, opts["anneal_steps"])
                for s in range(int(opts["seeds"]))]

        workers = int(opts["workers"])
        if workers > 1 and len(jobs) > 1:
            import multiprocessing as mp
            from concurrent.futures import ProcessPoolExecutor
            with ProcessPoolExecutor(max_workers=min(workers, len(jobs)), mp_context=mp.get_context("spawn")) as ex:
                outs = list(ex.map(_run_seed, jobs))
        else:
            outs = [_run_seed(j) for j in jobs]

        # ---- 3. the best seed (candidates found in a working region are re-read on the whole chip: more couplers can only help)
        if wgraph is not graph:
            for o in outs:
                c = o["candidate"]
                if c is not None:
                    o["candidate"] = make_candidate(P, graph, dict(c.embedding.chains), c.source, c.seed)
        best_i = 0
        for i, out in enumerate(outs):
            if i > 0 and _improves(obj, out["candidate"], outs[best_i]["candidate"]):
                best_i = i
        best = outs[best_i]["candidate"]
        if best is None:
            raise EmbeddingError("no embedding found")
        best.embedding.assert_valid(P, graph)             # never hand back something the search got wrong

        seeds = [{"seed": o["seed"], "psi_star": obj.psi(o["candidate"].structure), "n_qubits": o["candidate"].n_qubits,
                  "seconds": o["seconds"], "stages": o["stages"]} for o in outs]
        method = opts["method"] if opts["stages"] is None else "custom"
        result = EmbeddingResult(best, P, graph, ratios, bqm, offset, method, stages, q_ref, budget, baseline, seeds,
                                 outs[best_i]["seed"], [pool_log] + outs[best_i]["stages"], time.perf_counter() - t0)
        if opts["verbose"]:
            print(result.summary())
        return result

    # ---------------------------------------------------------------------------------------- program
    def program(self, bqm, embedding: dict, *, chain_strength: float | dict | None = None, f: float = 1.0, split: str = "level",
                level: float | None = None, chain_couplers: str = "all", chain_rule: str = "uniform", alpha: float = 1.0,
                floor: float = 1.0, placement: str = "load"):
        """(embedded spin bqm, info) for ANY embedding of `bqm`, for example the one the emulator already uses.
        Same options as EmbeddingResult.program."""
        return build(bqm, dict(embedding), self.graph, self.ratios, split=split, level=level, f=f,
                     chain_strength=chain_strength, chain_couplers=chain_couplers, chain_rule=chain_rule, alpha=alpha,
                     floor=floor, placement=placement)

    # ------------------------------------------------------------------------------------------ score
    def score(self, problem, embedding: dict, f: float = 1.0) -> dict:
        """The same metrics as EmbeddingResult.evaluate() for an embedding made elsewhere (the emulator's own, say)."""
        P, _, _ = as_problem(problem)
        cand = make_candidate(P, self.graph, dict(embedding), "given")
        rec = evaluate(P, cand.structure, self.ratios, None, f)
        rec.update({k: v for k, v in Objective(P, self.ratios).record(cand.structure, f).items()
                    if k.startswith(("cut_small", "c_min", "smallest_piece"))})
        return rec


def embed(problem, hardware, ratios=None, **options) -> EmbeddingResult:
    """One-call form: RangeAwareEmbedder(hardware, ratios).embed(problem, **options)."""
    return RangeAwareEmbedder(hardware, ratios).embed(problem, **options)


embed_bqm = embed_bqm_range_aware        # drop-in for dwave.embedding.embed_bqm, see r2_builder


# ================================================================================================ checks
def _run_checks():
    import json
    import sys

    quick = "quick" in sys.argv
    results = []

    def section(title):
        print(f"\n=== {title} ===")

    def check(name, cond, detail=""):
        results.append(bool(cond))
        print(f"[{'PASS' if cond else 'FAIL'}] {name}" + (f"   ({detail})" if detail else ""))

    def ising_energy(P, spins: dict) -> float:
        e = sum(P.h[i] * spins[P.variables[i]] for i in range(P.n))
        return float(e + sum(P.J[k] * spins[P.variables[a]] * spins[P.variables[b]] for k, (a, b) in enumerate(P.edges)))

    def valid(P, graph, res) -> bool:
        return res.candidate.embedding.check(P, graph) == []

    # --------------------------------------------------------------------------------- 1. input adapters
    section("1. Inputs: every way of giving the problem or the hardware gives the same thing")
    import dimod

    h0 = {"a": 3.0, "b": -2.0, "c": 5.0, "d": 1.0}
    J0 = {("a", "b"): 4.0, ("b", "c"): -6.0, ("c", "d"): 2.5, ("a", "d"): 1.5}
    spin_bqm = dimod.BinaryQuadraticModel.from_ising(h0, J0, 1.5)
    binary_bqm = spin_bqm.change_vartype("BINARY", inplace=False)
    Q, _off = binary_bqm.to_qubo()

    class WithMethod:
        def to_bqm(self):
            return spin_bqm

    class WithAttribute:
        bqm = spin_bqm

    variants = {"LogicalProblem": LogicalProblem.from_dicts(h0, J0), "spin bqm": spin_bqm, "binary bqm": binary_bqm,
                "(h, J)": (h0, J0), "(h, J, offset)": (h0, J0, 1.5), "QUBO dict": dict(Q), "to_bqm()": WithMethod(),
                ".bqm attribute": WithAttribute()}
    rng = np.random.default_rng(1)
    states = [{v: int(rng.choice([-1, 1])) for v in "abcd"} for _ in range(20)]
    ref_P, _, _ = as_problem(spin_bqm)
    ref = np.array([ising_energy(ref_P, s) for s in states])
    all_same = True
    for name, src in variants.items():
        P, _, off = as_problem(src)
        same_vars = set(P.variables) == set("abcd")
        e = np.array([ising_energy(P, s) for s in states])
        ok = same_vars and np.allclose(e - e[0], ref - ref[0])                    # equal up to a constant
        all_same &= ok
        if not ok:
            print(f"      {name}: variables {P.variables}, energy differences do not match")
    check("all eight forms give the same Ising problem (energies equal up to a constant)", all_same)

    P_b, _, off_b = as_problem(binary_bqm)
    s0 = states[0]
    x0 = {v: (s0[v] + 1) // 2 for v in s0}
    check("the offset returned for a binary bqm makes the Ising energy equal the binary energy",
          np.isclose(ising_energy(P_b, s0) + off_b, binary_bqm.energy(x0)))

    class FakeHardware:                                         # what the emulator's Hardware looks like from here
        graph = nx.cycle_graph(6)
        h_range = (-3.0, 3.0)
        j_range = (-1.0, 1.0)
        extended_j_range = (-2.0, 1.0)

    class FakeSampler:
        nodelist = list(range(5))
        edgelist = [(0, 1), (1, 2), (2, 3), (3, 4)]

    class WithConverter:
        def to_networkx_graph(self):
            return nx.path_graph(4)

    g1, r1 = as_hardware(nx.path_graph(3))
    g2, r2 = as_hardware(FakeHardware())
    g3, r3 = as_hardware(FakeSampler())
    g4, _ = as_hardware(WithConverter())
    g5, r5 = as_hardware(nx.path_graph(3), (5.0, 3.0))
    check("hardware forms: graph, .graph object (ratios from its ranges), sampler lists, converter, explicit ratios",
          g1.number_of_nodes() == 3 and r1 == Ratios() and g2.number_of_nodes() == 6 and r2 == Ratios(3.0, 2.0)
          and g3.number_of_edges() == 4 and g4.number_of_nodes() == 4 and r5 == Ratios(5.0, 3.0), f"{r2}")

    def raises(exc, fn):
        try:
            fn()
        except exc:
            return True
        except Exception:
            return False
        return False

    emb_small = RangeAwareEmbedder(nx.path_graph(6))
    check("bad problem, bad hardware, unknown option, unknown method, unknown stage are all refused with a clear error",
          raises(TypeError, lambda: as_problem(42)) and raises(TypeError, lambda: as_hardware("zephyr"))
          and raises(TypeError, lambda: emb_small.embed(spin_bqm, bogus=1)) and raises(ValueError, lambda: emb_small.embed(spin_bqm, method="magic"))
          and raises(ValueError, lambda: emb_small.embed(spin_bqm, stages=("pool", "magic"))))

    # ------------------------------------------------------------------------- real hardware (needs ocean)
    section("2. The methods on Zephyr(2,3) (needs dwave_networkx and minorminer)")
    try:
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            import dwave_networkx as dnx
        import minorminer  # noqa: F401
    except ImportError as exc:
        print(f"  skipped: {exc}")
        print(f"\n{sum(results)} of {len(results)} checks passed")
        return

    zep = dnx.zephyr_graph(2, 3)
    embedder = RangeAwareEmbedder(zep)
    T = 4.0 if quick else 10.0
    rng = np.random.default_rng(3)
    k6 = LogicalProblem.from_dicts({i: 100.0 * (1 + 2 ** (i % 3)) for i in range(6)},
                                   {(i, j): 20.0 * 2 ** (i % 3) * 2 ** (j % 3) for i in range(6) for j in range(i + 1, 6)})
    reg = nx.random_regular_graph(3, 10, seed=1)
    sparse = LogicalProblem.from_dicts({i: float(rng.normal() * 50) for i in range(10)},
                                       {(a, b): float(rng.normal() * 100) for a, b in reg.edges})

    print(f"  {'problem':<12}{'method':<14}{'psi*':>9}{'qubits':>8}{'gain':>7}{'seconds':>9}")
    for pname, P in (("OPF-like K6", k6), ("sparse 10", sparse)):
        std = embedder.embed(P, method="standard")
        check(f"{pname}: standard embedding is valid, uses exactly q_ref qubits and is not worse than the baseline",
              valid(P, zep, std) and std.n_qubits == std.q_ref and std.psi_star <= std.baseline["psi_star"] * (1 + 1e-9))
        print(f"  {pname:<12}{'standard':<14}{std.psi_star:>9.4g}{std.n_qubits:>8}{std.gain:>7.2f}{std.seconds:>9.1f}")
        by_method = {}
        for method in ("stage1", "negotiated", "anneal", "pipeline"):
            res = embedder.embed(P, method=method, time_limit=T, seed=0)
            by_method[method] = res
            print(f"  {pname:<12}{method:<14}{res.psi_star:>9.4g}{res.n_qubits:>8}{res.gain:>7.2f}{res.seconds:>9.1f}")
            start_psi = res.stage_log[0]["psi_star"]
            check(f"{pname}, {method}: valid, inside the budget {res.q_budget}, psi_star recomputed from scratch equals the reported one",
                  valid(P, zep, res) and res.within_budget and np.isclose(res.psi_star, psi_star(P, res.candidate.structure, 4.0)))
            check(f"{pname}, {method}: never worse than the best pool embedding that fits ({start_psi:.4g})",
                  res.psi_star <= start_psi * (1 + 1e-9))
            check(f"{pname}, {method}: TARGET stays within the time limit (+ 5 s)", res.seconds <= T + 5.0 + res.stage_log[0]["seconds"],
                  f"{res.seconds:.1f} s")
        check(f"{pname}: all methods used the same budget (q_ref + {DEFAULT_SLACK})",
              len({r.q_budget for r in by_method.values()}) == 1 and by_method["pipeline"].q_budget == by_method["pipeline"].q_ref + DEFAULT_SLACK)
        check(f"{pname}: TARGET the pipeline beats the standard embedding", by_method["pipeline"].psi_star < std.baseline["psi_star"],
              f"{by_method['pipeline'].psi_star:.4g} vs {std.baseline['psi_star']:.4g}")

    # ---------------------------------------------------------------------------------------- 3. options
    section("3. Options: stages, budget, given embeddings, seeds, repeatability, parallel seeds")
    P = k6
    a = embedder.embed(P, method="pipeline", time_limit=T)
    b = embedder.embed(P, stages=("negotiated", "anneal"), time_limit=T)
    check("an explicit stage list equals the named method (pool is added in front when missing)",
          [s["stage"] for s in a.stage_log] == [s["stage"] for s in b.stage_log] == ["pool", "negotiated", "anneal"],
          f"{[s['stage'] for s in b.stage_log]}")

    qb = a.q_ref + 1
    c = embedder.embed(P, method="anneal", q_budget=qb, time_limit=T)
    check(f"an explicit q_budget is respected ({qb})", c.q_budget == qb and c.n_qubits <= qb, f"{c.n_qubits} qubits")

    std = embedder.embed(P, method="standard")
    d = embedder.embed(P, method="stage1", given=[std.embedding], time_limit=T)
    check("a given embedding joins the pool and the result is never worse than it", d.psi_star <= std.psi_star * (1 + 1e-9),
          f"{d.psi_star:.4g} <= {std.psi_star:.4g}")

    fast = dict(stages=("anneal",), anneal_steps=150, time_limit=60.0)
    e1 = embedder.embed(P, seed=5, **fast)
    e2 = embedder.embed(P, seed=5, **fast)
    same = {v: frozenset(ch) for v, ch in e1.embedding.items()} == {v: frozenset(ch) for v, ch in e2.embedding.items()}
    check("a fixed seed with a step-limited annealer gives the identical embedding twice", same)

    e3 = embedder.embed(P, seed=5, seeds=3, **fast)
    check("three seeds are never worse than the first of them, and all three are reported",
          e3.psi_star <= e1.psi_star * (1 + 1e-9) and len(e3.seeds) == 3, f"{[round(s['psi_star'], 4) for s in e3.seeds]}")
    e4 = embedder.embed(P, seed=5, seeds=3, workers=2, **fast)
    check("running the seeds in parallel processes gives the same winner as running them one after the other",
          np.isclose(e4.psi_star, e3.psi_star) and e4.best_seed == e3.best_seed, f"seed {e4.best_seed} vs {e3.best_seed}")

    reg_core = [q for ch in std.embedding.values() for q in ch]
    region_graph = _working_region(zep, reg_core, 70)
    check("the working region contains the starting qubits and has about the requested size",
          set(reg_core) <= set(region_graph.nodes) and region_graph.number_of_nodes() <= max(70, len(reg_core)),
          f"{region_graph.number_of_nodes()} of {zep.number_of_nodes()} qubits")
    rg = embedder.embed(P, stages=("anneal",), anneal_steps=150, time_limit=60.0, region=70)
    check("with a working region the result is valid on the whole chip and not worse than its start",
          valid(P, zep, rg) and rg.psi_star <= rg.stage_log[0]["psi_star"] * (1 + 1e-9), f"{rg.psi_star:.4g}")

    # --------------------------------------------------------------------------------------- 4. programming
    section("4. Programming: the embedded model has the logical energies, chain strength comes last")
    logical = dimod.BinaryQuadraticModel.from_ising({i: float(k6.h[i]) for i in range(6)},
                                                    {(int(x), int(y)): float(v) for (x, y), v in zip(k6.edges, k6.J)}, 7.0)
    r = embedder.embed(logical, method="stage1", time_limit=T)
    emb_bqm, info = r.program(f=1.0)

    def intact_ok(res, logical_bqm, embedded, binary=False, n=30):
        rr = np.random.default_rng(2)
        for _ in range(n):
            s = {v: int(rr.choice([-1, 1])) for v in logical_bqm.variables}
            sample = {q: s[v] for v, ch in res.embedding.items() for q in ch}
            want = logical_bqm.energy({v: (x + 1) // 2 for v, x in s.items()} if binary else s)
            if not np.isclose(embedded.energy(sample), want, rtol=1e-9, atol=1e-6):
                return False
        return True

    check("intact chains reproduce the logical energy exactly, offset included", intact_ok(r, logical, emb_bqm))
    check("info reports the same psi_star as the result and J_F = f * psi", np.isclose(info["psi_star"], r.psi_star)
          and np.isclose(info["chain_strength"], info["psi"]), f"{info['chain_strength']:.4g}")
    _, info5 = r.program(chain_strength=5.0)
    check("an explicit chain strength is used as given", info5["chain_strength"] == 5.0)
    ap_bqm, ap_info = r.program(chain_rule="a_priori", placement="chain_aware")
    cs = np.array(list(ap_info["chain_strengths"].values()))
    check("a-priori chain strengths: one per chain, between psi and kappa * psi, intact chains keep the logical energy",
          len(cs) == len(r.embedding) and cs.min() >= ap_info["psi"] * (1 - 1e-9)
          and cs.max() <= r.ratios.kappa * ap_info["psi"] * (1 + 1e-9) and intact_ok(r, logical, ap_bqm),
          f"strengths {cs.min():.4g} .. {cs.max():.4g}, psi {ap_info['psi']:.4g}")
    via_dict, _ = r.program(chain_strength=ap_info["chain_strengths"], placement="chain_aware")
    check("passing those strengths back as a dict builds the same model",
          all(np.isclose(via_dict.get_quadratic(u, v), w) for (u, v), w in ap_bqm.quadratic.items()))

    drop_in = embed_bqm(logical, r.embedding, zep, None, ratios=r.ratios)
    same_model = (set(drop_in.variables) == set(emb_bqm.variables)
                  and all(np.isclose(drop_in.linear[v], emb_bqm.linear[v]) for v in emb_bqm.variables)
                  and all(np.isclose(drop_in.get_quadratic(u, v), w) for (u, v), w in emb_bqm.quadratic.items()))
    check("embed_bqm (the drop-in) builds the same model as result.program()", same_model)
    via_embedder = embedder.program(logical, r.embedding)[0]
    check("embedder.program() on a given embedding builds the same model as result.program()",
          all(np.isclose(via_embedder.get_quadratic(u, v), w) for (u, v), w in emb_bqm.quadratic.items()))

    bin_logical = logical.change_vartype("BINARY", inplace=False)
    rb = embedder.embed(bin_logical, method="standard")
    emb_b, _ = rb.program()
    check("a binary bqm in gives an embedded model whose energies match the binary energies", intact_ok(rb, bin_logical, emb_b, binary=True))

    even_bqm, info_even = r.program(split="even")
    check("split='even' (the baseline) is also available and has psi_star no better than the level split",
          info_even["psi"] >= info["psi"] * (1 - 1e-9), f"{info_even['psi']:.4g} vs {info['psi']:.4g}")

    # ------------------------------------------------------------------------------------------ 5. reports
    section("5. Reports: footprint, summary, scoring an embedding made elsewhere")
    fp = r.footprint()
    try:
        json.dumps(fp)
        serial = True
    except TypeError:
        serial = False
    need = {"n_qubits", "mean_chain_length", "max_chain_length", "psi_star", "baseline_psi_star", "gain", "D_norm_capped",
            "D_norm_even", "cut_small_capped", "q_ref", "q_budget"}
    check("footprint() is JSON-serialisable and has the fields other modules stamp into result files", serial and need <= set(fp),
          f"missing {sorted(need - set(fp))}")
    sc = embedder.score(k6, std.embedding)
    check("score() of an outside embedding agrees with the result of the same embedding", np.isclose(sc["psi_star"], std.psi_star))
    check("summary() is a readable string that names every stage", all(s in r.summary() for s in ("pool", "stage1")))

    # ----------------------------------------------------------------------------------------- 6. failures
    section("6. Failure paths")
    check("a problem that cannot be embedded raises EmbeddingError and says what to do",
          raises(EmbeddingError, lambda: RangeAwareEmbedder(nx.path_graph(4)).embed(k6, method="pipeline", time_limit=2.0)))
    tight = embedder.embed(k6, method="standard", q_budget=std.q_ref - 1)
    check("a budget below what the standard embedder needs gives a valid result that is flagged as over budget",
          valid(k6, zep, tight) and not tight.within_budget, f"{tight.n_qubits} qubits, budget {tight.q_budget}")

    # ------------------------------------------------------------------------------------------- 7. exact
    section("7. The exact stage on tiny hardware (K_4,4)")
    k44 = nx.complete_bipartite_graph(4, 4)
    tri = LogicalProblem.from_dicts({0: 30.0, 1: 5.0, 2: 12.0}, {(0, 1): 40.0, (1, 2): 9.0, (0, 2): 25.0})
    try:
        from .r5c_exact import brute_force
    except ImportError:
        from r5c_exact import brute_force
    ex = RangeAwareEmbedder(k44).embed(tri, stages=("exact",), q_budget=6, time_limit=30.0)
    bf = brute_force(tri, k44, Ratios(), 6)
    start = ex.stage_log[0]["psi_star"]
    check("exact stage: valid, inside the budget and never worse than the pool", valid(tri, k44, ex) and ex.within_budget
          and ex.psi_star <= start * (1 + 1e-9), f"{ex.psi_star:.4g} <= {start:.4g}")
    check("exact stage: not better than the brute-force optimum (that would mean a bug)", bf is None or ex.psi_star >= bf.psi - 1e-9,
          f"{ex.psi_star:.4g} vs {None if bf is None else bf.psi:.4g}")
    print("  " + ex.summary().replace("\n", "\n  "))

    print(f"\n{sum(results)} of {len(results)} checks passed")


if __name__ == "__main__":
    _run_checks()