"""DC-OPF embedding dataset. Run this file directly in the project environment.

Edit the execution block below. The pilot and full runs share one SQLite file.
Restart after interruption with the same settings. Increasing sampling_seeds
adds matched runs. Use a new database for changes to the experimental design.

Start with v_embeddings (Ocean / UTC), v_allocations, v_chains, v_runs or
v_reads. Join using problem_id, embedding_id, allocation_id or run_id. Hold
out whole networks, keeping variants and matched trials together. The graph
identifies the labeled logical topology, so geometry can be reused across
different coefficients. The control flag is assigned before any sampling.

Array BLOBs are compressed NPZ, readable with unpack_arrays(). Physical
columns follow programs.arrays['labels']. Logical columns and chain indices
follow logical_variables.position. Read bits are packed little-endian.
Use unpack_bits(blob, count) for binary values, or 2*bits-1 for spins.
One run is one programming cycle. Its deterministic Hamiltonian is shared
across seeds (no gauge or ICE). Energy of the programmed array omits offsets.
The ideal physical and original logical energies include their offsets.

All rates are fractions. Good means a raw, feasible dispatch within 10% of
the certified discrete cost. No repairs or descent. Tail energy averages
the lowest 10% within each batch. For equal-budget comparisons filter v_runs
by seed_index before aggregating if a collection is still in progress.
physical_connections.edges stores (qubit, qubit, owner, owner), including
unused contacts. sampling_runs.decoded_arrays contains the per-read dispatch,
branch flows, angles and constraint residuals, with their column labels.
"""
from __future__ import annotations

import hashlib
import io
import json
import math
import os
import sqlite3
import sys
from collections import defaultdict
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import asdict
from datetime import datetime, timedelta
from functools import lru_cache
from importlib import metadata
from itertools import product
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if __name__ in ("__main__", "__mp_main__"):
    sys.path.insert(0, str(ROOT))
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ[key] = "1"

import dimod
import networkx as nx
import numpy as np
import pandapower as pp
import pandapower.networks as pn

from homemade_grids import small_grids
from solvers.exact_discrete_solver import ExactDiscreteSolver
from solvers.qubo_formulator import QuboFormulator
from solvers.simulated_quantum_annealing import (
    EmbeddedProblem, EmulatedQPU, Hardware, ProgrammingConfig, SAFreezeout,
    Schedule, build_embedding, find_embeddings,
)
from solvers.simulated_quantum_annealing.s1_hardware import dynamic_range
from solvers.simulated_quantum_annealing.s2_embedding import (
    EmbeddingError, source_graph, validate_embedding,
)
from solvers.simulated_quantum_annealing.s4_postprocess import broken_chains, chain_indices


# Only the parent writes SQLite. Each completed job is an atomic checkpoint.
SCHEMA = """
CREATE TABLE IF NOT EXISTS study(
    id INTEGER PRIMARY KEY CHECK(id=1), created TEXT, settings TEXT,
    provenance TEXT, hardware BLOB, source TEXT);
CREATE TABLE IF NOT EXISTS networks(
    network_id TEXT PRIMARY KEY, network TEXT, load REAL, demand_mw REAL, snapshot TEXT);
CREATE TABLE IF NOT EXISTS designs(
    problem_id TEXT PRIMARY KEY, spec TEXT, status TEXT, detail TEXT);
CREATE TABLE IF NOT EXISTS problems(
    problem_id TEXT PRIMARY KEY REFERENCES designs, network_id TEXT REFERENCES networks,
    graph_id TEXT, step_mw REAL, encoding TEXT, penalty REAL, n_logical INTEGER,
    n_edges INTEGER, density REAL, logical_range REAL, ising_offset REAL,
    qubo_offset REAL, config TEXT, complexity TEXT, registry TEXT, constraints_json TEXT,
    objective_json TEXT, physics TEXT);
CREATE TABLE IF NOT EXISTS reference_solutions(
    problem_id TEXT PRIMARY KEY REFERENCES problems, status TEXT, optimum REAL,
    solution TEXT, diagnostics TEXT);
CREATE TABLE IF NOT EXISTS logical_variables(
    problem_id TEXT REFERENCES problems, position INTEGER, label TEXT,
    kind TEXT, asset TEXT, weight_mw REAL, h REAL, qubo_bias REAL,
    PRIMARY KEY(problem_id,position)) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS logical_interactions(
    problem_id TEXT REFERENCES problems, u INTEGER, v INTEGER, j REAL, qubo_bias REAL,
    PRIMARY KEY(problem_id,u,v)) WITHOUT ROWID;

CREATE TABLE IF NOT EXISTS searches(
    graph_id TEXT PRIMARY KEY, representative TEXT REFERENCES problems,
    seconds REAL, n_unique INTEGER, n_selected INTEGER);
CREATE TABLE IF NOT EXISTS attempts(
    graph_id TEXT REFERENCES searches, attempt INTEGER, method TEXT, seed INTEGER,
    seconds REAL, status TEXT, embedding_id TEXT, details TEXT,
    PRIMARY KEY(graph_id,attempt)) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS embeddings(
    embedding_id TEXT PRIMARY KEY, graph_id TEXT REFERENCES searches, method TEXT,
    layout_seed INTEGER, layout_json TEXT, n_physical INTEGER, longest INTEGER,
    mean_length REAL, length_rms REAL, n_chained INTEGER, selected INTEGER, controlled INTEGER);
CREATE INDEX IF NOT EXISTS graph_lookup ON embeddings(graph_id,selected);
CREATE TABLE IF NOT EXISTS chains(
    embedding_id TEXT REFERENCES embeddings, position INTEGER, qubits TEXT,
    length INTEGER, bonds INTEGER, diameter INTEGER, branches INTEGER, contacts INTEGER,
    PRIMARY KEY(embedding_id,position)) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS physical_connections(
    embedding_id TEXT PRIMARY KEY REFERENCES embeddings, edges BLOB);
CREATE TABLE IF NOT EXISTS allocations(
    allocation_id TEXT PRIMARY KEY, problem_id TEXT REFERENCES problems,
    embedding_id TEXT REFERENCES embeddings, rule TEXT, multiplier REAL,
    allocation_seed INTEGER, requested_strength REAL, physical_offset REAL,
    UNIQUE(problem_id,embedding_id,rule,multiplier));
CREATE TABLE IF NOT EXISTS skipped_allocations(
    allocation_id TEXT PRIMARY KEY, problem_id TEXT REFERENCES problems,
    embedding_id TEXT REFERENCES embeddings, rule TEXT, multiplier REAL, reason TEXT);
CREATE TABLE IF NOT EXISTS programs(
    allocation_id TEXT PRIMARY KEY REFERENCES allocations, scale REAL, binding TEXT,
    ideal_range REAL, programmed_range REAL, landscape_correlation REAL,
    relative_error REAL, erased INTEGER, min_bond REAL, diagnostics TEXT,
    arrays BLOB, fingerprint TEXT);
CREATE TABLE IF NOT EXISTS chain_features(
    allocation_id TEXT REFERENCES allocations, position INTEGER, strength REAL,
    field_l1 REAL, external_l1 REAL, peak_load REAL, rms_load REAL, min_bond REAL,
    PRIMARY KEY(allocation_id,position)) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS calculated_features(
    allocation_id TEXT REFERENCES allocations, position INTEGER DEFAULT -1,
    name TEXT, version TEXT, value REAL, PRIMARY KEY(allocation_id,position,name,version)
) WITHOUT ROWID;

CREATE TABLE IF NOT EXISTS sampling_runs(
    run_id INTEGER PRIMARY KEY, allocation_id TEXT REFERENCES programs,
    seed_index INTEGER, seed INTEGER, sampler_seed INTEGER, n_reads INTEGER,
    mean_energy REAL, tail_energy REAL, best_energy REAL, mean_broken REAL,
    multi_broken REAL, intact_rate REAL, feasible_rate REAL, good_rate REAL,
    best_feasible_cost REAL, sampling_seconds REAL, cycle TEXT, info TEXT,
    decoded_arrays BLOB, UNIQUE(allocation_id,seed_index));
CREATE TABLE IF NOT EXISTS chain_outcomes(
    run_id INTEGER REFERENCES sampling_runs, position INTEGER,
    n_broken INTEGER, n_tied INTEGER, PRIMARY KEY(run_id,position)) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS reads(
    run_id INTEGER REFERENCES sampling_runs, read_index INTEGER,
    physical_bits BLOB, logical_bits BLOB, broken_ids TEXT, tie_bits BLOB,
    break_fraction REAL, ideal_energy REAL, programmed_energy REAL, energy REAL,
    cost REAL, imbalance_mw REAL, overload_mw REAL, bounds_ok INTEGER,
    encoded_ok INTEGER, feasible INTEGER, good INTEGER,
    PRIMARY KEY(run_id,read_index)) WITHOUT ROWID;

CREATE VIEW IF NOT EXISTS v_candidates AS
    SELECT n.network,n.load,n.demand_mw,p.problem_id,p.graph_id,p.step_mw,p.encoding,
           p.penalty,p.n_logical,p.n_edges,p.density,p.logical_range,
           e.embedding_id,e.method,e.n_physical,e.longest,e.mean_length,
           e.length_rms,e.n_chained,e.controlled,a.allocation_id,a.rule,a.multiplier,
           a.requested_strength,g.scale,g.binding,g.ideal_range,g.programmed_range,
           g.landscape_correlation,g.relative_error,g.erased,g.min_bond
    FROM allocations a JOIN problems p USING(problem_id) JOIN networks n USING(network_id)
    JOIN embeddings e USING(embedding_id) JOIN programs g USING(allocation_id);
CREATE VIEW IF NOT EXISTS v_runs AS
    SELECT c.*,s.run_id,s.seed_index,s.seed,s.sampler_seed,s.n_reads,s.mean_energy,
           s.tail_energy,s.best_energy,s.mean_broken,s.multi_broken,s.intact_rate,
           s.feasible_rate,s.good_rate,s.best_feasible_cost,s.sampling_seconds
    FROM sampling_runs s JOIN v_candidates c USING(allocation_id);
CREATE VIEW IF NOT EXISTS v_allocations AS
    SELECT * FROM v_candidates JOIN (
        SELECT allocation_id,count(*) AS n_seeds,sum(n_reads) AS total_reads,
               avg(mean_energy) AS mean_energy,avg(tail_energy) AS mean_tail_energy,
               min(best_energy) AS best_energy,avg(mean_broken) AS mean_broken,
               avg(multi_broken) AS multi_broken,avg(intact_rate) AS intact_rate,
               avg(feasible_rate) AS feasible_rate,avg(good_rate) AS good_rate,
               avg(good_rate>0) AS batch_hit_rate,min(best_feasible_cost) AS best_feasible_cost
        FROM sampling_runs GROUP BY allocation_id
    ) USING(allocation_id);
CREATE VIEW IF NOT EXISTS v_embeddings AS
    SELECT * FROM v_allocations WHERE rule='ocean' AND multiplier=1;
CREATE VIEW IF NOT EXISTS v_chains AS
    SELECT a.problem_id,a.embedding_id,a.allocation_id,a.rule,a.multiplier,
           c.position,v.label,v.kind,v.asset,v.weight_mw,v.h,c.qubits,c.length,
           c.bonds,c.diameter,c.branches,c.contacts,f.strength,f.field_l1,f.external_l1,
           f.peak_load,f.rms_load,f.min_bond,x.n_reads,x.break_rate,x.tie_rate
    FROM allocations a JOIN chains c USING(embedding_id)
    JOIN logical_variables v USING(problem_id,position)
    JOIN chain_features f USING(allocation_id,position)
    JOIN (SELECT allocation_id,position,sum(n_reads) AS n_reads,
                 1.0*sum(n_broken)/sum(n_reads) AS break_rate,
                 1.0*sum(n_tied)/sum(n_reads) AS tie_rate
          FROM chain_outcomes JOIN sampling_runs USING(run_id)
          GROUP BY allocation_id,position) x USING(allocation_id,position);
CREATE VIEW IF NOT EXISTS v_reads AS
    SELECT a.problem_id,a.embedding_id,s.allocation_id,s.seed_index,s.seed,r.*
    FROM reads r JOIN sampling_runs s USING(run_id) JOIN allocations a USING(allocation_id);
CREATE VIEW IF NOT EXISTS chain_breaks AS
    SELECT r.run_id,r.read_index,j.value AS position FROM reads r,json_each(r.broken_ids) j;
CREATE VIEW IF NOT EXISTS programming_cycles AS
    SELECT run_id,allocation_id,seed,sampler_seed,n_reads,cycle FROM sampling_runs;
"""


def clean(value):
    if isinstance(value, np.generic):
        return clean(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, np.ndarray):
        return clean(value.tolist())
    if isinstance(value, (tuple, list)):
        return [clean(v) for v in value]
    return value


def dump(value):
    return json.dumps(clean(value), sort_keys=True, separators=(",", ":"), allow_nan=False)


def identity(*parts):
    return hashlib.sha256(dump(parts).encode()).hexdigest()[:24]


def seed_for(*parts):
    return int(identity(*parts)[:8], 16) % (2**31 - 1)


def arrays(**values):
    stream = io.BytesIO()
    np.savez_compressed(stream, **values)
    return stream.getvalue()


def unpack_arrays(blob):
    with np.load(io.BytesIO(blob), allow_pickle=False) as data:
        return dict(data)


def unpack_bits(blob, count):
    return np.unpackbits(np.frombuffer(blob, np.uint8), count=count, bitorder="little").astype(np.int8)


def pack(values):
    return np.packbits(values, axis=1, bitorder="little")


def insert(db, table, *row):
    params = ",".join("?" for _ in row)
    return db.execute(f"INSERT INTO {table} VALUES ({params})", row)


def insert_many(db, table, rows):
    if rows:
        params = ",".join("?" for _ in rows[0])
        db.executemany(f"INSERT INTO {table} VALUES ({params})", rows)


# Two fixed additional grids. Ratings are input data in kA. All screening,
# PTDF calculations, discretization and line constraints stay in QuboFormulator.
def example_grid(name):
    if name == "two_areas5":
        loads = [(1, 60), (3, 90), (4, 70)]
        generators = [(0, 130, 12, 0), (1, 90, 18, 0), (3, 100, 52, 0), (4, 90, 67, 0)]
        lines = [(0, 1, 6, .40), (1, 2, 8, .15), (0, 2, 10, .13),
                 (2, 3, 8, .14), (2, 4, 10, .13), (3, 4, 6, .4)]
    elif name == "mesh6":
        loads = [(1, 50), (2, 85), (4, 65), (5, 80)]
        generators = [(0, 150, 9, .015), (1, 60, 28, .12), (2, 30, 55, .2),
                      (3, 160, 16, .04), (4, 70, 39, .06), (5, 40, 64, .08)]
        lines = [(i, (i+1) % 6, 8, .23) for i in range(6)] + [(0, 3, 5, .30), (1, 4, 9, .18)]
    else:
        raise ValueError(f"Unknown grid {name}")
    net = pp.create_empty_network(name=name)
    for _ in range(max(max(i, j) for i, j, _, _ in lines) + 1):
        pp.create_bus(net, vn_kv=230.)
    for i, demand in loads:
        pp.create_load(net, bus=i, p_mw=demand)
    for i, cap, linear, quadratic in generators:
        limits = dict(bus=i, min_p_mw=0., max_p_mw=float(cap))
        if i == 0:
            asset, kind = pp.create_ext_grid(net, **limits), "ext_grid"
        else:
            asset, kind = pp.create_gen(net, p_mw=0., controllable=True, **limits), "gen"
        pp.create_poly_cost(net, asset, kind, cp1_eur_per_mw=linear, cp2_eur_per_mw2=quadratic)
    for i, j, x, rating in lines:
        pp.create_line_from_parameters(net, i, j, length_km=1., r_ohm_per_km=.1,
                                       x_ohm_per_km=x, c_nf_per_km=0., max_i_ka=rating)
    return net


def network(spec):
    name, load, step, _, _ = spec
    if name in ("two_areas5", "mesh6"):
        net = example_grid(name)
    elif name in ("case3_low_gen", "case3_high_gen", "case4_low_gen", "case4_high_gen"):
        net = getattr(small_grids, name)()
    else:
        net = getattr(pn, name)()
    demand = float(net.load.p_mw.sum())
    target = round(demand * load / step) * step
    net.load.loc[:, "p_mw"] = net.load.p_mw.astype(float) * (target / demand)
    return net, target


def options(spec):
    _, _, step, encoding, penalty = spec
    return dict(formulation="dc_ptdf", mw_precision=step, encoding=encoding,
                penalty_safety=penalty, rebalance_slack=False, feasibility_tol_mw=1e-6)


def coefficients(bqm):
    return dict(offset=bqm.offset, linear=dict(bqm.linear),
                quadratic=sorted((min(u, v), max(u, v), x) for u, v, x in bqm.iter_quadratic()))


def graph_key(logical):
    return identity(list(logical.variables), sorted((min(u, v), max(u, v))
                    for u, v, j in logical.iter_quadratic() if j != 0))


def problem_key(name, model):
    return identity(name, coefficients(model.bqm), model.variables, model._model.load)


def prepare(spec):
    name, load, step, encoding, penalty = spec
    try:
        net, target = network(spec)
        formulator = QuboFormulator(**options(spec))
        model = formulator.formulate(net)
    except (ValueError, np.linalg.LinAlgError) as error:
        return str(error)
    logical = model.bqm.spin
    if not logical.num_interactions:
        return "No logical interactions"
    solution, info = ExactDiscreteSolver(**options(spec), compute_strict=False,
                                        balance_tol_mw=1e-6, line_tol_mw=1e-6,
                                        time_limit_s=CFG["reference_seconds"]).solve_opf(net)
    status = info["status"]
    proven = status == "Success" and info["algorithmic_metrics"]["proven_optimal"]
    optimum = float(solution["cost_eur_per_hr"]) if proven else None
    pid = identity(spec)
    nid = identity(name, load, target)
    gid = graph_key(logical)
    m = model._model
    physical = dict(buses=m.pos, lines=m.lines, assets=m.assets, load=m.load, costs=m.costs,
                    bounds=m.bounds, H=m.H, full_H=m.full_H, X=m.X, ref_bus=m.ref_bus)
    tags = {}
    for kind, assets in model.variables.items():
        for asset, reg in assets.items():
            for label, weight in zip(reg["bits"], reg["weights"], strict=True):
                tags[label] = kind, str(asset), float(weight)
    pos = {v: i for i, v in enumerate(logical.variables)}
    variables = [(pid, i, v, *tags[v], float(logical.linear[v]), float(model.bqm.linear[v]))
                 for v, i in pos.items()]
    edges = [(pid, min(pos[u], pos[v]), max(pos[u], pos[v]), float(j),
              float(model.bqm.get_quadratic(u, v))) for u, v, j in logical.iter_quadratic()]
    n = len(pos)
    return dict(
        key=problem_key(name, model), status=status, proven=proven,
        network=(nid, name, load, target, pp.to_json(net)),
        problem=(pid, nid, gid, step, encoding, penalty, n, len(edges), 2*len(edges)/(n*(n-1)),
                 dynamic_range([*logical.linear.values(), *logical.quadratic.values()]),
                 float(logical.offset), float(model.bqm.offset), dump(asdict(formulator.config)),
                 dump(model.complexity), dump(model.variables),
                 dump({k: asdict(c) for k, c in model.constraints.items()}),
                 dump(coefficients(model.objective)), dump(physical)),
        reference=(pid, status, optimum, dump(solution), dump(info)), variables=variables, edges=edges)


def save_problem(db, spec, result):
    pid = identity(spec)
    if isinstance(result, str):
        insert(db, "designs", pid, dump(spec), "rejected", result)
        print(f"  Skipped {spec}: {result}", flush=True)
        return
    status = "ready" if result["proven"] else "uncertified"
    detail = result["key"]
    if status == "uncertified":
        print(f"  Skipped {spec}: {result['status']}", flush=True)
    db.execute("INSERT OR IGNORE INTO networks VALUES (?,?,?,?,?)", result["network"])
    insert(db, "designs", pid, dump(spec), status, detail)
    insert(db, "problems", *result["problem"])
    insert(db, "reference_solutions", *result["reference"])
    insert_many(db, "logical_variables", result["variables"])
    insert_many(db, "logical_interactions", result["edges"])


# The same cached model serves all layouts of one problem within a worker.
CFG = {}


def initialize(settings):
    global CFG
    CFG = settings


@lru_cache(maxsize=1)
def device():
    hw = Hardware.ideal_zephyr(m=CFG["zephyr_m"])
    levels = 2**CFG["bits"]
    config = ProgrammingConfig(dac_step_h=(hw.h_range[1]-hw.h_range[0])/levels,
                               dac_step_j=(hw.j_range[1]-hw.j_range[0])/levels)
    sampler = SAFreezeout(hw, Schedule.from_csv(), freeze_s=CFG["freeze_s"],
                          num_sweeps=CFG["sweeps"])
    return EmulatedQPU(hw, config, sampler)


@lru_cache(maxsize=6)
def rebuild(spec, expected, gid):
    net, _ = network(spec)
    model = QuboFormulator(**options(spec)).formulate(net)
    if problem_key(spec[0], model) != expected or graph_key(model.bqm.spin) != gid:
        raise RuntimeError(f"Stored problem changed for {spec}")
    return model


def geometry(eid, mapping, graph):
    owner = {q: i for i, chain in enumerate(mapping) for q in chain}
    contacts = [0]*len(mapping)
    edges = []
    for q, i in owner.items():
        for r in graph[q]:
            if r not in owner or r <= q:
                continue
            j = owner[r]
            edges.append((q, r, i, j))
            if i != j:
                contacts[i] += 1
                contacts[j] += 1
    chains = []
    for i, chain in enumerate(mapping):
        g = graph.subgraph(chain)
        chains.append((eid, i, dump(chain), len(chain), g.number_of_edges(), nx.diameter(g),
                       sum(d > 2 for _, d in g.degree()), contacts[i]))
    return chains, (eid, arrays(edges=np.asarray(edges, dtype=np.int32).reshape(-1, 4)))


def generate_layouts(job):
    spec, expected, gid = job
    logical = rebuild(*job).bqm.spin
    hw = device().hardware
    src = source_graph(logical)
    start = perf_counter()
    seeds = [seed_for(CFG["seed"], "layout", gid, i) for i in range(CFG["layout_trials"])]
    try:
        found = find_embeddings(logical, hw, methods=CFG["methods"], seeds=seeds,
                                timeout=CFG["timeout"], verbose=False)
    except EmbeddingError as exc:
        attempt = (gid, 0, "precheck", None, 0., "failed", None, dump(str(exc)))
        return perf_counter()-start, [attempt], [], [], []

    proposals = [(a, found[a["label"]]["embedding"] if a["ok"] else None)
                 for a in found.attempts]
    if "clique" in found:
        # Hold the physical chains fixed, and change which bit occupies each.
        original = found["clique"]["embedding"]
        active = [v for v in src if src.degree(v)]
        for index in range(CFG["permutations"]):
            tick = perf_counter()
            seed = seed_for(CFG["seed"], "permute", gid, index)
            order = np.random.default_rng(seed).permutation(len(active))
            permuted = dict(original)
            permuted.update({v: original[active[j]] for v, j in zip(active, order)})
            record = dict(method="clique_permutation", seed=seed, ok=True)
            try:
                validate_embedding(permuted, src, hw.graph)
            except EmbeddingError as exc:
                record.update(ok=False, error=str(exc))
                permuted = None
            record["seconds"] = perf_counter()-tick
            proposals.append((record, permuted))

    attempts, unique = [], {}
    buckets = defaultdict(list)
    for i, (record, layout) in enumerate(proposals):
        method, seed = record["method"], record["seed"]
        eid, status = None, "failed"
        if layout is not None:
            mapping = [sorted(map(int, layout[v])) for v in logical.variables]
            eid = identity(gid, mapping)
            lengths = list(map(len, mapping))
            status = "duplicate" if eid in unique else "valid"
            if eid not in unique:
                unique[eid] = (method, seed, mapping, lengths)
                if sum(lengths) > CFG["qubit_limit"]:
                    status = "over_budget"
                else:
                    buckets[method].append(eid)
        attempts.append((gid, i, method, seed, record["seconds"], status, eid, dump(record)))

    # Interleave generators and retain the compact Minorminer reference.
    if buckets.get("minorminer"):
        pool = buckets["minorminer"]
        best = min(pool, key=lambda x: (sum(unique[x][3]), max(unique[x][3])))
        pool.insert(0, pool.pop(pool.index(best)))
    ordered = [ids[i] for i in range(max(map(len, buckets.values()), default=0))
               for ids in buckets.values() if i < len(ids)]
    selected = set(ordered[:CFG["layouts"]])
    controls = set(ordered[:min(CFG["controls"], CFG["layouts"])])
    embeddings, chains, connections = [], [], []
    for eid, (method, seed, mapping, lengths) in unique.items():
        embeddings.append((eid, gid, method, seed, dump(mapping), sum(lengths), max(lengths),
                           float(np.mean(lengths)), float(np.sqrt(np.mean(np.square(lengths)))),
                           sum(n > 1 for n in lengths), int(eid in selected), int(eid in controls)))
        rows, edges = geometry(eid, mapping, hw.graph)
        chains.extend(rows)
        connections.append(edges)
    return perf_counter()-start, attempts, embeddings, chains, connections


def save_layouts(db, job, result):
    spec, _, gid = job
    seconds, attempts, embeddings, chains, edges = result
    selected = sum(row[-2] for row in embeddings)
    insert(db, "searches", gid, identity(spec), seconds, len(embeddings), selected)
    insert_many(db, "attempts", attempts)
    insert_many(db, "embeddings", embeddings)
    insert_many(db, "chains", chains)
    insert_many(db, "physical_connections", edges)
    if selected < CFG["layouts"]:
        print(f"  {spec}: {selected}/{CFG['layouts']} unique eligible layouts", flush=True)


# Secondary controls only. Transfer a fixed share of an Ocean split onto one
# random site, without changing its sum, chain edges or chain strengths.
def redistribute(base, rule, seed):
    physical = base.physical.copy()
    ar = base.ideal
    share = CFG["shift_share"]
    h_rng, j_rng = map(np.random.default_rng, np.random.SeedSequence(seed).spawn(2))
    if rule in ("fields", "both"):
        changed = False
        for chain in base.embedding.values():
            if len(chain) < 2:
                continue
            total = math.fsum(physical.linear[q] for q in chain)
            if not total:
                continue
            chosen = h_rng.choice(chain)
            for q in chain:
                value = (1-share)*physical.linear[q] + (share*total if q == chosen else 0.)
                physical.set_linear(q, value)
            changed = True
        if not changed:
            return None
    if rule in ("couplers", "both"):
        groups = defaultdict(list)
        for k in np.flatnonzero(~base.is_chain):
            i, j = base.owner[ar.rows[k]], base.owner[ar.cols[k]]
            groups[min(i, j), max(i, j)].append(k)
        changed = False
        for sites in groups.values():
            if len(sites) < 2:
                continue
            total = math.fsum(ar.J[sites])
            if not total:
                continue
            chosen = j_rng.choice(sites)
            for k in sites:
                value = (1-share)*ar.J[k] + (share*total if k == chosen else 0.)
                physical.set_quadratic(ar.labels[ar.rows[k]], ar.labels[ar.cols[k]], value)
            changed = True
        if not changed:
            return None
    return EmbeddedProblem.from_physical(base.logical, physical, base.embedding,
                                         device().hardware, base.strengths, rule)


@lru_cache(maxsize=8)
def ocean(spec, expected, gid, mapping):
    logical = rebuild(spec, expected, gid).bqm.spin
    layout = dict(zip(logical.variables, json.loads(mapping), strict=True))
    return build_embedding(logical, device().hardware, layout)


def allocate(base, rule, multiplier, seed):
    if rule != "ocean":
        return redistribute(base, rule, seed)
    if multiplier == 1:
        return base
    if not base.is_chain.any():
        return None
    return build_embedding(base.logical, device().hardware, base.embedding,
                           chain_strength=multiplier * base.strengths.uniform)


def program_rows(aid, problem, program, chains):
    """Persist the full arrays once and expose common, outcome-free features."""
    ideal, actual = problem.ideal, program.corrected
    values = dict(labels=np.asarray(ideal.labels, dtype=np.int64), owner=problem.owner,
                  rows=ideal.rows, cols=ideal.cols, is_chain=problem.is_chain)
    for stage in ("ideal", "target", "scaled", "quantised", "corrected", "noisy"):
        ar = getattr(program, stage)
        values[stage+"_h"], values[stage+"_J"] = ar.h, ar.J
    for stage in ("scaled", "quantised", "corrected"):
        values["group_sums_"+stage] = getattr(program, "group_sums_"+stage)

    # Compute logical coefficient error in original units, ignoring offsets.
    logical = problem.logical
    effective = problem.effective_logical(actual)
    def vector(bqm):
        return np.array([bqm.linear[v] for v in problem.variables] +
                        [bqm.get_quadratic(u, v, default=0.) for u, v in logical.quadratic])
    target, realized = vector(logical), vector(effective)/program.factor
    norm = np.linalg.norm(target)
    denom = norm*np.linalg.norm(realized)
    corr = float(np.clip(target @ realized / denom, -1., 1.)) if denom else None
    error = float(np.linalg.norm(target-realized)/norm)
    pos = {v: i for i, v in enumerate(problem.variables)}
    values.update(reference_vector=target, realized_vector=realized,
                  logical_labels=np.asarray(problem.variables, dtype=str),
                  logical_edges=np.asarray([(pos[u], pos[v]) for u, v in logical.quadratic],
                                           dtype=np.int32).reshape(-1, 2))
    bonds = np.abs(actual.J[problem.is_chain])
    external = np.zeros(len(ideal.h))
    mask = ~problem.is_chain
    for indices in (ideal.rows, ideal.cols):
        np.add.at(external, indices[mask], np.abs(actual.J[mask]))
    load = np.abs(actual.h) + external
    values.update(external_load=external, total_load=load)
    blob = arrays(**values)
    digest = hashlib.sha256()
    for key, value in values.items():
        a = np.ascontiguousarray(value)
        digest.update(dump((key, a.shape, a.dtype.str)).encode())
        digest.update(a.tobytes())
    fingerprint = digest.hexdigest()
    row = (aid, program.factor, program.binding, dynamic_range(np.r_[ideal.h, ideal.J]),
           dynamic_range(np.r_[actual.h, actual.J]), corr, error,
           int(np.count_nonzero((target != 0) & (realized == 0))),
           float(bonds.min()) if bonds.size else None, dump(program.diagnostics()), blob, fingerprint)
    minimum = np.full(len(chains), np.inf)
    np.minimum.at(minimum, problem.owner[actual.rows[problem.is_chain]], bonds)
    per_chain = []
    for i, sites in enumerate(chains):
        strength = float(problem.strengths.values[problem.variables[i]])
        per_chain.append((aid, i, strength, float(np.abs(actual.h[sites]).sum()),
                          float(external[sites].sum()), float(load[sites].max()),
                          float(np.sqrt(np.mean(load[sites]**2))),
                          float(minimum[i]) if np.isfinite(minimum[i]) else None))
    # position=-1 is allocation-wide. Additional formulas can be appended later.
    features = dict(load_peak=float(load.max()), load_rms=float(np.sqrt(np.mean(load**2))),
                    active_contacts=int(mask.sum()), chain_bonds=int(problem.is_chain.sum()),
                    length_variance=float(np.var(list(map(len, chains)))),
                    effective_range=dynamic_range(realized),
                    problem_range=dynamic_range(np.r_[actual.h, actual.J[mask]]))
    return row, per_chain, [(aid, -1, name, "1", x) for name, x in features.items()]


def collect_run(aid, model, problem, chains, optimum, index, seed, result):
    raw, physical = result.raw_sampleset, result.raw_target_sampleset
    n = CFG["reads"]
    if (len(raw) != n or len(physical) != n or len(result.cycles) != 1
            or not np.array_equal(raw.record.read_index, np.arange(n))
            or not np.all(raw.record.num_occurrences == 1)
            or not np.all(physical.record.num_occurrences == 1)):
        raise RuntimeError("Expected one unaggregated programming cycle in read order")
    spins = physical.record.sample[:, [physical.variables.index(q) for q in problem.ideal.labels]]
    bits = raw.record.sample[:, [raw.variables.index(v) for v in problem.variables]]
    broken = broken_chains(spins, chains)
    votes = np.column_stack([spins[:, ids].sum(axis=1) for ids in chains])
    tied = votes == 0
    if not np.array_equal(bits, votes >= 0):
        raise RuntimeError("Physical and majority-decoded reads disagree")
    if not np.allclose(broken.mean(axis=1), raw.record.chain_break_fraction):
        raise RuntimeError("Chain-break accounting mismatch")

    ph, lo, ties = pack(spins > 0), pack(bits), pack(tied)
    cycle, program = result.cycles[0], result.programs[0]
    programmed_energy = program.noisy.energies(spins)
    energies = raw.record.energy
    assets = model._model.assets
    lines = [line["idx"] for line in model._model.lines]
    buses = list(model._model.pos)
    constraints = list(model.constraints)
    dispatch, flows, angles, residuals = [], [], [], []
    rows, costs = [], []
    hits = 0
    for i in range(n):
        sample = dict(zip(problem.variables, bits[i].tolist(), strict=True))
        decoded = model.decode(sample, rebalance_slack=False)
        state = decoded["raw"]
        cost, feasible = state["cost"], int(state["feasible"])
        if feasible:
            if cost < optimum - .01 - 1e-6*abs(optimum):
                raise RuntimeError(f"Read below certified dispatch reference: {cost} < {optimum}")
            costs.append(cost)
        good = int(feasible and cost <= optimum + .1*abs(optimum) + 1e-8)
        hits += good
        dispatch.append([decoded["raw_dispatch"][et][k] for et, k, _ in assets])
        flows.append([state["flows"][k] for k in lines])
        angles.append([state["angles"][k] for k in buses])
        residuals.append([decoded["residuals_mw"][k] for k in constraints])
        rows.append((i, ph[i].tobytes(), lo[i].tobytes(), str(np.flatnonzero(broken[i]).tolist()),
                     ties[i].tobytes(), float(raw.record.chain_break_fraction[i]),
                     float(physical.record.energy[i]), float(programmed_energy[i]), float(energies[i]),
                     cost, state["imbalance_mw"], state["max_line_violation_mw"],
                     int(state["bounds_ok"]), int(decoded["encoded_state_feasible"]), feasible, good))
    extra = arrays(assets=[f"{et}:{k}" for et, k, _ in assets], dispatch_mw=dispatch,
                   lines=lines, flows_mw=flows, buses=buses, angles=angles,
                   constraints=constraints, residuals_mw=residuals)
    chain_rows = [(i, int(b), int(t)) for i, (b, t) in enumerate(zip(broken.sum(0), tied.sum(0)))]
    summary = (aid, index, seed, int(cycle.sampler_seed), n, float(energies.mean()),
               float(np.sort(energies)[:max(1, n//10)].mean()), float(energies.min()),
               float(broken.mean()), result.chain_breaks["raw"]["multi_qubit_mean"],
               float((~broken.any(axis=1)).mean()), len(costs)/n, hits/n,
               min(costs, default=None), cycle.sampling_seconds, dump(cycle.summary()),
               dump(result.info), extra)
    return summary, chain_rows, rows


def sample(job):
    spec, expected, gid, eid, mapping, optimum, rule, multiplier, indices = job
    pid = identity(spec)
    aid = identity(pid, eid, rule, multiplier)
    allocation_seed = seed_for(CFG["seed"], "allocation", gid, eid)
    model = rebuild(spec, expected, gid)
    base = ocean(spec, expected, gid, mapping)
    problem = allocate(base, rule, multiplier, allocation_seed)
    if problem is None:
        return (aid, pid, eid, rule, multiplier, "No distinct split or chain strength"), None, []
    if problem.variables != list(model.bqm.variables):
        raise RuntimeError("Unexpected logical variable order")
    chains = chain_indices(problem)
    allocation = (aid, pid, eid, rule, multiplier, allocation_seed,
                  float(problem.strengths.uniform), float(problem.physical.offset))
    records = []
    first = None
    for index in indices:
        # Pair the complete seed schedule across layouts and allocation arms.
        seed = seed_for(CFG["seed"], "sample", pid, index)
        result = device().sample(problem, seed=seed, num_reads=CFG["reads"],
                                 reads_per_programming=CFG["reads"], output_vartype=dimod.BINARY,
                                 chain_break_method="majority", postprocess="raw",
                                 spin_reversal=False, keep_target=True, keep_programs=True,
                                 include_provenance=False)
        program = result.programs[0]
        if first is None:
            first = program
            stored = program_rows(aid, problem, program, chains)
        if (program.gauge is not None or not np.array_equal(program.noisy.h, first.corrected.h)
                or not np.array_equal(program.noisy.J, first.corrected.J)):
            raise RuntimeError("Cannot share stochastic programming across runs")
        records.append(collect_run(aid, model, problem, chains, optimum, index, seed, result))
    return allocation, stored, records


def save_samples(db, job, result):
    allocation, stored, records = result
    if stored is None:
        insert(db, "skipped_allocations", *allocation)
        return
    row, chain_features, features = stored
    existing = db.execute("SELECT fingerprint FROM programs WHERE allocation_id=?", (row[0],)).fetchone()
    if existing is None:
        insert(db, "allocations", *allocation)
        insert(db, "programs", *row)
        insert_many(db, "chain_features", chain_features)
        insert_many(db, "calculated_features", features)
    elif existing[0] != row[-1]:
        raise RuntimeError(f"Rebuilt Hamiltonian differs from archived allocation {row[0]}")
    for summary, per_chain, reads in records:
        run_id = insert(db, "sampling_runs", None, *summary).lastrowid
        insert_many(db, "chain_outcomes", [(run_id, *r) for r in per_chain])
        insert_many(db, "reads", [(run_id, *r) for r in reads])


# Run management. Seeds, worker count and the pilot/full switch are deliberately
# outside the immutable study definition. No workers hold a database connection.
def open_database(path, settings):
    path.parent.mkdir(parents=True, exist_ok=True)
    module = HERE.parent / "simulated_quantum_annealing"
    sources = [HERE.parent / "qubo_formulator.py", HERE.parent / "exact_discrete_solver.py",
               ROOT / "homemade_grids/small_grids.py", *sorted(module.glob("*.py"))]
    sources = [p for p in sources if p.name != "demonstration.py"]
    code = Path(__file__).read_text(encoding="utf-8").rsplit('\nif __name__ == "__main__":', 1)[0]
    versions = {p: metadata.version(p) for p in ("dimod", "dwave-system", "dwave-samplers",
                "dwave-networkx", "minorminer", "networkx", "pandapower", "numpy", "scipy")}
    hw, schedule = device().hardware, device().schedule
    provenance = dict(python=sys.version, sqlite=sqlite3.sqlite_version, versions=versions,
                      emulator=device().provenance(),
                      generator=hashlib.sha256(code.encode()).hexdigest(),
                      files={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                             for p in sources})
    db = sqlite3.connect(path, timeout=60)
    tables = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    if tables and "study" not in tables:
        db.close()
        raise ValueError("Refusing to mix this study with an unrelated SQLite database")
    if "study" in tables:
        previous = db.execute("SELECT settings,provenance FROM study WHERE id=1").fetchone()
        if previous and previous != (dump(settings), dump(provenance)):
            db.close()
            raise ValueError("Study settings, sources or environment changed. Use a new database.")
    db.execute("PRAGMA foreign_keys=ON")
    db.execute("PRAGMA journal_mode=WAL")
    db.execute("PRAGMA synchronous=FULL")
    db.executescript(SCHEMA)
    for view in ("v_candidates", "v_allocations", "v_embeddings", "v_chains",
                 "v_runs", "v_reads", "programming_cycles", "chain_breaks"):
        db.execute(f"SELECT * FROM {view} LIMIT 0")
    with db:
        previous = db.execute("SELECT settings,provenance FROM study WHERE id=1").fetchone()
        if previous is None:
            edges = sorted((min(q, r), max(q, r)) for q, r in hw.graph.edges)
            hardware = arrays(nodes=sorted(hw.graph), edges=edges,
                              groups=[hw.edge_groups[edge] for edge in edges],
                              s=schedule.s, A=schedule.A, B=schedule.B)
            insert(db, "study", 1, datetime.now().astimezone().isoformat(), dump(settings),
                   dump(provenance), hardware, Path(__file__).read_text(encoding="utf-8"))
    return db


def remaining_problems(db, specs):
    seen = {pid for pid, in db.execute("SELECT problem_id FROM designs")}
    return [s for s in specs if identity(s) not in seen]


def active_problems(db, specs):
    rows = db.execute("""SELECT problem_id,detail,graph_id,optimum FROM designs
                         JOIN problems USING(problem_id) JOIN reference_solutions USING(problem_id)
                         WHERE designs.status IN ('ready','duplicate')""")
    by_id = {pid: (key, gid, optimum) for pid, key, gid, optimum in rows}
    unique = {}
    with db:
        for spec in specs:
            pid = identity(spec)
            if pid not in by_id:
                continue
            key, gid, optimum = by_id[pid]
            status = "duplicate" if key in unique else "ready"
            db.execute("UPDATE designs SET status=? WHERE problem_id=?", (status, pid))
            unique.setdefault(key, (spec, key, gid, optimum))
    return list(unique.values())


def sample_jobs(db, problems, seeds, pilot):
    completed = defaultdict(set)
    for aid, i in db.execute("SELECT allocation_id,seed_index FROM sampling_runs"):
        completed[aid].add(i)
    skipped = {aid for aid, in db.execute("SELECT allocation_id FROM skipped_allocations")}
    jobs = []
    planned = finished = 0
    for spec, expected, gid, optimum in problems:
        pid = identity(spec)
        rows = db.execute("""SELECT embedding_id,layout_json,controlled,method
                             FROM embeddings WHERE graph_id=? AND selected=1 ORDER BY rowid""", (gid,))
        layouts = list(rows)
        if pilot:
            # Include a control from each available generator in the pilot.
            choices = {}
            for item in sorted(layouts, key=lambda x: -x[2]):
                choices.setdefault(item[3], item)
            layouts = list(choices.values())
        for eid, mapping, control, _ in layouts:
            arms = [("ocean", 1.)]
            if control:
                arms.extend(("ocean", x) for x in CFG["strengths"])
                arms.extend((rule, 1.) for rule in CFG["splits"])
            for rule, multiplier in arms:
                aid = identity(pid, eid, rule, multiplier)
                if aid in skipped:
                    continue
                indices = [i for i in range(seeds) if i not in completed[aid]]
                planned += seeds
                finished += seeds-len(indices)
                if indices:
                    jobs.append((spec, expected, gid, eid, mapping, optimum, rule, multiplier, indices))
    # Mix short blocks rather than individual jobs to reuse the cached formulations.
    blocks = [jobs[i:i+32] for i in range(0, len(jobs), 32)]
    order = np.random.default_rng(CFG["seed"]).permutation(len(blocks))
    jobs = [job for i in order for job in blocks[i]]
    print(f"Sampling budget: up to {planned*CFG['reads']:,} reads, "
          f"{finished*CFG['reads']:,} already saved. Identical controls are skipped.", flush=True)
    return jobs


def project_sampling(db, jobs, workers):
    # Estimate work using completed runs of similar physical size. A rough
    # forecast before the live end-to-end timer has enough completions.
    history = db.execute("""SELECT sum(sampling_seconds),sum(n_reads*n_physical)
                            FROM v_runs""").fetchone()
    if not jobs or not history[1]:
        return
    qubits = dict(db.execute("SELECT embedding_id,n_physical FROM embeddings"))
    work = sum(qubits[job[3]]*len(job[-1])*CFG["reads"] for job in jobs)
    seconds = work * history[0] / history[1] / min(workers, len(jobs))
    print(f"Rough sampler-only projection: {duration(seconds)} at {workers} workers "
          "(excludes decoding, setup and storage).", flush=True)


def duration(seconds):
    return str(timedelta(seconds=int(round(seconds))))


def phase(db, pool, workers, label, jobs, compute, save, interval):
    if not jobs:
        print(f"{label}: no pending jobs", flush=True)
        return
    start = last = perf_counter()
    pending = {}
    todo = iter(jobs)
    count = written = 0
    print(f"{label}: {len(jobs):,} pending jobs. Estimating time from completions...", flush=True)

    def submit():
        job = next(todo, None)
        if job is not None:
            pending[pool.submit(compute, job)] = job

    for _ in range(min(len(jobs), 2*workers)):
        submit()
    while pending:
        done, _ = wait(pending, timeout=max(.1, last+interval-perf_counter()),
                       return_when=FIRST_COMPLETED)
        for future in done:
            job = pending.pop(future)
            try:
                result = future.result()
                with db:
                    save(db, job, result)
            except Exception as exc:
                raise RuntimeError(f"{label} failed for {str(job)[:130]}. "
                                   "Earlier checkpoints are intact.") from exc
            if compute is sample:
                written += len(result[2])*CFG["reads"]
            count += 1
            submit()
        now = perf_counter()
        if now-last >= interval or not pending or (count and last == start):
            elapsed = now-start
            timing = "estimating"
            if count:
                remaining = elapsed*(len(jobs)-count)/count
                finish = datetime.now()+timedelta(seconds=remaining)
                timing = f"~{duration(remaining)} remaining, finish ~{finish:%b %d %H:%M:%S}"
            progress = f", {written:,} new reads, {written/max(.01, elapsed):,.1f}/s" if written else ""
            print(f"{label}: {count:,}/{len(jobs):,} jobs ({100*count/len(jobs):.1f}%)"
                  f"{progress}, elapsed {duration(elapsed)}, {timing}", flush=True)
            last = now


def summary(db):
    print("\nSaved designs:", dict(db.execute("SELECT status,count(*) FROM designs GROUP BY status")))
    print("Search attempts:", dict(db.execute("SELECT status,count(*) FROM attempts GROUP BY status")))
    print("Network                problems   layouts*    allocations      seeds**         reads")
    for name, problems, layouts, allocations, runs, reads in db.execute("""
        SELECT network,count(DISTINCT problem_id),
               count(DISTINCT CASE WHEN rule='ocean' AND multiplier=1 THEN allocation_id END),
               count(DISTINCT allocation_id),count(*),sum(n_reads) FROM v_runs
        GROUP BY network ORDER BY network"""):
        print(f"{name:22s} {problems:8,d} {layouts:10,d} {allocations:14,d} {runs:12,d} {reads:13,d}")
    count, total = db.execute("SELECT count(*),coalesce(sum(n_reads),0) FROM sampling_runs").fetchone()
    print(f"* problem/layout pairs   ** sampling runs\nTotal: {count:,} runs, {total:,} reads",
          flush=True)


def run(path, settings, *, mode, workers, sampling_seeds, pilot_networks, pilot_seeds,
        progress_seconds):
    if mode not in ("pilot", "full", "plan"):
        raise ValueError("Choose pilot, full or plan")
    for x in (workers, sampling_seeds, pilot_seeds, settings["reads"], settings["layouts"],
              settings["layout_trials"], settings["bits"], settings["sweeps"]):
        if type(x) is not int or x < 1:
            raise ValueError("Worker, seed, layout, read, precision and sweep counts must be positive integers")
    if not 0 < settings["shift_share"] < 1 or progress_seconds <= 0:
        raise ValueError("Use a positive timer interval and a shift_share between 0 and 1")
    if not 0 <= settings["controls"] <= settings["layouts"] or settings["permutations"] < 0:
        raise ValueError("Check control and permutation counts")
    methods = settings["methods"]
    if not methods or set(methods) - {"clique", "minorminer", "layout", "mm_from_clique"}:
        raise ValueError("Invalid classical embedding method")
    if "mm_from_clique" in methods and methods[0] != "clique":
        raise ValueError("Place clique first when using mm_from_clique")
    if set(settings["splits"]) - {"fields", "couplers", "both"}:
        raise ValueError("Invalid split control")
    if any(x <= 0 or x == 1 for x in settings["strengths"]):
        raise ValueError("Use positive additional strengths. The 1.0 baseline is automatic.")
    for key in ("networks", "loads", "formulations", "strengths", "splits", "methods"):
        if len(set(settings[key])) != len(settings[key]):
            raise ValueError(f"Duplicate setting in {key}")

    initialize(settings)
    device.cache_clear()
    start = perf_counter()
    path = Path(path).resolve()
    print(f"Database: {path}\n{mode} | {workers} workers | stage estimates update every "
          f"{progress_seconds}s and exclude future stages", flush=True)
    db = open_database(path, settings)
    try:
        specs = [(name, load, *form) for name, load, form in
                 product(settings["networks"], settings["loads"], settings["formulations"])]
        if not specs:
            raise ValueError("Empty problem list")
        pilot = [s for s in specs if s[0] in pilot_networks and s[1] == 1.
                 and s[2:] == tuple(settings["formulations"][0])]
        if mode == "pilot" and not pilot:
            raise ValueError("Pilot requires a configured pilot network and a 1.0 load")
        # The first full run also checkpoints a small end-to-end pilot.
        stages = [("pilot", pilot)] if pilot and mode != "plan" else []
        if mode != "pilot":
            stages.append((mode, specs))

        with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn"),
                                 initializer=initialize, initargs=(settings,)) as pool:
            for stage, designs in stages:
                print(f"\n{stage.upper()} | {len(designs)} requested designs", flush=True)
                phase(db, pool, workers, "Formulation and certification", remaining_problems(db, designs),
                      prepare, save_problem, progress_seconds)
                problems = active_problems(db, designs)
                graphs = {}
                for spec, expected, gid, _ in problems:
                    graphs.setdefault(gid, (spec, expected, gid))
                known = {gid for gid, in db.execute("SELECT graph_id FROM searches")}
                jobs = [job for gid, job in graphs.items() if gid not in known]
                print(f"{len(problems)} distinct certified problems, {len(graphs)} labeled graphs",
                      flush=True)
                phase(db, pool, workers, "Classical embeddings", jobs, generate_layouts,
                      save_layouts, progress_seconds)
                is_pilot = stage == "pilot"
                count = min(pilot_seeds, sampling_seeds) if is_pilot else sampling_seeds
                jobs = sample_jobs(db, problems, count, is_pilot)
                project_sampling(db, jobs, workers)
                if stage != "plan":
                    phase(db, pool, workers, "Sampling", jobs, sample, save_samples, progress_seconds)
                    if sample_jobs(db, problems, count, is_pilot):
                        raise RuntimeError("Some requested seed blocks were not committed")
                if not problems or not any(db.execute("SELECT 1 FROM embeddings WHERE selected=1 LIMIT 1")):
                    print("No eligible data yet. Review designs.detail and attempts.details.", flush=True)
                summary(db)
        db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    finally:
        db.close()
    print(f"Finished in {duration(perf_counter()-start)} | {path.stat().st_size/2**30:.2f} GiB",
          flush=True)


if __name__ == "__main__":
    database = HERE / "out" / "embedding_dataset_v1" / "dataset.sqlite"
    mode = "full"             # "pilot" only, "plan" without sampling, or "full" including pilot
    workers = 8
    progress_seconds = 30
    sampling_seeds = 10       # Can increase to 20 or 30 later in the same database
    pilot_networks = ("case4_high_gen", "case5", "case30")
    pilot_seeds = 2

    # Do not change these settings between resumptions. Choose a new database
    # to change the design. Unsupported grids and failed searches are recorded.
    settings = dict(
        seed=271828,
        networks=("case3_low_gen", "case3_high_gen", "case4_low_gen", "case4_high_gen",
                  "two_areas5", "mesh6", "case5", "case6ww", "case9", "case30"),
        loads=(.90, 1., 1.10),
        # MW step, encoding, penalty safety. One factor changes at a time.
        formulations=((10, "radix", 1.1), (5, "radix", 1.1),
                      (10, "bounded", 1.1), (10, "radix", 2.2)),
        reference_seconds=60.,
        methods=("clique", "minorminer", "layout", "mm_from_clique"),
        layout_trials=32,     # Per randomized method. Clique runs once per graph.
        permutations=12,      # Reassign the active bits on the same clique chains
        timeout=5.,           # Per randomized embedding attempt
        layouts=80,           # Maximum sampled layouts per graph
        qubit_limit=5000,
        controls=12,          # Subset also sampled under the secondary controls below
        strengths=(.75, 1.25, 1.5),  # Independent multipliers of Ocean UTC
        splits=("fields", "couplers", "both"),  # Set to () for Ocean only
        shift_share=.25,
        zephyr_m=12,
        bits=12,
        reads=100,            # One programming cycle per matched seed
        sweeps=1000,
        freeze_s=.6,
    )
    run(database, settings, mode=mode, workers=workers, sampling_seeds=sampling_seeds,
        pilot_networks=pilot_networks, pilot_seeds=pilot_seeds, progress_seconds=progress_seconds)
