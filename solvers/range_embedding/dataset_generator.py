"""DC-OPF embedding dataset. Edit the execution block and run this file.

Use plan for an outcome-free audit, pilot for a development smoke run, or full
for the whole study. All modes share the same resumable SQLite database.
A full run plans and audits every pool before sampling. Increasing the requested
seed count extends existing allocations. Keep the study definition unchanged.
The input and output directories are independent of previous experiments.

See coverage_report.md and feature_dictionary.csv beside the database.
Use pool for problem-specific selection, matched_pairs for the experimental
contrasts, and v_economic_runs for the uncensored cycle ledger. Precision
'infinite' bypasses DAC rounding while keeping physical scaling and limits.
"""
# Array BLOBs are compressed NPZ, readable with unpack_arrays(). Physical
# columns follow programs.arrays['labels']. Logical columns and chain indices
# follow logical_variables.position. Read bits are packed little-endian.
# Use unpack_bits(blob, count) for binary values, or 2*bits-1 for spins.
# One run is one programming cycle. Its deterministic Hamiltonian is shared
# across seeds (no gauge or ICE). Energy of the programmed array omits offsets.
# The ideal physical and original logical energies include their offsets.
#
# Primary endpoint: lowest feasible cost at a fixed read budget. Report the
# probability of any feasible dispatch separately. No feasible dispatch means
# NULL cost and gap. Continuous and discrete references use the same demand,
# physical limits and prices. Their difference measures the discretisation floor.
# Rates are fractions, columns ending in _pct are percentages. The legacy
# 10% label remains for comparison only. No repairs or descent. Tail energy averages
# the lowest 10% within each batch. For equal-budget comparisons filter v_runs
# by seed_index before aggregating if a collection is still in progress.
# physical_connections.edges stores (qubit, qubit, owner, owner), including
# unused contacts. sampling_runs.decoded_arrays contains the per-read dispatch,
# branch flows, angles and constraint residuals, with their column labels.

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import os
import shutil
import sqlite3
import sys
from collections import defaultdict
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import asdict
from datetime import datetime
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
import pandas as pd
from scipy.stats import rankdata
from scipy.special import expit
import pandapower as pp
import pandapower.networks as pn
from scipy.optimize import linprog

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
CREATE TABLE IF NOT EXISTS economic_references(
    problem_id TEXT PRIMARY KEY REFERENCES problems, status TEXT,
    continuous_cost REAL, lower_bound REAL, dispatch TEXT, detail TEXT);
CREATE TABLE IF NOT EXISTS logical_variables(
    problem_id TEXT REFERENCES problems, position INTEGER, label TEXT,
    kind TEXT, asset TEXT, weight_mw REAL, h REAL, qubo_bias REAL,
    PRIMARY KEY(problem_id,position)) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS logical_interactions(
    problem_id TEXT REFERENCES problems, u INTEGER, v INTEGER, j REAL, qubo_bias REAL,
    PRIMARY KEY(problem_id,u,v)) WITHOUT ROWID;

CREATE TABLE IF NOT EXISTS searches(
    graph_id TEXT PRIMARY KEY, representative TEXT REFERENCES problems,
    seconds REAL, n_unique INTEGER, n_acceptable INTEGER);
CREATE TABLE IF NOT EXISTS attempts(
    graph_id TEXT REFERENCES searches, attempt INTEGER, method TEXT, seed INTEGER,
    seconds REAL, status TEXT, embedding_id TEXT, details TEXT,
    PRIMARY KEY(graph_id,attempt)) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS embeddings(
    embedding_id TEXT PRIMARY KEY, graph_id TEXT REFERENCES searches, method TEXT,
    layout_seed INTEGER, layout_json TEXT, n_physical INTEGER, longest INTEGER,
    mean_length REAL, length_rms REAL, n_chained INTEGER, acceptable INTEGER, seconds REAL);
CREATE INDEX IF NOT EXISTS graph_lookup ON embeddings(graph_id,acceptable);
CREATE TABLE IF NOT EXISTS chains(
    embedding_id TEXT REFERENCES embeddings, position INTEGER, qubits TEXT,
    length INTEGER, bonds INTEGER, diameter INTEGER, branches INTEGER, contacts INTEGER,
    PRIMARY KEY(embedding_id,position)) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS physical_connections(
    embedding_id TEXT PRIMARY KEY REFERENCES embeddings, edges BLOB);
CREATE TABLE IF NOT EXISTS layout_families(
    embedding_id TEXT PRIMARY KEY REFERENCES embeddings, chain_set TEXT,
    parent_id TEXT REFERENCES embeddings, source_method TEXT, variant TEXT);
-- Selection depends on the problem's coefficients, even for reused geometry.
CREATE TABLE IF NOT EXISTS problem_features(
    problem_id TEXT PRIMARY KEY REFERENCES problems, features TEXT);
CREATE TABLE IF NOT EXISTS plans(
    problem_id TEXT PRIMARY KEY REFERENCES problems, seconds REAL, coverage TEXT);
CREATE TABLE IF NOT EXISTS pool(
    problem_id TEXT REFERENCES plans, embedding_id TEXT REFERENCES embeddings,
    cohort TEXT, controlled INTEGER, scores TEXT, chain_scores TEXT,
    PRIMARY KEY(problem_id,embedding_id)) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS matched_pairs(
    problem_id TEXT REFERENCES plans, pair_id INTEGER, concept TEXT, target TEXT,
    low_id TEXT REFERENCES embeddings, high_id TEXT REFERENCES embeddings,
    low_value REAL, high_value REAL, rank_gap REAL, max_other_gap REAL,
    same_chains INTEGER, same_method INTEGER, other_gaps TEXT,
    PRIMARY KEY(problem_id,pair_id)) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS allocations(
    allocation_id TEXT PRIMARY KEY, problem_id TEXT REFERENCES problems,
    embedding_id TEXT REFERENCES embeddings, rule TEXT, multiplier REAL,
    precision_bits TEXT, allocation_seed INTEGER, requested_strength REAL, physical_offset REAL,
    UNIQUE(problem_id,embedding_id,rule,multiplier,precision_bits));
CREATE TABLE IF NOT EXISTS skipped_allocations(
    allocation_id TEXT PRIMARY KEY, problem_id TEXT REFERENCES problems,
    embedding_id TEXT REFERENCES embeddings, rule TEXT, multiplier REAL, precision_bits TEXT, reason TEXT);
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
CREATE TABLE IF NOT EXISTS cycle_economics(
    run_id INTEGER PRIMARY KEY REFERENCES sampling_runs, n_feasible INTEGER,
    unique_feasible INTEGER, first_feasible INTEGER, first_best INTEGER,
    sum_cost REAL, mean_cost REAL, median_cost REAL, tail_cost REAL, worst_cost REAL,
    n_optimal INTEGER, n_within_01pct INTEGER, n_within_1pct INTEGER,
    n_within_2pct INTEGER, n_within_5pct INTEGER,
    feasible_intact INTEGER, feasible_broken INTEGER, best_intact REAL, best_broken REAL,
    dispatch_break_mw REAL, slack_break_rate REAL, tie_rate REAL, cost_variance REAL,
    imbalance_abs_mw REAL, max_overload_mw REAL);
CREATE TABLE IF NOT EXISTS sampling_blocks(
    allocation_id TEXT REFERENCES allocations, first_seed INTEGER, cycles INTEGER,
    worker_seconds REAL, PRIMARY KEY(allocation_id,first_seed)) WITHOUT ROWID;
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
           e.length_rms,e.n_chained,k.cohort,k.controlled,a.allocation_id,a.rule,a.multiplier,a.precision_bits,
           a.requested_strength,g.scale,g.binding,g.ideal_range,g.programmed_range,
           g.landscape_correlation,g.relative_error,g.erased,g.min_bond
    FROM allocations a JOIN problems p USING(problem_id) JOIN networks n USING(network_id)
    JOIN embeddings e USING(embedding_id) JOIN programs g USING(allocation_id)
    JOIN pool k ON k.problem_id=a.problem_id AND k.embedding_id=a.embedding_id;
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
    SELECT * FROM v_allocations WHERE rule='ocean' AND multiplier=1 AND precision_bits='12';
CREATE VIEW IF NOT EXISTS v_chains AS
    SELECT a.problem_id,a.embedding_id,a.allocation_id,a.rule,a.multiplier,a.precision_bits,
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
CREATE VIEW IF NOT EXISTS v_references AS
    SELECT r.problem_id,r.optimum AS discrete_cost,e.continuous_cost,e.lower_bound,
           e.continuous_cost-e.lower_bound AS reference_width,
           r.optimum-e.continuous_cost AS grid_gap,
           100*(r.optimum-e.continuous_cost)/nullif(abs(e.continuous_cost),0) AS grid_gap_pct
    FROM reference_solutions r JOIN economic_references e USING(problem_id);
CREATE VIEW IF NOT EXISTS v_economic_reads AS
    SELECT v.*,d.discrete_cost,d.continuous_cost,
           CASE WHEN feasible THEN cost-d.discrete_cost END AS discrete_gap,
           CASE WHEN feasible THEN cost-d.continuous_cost END AS continuous_gap,
           CASE WHEN feasible THEN 100*(cost-d.discrete_cost)/nullif(abs(d.discrete_cost),0) END AS discrete_gap_pct,
           CASE WHEN feasible THEN 100*(cost-d.continuous_cost)/nullif(abs(d.continuous_cost),0) END AS continuous_gap_pct
    FROM v_reads v JOIN v_references d USING(problem_id);
CREATE VIEW IF NOT EXISTS v_economic_runs AS
    SELECT v.*,d.discrete_cost,d.continuous_cost,d.grid_gap,d.grid_gap_pct,
           e.n_feasible,e.unique_feasible,e.n_feasible>0 AS found_feasible,
           e.first_feasible,e.first_best,e.mean_cost,e.median_cost,e.tail_cost,e.worst_cost,
           e.n_optimal,e.n_within_01pct,e.n_within_1pct,e.n_within_2pct,e.n_within_5pct,
           e.feasible_intact,e.feasible_broken,e.best_intact,e.best_broken,e.dispatch_break_mw,
           e.slack_break_rate,e.tie_rate,e.cost_variance,e.imbalance_abs_mw,e.max_overload_mw,
           best_feasible_cost-discrete_cost AS best_discrete_gap,
           best_feasible_cost-continuous_cost AS best_continuous_gap,
           100*(best_feasible_cost-discrete_cost)/nullif(abs(discrete_cost),0) AS best_discrete_gap_pct,
           100*(best_feasible_cost-continuous_cost)/nullif(abs(continuous_cost),0) AS best_continuous_gap_pct
    FROM v_runs v JOIN cycle_economics e USING(run_id) JOIN v_references d USING(problem_id);
CREATE VIEW IF NOT EXISTS v_economic_allocations AS
    SELECT c.*,f.chain_set,f.parent_id,f.source_method,f.variant,d.discrete_cost,d.continuous_cost,
           d.grid_gap,d.grid_gap_pct,x.*,
           x.best_cost-d.discrete_cost AS best_discrete_gap,
           x.best_cost-d.continuous_cost AS best_continuous_gap,
           100*(x.mean_batch_best-d.discrete_cost)/nullif(abs(d.discrete_cost),0) AS mean_batch_gap_pct,
           100*(x.mean_batch_best-d.continuous_cost)/nullif(abs(d.continuous_cost),0) AS mean_batch_continuous_gap_pct
    FROM v_candidates c JOIN layout_families f USING(embedding_id)
    JOIN v_references d USING(problem_id) JOIN (
        SELECT s.allocation_id AS aid,count(*) AS n_seeds,sum(n_reads) AS total_reads,
               sum(n_feasible) AS feasible_reads,avg(feasible_rate) AS feasible_rate,
               avg(n_feasible>0) AS batch_feasible_rate,avg(n_optimal>0) AS batch_optimal_rate,
               avg(n_within_01pct>0) AS batch_within_01pct,avg(n_within_1pct>0) AS batch_within_1pct,
               avg(n_within_2pct>0) AS batch_within_2pct,avg(n_within_5pct>0) AS batch_within_5pct,
               sum(sum_cost)/nullif(sum(n_feasible),0) AS mean_feasible_cost,
               avg(best_feasible_cost) AS mean_batch_best,min(best_feasible_cost) AS best_cost,
               avg(mean_broken) AS mean_broken,avg(intact_rate) AS intact_rate,
               avg(mean_energy) AS mean_energy,avg(tail_energy) AS tail_energy
        FROM sampling_runs s JOIN cycle_economics USING(run_id) GROUP BY s.allocation_id
    ) x ON x.aid=c.allocation_id;
CREATE VIEW IF NOT EXISTS v_economic_budgets AS
    WITH sizes(k) AS (VALUES(1),(5),(10),(20),(30)),
    blocks AS (
        SELECT allocation_id,k,cast(seed_index/k AS INTEGER) AS block_index,
               sum(n_reads) AS budget,sum(n_feasible) AS feasible_reads,
               min(best_feasible_cost) AS best_cost
        FROM sampling_runs JOIN cycle_economics USING(run_id) CROSS JOIN sizes
        GROUP BY allocation_id,k,cast(seed_index/k AS INTEGER) HAVING count(*)=k
    )
    SELECT c.network,c.problem_id,c.embedding_id,c.rule,c.multiplier,c.precision_bits,b.*,
           feasible_reads>0 AS found_feasible,best_cost-discrete_cost AS discrete_gap,
           best_cost-continuous_cost AS continuous_gap,
           100*(best_cost-discrete_cost)/nullif(abs(discrete_cost),0) AS discrete_gap_pct,
           100*(best_cost-continuous_cost)/nullif(abs(continuous_cost),0) AS continuous_gap_pct
    FROM blocks b JOIN v_candidates c USING(allocation_id) JOIN v_references USING(problem_id);
CREATE VIEW IF NOT EXISTS v_paired_controls AS
    SELECT a.problem_id,a.embedding_id,a.rule,a.multiplier,a.precision_bits,s.seed_index,s.seed,
           s.run_id AS control_run,b.run_id AS baseline_run,
           s.feasible_rate-b.feasible_rate AS feasibility_delta,
           s.mean_broken-b.mean_broken AS break_delta,
           b.best_feasible_cost AS baseline_best,s.best_feasible_cost AS control_best,
           b.best_feasible_cost-s.best_feasible_cost AS savings_when_both_feasible,
           CASE WHEN s.best_feasible_cost IS NULL AND b.best_feasible_cost IS NULL THEN 'neither'
                WHEN s.best_feasible_cost IS NULL THEN 'baseline_only'
                WHEN b.best_feasible_cost IS NULL THEN 'control_only' ELSE 'both' END AS feasible_side
    FROM allocations a JOIN allocations ref ON a.problem_id=ref.problem_id
         AND a.embedding_id=ref.embedding_id AND ref.rule='ocean' AND ref.multiplier=1 AND ref.precision_bits='12'
    JOIN sampling_runs s ON s.allocation_id=a.allocation_id
    JOIN sampling_runs b ON b.allocation_id=ref.allocation_id AND b.seed_index=s.seed_index
         AND b.seed=s.seed AND b.sampler_seed=s.sampler_seed AND b.n_reads=s.n_reads
    WHERE a.allocation_id<>ref.allocation_id;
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


# Fixed transmission examples. Each row specifies two local rings with one
# or more ties, or one ring with chords. A 0 split denotes a single ring.
# Lines with explicit MW limits are the economically relevant corridors.
# Assets specify bus, capacity, linear price and quadratic coefficient.
GRIDS = {
    "coast6": (6, 0, [(0, 130, 13, .02), (2, 110, 19, .01), (4, 120, 49, 0)],
               [(1, 50), (3, 90), (5, 80)], [(0, 3, 34)], {(0, 1): 45}),
    "valley7": (7, 3, [(0, 150, 11, 0), (1, 80, 18, .02), (4, 100, 32, .08), (6, 100, 56, 0)],
                [(2, 60), (3, 50), (5, 100), (6, 50)], [(2, 3, 85)], {}),
    "ladder8": (8, 0, [(0, 160, 20, .10), (2, 90, 23, .08), (5, 110, 28, .04), (7, 70, 41, .01)],
                [(1, 70), (3, 70), (4, 80), (6, 50)], [(1, 6, 70), (2, 5, 36)], {}),
    "delta9": (9, 4, [(0, 120, 14, 0), (3, 140, 17, 0), (5, 130, 51, 0), (7, 100, 80, 0)],
               [(1, 40), (4, 80), (6, 100), (8, 80)], [(0, 8, 48), (2, 4, 52)], {}),
    "loop10": (10, 0, [(0, 120, 18, .01), (2, 90, 13, .07), (4, 80, 27, .02),
                       (6, 120, 39, .06), (8, 110, 44, .01)],
               [(1, 40), (3, 80), (5, 80), (7, 70), (9, 70)], [(0, 5, 60), (3, 8, 52)], {(1, 2): 44}),
    "metro12": (12, 0, [(0, 150, 30, .05), (3, 120, 32, .04), (6, 200, 31, .06),
                         (9, 110, 34, .07), (11, 90, 36, .04)],
                [(1, 70), (2, 60), (5, 110), (7, 70), (8, 80), (10, 50)],
                [(0, 6, 180), (2, 8, 130), (4, 10, 135)], {}),
    "port14": (14, 6, [(0, 250, 9, 0), (3, 170, 22, 0), (8, 140, 28, .03),
                       (10, 100, 57, .04), (12, 150, 75, .02)],
               [(1, 60), (4, 90), (6, 120), (7, 60), (9, 80), (11, 60), (13, 50)],
               [(1, 9, 66), (5, 6, 76), (7, 12, 150)], {}),
    "plain16": (16, 0, [(0, 220, 12, .05), (4, 160, 15, .14), (7, 220, 28, .01),
                        (10, 100, 49, .03), (13, 110, 64, .02), (15, 80, 85, 0)],
                [(2, 80), (5, 90), (6, 40), (8, 110), (9, 60), (11, 90), (14, 70)],
                [(0, 8, 85), (3, 12, 110), (5, 10, 48)], {(7, 8): 110}),
    "canal18": (18, 9, [(0, 160, 14, .04), (3, 150, 18, .02), (6, 120, 21, .08),
                        (10, 180, 38, .04), (12, 180, 51, .03), (16, 120, 80, .01)],
                [(1, 60), (4, 60), (7, 40), (9, 120), (11, 90), (13, 80), (15, 90), (17, 60)],
                [(4, 10, 120), (0, 5, 200), (12, 16, 180)], {}),
    "spokes20": (20, 0, [(0, 230, 11, 0), (4, 140, 22, .03), (8, 260, 21, .07),
                         (12, 120, 30, .04), (15, 150, 46, .01), (18, 100, 90, .06)],
                 [(1, 100), (5, 80), (6, 60), (9, 90), (11, 60), (13, 80), (16, 100), (19, 90)],
                 [(0, 4, 160), (0, 8, 130), (0, 12, 45), (0, 16, 50)], {}),
    "strait24": (24, 10, [(0, 300, 8, .02), (4, 200, 16, .04), (7, 200, 20, 0),
                          (11, 240, 23, .03), (14, 140, 35, .06), (18, 170, 43, .01), (22, 110, 75, .02)],
                 [(2, 100), (6, 90), (10, 140), (13, 100), (15, 90), (17, 130), (20, 90), (23, 60)],
                 [(0, 15, 120), (7, 19, 108), (3, 8, 280), (11, 22, 250)], {}),
    "inland28": (28, 0, [(0, 340, 12, .03), (5, 160, 18, .06), (9, 170, 21, .08),
                          (14, 180, 26, .02), (20, 210, 32, .03), (25, 120, 39, .08)],
                 [(1, 80), (4, 90), (7, 110), (11, 70), (13, 120), (17, 70), (21, 110), (26, 90)],
                 [(0, 9, 220), (6, 18, 190), (12, 22, 130), (14, 25, 140)], {(0, 1): 115}),
    "north32": (32, 16, [(0, 300, 12, 0), (5, 250, 16, .01), (11, 140, 31, 0),
                         (17, 120, 19, .10), (21, 200, 24, .05), (26, 180, 65, 0), (30, 130, 120, 0)],
                [(2, 80), (7, 100), (13, 100), (16, 120), (19, 90), (23, 140), (27, 110), (29, 80)],
                [(4, 18, 95), (12, 26, 85), (3, 13, 280), (17, 28, 190), (21, 31, 190)], {}),
    "east36": (36, 0, [(0, 240, 18, .07), (4, 170, 20, .06), (10, 240, 22, .05),
                       (16, 150, 23, .08), (20, 200, 25, .04), (27, 200, 27, .08), (33, 150, 34, .07)],
               [(1, 90), (6, 110), (8, 90), (12, 100), (17, 110), (22, 120), (25, 90), (30, 80), (34, 110)],
               [(0, 18, 100), (4, 22, 90), (9, 27, 110), (12, 32, 140), (17, 28, 165)], {}),

    "hub7": (7, 0, [(0, 90, 11, .04), (1, 100, 18, .02), (3, 80, 30, .01), (5, 90, 69, 0)],
             [(2, 60), (4, 80), (6, 60)], [(1, 4, 65), (1, 6, 55)], {(2, 3): 45}),
    "banks13": (13, 6, [(0, 200, 15, .02), (3, 100, 28, 0), (7, 140, 50, .06), (10, 130, 69, 0)],
                [(1, 80), (4, 60), (8, 100), (11, 90)], [(2, 8, 80), (4, 12, 65)], {}),
    # Evaluation grids. Keep every load, precision and remapping of a grid together.
    "cove5": (5, 0, [(0, 100, 14, .07), (2, 80, 31, .02), (4, 110, 62, 0)],
              [(1, 70), (3, 90)], [(1, 4, 58)], {}),
    "harbor8": (8, 4, [(0, 140, 12, .04), (3, 80, 17, .04), (5, 140, 40, .02), (7, 90, 53, 0)],
                [(1, 70), (2, 40), (4, 100), (6, 70)], [(0, 6, 52), (3, 7, 41)], {}),
    "orchard11": (11, 0, [(0, 170, 8, .03), (2, 100, 21, 0), (6, 130, 34, .06), (9, 100, 78, 0)],
                  [(2, 50), (4, 90), (7, 80), (10, 70)], [(0, 6, 75), (3, 9, 68)], {(5, 6): 52}),
    "bridge15": (15, 7, [(0, 170, 13, .04), (4, 130, 24, .01), (8, 180, 35, .07),
                          (12, 100, 52, 0), (14, 80, 56, .01)],
                 [(1, 70), (3, 80), (7, 100), (10, 90), (13, 60)], [(1, 10, 84), (6, 13, 56)], {}),
    "grove19": (19, 0, [(0, 210, 15, .03), (4, 160, 28, .04), (9, 130, 41, .02),
                         (12, 110, 63, .01), (17, 130, 94, 0)],
                [(2, 80), (3, 50), (6, 90), (10, 100), (14, 70), (18, 60)],
                [(2, 13, 97), (4, 11, 130), (0, 9, 105)], {}),
}

HOLDOUT = ("cove5", "harbor8", "orchard11", "bridge15", "grove19")


def fixed_grid(name):
    n, split, assets, loads, ties, limits = GRIDS[name]
    net = pp.create_empty_network(name=name)
    for _ in range(n):
        pp.create_bus(net, vn_kv=230.)
    for bus, mw in loads:
        pp.create_load(net, bus, p_mw=float(mw))
    for index, (bus, capacity, linear, square) in enumerate(assets):
        bounds = dict(bus=bus, min_p_mw=0., max_p_mw=float(capacity))
        if index:
            unit, kind = pp.create_gen(net, p_mw=0., controllable=True, **bounds), "gen"
        else:
            unit, kind = pp.create_ext_grid(net, **bounds), "ext_grid"
        pp.create_poly_cost(net, unit, kind, cp1_eur_per_mw=linear, cp2_eur_per_mw2=square)
    backbone = []
    for first, stop in ([(0, split), (split, n)] if split else [(0, n)]):
        for u in range(first, stop):
            v = u+1 if u+1 < stop else first
            backbone.append((u, v, limits.get((u, v), sum(r[1] for r in assets))))
    for u, v, mw in backbone + ties:
        pp.create_line_from_parameters(net, u, v, length_km=12+(3*u+7*v) % 31,
                                       r_ohm_per_km=.08, x_ohm_per_km=.36, c_nf_per_km=0.,
                                       max_i_ka=mw/(np.sqrt(3)*230.))
    return net


def network(spec):
    name, load, *_ = spec
    if name in GRIDS:
        net = fixed_grid(name)
    elif name in ("two_areas5", "mesh6"):
        net = example_grid(name)
    elif name in ("case3_low_gen", "case3_high_gen", "case4_low_gen", "case4_high_gen"):
        net = getattr(small_grids, name)()
    else:
        net = getattr(pn, name)()
    demand = float(net.load.p_mw.sum())
    # Both precision arms must solve exactly the same economic dispatch problem.
    quantum = CFG["demand_quantum"]
    target = round(demand * load / quantum) * quantum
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


def continuous_reference(m):
    """Bound the convex DC optimum with LP tangents and feasible dispatch costs.

    Original physical bounds and the decoder's flow rows are used, before
    grid tightening. Cost epigraphs include fixed charges and convex PWL bids.
    """
    n = len(m.assets)
    box = [m.bounds[et, i] for et, i, _ in m.assets]
    loads = np.array(list(m.load.values()))
    buses = [m.pos[b] for _, _, b in m.assets]
    H = m.full_H if m.cfg.decode_with_full_ptdf else m.H
    rows, rhs, curves = [], [], []
    for line in m.lines:
        if np.isfinite(line["p_max"]):
            h = H[line["idx"]]
            for sign in (1, -1):
                rows.append(np.r_[sign*h[buses], np.zeros(n)])
                rhs.append(line["p_max"] + sign*(h @ loads))

    n_lines = len(rows)

    def cut(k, slope, intercept):
        # price >= slope * MW + intercept
        row = np.zeros(2*n)
        row[k], row[n+k] = slope, -1.
        rows.append(row)
        rhs.append(-intercept)

    for k, (et, i, _) in enumerate(m.assets):
        entry = m.costs[et][i]
        if entry["pwl"] is not None:
            if np.any(np.diff([s for _, _, s in entry["pwl"]]) < 0):
                raise ValueError("Non-convex piecewise bid")
            for left, _, slope in entry["pwl"]:
                cut(k, slope, m.true_cost(et, i, left)-slope*left)
            continue
        a, b, c = entry["coeffs"]
        if c < 0:
            raise ValueError("Non-convex quadratic bid")
        if c == 0:
            cut(k, b, a)
        else:
            curves.append((k, a, b, c))
            for p in np.linspace(*box[k], 5):
                cut(k, b+2*c*p, a-c*p*p)

    objective = np.r_[np.zeros(n), np.ones(n)]
    balance = np.r_[np.ones(n), np.zeros(n)]
    best, dispatch = math.inf, None
    for iteration in range(80):
        result = linprog(objective, A_ub=rows, b_ub=rhs, A_eq=[balance], b_eq=[loads.sum()],
                         bounds=box+[(None, None)]*n, method="highs",
                         options={"primal_feasibility_tolerance": 1e-8,
                                  "dual_feasibility_tolerance": 1e-8})
        if not result.success:
            raise ValueError(result.message)
        x = result.x[:n]
        if (abs(x.sum()-loads.sum()) > 1e-6 or
                any(p < lo-1e-6 or p > hi+1e-6 for p, (lo, hi) in zip(x, box)) or
                any(row[:n] @ x > limit+1e-6 for row, limit in zip(rows[:n_lines], rhs[:n_lines]))):
            raise ValueError("Continuous dispatch violates physical constraints")
        cost = math.fsum(m.true_cost(et, i, p) for p, (et, i, _) in zip(x, m.assets))
        if cost < best:
            best = cost
            dispatch = {f"{et}:{i}": float(p) for p, (et, i, _) in zip(x, m.assets)}
        if best < result.fun - 1e-5:
            raise ValueError("Continuous bounds inconsistent")
        if best-result.fun <= CFG["economic_tolerance"]:
            return best, min(best, float(result.fun)), dispatch, iteration+1
        for k, a, b, c in curves:
            cut(k, b+2*c*x[k], a-c*x[k]**2)
    raise ValueError("Continuous cost interval did not converge")


def problem_features(m, logical, tags, target):
    h = np.array([logical.linear[v] for v in logical.variables])
    couplings = [(u, v, j) for u, v, j in logical.iter_quadratic() if j]
    j = np.array([x[2] for x in couplings])
    dispatch = np.array([tags[v][0] != "slack_lines" for v in logical.variables])
    mw = np.array([abs(tags[v][2]) for v in logical.variables])
    load = np.array([abs(logical.linear[v])+sum(abs(a) for a in logical.adj[v].values())
                     for v in logical.variables])
    capacity = sum(m.bounds[et, i][1] for et, i, _ in m.assets)
    prices = [m.costs[et][i]["coeffs"][1] for et, i, _ in m.assets]
    features = dict(n_bus=len(m.pos), n_line=len(m.lines), n_generator=len(m.assets),
                    n_dispatch=int(dispatch.sum()), n_slack=int((~dispatch).sum()),
                    capacity_mw=capacity, demand_capacity_ratio=target/capacity if capacity else None,
                    linear_price_sd=float(np.std(prices)), load_cv=load.std()/load.mean(),
                    dispatch_load_share=load[dispatch].sum()/load.sum(),
                    weight_mw_max=mw[dispatch].max(initial=0.))
    for name, x in [("h", abs(h)), ("j", abs(j)), ("load", load),
                    ("degree", np.array([sum(a != 0 for a in logical.adj[v].values())
                                         for v in logical.variables]))]:
        for k, value in zip(("min", "p10", "median", "p90", "max"), np.quantile(x, [0,.1,.5,.9,1])):
            features[name+"_"+k] = value
        features.update({name+"_mean": x.mean(), name+"_sd": x.std(),
                         name+"_rms": np.sqrt(np.mean(x*x)), name+"_l1": x.sum(),
                         name+"_range": dynamic_range(x)})
    return features


def prepare(spec):
    name, load, step, encoding, penalty = spec
    try:
        net, target = network(spec)
        formulator = QuboFormulator(**options(spec))
        model = formulator.formulate(net)
    except (ValueError, np.linalg.LinAlgError) as error:
        return str(error)
    logical = model.bqm.spin
    if logical.num_variables > CFG["max_logical"]:
        return f"{logical.num_variables} logical spins exceed cap {CFG['max_logical']}"
    if not logical.num_interactions:
        return "No logical interactions"
    m = model._model
    if any("fallback linear cost" in note for note in m.notes):
        return "Missing active-power prices. Fallback bids excluded."
    solution, info = ExactDiscreteSolver(**options(spec), compute_strict=False,
                                        balance_tol_mw=1e-6, line_tol_mw=1e-6,
                                        time_limit_s=CFG["reference_seconds"]).solve_opf(net)
    status = info["status"]
    proven = status == "Success" and info["algorithmic_metrics"]["proven_optimal"]
    optimum = float(solution["cost_eur_per_hr"]) if proven else None
    pid = identity(spec)
    nid = identity(name, load, target)
    gid = graph_key(logical)
    try:
        upper, lower, dispatch, iterations = continuous_reference(m)
        if proven and optimum < lower - CFG["economic_tolerance"]:
            raise ValueError("Discrete optimum below continuous lower bound")
        if proven and optimum < upper:
            names = {"gen": "generator_dispatch_mw", "sgen": "static_generator_dispatch_mw",
                     "ext_grid": "slack_dispatch_mw"}
            dispatch = {f"{et}:{i}": item["p_mw"] for et, field in names.items()
                        for i, item in solution[field].items()}
            upper, lower = optimum, min(optimum, lower)
        economic = (pid, "bounded", upper, lower, dump(dispatch), dump(dict(iterations=iterations)))
    except ValueError as exc:
        economic = (pid, "unavailable", None, None, None, str(exc))
        proven = False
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
    edges = [row for row in edges if row[3]]
    n = len(pos)
    return dict(
        features=problem_features(m, logical, tags, target),
        key=problem_key(name, model), status=status, proven=proven, economic=economic,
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
        return
    status = "ready" if result["proven"] else "uncertified"
    detail = result["key"]
    db.execute("INSERT OR IGNORE INTO networks VALUES (?,?,?,?,?)", result["network"])
    insert(db, "designs", pid, dump(spec), status, detail)
    insert(db, "problems", *result["problem"])
    insert(db, "problem_features", pid, dump(result["features"]))
    insert(db, "reference_solutions", *result["reference"])
    insert(db, "economic_references", *result["economic"])
    insert_many(db, "logical_variables", result["variables"])
    insert_many(db, "logical_interactions", result["edges"])


# The same cached model serves all layouts of one problem within a worker.
CFG = {}


def initialize(settings):
    global CFG
    CFG = settings
    device.cache_clear()
    rebuild.cache_clear()
    ocean.cache_clear()


@lru_cache(maxsize=4)
def device(bits=None):
    hw = Hardware.ideal_zephyr(m=CFG["zephyr_m"]) if bits is None else device().hardware
    precision = CFG["bits"] if bits is None else bits
    config = ProgrammingConfig()
    if precision != "infinite":
        levels = 2**int(precision)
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


def equivalent_positions(logical, graph):
    """Swapping vertices with identical open or closed neighbourhoods preserves edges."""
    positions = {v: k for k, v in enumerate(logical.variables)}
    classes = []
    for closed in (True, False):
        groups = defaultdict(list)
        for v in graph:
            if graph.degree(v):
                key = frozenset(graph[v]) | ({v} if closed else set())
                groups[key].append(positions[v])
        classes.extend(group for group in groups.values() if len(group) > 1)
    return classes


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


    # Screen by topology only. Assignment controls use compact, valid parents.
    viable = [e for ids in buckets.values() for e in ids]
    if not viable:
        return perf_counter()-start, attempts, [], [], []
    size = min(sum(unique[e][3]) for e in viable)
    longest = min(max(unique[e][3]) for e in viable)

    def acceptable(lengths):
        return (sum(lengths) <= min(CFG["qubit_limit"], size*CFG["qubit_ratio"]+1e-9)
                and max(lengths) <= longest+CFG["extra_length"])

    classes = equivalent_positions(logical, src)
    for source in CFG["methods"]:
        if not classes or source == "clique":
            continue
        parents = [eid for eid in buckets[source] if acceptable(unique[eid][3])][:CFG["matched_parents"]]
        for parent in parents:
            original = unique[parent][2]
            for variant in range(CFG["matched_variants"]):
                tick = perf_counter()
                seed = seed_for(CFG["seed"], "remap", gid, parent, variant)
                rng = np.random.default_rng(seed)
                mapping = original.copy()
                for group in classes:
                    old = mapping.copy()
                    for u, v in zip(group, rng.permutation(group)):
                        mapping[u] = old[v]
                validate_embedding(dict(zip(logical.variables, mapping, strict=True)), src, hw.graph)
                eid = identity(gid, mapping)
                method = source+"_permutation"
                status = "duplicate" if eid in unique else "valid"
                if eid not in unique:
                    unique[eid] = (method, seed, mapping, list(map(len, mapping)))
                attempts.append((gid, len(attempts), method, seed, perf_counter()-tick,
                                 status, eid, dump(dict(parent_id=parent, variant=variant))))
    times = {r[6]: r[4] for r in attempts if r[5] == "valid"}
    embeddings, chains, connections = [], [], []
    for eid, (method, seed, mapping, lengths) in unique.items():
        embeddings.append((eid, gid, method, seed, dump(mapping), sum(lengths), max(lengths),
                           float(np.mean(lengths)), float(np.sqrt(np.mean(np.square(lengths)))),
                           sum(n > 1 for n in lengths), int(acceptable(lengths)), times.get(eid)))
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
    clique = next((e[0] for e in embeddings if e[2] == "clique"), None)
    parents = {eid: json.loads(details).get("parent_id") for _, _, method, _, _, status, eid, details
               in attempts if method.endswith("_permutation") and status == "valid"}
    families = []
    for eid, _, method, _, mapping, *_ in embeddings:
        source = method.removesuffix("_permutation")
        parent = clique if method == "clique_permutation" else parents.get(eid)
        family = identity(gid, sorted(json.loads(mapping)))
        families.append((eid, family, parent, source, "reassigned" if parent else "original"))
    insert_many(db, "layout_families", families)
    insert_many(db, "chains", chains)
    insert_many(db, "physical_connections", edges)


# Secondary controls only. Transfer a fixed share of an Ocean split onto one
# random site, without changing its sum, chain edges or chain strengths.
def redistribute(base, rule, seed):
    physical = base.physical.copy()
    ar = base.ideal
    share = 1. if rule == "concentrated" else CFG["shift_share"]
    h_rng, j_rng = map(np.random.default_rng, np.random.SeedSequence(seed).spawn(2))
    if rule in ("both", "concentrated"):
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
    if rule in ("both", "concentrated"):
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
    if multiplier != 1:
        base = build_embedding(base.logical, device().hardware, base.embedding,
                               chain_strength=multiplier * base.strengths.uniform)
    return base if rule == "ocean" else redistribute(base, rule, seed)



# All selection inputs come from the logical model, topology and deterministic
# programming. Probe environments are shared across mappings within a problem.
def weighted(x, w):
    return float(x @ w / w.sum()) if w.sum() else None


def numeric(values):
    return {k: None if v is None or not np.isfinite(v) else float(v) for k, v in values.items()}


def context(model, pid):
    logical = model.bqm.spin
    pos = {v: i for i, v in enumerate(logical.variables)}
    tags = {label: (kind, asset, abs(weight)) for kind, group in model.variables.items()
            for asset, reg in group.items()
            for label, weight in zip(reg["bits"], reg["weights"], strict=True)}
    n = len(pos)
    kind = [tags[v][:2] for v in pos]
    dispatch = np.array([k != "slack_lines" for k, _ in kind])
    mw = np.array([tags[v][2] for v in pos], float)
    h = np.array([logical.linear[v] for v in pos])
    J = np.zeros((n, n))
    for u, v, j in logical.iter_quadratic():
        J[pos[u], pos[v]] = J[pos[v], pos[u]] = j
    i, j = np.triu_indices(n, 1)
    pairs = dispatch[i] & dispatch[j] & (mw[i] == mw[j])
    pairs &= np.array([kind[u] != kind[v] for u, v in zip(i, j)])
    rng = np.random.default_rng(seed_for(CFG["seed"], "contexts", pid))
    count = CFG["probe_count"]
    spins = rng.choice([-1., 1.], size=(n, 2*count))
    low = spins[:, count:]
    for _ in range(2*n):
        delta = -2*low*(h[:, None]+J@low)
        cols = np.flatnonzero(delta.min(axis=0) < -1e-10)
        if not len(cols):
            break
        low[delta.argmin(axis=0)[cols], cols] *= -1
    states = np.vstack([np.ones(2*count), spins])
    # Interleave uniform and descended states for the historical EDA probes.
    return dict(logical=np.column_stack([h, J]), mw=mw, dispatch=dispatch,
                pairs=(i[pairs], j[pairs]), low=states[:, count:],
                probe=np.column_stack([states[:, :count//2], states[:, count:count+count//2]]),
                beta=device().provenance()["sampler"]["beta_final"])


def sites(problem, ar):
    owner = np.asarray(problem.owner)
    internal = problem.is_chain
    a, b = ar.rows[internal], ar.cols[internal]
    u, w = ar.rows[~internal], ar.cols[~internal]
    v = np.zeros((len(owner), len(problem.variables)+1))
    v[:, 0] = ar.h
    np.add.at(v, (u, owner[w]+1), ar.J[~internal])
    np.add.at(v, (w, owner[u]+1), ar.J[~internal])
    return owner, a, b, u, w, v


@lru_cache(maxsize=12)
def partitions(k):
    indices = np.arange(1, 1 << (k-1))[:, None]
    return ((indices >> np.arange(k)) & 1).astype(float)


def cut_costs(sites_by_size, v, a, b, n):
    adjacency = np.zeros((len(v), len(v)), bool)
    adjacency[a, b] = adjacency[b, a] = True
    contrast, conflict = np.zeros(n), np.zeros(n)
    for size, ids, sub in sites_by_size:
        if size > CFG["enumerate_limit"]:
            return None, None
        mask = partitions(int(size))
        edges = adjacency[sub[:, :, None], sub[:, None, :]]
        support = ((mask @ edges)*(1-mask)).sum(axis=2)
        if np.any(support == 0):
            raise ValueError("Disconnected chain")
        total = v[sub].sum(axis=1, keepdims=True)
        left = mask @ v[sub]
        deviation = np.linalg.norm(left-mask.mean(axis=1)[:, None]*total, axis=2)
        cancellation = (np.linalg.norm(left, axis=2)+np.linalg.norm(total-left, axis=2)
                        - np.linalg.norm(total, axis=2))
        contrast[ids] = (deviation/support).max(axis=1)
        conflict[ids] = (cancellation/support).max(axis=1)
    return contrast, conflict


def grouped_sites(owner):
    length = np.bincount(owner)
    order = owner.argsort(kind="stable")
    offset = length.cumsum()-length
    for size in np.unique(length[length > 1]):
        ids = np.flatnonzero(length == size)
        yield size, ids, order[offset[ids, None]+np.arange(size)]


def routing(base, ctx):
    logical, mw, dispatch = ctx["logical"], ctx["mw"], ctx["dispatch"]
    owner, a, b, u, w, v = sites(base, base.ideal)
    length = np.bincount(owner)
    n = len(length)
    multi = length > 1
    degree = np.bincount(np.r_[a, b], minlength=len(owner))
    x, y = owner[u], owner[w]
    ids = np.minimum(x, y)*n+np.maximum(x, y)
    counts = np.bincount(ids, minlength=n*n)
    i, j = np.nonzero(np.triu(logical[:, 1:], 1))
    weights = abs(logical[i, j+1])
    links = counts[i*n+j]
    if (links == 0).any():
        raise ValueError("Missing physical contact")
    denom = np.maximum(1, degree)
    demand = np.linalg.norm(v, axis=1)
    delta = v-(logical/length[:, None])[owner]
    imbalance = np.linalg.norm(delta, axis=1)
    load = np.linalg.norm(logical, axis=1)
    l1 = np.abs(logical).sum(axis=1)

    def worst(values):
        maximum = np.zeros(n)
        np.maximum.at(maximum, owner, values)
        return maximum

    contrast = worst(imbalance/denom)
    stress = worst(demand/denom)
    dispatch_mw = mw*dispatch
    heavy = weights >= np.quantile(weights, .9)
    single = (links == 1).astype(float)
    gen = dispatch[i] & dispatch[j]
    endpoints = np.unique(np.r_[u*n+y, w*n+x])
    spread = np.bincount(owner[endpoints//n]*n+endpoints%n, minlength=n*n)
    few_sites = np.minimum(spread[i*n+j], spread[j*n+i])
    diameter = []
    for chain in base.embedding.values():
        diameter.append(nx.diameter(device().hardware.graph.subgraph(chain)))
    total = length.sum()
    out = dict(n_physical=total, longest=length.max(), n_chained=multi.sum(),
               length_sd=length.std(), length_p90=np.quantile(length, .9),
               mean_length=length.mean(), even_chains=(length%2 == 0).sum(),
               even_load_share=weighted((length%2 == 0).astype(float), l1),
               chained_load_share=weighted(multi.astype(float), l1),
               weighted_length=weighted(length, l1), mean_diameter=np.mean(diameter),
               max_diameter=max(diameter), branch_sites=(degree > 2).sum(),
               extra_bonds=len(a)-total+n, utilization=total/len(device().hardware.graph),
               active_contacts=links.sum(), n_dispatch_ge4=(dispatch & (length >= 4)).sum(),
               single_link_share=weighted(single, weights), length_mw=weighted(length, dispatch_mw),
               heavy_single_share=weighted(single, weights*heavy),
               dispatch_single=weighted(single, weights*gen), slack_single=weighted(single, weights*~gen),
               single_squared=weighted(single, weights**2), single_unweighted=single.mean(),
               inverse_contacts=weighted(1/links, weights),
               inverse_contacts_squared=weighted(1/links, weights**2),
               concentrated_end=weighted(few_sites == 1, weights),
               inverse_sites=weighted(1/few_sites, weights),
               contact_load_rms=np.sqrt((weights**2/links).sum()),
               site_imbalance=np.abs(delta).sum()/l1.sum(),
               n_exchange_pairs=len(ctx["pairs"][0]))
    ext = abs(base.ideal.J[~base.is_chain])
    for power, name in [(1, "peak_per_bond"), (2, "peak_rms_per_bond")]:
        local = abs(v[:, 0])**power + np.bincount(np.r_[u, w], np.tile(ext**power, 2), minlength=len(v))
        loads = local**(1/power)
        out[name] = (loads/denom)[degree > 0].max() if multi.any() else None
        if power == 1:
            out["site_imbalance"] = abs(loads-(l1/length)[owner]).sum()/l1.sum()

    cut, conflict = cut_costs(grouped_sites(owner), v, a, b, n)
    per_chain = [numeric(dict(site_contrast=contrast[k], load_l2=load[k],
                              cut_contrast=cut[k] if cut is not None else None,
                              cut_conflict=conflict[k] if conflict is not None else None))
                 for k in range(n)]
    if multi.any():
        out.update(contact_contrast=contrast[multi].mean(),
                   dispatch_contrast=weighted(contrast, dispatch*multi),
                   dispatch_contrast_mw=weighted(contrast, dispatch_mw*multi),
                   slack_contrast=weighted(contrast, (~dispatch)*multi),
                   contrast_p90=np.quantile(contrast[multi], .9), contrast_max=contrast.max(),
                   contrast_rms=np.sqrt(np.mean(contrast[multi]**2)),
                   contrast_load=weighted(contrast, load*multi),
                   contrast_relative=weighted(contrast/np.maximum(load, 1e-15), multi),
                   contrast_l1=worst(np.abs(delta).sum(axis=1)/denom)[multi].mean(),
                   contrast_site_mean=(imbalance/denom)[multi[owner]].mean(),
                   stress_mw=weighted(stress, dispatch_mw*multi), stress_p90=np.quantile(stress[multi], .9),
                   stress_ends=weighted(demand, (degree == 1).astype(float)),
                   leaf_share=(degree == 1).sum()/multi[owner].sum(),
                   branching_fraction=(degree > 2).sum()/multi[owner].sum())
        if cut is not None:
            out.update(cut_contrast=cut[multi].mean(), cut_tail=np.quantile(cut[multi], .9),
                       cut_load=weighted(cut, load*multi), dispatch_cut=weighted(cut, dispatch*multi),
                       cut_mw=weighted(cut, dispatch_mw*multi), cut_conflict=conflict[multi].mean(),
                       cut_conflict_mw=weighted(conflict, dispatch_mw*multi),
                       cut_conflict_tail=np.quantile(conflict[multi], .9))
            if out["cut_mw"] is not None:
                out["cut_excess_mw"] = out["cut_mw"]-out["dispatch_contrast_mw"]
    return numeric(out), per_chain


def exchange_rows(m, i, j):
    """Half the energy gap for (+,-) versus (-,+). Mutual coupling cancels."""
    w = m[i]-m[j]
    rows = np.arange(len(i))
    w[rows, i+1] = w[rows, j+1] = 0.
    return w


def preference(physical_half_gap, signs, beta):
    """Signed thermal advantage of the intended lower endpoint over the other."""
    use = signs != 0
    return (signs[use]*np.tanh(beta*physical_half_gap[use])).mean() if use.any() else np.nan


def completion(energy, levels):
    """Exact log probability of reaching all plus in a random permutation sweep.

    Spins start all minus. Each site is proposed once, with Metropolis acceptance.
    A single rejected proposal prevents completion. Average over all k! orders
    by conditioning on which of the flipped sites was proposed last.
    """
    logp = np.zeros_like(energy)
    for ids, parents in levels:
        accepted = np.minimum(0., energy[..., parents]-energy[..., ids, None])
        logp[..., ids] = (np.logaddexp.reduce(logp[..., parents]+accepted, axis=-1)
                          - np.log(parents.shape[1]))
    return logp[..., -1]


@lru_cache(maxsize=12)
def chain_states(k):
    masks = np.arange(1 << k)
    bits = 1 << np.arange(k)
    on = (masks[:, None] & bits) != 0
    spin = 2.*on-1
    left, right = np.triu_indices(k, 1)
    levels = []
    for size in range(1, k+1):
        ids = masks[on.sum(axis=1) == size]
        parents = (ids[:, None] ^ bits)[on[ids]].reshape(len(ids), size)
        levels.append((ids, parents))
    return spin, left, right, spin[:, left]*spin[:, right], levels


def chain_diagnostics(owner, a, b, coupling, v, total, ctx):
    """Frozen neighbours. Separate equilibrium, minimax and one-sweep estimates."""
    length = np.bincount(owner)
    multi = length > 1
    if not multi.any():
        return {}
    order = owner.argsort(kind="stable")
    start = length.cumsum()-length
    bond = np.bincount(np.r_[a, b], np.tile(-coupling, 2), minlength=len(owner))
    if (bond[multi[owner]] <= 0).any():
        return {}
    beta = ctx["beta"]
    norm = np.linalg.norm(v, axis=1)
    support = np.bincount(owner, bond)/2
    deviation = np.linalg.norm(v-(total/length[:, None])[owner], axis=1)
    opposition = np.bincount(owner, norm)-np.linalg.norm(total, axis=1)
    def peak(values):
        return np.maximum.reduceat(values[order], start, axis=0)[multi].mean()

    def orient(states):
        return (v @ states)*np.where((total @ states)[owner] <= 0, 1., -1.)

    k = CFG["shortcut_count"]
    f = orient(ctx["low"][:, :k])
    entry = np.minimum(0., -2*beta*(bond[:, None]+f))
    initiation = np.logaddexp.reduceat(entry[order], start, axis=0)-np.log(length[:, None])
    out = dict(chain_conflict=(opposition[multi]/support[multi]).mean(),
               mean_stress=peak(norm/np.where(bond > 0, bond, 1.)),
               site_contrast=peak(deviation/np.where(bond > 0, bond, 1.)),
               weak_support=np.minimum.reduceat(bond[order], start)[multi].mean(),
               local_risk=peak(expit(2*beta*(f-bond[:, None]))), log_initiation=initiation[multi].mean())
    if length.max() > CFG["enumerate_limit"]:
        return out
    bonds = np.zeros((len(v), len(v)))
    bonds[a, b] = bonds[b, a] = coupling
    field = v @ ctx["probe"]
    reverse = orient(ctx["low"][:, k:])
    aligned = np.ones((len(total), field.shape[1]))
    barrier = np.zeros_like(aligned)
    margins, logs = [], []
    for size, ids, sub in grouped_sites(owner):
        spin, left, right, products, levels = chain_states(int(size))
        internal = (bonds[sub[:, left], sub[:, right]] @ products.T)[:, None, :]
        energy = beta*(field[sub].transpose(0, 2, 1) @ spin.T + internal)
        better = np.minimum(energy[..., 0], energy[..., -1])
        worse = np.maximum(energy[..., 0], energy[..., -1])
        margins.append((energy[..., 1:-1].min(axis=-1)-better).ravel())
        prob = np.exp(energy.min(axis=-1, keepdims=True)-energy)
        aligned[ids] = (prob[..., 0]+prob[..., -1])/prob.sum(axis=-1)
        for states, parents in levels:
            energy[..., states] = np.maximum(energy[..., states], energy[..., parents].min(axis=-1))
        barrier[ids] = np.maximum(0., energy[..., -1]-worse)
        cost = beta*(reverse[sub].transpose(0, 2, 1) @ spin.T + internal)
        logs.append(completion(cost, levels).ravel())
    out.update(aligned_probability=aligned.mean(),
               weak_chain_probability=np.quantile(aligned.mean(axis=1), .1),
               stability_margin=np.quantile(np.concatenate(margins), .1),
               negative_barrier=-barrier.mean(), negative_high_barrier=-np.quantile(barrier, .9),
               unblocked_fraction=(barrier <= 1.).mean(), log_completion=np.concatenate(logs).mean())
    return out


def physics(problem, program, ctx):
    ar = program.corrected
    owner, a, b, _, _, v = sites(problem, ar)
    ref, beta = ctx["logical"], ctx["beta"]
    actual = np.zeros_like(ref)
    np.add.at(actual, owner, v)
    out = chain_diagnostics(owner, a, b, ar.J[problem.is_chain], v, actual, ctx)
    # Each edge occurs twice in a local-field matrix. Count it once in the fit.
    upper = np.column_stack([np.ones(len(ref), bool), np.triu(np.ones_like(ref[:, 1:], bool), 1)])
    gain = (actual[upper] @ ref[upper])/(ref[upper] @ ref[upper])
    if gain <= 0:
        return numeric(out)
    residual = actual/gain-ref
    norm = np.linalg.norm
    ideal_field = ref @ ctx["probe"]
    field = actual @ ctx["probe"]
    nonzero = abs(ideal_field) > 1e-12*abs(ideal_field).max()
    gap = 2*beta*abs(field[nonzero])
    mw, dispatch = ctx["mw"], ctx["dispatch"]
    rms = norm(residual, axis=1)
    out.update(scale=program.factor, coefficient_fidelity=-norm(residual[upper])/norm(ref[upper]),
               relative_error=norm(actual[upper]/program.factor-ref[upper])/norm(ref[upper]),
               max_logical_error=abs(actual[upper]/program.factor-ref[upper]).max(),
               erased_l1=abs(ref[upper & (actual == 0)]).sum(),
               programmed_range=dynamic_range(np.r_[ar.h, ar.J]),
               mw_projection_error=weighted(rms, mw*dispatch),
               slack_projection_error=weighted(rms, (~dispatch).astype(float)),
               intended_scale=beta*program.factor)
    out["erased_share"] = out["erased_l1"]/abs(ref[upper]).sum()
    if gap.size:
        out.update(flip_fidelity=-norm(field/gain-ideal_field)/norm(ideal_field),
                   preference_agreement=(1+np.mean(np.sign(field[nonzero])*np.sign(ideal_field[nonzero])))/2,
                   log_gap=np.log1p(gap).mean(), lower_gap=np.quantile(gap, .1))
    i, j = ctx["pairs"]
    if len(i):
        ix = np.unique(np.r_[i, j])
        base = exchange_rows(ref, i, j)
        dev = exchange_rows(residual, i, j)
        physical = exchange_rows(actual, i, j)
        intended = base @ ctx["low"]
        signs = np.where(abs(intended) <= max(1., abs(intended).max())*1e-11, 0., np.sign(intended))
        k = CFG["shortcut_count"]
        norm0 = norm(base, axis=1)
        use = norm0 > max(1e-15, norm0.max()*1e-12)
        if use.any():
            rel = norm(dev[use], axis=1)/norm0[use]
            magnitude = norm(physical[use], axis=1)
            similarity = (physical[use]*base[use]).sum(axis=1)/norm0[use]/np.maximum(magnitude, 1e-15)
            out.update(dispatch_error=norm(residual[ix])/norm(ref[ix]),
                       field_contrast_error=np.sqrt(np.mean(dev[:, 0]**2)),
                       exchange_fidelity=-norm(dev)/norm(base),
                       exchange_tail_error=np.quantile(rel, .9), exchange_mean_error=rel.mean(),
                       exchange_alignment=similarity.mean(), exchange_mw_error=weighted(rel, mw[i][use]),
                       exchange_low_gap=np.quantile(magnitude, .1),
                       exchange_mw_gap=weighted(magnitude, mw[i][use]),
                       rms_exchange_gap=np.log1p(2*beta*norm(physical, axis=1)).mean(),
                       few_preferences=preference(physical @ ctx["low"][:, :k], signs[:, :k], beta),
                       thermal_preference=preference(physical @ ctx["low"][:, k:], signs[:, k:], beta))
    return numeric(out)


# Design one pool per coefficient realization. No sampled outcomes enter this stage.
TARGETS = dict(integrity="cut_mw", preservation="exchange_fidelity",
               distinguishability="rms_exchange_gap", accessibility="negative_barrier")
BALANCE = ("n_physical", "longest", "single_link_share", "contrast_load", "scale")
DIVERSITY = (*TARGETS.values(), *BALANCE, "heavy_single_share", "cut_conflict_mw",
             "dispatch_contrast_mw", "length_sd", "n_chained", "mean_diameter")


def design_pool(pid, frame, nominal):
    n = len(frame)
    cap = min(n, CFG["layouts"])
    fraction = cap/CFG["layouts"]
    random_quota = min(cap, max(int(CFG["random_count"] > 0), round(CFG["random_count"]*fraction)))
    fixed_quota = round(CFG["fixed_pairs"]*fraction)
    diverse_quota = round(CFG["diverse_count"]*fraction)
    pair_limit = cap-diverse_quota
    rng = np.random.default_rng(seed_for(CFG["seed"], "selection", pid))
    values = frame.reindex(columns=DIVERSITY).astype(float)
    # Disregard machine-scale variation. Undefined terms cannot form target pairs.
    scale = values.abs().max().clip(lower=1.)
    rounded = (values/scale).round(12)
    ranks = (rounded.rank()-.5)/n
    z = ranks.fillna(.5).to_numpy()
    active = np.zeros(n, bool)
    assigned, pairs, controls = {}, [], []
    ids = frame.embedding_id.tolist()
    families = frame.chain_set.to_numpy()
    methods = frame.source_method.to_numpy()

    def add(k, cohort):
        active[k] = True
        assigned[ids[k]] = cohort

    for k in rng.permutation(n)[:random_quota]:
        add(k, "random")

    def pair(left, right, concept, col):
        v = values[col].to_numpy()
        if v[left] > v[right]:
            left, right = right, left
        gaps = (ranks.iloc[left]-ranks.iloc[right]).abs()
        others = [x for x in (*TARGETS.values(), *BALANCE) if x != col
                  and not (concept == "integrity" and x == "contrast_load")]
        add(left, concept)
        add(right, concept)
        pairs.append((pid, len(pairs), concept, col, ids[left], ids[right],
                      float(v[left]), float(v[right]), float(gaps[col]),
                      float(gaps[others].max()), int(families[left] == families[right]),
                      int(methods[left] == methods[right]), dump(numeric(gaps[others].to_dict()))))

    # Independent pairs on identical physical chains. Prefer assignments where
    # the cut and single-site rules disagree, then large contrasts.
    fixed = []
    for _, ix in frame.groupby("chain_set").indices.items():
        if len(ix) < 2:
            continue
        u, w = np.triu_indices(len(ix), 1)
        a, b = ix[u], ix[w]
        delta = z[a]-z[b]
        score = np.abs(delta[:, :4]).max(axis=1)
        score += (delta[:, 0]*delta[:, DIVERSITY.index("dispatch_contrast_mw")] < 0)
        fixed.extend(zip(score, a, b))
    for score, i, j in sorted(fixed, reverse=True):
        if len(pairs) >= fixed_quota or len(assigned)+2 > pair_limit:
            break
        if active[i] or active[j]:
            continue
        col = "cut_mw" if np.isfinite(values.cut_mw.iloc[[i, j]]).all() else "contrast_load"
        if not np.isfinite(values[col].iloc[[i, j]]).all():
            continue
        pair(i, j, "fixed_chains", col)

    # Opposite target quartiles, tightest possible matching on the other ranks.
    # Compete round-robin so one concept cannot consume all good matches.
    proposals, counts = {}, {}
    for concept, col in TARGETS.items():
        r = ranks[col].to_numpy()
        lo = np.flatnonzero((r <= .25) & ~active)
        hi = np.flatnonzero((r >= .75) & ~active)
        left, right = np.repeat(lo, len(hi)), np.tile(hi, len(lo))
        others = [x for x in (*TARGETS.values(), *BALANCE)
                  if x != col and rounded[x].nunique() > 1
                  and not (concept == "integrity" and x == "contrast_load")]
        matrix = ranks[others].to_numpy()
        gap = abs(matrix[left]-matrix[right])
        worst = gap.max(axis=1, initial=0)
        valid = np.flatnonzero(worst <= CFG["match_caliper"])
        loss = (worst + np.sqrt(np.sum(gap**2, axis=1)/max(1, len(others)))
                + .08*(methods[left] != methods[right]) - .15*(r[right]-r[left]))
        keep = valid[loss[valid].argsort(kind="stable")]
        proposals[concept] = iter(zip(left[keep], right[keep]))
        counts[concept] = len(keep)
    for iteration in range(CFG["pairs_per_concept"]):
        for concept in sorted(TARGETS, key=counts.get):
            if len(assigned)+2 > pair_limit:
                break
            for i, j in proposals[concept]:
                if not active[i] and not active[j]:
                    pair(i, j, concept, TARGETS[concept])
                    if not iteration:
                        controls.extend([ids[i], ids[j]])
                    break

    # Maximize the distance to the nearest selected feature profile.
    distance = np.full(n, np.inf)
    for k in np.flatnonzero(active):
        distance = np.minimum(distance, np.sum((z-z[k])**2, axis=1))
    for _ in range(min(cap-len(assigned), diverse_quota)):
        k = np.argmax(np.where(active, -1., distance))
        add(k, "diverse")
        distance = np.minimum(distance, np.sum((z-z[k])**2, axis=1))
    for k in rng.permutation(np.flatnonzero(~active))[:cap-len(assigned)]:
        add(k, "fill")

    if nominal:
        rest = [eid for eid in assigned if eid not in controls]
        controls.extend(rng.permutation(rest).tolist())
        controls = set(controls[:CFG["controls"]])
    else:
        controls = set()

    def audit(x):
        return dict(defined=int(x.count()), distinct=int(x.nunique()), low=x.quantile(.1),
                    high=x.quantile(.9))
    all_scores = frame.select_dtypes(include="number").drop(columns="score_seconds")
    correlations = all_scores.corr(method="spearman")
    coverage = dict(eligible=n, selected=len(assigned), factorial=len(controls),
                    cohorts=pd.Series(list(assigned.values())).value_counts().to_dict(),
                    available_pairs=counts, pairs={k: sum(p[2] == k for p in pairs)
                                                 for k in ["fixed_chains", *TARGETS]},
                    random_probability=random_quota/n,
                    spread={k: numeric(audit(x)) for k, x in all_scores.items()},
                    selected_spread={k: numeric(audit(x[active])) for k, x in all_scores.items()},
                    correlations={k: numeric(x.iloc[i+1:].to_dict())
                                  for i, (k, x) in enumerate(correlations.items())})
    return assigned, controls, pairs, coverage


def plan_problem(job):
    spec, expected, gid, layouts = job
    pid = identity(spec)
    start = perf_counter()
    if not layouts:
        return 0., [], [], dict(eligible=0, selected=0, factorial=0, reason="No acceptable mappings")
    model = rebuild(spec, expected, gid)
    ctx = context(model, pid)
    rows, records = [], []
    for eid, mapping, family, source in layouts:
        tick = perf_counter()
        base = ocean(spec, expected, gid, mapping)
        if list(base.variables) != list(model.bqm.variables):
            raise RuntimeError("Logical variable order changed")
        shape, chain = routing(base, ctx)
        programmed = physics(base, device().program(base, seed=0), ctx)
        shape["score_seconds"] = perf_counter()-tick
        rows.append(dict(embedding_id=eid, chain_set=family, source_method=source, **shape, **programmed))
        records.append((eid, dump(dict(routing=shape, baseline=programmed)), dump(chain)))
    selected, controls, pairs, coverage = design_pool(pid, pd.DataFrame(rows), spec[1] == 1.)
    scores = [(pid, eid, selected.get(eid), int(eid in controls), raw, chain)
              for eid, raw, chain in records]
    return perf_counter()-start, scores, pairs, coverage


def save_plan(db, job, result):
    seconds, scores, pairs, coverage = result
    insert(db, "plans", identity(job[0]), seconds, dump(coverage))
    insert_many(db, "pool", scores)
    insert_many(db, "matched_pairs", pairs)


def plan_jobs(db, problems):
    saved = {r[0] for r in db.execute("SELECT problem_id FROM plans")}
    layouts, jobs = {}, []
    for spec, expected, gid, _ in problems:
        if identity(spec) in saved:
            continue
        if gid not in layouts:
            layouts[gid] = db.execute("""SELECT embedding_id,layout_json,chain_set,source_method
                FROM embeddings JOIN layout_families USING(embedding_id)
                WHERE graph_id=? AND acceptable=1 ORDER BY embedding_id""", (gid,)).fetchall()
        jobs.append((spec, expected, gid, layouts[gid]))
    return jobs


def program_rows(aid, problem, program, chains, bits):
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
    # Separate scale, resolution and erasure. Large ranges can come from a
    # large numerator, a small surviving denominator, or both.
    for name, vector in (("ideal", np.r_[ideal.h, ideal.J]),
                         ("programmed", np.r_[actual.h, actual.J]),
                         ("external", np.r_[actual.h, actual.J[mask]]),
                         ("logical", target), ("realized", realized)):
        nonzero = np.abs(vector[vector != 0])
        if nonzero.size:
            features[name+"_min"] = float(nonzero.min())
            features[name+"_max"] = float(nonzero.max())
            features[name+"_p05"] = float(np.quantile(nonzero, .05))
    features.update(dac_bits=None if bits == "infinite" else int(bits), erased_l1=float(np.abs(target[realized == 0]).sum()),
                    erased_fields=int(np.count_nonzero((ideal.h != 0) & (actual.h == 0))),
                    erased_couplers=int(np.count_nonzero(mask & (ideal.J != 0) & (actual.J == 0))),
                    sign_flips=int(np.count_nonzero(target*realized < 0)),
                    max_logical_error=float(np.abs(target-realized).max()))
    # Per-logical-edge multiplicity and per-site load, before and after programming.
    owners = problem.owner
    u, v = owners[ideal.rows[mask]], owners[ideal.cols[mask]]
    pair = np.minimum(u, v)*len(chains) + np.maximum(u, v)
    _, key = np.unique(pair, return_inverse=True)
    inside = problem.is_chain
    sites = np.r_[ideal.rows[mask], ideal.cols[mask]]
    degree = np.bincount(np.r_[ideal.rows[inside], ideal.cols[inside]], minlength=len(ideal.h))
    linked = degree > 0
    for stage, ar in (("ideal", ideal), ("programmed", actual)):
        j = np.abs(ar.J[mask])
        h = np.abs(ar.h)
        count = np.bincount(key, (j > 0).astype(float))
        loads = h + np.bincount(sites, np.tile(j, 2), minlength=len(h))
        rms = np.sqrt(h*h + np.bincount(sites, np.tile(j*j, 2), minlength=len(h)))
        features[stage+"_single_link_share"] = float(j[count[key] == 1].sum()/j.sum()) if j.sum() else None
        features[stage+"_peak_link"] = float(j.max(initial=0))
        features[stage+"_peak_site"] = float(loads.max())
        features[stage+"_peak_per_bond"] = float((loads[linked]/degree[linked]).max(initial=0))
        features[stage+"_peak_rms_per_bond"] = float((rms[linked]/degree[linked]).max(initial=0))
        features[stage+"_nonzero_contacts"] = int(np.count_nonzero(j))
        features[stage+"_site_imbalance"] = float(np.abs(loads-np.bincount(
            owners, loads)[owners]/np.bincount(owners)[owners]).sum()/loads.sum()) if loads.sum() else None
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
    rows, costs, feasible_ids = [], [], []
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
            feasible_ids.append(i)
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
    # Never rank an infeasible dispatch by its apparent savings. Missing
    # solutions stay distinct from feasible but costly dispatches.
    ordered = sorted(costs)
    unique = {tuple(dispatch[i]) for i in feasible_ids}
    intact_costs = [cost for i, cost in zip(feasible_ids, costs) if not broken[i].any()]
    broken_costs = [cost for i, cost in zip(feasible_ids, costs) if broken[i].any()]
    within = [sum(c <= optimum+fraction*abs(optimum)+1e-8 for c in costs)
              for fraction in (0., .001, .01, .02, .05)]
    economy = (len(costs), len(unique), feasible_ids[0]+1 if costs else None,
               feasible_ids[costs.index(ordered[0])]+1 if costs else None,
               math.fsum(costs), float(np.mean(costs)) if costs else None,
               float(np.median(costs)) if costs else None,
               float(np.mean(ordered[:math.ceil(len(costs)/10)])) if costs else None,
               ordered[-1] if costs else None, *within, len(intact_costs), len(broken_costs),
               min(intact_costs, default=None), min(broken_costs, default=None))
    dispatch_weight = np.zeros(len(chains))
    slack = np.zeros(len(chains), bool)
    positions = {v: k for k, v in enumerate(problem.variables)}
    for kind, group in model.variables.items():
        for reg in group.values():
            ids = [positions[v] for v in reg["bits"]]
            if kind == "slack_lines":
                slack[ids] = True
            else:
                dispatch_weight[ids] = np.abs(reg["weights"])
    economy += (float((broken @ dispatch_weight).mean()),
                float(broken[:, slack].mean()) if slack.any() else None,
                float(tied.mean()), float(np.var(costs)) if costs else None,
                float(np.mean([abs(row[10]) for row in rows])),
                float(max(row[11] for row in rows)))
    return summary, chain_rows, rows, economy


def sample(job):
    start = perf_counter()
    spec, expected, gid, eid, mapping, optimum, rule, multiplier, bits, indices = job
    pid = identity(spec)
    aid = identity(pid, eid, rule, multiplier, bits)
    allocation_seed = seed_for(CFG["seed"], "allocation", gid, eid)
    model = rebuild(spec, expected, gid)
    base = ocean(spec, expected, gid, mapping)
    problem = allocate(base, rule, multiplier, allocation_seed)
    if problem is None:
        return (aid, pid, eid, rule, multiplier, str(bits), "No distinct split or chain strength"), None, [], 0.
    if problem.variables != list(model.bqm.variables):
        raise RuntimeError("Unexpected logical variable order")
    chains = chain_indices(problem)
    allocation = (aid, pid, eid, rule, multiplier, str(bits), allocation_seed,
                  float(problem.strengths.uniform), float(problem.physical.offset))
    records = []
    first = None
    emulator = device(bits) if bits != CFG["bits"] else device()
    for index in indices:
        # Pair the complete seed schedule across layouts and allocation arms.
        seed = seed_for(CFG["seed"], "sample", pid, index)
        result = emulator.sample(problem, seed=seed, num_reads=CFG["reads"],
                                 reads_per_programming=CFG["reads"], output_vartype=dimod.BINARY,
                                 chain_break_method="majority", postprocess="raw",
                                 spin_reversal=False, keep_target=True, keep_programs=True,
                                 include_provenance=False)
        program = result.programs[0]
        if first is None:
            first = program
            row, per_chain, terms = program_rows(aid, problem, program, chains, bits)
            if (rule, multiplier, bits) != baseline():
                physics_values = physics(problem, program, context(model, pid))
                keys = {r[2] for r in terms}
                terms.extend((aid, -1, key, "1", value) for key, value in physics_values.items()
                             if key not in keys)
            stored = row, per_chain, terms
        if (program.gauge is not None or not np.array_equal(program.noisy.h, first.corrected.h)
                or not np.array_equal(program.noisy.J, first.corrected.J)):
            raise RuntimeError("Cannot share stochastic programming across runs")
        records.append(collect_run(aid, model, problem, chains, optimum, index, seed, result))
    return allocation, stored, records, perf_counter()-start


def save_samples(db, job, result):
    allocation, stored, records, elapsed = result
    if stored is None:
        db.execute("INSERT OR IGNORE INTO skipped_allocations VALUES (?,?,?,?,?,?,?)", allocation)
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
    insert(db, "sampling_blocks", row[0], job[-1][0], len(records), elapsed)
    for summary, per_chain, reads, economy in records:
        run_id = insert(db, "sampling_runs", None, *summary).lastrowid
        insert(db, "cycle_economics", run_id, *economy)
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
    source = Path(__file__).read_text(encoding="utf-8")
    code = source.rsplit('\nif __name__ == "__main__":', 1)[0]
    versions = {p: metadata.version(p) for p in ("dimod", "dwave-system", "dwave-samplers",
                "dwave-networkx", "minorminer", "networkx", "pandapower", "pandas", "numpy", "scipy")}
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
        if previous:
            prior_settings, saved = map(json.loads, previous)
            if dump(prior_settings) != dump(settings) or dump(saved) != dump(provenance):
                db.close()
                raise ValueError("Study settings, sources or environment changed. Use a new database.")
    db.execute("PRAGMA foreign_keys=ON")
    db.execute("PRAGMA journal_mode=WAL")
    db.execute("PRAGMA synchronous=FULL")
    db.executescript(SCHEMA)
    for view in ("v_candidates", "v_allocations", "v_embeddings", "v_chains", "v_references",
                 "v_economic_reads", "v_economic_runs", "v_economic_allocations",
                 "v_economic_budgets", "v_paired_controls", "v_runs", "v_reads",
                 "programming_cycles", "chain_breaks"):
        db.execute(f"SELECT * FROM {view} LIMIT 0")
    with db:
        previous = db.execute("SELECT settings,provenance FROM study WHERE id=1").fetchone()
        if previous is None:
            edges = sorted((min(q, r), max(q, r)) for q, r in hw.graph.edges)
            hardware = arrays(nodes=sorted(hw.graph), edges=edges,
                              groups=[hw.edge_groups[edge] for edge in edges],
                              s=schedule.s, A=schedule.A, B=schedule.B)
            insert(db, "study", 1, datetime.now().astimezone().isoformat(), dump(settings),
                   dump(provenance), hardware, source)
    return db


def remaining_problems(db, specs):
    seen = {pid for pid, in db.execute("SELECT problem_id FROM designs")}
    return [s for s in specs if identity(s) not in seen]


def active_problems(db, specs, *, mark=True):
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
            if mark:
                db.execute("UPDATE designs SET status=? WHERE problem_id=? AND status<>?",
                           (status, pid, status))
            unique.setdefault(key, (spec, key, gid, optimum))
    return list(unique.values())


def baseline():
    return "ocean", 1., CFG["bits"]


def controls():
    return [arm for arm in product(CFG["splits"], CFG["strengths"], CFG["precision_bits"])
            if arm != baseline()]


def sample_jobs(db, problems, seeds, pilot):
    """Return missing blocks and the total requested cycles, including saved ones."""
    # The unique (allocation_id, seed_index) index covers both queries. Keep
    # only counts in memory and check individual seed IDs for partial arms.
    completed = dict(db.execute("""
        SELECT allocation_id,count(*) FROM sampling_runs
        WHERE seed_index >= 0 AND seed_index < ? GROUP BY allocation_id""", (seeds,)))
    skipped = {aid for aid, in db.execute("SELECT allocation_id FROM skipped_allocations")}
    jobs = []
    total = 0
    secondary = controls()
    for spec, expected, gid, optimum in problems:
        pid = identity(spec)
        rows = db.execute("""SELECT embedding_id,layout_json,controlled,method FROM pool
                             JOIN embeddings USING(embedding_id)
                             WHERE problem_id=? AND cohort IS NOT NULL ORDER BY embedding_id""", (pid,))
        layouts = list(rows)
        if pilot:
            # Include a control from each available generator in the pilot.
            choices = {}
            for item in sorted(layouts, key=lambda x: -x[2]):
                choices.setdefault(item[3], item)
            layouts = list(choices.values())
        for eid, mapping, control, _ in layouts:
            arms = [baseline()]
            if control:
                arms.extend(secondary)
            for rule, multiplier, bits in arms:
                aid = identity(pid, eid, rule, multiplier, bits)
                if aid in skipped:
                    continue
                total += seeds
                if completed.get(aid) == seeds:
                    continue
                saved = set()
                if aid in completed:
                    saved = {i for i, in db.execute(
                        "SELECT seed_index FROM sampling_runs WHERE allocation_id=?", (aid,))}
                indices = [i for i in range(seeds) if i not in saved]
                step = CFG["block_seeds"]
                for start in range(0, len(indices), step):
                    jobs.append((spec, expected, gid, eid, mapping, optimum, rule, multiplier, bits,
                                 indices[start:start+step]))
    # Mix short blocks rather than individual jobs to reuse the cached formulations.
    blocks = [jobs[i:i+32] for i in range(0, len(jobs), 32)]
    order = np.random.default_rng(CFG["seed"]).permutation(len(blocks))
    return [job for i in order for job in blocks[i]], total


def duration(seconds):
    if seconds < 60:
        return "under a minute"
    hours, minutes = divmod(round(seconds / 60), 60)
    return " ".join(f"{n} {unit}{'s' if n != 1 else ''}"
                    for n, unit in ((hours, "hour"), (minutes, "minute")) if n)


def remaining_time(db, specs, mode, seeds, workers, jobs=None):
    """Count the final workload once. Pilot jobs are a subset of the full plan."""
    pilot = mode == "pilot"
    pending = len(remaining_problems(db, specs))
    problems = active_problems(db, specs, mark=False)
    searches = dict(db.execute("SELECT graph_id,seconds FROM searches"))
    unbuilt = [gid for _, _, gid, _ in problems if gid not in searches]

    # Replace planning assumptions with actual unique graphs as they arrive.
    graphs = len(set(unbuilt)) + pending * (1 if pilot else .60)
    attempts = CFG["layout_trials"] * sum(m != "clique" for m in CFG["methods"])
    per_graph = (sum(searches.values()) / len(searches) if searches else
                 160 * max(1, attempts) / 96 * CFG["timeout"] / 5)
    seconds = math.ceil(pending / workers) + math.ceil(graphs / workers) * per_graph
    planned = dict(db.execute("SELECT problem_id,seconds FROM plans"))
    missing = [s for s, *_ in problems if identity(s) not in planned]
    seconds += (pending+len(missing))*(np.mean(list(planned.values())) if planned else 30.)/workers
    if mode == "plan":
        return seconds

    # Known graphs use the exact outstanding seed blocks, including resumes.
    if jobs is None:
        jobs, _ = sample_jobs(db, problems, seeds, pilot)
    qubits = dict(db.execute("SELECT embedding_id,n_physical FROM embeddings"))
    runs = sum(len(job[-1]) for job in jobs)
    work = sum(qubits[job[3]] * len(job[-1]) for job in jobs)
    layouts = CFG["layouts"] if not pilot else min(CFG["layouts"], 2*len(CFG["methods"]))
    extra = min(CFG["controls"], layouts)*len(controls())
    unknown = sum(layouts+extra*(s[1] == 1.) for s in missing)
    unknown += pending*(layouts+extra*(1 if pilot else 1/len(CFG["loads"])))
    runs += unknown * seeds
    work += unknown * seeds * 135

    # Worker time includes decoding. Add a small allowance for persistence.
    # Only the compact timing ledger is needed to recalibrate the estimate.
    elapsed, units = db.execute("""
        SELECT sum(block_time),sum(runs*n_physical) FROM (
            SELECT allocation_id,sum(worker_seconds) AS block_time,sum(cycles) AS runs
            FROM sampling_blocks GROUP BY allocation_id)
        JOIN allocations USING(allocation_id) JOIN embeddings USING(embedding_id)""").fetchone()
    rate = elapsed / (units*CFG["reads"]) if units else .000030 * CFG["sweeps"] / 1000
    parallel = min(workers, max(1, len(jobs) + math.ceil(unknown)))
    seconds += (work * rate + runs * .00005) * CFG["reads"] / parallel
    return seconds

class StatusLine:
    """Refresh in place in a terminal. Keep redirected logs readable."""
    def __init__(self):
        self.live = sys.stdout.isatty() or os.environ.get("PYCHARM_HOSTED") == "1"
        self.next_update = 0.
        self.width = 0

    def show(self, line, *, final=False):
        now = perf_counter()
        if now < self.next_update and not final:
            return
        self.next_update = now + (2 if self.live else 300)
        if self.live:
            limit = max(1, shutil.get_terminal_size().columns - 1)
            line = "\r" + line[:limit].ljust(min(limit, self.width))
            self.width = len(line) - 1
        print(line, end="\n" if final or not self.live else "", flush=True)


def time_left(seconds):
    minutes = max(0, round(seconds / 60))
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"~{hours}h {minutes:02}m left"
    return f"~{minutes}m left" if minutes else "<1m left"


def phase(db, pool, workers, label, jobs, compute, save, estimate, *, total, final_sampling=False):
    if not jobs:
        if final_sampling:
            print(f"{label} complete. All {total:,} cycles already saved.", flush=True)
        return
    sampling = compute is sample
    outstanding = sum(len(job[-1]) for job in jobs) if sampling else len(jobs)
    saved = total - outstanding
    forecast = estimate(jobs if final_sampling else None)
    line = StatusLine()
    start = perf_counter()
    last_save = None
    pending = {}
    todo = iter(jobs)
    completed = 0

    def display(final=False):
        now = perf_counter()
        elapsed = now - start
        fraction = saved / total if total else 1.
        filled = int(10 * fraction)
        bar = "#" * filled + "-" * (10 - filled)
        status = f"{label} [{bar}] {fraction:5.1%} {saved:,}/{total:,}"
        if not final:
            left = forecast - elapsed
            if final_sampling:
                # Blend the historical forecast with current throughput, including
                # startup, SQLite writes and other time outside the worker pool.
                prior = min(300., max(1., forecast))
                processed = outstanding - (total - saved)
                rate = (processed + prior * outstanding / max(1., forecast)) / (elapsed + prior)
                left = (total - saved) / rate
            age = (f"saved {int(now-last_save)}s ago" if last_save is not None
                   else f"waiting {int(elapsed)}s")
            status += f"  {time_left(left)}  {age}"
        line.show(status, final=final)

    def submit():
        job = next(todo, None)
        if job is not None:
            pending[pool.submit(compute, job)] = job

    display()
    for _ in range(min(len(jobs), 2*workers)):
        submit()
    while pending:
        done, _ = wait(pending, timeout=2, return_when=FIRST_COMPLETED)
        for future in done:
            job = pending.pop(future)
            try:
                result = future.result()
                with db:
                    save(db, job, result)
                last_save = perf_counter()
                if sampling and result[1] is None:
                    total -= len(job[-1])  # No distinct allocation for these seeds.
                else:
                    saved += len(result[2]) if sampling else 1
                completed += 1
                if completed % 500 == 0 and shutil.disk_usage(HERE).free < 5*2**30:
                    raise RuntimeError("Under 5 GiB free. Recover space and resume this study.")
            except sqlite3.OperationalError as exc:
                if "full" in str(exc).lower():
                    raise RuntimeError("Disk or database_limit_gib reached. Check free space "
                                       "and the file limit before resuming.") from exc
                raise
            except Exception as exc:
                raise RuntimeError(f"{label} failed for {str(job)[:130]}. "
                                   "Earlier checkpoints are intact.") from exc
            submit()
        display(final=not pending)


def dictionaries(db, sql, args=()):
    cursor = db.execute(sql, args)
    names = [c[0] for c in cursor.description]
    for row in cursor:
        yield dict(zip(names, row))


def splits(db):
    # A graph shared with a holdout grid also reserves the linked grid family.
    grids = defaultdict(set)
    for name, graph in db.execute("""SELECT network,graph_id FROM problems
            JOIN networks USING(network_id) JOIN designs USING(problem_id)
            WHERE status='ready'"""):
        grids[name].add(graph)
    family = {name: name.split("_")[0] if name.startswith(("case3_", "case4_")) else name
              for name in grids}
    for name in grids:
        for other in grids:
            if grids[name] & grids[other] and family[name] != family[other]:
                a, b = sorted([family[name], family[other]])
                family = {k: a if v == b else v for k, v in family.items()}
    reserved = {family[name] for name in CFG["holdout"] if name in family}
    return {name: (f, "holdout" if name in CFG["holdout"] else
                   "linked" if f in reserved else "development") for name, f in family.items()}


def save_csv(path, rows, names=None):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf8", newline="") as f:
        writer = csv.writer(f)
        if names is not None:
            writer.writerow(names)
        for row in rows:
            if names is None:
                names = list(row)
                writer.writerow(names)
            writer.writerow([row.get(k) for k in names])
    tmp.replace(path)


def query_csv(db, folder, name, sql):
    cur = db.execute(sql)
    labels = [d[0] for d in cur.description]
    save_csv(folder/name, (dict(zip(labels, r)) for r in cur), labels)


def problems_table(db):
    group = splits(db)
    items = {}
    for row in dictionaries(db, """SELECT d.problem_id,d.spec,d.status,d.detail,p.graph_id,p.network_id,
           p.n_logical,p.n_edges,p.density,p.logical_range,n.demand_mw,q.features,
           r.status AS reference_status,r.optimum AS optimum_eur_h,
           e.continuous_cost AS continuous_cost_eur_h,e.lower_bound AS continuous_lower_bound_eur_h,
           v.grid_gap_pct AS precision_floor_pct
           FROM designs d LEFT JOIN problems p USING(problem_id)
           LEFT JOIN networks n USING(network_id) LEFT JOIN problem_features q USING(problem_id)
           LEFT JOIN reference_solutions r USING(problem_id)
           LEFT JOIN economic_references e USING(problem_id) LEFT JOIN v_references v USING(problem_id)
           ORDER BY d.problem_id"""):
        name, load, step, encoding, penalty = json.loads(row.pop("spec"))
        family, split = group.get(name, (name, "excluded"))
        row.update(network=name, grid_family_id=family, split=split, load_factor=load,
                   step_mw=step, encoding=encoding, penalty_multiplier=penalty)
        row.update(json.loads(row.pop("features") or "{}"))
        items[row["problem_id"]] = row
    return items


def correlation_rows(db):
    for pid, raw in db.execute("SELECT problem_id,coverage FROM plans ORDER BY problem_id"):
        for a, row in json.loads(raw).get("correlations", {}).items():
            for b, rho in row.items():
                yield dict(problem_id=pid, first=a, second=b, spearman=rho)


def audit(db, folder, mode, seeds):
    problems = problems_table(db)
    columns = list(dict.fromkeys(k for row in problems.values() for k in row))
    save_csv(folder/"problems.csv", problems.values(), columns)
    query_csv(db, folder, "matched_pairs.csv", "SELECT * FROM matched_pairs ORDER BY problem_id,pair_id")
    query_csv(db, folder, "attempts.csv", "SELECT * FROM attempts ORDER BY graph_id,attempt")
    query_csv(db, folder, "excluded_allocations.csv", "SELECT * FROM skipped_allocations")
    study = next(dictionaries(db, "SELECT created,settings,provenance FROM study"))
    for key in ["settings", "provenance"]:
        study[key] = json.loads(study[key])
    study.update(mode=mode, requested_seeds=seeds, targets=TARGETS,
                 arms=[baseline(), *controls()], study_id=identity(study["created"], CFG))
    (folder/"study_settings.json").write_text(json.dumps(study, indent=2), encoding="utf8")
    spread, ledger = [], []
    for pid, raw in db.execute("SELECT problem_id,coverage FROM plans ORDER BY problem_id"):
        p, report = problems[pid], json.loads(raw)
        base = {k: p[k] for k in ("problem_id", "network", "split", "load_factor", "step_mw", "n_logical")}
        cohorts = report.get("cohorts", {})
        pairs = report.get("pairs", {})
        ledger.append(dict(**base, eligible=report["eligible"], selected=report["selected"],
                           factorial=report["factorial"], comparable=report["eligible"] >= 6,
                           random_count=cohorts.get("random", 0),
                           random_probability=report.get("random_probability"),
                           diverse=cohorts.get("diverse", 0), fill=cohorts.get("fill", 0),
                           **{k: pairs.get(k, 0) for k in ("fixed_chains", *TARGETS)}))
        for key, stats in report.get("spread", {}).items():
            spread.append(dict(problem_id=pid, feature=key, **stats,
                               **{"selected_"+k: v for k, v in report["selected_spread"][key].items()}))
    save_csv(folder/"pool_coverage.csv", ledger)
    save_csv(folder/"feature_spread.csv", spread)
    save_csv(folder/"correlations.csv", correlation_rows(db))
    selected = sum(r["selected"] for r in ledger)
    extra = sum(r["factorial"] for r in ledger)*len(controls())
    cycles = db.execute("SELECT count(*) FROM sampling_runs").fetchone()[0]
    short = sum(r["selected"] < CFG["layouts"] for r in ledger)
    lines = ["# DC-OPF embedding coverage", "",
             f"{len(problems)} designs, {len(ledger)} planned problems, {selected:,} baseline mappings.",
             f"{short} problems have fewer than {CFG['layouts']} selected mappings.",
             f"{sum(not r['comparable'] for r in ledger)} have fewer than six acceptable mappings.",
             "Keep those for diagnostics and exclude them from the primary comparison.",
             f"The planned full pools add up to {extra:,} nonbaseline configurations before skips.",
             f"At {seeds} seeds this is up to {(selected+extra)*seeds*CFG['reads']:,} reads.",
             f"Mode {mode}. The database contains {cycles:,} saved cycles.", "",
             "Selection uses deterministic programming and no sampled outcomes. Raw feature values",
             "are in embeddings.csv. Review rejected designs in problems.csv and search failures",
             "in attempts.csv. The linked split shares graphs with holdouts. Exclude it from training.",
             "Use the random cohort for natural variation and matched_pairs.csv for contrasts.",
             "A fill row is a random spare, never a matched comparison. Distinguishability and",
             "preservation use equal-MW exchanges. Missing exchanges or excessive chain lengths",
             "leave the corresponding features blank. Infinite precision disables DAC rounding.",
             "The both policy shifts a fraction of every splittable field and coupling to one",
             "site or contact. Concentrated shifts the entire amount with the same random choices.",
             "", "| Pair type | Target per problem | Pairs | Problems meeting target |",
             "| --- | ---: | ---: | ---: |"]
    for key in ["fixed_chains", *TARGETS]:
        target = CFG["fixed_pairs" if key == "fixed_chains" else "pairs_per_concept"]
        lines.append(f"| {key} | {target} | {sum(r[key] for r in ledger)} | "
                     f"{sum(r[key] >= target for r in ledger)} |")
    lines += ["", "See pool_coverage.csv for group sizes, feature_spread.csv for 10th and 90th",
              "percentiles, and correlations.csv for within-problem rank correlations.",
              "Cycle wins compare within one problem, policy and matched seed, including self.",
              "The random suffix uses random-cohort opponents only. The control suffix compares",
             "only factorial mappings, including their baseline. Missing comparison sets yield null.",
             "Reference gaps are conditional on feasibility. Candidate uncertainties use cycles.",
              "Sampling results are classical emulator observations. No physical QPU was used."]
    (folder/"coverage_report.md").write_text("\n".join(lines)+"\n", encoding="utf8")
    if mode == "plan":
        print(f"Audit saved. {len(ledger)} problems, {selected:,} selected, {short} short pools.", flush=True)
    return problems, study


# One pass over compact cycle summaries. Raw bit strings stay in SQLite.
LABELS = ("mean_energy tail_energy best_energy mean_broken multi_broken intact_rate "
          "feasible_rate good_rate best_feasible_eur_h n_feasible unique_feasible first_feasible "
          "first_best mean_cost median_cost tail_cost worst_cost n_optimal n_within_01pct "
          "n_within_1pct n_within_2pct n_within_5pct feasible_intact feasible_broken "
          "best_intact best_broken dispatch_break_mw slack_break_rate tie_rate cost_variance "
          "imbalance_abs_mw max_overload_mw gap_eur_h gap_pct continuous_gap_eur_h "
          "batch_feasible batch_optimal batch_01pct batch_1pct batch_2pct batch_5pct economic_win economic_win_random economic_win_control").split()
RUN_KEYS = "run_id seed_index seed sampler_seed n_reads sampling_seconds".split()
CHAIN_KEYS = ("problem_id embedding_id allocation_id position label kind asset weight_mw h length "
              "bonds diameter branches contacts strength field_l1 external_l1 peak_load rms_load "
              "min_bond site_contrast load_l2 cut_contrast cut_conflict n_reads break_rate tie_rate").split()


def cycle_panel(db, pid, seeds):
    sql = """SELECT a.allocation_id,a.rule,a.multiplier,a.precision_bits,k.cohort,k.controlled,
        s.run_id,s.seed_index,s.seed,s.sampler_seed,s.n_reads,s.sampling_seconds,
        s.mean_energy,s.tail_energy,s.best_energy,s.mean_broken,s.multi_broken,
        s.intact_rate,s.feasible_rate,s.good_rate,s.best_feasible_cost AS best_feasible_eur_h,
        e.*,s.best_feasible_cost-r.optimum AS gap_eur_h,
        100*(s.best_feasible_cost-r.optimum)/nullif(abs(r.optimum),0) AS gap_pct,
        s.best_feasible_cost-v.continuous_cost AS continuous_gap_eur_h
        FROM allocations a JOIN pool k USING(problem_id,embedding_id) JOIN sampling_runs s USING(allocation_id)
        JOIN cycle_economics e USING(run_id) JOIN reference_solutions r USING(problem_id)
        JOIN economic_references v USING(problem_id)
        WHERE a.problem_id=? AND s.seed_index<? ORDER BY a.allocation_id,s.seed_index"""
    panel = pd.DataFrame(dictionaries(db, sql, (pid, seeds)))
    if panel.empty:
        return panel
    for label in ["feasible", "optimal", "01pct", "1pct", "2pct", "5pct"]:
        count = "n_"+label if not label.endswith("pct") else "n_within_"+label
        panel["batch_"+label] = (panel[count] > 0).astype(int)
    keys = ["rule", "multiplier", "precision_bits", "seed_index"]
    groups = panel.groupby(keys)
    if (groups[["seed", "sampler_seed", "n_reads"]].nunique() > 1).any().any():
        raise RuntimeError("Comparison would mix unmatched batches")
    panel["order"] = -pd.to_numeric(panel.best_feasible_eur_h).round(8).fillna(np.inf)
    grouped = panel.groupby(keys)["order"]
    panel["pool_size"] = grouped.transform("size")
    panel["economic_win"] = (grouped.rank()-.5)/panel.pool_size
    # The natural cohort is sampled independently of scores. Restrict the
    # factorial benchmark to its own mappings, even in the baseline arm.
    scores = {k: np.full(len(panel), np.nan) for k in ("economic_win_random", "economic_win_control")}
    ordered = panel.order.to_numpy()
    natural = panel.cohort.to_numpy() == "random"
    factorial = panel.controlled.to_numpy() == 1
    for rows in panel.groupby(keys).indices.values():
        order = ordered[rows]
        for column, mask in (("economic_win_random", natural[rows]),
                             ("economic_win_control", factorial[rows])):
            if not mask.any():
                continue
            reference = np.sort(order[mask])
            wins = (np.searchsorted(reference, order, side="left")
                    + np.searchsorted(reference, order, side="right"))/(2*len(reference))
            if column == "economic_win_control":
                wins[~mask] = np.nan
            scores[column][rows] = wins
    return panel.assign(**scores)


def program_features(db, pid):
    values = defaultdict(dict)
    for aid, key, value in db.execute("""SELECT allocation_id,name,value FROM allocations
           JOIN calculated_features USING(allocation_id) WHERE problem_id=? AND position=-1""", (pid,)):
        values[aid][key] = value
    return values


def chain_export(db, aid, pid, eid, local):
    sql = """SELECT c.position,v.label,v.kind,v.asset,v.weight_mw,v.h,c.length,c.bonds,
           c.diameter,c.branches,c.contacts,f.strength,f.field_l1,f.external_l1,f.peak_load,
           f.rms_load,f.min_bond,sum(s.n_reads) AS n_reads,
           1.*sum(o.n_broken)/sum(s.n_reads) AS break_rate,1.*sum(o.n_tied)/sum(s.n_reads) AS tie_rate
           FROM sampling_runs s JOIN chain_outcomes o USING(run_id)
           JOIN chain_features f ON f.allocation_id=s.allocation_id AND f.position=o.position
           JOIN chains c ON c.embedding_id=? AND c.position=o.position
           JOIN logical_variables v ON v.problem_id=? AND v.position=o.position
           WHERE s.allocation_id=? GROUP BY c.position ORDER BY c.position"""
    for row in dictionaries(db, sql, (eid, pid, aid)):
        yield dict(row, problem_id=pid, embedding_id=eid, allocation_id=aid, **local[row["position"]])


def dictionary_row(table, key, routing_keys, program_keys):
    column = key.removesuffix("_se")
    if column in LABELS or column in ("break_rate", "tie_rate", "n_feasible_batches"):
        role = "outcome"
    elif column in ("optimum_eur_h", "continuous_cost_eur_h", "continuous_lower_bound_eur_h",
                    "precision_floor_pct", "reference_status"):
        role = "reference"
    elif column in RUN_KEYS or column.endswith(("_id", "_seed", "_hash", "_seconds")) or column in (
            "cohort", "network", "controlled", "variant", "method", "split", "source_method",
            "pool_size", "chain_set", "n_seeds", "total_reads", "complete", "status", "detail"):
        role = "metadata"
    elif column in program_keys or column in ("requested_strength", "binding", "min_bond", "strength"):
        role = "program"
    elif column in routing_keys or column in ("length", "bonds", "diameter", "branches", "contacts"):
        role = "routing"
    else:
        role = "context"
    unit = ("EUR/h" if column.endswith("_eur_h") or column in
            ("mean_cost", "median_cost", "tail_cost", "worst_cost", "best_intact", "best_broken")
            else "percent" if column.endswith("_pct") else "MW" if column in
            ("step_mw", "weight_mw", "capacity_mw", "demand_mw", "dispatch_break_mw",
             "max_overload_mw", "imbalance_abs_mw") else "seconds" if column.endswith("_seconds")
            else "fraction" if column.endswith("_rate") or column.startswith("batch_") or column in
            ("economic_win", "economic_win_random", "economic_win_control", "mean_broken", "multi_broken") else "")
    aggregate = ("standard error" if key.endswith("_se") else
                 "cycle mean" if table == "candidates" and column in LABELS else "raw")
    source = dict(routing="routing", program="physics / program_rows", outcome="collect_run / cycle_panel",
                  context="problem_features / study_settings", reference="prepare", metadata="study ledger")
    return dict(table=table, column=key, role=role, unit=unit, aggregation=aggregate,
                source=source[role], formula_version=1)


def export_report(db, folder, mode, seeds, *, planning=False):
    problems, study = audit(db, folder, mode, seeds)
    if planning and mode != "plan":
        print(f"Pre-sampling audit saved to {folder / 'coverage_report.md'}", flush=True)
    if planning and db.execute("SELECT 1 FROM sampling_runs LIMIT 1").fetchone():
        return
    global_keys = dict(study_id=study["study_id"], schema_version=1, feature_version=1,
                       hardware_id=study["provenance"]["emulator"]["programmer"]["hardware"]["graph_sha256"],
                       sampler_id=identity(study["provenance"]["emulator"]["sampler"]),
                       sampler="SAFreezeout", sweeps=CFG["sweeps"], freeze_s=CFG["freeze_s"],
                       schedule_id=identity(study["provenance"]["emulator"]["sampler"]),
                       correction_rule=study["provenance"]["emulator"]["programmer"]["group_correction"],
                       beta_final=study["provenance"]["emulator"]["sampler"]["beta_final"],
                       beta_hot_used=study["provenance"]["emulator"]["sampler"]["beta_hot_used"],
                       decoder="majority", repair=False, noise_model="none")
    context_keys = list(dict.fromkeys(k for p in problems.values() for k in p if k != "detail"))
    routing_keys, program_keys = set(), set()
    for raw, in db.execute("SELECT scores FROM pool"):
        fields = json.loads(raw)
        routing_keys.update(fields["routing"])
        program_keys.update(fields["baseline"])
    if not planning:
        program_keys.update(k for k, in db.execute("SELECT DISTINCT name FROM calculated_features"))
    program_keys.update("scale programmed_range ideal_range landscape_correlation relative_error erased min_bond".split())
    meta = "embedding_id source_method variant parent_id method layout_seed chain_set acceptable cohort controlled search_seconds".split()
    settings = ("allocation_id policy_id rule strength_multiplier precision_bits allocation_seed "
                "requested_strength binding program_hash pool_id pool_size").split()
    common = list(dict.fromkeys([*global_keys, *context_keys, *meta, *sorted(routing_keys)]))
    features = list(dict.fromkeys(common+settings+sorted(program_keys)))
    headers = dict(embeddings=common+["baseline_"+k for k in sorted(program_keys)],
                   cycles=features+RUN_KEYS+LABELS,
                   candidates=features+["n_seeds", "total_reads", "n_feasible_batches", "complete"]+
                              LABELS+[k+"_se" for k in LABELS], chains=CHAIN_KEYS)
    labels = [dictionary_row(table, k.removeprefix("baseline_"), routing_keys, program_keys)
              | {"column": k} for table, keys in headers.items() for k in keys]
    labels.extend(dictionary_row("problems", k, routing_keys, program_keys) for k in context_keys+["detail"])
    save_csv(folder/"feature_dictionary.csv", labels)
    # A plan-only rerun must never replace previous cycle or candidate exports with empty files.
    if planning:
        headers = {"embeddings": headers["embeddings"]}
    paths = {name: folder/(name+".tmp") for name in headers}
    files = {name: path.open("w", encoding="utf8", newline="") for name, path in paths.items()}
    try:
        writers = {name: csv.writer(f) for name, f in files.items()}
        for name, keys in headers.items():
            writers[name].writerow(keys)
        status = StatusLine()
        start = perf_counter()
        for index, (pid, problem) in enumerate(problems.items(), 1):
            if problem["status"] != "ready":
                continue
            base = dict(global_keys, **problem)
            maps = {}
            for item in dictionaries(db, """SELECT e.embedding_id,f.source_method,f.variant,
                    f.parent_id,e.method,e.layout_seed,f.chain_set,e.acceptable,k.cohort,k.controlled,
                    e.seconds AS search_seconds,k.scores,k.chain_scores,e.n_physical,e.longest,
                    e.mean_length,e.n_chained FROM embeddings e JOIN layout_families f USING(embedding_id)
                    LEFT JOIN pool k ON k.embedding_id=e.embedding_id AND k.problem_id=?
                    WHERE e.graph_id=? ORDER BY e.embedding_id""", (pid, problem["graph_id"])):
                raw = json.loads(item.pop("scores") or "{}")
                chain = item.pop("chain_scores")
                row = dict(base, **item)
                row.update(raw.get("routing", {}))
                programmed = raw.get("baseline", {})
                writers["embeddings"].writerow([row.get(k) for k in common]+
                                               [programmed.get(k) for k in sorted(program_keys)])
                if row["cohort"]:
                    maps[row["embedding_id"]] = row, programmed, json.loads(chain)
            if planning:
                continue
            panel = cycle_panel(db, pid, seeds)
            if panel.empty:
                continue
            timing = (perf_counter()-start)*(len(problems)-index)/index
            status.show(f"Exporting {index}/{len(problems)} problems  {time_left(timing)}")
            stored = program_features(db, pid)
            configs = {row["allocation_id"]: row for row in dictionaries(db, """
                SELECT a.embedding_id,a.allocation_id,a.rule,a.multiplier AS strength_multiplier,
                       a.precision_bits,a.allocation_seed,a.requested_strength,g.binding,
                       g.fingerprint AS program_hash,g.scale,g.ideal_range,g.programmed_range,
                       g.landscape_correlation,g.relative_error,g.erased,g.min_bond
                FROM allocations a JOIN programs g USING(allocation_id) WHERE a.problem_id=?""", (pid,))}
            panel[LABELS] = panel[LABELS].astype(float)
            by_arm = panel.groupby("allocation_id")[LABELS]
            means, errors = by_arm.mean(), by_arm.sem()
            for aid, group in panel.groupby("allocation_id"):
                arm = configs[aid]
                eid = arm["embedding_id"]
                layout, baseline_terms, chain = maps[eid]
                setting = (arm["rule"], arm["strength_multiplier"], arm["precision_bits"])
                arm["policy_id"] = identity(setting)
                arm["pool_id"] = identity(pid, setting, mode == "pilot")
                arm["pool_size"] = group.pool_size.iat[0]
                combined = dict(layout)
                if setting == ("ocean", 1., "12"):
                    combined.update(baseline_terms)
                combined.update(stored[aid])
                combined.update(arm)
                static = [combined.get(k) for k in features]
                for row in group[RUN_KEYS+LABELS].itertuples(index=False, name=None):
                    writers["cycles"].writerow(static+[None if isinstance(x, float) and math.isnan(x)
                                                       else x for x in row])
                summary = [len(group), group.n_reads.sum(), int(group.batch_feasible.sum()), len(group) == seeds]
                stats = np.r_[means.loc[aid].values, errors.loc[aid].values]
                writers["candidates"].writerow(static+summary+[x if np.isfinite(x) else None for x in stats])
                for row in chain_export(db, aid, pid, eid, chain):
                    writers["chains"].writerow([row.get(k) for k in CHAIN_KEYS])
        if not planning:
            status.show("Exports complete.", final=True)
    finally:
        for f in files.values():
            f.close()
    for name, file in paths.items():
        file.replace(folder/(name+".csv"))


def run(path, settings, *, mode, workers, sampling_seeds, pilot_networks, pilot_seeds, database_limit_gib):
    if mode not in ("pilot", "full", "plan"):
        raise ValueError("Choose pilot, full or plan")
    for x in (workers, sampling_seeds, pilot_seeds, settings["reads"], settings["layouts"],
              settings["layout_trials"], settings["sweeps"], settings["block_seeds"]):
        if type(x) is not int or x < 1:
            raise ValueError("Use positive integer budgets")
    if not 0 < settings["shift_share"] < 1 or not 0 < settings["match_caliper"] <= 1:
        raise ValueError("Check redistribution fraction and matching caliper")
    if not 1 <= settings["max_logical"] <= 50 or not 1 <= settings["enumerate_limit"] <= 12:
        raise ValueError("Maximum supported sizes are 50 logical spins and 12 sites for enumeration")
    if not 0 < settings["shortcut_count"] < settings["probe_count"] or settings["probe_count"] % 2:
        raise ValueError("Use an even probe count larger than the shortcut count")
    counts = ("controls", "random_count", "diverse_count", "fixed_pairs", "pairs_per_concept",
              "permutations", "matched_parents", "matched_variants", "extra_length")
    if min(settings[k] for k in counts) < 0 or settings["qubit_ratio"] < 1:
        raise ValueError("Check quotas and resource limits")
    if database_limit_gib <= 0 or settings["demand_quantum"] <= 0 or settings["economic_tolerance"] <= 0:
        raise ValueError("Use positive database size, demand rounding and reference tolerance")
    methods = settings["methods"]
    if not methods or set(methods) - {"clique", "minorminer", "layout", "mm_from_clique"}:
        raise ValueError("Invalid classical embedding method")
    if "mm_from_clique" in methods and methods[0] != "clique":
        raise ValueError("Place clique first when using mm_from_clique")
    if (set(settings["splits"]) - {"ocean", "both", "concentrated"}
            or "ocean" not in settings["splits"] or 1. not in settings["strengths"]
            or any(x <= 0 for x in settings["strengths"])
            or settings["bits"] != 12 or 12 not in settings["precision_bits"]
            or any(x not in (12, 16, "infinite") for x in settings["precision_bits"])):
        raise ValueError("Keep the 12-bit uniform 1x baseline in the factorial design")
    for key in ("networks", "loads", "formulations", "strengths", "splits", "methods", "precision_bits"):
        if not settings[key] or len(set(settings[key])) != len(settings[key]):
            raise ValueError(f"Empty or duplicated setting in {key}")

    initialize(settings)
    start = perf_counter()
    path = Path(path).resolve()
    print(f"Checking saved work in {path}...", flush=True)
    db = open_database(path, settings)
    try:
        page_size = db.execute("PRAGMA page_size").fetchone()[0]
        max_pages = int(database_limit_gib * 2**30 / page_size)
        if db.execute("PRAGMA page_count").fetchone()[0] >= max_pages:
            raise RuntimeError("Database reached database_limit_gib. Free space and raise the limit to resume.")
        db.execute(f"PRAGMA max_page_count={max_pages}")
        specs = [(name, load, *form) for name, load, form in
                 product(settings["networks"], settings["loads"], settings["formulations"])]
        pilot = [s for s in specs if s[0] in pilot_networks and s[0] not in settings["holdout"]
                 and s[1] == 1. and s[2:] == tuple(settings["formulations"][0])]
        if mode == "pilot":
            if not pilot:
                raise ValueError("Pilot requires a development grid at nominal load")
            specs = pilot
        few = min(pilot_seeds, sampling_seeds)
        seeds = few if mode == "pilot" else sampling_seeds

        def estimate(jobs):
            return remaining_time(db, specs, mode, seeds, workers, jobs)

        with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn"),
                                 initializer=initialize, initargs=(settings,)) as pool:
            phase(db, pool, workers, "Formulation", remaining_problems(db, specs),
                  prepare, save_problem, estimate, total=len(specs))
            problems = active_problems(db, specs)
            graphs = {}
            for spec, expected, gid, _ in problems:
                graphs.setdefault(gid, (spec, expected, gid))
            known = {gid for gid, in db.execute("SELECT graph_id FROM searches")}
            jobs = [job for gid, job in graphs.items() if gid not in known]
            phase(db, pool, workers, "Embedding", jobs, generate_layouts,
                  save_layouts, estimate, total=len(graphs))
            del jobs
            phase(db, pool, workers, "Selection", plan_jobs(db, problems), plan_problem,
                  save_plan, estimate, total=len(problems))
            export_report(db, path.parent, mode, seeds, planning=True)
            if mode != "plan":
                if shutil.disk_usage(path.parent).free < 5*2**30:
                    raise RuntimeError("Under 5 GiB free. Recover space and resume this study.")
                pilot_problems = [p for p in problems if p[0] in pilot]
                if pilot_problems:
                    jobs, total = sample_jobs(db, pilot_problems, few, True)
                    phase(db, pool, workers, "Pilot", jobs, sample, save_samples,
                          estimate, total=total, final_sampling=mode == "pilot")
                if mode == "full":
                    jobs, total = sample_jobs(db, problems, seeds, False)
                    phase(db, pool, workers, "Sampling", jobs, sample, save_samples,
                          estimate, total=total, final_sampling=True)
                if sample_jobs(db, problems, seeds, mode == "pilot")[0]:
                    raise RuntimeError("Some requested seed blocks were not committed")
        db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        if mode != "plan":
            export_report(db, path.parent, mode, seeds)
    finally:
        db.close()
    print(f"Finished in {duration(perf_counter()-start)}.", flush=True)


if __name__ == "__main__":
    database = HERE / "out" / "embedding_dataset" / "dataset.sqlite"
    mode = "full"         # plan = audit only, pilot = small run, full = audit, pilot and all cycles
    workers = 8
    sampling_seeds = 30   # Increase to extend an existing study
    database_limit_gib = 100
    pilot_networks = ("case5", "valley7", "case30", "north32")
    pilot_seeds = 2
    # Edit the immutable design here before starting. The default trial budget
    # creates up to 805 proposals per graph, including reassignment controls.
    settings = dict(
        seed=314159, max_logical=50,
        networks=("case3_low_gen", "case3_high_gen", "case4_low_gen", "case4_high_gen",
                  "two_areas5", "mesh6", "case5", "case9", "case30", *GRIDS),
        holdout=HOLDOUT, loads=(.90, 1., 1.10), demand_quantum=10.,
        formulations=((10, "radix", 1.1), (5, "radix", 1.1)),
        reference_seconds=60., economic_tolerance=.001,
        methods=("clique", "minorminer", "layout", "mm_from_clique"),
        layout_trials=180, permutations=48, matched_parents=12, matched_variants=6,
        timeout=5., qubit_limit=5000, qubit_ratio=1.25, extra_length=1,
        layouts=160, random_count=48, diverse_count=16, fixed_pairs=16,
        pairs_per_concept=8, match_caliper=.35, controls=8,
        probe_count=16, shortcut_count=4, enumerate_limit=12,
        strengths=(.5, 1., 2.), precision_bits=(12, 16, "infinite"), bits=12,
        splits=("ocean", "both", "concentrated"), shift_share=.25,
        zephyr_m=12, block_seeds=5, reads=100, sweeps=1000, freeze_s=.6,
    )
    run(database, settings, mode=mode, workers=workers, sampling_seeds=sampling_seeds,
        pilot_networks=pilot_networks, pilot_seeds=pilot_seeds, database_limit_gib=database_limit_gib)
