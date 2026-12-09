"""demonstration: what range-aware embedding does to the DC-OPF problems of this project, end to end.

For every instance (pandapower case x formulation x encoding x MW precision) the file
  1. formulates the QUBO with QuboFormulator and records its size, density and coefficient range,
  2. gets the reference numbers: the classical DC-OPF cost (pandapower) and a logical simulated-annealing run on the
     QUBO itself (no embedding, no analog effects): the lowest FEASIBLE energy and the cheapest feasible dispatch it
     finds are the references of every quality metric below,
  3. builds the embeddings: the one the emulator would pick (the "standard" embedding) and ours
     (RangeAwareEmbedder, methods x qubit slacks, the standard embedding joins the pool so ours is never worse),
  4. runs the EmulatedQPU for every ARM x sampler x DAC bits x seed, where an arm is an embedding plus a programming rule:
         standard        emulator default: its embedding, dwave embed_bqm (even split), uniform-torque chain strength
         std_even        the same embedding, even split, chain strength J_F = f * psi    (isolates the chain-strength rule)
         std_level       the same embedding, level split, J_F = f * psi                  (isolates the splitting)
         <kind>_level    our embedding, level split, J_F = f * psi                       (the whole method)
         *_bound@a       level split, chain-aware placement and one a-priori strength PER CHAIN, alpha * (the bond the chain
                         needs, from the placed pieces alone), kept between psi and kappa * psi; alpha in PROFILES["alphas"]
     The emulator is not edited: for the range-aware arms the name embed_bqm inside s5_emulators is swapped for
     range_aware_embedding.embed_bqm during the call, and the chain strength is passed in explicitly,
  5. decodes the four stages of the SAME samples (raw, physical descent, logical descent, both) back to dispatches and
     records feasibility, how many reads are "good" (feasible and within a tolerance of the reference cost), how close
     the energies are to the reference energy, chain breaks, descent flips and the emulator's mapping diagnostics.
     No single number is trusted: the lowest energy can belong to an infeasible state, and many unique states can mean
     the sampler is only wandering, so every row keeps feasibility, cost and energy side by side.

Everything is appended to files while it runs (JSON lines, so a crash loses at most one instance, and a finished
instance is skipped when you start again). The report is built from those files, so `report` can be run at any time:
    out/<profile>/instances.jsonl  one record per instance (QUBO size, range, references)
    out/<profile>/embeddings.jsonl one record per instance and embedding kind (chains, metrics, stage log, validity)
    out/<profile>/rows.jsonl       one record per emulator run (the mapping diagnostics are kept whole)
    out/<profile>/rows.csv         the same without the nested parts, for the EDA
    out/<profile>/report.txt       the printed tables

THE BENCH (execute_bench / bench_report, switched by run_bench / report_bench in run_checks) answers one question: where does our method win or lose, and why? It changes one thing at a
time and keeps everything else fixed:
  * the embeddings are FROZEN: the ones the main run saved (embeddings.jsonl) are reused; missing ones are built once and saved,
    so every later run compares the same embeddings,
  * three regimes decide the chain strength, because the chain strength sets the scale the problem is programmed at
        native      J_F = f * psi, the earlier arms (what each embedding does by itself)
        scale       every chain at the device maximum and the scale set to a multiple of the STANDARD's own scale, so all arms
                    sit at the same resolution (x1), plus a control at a third of it (a deliberately coarser model)
        stab        iso-stability: one strength per chain = exact need at the reference state / tau, so every chain has the
                    same safety margin 1/tau; the chain range then sets the scale, and the arm that keeps the largest scale at
                    that stability has the better resolution. tau in PROFILES["bench_taus"]
  * a ladder of rungs adds one imperfection at a time to the SAME programmed model
        L1  chains forced intact, ideal coefficients            (what the landscape could give if chains never broke)
        L2  chains forced intact, DAC-quantised pieces          (resolution only)
        L3  chains free to break, ideal coefficients, no noise  (stability only)
        L4  chains free, DAC                                    (stability and resolution)
        L5  the full emulator (DAC and control noise), with the descents
    the largest loss between rungs names the cause of each arm's result: chains, resolution, noise, or dynamics,
  * the reference states (the logical optimum, the next best feasible states, the lowest infeasible ones) are tracked one by
    one: their programmed energy, whether their chains are stable, and the share of reads that land exactly on them.
Everything of the bench goes to bench_*.jsonl and bench_report.txt in the same folder.

Usage: edit the calls at the bottom of this file (run_checks) and run  python demonstration.py
Every part is a True / False argument of run_checks; its docstring lists them.
"""
from __future__ import annotations

import copy
import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import dimod
import numpy as np
import pandas as pd
from dwave.embedding.chain_strength import uniform_torque_compensation
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]                                   # the folder that contains solvers/
for p in (str(ROOT), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

try:
    import pandapower as pp
    import pandapower.networks as pn
    from solvers.qubo_formulator import QuboFormulator
    from solvers.simulated_quantum_annealing import s5_emulators as s5
    from solvers.simulated_quantum_annealing.s1_hardware import Hardware, Schedule
    from solvers.simulated_quantum_annealing.s1b_embedding import find_embeddings, select_best
    from solvers.simulated_quantum_annealing.s2_mapping import IsingArrays, energies as ising_energies, quantise, scale_to_hardware
except ImportError as exc:                               # a different folder layout is the usual reason
    raise ImportError(f"{exc}\ndemonstration.py expects solvers/qubo_formulator.py and solvers/simulated_quantum_annealing/"
                      f"s1..s5 under {ROOT}; adjust the imports at the top if your layout differs") from exc

try:
    from .range_aware_embedding import RangeAwareEmbedder, embed_bqm as range_aware_embed_bqm
except ImportError:                                      # run as a script
    from range_aware_embedding import RangeAwareEmbedder, embed_bqm as range_aware_embed_bqm

# ================================================================================================= settings
PROFILES = {
    "quick": {
        "cases": ("case5",), "formulations": ("dc_ptdf",), "encodings": ("radix",), "mw_precisions": (10.0,),
        "samplers": ("sa",), "dac_bits": (5,), "f_values": (1.0,), "seeds": 2,
        "num_reads": 200, "num_sweeps": 1000, "reads_per_programming": 100,
        "methods": ("pipeline",), "slacks": (3,), "embed_time": 15.0, "embed_seeds": 1, "embed_workers": 1,
        "n_pool": 6, "clique_variants": 1, "region": 800,
        "std_methods": ("clique", "minorminer"), "std_seeds": (0, 1, 2), "std_timeout": 60.0,
        "relative_chain_multiplier": 1.0, "ice_sigma_h": 0.01, "ice_sigma_j": 0.01,
        "sa_reads": 200, "sa_sweeps": 5000, "max_logical": 400, "zephyr_m": 12, "zephyr_t": 4,
        "good_tol_pct": 2.0, "alphas": (0.5, 1.0), "diag_alphas": (0.25, 0.35, 0.5, 0.7, 1.0), "diag_f_values": (1.0, 1.5, 2.0),
        "diag_topk": 40, "diag_random": 60, "diag_temp_mults": (0.25, 1.0, 4.0), "diag_sweeps": (1000, 8000),
        "diag_logical_mults": (0.25, 0.5, 1.0, 2.0, 4.0), "diag_seeds": 2,
        "bench_f": 2.0, "bench_taus": (0.7, 0.3), "bench_scale_mults": (1.0,), "bench_control_mults": (0.33,), "bench_floor": 1.0,
        "bench_rungs": ("L1", "L2", "L3", "L4", "L5"), "bench_metric": "good10_pct", "bench_drop_pts": 3.0, "bench_cards": 5,
    },
    "full": {
        "cases": ("case5", "case9", "case14"), "formulations": ("dc_ptdf",), "encodings": ("radix", "bounded"),
        "mw_precisions": (10.0, 5.0),
        "samplers": ("sa",), "dac_bits": (5,), "f_values": (1.0, 2.0), "seeds": 3,
        "num_reads": 500, "num_sweeps": 5000, "reads_per_programming": 100,
        "methods": ("stage1", "pipeline"), "slacks": (3, 8), "embed_time": 90.0, "embed_seeds": 3, "embed_workers": 3,
        "n_pool": 10, "clique_variants": 1, "region": 800,
        "std_methods": ("clique", "minorminer"), "std_seeds": (0, 1, 2), "std_timeout": 120.0,
        "relative_chain_multiplier": 1.0, "ice_sigma_h": 0.01, "ice_sigma_j": 0.01,
        "sa_reads": 500, "sa_sweeps": 20000, "max_logical": 400, "zephyr_m": 12, "zephyr_t": 4,
        "good_tol_pct": 2.0, "alphas": (0.35, 0.5, 0.7, 1.0), "diag_alphas": (0.25, 0.35, 0.5, 0.7, 1.0),
        "diag_f_values": (1.0, 1.5, 2.0, 3.0),
        "diag_topk": 60, "diag_random": 100, "diag_temp_mults": (0.125, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0),
        "diag_sweeps": (1000, 5000, 20000), "diag_logical_mults": (0.125, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0), "diag_seeds": 3,
        "bench_f": 2.0, "bench_taus": (0.7, 0.3), "bench_scale_mults": (1.0,), "bench_control_mults": (0.33,), "bench_floor": 1.0,
        "bench_rungs": ("L1", "L2", "L3", "L4", "L5"), "bench_metric": "good10_pct", "bench_drop_pts": 3.0, "bench_cards": 5,
    },
}
STAGES = ("raw", "physical", "logical", "both")


def make_profile(full: bool, overrides: dict) -> tuple:
    """(name, settings): the quick or the full profile, with any key replaced by the value given in run_checks."""
    name = "full" if full else "quick"
    prof = dict(PROFILES[name])
    unknown = sorted(set(overrides) - set(prof))
    if unknown:
        raise ValueError(f"unknown profile keys {unknown}; keys: {sorted(prof)}")
    prof.update(overrides)
    return name, prof


SETTING_HELP = {
    # the instances
    "cases": "pandapower test networks to run (case5, case9, case14)",
    "formulations": "QUBO formulation of the OPF (dc_ptdf)",
    "encodings": "how a generator output is encoded in binary variables: radix or bounded",
    "mw_precisions": "MW per least significant bit of the encoding: 10 = coarse, fewer variables; 5 = finer, more variables",
    # the emulator
    "samplers": "emulator sampler(s): sa (simulated annealing). The bench and the diagnostics use the first one",
    "dac_bits": "DAC bits of the control hardware. The main run loops over all of them; the BENCH AND THE DIAGNOSTICS USE THE FIRST ONE ONLY",
    "f_values": "main run: native chain strength = f * psi for the range-aware arms (the bench uses bench_f instead)",
    "seeds": "emulator seeds per arm (paired: every arm gets the same seeds)",
    "num_reads": "reads per run",
    "num_sweeps": "sweeps of the emulator's annealing sampler",
    "reads_per_programming": "reads between two reprogrammings of the (noisy) control values",
    "ice_sigma_h": "control-noise sigma on the fields, relative to the range (0.01 = 1 %)",
    "ice_sigma_j": "control-noise sigma on the couplers, relative to the range",
    "relative_chain_multiplier": "chain strength rule of the STANDARD arm (uniform torque compensation x this factor)",
    # our embeddings
    "methods": "range-aware embedding methods: stage1 (first stage only) and/or pipeline (all stages)",
    "slacks": "extra qubits our embedding may use over the standard one (3: three more qubits, 8: eight more)",
    "embed_time": "seconds the embedding search may run per embedding (time-limited, hence not reproducible: freeze embeddings with the bench)",
    "embed_seeds": "random seeds of the embedding search",
    "embed_workers": "parallel workers of the embedding search",
    "n_pool": "size of the candidate pool of the embedding search",
    "clique_variants": "number of clique-based starting embeddings the search starts from",
    "region": "size of the hardware region (in qubits) the search works in",
    # the standard embedding and the reference
    "std_methods": "standard embedding methods; the best of them is 'standard'",
    "std_seeds": "seeds of the standard embedding search",
    "std_timeout": "seconds allowed for the standard embedding search",
    "sa_reads": "reads of the classical SA that gives the reference cost and reference states",
    "sa_sweeps": "sweeps of that classical SA",
    "max_logical": "instances with more logical variables than this are skipped",
    "zephyr_m": "Zephyr grid size m of the emulated hardware",
    "zephyr_t": "Zephyr tile parameter t of the emulated hardware",
    "good_tol_pct": "the cost tolerance of the 'good' read (2 = within 2 % of the cheapest feasible SA cost); good5 / good10 / good20 are always reported too",
    # the earlier diagnostics
    "alphas": "main run: factors on the a-priori chain need for the 'bound' arms (the bench ignores them)",
    "diag_alphas": "diagnostics: factors on the a-priori chain need",
    "diag_f_values": "diagnostics: chain strength factors f to sweep",
    "diag_topk": "diagnostics: number of best feasible states tested",
    "diag_random": "diagnostics: number of random states tested",
    "diag_temp_mults": "diagnostics: multiples of the emulator's temperature to sample at",
    "diag_sweeps": "diagnostics: sweep counts to sample at",
    "diag_logical_mults": "diagnostics: scale multiples of the logical-only test",
    "diag_seeds": "diagnostics: seeds of the sampling tests",
    # the bench
    "bench_f": "bench: chain strength factor f of the native arms (2 = the chain at the device maximum)",
    "bench_taus": "bench: iso-stability targets tau; every chain gets a strength = its need / tau (0.7: 30 % spare, 0.3: three times the need). One arm set per tau",
    "bench_scale_mults": "bench: scale regime; arms programmed at this multiple of the standard's scale with every chain at the device maximum",
    "bench_control_mults": "bench: the control, the standard at this (smaller) multiple of its own scale; it must lose through resolution",
    "bench_floor": "bench: the smallest iso-stability strength, as a multiple of psi",
    "bench_rungs": "bench: the ladder rungs to run, from L1 (chains intact, ideal) to L5 (full emulator); the verdicts need all five",
    "bench_metric": "bench: the success metric of the report (good10_pct, good_pct, good5_pct, good20_pct, feasible_pct or opt_pct)",
    "bench_drop_pts": "bench: the smallest loss between rungs (percentage points) that a verdict names as the cause",
    "bench_cards": "bench: how many of the next-best feasible states get a state card",
}


def show_settings(full: bool, overrides: dict) -> None:
    """Prints every setting that can be passed to run_checks as a keyword: its value in this run (* = set by you), the value
    in the other profile, and what it does."""
    name, prof = make_profile(full, overrides)
    other_name = "quick" if full else "full"
    print(f"settings of the {name} profile  (* = overridden by you; in brackets the {other_name} profile's value)")
    for key in PROFILES[name]:
        print(f" {'*' if key in overrides else ' '} {key:<26} = {prof[key]!r:<36} [{PROFILES[other_name][key]!r}]")
        print(f"       {SETTING_HELP.get(key, '')}")


# ================================================================================================== helpers
def _default(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (set, frozenset)):
        return list(o)
    return repr(o)


def safe(x):
    """JSON-safe copy: numpy types become numbers, keys become strings, unknown objects become their repr."""
    return json.loads(json.dumps(x, default=_default))


def append_jsonl(path: Path, record: dict) -> None:
    with open(path, "a") as fh:
        fh.write(json.dumps(record, default=_default) + "\n")


def read_jsonl(path: Path) -> list:
    if not path.exists():
        return []
    with open(path) as fh:
        return [json.loads(line) for line in fh if line.strip()]


def pct_gap(cost, ref):
    return None if cost is None or ref is None or ref == 0 else 100.0 * (cost - ref) / abs(ref)


# ========================================================================================== instances
@dataclass
class Instance:
    key: str
    case: str
    formulation: str
    encoding: str
    mw_precision: float
    net: object
    formulator: object
    bqm: object                      # BINARY, zero couplings removed (the embedders only know nonzero couplings)
    complexity: dict
    n_zero_removed: int
    ref_cost: float | None           # classical DC-OPF cost (pandapower)
    e_ref: float                     # lowest FEASIBLE energy found by logical simulated annealing
    c_ref: float                     # cheapest feasible cost found by logical simulated annealing
    record: dict


def _decode(form, net, sample: dict, cache: dict) -> tuple:
    """(cost, is_feasible) of one binary sample, decoded once per distinct state."""
    key = tuple(sorted((str(k), int(v)) for k, v in sample.items()))
    row = cache.get(key)
    if row is None:
        _, _, _, cost, feas = form._decode_solution(dict(sample), net)
        row = cache[key] = (float(cost), bool(feas["is_feasible"]))
    return row


def _weighted_pct(mask: np.ndarray, w: np.ndarray) -> float:
    return 100.0 * float(w[mask].sum()) / float(w.sum())


def _weighted_quantile(x: np.ndarray, w: np.ndarray, q: float) -> float:
    order = np.argsort(x)
    cum = np.cumsum(w[order])
    return float(x[order][min(np.searchsorted(cum, q * cum[-1]), len(x) - 1)])


def decode_quality(form, net, ss, ref_cost=None, c_ref=None, e_ref=None, tol_pct: float = 2.0) -> dict:
    """Quality of a sampleset, with several metrics that must be read TOGETHER (each one alone can mislead).

    feasible_pct     reads that decode to a feasible dispatch
    good_pct         reads that are feasible AND cost at most c_ref * (1 + tol_pct/100)   <- the metric that matters
    within1/5_pct    reads whose ENERGY is within 1 % / 5 % (of |e_ref|) above the reference energy; can include infeasible reads
    med_excess_pct   typical read: occurrence-weighted median of 100 (E - e_ref) / |e_ref|   (a sampler that wanders has a large one)
    p10/p90_excess_pct   the same at the 10th and 90th percentile of the reads (spread of the distribution)
    min_excess_pct   the best read, same units (negative: it beat the reference energy)
    good2/5/10/20_pct   the "good" rate at cost tolerances of 2, 5, 10 and 20 % (the success curve)
    opt_pct          reads that are feasible and cost no more than the reference (the tolerance-free hit rate)
    lying_pct        reads whose energy is BELOW the lowest feasible reference but that are infeasible: the landscape
                     (or the chain resolution) rewards infeasible states; better_pct: the feasible ones among them
    feasible_pct_intact / _broken   (raw stage only) feasible rate within reads with all chains intact / some chain broken
    min_energy_infeasible   lowest energy among infeasible reads; if it is below the lowest feasible energy the landscape
                     rewards infeasible states, and a low 'min_energy' would be an untruth
    n_unique, n_unique_good, tts99   distinct states, distinct good states, reads needed to see a good one with 99 % confidence
    intact_pct, good_pct_intact, good_pct_broken   (raw stage only) reads without chain breaks, and the good rate within
                     the reads whose chains were all intact / not all intact
    gap_pct          cheapest feasible read vs the classical DC-OPF cost; gap_vs_sa_pct vs the logical SA reference"""
    cache = {}
    fields = ["sample", "energy", "num_occurrences"]
    has_cb = "chain_break_fraction" in ss.record.dtype.names
    if has_cb:
        fields.append("chain_break_fraction")

    keys, occ, en, cost, ok, intact = [], [], [], [], [], []
    for d in ss.data(fields, sorted_by="energy"):
        c, f = _decode(form, net, d.sample, cache)
        keys.append(tuple(sorted((str(k), int(v)) for k, v in d.sample.items())))
        occ.append(int(d.num_occurrences))
        en.append(float(d.energy))
        cost.append(c)
        ok.append(f)
        intact.append(float(d.chain_break_fraction) == 0.0 if has_cb else True)
    occ, en, cost, ok, intact = (np.array(x) for x in (occ, en, cost, ok, intact))
    out = {"n_reads": int(occ.sum()), "n_unique": len(cache), "feasible_pct": _weighted_pct(ok, occ),
           "min_energy": float(en.min()), "mean_energy": float((occ * en).sum() / occ.sum()),
           "min_energy_infeasible": float(en[~ok].min()) if (~ok).any() else None,
           "cost_min_feasible": float(cost[ok].min()) if ok.any() else None}
    out["gap_pct"] = pct_gap(out["cost_min_feasible"], ref_cost)
    out["gap_vs_sa_pct"] = pct_gap(out["cost_min_feasible"], c_ref)
    if e_ref is not None:
        scale = max(abs(e_ref), 1e-9)
        excess = 100.0 * (en - e_ref) / scale
        out["within1_pct"] = _weighted_pct(excess <= 1.0, occ)
        out["within5_pct"] = _weighted_pct(excess <= 5.0, occ)
        out["med_excess_pct"] = _weighted_quantile(excess, occ, 0.5)
        out["p10_excess_pct"] = _weighted_quantile(excess, occ, 0.1)
        out["p90_excess_pct"] = _weighted_quantile(excess, occ, 0.9)
        out["min_excess_pct"] = float(excess.min())
        below = excess < -1e-9
        out["lying_pct"] = _weighted_pct(below & ~ok, occ)
        out["better_pct"] = _weighted_pct(below & ok, occ)
    if c_ref is not None:
        good = ok & (cost <= c_ref + tol_pct / 100.0 * abs(c_ref))
        p = float(occ[good].sum()) / float(occ.sum())
        out["good_pct"] = 100.0 * p
        for t in (2, 5, 10, 20):
            out[f"good{t}_pct"] = _weighted_pct(ok & (cost <= c_ref + t / 100.0 * abs(c_ref)), occ)
        out["opt_pct"] = _weighted_pct(ok & (cost <= c_ref + 1e-9 * max(1.0, abs(c_ref))), occ)
        out["n_unique_good"] = len({k for k, g in zip(keys, good) if g})
        out["tts99"] = None if p <= 0 else (1.0 if p >= 1 else float(np.log(0.01) / np.log(1.0 - p)))
        if has_cb:
            out["intact_pct"] = _weighted_pct(intact, occ)
            out["feasible_pct_intact"] = _weighted_pct(ok & intact, occ) * occ.sum() / occ[intact].sum() if intact.any() else None
            out["feasible_pct_broken"] = _weighted_pct(ok & ~intact, occ) * occ.sum() / occ[~intact].sum() if (~intact).any() else None
            out["good_pct_intact"] = _weighted_pct(good & intact, occ) * occ.sum() / occ[intact].sum() if intact.any() else None
            out["good_pct_broken"] = _weighted_pct(good & ~intact, occ) * occ.sum() / occ[~intact].sum() if (~intact).any() else None
    return out


def scan_reference(form, net, ss) -> dict:
    """The references of a logical sampleset: lowest feasible energy, cheapest feasible cost, lowest infeasible energy."""
    cache, e_feas, c_feas, e_inf = {}, None, None, None
    for d in ss.data(["sample", "energy"], sorted_by="energy"):
        cost, ok = _decode(form, net, d.sample, cache)
        e = float(d.energy)
        if ok:
            e_feas = e if e_feas is None else e_feas
            c_feas = cost if c_feas is None or cost < c_feas else c_feas
        elif e_inf is None:
            e_inf = e
    return {"e_feasible": e_feas, "cost_feasible": c_feas, "e_infeasible": e_inf}


def reference_cost(net):
    try:
        tmp = copy.deepcopy(net)
        pp.rundcopp(tmp)
        return float(tmp.res_cost)
    except Exception:
        return None


def build_instance(case, formulation, encoding, mw_precision, prof) -> Instance:
    key = f"{case}|{formulation}|{encoding}|p{mw_precision:g}"
    t0 = time.time()
    net = getattr(pn, case)()
    form = QuboFormulator(formulation=formulation, encoding=encoding, mw_precision=mw_precision)
    bqm, complexity = form._formulate_qubo(net)
    form_s = time.time() - t0

    zero = [(u, v) for (u, v), b in bqm.quadratic.items() if b == 0.0]
    bqm.remove_interactions_from(zero)
    if len(bqm.variables) > prof["max_logical"]:
        raise RuntimeError(f"{len(bqm.variables)} logical variables > max_logical {prof['max_logical']}")

    # reference 1: the classical optimum.  reference 2: the logical QUBO solved by plain simulated annealing.
    # Reference 2 defines the energy and cost every sampled read is compared with, so it uses FEASIBLE states only.
    ref = reference_cost(net)
    from dwave.samplers import SimulatedAnnealingSampler
    t1 = time.time()
    ss = SimulatedAnnealingSampler().sample(bqm, num_reads=prof["sa_reads"], num_sweeps=prof["sa_sweeps"], seed=42)
    scan = scan_reference(form, net, ss)
    if scan["e_feasible"] is None:
        raise RuntimeError("the logical simulated-annealing reference found no feasible state; raise sa_reads / sa_sweeps")
    e_ref, c_ref = scan["e_feasible"], scan["cost_feasible"]
    q = decode_quality(form, net, ss, ref, c_ref, e_ref, prof["good_tol_pct"])
    sa = {"sa_best_energy": e_ref, "sa_best_cost": c_ref, "sa_feasible_pct": q["feasible_pct"], "sa_good_pct": q["good_pct"],
          "sa_within5_pct": q["within5_pct"], "sa_gap_pct": pct_gap(c_ref, ref), "sa_min_energy_infeasible": scan["e_infeasible"],
          "sa_infeasible_lower": bool(scan["e_infeasible"] is not None and scan["e_infeasible"] < e_ref),
          "sa_seconds": time.time() - t1}

    cx = {k: v for k, v in complexity.items() if k != "variables"}
    qd, hl = cx["quantum_domain_qubo"], cx["hardware_limits"]
    record = {"key": key, "case": case, "formulation": formulation, "encoding": encoding, "mw_precision": mw_precision,
              "n_logical": len(bqm.variables), "n_interactions": bqm.num_interactions, "n_zero_removed": len(zero),
              "density_percent": qd["density_percent"], "ising_max": hl.get("ising_max"), "ising_min": hl.get("ising_min"),
              "ising_dynamic_range": hl.get("ising_dynamic_range"), "ising_at_risk_percent": hl.get("ising_at_risk_percent"),
              "qubo_max": hl["max_coefficient_magnitude"], "qubo_min": hl["min_coefficient_magnitude"],
              "ref_cost": ref, "formulation_seconds": form_s, "complexity": safe(cx), **sa}
    return Instance(key, case, formulation, encoding, mw_precision, net, form, bqm, cx, len(zero), ref, e_ref, c_ref, safe(record))


# ========================================================================================== embeddings
@dataclass
class Context:
    hw: object
    schedule: object
    embedder: object
    ratios: object
    builders: dict = field(default_factory=dict)       # {Arm.variant: f(spin bqm, embedding, adjacency, strength) -> embedded spin bqm}


def make_context(prof: dict) -> Context:
    hw = Hardware.ideal_zephyr(m=prof["zephyr_m"], t=prof["zephyr_t"])
    embedder = RangeAwareEmbedder(hw)
    print(f"hardware: {hw.summary()}; ratios rho={embedder.ratios.rho:g}, kappa={embedder.ratios.kappa:g}")
    return Context(hw, Schedule.from_csv(None, strict=True), embedder, embedder.ratios)


def intact_chains_ok(inst: Instance, embedding: dict, embedded, n_states: int = 3) -> bool:
    """With every chain intact, the embedded model must have exactly the logical energy."""
    spin = inst.bqm.change_vartype(dimod.SPIN, inplace=False)
    rng = np.random.default_rng(0)
    for _ in range(n_states):
        s = {v: int(rng.choice([-1, 1])) for v in spin.variables}
        sample = {q: s[v] for v, ch in embedding.items() for q in ch}
        want, got = spin.energy(s), embedded.energy(sample)
        if abs(want - got) > 1e-6 * max(1.0, abs(want)):
            return False
    return True


def build_embeddings(inst: Instance, ctx: Context, prof: dict) -> dict:
    """{kind: record}. 'standard' is what the emulator's own pipeline would pick; the others are ours (they get the
    standard embedding in their pool). Each record also holds the programming of its embedding for every (split, f)."""
    kinds = {}

    # the emulator's own choice
    t0 = time.time()
    embs = find_embeddings(inst.bqm, ctx.hw, methods=prof["std_methods"], seeds=prof["std_seeds"],
                           timeout=prof["std_timeout"], verbose=False)
    if not embs:
        raise RuntimeError("the standard embedders found no embedding")
    label, std = select_best(embs, key=("physical", "max_chain"))
    std = {v: tuple(ch) for v, ch in std.items()}
    score = ctx.embedder.score(inst.bqm, std)
    kinds["standard"] = {"embedding": std, "static": score, "seconds": time.time() - t0, "method": f"emulator:{label}",
                         "slack": None, "q_ref": None, "budget": None, "stage_log": [], "result": None,
                         "baseline_psi_star": score["psi_star"]}

    # ours
    for method in prof["methods"]:
        for slack in prof["slacks"]:
            name = f"{method}_s{slack}"
            t1 = time.time()
            res = ctx.embedder.embed(inst.bqm, method=method, slack=slack, given=[std], time_limit=prof["embed_time"],
                                     seeds=prof["embed_seeds"], workers=prof["embed_workers"], n_pool=prof["n_pool"],
                                     clique_variants=prof["clique_variants"], region=prof["region"])
            kinds[name] = {"embedding": {v: tuple(ch) for v, ch in res.embedding.items()}, "static": res.evaluate(),
                           "seconds": time.time() - t1, "method": method, "slack": slack, "q_ref": res.q_ref,
                           "budget": res.q_budget, "stage_log": safe(res.stage_log), "result": res,
                           "baseline_psi_star": res.baseline["psi_star"], "footprint": safe(res.footprint())}

    # programming of every embedding, for the splits and chain strengths the arms use; also a validity check of each
    for k in kinds.values():
        k["valid"] = _valid(inst, ctx, k["embedding"])
        k["programs"] = _programs(inst, ctx, prof, k["embedding"])
    return kinds


def _programs(inst: Instance, ctx: Context, prof: dict, embedding: dict) -> dict:
    """{arm.key: the programmed model's numbers} of one embedding: J_F = f * psi for the splits and f of the arms, and the
    a-priori per-chain strengths (level split, chain-aware placement) for every alpha."""
    programs = {}
    for split in ("even", "level"):
        for f in prof["f_values"]:
            emb_bqm, info = ctx.embedder.program(inst.bqm, embedding, split=split, f=f)
            programs[(split, f)] = {"psi": info["psi"], "psi_star": info["psi_star"], "chain_strength": info["chain_strength"],
                                    "max_load": info["max_load"], "intact_ok": intact_chains_ok(inst, embedding, emb_bqm)}
    for alpha in prof["alphas"]:
        emb_bqm, info = ctx.embedder.program(inst.bqm, embedding, split="level", chain_rule="a_priori", alpha=alpha, placement="chain_aware")
        strengths = np.array(list(info["chain_strengths"].values()))
        programs[("level", "bound", alpha)] = {
            "psi": info["psi"], "psi_star": info["psi_star"], "chain_strength": info["chain_strength"], "max_load": info["max_load"],
            "chain_strengths": info["chain_strengths"], "strength_min": float(strengths.min()), "strength_mean": float(strengths.mean()),
            "n_need_above_range": info["n_chains_need_above_range"], "intact_ok": intact_chains_ok(inst, embedding, emb_bqm)}
    return programs


def kinds_from_files(inst: Instance, ctx: Context, prof: dict, out: Path) -> dict:
    """The embeddings the main run saved for this instance (so the diagnostics study exactly those); the embeddings are
    rebuilt only if the file has none."""
    saved = [r for r in read_jsonl(out / "embeddings.jsonl") if r["instance"] == inst.key]
    if not saved:
        print("      no saved embeddings for this instance: building them again")
        return build_embeddings(inst, ctx, prof)
    labels = {str(v): v for v in inst.bqm.variables}
    kinds = {}
    for r in saved:
        emb = {labels[v]: tuple(ch) for v, ch in r["chains"].items()}
        kinds[r["kind"]] = {"embedding": emb, "static": ctx.embedder.score(inst.bqm, emb), "seconds": r["seconds"],
                            "method": r["method"], "slack": r["slack"], "baseline_psi_star": r["baseline_psi_star"],
                            "valid": _valid(inst, ctx, emb), "programs": _programs(inst, ctx, prof, emb)}
    return kinds


def _valid(inst, ctx, embedding) -> bool:
    try:
        from_result = ctx.embedder.score(inst.bqm, embedding)        # raises EmbeddingError if the embedding is invalid
        return from_result["psi_star"] > 0
    except Exception:
        return False


def embedding_record(inst: Instance, name: str, k: dict) -> dict:
    s = k["static"]
    return {"instance": inst.key, "kind": name, "method": k["method"], "slack": k["slack"], "q_ref": k["q_ref"],
            "budget": k["budget"], "seconds": k["seconds"], "valid": bool(k["valid"]),
            "n_qubits": s["n_qubits"], "mean_chain": s["mean_chain_length"], "max_chain": s["max_chain_length"],
            "psi_star": s["psi_star"], "baseline_psi_star": k["baseline_psi_star"],
            "D_norm_even": s["D_norm_even"], "D_norm_capped": s["D_norm_capped"], "D_raw_even": s["D_raw_even"],
            "cut_small_capped": s.get("cut_small_capped"), "cut_small_even": s.get("cut_small_even"),
            "stage_log": k["stage_log"], "footprint": k.get("footprint"),
            "programs": {"|".join(f"{x:g}" if isinstance(x, float) else str(x) for x in key):
                         {n: v for n, v in rec.items() if n != "chain_strengths"} for key, rec in k["programs"].items()},
            "chains": {str(v): list(ch) for v, ch in k["embedding"].items()}}


# ================================================================================================== arms
@dataclass(frozen=True)
class Arm:
    name: str
    kind: str
    split: str | None                  # None: the emulator's own dwave embed_bqm
    f: float | None                    # chain strength J_F = f * psi (rule "psi")
    rule: str = "psi"                  # "psi": one strength f * psi for all chains; "bound": a-priori strength per chain;
                                       # "scale": every chain at the device maximum, scale = mult * the standard's scale;
                                       # "oracle": per chain, exact need at the reference state / tau (the bench's iso-stability)
    alpha: float | None = None         # rule "bound": the factor on the a-priori need
    tau: float | None = None           # rule "oracle": the target needed fraction (0.7: every chain has a margin of 1 / 0.7)
    mult: float | None = None          # rule "scale": the scale as a multiple of the standard arm's own scale
    variant: str = ""                  # not "": the pieces come from ctx.builders[variant] (r6_resplit's re-splitting), not from the level split

    @property
    def key(self) -> tuple:
        """Key of this arm's programming in a kind's 'programs' dict."""
        if self.rule == "psi":
            return (self.split, self.f)
        if self.rule == "bound":
            return (self.split, "bound", self.alpha)
        key = (self.split, self.rule, self.tau if self.rule == "oracle" else self.mult)
        return key + (self.variant,) if self.variant else key

    @property
    def placement(self) -> str:
        return "load" if self.rule in ("psi", "scale") else "chain_aware"

    @property
    def regime(self) -> str:
        return {"psi": "native", "bound": "native", "scale": "scale", "oracle": "stab"}[self.rule]


def make_arms(kinds: dict, prof: dict) -> list:
    arms = [Arm("standard", "standard", None, None)]
    for f in prof["f_values"]:
        arms += [Arm(f"std_even@f{f:g}", "standard", "even", f), Arm(f"std_level@f{f:g}", "standard", "level", f)]
    for kind in kinds:
        if kind != "standard":
            arms += [Arm(f"{kind}_level@f{f:g}", kind, "level", f) for f in prof["f_values"]]
    for kind in kinds:
        label = "std_level" if kind == "standard" else kind
        arms += [Arm(f"{label}_bound@a{a:g}", kind, "level", None, "bound", a) for a in prof["alphas"]]
    return arms


class swapped_embed_bqm:
    """Context manager: inside it the emulator's embed_bqm is the range-aware builder (level or even split, the given
    placement). The chain strength it receives is the one the arm computed: one number or one per chain."""

    def __init__(self, module, ratios, split, placement="load"):
        self.module, self.ratios, self.split, self.placement = module, ratios, split, placement
        self.calls = 0                                             # how often the emulator really called the swapped function

    def __enter__(self):
        self.original = self.module.embed_bqm
        ratios, split, placement, owner = self.ratios, self.split, self.placement, self

        def patched(logical_bqm, embedding, target_adjacency, chain_strength=None, **kwargs):
            owner.calls += 1
            if not isinstance(chain_strength, (int, float, dict)):
                raise TypeError("the range-aware arms pass an explicit chain strength (a number, or a dict per chain)")
            strength = dict(chain_strength) if isinstance(chain_strength, dict) else float(chain_strength)
            return range_aware_embed_bqm(logical_bqm, embedding, target_adjacency, strength, ratios=ratios, split=split,
                                         placement=placement)

        self.module.embed_bqm = patched
        return self

    def __exit__(self, *exc):
        self.module.embed_bqm = self.original


class swapped_embed_function:
    """Context manager: inside it the emulator's embed_bqm is builder(spin bqm, embedding, adjacency, chain strength), a function
    of the arm's own (the pieces come from ctx.builders[arm.variant]). The strength is a number or {variable: strength}."""

    def __init__(self, module, builder):
        self.module, self.builder = module, builder
        self.calls = 0                                             # how often the emulator really called the swapped function

    def __enter__(self):
        self.original = self.module.embed_bqm
        builder, owner = self.builder, self

        def patched(logical_bqm, embedding, target_adjacency, chain_strength=None, **kwargs):
            owner.calls += 1
            strength = dict(chain_strength) if isinstance(chain_strength, dict) else float(chain_strength)
            return builder(logical_bqm, embedding, target_adjacency, strength)

        self.module.embed_bqm = patched
        return self

    def __exit__(self, *exc):
        self.module.embed_bqm = self.original


STAGE_METRICS = ("n_unique", "feasible_pct", "good_pct", "good2_pct", "good5_pct", "good10_pct", "good20_pct", "within1_pct",
                 "within5_pct", "med_excess_pct", "p10_excess_pct", "p90_excess_pct", "min_excess_pct", "lying_pct", "better_pct",
                 "feasible_pct_intact", "feasible_pct_broken", "min_energy", "min_energy_infeasible", "mean_energy", "cost_min_feasible", "gap_pct", "gap_vs_sa_pct",
                 "n_unique_good", "tts99", "intact_pct", "good_pct_intact", "good_pct_broken", "opt_pct")


def run_one(ctx: Context, inst: Instance, kinds: dict, arm: Arm, sampler: str, dac: int | None, seed: int, prof: dict,
            temperature_mk: float | None = None, num_sweeps: int | None = None, ice_scale: float = 1.0, descent: bool = True,
            states: "StateSet | None" = None) -> tuple:
    """One emulator run. Returns (flat row, nested extras). Paired design: the emulator seed is the same for every arm.
    temperature_mk / num_sweeps override the emulator's sampler temperature and sweep count (used by the diagnostics).
    dac None: no quantisation. ice_scale multiplies the control-noise sigmas (0: no noise). descent False: only the raw
    stage is computed (no descents, much cheaper). states: also record the share of reads that land exactly on the
    reference states of this StateSet (the bench)."""
    kind = kinds[arm.kind]
    sk = {"num_sweeps": prof["num_sweeps"] if num_sweeps is None else int(num_sweeps)}
    if sampler == "sqa":
        sk["trotter_slices"] = 32
    qpu = s5.EmulatedQPU(hardware=ctx.hw, sampler=sampler, sampler_kwargs=sk, dac_bits=dac, ice_sigma_h=prof["ice_sigma_h"] * ice_scale,
                         ice_sigma_j=prof["ice_sigma_j"] * ice_scale, use_extended_j=True, seed=seed, schedule=ctx.schedule,
                         temperature_mk=temperature_mk)
    call = dict(logical_bqm=inst.bqm, embedding=kind["embedding"], num_reads=prof["num_reads"],
                reads_per_programming=prof["reads_per_programming"], chain_break_method="majority", postprocess=None,
                keep_stages=descent, include_provenance=False)

    prog = None
    t0 = time.time()
    if arm.split is None:
        call.update(chain_strength=None, relative_chain_multiplier=prof["relative_chain_multiplier"])
        result = qpu.sample(**call)
    else:
        prog = kind["programs"][arm.key]
        per_chain = arm.rule in ("bound", "oracle")                     # one strength per chain; the others use one number
        call.update(chain_strength=dict(prog["chain_strengths"]) if per_chain else float(prog["chain_strength"]))
        patch = swapped_embed_function(s5, ctx.builders[arm.variant]) if arm.variant else swapped_embed_bqm(s5, ctx.ratios, arm.split, arm.placement)
        with patch:
            result = qpu.sample(**call)
        if patch.calls == 0:                                       # the emulator did not use what we gave it: nothing below would mean anything
            raise RuntimeError(f"arm {arm.name}: the emulator never called the swapped embed_bqm, so the arm's embedding was not used")
    run_s = time.time() - t0
    info = result.info
    m = info["mapping"]
    s = kind["static"]
    cs_lo, cs_hi = info["chain_strength_range"]

    row = {"instance": inst.key, "case": inst.case, "formulation": inst.formulation, "encoding": inst.encoding,
           "mw_precision": inst.mw_precision, "n_logical": len(inst.bqm.variables), "sampler": sampler, "dac_bits": dac,
           "seed": seed, "arm": arm.name, "kind": arm.kind, "split": arm.split or "dwave", "f": arm.f, "rule": arm.rule,
           "alpha": arm.alpha, "kappa": ctx.ratios.kappa,
           "emb_n_qubits": s["n_qubits"], "emb_mean_chain": s["mean_chain_length"], "emb_max_chain": s["max_chain_length"],
           "emb_psi_star": s["psi_star"], "emb_D_norm_even": s["D_norm_even"], "emb_D_norm_capped": s["D_norm_capped"],
           "emb_cut_small": s.get("cut_small_capped"), "emb_seconds": kind["seconds"],
           "emb_gain": kind["baseline_psi_star"] / s["psi_star"] if s["psi_star"] else None,
           "prog_psi": prog["psi"] if prog else None, "prog_chain_strength": prog["chain_strength"] if prog else None,
           "prog_max_load": prog["max_load"] if prog else None,
           "scale_factor": float(result.scale_factor), "map_binding": m.get("binding_constraint"),
           "map_step_h": m.get("step_h"), "map_step_j": m.get("step_j"), "map_J_zeroed_pct": m.get("problem_J_zeroed_pct"),
           "map_dyn_range": m.get("dynamic_range_programmed"), "cs_min": cs_lo, "cs_max": cs_hi,
           "break_raw_mean": info["chain_breaks"]["raw_mean"], "break_raw_reads_pct": info["chain_breaks"]["raw_reads_with_a_break_pct"],
           "temp_mk": info["temperature_used_mk"], "sweeps": sk["num_sweeps"], "run_seconds": run_s}
    for st, run_info in info["postprocess_runs"].items():          # flips of each descent: does the descent do any work?
        row[f"flips_{st}"] = run_info.get("flips")
    stages = {st: result.stages[st] for st in STAGES} if descent else {"raw": result.raw_sampleset}
    for st, ss in stages.items():
        q = decode_quality(inst.formulator, inst.net, ss, inst.ref_cost, inst.c_ref, inst.e_ref, prof["good_tol_pct"])
        for k in STAGE_METRICS:
            row[f"{st}_{k}"] = q.get(k)
        if states is not None:
            row.update(hits_on_states(ss, states, st))
    row["n_reads"] = prof["num_reads"]
    return row, {"mapping": safe(m)}


# ================================================================================================ the run
def run(profile: str, prof: dict, out: Path, resume: bool) -> None:
    out.mkdir(parents=True, exist_ok=True)
    files = {n: out / f"{n}.jsonl" for n in ("instances", "embeddings", "rows", "done")}
    if not resume:
        for f in files.values():
            f.unlink(missing_ok=True)
    (out / "config.json").write_text(json.dumps({"profile": profile, **safe(prof)}, indent=1))

    done = {r["key"] for r in read_jsonl(files["done"])}
    ctx = make_context(prof)

    grid = [(c, f, e, p) for c in prof["cases"] for f in prof["formulations"] for e in prof["encodings"] for p in prof["mw_precisions"]]
    for n, (case, formulation, encoding, prec) in enumerate(grid, 1):
        key = f"{case}|{formulation}|{encoding}|p{prec:g}"
        if key in done:
            print(f"[{n}/{len(grid)}] {key}: already done, skipped")
            continue
        t_inst = time.time()
        try:
            inst = build_instance(case, formulation, encoding, prec, prof)
            print(f"[{n}/{len(grid)}] {key}: {inst.record['n_logical']} logical variables, density {inst.record['density_percent']}%, "
                  f"Ising range {inst.record['ising_dynamic_range']}, reference cost {inst.ref_cost}")
            append_jsonl(files["instances"], inst.record)

            kinds = build_embeddings(inst, ctx, prof)
            for name, k in kinds.items():
                append_jsonl(files["embeddings"], embedding_record(inst, name, k))
                s = k["static"]
                print(f"      {name:<14} {s['n_qubits']:>4} qubits, mean chain {s['mean_chain_length']:.2f}, psi* {s['psi_star']:.5g}, "
                      f"D_norm(capped) {s['D_norm_capped']:.4g}  [{k['seconds']:.0f} s]")

            arms = make_arms(kinds, prof)
            total = len(arms) * len(prof["samplers"]) * len(prof["dac_bits"]) * prof["seeds"]
            count = 0
            for sampler in prof["samplers"]:
                for dac in prof["dac_bits"]:
                    for seed in range(prof["seeds"]):
                        for arm in arms:
                            row, extra = run_one(ctx, inst, kinds, arm, sampler, dac, seed, prof)
                            append_jsonl(files["rows"], {**row, **extra})
                            count += 1
                        print(f"      {sampler} dac={dac} seed={seed}: {count}/{total} runs")
            append_jsonl(files["done"], {"key": key, "seconds": time.time() - t_inst, "n_runs": count})
        except Exception as exc:                                         # keep going: the failure is part of the data
            print(f"[{n}/{len(grid)}] {key}: FAILED  {type(exc).__name__}: {exc}")
            append_jsonl(files["instances"], {"key": key, "case": case, "formulation": formulation, "encoding": encoding,
                                              "mw_precision": prec, "error": f"{type(exc).__name__}: {exc}"})
            append_jsonl(files["done"], {"key": key, "error": f"{type(exc).__name__}: {exc}"})


# =============================================================================================== reporting
class Report:
    def __init__(self, path: Path):
        self.lines, self.path = [], path

    def say(self, text: str = "") -> None:
        print(text)
        self.lines.append(text)

    def table(self, df: pd.DataFrame, title: str, float_format="{:.4g}".format) -> None:
        self.say(f"\n{title}")
        self.say(df.to_string(index=False, float_format=float_format) if len(df) else "  (no data)")

    def save(self) -> None:
        self.path.write_text("\n".join(self.lines))


def paired(df: pd.DataFrame, metric: str, higher_better: bool, base: str = "standard") -> pd.DataFrame:
    """For every arm: over the cells (instance, sampler, dac), in how many is the seed-mean better / equal / worse than the baseline."""
    if metric not in df or df[metric].isna().all():
        return pd.DataFrame()
    cells = df.groupby(["instance", "sampler", "dac_bits", "arm"])[metric].mean().unstack("arm")
    if base not in cells:
        return pd.DataFrame()
    out = []
    for arm in cells.columns:
        if arm == base:
            continue
        d = (cells[arm] - cells[base]).dropna()
        if d.empty:
            continue
        eps = 1e-9
        better = int(((d > eps) if higher_better else (d < -eps)).sum())
        worse = int(((d < -eps) if higher_better else (d > eps)).sum())
        out.append({"arm": arm, "cells": len(d), "better": better, "equal": len(d) - better - worse, "worse": worse,
                    "median_change": float(d.median()), "mean_change": float(d.mean())})
    return pd.DataFrame(out)


def report(out: Path, prof: dict) -> bool:
    rep = Report(out / "report.txt")
    inst = pd.DataFrame(read_jsonl(out / "instances.jsonl"))
    emb = read_jsonl(out / "embeddings.jsonl")
    rows = pd.DataFrame([{k: v for k, v in r.items() if k != "mapping"} for r in read_jsonl(out / "rows.jsonl")])
    if rows.empty:
        rep.say("no results yet")
        return False
    rows.to_csv(out / "rows.csv", index=False)

    ok_inst = inst[inst["error"].isna()] if "error" in inst else inst
    failed = inst[inst["error"].notna()] if "error" in inst else pd.DataFrame()
    rep.say(f"=== demonstration report: {len(ok_inst)} instances, {len(rows)} emulator runs ===")
    if len(failed):
        rep.table(failed[["key", "error"]], "Instances that failed (kept as data):")

    # 1. the problems
    cols = ["key", "n_logical", "n_interactions", "density_percent", "ising_dynamic_range", "ising_at_risk_percent", "ref_cost",
            "sa_best_cost", "sa_gap_pct", "sa_feasible_pct", "sa_good_pct", "sa_within5_pct", "sa_infeasible_lower"]
    rep.table(ok_inst[[c for c in cols if c in ok_inst]], "1. The QUBO instances (SA = plain simulated annealing on the logical QUBO: the reference "
                                                         "for 'good' and for the energy excess; sa_infeasible_lower = an infeasible state has lower energy than the best feasible one)")

    # 2. the embeddings, static
    E = pd.DataFrame([{k: v for k, v in e.items() if k not in ("chains", "stage_log", "footprint", "programs")} for e in emb])
    if len(E):
        base = E[E["kind"] == "standard"].set_index("instance")["psi_star"]
        E["gain_vs_standard"] = E.apply(lambda r: base.get(r["instance"], np.nan) / r["psi_star"], axis=1)
        rep.table(E[["instance", "kind", "n_qubits", "mean_chain", "max_chain", "psi_star", "gain_vs_standard", "D_norm_even",
                     "D_norm_capped", "cut_small_capped", "seconds"]], "2. Embeddings: size, largest programmed coefficient psi* (smaller is better), dynamic range")

    # 3. the emulator, mean over seeds
    keys = ["instance", "sampler", "dac_bits", "arm"]
    # the RAW stage (chain-resolved reads, no descent) is the main comparison; the descents are a secondary table
    agg = rows.groupby(keys, sort=False).agg(
        scale=("scale_factor", "mean"), Jzero=("map_J_zeroed_pct", "mean"), brk=("break_raw_mean", "mean"),
        feas=("raw_feasible_pct", "mean"), good2=("raw_good2_pct", "mean"), good10=("raw_good10_pct", "mean"),
        good20=("raw_good20_pct", "mean"), lying=("raw_lying_pct", "mean"), exc_p10=("raw_p10_excess_pct", "mean"),
        exc_med=("raw_med_excess_pct", "mean"), exc_p90=("raw_p90_excess_pct", "mean"), exc_min=("raw_min_excess_pct", "mean"),
        gap_sa=("raw_gap_vs_sa_pct", "mean"), runs=("seed", "count")).reset_index()
    rep.table(agg, "3a. RAW reads (after chain resolution, before any descent), mean over seeds. scale = problem-to-device factor, "
                   "Jzero = % of couplings rounded to zero, brk = chain break fraction. In % of reads: feas = feasible, goodN = feasible and "
                   "within N % of the SA reference cost, lying = energy below the best feasible reference but infeasible. exc_* = energy above "
                   "the reference energy in % of |reference| (10th / median / 90th percentile of the reads, and the best read); "
                   "gap_sa = cost of the best feasible read, % over the SA reference")
    split = rows.groupby(keys, sort=False).agg(
        intact=("raw_intact_pct", "mean"), feas_intact=("raw_feasible_pct_intact", "mean"), feas_broken=("raw_feasible_pct_broken", "mean"),
        good10_intact=("raw_good10_pct", "mean"), unique=("raw_n_unique", "mean"), unique_good=("raw_n_unique_good", "mean"),
        better=("raw_better_pct", "mean")).reset_index()
    rep.table(split, "3b. RAW reads, by chain state: intact = % of reads with no broken chain, feasible rate within the intact / the broken reads, "
                     "unique = distinct states, unique_good = distinct good states (many unique states can just mean a wandering sampler), "
                     "better = % of reads feasible AND below the reference energy")
    desc = rows.groupby(keys, sort=False).agg(
        phys_flips=("flips_physical", "mean"), log_flips=("flips_logical", "mean"), both_flips=("flips_both", "mean"),
        both_feas=("both_feasible_pct", "mean"), both_good10=("both_good10_pct", "mean"), both_gap_sa=("both_gap_vs_sa_pct", "mean"),
        phys_feas=("physical_feasible_pct", "mean"), logical_feas=("logical_feasible_pct", "mean")).reset_index()
    rep.table(desc, "3c. After the descents (secondary): flips = mean flips the descent did, feasible rates of the physical / logical / both stages, "
                    "good10 and the best feasible cost gap after both")

    # 4. paired comparison against the emulator's default
    rep.say("\n4. Paired comparison against the 'standard' arm (cells = instance x sampler x DAC bits; change = arm minus standard); RAW reads first")
    for metric, hb, label in (("raw_feasible_pct", True, "RAW feasible reads (higher is better)"),
                              ("raw_good10_pct", True, "RAW good reads, 10 % cost tolerance (higher is better)"),
                              ("raw_good2_pct", True, "RAW good reads, 2 % cost tolerance (higher is better)"),
                              ("raw_lying_pct", False, "RAW lying reads: infeasible with energy below the reference (lower is better)"),
                              ("raw_med_excess_pct", False, "RAW median energy excess (lower is better)"),
                              ("raw_min_excess_pct", False, "RAW best-read energy excess (lower is better)"),
                              ("raw_gap_vs_sa_pct", False, "RAW cost gap to the SA reference of the best feasible read (lower is better)"),
                              ("break_raw_mean", False, "chain break fraction (lower is better)"),
                              ("scale_factor", True, "scale factor (higher means the programmed range is used better)"),
                              ("both_good10_pct", True, "after both descents: good reads, 10 % tolerance (higher is better)"),
                              ("both_gap_vs_sa_pct", False, "after both descents: cost gap to the SA reference (lower is better)")):
        rep.table(paired(rows, metric, hb), f"   {label}")

    # 5. checks on the data
    rep.say("\n5. Checks on the collected data")
    results = []

    def check(name, cond, detail=""):
        results.append(bool(cond))
        rep.say(f"[{'PASS' if cond else 'FAIL'}] {name}" + (f"   ({detail})" if detail else ""))

    check("every embedding (standard and ours) is a valid embedding of its problem", all(e["valid"] for e in emb))
    progs = [(e["instance"], e["kind"], k, v) for e in emb for k, v in e["programs"].items()]
    check("with intact chains every programmed model has exactly the logical energy", all(v["intact_ok"] for _, _, _, v in progs),
          f"{len(progs)} programmed models")
    mine = [e for e in emb if e["kind"] != "standard" and e["stage_log"]]
    check("each of our embeddings is no worse than the pool embedding it started from",
          all(e["psi_star"] <= e["stage_log"][0]["psi_star"] * (1 + 1e-9) for e in mine), f"{len(mine)} embeddings")
    ra = rows[rows["split"].isin(["level", "even"])]
    uni = ra[ra["rule"] == "psi"]
    check("range-aware arms with one strength: the chain strength used by the emulator is f * psi of the programmed model",
          bool(np.allclose(uni["cs_min"], uni["cs_max"]) and np.allclose(uni["cs_min"], uni["f"] * uni["prog_psi"], rtol=1e-9)),
          f"{len(uni)} runs")
    bound = ra[ra["rule"] == "bound"]
    if len(bound):
        check("a-priori arms: every chain strength lies between psi and kappa * psi (cs_min >= psi, cs_max <= kappa * psi)",
              bool((bound["cs_min"] >= bound["prog_psi"] * (1 - 1e-9)).all() and (bound["cs_max"] <= bound["kappa"] * bound["prog_psi"] * (1 + 1e-9)).all()),
              f"{len(bound)} runs")
    check("the programmed psi of every embedding equals psi* computed by the evaluator",
          bool(np.allclose(ra["prog_psi"], ra["emb_psi_star"], rtol=1e-9)))
    for st in ("raw", "both"):
        pct = [f"{st}_{m}" for m in ("feasible_pct", "good_pct", "within1_pct", "within5_pct")]
        check(f"percentages are percentages ({st}): they lie in [0, 100]", bool(all(rows[c].dropna().between(0, 100).all() for c in pct)))
        chain = [f"{st}_good{t}_pct" for t in (2, 5, 10, 20)] + [f"{st}_feasible_pct"]
        check(f"nesting ({st}): good2 <= good5 <= good10 <= good20 <= feasible, and within1 <= within5",
              bool(all((rows[a] <= rows[b] + 1e-9).all() for a, b in zip(chain[:-1], chain[1:]))
                   and (rows[f"{st}_within1_pct"] <= rows[f"{st}_within5_pct"] + 1e-9).all()))
        check(f"lying and better percentages are percentages ({st})",
              bool(rows[f"{st}_lying_pct"].dropna().between(0, 100).all() and rows[f"{st}_better_pct"].dropna().between(0, 100).all()))
    per_inst = rows.groupby("instance").size()
    expect = None
    if len(per_inst):
        arms_per = rows.groupby("instance")["arm"].nunique()
        expect = (arms_per * len(prof["samplers"]) * len(prof["dac_bits"]) * prof["seeds"]).reindex(per_inst.index)
        check("every instance has all its runs (arms x samplers x DAC bits x seeds)", bool((per_inst == expect).all()),
              f"{int((per_inst != expect).sum())} incomplete")

    # soft targets: the questions of the study
    if len(E):
        pip = E[E["kind"].str.startswith("pipeline")]
        check("TARGET our pipeline embeddings have a smaller psi* than the standard embedding in every instance",
              bool((pip["gain_vs_standard"] > 1 + 1e-9).all()) if len(pip) else False,
              f"min gain {pip['gain_vs_standard'].min():.3f}" if len(pip) else "no pipeline embeddings")
    # the finished method is the a-priori arm (chain-aware placement, per-chain strengths); the other arms are ablations
    for metric, label in (("raw_good10_pct", "RAW good reads, 10 % tolerance"), ("both_good10_pct", "good reads after both descents, 10 % tolerance")):
        d = paired(rows, metric, True)
        if len(d):
            ours = d[d["arm"].str.startswith("pipeline") & d["arm"].str.contains("_bound@")]
            check(f"TARGET our a-priori pipeline arms are better than the standard arm in more cells than they are worse ({label})",
                  bool((ours["better"] > ours["worse"]).all()) if len(ours) else False,
                  f"{len(ours)} arms, better/worse " + ", ".join(f"{r.arm}: {r.better}/{r.worse}" for r in ours.itertuples()))
    rep.say(f"\n{sum(results)} of {len(results)} checks passed")
    rep.save()
    return all(r for r in results)


# ========================================================================================= diagnostics
# Why can a BETTER programmed model sample WORSE?  Three suspects; each test below removes the other two.
#   A  stability   the programmed minimum is not stable: the chains are too weak for the pull on them, so the best state
#                  of the programmed model has broken chains            -> chain_stability   (no sampler)
#   B  fidelity    the programmed landscape ranks states differently from the logical one (quantisation, coarse values)
#                                                                        -> fidelity          (no sampler)
#   C  dynamics    the landscape is faithful and stable, but the sampler cannot find its minimum: a larger scale factor is a
#                  colder sampler in problem units (beta_prob = beta_eff * scale), and a colder anneal freezes earlier
#                                                                        -> temperature, sweeps, logical_scale
# fidelity and stability evaluate the programmed model exactly as the emulator builds it (same embed, scale, quantise
# steps; the control noise is left out), on a set of logical states that includes the lowest-energy INFEASIBLE ones.
@dataclass
class ProgrammedModel:
    arm: Arm
    variables: list              # logical variables = column order of the logical states
    own: np.ndarray              # for every physical qubit (order of ideal.labels): index of its logical variable
    ideal: object                # embedded model, problem units
    programmed: object           # after scale_to_hardware and quantise, device units
    factor: float                # problem -> device scale factor (the emulator's scale_factor)
    is_chain: np.ndarray         # per coupler: does it join two qubits of the same chain
    chain_limit: float           # largest chain coupling the device accepts (device units)


def _ownership(ideal, embedding: dict, variables: list) -> tuple:
    """(own, is_chain): for every physical qubit (order of ideal.labels) the index of its logical variable, and per coupler
    whether it joins two qubits of the same chain."""
    var_index = {v: i for i, v in enumerate(variables)}
    qubit_owner = {q: v for v, chain in embedding.items() for q in chain}
    own = np.array([var_index[qubit_owner[q]] for q in ideal.labels])
    return own, own[ideal.rows] == own[ideal.cols]


def programmed_model(ctx: Context, inst: Instance, kinds: dict, arm: Arm, dac: int, prof: dict, f: float | None = None,
                     alpha: float | None = None, placement: str | None = None) -> ProgrammedModel:
    """Steps 1 and 2 of EmulatedQPU.sample (embed, scale, quantise), without sampling and without control noise.
    f: chain strength factor J_F = f * psi, alpha: a-priori per-chain strengths with this alpha, placement: "load" or
    "chain_aware"; each replaces the arm's own setting (used by the sweeps)."""
    emb = kinds[arm.kind]["embedding"]
    spin = inst.bqm.change_vartype(dimod.SPIN, inplace=False)
    if arm.split is None:                                          # the emulator's own chain strength rule
        raw = float(uniform_torque_compensation(spin, embedding=emb, prefactor=1.414))
        cap = s5.EmulatedQPU._local_chain_cap(spin, emb, prof["relative_chain_multiplier"])
        strength = {v: min(raw, c) for v, c in cap.items()}
        embedded = s5.embed_bqm(spin, emb, ctx.hw.graph, chain_strength=strength)
    else:
        placement = arm.placement if placement is None else placement
        if alpha is not None or arm.rule == "bound":
            info = ctx.embedder.program(inst.bqm, emb, split=arm.split, chain_rule="a_priori", placement=placement,
                                        alpha=arm.alpha if alpha is None else alpha)[1]
            strength = dict(info["chain_strengths"])
        elif f is not None:
            strength = float(ctx.embedder.program(inst.bqm, emb, split=arm.split, f=f, placement=placement)[1]["chain_strength"])
        else:                                                      # the strengths the arm's program holds (a number or one per chain)
            prog = kinds[arm.kind]["programs"][arm.key]
            strength = dict(prog["chain_strengths"]) if arm.rule == "oracle" else float(prog["chain_strength"])
        if arm.variant:                                            # pieces re-split by the arm's own builder
            embedded = ctx.builders[arm.variant](spin, emb, ctx.hw.graph, strength)
        else:
            embedded = range_aware_embed_bqm(spin, emb, ctx.hw.graph, strength, ratios=ctx.ratios, split=arm.split, placement=placement)

    ideal = IsingArrays.from_bqm(embedded)
    variables = list(spin.variables)
    own, is_chain = _ownership(ideal, emb, variables)
    chain_range = ctx.hw.extended_j_range
    scaled, factor = scale_to_hardware(ideal, ctx.hw.h_range, ctx.hw.j_range, is_chain=is_chain, chain_j_range=chain_range)
    programmed = quantise(scaled, ctx.hw.h_range, ctx.hw.j_range, dac, is_chain=is_chain, chain_j_range=chain_range)
    return ProgrammedModel(arm, variables, own, ideal, programmed, factor, is_chain, float(max(abs(chain_range[0]), abs(chain_range[1]))))


@dataclass
class StateSet:
    variables: list
    S: np.ndarray                # (N, n) spins
    E: np.ndarray                # logical energies
    feasible: np.ndarray         # (N,) does the state decode to a feasible dispatch
    group: np.ndarray            # 'best' | 'top' (next best feasible) | 'infeasible' (lowest infeasible) | 'random' | 'flip' (one flip of best)


def logical_states(inst: Instance, prof: dict, seed: int = 7) -> StateSet:
    """States on which the programmed landscapes are compared. Ranking only the good states would hide a landscape that
    rewards infeasible ones, so the lowest-energy infeasible states, random states and one-flip neighbours are included."""
    from dwave.samplers import SimulatedAnnealingSampler
    spin = inst.bqm.change_vartype(dimod.SPIN, inplace=False)
    variables = list(spin.variables)
    ss = SimulatedAnnealingSampler().sample(spin, num_reads=prof["sa_reads"], num_sweeps=prof["sa_sweeps"], seed=seed).aggregate()
    cache, feasible_rows, infeasible_rows = {}, [], []
    for d in ss.data(["sample", "energy"], sorted_by="energy"):
        vec = np.array([int(d.sample[v]) for v in variables], dtype=np.int8)
        _, ok = _decode(inst.formulator, inst.net, {v: (int(d.sample[v]) + 1) // 2 for v in variables}, cache)
        (feasible_rows if ok else infeasible_rows).append(vec)
    if not feasible_rows:
        raise RuntimeError("no feasible state among the logical SA samples")

    rng = np.random.default_rng(seed)
    best = feasible_rows[0]
    top = feasible_rows[1:prof["diag_topk"]]
    infeasible = infeasible_rows[:prof["diag_topk"]]
    random = [rng.choice(np.array([-1, 1], dtype=np.int8), size=len(variables)) for _ in range(prof["diag_random"])]
    flips = []
    for i in rng.permutation(len(variables))[:100]:
        v = best.copy()
        v[i] = -v[i]
        flips.append(v)
    groups = ["best"] + ["top"] * len(top) + ["infeasible"] * len(infeasible) + ["random"] * len(random) + ["flip"] * len(flips)
    S = np.array([best, *top, *infeasible, *random, *flips], dtype=np.int8)
    E = spin.energies((S, variables))
    feasible = np.array([_decode(inst.formulator, inst.net, {v: (int(x) + 1) // 2 for v, x in zip(variables, row)}, cache)[1] for row in S])
    return StateSet(variables, S, np.asarray(E, dtype=float), feasible, np.array(groups))


def _num(x):
    return float(x) if x is not None and np.isfinite(x) else None


def fidelity(pm: ProgrammedModel, st: StateSet) -> dict:
    """Does the programmed model (intact chains, quantised, no noise) rank the logical states as the logical model does?
    Everything is relative to the logical best state and in PROBLEM units (programmed energies divided by the scale factor)."""
    X = st.S[:, pm.own].astype(float)
    dl = st.E - st.E[0]
    di = ising_energies(pm.ideal, X)
    di = di - di[0]
    dp = ising_energies(pm.programmed, X) / pm.factor
    dp = dp - dp[0]
    span = max(float(np.sqrt(np.mean(dl ** 2))), 1e-12)             # typical energy distance of the states
    err = dp - dl
    top = np.isin(st.group, ("best", "top"))
    gaps = dl[top][1:]
    prefers = dp < -1e-6 * span                                     # the programmed model puts these below the logical best
    inf = ~st.feasible
    return {"n_states": len(dl), "n_top": int(top.sum()),
            "ideal_err_rel": float(np.max(np.abs(di - dl)) / span),
            "err_rms_all_rel": float(np.sqrt(np.mean(err ** 2)) / span),
            "err_rms_top_abs": float(np.sqrt(np.mean(err[top] ** 2))),
            "top_gap_median": _num(np.median(gaps)) if gaps.size else None,
            "err_median_top_rel": _num(np.median(np.abs(err[top][1:])) / np.median(gaps)) if gaps.size and np.median(gaps) > 0 else None,
            "spearman_top": _num(spearmanr(dp[top], dl[top]).correlation) if top.sum() > 2 else None,
            "spearman_all": _num(spearmanr(dp, dl).correlation),
            "n_preferred": int(prefers.sum()), "n_preferred_infeasible": int((prefers & inf).sum()), "rank_opt": 1 + int(prefers.sum()),
            "infeasible_gap_logical": _num(dl[inf].min()) if inf.any() else None,
            "infeasible_gap_programmed": _num(dp[inf].min()) if inf.any() else None}


def _subsets(length: int, rng) -> np.ndarray:
    """0/1 rows: the proper non-empty subsets of a chain that may flip away from the rest (all of them for short chains)."""
    if length <= 8:
        return ((np.arange(1, 2 ** length - 1)[:, None] >> np.arange(length)) & 1).astype(float)
    random = (rng.random((200, length)) < rng.random((200, 1))).astype(float)
    keep = (random.sum(1) > 0) & (random.sum(1) < length)
    return np.vstack([np.eye(length), random[keep]])


def chain_stability(pm: ProgrammedModel, st: StateSet, chain_mult: float = 1.0, n_states: int = 4, seed: int = 0,
                    indices=None, vectors: bool = False) -> dict:
    """Is the intact-chain state a local minimum of the programmed model with respect to chain breaks?
    For a set S of qubits of one chain, flipping S changes the energy by  dE_problem (fields and problem couplings, which
    may favour the break) + dE_chain (the chain bonds that get cut, always positive). The state is stable when the sum is
    >= 0 for every S. lambda = how many times stronger the chain bonds would have to be (>1: unstable now). The needed bond
    strength is compared with what the device accepts (chain_limit): needed > limit means no chain strength can stabilise
    this state at this scale, the whole problem would have to be scaled down.  chain_mult scales the bonds (self-check).
    indices: rows of st to test (default: the best state and the next best feasible ones, n_states of them; the first row is
    the reference of the summary). vectors=True also returns, per chain, the need in the units of the model (the largest over
    the tested states, 'need_vec', for the chains 'chain_vars' = indices into pm.variables) and one record per tested state."""
    ar = pm.programmed
    n = len(ar.labels)
    Ap, Ac = np.zeros((n, n)), np.zeros((n, n))
    for i, j, w, c in zip(ar.rows, ar.cols, ar.J, pm.is_chain):
        M = Ac if c else Ap
        M[i, j] += w
        M[j, i] += w
    Ac *= chain_mult
    chains = [c for c in (np.flatnonzero(pm.own == v) for v in range(len(pm.variables))) if len(c) > 1]
    rng = np.random.default_rng(seed)
    subsets = {c.size: _subsets(c.size, rng) for c in chains}
    load = np.abs(ar.h).copy()                                           # per qubit: |field| + |problem couplings| on it
    np.add.at(load, ar.rows[~pm.is_chain], np.abs(ar.J[~pm.is_chain]))
    np.add.at(load, ar.cols[~pm.is_chain], np.abs(ar.J[~pm.is_chain]))
    tested = np.flatnonzero(np.isin(st.group, ("best", "top")))[:n_states] if indices is None else np.asarray(indices, dtype=int)

    per_state = []
    for si in tested:
        x = st.S[si][pm.own].astype(float)
        gp, gc = Ap @ x, Ac @ x
        n_unstable, worst, lam_max, needed_max = 0, np.inf, 0.0, 0.0
        need_c, bound_c = [], []
        for c in chains:
            xs = subsets[c.size] * x[c]                              # the flipped spins (0 where a qubit stays)
            d_prob = -2 * xs @ ar.h[c] - 2 * xs @ gp[c] + 2 * np.einsum("ki,ij,kj->k", xs, Ap[np.ix_(c, c)], xs)
            d_chain = -2 * xs @ gc[c] + 2 * np.einsum("ki,ij,kj->k", xs, Ac[np.ix_(c, c)], xs)
            margin = d_prob + d_chain
            worst = min(worst, float(margin.min()))
            n_unstable += int(margin.min() < -1e-9)
            cutting = d_chain > 1e-12
            lam = max(0.0, float((-d_prob[cutting] / d_chain[cutting]).max())) if cutting.any() else 0.0
            bonds = np.abs(Ac[np.ix_(c, c)])
            bond = float(bonds[bonds > 0].mean()) if (bonds > 0).any() else 0.0
            lam_max, needed_max = max(lam_max, lam), max(needed_max, lam * bond)
            # a-priori bound, from the programmed coefficients alone: a piece S of the chain is safe when
            # bond * (bonds cut) >= load(S), the most the problem can gain by flipping S (all pulls aligned)
            link = (np.abs(Ac[np.ix_(c, c)]) > 0).astype(float)
            cut = np.einsum("ki,ij,kj->k", subsets[c.size], link, 1.0 - subsets[c.size])
            bound = float((subsets[c.size] @ load[c] / np.maximum(cut, 1.0)).max())
            need_c.append(lam * bond)
            bound_c.append(bound)
        per_state.append({"state": int(si), "n_unstable": n_unstable, "worst_margin": worst, "lam_max": lam_max, "needed_max": needed_max,
                          "need": np.array(need_c), "bound": np.array(bound_c)})

    bonds_all = np.abs(Ac[Ac != 0])
    best = per_state[0]
    need, bound = best["need"], best["bound"]
    result = {"n_chains": len(chains), "n_states_tested": len(per_state),
            "n_unstable": best["n_unstable"], "n_states_unstable": int(sum(p["n_unstable"] > 0 for p in per_state)),
            "worst_margin_problem_units": best["worst_margin"] / pm.factor, "lam_max": best["lam_max"],
            "needed_bond": best["needed_max"], "chain_limit": pm.chain_limit, "needed_fraction": best["needed_max"] / pm.chain_limit,
            "chain_bond_min": float(bonds_all.min()) if bonds_all.size else None,
            "chain_bond_mean": float(bonds_all.mean()) if bonds_all.size else None,
            # per chain, at the best state: exact need vs the a-priori bound, against the device limit
            "need_median": float(np.median(need)), "need_p90": float(np.quantile(need, 0.9)),
            "n_need_above_limit": int((need > pm.chain_limit).sum()), "n_need_above_bond": int((need > (bonds_all.mean() if bonds_all.size else 0)).sum()),
            "bound_max": float(bound.max()), "bound_median": float(np.median(bound)),
            "n_bound_above_limit": int((bound > pm.chain_limit).sum()),
            "bound_ge_need": bool(np.all(bound >= need * (1 - 1e-9) - 1e-12)),
            "bound_over_need_median": float(np.median(bound[need > 1e-9] / need[need > 1e-9])) if (need > 1e-9).any() else None}
    if vectors:
        result["need_vec"] = np.max([p["need"] for p in per_state], axis=0)
        result["chain_vars"] = [v for v in range(len(pm.variables)) if (pm.own == v).sum() > 1]
        result["per_state"] = [{k: p[k] for k in ("state", "n_unstable", "worst_margin", "lam_max", "needed_max")} for p in per_state]
    return result


def base_temperature(hw) -> float:
    t = getattr(hw, "effective_temperature_mk", None)
    return float(t if t is not None else hw.temperature_mk)


def diag_arms(kinds: dict, prof: dict) -> list:
    """The arms of the sampling tests: the standard, the standard embedding with each of our programming rules (largest f
    and the first alpha), and ours with the same."""
    f0, a0 = max(prof["f_values"]), prof["alphas"][0]
    first_ours = next((k for k in kinds if k != "standard"), None)
    wanted = ["standard", f"std_even@f{f0:g}", f"std_level@f{f0:g}", f"std_level_bound@a{a0:g}"]
    if first_ours:
        wanted += [f"{first_ours}_level@f{f0:g}", f"{first_ours}_bound@a{a0:g}"]
    return [a for a in make_arms(kinds, prof) if a.name in wanted]


def logical_scale_test(ctx: Context, inst: Instance, factors: dict, sampler: str, prof: dict) -> list:
    """The logical problem alone (no embedding, no chains, no DAC, no noise) sampled at several problem scales. The scale
    factor of an embedded run is the scale of the logical energies, so this shows what the sampler does at the scale each
    arm ends up with, and nothing else. factors = {arm name: its programmed scale factor}."""
    qpu = s5.EmulatedQPU(hardware=ctx.hw, sampler=sampler, sampler_kwargs={"num_sweeps": prof["num_sweeps"]}, dac_bits=None,
                         ice_sigma_h=0.0, ice_sigma_j=0.0, use_extended_j=True, seed=0, schedule=ctx.schedule)
    spin = inst.bqm.change_vartype(dimod.SPIN, inplace=False)
    ar = IsingArrays.from_bqm(spin)
    f_std = factors["standard"]
    scales = [(f"{m:g} x standard", m * f_std) for m in prof["diag_logical_mults"]] + [(f"arm {a}", f) for a, f in factors.items()]
    records = []
    for label, scale in scales:
        for seed in range(prof["diag_seeds"]):
            X = qpu.sampler.sample(ar.with_values(h=ar.h * scale, J=ar.J * scale), prof["num_reads"], seed=seed)
            ss = dimod.SampleSet.from_samples((X, ar.labels), energy=spin.energies((X, ar.labels)), vartype=dimod.SPIN)
            q = decode_quality(inst.formulator, inst.net, ss.change_vartype(dimod.BINARY, inplace=False),
                               inst.ref_cost, inst.c_ref, inst.e_ref, prof["good_tol_pct"])
            records.append({"test": "logical_scale", "instance": inst.key, "label": label, "scale": scale, "mult_of_std": scale / f_std,
                            "seed": seed, **{k: q.get(k) for k in ("feasible_pct", "good_pct", "within1_pct", "within5_pct",
                                                                  "med_excess_pct", "min_excess_pct", "n_unique", "n_unique_good")}})
    return records


def run_diagnostics(profile: str, prof: dict, out: Path, sampling: bool = True) -> None:
    """sampling=False runs only the tests that need no sampler (fidelity, stability, f and alpha sweeps): fast."""
    out.mkdir(parents=True, exist_ok=True)
    path = out / "diagnostics.jsonl"
    path.unlink(missing_ok=True)
    ctx = make_context(prof)
    sampler, dac = prof["samplers"][0], prof["dac_bits"][0]
    t0_mk = base_temperature(ctx.hw)
    grid = [(c, f, e, p) for c in prof["cases"] for f in prof["formulations"] for e in prof["encodings"] for p in prof["mw_precisions"]]
    for n, (case, formulation, encoding, prec) in enumerate(grid, 1):
        key = f"{case}|{formulation}|{encoding}|p{prec:g}"
        try:
            inst = build_instance(case, formulation, encoding, prec, prof)
            kinds = kinds_from_files(inst, ctx, prof, out)
            arms = make_arms(kinds, prof)
            print(f"[{n}/{len(grid)}] {key}: {len(arms)} arms; diagnostics at sampler={sampler}, dac={dac}")
            base = {"instance": key, "sampler": sampler, "dac_bits": dac}

            # A and B: no sampler
            st = logical_states(inst, prof)
            models = {a.name: programmed_model(ctx, inst, kinds, a, dac, prof) for a in arms}
            print(f"      logical states: {len(st.E)} ({int(st.feasible.sum())} feasible; groups "
                  f"{ {g: int((st.group == g).sum()) for g in np.unique(st.group)} })")
            for name, pm in models.items():
                append_jsonl(path, {"test": "fidelity", "arm": name, "scale": pm.factor, **base, **fidelity(pm, st)})
                append_jsonl(path, {"test": "stability", "arm": name, "scale": pm.factor, **base, **chain_stability(pm, st)})
            # chain strength sweep (no sampler): J_F = f * psi for f in diag_f_values, same embeddings, level and even split
            sweep_arms = [a for a in arms if a.split is not None and a.f == prof["f_values"][0]]
            for a in sweep_arms:
                for f in prof["diag_f_values"]:
                    pm = programmed_model(ctx, inst, kinds, a, dac, prof, f=f)
                    base_name = a.name.split("@")[0]
                    append_jsonl(path, {"test": "stability_f", "arm": base_name, "f": f, "scale": pm.factor, **base, **chain_stability(pm, st)})
            # a-priori strength sweep (no sampler): per-chain strengths alpha * need, with the old and the chain-aware placement
            for a in [a for a in arms if a.rule == "psi" and a.split == "level" and a.f == prof["f_values"][0]]:
                for placement in ("load", "chain_aware"):
                    for alpha in prof["diag_alphas"]:
                        pm = programmed_model(ctx, inst, kinds, a, dac, prof, alpha=alpha, placement=placement)
                        append_jsonl(path, {"test": "stability_alpha", "arm": a.name.split("@")[0], "placement": placement, "alpha": alpha,
                                            "scale": pm.factor, **base, **chain_stability(pm, st)})
            mine = next((pm for name, pm in models.items() if models[name].arm.kind != "standard"), None)
            if mine is not None:                                       # self-check: chains made 1000x stronger are never unstable
                a = chain_stability(mine, st)
                b = chain_stability(mine, st, chain_mult=1000.0)
                append_jsonl(path, {"test": "selfcheck", **base, "arm": mine.arm.name, "unstable_strong": b["n_unstable"],
                                    "needed_plain": a["needed_bond"], "needed_strong": b["needed_bond"]})

            if sampling:
                # C: the sampler
                dark = diag_arms(kinds, prof)
                print(f"      temperature test: arms {[a.name for a in dark]}, multipliers {prof['diag_temp_mults']}")
                for mult in prof["diag_temp_mults"]:
                    for seed in range(prof["diag_seeds"]):
                        for arm in dark:
                            row, _ = run_one(ctx, inst, kinds, arm, sampler, dac, seed, prof, temperature_mk=t0_mk * mult)
                            append_jsonl(path, {**row, "test": "temperature", "mult": mult, "beta_prob": row["scale_factor"] / mult})
                print(f"      sweeps test: {prof['diag_sweeps']}")
                for sweeps in prof["diag_sweeps"]:
                    for seed in range(prof["diag_seeds"]):
                        for arm in dark:
                            row, _ = run_one(ctx, inst, kinds, arm, sampler, dac, seed, prof, num_sweeps=sweeps)
                            append_jsonl(path, {**row, "test": "sweeps"})
                print("      logical-only scale test")
                for rec in logical_scale_test(ctx, inst, {a.name: models[a.name].factor for a in dark}, sampler, prof):
                    append_jsonl(path, rec)
            for name, pm in models.items():                            # for the check that this file mirrors the emulator
                append_jsonl(path, {"test": "mirror", "arm": name, "scale": pm.factor, **base})
        except Exception as exc:
            print(f"[{n}/{len(grid)}] {key}: FAILED  {type(exc).__name__}: {exc}")
            append_jsonl(path, {"test": "error", "instance": key, "error": f"{type(exc).__name__}: {exc}"})


def diagnose_report(out: Path, prof: dict) -> bool:
    rep = Report(out / "diagnostics_report.txt")
    D = pd.DataFrame(read_jsonl(out / "diagnostics.jsonl"))
    if D.empty:
        rep.say("no diagnostics yet: run  python demonstration.py diagnose <profile>")
        return False

    def part(test):
        d = D[D["test"] == test].dropna(axis=1, how="all")
        return d.drop(columns=["test"])

    rep.say("=== diagnostics: why can a better programmed model sample worse? ===")
    if "error" in D and D["error"].notna().any():
        rep.table(D[D["test"] == "error"][["instance", "error"]], "Instances that failed:")

    # A, B
    fid, sta = part("fidelity"), part("stability")
    rep.table(fid[["instance", "arm", "scale", "ideal_err_rel", "err_rms_all_rel", "err_rms_top_abs", "err_median_top_rel", "spearman_top",
                   "spearman_all", "rank_opt", "n_preferred", "n_preferred_infeasible", "infeasible_gap_logical",
                   "infeasible_gap_programmed"]],
              "B. FIDELITY of the programmed landscape (intact chains, quantised, no noise; energies relative to the logical best state, "
              "in problem units). ideal_err_rel must be ~0 (embedding preserves energies). err_*: programmed minus logical gap, rms over all "
              "states (relative to their spread) / over the good states (absolute); spearman: rank agreement; rank_opt: 1 + number of evaluated "
              "states the programmed model puts below the logical optimum, n_preferred_infeasible: how many of those are infeasible; "
              "infeasible_gap_*: energy of the lowest infeasible state above the best, logical vs programmed (programmed < 0: it rewards infeasibility)")
    rep.table(sta[["instance", "arm", "scale", "n_chains", "n_unstable", "n_states_unstable", "worst_margin_problem_units", "lam_max",
                   "needed_bond", "chain_limit", "needed_fraction", "chain_bond_min", "chain_bond_mean", "need_median", "need_p90",
                   "n_need_above_limit", "bound_max", "n_bound_above_limit", "bound_over_need_median"]],
              "A. STABILITY of the programmed minimum against chain breaks (device units unless stated). n_unstable: chains that can lower the "
              "energy by breaking, at the logical best state; n_states_unstable: of the best 4 states how many have an unstable chain; "
              "lam_max: factor the chain bonds would need (>1 = too weak); needed_fraction = needed bond / chain_limit "
              "(>1: no chain strength can fix it at this scale). Per chain, at the best state: need_median / need_p90 = exact bond strength needed, "
              "n_need_above_limit = chains that no allowed strength can stabilise, bound_max = the largest a-priori bound "
              "(from the programmed coefficients alone, no solution needed), n_bound_above_limit = chains whose bound exceeds the limit, "
              "bound_over_need_median = how pessimistic the bound is")
    sf = part("stability_f")
    if len(sf):
        rep.table(sf[["instance", "arm", "f", "scale", "n_unstable", "n_states_unstable", "lam_max", "needed_fraction", "n_need_above_limit",
                      "n_bound_above_limit", "chain_bond_mean"]],
                  "A2. CHAIN STRENGTH SWEEP, J_F = f * psi on the same embeddings (no sampler). f up to kappa=2 costs no scale; beyond it the scale "
                  "drops. Read n_unstable against f: which f stabilises how many chains, and what it costs in scale")

    sa = part("stability_alpha")
    if len(sa):
        rep.table(sa[["instance", "arm", "placement", "alpha", "scale", "n_unstable", "n_states_unstable", "lam_max", "needed_fraction",
                      "n_need_above_limit", "n_bound_above_limit", "chain_bond_min", "chain_bond_mean"]],
                  "A3. A-PRIORI STRENGTHS (no sampler): one strength per chain = alpha * need, kept between psi and kappa * psi, on the same "
                  "embeddings, with the old placement (load) and the chain-aware one. chain_bond_min / mean show the strengths the chains got; "
                  "n_need_above_limit: chains no allowed strength can stabilise at the best state")

    # C
    def sampling_table(test, by, title):
        d = D[D["test"] == test]
        if d.empty:
            return None
        g = d.groupby(["arm", by], sort=False).agg(
            scale=("scale_factor", "mean"), brk=("break_raw_mean", "mean"), raw_feas=("raw_feasible_pct", "mean"),
            raw_good=("raw_good_pct", "mean"), raw_good10=("raw_good10_pct", "mean"), raw_lying=("raw_lying_pct", "mean"),
            raw_w5=("raw_within5_pct", "mean"), raw_exc=("raw_med_excess_pct", "mean"),
            both_good=("both_good_pct", "mean"), flips_logical=("flips_logical", "mean"), runs=("seed", "count")).reset_index()
        if test == "temperature":
            g.insert(2, "beta_prob", g["scale"] / g["mult"])
        rep.table(g, title)
        return g

    g_temp = sampling_table("temperature", "mult", "C1. TEMPERATURE test: the sampler temperature multiplied by mult. beta_prob = scale / mult = inverse "
                            "temperature in problem units (relative). If quality is a function of beta_prob alone, the arms differ only by their effective temperature")
    g_sweep = sampling_table("sweeps", "sweeps", "C2. SWEEPS test: the same arms with more annealing sweeps")
    lg = D[D["test"] == "logical_scale"]
    if len(lg):
        g = lg.groupby(["label"], sort=False).agg(scale=("scale", "mean"), mult_of_std=("mult_of_std", "mean"), feas=("feasible_pct", "mean"),
                                                 good=("good_pct", "mean"), w5=("within5_pct", "mean"), exc=("med_excess_pct", "mean"),
                                                 uniq=("n_unique", "mean")).reset_index()
        rep.table(g, "C3. LOGICAL-ONLY scale test (no embedding, no chains, no DAC, no noise): the same sampler on the logical problem at the scale "
                     "each arm ends up with. Poor numbers here mean the sampler, not the embedding, is the limit at that scale")

    # reading guide
    rep.say("\nReading the tables (a guide, the numbers decide):")
    arm_mean = lambda df, col: df.groupby("arm", sort=False)[col].mean()
    if len(fid):
        npi = arm_mean(fid, "n_preferred_infeasible")
        rep.say("  B: states preferred over the logical optimum that are infeasible, mean per arm: " + ", ".join(f"{a} {v:.1f}" for a, v in npi.items()))
        rep.say("     0 everywhere: the programmed landscape keeps the optimum on top and fidelity is not the cause; "
                "more for our arms than for the standard: the finer coefficients are not what the device really sees (suspect B).")
    if len(sta):
        nu = arm_mean(sta, "n_unstable")
        nf = arm_mean(sta, "needed_fraction")
        rep.say("  A: unstable chains at the best state, mean per arm: " + ", ".join(f"{a} {v:.1f}" for a, v in nu.items()))
        rep.say("     needed bond / limit: " + ", ".join(f"{a} {v:.2f}" for a, v in nf.items()))
        rep.say("     unstable chains (or a fraction > 1) mean the chains break at the programmed minimum itself, whatever the sampler does (suspect A).")
    if len(sf):
        last = sf.sort_values("f").groupby("arm", sort=False)
        first_f, last_f = last.first(), last.last()
        rep.say("  A2: unstable chains at the best state, f smallest -> largest: " + ", ".join(
            f"{a} {first_f.loc[a, 'n_unstable']:.0f} -> {last_f.loc[a, 'n_unstable']:.0f} (scale x{last_f.loc[a, 'scale'] / first_f.loc[a, 'scale']:.2f})"
            for a in first_f.index))
        rep.say("     chains that remain unstable at the largest f without any scale loss are those whose need exceeds the device limit: "
                "the embedding has to spread their load (more qubits), or the problem scale goes down.")
    if len(sa):
        for (arm, placement), g in sa.groupby(["arm", "placement"], sort=False):
            stable = g[g["n_unstable"] == 0].sort_values("alpha")
            where = f"for alpha >= {stable['alpha'].iloc[0]:g}" if len(stable) else "for no alpha tried"
            rep.say(f"  A3: {arm} / {placement}: no unstable chain at the best state {where}; "
                    f"chains no allowed strength can fix: {int(g['n_need_above_limit'].min())}; "
                    f"unstable chains at alpha {g['alpha'].min():g} / {g['alpha'].max():g}: "
                    f"{int(g.sort_values('alpha')['n_unstable'].iloc[0])} / {int(g.sort_values('alpha')['n_unstable'].iloc[-1])}")
        rep.say("     the smallest alpha that leaves nothing unstable is the one to use; the chain-aware placement should need a smaller one, "
                "or leave fewer chains that nothing can fix.")
    if g_temp is not None and len(g_temp):
        best = g_temp.loc[g_temp.groupby("arm", sort=False)["raw_good10"].idxmax()]
        rep.say("  C1: beta_prob with the most good raw reads (10 % tolerance), per arm: " + ", ".join(f"{r.arm} {r.beta_prob:.3g} ({r.raw_good10:.1f} %)" for r in best.itertuples()))
        rep.say("     similar beta_prob for every arm and a similar peak: quality is set by the effective temperature (suspect C); "
                "very different peaks: something besides temperature separates the arms.")
    if g_sweep is not None and len(g_sweep):
        lo = g_sweep.sort_values("sweeps").groupby("arm", sort=False).first()["raw_good10"]
        hi = g_sweep.sort_values("sweeps").groupby("arm", sort=False).last()["raw_good10"]
        rep.say("  C2: good raw reads (10 % tolerance), fewest -> most sweeps: " + ", ".join(f"{a} {lo[a]:.1f} -> {hi[a]:.1f}" for a in lo.index))
        rep.say("     the pipeline arm catching up with more sweeps means the faithful landscape is just slower to anneal (suspect C).")

    # checks
    rep.say("\nChecks on the diagnostics")
    results = []

    def check(name, cond, detail=""):
        results.append(bool(cond))
        rep.say(f"[{'PASS' if cond else 'FAIL'}] {name}" + (f"   ({detail})" if detail else ""))

    if len(fid):
        check("the embedded model has exactly the logical energy differences (ideal_err_rel ~ 0)", bool((fid["ideal_err_rel"] < 1e-6).all()),
              f"max {fid['ideal_err_rel'].max():.2e}")
    if len(sta):
        check("the a-priori chain bound (from the programmed coefficients only) is never below the exact need at the best state",
              bool(sta["bound_ge_need"].all()), f"{len(sta)} programmed models")
    sc = part("selfcheck")
    if len(sc):
        check("self-check: with chain bonds 1000x stronger no chain is unstable and the bond strength needed is unchanged",
              bool((sc["unstable_strong"] == 0).all() and np.allclose(sc["needed_plain"], sc["needed_strong"], rtol=1e-6)))
    mirror, rows_path = part("mirror"), out / "rows.jsonl"
    if len(mirror) and rows_path.exists():
        rows = pd.DataFrame([{k: v for k, v in r.items() if k != "mapping"} for r in read_jsonl(rows_path)])
        ref = rows.groupby(["instance", "arm", "sampler", "dac_bits"])["scale_factor"].mean()
        diffs = []
        for r in mirror.itertuples():
            k = (r.instance, r.arm, r.sampler, r.dac_bits)
            if k in ref.index:
                diffs.append(abs(r.scale - ref[k]) / ref[k])
        check("the programmed models rebuilt here have the scale factor the emulator reported in the main run", bool(diffs) and max(diffs) < 1e-9,
              f"{len(diffs)} arms compared" + (f", max rel. difference {max(diffs):.1e}" if diffs else ", main run results not found"))
    for test in ("temperature", "sweeps"):
        d = D[D["test"] == test]
        if len(d):
            check(f"{test} test: good <= feasible and within1 <= within5 in every run",
                  bool((d["raw_good_pct"] <= d["raw_feasible_pct"] + 1e-9).all() and (d["raw_within1_pct"] <= d["raw_within5_pct"] + 1e-9).all()))
    if len(lg):
        check("logical-only test: good <= feasible and within1 <= within5 in every run",
              bool((lg["good_pct"] <= lg["feasible_pct"] + 1e-9).all() and (lg["within1_pct"] <= lg["within5_pct"] + 1e-9).all()))
    rep.say(f"\n{sum(results)} of {len(results)} checks passed")
    rep.save()
    return all(results)


# ================================================================================================= the bench
# Where does our method win or lose, and why?  Every comparison below changes ONE thing and keeps the rest fixed (see the
# docstring at the top of the file: frozen embeddings, three regimes, the ladder L1..L5, the reference states one by one).
RUNG_ORDER = ("L1", "L2", "L3", "L4", "L5")
RUNG_TEXT = {"L1": "chains intact, ideal coefficients", "L2": "chains intact, DAC-quantised pieces",
             "L3": "chains free, ideal coefficients, no noise", "L4": "chains free, DAC, no noise",
             "L5": "full emulator (DAC and control noise), with the descents"}


def hits_on_states(ss, st: StateSet, stage: str, n_top: int = 5) -> dict:
    """Share (%) of the reads of a BINARY logical sampleset that ARE the logical best state, one of the n_top best feasible
    states (the best included), or the lowest infeasible state of the StateSet: where exactly the reads land."""
    pos = {v: i for i, v in enumerate(ss.variables)}
    spins = 2 * np.asarray(ss.record.sample)[:, [pos[v] for v in st.variables]].astype(np.int16) - 1
    occ = np.asarray(ss.record.num_occurrences, dtype=float)
    reads = [row.astype(np.int8).tobytes() for row in spins]

    def keys(rows) -> set:
        return {st.S[i].astype(np.int8).tobytes() for i in rows}

    top = np.flatnonzero(st.group == "top")[: n_top - 1]
    wanted = {"hit_best_pct": keys([0]), f"hit_top{n_top}_pct": keys([0, *top]),
              "hit_inf_pct": keys(np.flatnonzero(st.group == "infeasible")[:1])}
    return {f"{stage}_{name}": 100.0 * sum(o for k, o in zip(reads, occ) if k in ks) / float(occ.sum()) for name, ks in wanted.items()}


# ------------------------------------------------------------------------------------------- the regimes
def margin_strengths(needs, psi: float, tau: float, floor: float = 1.0) -> np.ndarray:
    """Iso-stability: one strength per chain = its exact need / tau (a safety margin of 1 / tau), never below floor * psi.
    There is no upper cap: a strength above what the chain range allows makes the emulator scale the WHOLE model down, and
    that lost scale is exactly the price of the stability."""
    return np.maximum(np.asarray(needs, dtype=float) / tau, floor * psi)


def scale_strength(chain_limit: float, target_scale: float) -> float:
    """One strength for all chains such that the chain range binds exactly at target_scale (strength * scale = chain_limit):
    the chains sit at the device maximum and the problem is programmed at the scale asked for."""
    return chain_limit / target_scale


def reference_arm(arm: Arm) -> str:
    """The standard-embedding arm that `arm` is compared with under the same condition (its own regime)."""
    if arm.rule == "scale":
        return f"std_even_scale@x{arm.mult:g}"
    if arm.rule == "oracle":
        return f"std_even_oracle@t{arm.tau:g}"
    return "standard"


def bench_profile(prof: dict) -> dict:
    """The profile the bench builds arms and programs with: the native chain strength is f = bench_f, no a-priori arms."""
    return {**prof, "f_values": (prof["bench_f"],), "alphas": ()}


def bench_arms(kinds: dict, prof: dict) -> list:
    """The native arms (the earlier ones), then the scale regime with its control, then the iso-stability regime."""
    arms = make_arms(kinds, bench_profile(prof))
    ours = [k for k in kinds if k != "standard"]
    for mult in prof["bench_scale_mults"]:
        arms += [Arm(f"std_even_scale@x{mult:g}", "standard", "even", None, "scale", mult=mult),
                 Arm(f"std_level_scale@x{mult:g}", "standard", "level", None, "scale", mult=mult)]
        arms += [Arm(f"{k}_scale@x{mult:g}", k, "level", None, "scale", mult=mult) for k in ours]
    for mult in prof["bench_control_mults"]:                           # the control: a deliberately coarser standard
        arms.append(Arm(f"std_even_scale@x{mult:g}", "standard", "even", None, "scale", mult=mult))
    for tau in prof["bench_taus"]:
        arms += [Arm(f"std_even_oracle@t{tau:g}", "standard", "even", None, "oracle", tau=tau),
                 Arm(f"std_level_oracle@t{tau:g}", "standard", "level", None, "oracle", tau=tau)]
        arms += [Arm(f"{k}_oracle@t{tau:g}", k, "level", None, "oracle", tau=tau) for k in ours]
    return arms


def reference_needs(ctx: Context, inst: Instance, embedding: dict, split: str, placement: str, st: StateSet, n_states: int = 4) -> dict:
    """{variable: bond strength its chain exactly needs}, in problem units, the largest over the best n_states feasible
    states of st. The pieces do not depend on the chain strength, so the provisional model uses f = 1. This is the ORACLE
    of the bench (it uses the reference states); the method itself would need an estimate."""
    embedded, _ = ctx.embedder.program(inst.bqm, embedding, split=split, f=1.0, placement=placement)
    ideal = IsingArrays.from_bqm(embedded)
    own, is_chain = _ownership(ideal, embedding, st.variables)
    pm = ProgrammedModel(None, st.variables, own, ideal, ideal, 1.0, is_chain, float(max(abs(x) for x in ctx.hw.extended_j_range)))
    res = chain_stability(pm, st, n_states=n_states, vectors=True)
    return {st.variables[v]: float(x) for v, x in zip(res["chain_vars"], res["need_vec"])}


def add_bench_programs(ctx: Context, inst: Instance, kinds: dict, st: StateSet, arms: list, prof: dict) -> None:
    """Adds the programs of the scale and oracle arms to their embeddings (they need the instance's reference states and
    the standard arm's own scale, so they cannot be made with the embeddings)."""
    std_factor = programmed_model(ctx, inst, kinds, Arm("standard", "standard", None, None), prof["dac_bits"][0], prof).factor
    limit = float(max(abs(x) for x in ctx.hw.extended_j_range))
    needs = {}
    for arm in (a for a in arms if a.rule in ("scale", "oracle")):
        emb = kinds[arm.kind]["embedding"]
        _, info = ctx.embedder.program(inst.bqm, emb, split=arm.split, f=1.0, placement=arm.placement)
        if arm.rule == "scale":
            strengths = {v: scale_strength(limit, arm.mult * std_factor) for v in emb}
        else:
            if (arm.kind, arm.split) not in needs:
                needs[(arm.kind, arm.split)] = reference_needs(ctx, inst, emb, arm.split, arm.placement, st)
            need = needs[(arm.kind, arm.split)]
            strengths = {v: float(margin_strengths(need.get(v, 0.0), info["psi"], arm.tau, prof["bench_floor"])) for v in emb}
        kinds[arm.kind]["programs"][arm.key] = {"psi": info["psi"], "psi_star": info["psi_star"], "chain_strength": max(strengths.values()),
                                                "chain_strengths": strengths, "max_load": info["max_load"], "intact_ok": True}


# --------------------------------------------------------------------------------- the states, one by one
def state_cards(pm: ProgrammedModel, st: StateSet, n_top: int, n_inf: int = 2) -> list:
    """One card per reference state (the best, the next n_top feasible ones, the n_inf lowest infeasible ones): its energy gap
    above the best in the logical model and in the programmed model (intact chains, quantised), the rank each model gives it,
    and whether its chains are stable there (chains that can lower the energy by breaking, and the worst margin)."""
    top = np.flatnonzero(st.group == "top")[:n_top]
    inf = np.flatnonzero(st.group == "infeasible")[:n_inf]
    idx = np.concatenate([[0], top, inf]).astype(int)
    labels = ["best"] + [f"top{i + 1}" for i in range(len(top))] + [f"infeasible{i + 1}" for i in range(len(inf))]

    dl = st.E[idx] - st.E[0]
    dp = ising_energies(pm.programmed, st.S[idx][:, pm.own].astype(float)) / pm.factor
    dp = dp - dp[0]
    stab = chain_stability(pm, st, indices=idx, vectors=True)["per_state"]
    rank_l, rank_p = np.argsort(np.argsort(dl)) + 1, np.argsort(np.argsort(dp)) + 1
    return [{"state": lab, "logical_gap": float(dl[i]), "programmed_gap": float(dp[i]), "rank_logical": int(rank_l[i]),
             "rank_programmed": int(rank_p[i]), "n_unstable_chains": stab[i]["n_unstable"], "worst_margin": stab[i]["worst_margin"] / pm.factor}
            for i, lab in enumerate(labels)]


# ------------------------------------------------------------------------- the ladder: chains forced intact
def effective_logical(ar, pm: ProgrammedModel):
    """The logical model that intact chains present: the field of a variable is the sum of the fields on its qubits, the
    coupling of two variables the sum of the pieces between their chains (chain couplers drop out). ar is the ideal model
    scaled to the device, or the programmed (quantised) one."""
    n = len(pm.variables)
    h = np.bincount(pm.own, weights=ar.h, minlength=n)
    cross = ~pm.is_chain
    a, b = pm.own[ar.rows[cross]], pm.own[ar.cols[cross]]
    pair = {}
    for i, j, w in zip(np.minimum(a, b), np.maximum(a, b), ar.J[cross]):
        pair[(int(i), int(j))] = pair.get((int(i), int(j)), 0.0) + float(w)
    return IsingArrays(labels=list(pm.variables), h=h, rows=np.array([k[0] for k in pair], dtype=int),
                       cols=np.array([k[1] for k in pair], dtype=int), J=np.array(list(pair.values()), dtype=float))


def logical_rung(ctx: Context, inst: Instance, arm: Arm, pm: ProgrammedModel, st: StateSet, rung: str, seed: int, prof: dict) -> dict:
    """Rungs L1 / L2: the emulator's own sampler on the logical model the intact chains present, at the arm's scale (L1: ideal
    coefficients, L2: the quantised pieces). Chains cannot break here, so this is what the landscape alone can give."""
    ar = effective_logical(pm.ideal if rung == "L1" else pm.programmed, pm)
    if rung == "L1":
        ar = ar.with_values(h=ar.h * pm.factor, J=ar.J * pm.factor)
    sampler = prof["samplers"][0]
    sk = {"num_sweeps": prof["num_sweeps"]}
    if sampler == "sqa":
        sk["trotter_slices"] = 32
    qpu = s5.EmulatedQPU(hardware=ctx.hw, sampler=sampler, sampler_kwargs=sk, dac_bits=None, ice_sigma_h=0.0, ice_sigma_j=0.0,
                         use_extended_j=True, seed=seed, schedule=ctx.schedule)
    X = qpu.sampler.sample(ar, prof["num_reads"], seed=seed)
    spin = inst.bqm.change_vartype(dimod.SPIN, inplace=False)
    ss = dimod.SampleSet.from_samples((X, ar.labels), energy=spin.energies((X, ar.labels)), vartype=dimod.SPIN)
    ss = ss.change_vartype(dimod.BINARY, inplace=False)

    q = decode_quality(inst.formulator, inst.net, ss, inst.ref_cost, inst.c_ref, inst.e_ref, prof["good_tol_pct"])
    row = {"instance": inst.key, "case": inst.case, "encoding": inst.encoding, "mw_precision": inst.mw_precision, "sampler": sampler,
           "dac_bits": None if rung == "L1" else prof["dac_bits"][0], "seed": seed, "arm": arm.name, "kind": arm.kind, "scale_factor": pm.factor, "n_reads": prof["num_reads"]}
    for k in STAGE_METRICS:
        row[f"raw_{k}"] = q.get(k)
    row.update(hits_on_states(ss, st, "raw"))
    return row


def bench_run(ctx: Context, inst: Instance, kinds: dict, arm: Arm, pm: ProgrammedModel, st: StateSet, rung: str, seed: int, prof: dict) -> dict:
    """One row of the ladder: the arm at one rung. L1 / L2 sample the logical model of the intact chains; L3 / L4 / L5 are
    emulator runs with an increasing share of the real mapping (no DAC and no noise, DAC only, DAC and noise with descents)."""
    if rung in ("L1", "L2"):
        row = logical_rung(ctx, inst, arm, pm, st, rung, seed, prof)
    else:
        row, _ = run_one(ctx, inst, kinds, arm, prof["samplers"][0], None if rung == "L3" else prof["dac_bits"][0], seed, prof,
                         ice_scale=1.0 if rung == "L5" else 0.0, descent=(rung == "L5"), states=st)
    return {**row, "rung": rung, "regime": arm.regime, "ref_arm": reference_arm(arm)}


def frozen_kinds(inst: Instance, ctx: Context, prof: dict, out: Path) -> dict:
    """The embeddings saved for this instance, so that every run compares the SAME embeddings (the search is time-limited and
    differs from run to run). An instance without saved embeddings gets them built once and saved."""
    if any(r["instance"] == inst.key for r in read_jsonl(out / "embeddings.jsonl")):
        kinds = kinds_from_files(inst, ctx, prof, out)
        print(f"      embeddings: frozen, read from {out.name}/embeddings.jsonl ({', '.join(kinds)})")
        return kinds
    kinds = build_embeddings(inst, ctx, prof)
    for name, k in kinds.items():
        append_jsonl(out / "embeddings.jsonl", embedding_record(inst, name, k))
    print(f"      embeddings: built and saved ({', '.join(kinds)})")
    return kinds


def execute_bench(profile: str, prof: dict, out: Path, resume: bool) -> None:
    """For every instance: freeze the embeddings, make the arms of the three regimes, write the sampler-free numbers of every
    arm (fidelity, chain stability, the state cards), then run every arm at every rung of the ladder for every seed."""
    out.mkdir(parents=True, exist_ok=True)
    files = {n: out / f"bench_{n}.jsonl" for n in ("rows", "diag", "done")}
    if not resume:
        for f in files.values():
            f.unlink(missing_ok=True)
    (out / "bench_config.json").write_text(json.dumps({"profile": profile, **safe(prof)}, indent=1))

    bprof = bench_profile(prof)
    done = {r["key"] for r in read_jsonl(files["done"])}
    ctx = make_context(prof)
    dac = prof["dac_bits"][0]

    grid = [(c, f, e, p) for c in prof["cases"] for f in prof["formulations"] for e in prof["encodings"] for p in prof["mw_precisions"]]
    for n, (case, formulation, encoding, prec) in enumerate(grid, 1):
        key = f"{case}|{formulation}|{encoding}|p{prec:g}"
        if key in done:
            print(f"[{n}/{len(grid)}] {key}: already done, skipped")
            continue
        t_inst = time.time()
        try:
            inst = build_instance(case, formulation, encoding, prec, prof)
            print(f"[{n}/{len(grid)}] {key}: {inst.record['n_logical']} logical variables, reference cost {inst.ref_cost}")
            kinds = frozen_kinds(inst, ctx, bprof, out)
            st = logical_states(inst, prof)
            arms = bench_arms(kinds, prof)
            add_bench_programs(ctx, inst, kinds, st, arms, bprof)
            models = {a.name: programmed_model(ctx, inst, kinds, a, dac, bprof) for a in arms}
            print(f"      {len(arms)} arms, rungs {list(prof['bench_rungs'])}, {prof['seeds']} seeds; "
                  f"{len(st.E)} reference states ({int(st.feasible.sum())} feasible)")

            # sampler-free numbers of every arm: scale, stability at the reference state, fidelity, the state cards
            stabs = {a.name: chain_stability(models[a.name], st) for a in arms}
            std = models["standard"]
            eff_std = std.factor / max(1.0, stabs["standard"]["needed_fraction"])
            for arm in arms:
                pm, nf = models[arm.name], stabs[arm.name]["needed_fraction"]
                base = {"instance": key, "arm": arm.name, "kind": arm.kind, "regime": arm.regime, "split": arm.split or "dwave"}
                lam = stabs[arm.name]["lam_max"]
                append_jsonl(files["diag"], {"test": "arm", **base, "n_qubits": kinds[arm.kind]["static"]["n_qubits"],
                                             "psi_star": kinds[arm.kind]["static"]["psi_star"], "scale": pm.factor,
                                             "scale_vs_std": pm.factor / std.factor, "eff_vs_std": pm.factor / max(1.0, nf) / eff_std,
                                             "margin": (1.0 / lam) if lam > 0 else None, **fidelity(pm, st), **stabs[arm.name]})
                for card in state_cards(pm, st, prof["bench_cards"]):
                    append_jsonl(files["diag"], {"test": "card", **base, **card})

            # the ladder
            total = len(arms) * len(prof["bench_rungs"]) * prof["seeds"]
            count = 0
            for seed in range(prof["seeds"]):
                for arm in arms:
                    for rung in prof["bench_rungs"]:
                        append_jsonl(files["rows"], bench_run(ctx, inst, kinds, arm, models[arm.name], st, rung, seed, prof))
                        count += 1
                    print(f"      seed {seed} {arm.name:<28} {count}/{total} runs")
            append_jsonl(files["done"], {"key": key, "seconds": time.time() - t_inst, "n_runs": count})
        except Exception as exc:                                         # keep going: the failure is part of the data
            print(f"[{n}/{len(grid)}] {key}: FAILED  {type(exc).__name__}: {exc}")
            append_jsonl(files["done"], {"key": key, "error": f"{type(exc).__name__}: {exc}"})


# ------------------------------------------------------------------------------------------ the bench report
def verdict_from_ladder(v: dict, drop_pts: float, low_pts: float = 5.0) -> str:
    """The cause of an arm's result, from its ladder (v = {rung: metric in %}). The largest loss decides, if it is at least
    drop_pts points:  resolution (L3 -> L4: the DAC hurts the same physical model),  chains (L1 -> L3: letting the chains break
    hurts; this includes the difference between sampling one logical spin and sampling its chain),  noise (L4 -> L5: the
    control errors hurt). With no such loss the arm is 'ok', or 'dynamics' when even L1, the landscape with intact chains and
    ideal coefficients, rarely finds the target (the sampler is the limit). L2 is not used: a logical model made of summed
    pieces has a larger energy scale than the physical one, so its dynamics are not comparable with L3 - L5."""
    if any(v.get(r) is None or np.isnan(v[r]) for r in RUNG_ORDER):
        return "incomplete"
    losses = {"resolution": v["L3"] - v["L4"], "chains": v["L1"] - v["L3"], "noise": v["L4"] - v["L5"]}
    name, size = max(losses.items(), key=lambda kv: kv[1])
    if size >= drop_pts:
        return name
    return "dynamics" if v["L1"] < low_pts else "ok"


def _sorted(df: pd.DataFrame, arm_order: list) -> pd.DataFrame:
    """Rows by instance, then by the order the arms were made in (native, scale, stab)."""
    df = df.copy()
    df["arm"] = pd.Categorical(df["arm"], categories=arm_order, ordered=True)
    return df.sort_values(["instance", "arm"]).assign(arm=lambda d: d["arm"].astype(str)).reset_index(drop=True)


def paired_by_regime(R: pd.DataFrame, rungs: list, metric: str) -> pd.DataFrame:
    """Per rung, every arm against the standard-embedding arm of its own regime (R['ref_arm']): in how many instances is the
    seed-mean better / equal / worse, and the median change in points."""
    meta = R.drop_duplicates("arm").set_index("arm")[["regime", "ref_arm"]]
    out = []
    for rung in rungs:
        cells = R[R["rung"] == rung].groupby(["instance", "arm"])[metric].mean().unstack("arm")
        for arm in cells.columns:
            ref = meta.loc[arm, "ref_arm"]
            if arm == ref or ref not in cells:
                continue
            d = (cells[arm] - cells[ref]).dropna()
            if d.empty:
                continue
            out.append({"regime": meta.loc[arm, "regime"], "rung": rung, "arm": arm, "vs": ref, "cells": len(d),
                        "better": int((d > 1e-9).sum()), "equal": int((d.abs() <= 1e-9).sum()), "worse": int((d < -1e-9).sum()),
                        "median_change": float(d.median())})
    return pd.DataFrame(out)


def bench_report(out: Path, prof: dict) -> bool:
    rep = Report(out / "bench_report.txt")
    R = pd.DataFrame(read_jsonl(out / "bench_rows.jsonl"))
    diag = read_jsonl(out / "bench_diag.jsonl")
    A = pd.DataFrame([d for d in diag if d.get("test") == "arm"])
    C = pd.DataFrame([d for d in diag if d.get("test") == "card"])
    if R.empty or A.empty:
        rep.say("no bench results yet: run  run_checks(run_bench=True, ...)")
        return False
    R.to_csv(out / "bench_rows.csv", index=False)

    metric_name = prof["bench_metric"]
    metric = f"raw_{metric_name}"
    rungs = [r for r in RUNG_ORDER if r in set(R["rung"])]
    arm_order = list(R["arm"].drop_duplicates())
    meta = R.drop_duplicates("arm").set_index("arm")[["regime", "ref_arm", "kind"]]
    rep.say(f"=== bench report: {R['instance'].nunique()} instances, {len(arm_order)} arms, rungs {rungs}, {len(R)} runs; "
            f"the success metric is {metric_name} of the RAW reads (chain-resolved, before any descent) ===")
    used_bits = sorted({int(b) for b in R["dac_bits"].dropna()}) if "dac_bits" in R else []
    rep.say(f"   run settings: DAC bits {used_bits or 'none'} (rungs L2, L4, L5), {int(R['n_reads'].max())} reads per run, "
            f"{R['seed'].nunique()} seeds, the embeddings frozen in embeddings.jsonl")
    for r in rungs:
        rep.say(f"   {r}: {RUNG_TEXT[r]}")

    # 1. what each arm programs, no sampler
    cols = ["instance", "arm", "regime", "n_qubits", "psi_star", "scale_vs_std", "needed_fraction", "lam_max", "n_unstable", "eff_vs_std",
            "rank_opt", "n_preferred_infeasible"]
    rep.table(_sorted(A, arm_order)[[c for c in cols if c in A]],
              "1. What each arm programs (no sampler). scale_vs_std = programmed scale / the standard arm's scale. needed_fraction = the bond the "
              "worst chain needs at the reference state / the device's chain limit (> 1: no chain strength can hold it at this scale); lam_max = "
              "how many times stronger the chain bonds would have to be (> 1: some chain breaks at the programmed minimum); n_unstable = chains "
              "that can lower the energy by breaking; eff_vs_std = (scale / max(1, needed_fraction)) relative to the standard, the resolution "
              "the chains can actually support; rank_opt / n_preferred_infeasible = how many states, and how many infeasible ones, the programmed "
              "model puts below the logical optimum (1 / 0 is a faithful landscape)")

    # 2. the ladder
    for m in dict.fromkeys([metric_name, "feasible_pct", "good_pct", "opt_pct"]):
        piv = R.groupby(["instance", "arm", "rung"])[f"raw_{m}"].mean().unstack("rung").reindex(columns=rungs).reset_index()
        rep.table(_sorted(piv, arm_order), f"2. The ladder, {m} (mean over seeds, % of reads). Moving right adds one imperfection; "
                                           f"L1 is what the landscape could give if chains never broke")

    # 3. what costs each arm its result
    piv = R.groupby(["instance", "arm", "rung"])[metric].mean().unstack("rung").reindex(columns=list(RUNG_ORDER)).reset_index()
    piv["resolution"] = piv["L3"] - piv["L4"]
    piv["chains"] = piv["L1"] - piv["L3"]
    piv["noise"] = piv["L4"] - piv["L5"]
    piv["verdict"] = [verdict_from_ladder({r: row[r] for r in RUNG_ORDER}, prof["bench_drop_pts"]) for _, row in piv.iterrows()]
    piv = _sorted(piv, arm_order)
    rep.table(piv, f"3. What costs each arm its result ({metric_name}). resolution = L3 - L4 (DAC), chains = L1 - L3 (free chains), noise = L4 - L5 "
                   f"(control errors); the verdict is the largest loss if it is at least {prof['bench_drop_pts']:g} points, 'ok' if none, "
                   f"'dynamics' if even L1 is below 5 %")
    piv["regime"] = piv["arm"].map(meta["regime"])
    rep.table(pd.crosstab(piv["regime"], piv["verdict"]).reset_index(), "   verdicts per regime (number of arm x instance cells)")

    # 4. ours against the standard, under the same condition
    P = paired_by_regime(R, rungs, metric)
    rep.table(P, f"4. Every arm against the standard-embedding arm of its own regime, per rung ({metric_name}; cells = instances; change in points). "
                 f"native: vs 'standard'; scale: vs std_even at the same scale; stab: vs std_even at the same stability margin")
    if len(P):
        rep.say("   findings: our embeddings against the standard under the same condition")
        ours = P[P["arm"].map(meta["kind"]) != "standard"]
        for regime in ("native", "scale", "stab"):
            for rung in [r for r in ("L1", "L2", "L5") if r in rungs]:
                d = ours[(ours["regime"] == regime) & (ours["rung"] == rung)]
                if len(d):
                    rep.say(f"     {regime:<6} {rung}: better in {int(d['better'].sum())} of {int(d['cells'].sum())} (arm x instance) cells, "
                            f"worse in {int(d['worse'].sum())}, median change {d['median_change'].median():+.1f} points")

    # 5. where the reads of the full emulator go
    L5 = R[R["rung"] == "L5"]
    if len(L5):
        funnel = L5.groupby(["instance", "arm"]).agg(
            intact=("raw_intact_pct", "mean"), feas_intact=("raw_feasible_pct_intact", "mean"), good10=("raw_good10_pct", "mean"),
            opt=("raw_opt_pct", "mean"), hit_best=("raw_hit_best_pct", "mean"), hit_top5=("raw_hit_top5_pct", "mean"),
            hit_inf=("raw_hit_inf_pct", "mean"), lying=("raw_lying_pct", "mean"), unique=("raw_n_unique", "mean"),
            after_good10=("both_good10_pct", "mean"), after_opt=("both_opt_pct", "mean"), after_hit_best=("both_hit_best_pct", "mean")).reset_index()
        rep.table(_sorted(funnel, arm_order), "5. The full emulator (L5), where the reads go. intact = reads with no broken chain, feas_intact = feasible "
                                              "rate among those; opt = feasible reads no costlier than the SA reference; hit_best / hit_top5 / hit_inf = "
                                              "reads that ARE the logical best state / one of the 5 best feasible states / the lowest infeasible state; "
                                              "lying = infeasible reads below the reference energy; unique = distinct states (a collapse onto a few "
                                              "states shows as a small number); after_* = the same after both descents")

    # 6. the reference states one by one
    if len(C):
        ours = [k for k in A["kind"].unique() if k != "standard"]
        names = ["standard"]
        if ours:
            names += [f"{ours[0]}_level@f{prof['bench_f']:g}"] + [f"{ours[0]}_oracle@t{t:g}" for t in prof["bench_taus"]]
        cards = _sorted(C[C["arm"].isin(names)], arm_order)
        cols = ["instance", "arm", "state", "logical_gap", "programmed_gap", "rank_logical", "rank_programmed", "n_unstable_chains", "worst_margin"]
        rep.table(cards[[c for c in cols if c in cards]], "6. The reference states one by one (standard, and the first of our embeddings natively and at each "
                                                           "stability target). gaps = energy above the best state in problem units (logical model, programmed "
                                                           "model with intact chains); rank_* = the rank each model gives the state among these; "
                                                           "n_unstable_chains = chains that break at this state; worst_margin < 0: the chains lose")

    rep.say("\nReading guide:\n"
            "  * L1 against L1: the quality of the landscape each embedding programs, whatever the chains do. If ours is better here and worse at L3, the\n"
            "    loss is the chains (stability), which is the 'if chains did not break we would win' test.\n"
            "  * the stab regime gives every arm the same safety margin, so what differs is the scale the arm keeps: scale_vs_std / eff_vs_std in table 1, and the\n"
            "    L4 / L5 columns of table 2. An arm that wins there has the better resolution at equal stability; one that loses has paid for compression in chains.\n"
            "  * the scale regime gives every arm the same resolution; what differs is the stability that remains (needed_fraction, intact).\n"
            "  * the controls: std_even at x0.33 of the standard's scale must lose through resolution (a lower L4 than at x1); the standard at x1 with\n"
            "    maximal chains is the best the standard embedding can do, and it must equal std_even@f2 when both program the same model.\n"
            "  * L2 is only a rough guide: it samples one logical spin made of summed pieces, whose energy scale is larger than a physical qubit's.\n"
            "  * hit_best and the state cards say where the reads go: a model that is stable and faithful but whose reads miss the best state is a sampler\n"
            "    (dynamics) problem; a best state with n_unstable_chains > 0 can never be the physical minimum.")

    # 7. checks on the data
    rep.say("\n7. Checks on the collected data")
    results = []

    def check(name, cond, detail=""):
        results.append(bool(cond))
        rep.say(f"[{'PASS' if cond else 'FAIL'}] {name}" + (f"   ({detail})" if detail else ""))

    per_inst = R.groupby("instance").size()
    expect = (R.groupby("instance")["arm"].nunique() * len(prof["bench_rungs"]) * prof["seeds"]).reindex(per_inst.index)
    check("every instance has all its runs (arms x rungs x seeds)", bool((per_inst == expect).all()), f"{int((per_inst != expect).sum())} incomplete")
    pct = [c for c in R.columns if c.endswith("_pct") and "excess" not in c and "gap" not in c and c.split("_")[0] in ("raw", "both")]
    check("percentages are percentages: every *_pct column of the reads lies in [0, 100]",
          bool(all(R[c].dropna().between(-1e-9, 100 + 1e-9).all() for c in pct)), f"{len(pct)} columns")
    chain = ["raw_good2_pct", "raw_good5_pct", "raw_good10_pct", "raw_good20_pct", "raw_feasible_pct"]
    check("nesting: opt <= good2 <= good5 <= good10 <= good20 <= feasible in every run",
          bool((R["raw_opt_pct"] <= R["raw_good2_pct"] + 1e-9).all() and all((R[a] <= R[b] + 1e-9).all() for a, b in zip(chain[:-1], chain[1:]))))
    check("the embedded model has exactly the logical energy differences when chains are intact (ideal_err_rel ~ 0)",
          bool((A["ideal_err_rel"] < 1e-6).all()), f"max {A['ideal_err_rel'].max():.2e}")
    emu = R[R["rung"].isin(["L3", "L4", "L5"])][["instance", "arm", "scale_factor"]].merge(A[["instance", "arm", "scale"]], on=["instance", "arm"])
    rel = (emu["scale_factor"] - emu["scale"]).abs() / emu["scale"]
    check("what we program is what the emulator uses: its reported scale factor equals that of the model we computed, in every L3-L5 run",
          len(emu) > 0 and bool((rel < 1e-9).all()), f"{len(emu)} runs, largest relative difference {float(rel.max()) if len(emu) else float('nan'):.1e}")
    sc = A[A["regime"] == "scale"].copy()
    if len(sc):
        sc["target"] = sc["arm"].str.extract(r"@x([0-9.]+)")[0].astype(float)
        off = sc[(sc["scale_vs_std"] - sc["target"]).abs() > 1e-3 * sc["target"]]
        check("scale regime: every arm is programmed at the scale asked for (a multiple of the standard's scale)", len(off) == 0,
              f"{len(sc)} arms" + ("" if off.empty else "; off: " + ", ".join(f"{r.instance} {r.arm} {r.scale_vs_std:.3f}" for r in off.itertuples())))
    orc = A[A["regime"] == "stab"].copy()
    if len(orc):
        orc["tau"] = orc["arm"].str.extract(r"@t([0-9.]+)")[0].astype(float)
        check("stab regime: no chain breaks at the best reference state (the oracle strengths hold)", bool((orc["n_unstable"] == 0).all()),
              f"{len(orc)} arms, unstable chains in total {int(orc['n_unstable'].sum())}")
        check("stab regime: the bonds are stronger than the need in every chain at the best state (lam_max < 1)", bool((orc["lam_max"] < 1.0).all()),
              f"worst lam_max {float(orc['lam_max'].max()):.3f}")
        ratio = orc["lam_max"] / orc["tau"]
        rep.say(f"   information: the margin designed (lam_max = tau) against the margin that survives the DAC, lam_max / tau: median {float(ratio.median()):.2f}, "
                f"worst {float(ratio.max()):.2f} (> 1: rounding of the pieces and bonds has eaten part of the margin; large at small scales)")
    rep.say(f"\n{sum(results)} of {len(results)} checks passed")
    rep.save()
    return all(results)


# ================================================================================================ unit checks
def _unit_checks() -> bool:
    """Checks of the bench's own functions on hand-made cases (no emulator, seconds)."""
    results = []

    def check(name, cond):
        results.append(bool(cond))
        print(f"[{'PASS' if cond else 'FAIL'}] {name}")

    # the regimes' strengths
    check("margin_strengths: need / tau, never below floor * psi",
          np.allclose(margin_strengths([0.0, 0.5, 2.0], 1.0, 0.5), [1.0, 1.0, 4.0]) and np.allclose(margin_strengths([0.0, 0.5, 2.0], 1.0, 0.5, 0.5), [0.5, 1.0, 4.0]))
    check("scale_strength: strength * scale = the chain limit", abs(scale_strength(2.0, 0.25) * 0.25 - 2.0) < 1e-12)

    # the ladder's verdict
    check("verdict: a loss at L3 is 'chains'", verdict_from_ladder(dict(L1=60, L2=58, L3=10, L4=9, L5=8), 3.0) == "chains")
    check("verdict: a loss between L3 and L4 is 'resolution'", verdict_from_ladder(dict(L1=60, L2=20, L3=55, L4=18, L5=17), 3.0) == "resolution")
    check("verdict: a loss at L5 is 'noise'", verdict_from_ladder(dict(L1=50, L2=50, L3=49, L4=48, L5=10), 3.0) == "noise")
    check("verdict: no loss is 'ok', no success anywhere is 'dynamics', a missing rung is 'incomplete'",
          verdict_from_ladder(dict(L1=50, L2=50, L3=50, L4=49, L5=49), 3.0) == "ok" and verdict_from_ladder(dict(L1=1, L2=1, L3=1, L4=1, L5=1), 3.0) == "dynamics"
          and verdict_from_ladder(dict(L1=50, L2=50, L3=50, L4=49, L5=float("nan")), 3.0) == "incomplete")

    # the settings
    check("settings: every profile key is documented in SETTING_HELP and both profiles have the same keys",
          set(PROFILES["quick"]) == set(PROFILES["full"]) == set(SETTING_HELP))

    # the arms
    _, prof = make_profile(False, {})
    arms = bench_arms({"standard": None, "pipeline_s3": None}, prof)
    names = [a.name for a in arms]
    check("bench arms: 4 native + 4 scale (incl. the control) + 6 stab = 14, all names and keys distinct per embedding",
          len(arms) == 14 and len(set(names)) == 14 and len({(a.kind, a.key) for a in arms}) == 14)
    check("bench arms: every arm has a reference arm of its regime that exists",
          all(reference_arm(a) in names for a in arms))

    # a chain of two qubits (a) and one qubit (b): h = (0.5, 0.1, 0), problem coupler q0-q2 = 0.2, chain coupler q0-q1 = -bond
    def model(bond):
        ar = IsingArrays(labels=[0, 1, 2], h=np.array([0.5, 0.1, 0.0]), rows=np.array([0, 0]), cols=np.array([1, 2]), J=np.array([-bond, 0.2]))
        own = np.array([0, 0, 1])
        return ProgrammedModel(None, ["a", "b"], own, ar, ar, 1.0, own[ar.rows] == own[ar.cols], 2.0), ar

    st = StateSet(["a", "b"], np.array([[1, -1]], dtype=np.int8), np.array([0.0]), np.array([True]), np.array(["best"]))
    strong, _ = model(1.0)
    weak, _ = model(0.1)
    sa, sb = chain_stability(strong, st, vectors=True), chain_stability(weak, st, vectors=True)
    # flipping q0 alone gains 2 * s0 * (h0 + J02 * s2) = 2 * (0.5 - 0.2) = 0.6 and cuts one bond (2 * bond): need = 0.3; flipping q1: 0.1
    check("chain need by hand: 0.3, independent of the bond strength", abs(sa["need_vec"][0] - 0.3) < 1e-9 and abs(sb["need_vec"][0] - 0.3) < 1e-9)
    check("chain stability by hand: bond 1.0 holds, bond 0.1 breaks", sa["n_unstable"] == 0 and sb["n_unstable"] == 1 and sa["chain_vars"] == [0])

    # the logical model that intact chains present: field 0.5 + 0.1, coupling 0.2
    eff = effective_logical(strong.ideal, strong)
    check("effective logical model by hand: h = (0.6, 0), one coupling 0.2 between a and b",
          np.allclose(eff.h, [0.6, 0.0]) and eff.J.shape == (1,) and abs(eff.J[0] - 0.2) < 1e-12)

    # where the reads land
    states = StateSet(["a", "b"], np.array([[1, 1], [1, -1], [-1, -1]], dtype=np.int8), np.zeros(3), np.array([True, True, False]),
                      np.array(["best", "top", "infeasible"]))
    ss = dimod.SampleSet.from_samples([{"a": 1, "b": 1}, {"a": 1, "b": 0}, {"a": 0, "b": 0}, {"a": 0, "b": 1}], energy=[0, 0, 0, 0],
                                       vartype="BINARY", num_occurrences=[5, 3, 1, 1])
    hit = hits_on_states(ss, states, "raw")
    check("reads on the reference states by hand: best 50 %, best or top 80 %, lowest infeasible 10 %",
          abs(hit["raw_hit_best_pct"] - 50.0) < 1e-9 and abs(hit["raw_hit_top5_pct"] - 80.0) < 1e-9 and abs(hit["raw_hit_inf_pct"] - 10.0) < 1e-9)
    print(f"\n{sum(results)} of {len(results)} unit checks passed")
    return all(results)


# =========================================================================================== run_checks
def run_checks(full: bool = False, run_main: bool = False, run_diagnostics_: bool = False, resume: bool = True,
               report_main: bool = False, report_diagnostics: bool = False, diag_sampling: bool = True,
               run_bench: bool = False, report_bench: bool = False, unit_checks: bool = False, **overrides) -> None:
    """Everything this file can do, each part switched by a True / False argument (all are off unless you switch them on).

    full                 False: the quick profile (one small instance, minutes). True: the full grid (hours).
    unit_checks          the bench's own functions on hand-made cases (no emulator, seconds)
    run_bench            the bench: frozen embeddings, three regimes, the ladder L1..L5, the reference states
                         (appends to out/<profile>/bench_rows.jsonl; embeddings are read from / saved to embeddings.jsonl)
    report_bench         print and save the bench report (out/<profile>/bench_report.txt) from the saved files
    run_main             run the earlier emulator grid (arms x samplers x DAC bits x seeds); appends to out/<profile>/rows.jsonl
    run_diagnostics_     run the earlier diagnostics (fidelity, chain stability, temperature, sweeps, logical-only scale);
                         they study the embeddings saved by the main run, so run_main must have been run for this profile
    resume               True: skip instances that are already finished (main run and bench). False: delete the earlier results of
                         the parts that are run (needed after the arms or the metric columns change); saved embeddings are kept
    diag_sampling        False: the diagnostics skip the tests that run the sampler (temperature, sweeps, logical-only)
    report_main          print and save the main report from the saved files
    report_diagnostics   print and save the diagnostics report from the saved files
    overrides            any profile key, e.g. run_checks(seeds=5, cases=("case5", "case14"), bench_taus=(0.5,))"""
    profile, prof = make_profile(full, overrides)
    out = HERE / "out" / profile
    if unit_checks:
        _unit_checks()
    if run_bench:
        execute_bench(profile, prof, out, resume)
    if report_bench:
        bench_report(out, prof)
    if run_main:
        run(profile, prof, out, resume)
    if run_diagnostics_:
        run_diagnostics(profile, prof, out, sampling=diag_sampling)
    if report_main:
        report(out, prof)
    if report_diagnostics:
        diagnose_report(out, prof)


if __name__ == "__main__":
    # ---- 1. WHICH PROFILE ----------------------------------------------------------------------------------------------
    # False: quick (one small instance, minutes); True: full (hours). Results and the frozen embeddings live in out/<profile>/,
    # so keep the same profile (and keep resume=True after the first run) to keep the embeddings frozen.
    FULL = False

    # ---- 2. WHAT TO DO (each True / False) -----------------------------------------------------------------------------
    STEPS = dict(
        unit_checks=False,          # the bench's own functions on hand-made cases (seconds)
        run_bench=True,             # the controlled bench: regimes x ladder L1..L5 x reference states
        report_bench=True,          # print and save the bench report from the saved files
        run_main=False,             # the earlier emulator grid (arms x samplers x DAC bits x seeds)
        report_main=False,          # its report
        run_diagnostics_=False,     # the earlier diagnostics (needs run_main done once for this profile)
        report_diagnostics=False,   # their report
        diag_sampling=True,         # diagnostics: False skips the tests that run the sampler
        resume=False,               # False: start the parts that run from scratch (embeddings are kept); True: continue / skip finished
    )

    # ---- 3. SETTINGS: every profile key; uncomment a line to change it. Values shown = the quick profile's ----------------
    SETTINGS = dict(
        # emulator
        seeds=4, num_reads=1000, dac_bits=(5,),             # <- active (the bench uses the FIRST dac_bits entry only)
        # num_sweeps=1000, reads_per_programming=100, ice_sigma_h=0.01, ice_sigma_j=0.01, samplers=("sa",),
        # instances
        # cases=("case5",), formulations=("dc_ptdf",), encodings=("radix",), mw_precisions=(10.0,),
        # bench
        # bench_f=2.0, bench_taus=(0.7, 0.3), bench_scale_mults=(1.0,), bench_control_mults=(0.33,), bench_floor=1.0,
        # bench_rungs=("L1", "L2", "L3", "L4", "L5"), bench_metric="good10_pct", bench_drop_pts=3.0, bench_cards=5,
        # reference and read quality
        # sa_reads=200, sa_sweeps=5000, good_tol_pct=2.0, max_logical=400,
        # embeddings (only matter when they are built, i.e. the first run of a profile)
        # methods=("pipeline",), slacks=(3,), embed_time=15.0, embed_seeds=1, embed_workers=1, n_pool=6, clique_variants=1, region=800,
        # std_methods=("clique", "minorminer"), std_seeds=(0, 1, 2), std_timeout=60.0, relative_chain_multiplier=1.0,
        # hardware
        # zephyr_m=12, zephyr_t=4,
        # earlier main run and diagnostics
        # f_values=(1.0,), alphas=(0.5, 1.0), diag_alphas=(0.25, 0.35, 0.5, 0.7, 1.0), diag_f_values=(1.0, 1.5, 2.0),
        # diag_topk=40, diag_random=60, diag_temp_mults=(0.25, 1.0, 4.0), diag_sweeps=(1000, 8000),
        # diag_logical_mults=(0.25, 0.5, 1.0, 2.0, 4.0), diag_seeds=2,
    )

    show_settings(FULL, SETTINGS)       # prints every key, its value now, the other profile's value, and what it does
    print()
    run_checks(full=FULL, **STEPS, **SETTINGS)