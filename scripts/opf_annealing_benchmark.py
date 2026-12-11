###############################################################################################################
#                                           SETUP
###############################################################################################################
import copy
import datetime
import glob
import hashlib
import importlib.metadata as md
import inspect
import json
import math
import os
import platform
import sys
import time
import traceback
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import pandapower.networks as pn
from scipy.stats import binomtest

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from homemade_grids.small_grids import extract_network_info

from solvers.classical_ip_solver import ClassicalIPSolver
from solvers.simulated_annealing_solver import SimulatedAnnealingSolver
from solvers.exact_discrete_solver import ExactDiscreteSolver
from solvers.emulated_qpu_solver import EmulatedQPUSolver
from solvers.qubo_formulator import FormulationConfig, QuboFormulator
from solvers.simulated_quantum_annealing.emulator import EmulatedQPU
from solvers.simulated_quantum_annealing.s1_hardware import Hardware, ProgrammingConfig, Schedule, DEFAULT_SCHEDULE_CSV
from solvers.simulated_quantum_annealing.s3_samplers import SAFreezeout

# Seeds for every stochastic step (logical SA, emulated QPU) when run_pipeline gets neither seed nor seeds.
# Classical IP and the exact discrete solver are deterministic and run once.
DEFAULT_SEEDS = [271, 314, 2, 18112003, 1444]

# Packages whose versions are recorded in signatures and reports.
_PKGS = ("numpy", "scipy", "pandas", "pandapower", "dimod", "dwave-samplers", "dwave-system",
         "dwave-networkx", "minorminer")

# Scratch files that must not invalidate the cache when edited.
_FINGERPRINT_IGNORE = {"temp.py", "demonstration.py"}

# Pipeline layout:
#   1. Classical IP    continuous optimum (ground truth)
#   2. Discrete exact  exact optimum of the discretised problem
#   3. Logical SA      classical annealing on the QUBO, no hardware effects   (once per seed)
#   4. Emulated QPU    hardware-aware emulation                              (once per seed)
# Compare the strict discrete reference to the continuous optimum, then compare sampled dispatches on the same grid.


###############################################################################################################
#                                           Files, JSON, hashes
###############################################################################################################

def _json_default(o):
    """One encoder for saving AND hashing. Unknown objects fall back to their provenance(), attributes, or repr."""
    if isinstance(o, np.generic): return o.item()
    if isinstance(o, np.ndarray): return o.tolist()
    if isinstance(o, (set, frozenset)): return sorted(o, key=str)
    prov = getattr(o, "provenance", None)
    if callable(prov):
        try:
            return {"__provenance__": type(o).__name__, "data": prov()}
        except Exception:
            pass
    if callable(o): return {"__callable__": getattr(o, "__qualname__", repr(o))}
    if hasattr(o, "__dict__"):
        return {"__type__": type(o).__name__, **{k: v for k, v in vars(o).items() if not k.startswith("_")}}
    return repr(o)


def _dumps(o, **kw):
    return json.dumps(o, default=_json_default, sort_keys=True, **kw)


def jsonable(o):
    return json.loads(_dumps(o))


def config_hash(signature: dict) -> str:
    return hashlib.sha1(_dumps(signature).encode()).hexdigest()[:12]


def save_payload(data: dict, filepath: str):
    """Writes through a temporary file so an interrupted save never leaves a half-written file."""
    os.makedirs(os.path.dirname(filepath) or ".", exist_ok=True)
    tmp = filepath + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=4, default=_json_default)
    os.replace(tmp, filepath)


def load_payload(filepath: str) -> dict:
    with open(filepath, "r", encoding="utf-8") as f:
        return json.load(f)


def network_fingerprint(net) -> str:
    """Short hash of everything in a pandapower network that defines the OPF problem."""
    try:
        parts = {n: getattr(net, n).to_json(orient="split", double_precision=9)
                 for n in ("bus", "line", "trafo", "load", "gen", "sgen", "ext_grid", "shunt", "switch", "poly_cost", "pwl_cost")
                 if getattr(net, n, None) is not None and len(getattr(net, n))}
        parts["sn_mva"], parts["f_hz"] = float(net.sn_mva), float(net.f_hz)
        return config_hash(parts)
    except Exception:
        return "fingerprint-unavailable"


def _versions():
    out = {}
    for p in _PKGS:
        try:
            out[p] = md.version(p)
        except Exception:
            pass
    return out


def code_fingerprint(cls) -> dict:
    """Hash solver sources and benchmark wiring, including the emulator components and schedule."""
    try:
        files = {os.path.abspath(__file__)}
        for c in cls.__mro__:
            f = inspect.getsourcefile(sys.modules[c.__module__]) if c is not object and c.__module__ in sys.modules else None
            if f:
                files.add(os.path.abspath(f))
        own = inspect.getsourcefile(sys.modules[cls.__module__])
        files |= {os.path.abspath(p) for p in glob.glob(os.path.join(os.path.dirname(own), "*.py"))}
        if cls is EmulatedQPUSolver:
            directory = Path(inspect.getfile(EmulatedQPU)).parent
            files.update(str(path) for path in directory.glob("*.py"))
            files.add(str(Path(DEFAULT_SCHEDULE_CSV).resolve()))
        files = sorted(f for f in files if os.path.basename(f) not in _FINGERPRINT_IGNORE)
        h = hashlib.sha1()
        for f in files:
            h.update(os.path.basename(f).encode())
            h.update(Path(f).read_bytes())
        return {"hash": h.hexdigest()[:10], "files": [os.path.basename(f) for f in files]}
    except Exception as exc:
        return {"hash": "unavailable", "files": [], "error": repr(exc)}


###############################################################################################################
#                                           Resolved configuration
###############################################################################################################
# Combine solver constructor defaults with the shared formulator dataclass for reports and cache keys.

_REQUIRED = "<required>"


def resolve_config(cls, cfg: dict, label: str):
    """Returns (resolved, explicitly_set_names)."""
    params = {}
    chain = [c for c in cls.__mro__ if c is not object and "__init__" in vars(c)]
    for c in chain:
        for name, p in inspect.signature(c.__init__).parameters.items():
            if name == "self" or p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD):
                continue
            params.setdefault(name, _REQUIRED if p.default is p.empty else p.default)
    if issubclass(cls, QuboFormulator):
        params.update(asdict(FormulationConfig()))
    unknown = sorted(set(cfg) - set(params))
    if unknown:
        raise ValueError(f"{label}: {cls.__name__} does not accept {unknown}. Accepted: {sorted(params)}")
    resolved = {**params, **cfg}
    if issubclass(cls, QuboFormulator) and resolved["feasibility_tol_mw"] is None:
        resolved["feasibility_tol_mw"] = resolved["mw_precision"]
    return resolved, sorted(cfg)


def print_config(title, resolved, explicit, seed_note=None):
    print(f"\n--- {title}  ('*' = written in our config, otherwise class default) ---")
    for k, v in resolved.items():
        txt = repr(seed_note if (k == "seed" and seed_note) else v)
        print(f"  {'*' if k in explicit else ' '} {k} = {txt if len(txt) <= 100 else txt[:97] + '...'}")


###############################################################################################################
#                                           Payload access
###############################################################################################################

def _opf(p): return (p or {}).get("opf_results") or {}
def _solution(p): return _opf(p).get("solution") or {}
def _metadata(p): return _opf(p).get("metadata") or {}
def _cost(p): return _solution(p).get("cost_eur_per_hr")
def _status(p): return str(_metadata(p).get("status", "Failed"))
def _feas(p): return ((_solution(p).get("grid_state") or {}).get("feasibility")) or {}


def _usable(p):
    """A cost worth comparing (not failed, not infeasible, not a placeholder)."""
    return _cost(p) is not None and not _status(p).startswith(("Failed", "Infeasible", "Not implemented"))


def _gap(cost, ref):
    return None if cost is None or not ref else 100.0 * (cost - ref) / abs(ref)


def _fmt(v, spec):
    return format(v, spec) if isinstance(v, (int, float)) and not isinstance(v, bool) else "N/A"


def _stage_quality(meta):
    """(stage_quality, stats dict) from sampler_stats or solver_stats, whichever holds it."""
    alg = meta.get("algorithmic_metrics") or {}
    for k in ("sampler_stats", "solver_stats"):
        if (alg.get(k) or {}).get("stage_quality"):
            return alg[k]["stage_quality"], alg[k]
    return {}, (alg.get("sampler_stats") or alg.get("solver_stats") or {})


def _chain_break(stats):
    return stats.get("mean_chain_break_fraction_raw", stats.get("mean_chain_break_fraction"))


def _slack_total(sol):
    vals = [d.get("p_mw") if isinstance(d, dict) else d for d in (sol.get("slack_dispatch_mw") or {}).values()]
    vals = [v for v in vals if isinstance(v, (int, float))]
    return sum(vals) if vals else None


###############################################################################################################
#                                           Cache and steps
###############################################################################################################

def _empty_solution(feasible):
    return {"cost_eur_per_hr": None, "generator_dispatch_mw": {}, "static_generator_dispatch_mw": {},
            "slack_dispatch_mw": {},
            "grid_state": {"max_line_loading_percent": None, "max_voltage_pu": None, "min_voltage_pu": None,
                           "feasibility": {"is_feasible": feasible, "line_flows_mw": {}}}}


def _stub_payload(problem_parameters, label, status, feasible, **extra):
    """In-memory stand-in for a step that is not implemented or failed. Never saved, so it is retried next run."""
    return {"problem_parameters": problem_parameters,
            "opf_results": {"solution": _empty_solution(feasible),
                            "metadata": {"status": status, "solver_name": label,
                                         "execution_time_seconds": {"total": 0.0}, **extra}}}


def _try_cache(filename, sig_hash, policy, label):
    """"match": reuse only if the stored signature equals the current one; "any": reuse any file with this
    (hashed) name; "off": never. Failed and placeholder payloads are never reused."""
    if policy == "off" or not os.path.exists(filename):
        return None
    try:
        payload = load_payload(filename)
    except Exception as exc:
        print(f"[Cache Miss] {label}: {filename} unreadable ({type(exc).__name__}); re-running")
        return None
    if _status(payload).startswith(("Failed", "Not implemented")):
        print(f"[Cache Miss] {label}: stored status is '{_status(payload)[:50]}'; re-running")
        return None
    if policy == "any" or (payload.get("run_config") or {}).get("signature_hash") == sig_hash:
        print(f"[Cache Hit] {label}: {filename}")
        return payload
    print(f"[Cache Miss] {label}: signature differs; re-running and overwriting {filename}")
    return None


def _run_step(label, output_dir, stem, signature, problem_parameters, solve_fn, cache, *, seed=None, tag=None):
    """name from hash -> cache check -> solve -> save. solve_fn() returns (solution, metadata).
    Returns (payload, filename or None when nothing was saved)."""
    sig_hash = config_hash(signature)
    filename = os.path.join(output_dir, f"{stem}_h{sig_hash[:8]}" + (f"_seed{seed}" if seed is not None else "")
                            + (f"_{tag}" if tag else "") + ".json")
    cached = _try_cache(filename, sig_hash, cache, label)
    if cached is not None:
        return cached, filename
    t0 = time.time()
    try:
        solution, metadata = solve_fn()
    except NotImplementedError as exc:
        print(f"[Placeholder] {label}: not implemented yet ({exc})")
        return _stub_payload(problem_parameters, label, "Not implemented (placeholder)", None, note=str(exc)), None
    except Exception as exc:
        print(f"[Error] {label} raised {type(exc).__name__}: {exc}  (nothing saved; the next run retries)")
        traceback.print_exc()
        return _stub_payload(problem_parameters, label, f"Failed: {exc}", False, error=f"{type(exc).__name__}: {exc}"), None
    payload = {"problem_parameters": problem_parameters,
               "opf_results": {"solution": solution, "metadata": metadata},
               "run_config": {"signature_hash": sig_hash, "signature": jsonable(signature),
                              "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")}}
    save_payload(payload, filename)
    print(f"{label} time: {time.time() - t0:.2f} s  -> {filename}")
    return payload, filename


###############################################################################################################
#                                           Settings audit
###############################################################################################################
# Looks for each requested setting (same name, or a known alias) anywhere in the payload metadata.
# Found but different -> mismatch (the solver used something else: a module bug). Not found -> not reported.

_ALIASES = {"num_sweeps": ("num_sweeps_per_read",), "num_reads": ("num_reads_requested",),
            "feasibility_tol_mw": ("tolerance_mw",), "postprocess": ("selected_stage",),
            "seed": ("explicit_seed",)}


def _flatten(o, out=None, depth=0):
    out = {} if out is None else out
    if depth <= 8 and isinstance(o, dict):
        for k, v in o.items():
            out.setdefault(str(k), []).append(v)
            _flatten(v, out, depth + 1)
    return out


def _same(a, b):
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12)
    return _dumps(a) == _dumps(b)


def audit_settings(resolved, payload):
    flat = _flatten(_metadata(payload))
    bad, missing = [], []
    for name, want in resolved.items():
        if want is None or want == _REQUIRED:                  # None = "auto": the resolved value lives in the solver
            continue
        found = [v for n in (name,) + _ALIASES.get(name, ()) for v in flat.get(n, [])]
        if not found:
            missing.append(name)
        elif not any(_same(want, v) for v in found):
            bad.append({"setting": name, "requested": want, "reported": found[:3]})
    return {"mismatched": bad, "not_reported": missing}


def print_audit(audits):
    print("\n" + " SETTINGS AUDIT ".center(110, "="))
    bad = {k: a["mismatched"] for k, a in audits.items() if a["mismatched"]}
    for label, items in bad.items():
        for b in items:
            print(f"MISMATCH {label}: {b['setting']} requested {b['requested']!r}, reported {b['reported']!r}")
    if not bad:
        print("No mismatches between requested and reported settings.")
    never = sorted({n for a in audits.values() for n in a["not_reported"]})
    print("Settings missing from at least one applicable solver report: " + (", ".join(never) or "none"))


###############################################################################################################
#                                           Statistics and performance report
###############################################################################################################

def _stats(vals):
    s = pd.Series([v for v in vals if isinstance(v, (int, float)) and not isinstance(v, bool)], dtype=float)
    if s.empty:
        return {"n": 0, "mean": None, "sd": None, "min": None, "max": None}
    return {"n": int(s.count()), "mean": s.mean(), "sd": s.std(ddof=1) if len(s) > 1 else 0.0, "min": s.min(), "max": s.max()}


def _wilson(k, n):
    if not n:
        return None
    ci = binomtest(int(k), int(n)).proportion_ci(confidence_level=0.95, method="wilson")
    return [round(100 * ci.low, 2), round(100 * ci.high, 2)]


def _lean_record(seed, payload, filename):
    """The useful part of one run. The full payload stays in its own per-seed file."""
    sol, meta, feas = _solution(payload), _metadata(payload), _feas(payload)
    stq, stats = _stage_quality(meta)
    emulator = meta.get("emulator") or {}
    return {
        "seed": seed, "file": os.path.basename(filename) if filename else None,
        "status": _status(payload), "usable": _usable(payload),
        "cost_eur_per_hr": _cost(payload), "is_feasible": feas.get("is_feasible"),
        "tolerance_mw": feas.get("tolerance_mw"), "raw_imbalance_mw": feas.get("raw_imbalance_mw"),
        "max_line_violation_mw": feas.get("max_line_violation_mw"),
        "max_line_loading_percent": (sol.get("grid_state") or {}).get("max_line_loading_percent"),
        "dispatch_mw": {k: sol.get(k) for k in ("generator_dispatch_mw", "static_generator_dispatch_mw", "slack_dispatch_mw")},
        "time_s": (meta.get("execution_time_seconds") or {}).get("total"),
        "stage_quality": stq, "chain_break_fraction_raw": _chain_break(stats),
        "sampler_stats": {k: v for k, v in stats.items() if k != "stage_quality"},
        "hardware_metrics": meta.get("hardware_metrics"),
        "embedding_exploration": emulator.get("embedding_search"),
        "emulator_digest": {k: emulator[k] for k in ("scale_min", "scale_max", "num_programming_cycles") if k in emulator} or None}


def _group_summary(title, runs, resolved, formulator_keys, refs):
    """runs = {seed: (payload, filename)} -> per-run records + averages over seeds."""
    recs = [_lean_record(s, p, f) for s, (p, f) in runs.items()]
    ok = [r for r in recs if r["usable"]]
    costs = [r["cost_eur_per_hr"] for r in ok]
    stages = {}
    for st in ("raw", "final"):
        q = [(r["stage_quality"] or {}).get(st) or {} for r in recs]
        k, n = sum(x.get("n_feasible") or 0 for x in q), sum(x.get("n_reads") or 0 for x in q)
        stages[st] = {"feasible_pct_over_runs": _stats([x.get("feasible_pct") for x in q]),
                      "pooled": {"n_feasible": k, "n_reads": n, "feasible_pct": round(100 * k / n, 3) if n else None,
                                 "wilson95_pct": _wilson(k, n)}}
    first = next(iter(runs.values()))[0]
    return {
        "title": title,
        "solver_settings": {k: v for k, v in resolved.items() if k not in formulator_keys and k != "seed"},
        "module_constants": (_metadata(first).get("emulator") or {}).get("provenance"),     # None for logical SA
        "average": {
            "n_runs": len(recs), "n_usable": len(ok), "n_feasible": sum(r["is_feasible"] is True for r in recs),
            "cost_eur_per_hr": _stats(costs),
            "gap_vs_ip_pct": _stats([_gap(c, refs["classical_ip_cost"]) for c in costs]),
            "gap_vs_exact_pct": _stats([_gap(c, refs["discrete_exact_cost"]) for c in costs]),
            "raw_imbalance_mw": _stats([r["raw_imbalance_mw"] for r in ok]),
            "max_line_violation_mw": _stats([r["max_line_violation_mw"] for r in ok]),
            "chain_break_fraction_raw": _stats([r["chain_break_fraction_raw"] for r in recs]),
            "time_s": _stats([r["time_s"] for r in recs]),
            "stages": stages,
            "distinct_hardware_footprints": len({_dumps(r["hardware_metrics"]) for r in recs if r["hardware_metrics"]})},
        "runs": recs}


def print_seed_aggregate(groups):
    """Mean +- SD over seeds, from the same numbers that go into the performance report."""
    print("-" * 110 + "\n" + " AGGREGATE OVER SEEDS ".center(110, "-") + "\n" + "-" * 110)
    ms = lambda d: "N/A" if not d["n"] else f"{d['mean']:.1f} +- {d['sd']:.1f}"
    rows = []
    for g in groups:
        a = g["average"]
        rows.append({"Solver": g["title"], "Runs": a["n_runs"], "Runs feasible": a["n_feasible"],
                     "Cost mean": _fmt(a["cost_eur_per_hr"]["mean"], ".2f"), "Cost SD": _fmt(a["cost_eur_per_hr"]["sd"], ".2f"),
                     "Cost min": _fmt(a["cost_eur_per_hr"]["min"], ".2f"), "Cost max": _fmt(a["cost_eur_per_hr"]["max"], ".2f"),
                     "Raw feas% (mean+-SD)": ms(a["stages"]["raw"]["feasible_pct_over_runs"]),
                     "Final feas% (mean+-SD)": ms(a["stages"]["final"]["feasible_pct_over_runs"])})
    print(pd.DataFrame(rows).to_string(index=False) + "\n")


def save_performance_report(output_dir, grid_name, net_id, seeds, pipeline, formulator_resolved, payloads, groups, hash_basis, tag):
    ex = next(p for k, p in payloads.items() if k.startswith("Discrete Exact"))
    ip = next(p for k, p in payloads.items() if k.startswith("Classical IP"))
    comp = next((c for p in payloads.values() if (c := _metadata(p).get("problem_complexity")) and "quantum_domain_qubo" in c), {})
    ghash = config_hash({**hash_basis, "seeds": list(seeds)})
    report = {
        "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "grid": grid_name, "network_fingerprint": net_id, "seeds": list(seeds), "pipeline": pipeline,
        "formulator_settings": formulator_resolved,
        "problem": comp,
        "references": {
            "classical_ip": {"status": _status(ip), "cost_eur_per_hr": _cost(ip)},
            "discrete_exact_primary": {"status": _status(ex), "cost_eur_per_hr": _cost(ex),
                                       "feasibility": {k: v for k, v in _feas(ex).items() if k not in ("line_flows_mw", "bus_angles_rad")}},
            "discrete_exact_strict": ((_metadata(ex).get("algorithmic_metrics") or {}).get("solver_stats") or {}).get("strict_reference")},
        "groups": groups}

    path = os.path.join(output_dir, f"run_performance_report_{tag}_h{ghash[:8]}.json")
    save_payload(report, path)
    print(f"Performance report: {path}")
    return path


###############################################################################################################
#                                           Console summary tables
###############################################################################################################

def print_execution_summary(payloads: dict, config: dict = None):
    print("\n" + " PIPELINE EXECUTION SUMMARY ".center(110, "="))
    ref_ip = next((_cost(p) for k, p in payloads.items() if k.startswith("Classical IP") and _usable(p)), None)
    ref_ex = next((_cost(p) for k, p in payloads.items() if k.startswith("Discrete Exact") and _usable(p)), None)

    rows_perf, rows_feas, rows_hw = [], [], []
    for name, payload in payloads.items():
        sol, meta, feas = _solution(payload), _metadata(payload), _feas(payload)
        cost, status, usable = _cost(payload), _status(payload), _usable(payload)
        is_ip, is_ex = name.startswith("Classical IP"), name.startswith("Discrete Exact")
        ok = feas.get("is_feasible")

        rows_perf.append({
            "Solver": name, "OPF Status": status if len(status) <= 38 else status[:35] + "...",
            "Feasible": "N/A" if ok is None else ("yes" if ok else "no"),
            "Cost (EUR/hr)": _fmt(cost, ".2f"),
            "Gap vs IP (%)": "-" if is_ip else (_fmt(_gap(cost, ref_ip), "+.2f") if usable else "N/A"),
            "Gap vs Exact (%)": "-" if is_ex else (_fmt(_gap(cost, ref_ex), "+.2f") if usable else "N/A"),
            "Slack (MW)": _fmt(_slack_total(sol), ".2f"),
            "Max Load (%)": _fmt((sol.get("grid_state") or {}).get("max_line_loading_percent"), ".2f"),
            "Time (s)": round((meta.get("execution_time_seconds") or {}).get("total", 0.0), 4)})
        rows_feas.append({
            "Solver": name, "Tol (MW)": _fmt(feas.get("tolerance_mw"), ".3g"),
            "Raw imbalance (MW)": _fmt(feas.get("raw_imbalance_mw"), "+.3f"),
            "Max line viol (MW)": _fmt(feas.get("max_line_violation_mw"), ".3f"),
            "Gen (MW)": _fmt(feas.get("total_generation_mw"), ".2f"), "Load (MW)": _fmt(feas.get("total_load_mw"), ".2f")})
        if not is_ip:
            comp, hw = meta.get("problem_complexity") or {}, meta.get("hardware_metrics") or {}
            stq, stats = _stage_quality(meta)
            qd = comp.get("quantum_domain_qubo") or {}
            dr = comp.get("coefficient_statistics", {}).get("ising", {}).get("combined", {}).get("range")
            emu = meta.get("emulator") or {}
            pct = lambda v, s: "N/A" if v is None else format(v, s) + "%"
            cb = _chain_break(stats)
            rows_hw.append({
                "Solver": name, "Form": comp.get("formulation", "N/A"), "Enc": comp.get("encoding", "N/A"),
                "Prec": (config or {}).get("mw_precision", "N/A"),
                "L-Qubits": qd.get("total_logical_qubits", "N/A"),
                "P-Qubits": hw.get("physical_qubits", "N/A"), "Max-Chain": hw.get("max_chain_length", "N/A"),
                "Density": pct(qd.get("density_percent"), ".1f"), "Dyn-Range": _fmt(dr, ",.1f"),
                "Min scale": _fmt(emu.get("scale_min"), ".3g"), "Max scale": _fmt(emu.get("scale_max"), ".3g"),
                "Chain-Break": pct(None if cb is None else cb * 100, ".3f"),
                "Raw Feas%": _fmt((stq.get("raw") or {}).get("feasible_pct"), ".1f"),
                "Final Feas%": _fmt((stq.get("final") or {}).get("feasible_pct"), ".1f"),
                "Stage": stats.get("selected_stage", "N/A")})

    print(pd.DataFrame(rows_perf).to_string(index=False))
    print("  (gaps compare cost only: a negative gap is not an improvement when the tolerance is large, see below)")
    print("\n" + " FEASIBILITY OF THE REPORTED SOLUTION ".center(110, "-"))
    print(pd.DataFrame(rows_feas).to_string(index=False))
    for name, payload in payloads.items():
        strict = (((_metadata(payload).get("algorithmic_metrics") or {}).get("solver_stats") or {}).get("strict_reference"))
        if name.startswith("Discrete Exact") and strict is not None:
            print(f"  {name} strict reference: {strict.get('verdict')}, cost = {_fmt(strict.get('decoded_cost'), '.2f')} EUR/h")
    print("\n" + " QUBO COMPLEXITY & HARDWARE METRICS ".center(110, "-"))
    print(pd.DataFrame(rows_hw).to_string(index=False) if rows_hw else "No QUBO solvers executed.")
    print("=" * 110 + "\n")


###############################################################################################################
#                                           Runner
###############################################################################################################

def _grid_name(info, net):
    name = str(info.get("network_name") or getattr(net, "name", None) or "").strip().replace(" ", "_").replace("/", "_").lower()
    if not name:
        print("[Warning] no network name found: using the folder 'unknown_grid' (file names still carry the config hash)")
        name = "unknown_grid"
    return name

def config_tag(cfg):
    """P10R = formulation (P ptdf / T theta) + precision in MW + encoding (R radix / U unary / B bounded)."""
    form = {"dc": "P", "dc_ptdf": "P", "dc_theta": "T"}.get(cfg.get("formulation", "dc_ptdf"), "X")
    return f"{form}{cfg.get('mw_precision', 10.0):g}{cfg.get('encoding', 'radix')[0].upper()}"


def run_pipeline(formulator_config, pristine_net, num_reads=500, num_sweeps=2000, *,
                 emulator_config=None, sa_config=None, exact_config=None,
                 seed=None, seeds=None, cache="match", output_root="output", emulator_tag=None):
    """
    formulator_config : QuboFormulator options shared by the exact, logical-SA and emulator steps.
    emulator_config : adapter settings plus optional programming (ProgrammingConfig fields),
                      sampler_options (SAFreezeout fields) and relative_chain_multiplier.
    sa_config / exact_config : optional solver overrides. Omitted values use their class defaults.
    seed / seeds      : seed=int -> one run; seeds=[...] -> those seeds; both None -> DEFAULT_SEEDS.
    cache             : "match" reuse a payload only if configuration AND solver code are unchanged;
                        "any" reuse any file with the same hashed name; "off" always re-run.
    output_root       : files go to <output_root>/<grid>/ :
                        per-run payloads, run_report_<time>.json (reproducibility),
                        run_performance_report_h<hash>.json (results of all seeds + averages).
    Returns {label: payload}; stochastic steps are labelled "... [seed k]".
    """
    if cache not in ("match", "any", "off"):
        raise ValueError("cache must be 'match', 'any' or 'off'")
    if seed is not None and seeds is not None:
        raise ValueError("give either seed or seeds, not both")
    seed_list = [seed] if seed is not None else list(DEFAULT_SEEDS if seeds is None else seeds)
    if not seed_list or len(set(seed_list)) != len(seed_list):
        raise ValueError(f"seeds must be a non-empty list without duplicates, got {seed_list}")
    emulator_config, sa_config, exact_config = dict(emulator_config or {}), dict(sa_config or {}), dict(exact_config or {})
    formulator_config = dict(formulator_config or {})
    for nm, cfg in (("emulator_config", emulator_config), ("sa_config", sa_config)):
        if "seed" in cfg:
            raise ValueError(f"'seed' must not be set in {nm}: pass seed=... / seeds=[...] to run_pipeline")

    t_pipeline = time.time()

    # ---- problem: work on a copy, apply the ext_grid rule, THEN describe and fingerprint it ------------------------
    net0 = copy.deepcopy(pristine_net)
    if not net0.ext_grid.empty:
        net0.ext_grid["min_p_mw"] = 0.0
    problem_parameters = extract_network_info(net0)
    grid_name, net_id = _grid_name(problem_parameters, net0), network_fingerprint(net0)
    output_dir = os.path.join(output_root, grid_name)
    os.makedirs(output_dir, exist_ok=True)

    form_type = formulator_config.get("formulation", "dc_ptdf")
    tail = f"{form_type}_enc_{formulator_config.get('encoding', 'radix')}_prec_{formulator_config.get('mw_precision', 10.0)}"
    tag = config_tag(formulator_config)
    print(f"Network '{grid_name}' (fingerprint {net_id}) | {tail} | cache='{cache}' | seeds {seed_list}")

    # ---- resolved configurations ---------------------------------------------------------------------------------
    ip_args = {"formulation": "dc"}
    exact_args = {**formulator_config, **exact_config}
    sa_base = {**formulator_config, "num_reads": num_reads, "num_sweeps": num_sweeps, **sa_config}
    programming = ProgrammingConfig(**emulator_config.pop("programming", {}))
    sampler_options = {"num_sweeps": num_sweeps, **emulator_config.pop("sampler_options", {})}
    multiplier = emulator_config.pop("relative_chain_multiplier", None)
    device_config = {"programming": asdict(programming), "sampler_options": sampler_options,
                     "relative_chain_multiplier": multiplier}
    if "qpu" in emulator_config:
        raise ValueError("Configure the benchmark device through programming and sampler_options")
    emu_base = {**formulator_config, "num_reads": num_reads, **emulator_config}
    sampler_name = "sa_freezeout"

    res_ip, ex_ip = resolve_config(ClassicalIPSolver, ip_args, "Classical IP")
    res_ex, ex_ex = resolve_config(ExactDiscreteSolver, exact_args, "Discrete Exact")
    res_sa, ex_sa = resolve_config(SimulatedAnnealingSolver, {**sa_base, "seed": seed_list[0]}, "Logical SA")
    res_em, ex_em = resolve_config(EmulatedQPUSolver, {**emu_base, "seed": seed_list[0]}, "Emulated QPU")
    res_em.pop("qpu")
    res_em.update(device_config)
    seed_note = f"per run: {seed_list}"

    #for title, r, e, note in (("Classical IP", res_ip, ex_ip, None), ("Discrete Exact", res_ex, ex_ex, None),
    #                          ("Logical SA", res_sa, ex_sa, seed_note), ("Emulated QPU", res_em, ex_em, seed_note)):
    #    print_config(title, r, e, note)
    #print()

    fp = {"classical_ip": code_fingerprint(ClassicalIPSolver), "discrete_exact": code_fingerprint(ExactDiscreteSolver),
          "logical_sa": code_fingerprint(SimulatedAnnealingSolver), "emulator": code_fingerprint(EmulatedQPUSolver)}
    ver = _versions()

    payloads, files, audits = {}, {}, {}
    runs = {"sa": {}, "emu": {}}

    def step(label, stem, kind, solver_cls, args, code_key, *, seed=None, tag=None):
        resolved, _ = resolve_config(solver_cls, args, label)
        if solver_cls is EmulatedQPUSolver:
            resolved.pop("qpu")
            resolved.update(device_config)

        def solve():
            net = copy.deepcopy(net0)
            if solver_cls is EmulatedQPUSolver:
                hardware = Hardware.ideal_zephyr()
                sampler = SAFreezeout(hardware, Schedule.from_csv(), **sampler_options)
                qpu = EmulatedQPU(hardware=hardware, programming=programming, sampler=sampler, seed=seed)
                return solver_cls(qpu=qpu, **args).solve_opf(net, relative_chain_multiplier=multiplier)
            return solver_cls(**args).solve_opf(net)

        payloads[label], files[label] = _run_step(
            label, output_dir, stem,
            {"step": kind, "network": net_id, "config": resolved, "code": fp[code_key]["hash"], "versions": ver},
            problem_parameters, solve, cache, seed=seed, tag=tag)
        requested = dict(resolved)
        if solver_cls is EmulatedQPUSolver:
            requested.update(requested.pop("programming"))
            requested.update(requested.pop("sampler_options"))
        audits[label] = audit_settings(requested, payloads[label])
        return payloads[label], files[label]

    # ---- deterministic steps (once) --------------------------------------------------------------------------------
    step("Classical IP (dc)", "classical_ip_dc", "classical_ip", ClassicalIPSolver, ip_args, "classical_ip")
    step(f"Discrete Exact ({form_type})", f"discrete_exact_{tail}", "discrete_exact", ExactDiscreteSolver, exact_args, "discrete_exact")

    # ---- stochastic steps (once per seed) --------------------------------------------------------------------------
    for s in seed_list:
        runs["sa"][s] = step(f"Logical SA ({form_type}) [seed {s}]", f"sa_{tail}", "logical_sa",
                             SimulatedAnnealingSolver, {**sa_base, "seed": s}, "logical_sa", seed=s)
        runs["emu"][s] = step(f"Emulated QPU ({sampler_name.upper()}) [seed {s}]", f"sqa_{sampler_name}_{tail}", "emulator",
                              EmulatedQPUSolver, {**emu_base, "seed": s}, "emulator", seed=s, tag=emulator_tag)

    # ---- reports ---------------------------------------------------------------------------------------------------
    refs = {"classical_ip_cost": _cost(payloads["Classical IP (dc)"]) if _usable(payloads["Classical IP (dc)"]) else None,
            "discrete_exact_cost": _cost(payloads[f"Discrete Exact ({form_type})"]) if _usable(payloads[f"Discrete Exact ({form_type})"]) else None}
    fkeys = set(asdict(FormulationConfig()))
    groups = [_group_summary(f"Logical SA ({form_type})", runs["sa"], res_sa, fkeys, refs),
              _group_summary(f"Emulated QPU ({sampler_name.upper()})", runs["emu"], res_em, fkeys, refs)]

    print_execution_summary(payloads, res_ex)
    print_seed_aggregate(groups)
    print_audit(audits)

    no_seed = lambda d: {k: v for k, v in d.items() if k != "seed"}
    pipeline = {"num_reads": num_reads, "num_sweeps": num_sweeps, "cache": cache}
    perf_path = save_performance_report(
        output_dir, grid_name, net_id, seed_list, pipeline, {k: v for k, v in res_em.items() if k in fkeys}, payloads, groups,
        {"ip": res_ip, "exact": res_ex, "sa": no_seed(res_sa), "emu": no_seed(res_em), "code": fp, "versions": ver, "network": net_id}, tag)

    stamp = datetime.datetime.now(datetime.timezone.utc)
    report_path = os.path.join(output_dir, f"run_report_{tag}_{stamp:%Y%m%dT%H%M%S%fZ}.json")
    save_payload({
        "created_utc": stamp.isoformat(), "grid": grid_name, "network_fingerprint": net_id, "seeds": seed_list,
        "pipeline": {**pipeline, "emulator_tag": emulator_tag},
        "resolved_configs": {"classical_ip": res_ip, "discrete_exact": res_ex,
                             "logical_sa": {**res_sa, "seed": seed_note}, "emulator": {**res_em, "seed": seed_note}},
        "code": fp, "versions": ver, "python": sys.version.split()[0], "platform": platform.platform(),
        "files": files, "performance_report": perf_path,
        "settings_audit_problems": {
            "mismatches": {k: a["mismatched"] for k, a in audits.items() if a["mismatched"]},
            "not_reported_by_solver": {k: a["not_reported"] for k, a in audits.items() if a["not_reported"]}}}, report_path)
    print(f"Run report: {report_path}")
    print(f"Pipeline time: {time.time() - t_pipeline:.1f} s")
    return payloads


###############################################################################################################
#                                           Execution Block
###############################################################################################################

if __name__ == "__main__":
    NUM_READS = 1000
    NUM_SWEEPS = 10000

    # Shared experiment settings. Unspecified options follow the solver defaults.
    FORMULATOR_CONFIG = {                                        # shared by exact / logical SA / emulator
        "formulation": "dc_ptdf", "encoding": "bounded", "mw_precision": 10.0,
        "angle_precision": None,
        "penalty_balance": None, "penalty_line": None,           # None = auto (resolved values in complexity.penalties)
        "penalty_safety": 1.5, "penalty_mode": "heuristic",
        "ptdf_threshold": 0.05, "ptdf_rel_threshold": None, "ptdf_round_to": None,
        "feasibility_tol_mw": None,                              # None -> mw_precision
        "rebalance_slack": True, "scale_line_constraints": True,
        "smart_slack_side": True, "slack_precision_factor": 1.0,
        "tighten_bounds": True, "presolve_line_screen": True,
        "decode_with_full_ptdf": True, "snap_weights": True,
        "ext_fallback_mult": 2.0,
        "theta_smart_slack": True, "single_reference_angle": True, "bounded_mu": 8,
    }
    SA_CONFIG = {"max_decode": None, "postprocess": None, "sampler_kwargs": None}

    EXACT_CONFIG = {"time_limit_s": 600.0, "mip_rel_gap": 0.0, "max_values_per_asset": 20000,
                    "compute_strict": True, "balance_tol_mw": None, "line_tol_mw": None}
    
    EMULATOR_CONFIG = {
        "postprocess": "logical",
        "programming": {"dac_step_h": 0.01, "dac_step_j": 0.005, "ice_sigma_h": 0.01, "ice_sigma_j": 0.01},
        "reads_per_programming": 100, "chain_break_method": "majority",
        "relative_chain_multiplier": 1.0,
    }

    # seed=None -> DEFAULT_SEEDS (top of the file); seed=11 -> one run; seeds=[1, 2] -> those seeds.
    run_pipeline(FORMULATOR_CONFIG, pn.case5(), num_reads=NUM_READS, num_sweeps=NUM_SWEEPS,
                 emulator_config=EMULATOR_CONFIG, sa_config=SA_CONFIG, exact_config=EXACT_CONFIG,
                 seed=None, cache="match", output_root="output")
