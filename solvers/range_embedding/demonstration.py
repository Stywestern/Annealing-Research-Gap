"""demonstration: what range-aware embedding does to the DC-OPF problems of this project, end to end.

For every instance (pandapower case x formulation x encoding x MW precision) the file
  1. formulates the QUBO with QuboFormulator and records its size, density and coefficient range,
  2. gets the reference numbers: the classical DC-OPF cost (pandapower) and a logical simulated-annealing run on the
     QUBO itself (no embedding, no analog effects), which gives the best known energy for the "hit rate",
  3. builds the embeddings: the one the emulator would pick (the "standard" embedding) and ours
     (RangeAwareEmbedder, methods x qubit slacks, the standard embedding joins the pool so ours is never worse),
  4. runs the EmulatedQPU for every ARM x sampler x DAC bits x seed, where an arm is an embedding plus a programming rule:
         standard        emulator default: its embedding, dwave embed_bqm (even split), uniform-torque chain strength
         std_even        the same embedding, even split, chain strength J_F = f * psi    (isolates the chain-strength rule)
         std_level       the same embedding, level split, J_F = f * psi                  (isolates the splitting)
         <kind>_level    our embedding, level split, J_F = f * psi                       (the whole method)
     The emulator is not edited: for the range-aware arms the name embed_bqm inside s5_emulators is swapped for
     range_aware_embedding.embed_bqm during the call, and the chain strength is passed in explicitly,
  5. decodes the four stages of the SAME samples (raw, physical descent, logical descent, both) back to dispatches and
     records feasibility, cost gap to the reference, hit rate, chain breaks and the emulator's mapping diagnostics.

Everything is appended to files while it runs (JSON lines, so a crash loses at most one instance, and a finished
instance is skipped when you start again). The report is built from those files, so `report` can be run at any time:
    out/<profile>/instances.jsonl  one record per instance (QUBO size, range, references)
    out/<profile>/embeddings.jsonl one record per instance and embedding kind (chains, metrics, stage log, validity)
    out/<profile>/rows.jsonl       one record per emulator run (the mapping diagnostics are kept whole)
    out/<profile>/rows.csv         the same without the nested parts, for the EDA
    out/<profile>/report.txt       the printed tables

Usage (from the project folder or from here):
    python demonstration.py quick                  one small instance, a few minutes
    python demonstration.py full                   the grid in PROFILES["full"], hours
    python demonstration.py full seeds=5 cases=case5,case9 samplers=sa,svmc      any profile key can be overridden
    python demonstration.py report full            only rebuild the tables and the checks from the saved files
    python demonstration.py full resume=0          ignore earlier results of this profile
"""
from __future__ import annotations

import copy
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import dimod
import numpy as np
import pandas as pd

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
    },
}
STAGES = ("raw", "physical", "logical", "both")


def parse_args(argv: list):
    """Words: quick | full | report | key=value overrides of the profile (comma separated for tuples)."""
    profile, report_only, resume, overrides = "quick", False, True, {}
    for a in argv:
        if a in PROFILES:
            profile = a
        elif a == "report":
            report_only = True
        elif "=" in a:
            k, v = a.split("=", 1)
            if k == "resume":
                resume = v not in ("0", "false", "False")
            else:
                overrides[k] = v
        else:
            raise SystemExit(f"unknown argument {a!r}")
    prof = dict(PROFILES[profile])
    for k, v in overrides.items():
        if k not in prof:
            raise SystemExit(f"unknown profile key {k!r}; keys: {sorted(prof)}")
        old = prof[k]
        if isinstance(old, tuple):
            conv = type(old[0]) if old else str
            prof[k] = tuple(conv(x) for x in v.split(","))
        else:
            prof[k] = type(old)(v)
    return profile, prof, report_only, resume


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
    ref_cost: float | None
    e_ref: float | None              # best energy of the logical simulated-annealing reference
    record: dict


def decode_quality(form, net, ss, ref_cost=None, e_ref=None) -> dict:
    """Decodes every distinct state of a sampleset once. Rows come in energy order, so the first row is the lowest energy."""
    cache, n_reads, n_feas, hits = {}, 0, 0, 0
    best_cost = cost_lowest_e = None
    min_e, sum_e = None, 0.0
    tol = 1e-6 * max(1.0, abs(e_ref)) if e_ref is not None else 0.0

    for d in ss.data(["sample", "energy", "num_occurrences"], sorted_by="energy"):
        occ, e = int(d.num_occurrences), float(d.energy)
        key = tuple(sorted((str(k), int(v)) for k, v in d.sample.items()))
        row = cache.get(key)
        if row is None:
            _, _, _, cost, feas = form._decode_solution(dict(d.sample), net)
            row = (float(cost), bool(feas["is_feasible"]))
            cache[key] = row
        cost, ok = row

        n_reads += occ
        sum_e += occ * e
        min_e = e if min_e is None else min_e
        if e_ref is not None and e <= e_ref + tol:
            hits += occ
        if ok:
            n_feas += occ
            cost_lowest_e = cost if cost_lowest_e is None else cost_lowest_e
            best_cost = cost if best_cost is None or cost < best_cost else best_cost

    return {"n_reads": n_reads, "n_unique": len(cache), "feasible_pct": 100.0 * n_feas / n_reads if n_reads else None,
            "hit_pct": 100.0 * hits / n_reads if n_reads and e_ref is not None else None,
            "min_energy": min_e, "mean_energy": sum_e / n_reads if n_reads else None,
            "cost_lowest_e": cost_lowest_e, "cost_min_feasible": best_cost, "gap_pct": pct_gap(best_cost, ref_cost)}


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

    # reference 1: the classical optimum.  reference 2: the logical QUBO solved by plain simulated annealing
    ref = reference_cost(net)
    e_ref, sa = None, {}
    try:
        from dwave.samplers import SimulatedAnnealingSampler
        t1 = time.time()
        ss = SimulatedAnnealingSampler().sample(bqm, num_reads=prof["sa_reads"], num_sweeps=prof["sa_sweeps"], seed=42)
        e_ref = float(ss.first.energy)
        q = decode_quality(form, net, ss, ref, e_ref)
        sa = {"sa_best_energy": e_ref, "sa_feasible_pct": q["feasible_pct"], "sa_best_cost": q["cost_min_feasible"],
              "sa_gap_pct": q["gap_pct"], "sa_seconds": time.time() - t1}
    except Exception as exc:
        sa = {"sa_error": f"{type(exc).__name__}: {exc}"}

    cx = {k: v for k, v in complexity.items() if k != "variables"}
    q, hl = cx["quantum_domain_qubo"], cx["hardware_limits"]
    record = {"key": key, "case": case, "formulation": formulation, "encoding": encoding, "mw_precision": mw_precision,
              "n_logical": len(bqm.variables), "n_interactions": bqm.num_interactions, "n_zero_removed": len(zero),
              "density_percent": q["density_percent"], "ising_max": hl.get("ising_max"), "ising_min": hl.get("ising_min"),
              "ising_dynamic_range": hl.get("ising_dynamic_range"), "ising_at_risk_percent": hl.get("ising_at_risk_percent"),
              "qubo_max": hl["max_coefficient_magnitude"], "qubo_min": hl["min_coefficient_magnitude"],
              "ref_cost": ref, "formulation_seconds": form_s, "complexity": safe(cx), **sa}
    return Instance(key, case, formulation, encoding, mw_precision, net, form, bqm, cx, len(zero), ref, e_ref, safe(record))


# ========================================================================================== embeddings
@dataclass
class Context:
    hw: object
    schedule: object
    embedder: object
    ratios: object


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
    for name, k in kinds.items():
        k["valid"] = _valid(inst, ctx, k["embedding"])
        k["programs"] = {}
        for split in ("even", "level"):
            for f in prof["f_values"]:
                emb_bqm, info = ctx.embedder.program(inst.bqm, k["embedding"], split=split, f=f)
                k["programs"][(split, f)] = {"psi": info["psi"], "psi_star": info["psi_star"], "chain_strength": info["chain_strength"],
                                             "max_load": info["max_load"], "intact_ok": intact_chains_ok(inst, k["embedding"], emb_bqm)}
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
            "programs": {f"{sp}|{f:g}": v for (sp, f), v in k["programs"].items()},
            "chains": {str(v): list(ch) for v, ch in k["embedding"].items()}}


# ================================================================================================== arms
@dataclass(frozen=True)
class Arm:
    name: str
    kind: str
    split: str | None                  # None: the emulator's own dwave embed_bqm
    f: float | None


def make_arms(kinds: dict, prof: dict) -> list:
    arms = [Arm("standard", "standard", None, None)]
    for f in prof["f_values"]:
        arms += [Arm(f"std_even@f{f:g}", "standard", "even", f), Arm(f"std_level@f{f:g}", "standard", "level", f)]
    for kind in kinds:
        if kind == "standard":
            continue
        arms += [Arm(f"{kind}_level@f{f:g}", kind, "level", f) for f in prof["f_values"]]
    return arms


class swapped_embed_bqm:
    """Context manager: inside it the emulator's embed_bqm is the range-aware builder (level or even split)."""

    def __init__(self, module, ratios, split):
        self.module, self.ratios, self.split = module, ratios, split

    def __enter__(self):
        self.original = self.module.embed_bqm
        ratios, split = self.ratios, self.split

        def patched(logical_bqm, embedding, target_adjacency, chain_strength=None, **kwargs):
            if not isinstance(chain_strength, (int, float)):
                raise TypeError("the range-aware arms pass an explicit float chain strength")
            return range_aware_embed_bqm(logical_bqm, embedding, target_adjacency, float(chain_strength), ratios=ratios, split=split)

        self.module.embed_bqm = patched
        return self

    def __exit__(self, *exc):
        self.module.embed_bqm = self.original


def run_one(ctx: Context, inst: Instance, kinds: dict, arm: Arm, sampler: str, dac: int, seed: int, prof: dict) -> tuple:
    """One emulator run. Returns (flat row, nested extras). Paired design: the emulator seed is the same for every arm."""
    kind = kinds[arm.kind]
    sk = {"num_sweeps": prof["num_sweeps"]}
    if sampler == "sqa":
        sk["trotter_slices"] = 32
    qpu = s5.EmulatedQPU(hardware=ctx.hw, sampler=sampler, sampler_kwargs=sk, dac_bits=dac, ice_sigma_h=prof["ice_sigma_h"],
                         ice_sigma_j=prof["ice_sigma_j"], use_extended_j=True, seed=seed, schedule=ctx.schedule)
    call = dict(logical_bqm=inst.bqm, embedding=kind["embedding"], num_reads=prof["num_reads"],
                reads_per_programming=prof["reads_per_programming"], chain_break_method="majority", postprocess=None,
                keep_stages=True, include_provenance=False)

    prog = None
    t0 = time.time()
    if arm.split is None:
        call.update(chain_strength=None, relative_chain_multiplier=prof["relative_chain_multiplier"])
        result = qpu.sample(**call)
    else:
        prog = kind["programs"][(arm.split, arm.f)]
        call.update(chain_strength=float(prog["chain_strength"]))
        with swapped_embed_bqm(s5, ctx.ratios, arm.split):
            result = qpu.sample(**call)
    run_s = time.time() - t0
    info = result.info
    m = info["mapping"]
    s = kind["static"]
    cs_lo, cs_hi = info["chain_strength_range"]

    row = {"instance": inst.key, "case": inst.case, "formulation": inst.formulation, "encoding": inst.encoding,
           "mw_precision": inst.mw_precision, "n_logical": len(inst.bqm.variables), "sampler": sampler, "dac_bits": dac,
           "seed": seed, "arm": arm.name, "kind": arm.kind, "split": arm.split or "dwave", "f": arm.f,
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
           "run_seconds": run_s}
    for st in STAGES:
        q = decode_quality(inst.formulator, inst.net, result.stages[st], inst.ref_cost, inst.e_ref)
        for k, v in q.items():
            if k in ("n_reads", "n_unique", "feasible_pct", "hit_pct", "min_energy", "cost_lowest_e", "cost_min_feasible", "gap_pct"):
                row[f"{st}_{k}"] = v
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
    hw = Hardware.ideal_zephyr(m=prof["zephyr_m"], t=prof["zephyr_t"])
    ctx = Context(hw, Schedule.from_csv(None, strict=True), RangeAwareEmbedder(hw), None)
    ctx.ratios = ctx.embedder.ratios
    print(f"hardware: {hw.summary()}; ratios rho={ctx.ratios.rho:g}, kappa={ctx.ratios.kappa:g}")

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
            "sa_best_cost", "sa_gap_pct", "sa_feasible_pct"]
    rep.table(ok_inst[[c for c in cols if c in ok_inst]], "1. The QUBO instances (SA = plain simulated annealing on the logical QUBO)")

    # 2. the embeddings, static
    E = pd.DataFrame([{k: v for k, v in e.items() if k not in ("chains", "stage_log", "footprint", "programs")} for e in emb])
    if len(E):
        base = E[E["kind"] == "standard"].set_index("instance")["psi_star"]
        E["gain_vs_standard"] = E.apply(lambda r: base.get(r["instance"], np.nan) / r["psi_star"], axis=1)
        rep.table(E[["instance", "kind", "n_qubits", "mean_chain", "max_chain", "psi_star", "gain_vs_standard", "D_norm_even",
                     "D_norm_capped", "cut_small_capped", "seconds"]], "2. Embeddings: size, largest programmed coefficient psi* (smaller is better), dynamic range")

    # 3. the emulator, mean over seeds
    keys = ["instance", "sampler", "dac_bits", "arm"]
    agg = rows.groupby(keys, sort=False).agg(
        scale=("scale_factor", "mean"), Jzero=("map_J_zeroed_pct", "mean"), brk=("break_raw_mean", "mean"),
        raw_feas=("raw_feasible_pct", "mean"), both_feas=("both_feasible_pct", "mean"), raw_hit=("raw_hit_pct", "mean"),
        both_hit=("both_hit_pct", "mean"), raw_gap=("raw_gap_pct", "mean"), both_gap=("both_gap_pct", "mean"),
        runs=("seed", "count")).reset_index()
    rep.table(agg, "3. Emulator results, mean over seeds (scale = problem-to-device factor, Jzero = % of couplings rounded to zero, "
                   "brk = chain break fraction, feas/hit in % of reads, gap = % over the classical DC-OPF cost)")

    # 4. paired comparison against the emulator's default
    rep.say("\n4. Paired comparison against the 'standard' arm (cells = instance x sampler x DAC bits; change = arm minus standard)")
    for metric, hb, label in (("raw_hit_pct", True, "hit rate, raw samples (higher is better)"),
                              ("both_hit_pct", True, "hit rate after both descents (higher is better)"),
                              ("raw_feasible_pct", True, "feasible reads, raw (higher is better)"),
                              ("both_gap_pct", False, "cost gap of the best feasible read, after descents (lower is better)"),
                              ("scale_factor", True, "scale factor (higher means the programmed range is used better)"),
                              ("break_raw_mean", False, "chain break fraction (lower is better)")):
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
    check("range-aware arms: the chain strength used by the emulator is f * psi of the programmed model",
          bool(np.allclose(ra["cs_min"], ra["cs_max"]) and np.allclose(ra["cs_min"], ra["f"] * ra["prog_psi"], rtol=1e-9)),
          f"{len(ra)} runs")
    check("the programmed psi of every embedding equals psi* computed by the evaluator",
          bool(np.allclose(ra["prog_psi"], ra["emb_psi_star"], rtol=1e-9)))
    for st in ("raw", "both"):
        check(f"percentages are percentages ({st}): feasible and hit rates lie in [0, 100]",
              bool(rows[f"{st}_feasible_pct"].dropna().between(0, 100).all() and rows[f"{st}_hit_pct"].dropna().between(0, 100).all()))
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
    d = paired(rows, "both_hit_pct", True)
    if len(d):
        full = d[d["arm"].str.startswith("pipeline")]
        check("TARGET pipeline arms are better than the standard arm in more cells than they are worse (hit rate, both descents)",
              bool((full["better"] > full["worse"]).all()) if len(full) else False)
    rep.say(f"\n{sum(results)} of {len(results)} checks passed")
    rep.save()
    return all(r for r in results)


# ====================================================================================================== main
if __name__ == "__main__":
    profile, prof, report_only, resume = parse_args(sys.argv[1:])
    out = HERE / "out" / profile
    if not report_only:
        run(profile, prof, out, resume)
    report(out, prof)