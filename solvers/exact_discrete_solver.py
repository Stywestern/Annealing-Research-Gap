"""Exact optimum of the DISCRETISED OPF: the baseline the samplers are judged against.

Model (solved to proven optimality by HiGHS, a deterministic branch-and-bound MILP):
  * Every dispatch asset takes one value from the set of values its QUBO encoding can represent (all subset sums of the
    encoding weights above the lower bound), so the search space is exactly the one the QUBO samplers explore. One binary
    per (asset, value), exactly one chosen per asset. Costs are the TRUE costs (exact PWL / polynomial), not the quadratic fit.
  * Constraints: power balance and line limits (full PTDF, the decoder's own physics).
Two solves, both reported:
  primary          feasibility exactly as the decoder / samplers define it: |imbalance| <= tolerance (default: the formulator's
                   feasibility tolerance, i.e. mw_precision), line flows <= limit + tolerance, the reference ext_grid absorbs the
                   imbalance. Compare samplers against THIS cost. (With a non-linear reference cost the rebalance cost is not
                   modelled; metadata says so.)
  strict reference balance and line limits to 1e-6 MW, no tolerance: the true discretised optimum. The gap between this and the
                   continuous optimum is pure discretisation error; if the grid cannot hit the balance exactly it is Infeasible.
The primary solution is passed through the formulator's own decoder, so the output layout and feasibility fields match the
other solvers, and the MILP objective is cross-checked against the decoder's cost.
Limits: dc_theta is solved as the dispatch-grid problem (angle discretisation not modelled); the value set per asset is capped
(max_values_per_asset). Optimality is only claimed when HiGHS proves it (status code 0); otherwise the status says so.
"""
import datetime
import json
import math
import time
from importlib import metadata as _md

import numpy as np
import scipy.sparse as sp
from scipy.optimize import Bounds, LinearConstraint, milp

from solvers.qubo_formulator import QuboFormulator

_STRICT_TOL = 1e-6


def _default(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.bool_, bool)):
        return bool(o)
    return repr(o)


def _safe(x):
    """JSON-safe copy (numpy scalars converted, unknown objects stored as text)."""
    return json.loads(json.dumps(x, default=_default))


def _version(*names):
    for n in names:
        try:
            return {n: _md.version(n)}
        except _md.PackageNotFoundError:
            continue
    return {}


class ExactDiscreteSolver(QuboFormulator):
    def __init__(self, formulation="dc_ptdf", mw_precision=10.0, time_limit_s=60.0, mip_rel_gap=0.0,
                 max_values_per_asset=20000, compute_strict=True, balance_tol_mw=None, line_tol_mw=None, **kwargs):
        """time_limit_s / mip_rel_gap : HiGHS limits (gap 0 = prove optimality). max_values_per_asset: cap on the number of
        representable values per asset (raise mw_precision or use another encoding if exceeded). compute_strict: also solve the
        strict reference. balance_tol_mw / line_tol_mw: tolerances of the primary solve (None = the decoder's tolerance)."""
        super().__init__(formulation=formulation, mw_precision=mw_precision, **kwargs)
        if time_limit_s <= 0 or mip_rel_gap < 0 or max_values_per_asset < 1:
            raise ValueError("time_limit_s > 0, mip_rel_gap >= 0 and max_values_per_asset >= 1 are required")
        if (balance_tol_mw is not None and balance_tol_mw < 0) or (line_tol_mw is not None and line_tol_mw < 0):
            raise ValueError("tolerances must be >= 0")
        self.time_limit_s, self.mip_rel_gap = float(time_limit_s), float(mip_rel_gap)
        self.max_values_per_asset, self.compute_strict = int(max_values_per_asset), bool(compute_strict)
        self.balance_tol_mw, self.line_tol_mw = balance_tol_mw, line_tol_mw

    # ------------------------------------------------------------------ model
    def _values(self, reg):
        """All values an encoded asset can take, with one bit mask per value (bit k <-> reg['bits'][k])."""
        vals = {round(reg["min"], 9): 0}
        for k, w in enumerate(reg["weights"]):
            new = dict(vals)
            for v, m in vals.items():
                new.setdefault(round(v + w, 9), m | (1 << k))
            vals = new
            if len(vals) > self.max_values_per_asset:
                raise RuntimeError(f"an asset has more than {self.max_values_per_asset} representable values; "
                                   f"use a coarser mw_precision or another encoding")
        items = sorted(vals.items())
        return np.array([v for v, _ in items], dtype=float), [m for _, m in items]

    def _milp(self, assets, tol_b, tol_l, adjust_ref):
        pos, L = self._bus_pos, float(sum(self._load_mw.values()))
        H = self._H_full if self.decode_with_full_ptdf else self._H
        offs = np.cumsum([0] + [len(a["v"]) for a in assets])
        ref = next(a for a in assets if a["ref"])
        c0r, c1r, c2r = self._cost_coeffs("ext_grid", self._ref_ext)
        entry = self._costs["ext_grid"].get(self._ref_ext)
        has_pwl = entry is not None and entry["pwl"] is not None
        ref_linear = c2r == 0.0 and not has_pwl
        use_cuts = bool(adjust_ref and c2r > 0.0 and not has_pwl)
        n = int(offs[-1]) + (1 if use_cuts else 0)    
        rows, lb, ub = [], [], []

        def block_row(fn):
            r = np.zeros(n)
            for a, o in zip(assets, offs):
                r[o:o + len(a["v"])] = fn(a)
            return r

        for a, o in zip(assets, offs):                                          # exactly one value per asset
            r = np.zeros(n)
            r[o:o + len(a["v"])] = 1.0
            rows.append(r); lb.append(1.0); ub.append(1.0)
        rows.append(block_row(lambda a: a["v"])); lb.append(L - tol_b); ub.append(L + tol_b)      # power balance
        for ln in self._lines:                                                  # line limits
            if ln["p_max"] <= 0.0:
                continue
            h = H[ln["idx"]]
            base = -sum(h[pos[b]] * ld for b, ld in self._load_mw.items())
            rows.append(block_row(lambda a: h[pos[a["bus"]]] * a["v"]))
            lb.append(-(ln["p_max"] + tol_l) - base); ub.append(ln["p_max"] + tol_l - base)

        if adjust_ref:                                                          # rebalanced reference stays inside its bounds
            rows.append(block_row(lambda a: 0.0 * a["v"] if a["ref"] else a["v"]))
            lb.append(L - ref["reg"]["max"]); ub.append(L - ref["reg"]["min"])

        adjust = bool(adjust_ref and ref_linear)
        n_cuts = 0
        if use_cuts:
            r_lo, r_hi = ref["reg"]["min"], ref["reg"]["max"]
            step = max(2.0 * math.sqrt(0.002 / c2r), (r_hi - r_lo) / 4000.0, 1e-3)
            for rk in np.arange(r_lo, r_hi + step, step):      # y >= f(rk) + f'(rk) * ((L - S) - rk), S = other assets' sum
                slope, fk = 2.0 * c2r * rk + c1r, c2r * rk * rk + c1r * rk + c0r
                r = np.zeros(n)
                r[n - 1] = 1.0
                for a, o in zip(assets, offs):
                    if not a["ref"]:
                        r[o:o + len(a["v"])] = slope * a["v"]
                rows.append(r); lb.append(fk + slope * (L - rk)); ub.append(np.inf)
                n_cuts += 1
        c, const = np.zeros(n), (c1r * L + c0r if adjust else 0.0)
        for a, o in zip(assets, offs):
            for j, v in enumerate(a["v"]):
                if a["ref"] and (adjust or use_cuts):
                    continue
                c[o + j] = self._true_cost(a["et"], a["idx"], float(v)) - (c1r * float(v) if adjust else 0.0)
        if use_cuts:
            c[n - 1] = 1.0
        integ = np.ones(n)
        lbv, ubv = np.zeros(n), np.ones(n)
        if use_cuts:
            integ[n - 1], lbv[n - 1], ubv[n - 1] = 0, -np.inf, np.inf

        t0 = time.time()
        res = milp(c, constraints=LinearConstraint(sp.csr_matrix(np.array(rows)), np.array(lb), np.array(ub)),
                   integrality=integ, bounds=Bounds(lbv, ubv),
                   options={"time_limit": self.time_limit_s, "mip_rel_gap": self.mip_rel_gap, "disp": False})
        secs = time.time() - t0

        x = res.x if (res.x is not None and res.status in (0, 1)) else None
        gap = getattr(res, "mip_gap", None)
        bound = getattr(res, "mip_dual_bound", None)
        info = {"status_code": int(res.status), "message": str(res.message), "proven_optimal": bool(res.status == 0 and x is not None),
                "objective": (float(res.fun) + const) if x is not None else None,
                "dual_bound": (float(bound) + const) if bound is not None and math.isfinite(bound) else None,
                "gap_pct": (100.0 * float(gap)) if gap is not None and math.isfinite(gap) else None,
                "nodes": getattr(res, "mip_node_count", None), "seconds": secs,
                "balance_tol_mw": tol_b, "line_tol_mw": tol_l, "rebalance_cost_modelled": bool(adjust or use_cuts), "reference_cost_cuts": n_cuts,
                "rows": len(rows), "columns": n - (1 if use_cuts else 0)}
        return info, x, offs

    @staticmethod
    def _sample(assets, offs, x):
        sample = {}
        for a, o in zip(assets, offs):
            m = a["m"][int(np.argmax(x[o:o + len(a["v"])]))]
            for k, bit in enumerate(a["reg"]["bits"]):
                sample[bit] = (m >> k) & 1
        return sample

    # ------------------------------------------------------------------ main entry
    def solve_opf(self, net):
        t_start = time.time()
        started = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
        status, cost = "Success", None
        dispatch, sgen_dispatch, slack_dispatch = {}, {}, {}
        feasibility = {"is_feasible": False, "line_flows_mw": {}}
        form_t = build_t = solve_t = dec_t = 0.0
        complexity, stats, error, nvars = {}, {}, None, 0

        try:
            t0 = time.time()
            bqm, complexity = self._formulate_qubo(net)                  # same discretisation (grid, presolve bounds) as the samplers
            form_t, nvars = time.time() - t0, len(bqm.variables)

            t0 = time.time()
            assets = []
            for et, idx, reg, bus in self._dispatch_assets(net):
                v, m = self._values(reg)
                assets.append({"et": et, "idx": int(idx), "bus": bus, "reg": reg, "v": v, "m": m,
                               "ref": et == "ext_grid" and int(idx) == self._ref_ext})
            if not any(a["ref"] for a in assets):
                raise RuntimeError("the reference ext_grid has no dispatch variable")
            build_t = time.time() - t0

            tol_dec = self.feasibility_tol_mw if self.feasibility_tol_mw is not None else self.mw_precision
            tol_b = tol_dec if self.balance_tol_mw is None else float(self.balance_tol_mw)
            tol_l = tol_dec if self.line_tol_mw is None else float(self.line_tol_mw)

            t0 = time.time()
            p, xp, offs = self._milp(assets, tol_b, tol_l, adjust_ref=tol_b > _STRICT_TOL)
            strict = self._milp(assets, _STRICT_TOL, _STRICT_TOL, adjust_ref=False) if self.compute_strict else None
            solve_t = time.time() - t0

            t0 = time.time()
            stats = {"model": {"n_assets": len(assets), "n_binary_columns": p["columns"], "n_constraints": p["rows"],
                               "values_per_asset": {f"{a['et']}_{a['idx']}": len(a["v"]) for a in assets},
                               "log10_search_space": round(sum(math.log10(len(a["v"])) for a in assets), 2),
                               "angle_discretisation_modelled": False if self.formulation == "dc_theta" else None},
                     "decoder_tolerance_mw": tol_dec}
            stats["primary"] = {k: v for k, v in p.items()}
            if p["status_code"] == 0 or xp is not None:
                sample = self._sample(assets, offs, xp)
                dispatch, sgen_dispatch, slack_dispatch, cost, feasibility = self._decode_solution(sample, net)
                stats["primary"]["decoded_cost"] = cost
                stats["primary"]["objective_minus_decoded_cost"] = p["objective"] - cost
                if not feasibility["is_feasible"] or abs(p["objective"] - cost) > 0.01 + 1e-6 * abs(cost):
                    status = ("Failed: the MILP optimum disagrees with the decoder "
                              f"(feasible={feasibility['is_feasible']}, objective {p['objective']:.3f} vs decoded cost {cost:.3f})")
                elif p["proven_optimal"]:
                    status = "Success"
                else:
                    status = (f"Success (not proven optimal: HiGHS stopped with gap "
                              f"{'n/a' if p['gap_pct'] is None else format(p['gap_pct'], '.3f') + '%'}; {p['message'][:60]})")
            elif p["status_code"] == 2:
                status = (f"Infeasible: no discrete dispatch satisfies balance (+-{tol_b} MW) and the line limits (+{tol_l} MW)")
            else:
                status = f"Failed: HiGHS ended without a solution ({p['message'][:100]})"

            if strict is not None:
                sinfo, sx, soffs = strict
                ref_doc = {k: v for k, v in sinfo.items()}
                if sx is not None:
                    sd = self._decode_solution(self._sample(assets, soffs, sx), net)
                    ref_doc.update({"decoded_cost": sd[3], "decoded_feasible": sd[4]["is_feasible"],
                                    "raw_imbalance_mw": sd[4]["raw_imbalance_mw"]})
                    if cost is not None:
                        ref_doc["primary_minus_strict_cost"] = cost - sd[3]
                ref_doc["verdict"] = ("optimal" if sinfo["proven_optimal"] else "infeasible: the grid cannot satisfy balance and lines "
                                      "exactly (check grid alignment / tighten_bounds)" if sinfo["status_code"] == 2 else sinfo["message"][:80])
                stats["strict_reference"] = ref_doc
            dec_t = time.time() - t0

        except Exception as e:
            status, error = f"Failed: {e}", f"{type(e).__name__}: {e}"
            cost, dispatch, sgen_dispatch, slack_dispatch = None, {}, {}, {}
            feasibility = {"is_feasible": False, "line_flows_mw": {}}
            print(f"\nCRITICAL ERROR IN EXACT DISCRETE SOLVER: {e}\n")

        exec_time = round(time.time() - t_start, 4)
        max_load_pct = None
        if hasattr(self, "_lines") and self._lines and feasibility.get("line_flows_mw"):
            loads = [abs(feasibility["line_flows_mw"].get(ln["idx"], 0.0)) / ln["p_max"] * 100.0 for ln in self._lines if ln["p_max"] > 0.0]
            if loads:
                max_load_pct = round(max(loads), 3)

        flat = self.formulation in ("dc_ptdf", "dc_theta")
        solution = {
            "cost_eur_per_hr": cost, "generator_dispatch_mw": dispatch, "static_generator_dispatch_mw": sgen_dispatch,
            "slack_dispatch_mw": slack_dispatch,
            "grid_state": {"max_line_loading_percent": max_load_pct, "max_voltage_pu": 1.0 if flat else None,
                           "min_voltage_pu": 1.0 if flat else None, "feasibility": feasibility}}
        prim = stats.get("primary", {})
        metadata = {
            "status": status,
            "solver_name": f"highs_milp_discrete_exact_{self.formulation}",
            "execution_time_seconds": {"total": exec_time, "formulation_cpu": round(form_t, 4), "model_build_cpu": round(build_t, 4),
                                       "solve_cpu_milp": round(solve_t, 4), "decoding_cpu": round(dec_t, 4)},
            "problem_complexity": complexity,
            "hardware_feasibility_report": {"applicable": False, "note": "exact classical solver: no embedding, scaling, quantisation or noise"},
            "qubo_parameters": {"mw_precision": self.mw_precision, "angle_precision": getattr(self, "angle_precision", None),
                                "penalty_balance": getattr(self, "penalty_balance", None), "penalty_line": getattr(self, "penalty_line", None)},
            "solver_settings": {"time_limit_s": self.time_limit_s, "mip_rel_gap": self.mip_rel_gap, "max_values_per_asset": self.max_values_per_asset,
                                "compute_strict": self.compute_strict, "balance_tol_mw": self.balance_tol_mw, "line_tol_mw": self.line_tol_mw,
                                "feasibility": "decoder definition (tolerance + slack rebalance) for the primary solve; 1e-6 MW for the strict reference"},
            "algorithmic_metrics": {"framework": "exact_discrete_opf_milp", "num_iterations": 1, "proven_optimal": prim.get("proven_optimal", False),
                                    "optimality_gap_percent": prim.get("gap_pct"), "dual_bound": prim.get("dual_bound"), "solver_stats": stats},
            "hardware_metrics": {"qpu_target": "classical_cpu_exact_milp", "perfect_logical_solver": True, "logical_qubits": nvars,
                                 "physical_qubits": nvars, "qubit_overhead_factor": 1.0, "max_chain_length": 1, "mean_chain_length": 1.0, "circuit_depth": 0},
            "run": {"started_utc": started, "software": {**_version("scipy"), **_version("numpy")}}}
        if error is not None:
            metadata["error"] = error
        return solution, _safe(metadata)

# =========================================================================
# Execution Block: Self-Test (ExactDiscreteSolver)
# =========================================================================
if __name__ == "__main__":
    import copy
    import itertools
    import sys
    import traceback
    import types

    import dimod
    import pandapower as pp
    import pandapower.networks as nw

    QUICK, NO_BRUTE = False, False
    NO_EXTRA, NO_SA = False, False
    OUT_JSON, OUT_CASE5 = "exact_solver_selftest.json", "exact_solver_case5_result.json"
    CHECKS, REPORT, S = [], {}, {}
    try:
        if NO_SA:
            raise ImportError
        from solvers.simulated_annealing_solver import SimulatedAnnealingSolver
    except ImportError:
        SimulatedAnnealingSolver = None

    # ------------------------------------------------------------------ helpers
    def check(name, ok, detail=""):
        CHECKS.append((name, bool(ok), str(detail)))
        print(f"    [{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))

    def info_(msg):
        print(f"    [info] {msg}")

    def section(title):
        print(f"\n{'=' * 98}\n{title}\n{'=' * 98}")

    def guarded(title, fn):
        section(title)
        try:
            fn()
        except Exception as exc:
            last = traceback.format_exc().strip().splitlines()[-1]
            check(f"section ran to the end: {title}", False, f"{type(exc).__name__}: {exc} | {last}")

    def raises(exc, fn):
        try:
            fn()
        except exc:
            return True
        except Exception:
            return False
        return False

    def find_unserialisable(o, path="root"):
        if isinstance(o, dict):
            for k, v in o.items():
                if not (k is None or isinstance(k, (str, int, float, bool))):
                    return f"{path}: key {k!r}"
                r = find_unserialisable(v, f"{path}.{k}")
                if r:
                    return r
            return None
        if isinstance(o, (list, tuple)):
            for i, v in enumerate(o):
                r = find_unserialisable(v, f"{path}[{i}]")
                if r:
                    return r
            return None
        if o is None or isinstance(o, (str, int, float, bool)):
            return f"{path}: non-finite float" if isinstance(o, float) and not math.isfinite(o) else None
        return f"{path}: {type(o).__name__}"

    def trim(o, n=3):
        if isinstance(o, dict):
            return {k: trim(v, n) for k, v in o.items()}
        if isinstance(o, list):
            return [trim(v, n) for v in o[:n]] + ([f"... ({len(o) - n} more)"] if len(o) > n else [])
        if isinstance(o, float):
            return float(f"{o:.6g}")
        return o[:110] + "..." if isinstance(o, str) and len(o) > 110 else o

    ST = lambda md: md["algorithmic_metrics"]["solver_stats"]
    PRIM = lambda md: ST(md).get("primary", {})
    STRICT = lambda md: ST(md).get("strict_reference", {})
    SOL_KEYS = {"cost_eur_per_hr", "generator_dispatch_mw", "static_generator_dispatch_mw", "slack_dispatch_mw", "grid_state"}
    MD_KEYS = {"status", "solver_name", "execution_time_seconds", "problem_complexity", "hardware_feasibility_report",
               "qubo_parameters", "solver_settings", "algorithmic_metrics", "hardware_metrics", "run"}
    TIME_KEYS = {"total", "formulation_cpu", "model_build_cpu", "solve_cpu_milp", "decoding_cpu"}

    def generic(label, sol, md):
        missing = sorted((SOL_KEYS - set(sol)) | (MD_KEYS - set(md)) | (TIME_KEYS - set(md.get("execution_time_seconds", {}))))
        check(f"{label}: every documented key is present", not missing, str(missing))
        bad = find_unserialisable({"solution": sol, "metadata": md})
        check(f"{label}: strictly JSON-serialisable", bad is None, bad or "")

    def prep(name):
        net = getattr(nw, name)()
        if not net.ext_grid.empty:
            net.ext_grid["min_p_mw"] = 0.0
        ref = None
        try:
            tmp = copy.deepcopy(net)
            pp.rundcopp(tmp)
            ref = float(tmp.res_cost)
        except Exception:
            pass
        return net, ref

    def mk(**kw):
        base = dict(formulation="dc_ptdf", mw_precision=10.0, time_limit_s=30.0)
        base.update(kw)
        return ExactDiscreteSolver(**base)

    NET5, REF5 = prep("case5")
    print("=== Testing ExactDiscreteSolver (HiGHS MILP over the encoding's value grid) ===")
    print(f"mode={'quick' if QUICK else 'full'} | brute force={'off' if NO_BRUTE else 'on'} | SA comparison={'on' if SimulatedAnnealingSolver else 'off'} | case5 continuous optimum: {REF5}")

    # ================================================================== [1] construction
    def s1():
        sv = ExactDiscreteSolver()
        check("is a QuboFormulator", isinstance(sv, QuboFormulator))
        check("defaults: dc_ptdf, 60 s limit, gap 0, 20000 values per asset, strict reference on",
              sv.formulation == "dc_ptdf" and sv.time_limit_s == 60.0 and sv.mip_rel_gap == 0.0 and sv.max_values_per_asset == 20000
              and sv.compute_strict is True and sv.balance_tol_mw is None and sv.line_tol_mw is None)
        check("formulation='dc' is the dc_ptdf alias", ExactDiscreteSolver(formulation="dc").formulation == "dc_ptdf")
        check("invalid formulation raises ValueError", raises(ValueError, lambda: ExactDiscreteSolver(formulation="nope")))
        for kw in (dict(time_limit_s=0), dict(mip_rel_gap=-1), dict(max_values_per_asset=0), dict(balance_tol_mw=-1), dict(line_tol_mw=-1)):
            check(f"invalid argument {kw} raises ValueError", raises(ValueError, lambda kw=kw: ExactDiscreteSolver(**kw)))
        v = ExactDiscreteSolver(tighten_bounds=False, encoding="bounded")
        check("formulator keyword arguments pass through", v.tighten_bounds is False and v.encoding == "bounded")

    # ================================================================== [2] value sets
    def s2():
        sv = mk()
        bqm, _ = sv._formulate_qubo(NET5)
        n_ok = 0
        for et, idx, reg, bus in sv._dispatch_assets(NET5):
            vals, masks = sv._values(reg)
            w = reg["weights"]
            lo, hi = sv._reg_span(reg)
            ind = {round(reg["min"] + sum(w[k] for k in range(len(w)) if (m >> k) & 1), 9) for m in range(1 << len(w))} if len(w) <= 14 else None
            ok = (len(vals) == len(masks) and bool(np.all(np.diff(vals) > 0)) and abs(vals[0] - lo) < 1e-6 and abs(vals[-1] - hi) < 1e-6
                  and all(abs(reg["min"] + sum(w[k] for k in range(len(w)) if (m >> k) & 1) - v) < 1e-6 for v, m in zip(vals, masks))
                  and (ind is None or ind == {round(float(v), 9) for v in vals}))
            n_ok += ok
            check(f"{et}_{idx}: values sorted, within [min, max], each mask reproduces its value, equal to an independent subset-sum set", ok,
                  f"{len(vals)} values from {len(w)} bits")
        check("every dispatch asset was checked", n_ok == sum(1 for _ in sv._dispatch_assets(NET5)))
        big = mk(max_values_per_asset=3)
        big._formulate_qubo(NET5)
        reg = next(r for _, _, r, _ in big._dispatch_assets(NET5) if len(r["bits"]) > 2)
        check("the value cap raises a clear RuntimeError", raises(RuntimeError, lambda: big._values(reg)))

    # ================================================================== [3] end-to-end case5
    def s3():
        sv = mk()
        t0 = time.time()
        sol, md = sv.solve_opf(NET5)
        wall = time.time() - t0
        S["main"] = (sol, md, sv)
        st, prim, strict, feas = ST(md), PRIM(md), STRICT(md), sol["grid_state"]["feasibility"]
        check("status is Success", md["status"] == "Success", md["status"][:120])
        generic("case5", sol, md)
        check("solver name", md["solver_name"] == "highs_milp_discrete_exact_dc_ptdf", md["solver_name"])
        check("a cost was reported and the solution is feasible by the decoder", sol["cost_eur_per_hr"] is not None and feas["is_feasible"] is True)
        check("optimality is proven; the gap is zero and the dual bound equals the objective",
              md["algorithmic_metrics"]["proven_optimal"] is True and (prim["gap_pct"] is None or prim["gap_pct"] < 1e-6)
              and (prim["dual_bound"] is None or abs(prim["dual_bound"] - prim["objective"]) <= 1e-4 * max(1.0, abs(prim["objective"]))),
              f"objective {prim['objective']:.3f}, dual bound {prim['dual_bound']}, nodes {prim['nodes']}")
        check("the MILP objective equals the decoder's cost", abs(prim["objective"] - sol["cost_eur_per_hr"]) < 0.01 and abs(prim["objective_minus_decoded_cost"]) < 0.01,
              f"{prim['objective']:.3f} vs {sol['cost_eur_per_hr']:.3f}")
        values = {"gen": {int(k): v["p_mw"] for k, v in sol["generator_dispatch_mw"].items()},
                  "sgen": {int(k): v["p_mw"] for k, v in sol["static_generator_dispatch_mw"].items()},
                  "ext_grid": {int(k): v["p_mw"] for k, v in sol["slack_dispatch_mw"].items()}}
        check("reported cost equals the cost recomputed from the reported dispatch", abs(sv._total_true_cost(values) - sol["cost_eur_per_hr"]) < 2.0)
        check("generation equals load after the slack rebalance", abs(feas["total_generation_mw"] - feas["total_load_mw"]) < 0.01)
        worst, off_grid = 0.0, []
        sv._formulate_qubo(NET5)
        grids = {(et, idx): sv._values(reg)[0] for et, idx, reg, _ in sv._dispatch_assets(NET5)}
        for et, key in (("gen", "generator_dispatch_mw"), ("sgen", "static_generator_dispatch_mw"), ("ext_grid", "slack_dispatch_mw")):
            for idx, v in sol[key].items():
                lo, hi = sv._asset_bounds(NET5, et, int(idx))
                worst = max(worst, lo - v["p_mw"], v["p_mw"] - hi)
                if et != "ext_grid" and np.min(np.abs(grids[(et, int(idx))] - v["p_mw"])) > 2e-3:
                    off_grid.append((et, idx))
        check("dispatch respects the asset limits", worst <= 1e-3, f"worst {max(worst, 0):.2e} MW")
        check("generator and sgen dispatch lies on the encoding grid (the reference ext_grid absorbs the rest)", not off_grid, str(off_grid))
        tol = feas["tolerance_mw"]
        over = max((abs(feas["line_flows_mw"].get(ln["idx"], 0.0)) - ln["p_max"] for ln in sv._lines if ln["p_max"] > 0), default=0.0)
        check("line flows are within the limits plus the tolerance", over <= tol + 1e-6, f"max excess {over:.3f} MW")
        check("max_line_loading_percent is consistent with the flows",
              abs(sol["grid_state"]["max_line_loading_percent"] - round(max(abs(feas["line_flows_mw"].get(ln["idx"], 0.0)) / ln["p_max"] * 100.0 for ln in sv._lines if ln["p_max"] > 0), 3)) < 1e-9)
        tm = md["execution_time_seconds"]
        check("timing: parts do not exceed the total; total matches the wall clock", sum(v for k, v in tm.items() if k != "total") <= tm["total"] + 1e-3 and abs(tm["total"] - wall) < 0.06,
              f"total {tm['total']}s, MILP {tm['solve_cpu_milp']}s")
        mdl = st["model"]
        n_assets = sum(1 for _ in sv._dispatch_assets(NET5))
        n_mon = sum(1 for ln in sv._lines if ln["p_max"] > 0)
        check("model: assets, binary columns, search-space size", mdl["n_assets"] == n_assets and mdl["n_binary_columns"] == sum(mdl["values_per_asset"].values())
              and abs(mdl["log10_search_space"] - round(sum(math.log10(v) for v in mdl["values_per_asset"].values()), 2)) < 1e-9, f"{mdl['n_binary_columns']} columns, 10^{mdl['log10_search_space']} combinations")
        check("model: constraint count (one-hot rows + balance + monitored lines + rebalance row)", prim["rows"] == n_assets + 1 + n_mon + 1 and strict["rows"] == n_assets + 1 + n_mon,
              f"primary {prim['rows']}, strict {strict['rows']}")
        check("the decoder tolerance and primary tolerances agree", st["decoder_tolerance_mw"] == 10.0 and prim["balance_tol_mw"] == 10.0 and prim["line_tol_mw"] == 10.0)
        check("strict reference: optimal or a clearly worded infeasibility", strict["verdict"] == "optimal" or strict["verdict"].startswith("infeasible"), strict["verdict"][:90])
        if strict["proven_optimal"]:
            check("the primary optimum is never above the strict one (it relaxes it)", sol["cost_eur_per_hr"] <= strict["decoded_cost"] + 1e-6 and strict["primary_minus_strict_cost"] <= 1e-6,
                  f"primary {sol['cost_eur_per_hr']:.3f}, strict {strict['decoded_cost']:.3f}")
            check("the strict solution is balanced exactly (raw imbalance below 0.001 MW)", abs(strict["raw_imbalance_mw"]) < 1e-3, f"{strict['raw_imbalance_mw']}")
        hm = md["hardware_metrics"]
        check("hardware block: a perfect classical solver", hm["perfect_logical_solver"] is True and hm["logical_qubits"] == md["problem_complexity"]["quantum_domain_qubo"]["total_logical_qubits"]
              and hm["qpu_target"] == "classical_cpu_exact_milp" and md["hardware_feasibility_report"]["applicable"] is False)
        check("settings and run record", md["solver_settings"]["time_limit_s"] == 30.0 and md["solver_settings"]["compute_strict"] is True and bool(md["run"]["started_utc"]) and "scipy" in md["run"]["software"])
        info_(f"case5: primary exact cost {sol['cost_eur_per_hr']:.3f}, strict {strict.get('decoded_cost')}, continuous optimum {REF5:.3f} "
              f"({100 * (sol['cost_eur_per_hr'] - REF5) / REF5:+.2f}% primary); strict verdict: {strict['verdict'][:70]}; raw imbalance of the primary solution {feas['raw_imbalance_mw']}")

    # ================================================================== [4] exhaustive enumeration
    def s4():
        if NO_BRUTE:
            info_("skipped (--no-brute-force)")
            return
        sv = None
        for prec in (100.0, 150.0, 200.0, 250.0, 300.0, 400.0):
            cand = mk(mw_precision=prec)
            bq, _ = cand._formulate_qubo(NET5)
            if 1 <= len(bq.variables) <= 16:
                sv, bqm, pu = cand, bq, prec
                break
        if sv is None:
            info_("no coarse precision gives at most 16 QUBO variables; skipped")
            return
        disp_bits = {b for _, _, reg, _ in sv._dispatch_assets(NET5) for b in reg["bits"]}
        cache, best_p, best_s, border, n_feas = {}, None, None, False, 0
        ex = dimod.ExactSolver().sample(bqm)
        for d in ex.data(["sample"]):
            key = tuple(sorted((k, v) for k, v in d.sample.items() if k in disp_bits))
            if key in cache:
                continue
            out = sv._decode_solution(dict(d.sample), NET5)
            f = out[4]
            cache[key] = True
            if not f["is_feasible"]:
                continue
            n_feas += 1
            best_p = out[3] if best_p is None else min(best_p, out[3])
            imb, vio = abs(f["raw_imbalance_mw"]), f["max_line_violation_mw"]
            if imb <= 5e-4 and vio <= 5e-4:
                best_s = out[3] if best_s is None else min(best_s, out[3])
            elif 5e-4 < imb < 1e-2 or 5e-4 < vio < 1e-2:
                border = True
        sol, md = sv.solve_opf(NET5)
        print(f"    precision {pu} MW -> {len(bqm.variables)} QUBO variables, {len(cache)} distinct dispatches decoded, {n_feas} feasible")
        check("the primary optimum equals the exhaustive minimum over all feasible dispatches (decoder feasibility and cost)",
              best_p is not None and md["status"] == "Success" and abs(sol["cost_eur_per_hr"] - best_p) < 1e-6, f"MILP {sol['cost_eur_per_hr']} vs enumeration {best_p}")
        s = STRICT(md)
        if border:
            info_("borderline states (0.0005 to 0.01 MW from balance) exist; the strict comparison is skipped")
        elif best_s is None:
            check("strict reference: enumeration finds no exactly balanced feasible dispatch, the MILP agrees", not s.get("proven_optimal", False), s.get("verdict", "")[:80])
        else:
            check("strict reference equals the exhaustive minimum over exactly balanced feasible dispatches", s.get("proven_optimal") and abs(s["decoded_cost"] - best_s) < 1e-6,
                  f"MILP {s.get('decoded_cost')} vs enumeration {best_s}")
        if best_s is not None and REF5:
            info_(f"discretisation at {pu} MW: strict discrete optimum {best_s:.2f} vs continuous {REF5:.2f} ({100 * (best_s - REF5) / REF5:+.2f}%)")
        REPORT["brute_force"] = {"precision": pu, "variables": len(bqm.variables), "enumerated_primary": best_p, "enumerated_strict": best_s, "milp_primary": sol["cost_eur_per_hr"]}

    # ================================================================== [5] every setting
    VARIANTS = []

    def add(label, kw, fn=None, quick=False, ok_status=("Success",)):
        VARIANTS.append((label, kw, fn, quick, ok_status))

    main_cost = lambda: S["main"][0]["cost_eur_per_hr"]
    add("compute_strict=False", dict(compute_strict=False), lambda sol, md, sv: [("no strict reference block", "strict_reference" not in ST(md) and "strict_reference" not in ST(md), "")], quick=True)
    add("mip_rel_gap=0.5", dict(mip_rel_gap=0.5), lambda sol, md, sv: [("the gap tolerance is recorded and the cost is not below the exact optimum", md["solver_settings"]["mip_rel_gap"] == 0.5 and sol["cost_eur_per_hr"] >= main_cost() - 1e-6, f"{sol['cost_eur_per_hr']}")])
    add("explicit balance_tol_mw=10, line_tol_mw=10", dict(balance_tol_mw=10.0, line_tol_mw=10.0), lambda sol, md, sv: [("same optimum as the decoder tolerance", abs(sol["cost_eur_per_hr"] - main_cost()) < 1e-6, "")], quick=True)
    add("feasibility_tol_mw=50 (looser)", dict(feasibility_tol_mw=50.0), lambda sol, md, sv: [("not costlier than the default tolerance", sol["cost_eur_per_hr"] <= main_cost() + 1e-6, f"{sol['cost_eur_per_hr']:.2f} vs {main_cost():.2f}"),
        ("tolerance recorded", ST(md)["decoder_tolerance_mw"] == 50.0, "")], quick=True)
    add("feasibility_tol_mw=1 (tighter)", dict(feasibility_tol_mw=1.0), lambda sol, md, sv: [("not cheaper than the default tolerance (or infeasible)", sol["cost_eur_per_hr"] is None or sol["cost_eur_per_hr"] >= main_cost() - 1e-6, f"{sol['cost_eur_per_hr']}")],
        ok_status=("Success", "Infeasible"))
    add("mw_precision=20", dict(mw_precision=20.0), lambda sol, md, sv: [("fewer binary columns than at 10 MW", ST(md)["model"]["n_binary_columns"] < ST(S["main"][1])["model"]["n_binary_columns"], f"{ST(md)['model']['n_binary_columns']} vs {ST(S['main'][1])['model']['n_binary_columns']}")], quick=True)
    add("encoding=unary", dict(encoding="unary"), lambda sol, md, sv: [("encoding recorded", md["problem_complexity"]["encoding"] == "unary", "")])
    add("encoding=bounded", dict(encoding="bounded"), lambda sol, md, sv: [("encoding recorded", md["problem_complexity"]["encoding"] == "bounded", "")])
    add("tighten_bounds=False", dict(tighten_bounds=False), lambda sol, md, sv: [("info", True, f"strict verdict: {STRICT(md).get('verdict', '')[:60]}; primary raw imbalance {sol['grid_state']['feasibility']['raw_imbalance_mw']} (presolve run: {S['main'][0]['grid_state']['feasibility']['raw_imbalance_mw']}); strict cost {STRICT(md).get('decoded_cost')}")])
    add("decode_with_full_ptdf=False", dict(decode_with_full_ptdf=False), lambda sol, md, sv: [("MILP and decoder use the same (truncated) PTDF", abs(PRIM(md)["objective_minus_decoded_cost"]) < 0.01, "")], ok_status=("Success", "Infeasible"))
    add("formulation=dc_theta (dispatch-grid problem)", dict(formulation="dc_theta"), lambda sol, md, sv: [("angle discretisation is flagged as not modelled", ST(md)["model"]["angle_discretisation_modelled"] is False and sol["grid_state"]["max_voltage_pu"] == 1.0, "")],
        ok_status=("Success", "Infeasible"))
    add("time_limit_s=1e-6", dict(time_limit_s=1e-6), lambda sol, md, sv: [("handled without an exception", True, md["status"][:90])], ok_status=("Success", "Failed", "Infeasible"))
    add("max_values_per_asset=3", dict(max_values_per_asset=3), lambda sol, md, sv: [("clear failure message and error type", "representable values" in md["status"] and md.get("error", "").startswith("RuntimeError"), md["status"][:90]),
        ("no cost, infeasible, hardware block still consistent", sol["cost_eur_per_hr"] is None and sol["grid_state"]["feasibility"]["is_feasible"] is False and md["hardware_metrics"]["logical_qubits"] > 0, "")], quick=True, ok_status=("Failed",))

    def matrix():
        print(f"    {'configuration':<48}{'status':<11}{'cost':>11}{'strict':>11}{'columns':>8}{'secs':>7}")
        rows = []
        for label, kw, fn, quick, ok_status in VARIANTS:
            if QUICK and not quick:
                continue
            try:
                sv = mk(**kw)
                t0 = time.time()
                sol, md = sv.solve_opf(NET5)
                dt = time.time() - t0
            except Exception as exc:
                check(f"{label}: solve_opf returned", False, f"{type(exc).__name__}: {exc}")
                continue
            st = md["status"]
            cost, sc = sol["cost_eur_per_hr"], STRICT(md).get("decoded_cost")
            print(f"    {label:<48}{st.split(':')[0][:10]:<11}{('-' if cost is None else format(cost, '.2f')):>11}{('-' if sc is None else format(sc, '.2f')):>11}"
                  f"{ST(md).get('model', {}).get('n_binary_columns', '-'):>8}{dt:>7.2f}")
            check(f"{label}: status is one of {ok_status}", st.split(":")[0].split(" ")[0] in ok_status, st[:100])
            generic(label, sol, md)
            if fn:
                for name, ok, detail in fn(sol, md, sv):
                    check(f"{label}: {name}", ok, detail)
            rows.append({"configuration": label, "status": st, "cost": cost, "strict_cost": sc, "seconds": dt})
        REPORT["settings_matrix"] = rows

    # ================================================================== [6] status paths
    def s6():
        orig = globals()["milp"]

        def fake(status, gap=0.2):
            def f(*a, **k):
                r = orig(*a, **k)
                return types.SimpleNamespace(status=status, message="simulated", x=r.x if status in (0, 1) else None, fun=r.fun if status in (0, 1) else None,
                                             mip_gap=gap, mip_dual_bound=(r.fun - 1.0) if status in (0, 1) else None, mip_node_count=5)
            return f
        try:
            globals()["milp"] = fake(1)
            sol, md = mk().solve_opf(NET5)
            check("time-limit stop with a solution: 'Success (not proven optimal ...)', gap and proven flag reported",
                  md["status"].startswith("Success (not proven optimal") and md["algorithmic_metrics"]["proven_optimal"] is False and abs(md["algorithmic_metrics"]["optimality_gap_percent"] - 20.0) < 1e-9
                  and sol["cost_eur_per_hr"] is not None, md["status"][:100])
            generic("simulated time limit", sol, md)
            globals()["milp"] = fake(2)
            sol, md = mk().solve_opf(NET5)
            check("simulated infeasible: status 'Infeasible' with the tolerances, no cost, strict verdict infeasible",
                  md["status"].startswith("Infeasible:") and "10" in md["status"] and sol["cost_eur_per_hr"] is None and STRICT(md)["verdict"].startswith("infeasible"), md["status"][:100])
            generic("simulated infeasible", sol, md)
            globals()["milp"] = fake(3)
            sol, md = mk().solve_opf(NET5)
            check("simulated solver failure: 'Failed: HiGHS ended without a solution'", md["status"].startswith("Failed: HiGHS ended without a solution"), md["status"][:100])
            generic("simulated failure", sol, md)
        finally:
            globals()["milp"] = orig

        sv = mk()
        sv._decode_solution = lambda sample, net: ({}, {}, {}, 1.0, {"is_feasible": False, "line_flows_mw": {}})
        sol, md = sv.solve_opf(NET5)
        check("the decoder cross-check: an optimum the decoder rejects becomes 'Failed: ... disagrees with the decoder'", md["status"].startswith("Failed: the MILP optimum disagrees with the decoder"), md["status"][:110])
        generic("decoder disagreement", sol, md)

        sv = mk()
        sv._formulate_qubo = lambda net: (_ for _ in ()).throw(RuntimeError("boom"))
        sol, md = sv.solve_opf(NET5)
        check("a formulation exception is caught: 'Failed: boom', error type recorded, no cost", md["status"] == "Failed: boom" and md.get("error") == "RuntimeError: boom" and sol["cost_eur_per_hr"] is None)
        generic("formulation failure", sol, md)

        sv = mk()
        sv._dispatch_assets = lambda net: iter(())
        sol, md = sv.solve_opf(NET5)
        check("no dispatch variables: caught as a failed solve", md["status"].startswith("Failed"), md["status"][:100])

        net = copy.deepcopy(NET5)
        net.load["p_mw"] = net.load["p_mw"] * 5.0
        sol, md = mk().solve_opf(net)
        check("a network whose load exceeds all generation is reported Infeasible, never as a solution", md["status"].startswith(("Infeasible", "Failed")) and sol["cost_eur_per_hr"] is None, md["status"][:100])
        if md["status"].startswith("Infeasible"):
            check("its strict reference agrees", STRICT(md)["verdict"].startswith("infeasible"))
        generic("overloaded network", sol, md)

    # ================================================================== [7] determinism, reuse
    def s7():
        a, b = mk().solve_opf(NET5), mk().solve_opf(NET5)
        check("a deterministic solver: two runs give the identical solution and objective", a[0] == b[0] and PRIM(a[1])["objective"] == PRIM(b[1])["objective"])
        sv = mk()
        net9, _ = prep("case9")
        x, y, z = sv.solve_opf(NET5), sv.solve_opf(net9), sv.solve_opf(NET5)
        check("one instance, three solves (case5, case9, case5): all succeed", all(t[1]["status"] == "Success" for t in (x, y, z)), f"{[t[1]['status'][:12] for t in (x, y, z)]}")
        check("no state leaks between solves", x[0] == z[0] and PRIM(x[1])["objective"] == PRIM(z[1])["objective"])
        check("the model follows the network", ST(x[1])["model"]["n_binary_columns"] != ST(y[1])["model"]["n_binary_columns"])

    # ================================================================== [8] networks vs SA
    def s8():
        names = ["case4gs", "case5", "case9"] + ([] if (QUICK or NO_EXTRA) else ["case14", "case30"])
        print(f"    {'network':<9}{'status':<11}{'columns':>8}{'exact':>11}{'strict':>11}{'continuous':>12}{'SA best':>11}{'exact<=SA':>10}{'MILP s':>8}")
        rows = []
        for nm in names:
            try:
                net, ref = prep(nm)
                sv = mk(time_limit_s=60.0)
                sol, md = sv.solve_opf(net)
            except Exception as exc:
                check(f"{nm}: solved", False, f"{type(exc).__name__}: {exc}")
                continue
            cost, sc = sol["cost_eur_per_hr"], STRICT(md).get("decoded_cost")
            sa_best = None
            if SimulatedAnnealingSolver is not None:
                _, mda = SimulatedAnnealingSolver(formulation="dc_ptdf", mw_precision=10.0, num_reads=400, num_sweeps=1000, seed=3).solve_opf(copy.deepcopy(net))
                sa_best = (mda["algorithmic_metrics"]["sampler_stats"].get("stage_quality", {}).get("raw", {}) or {}).get("lowest_cost_among_feasible")
            ok = None if (cost is None or sa_best is None) else cost <= sa_best + 1e-6
            print(f"    {nm:<9}{md['status'].split(':')[0].split(' ')[0][:10]:<11}{ST(md).get('model', {}).get('n_binary_columns', '-'):>8}{('-' if cost is None else format(cost, '.2f')):>11}"
                  f"{('-' if sc is None else format(sc, '.2f')):>11}{('-' if ref is None else format(ref, '.2f')):>12}{('-' if sa_best is None else format(sa_best, '.2f')):>11}{str(ok):>10}{md['execution_time_seconds']['solve_cpu_milp']:>8.2f}")
            if ref is not None:
                check(f"{nm}: solved to proven optimality", md["status"] == "Success" and md["algorithmic_metrics"]["proven_optimal"] is True, md["status"][:100])
            else:
                check(f"{nm}: no continuous reference; the exact solver returned a well-formed, non-failed result", not md["status"].startswith("Failed"), md["status"][:100])
                info_(f"{nm}: exact status '{md['status'][:70]}' (an Infeasible here confirms the network is infeasible after the ext_grid change)")
            if ok is not None:
                check(f"{nm}: the exact optimum is not above the best feasible cost the logical SA found (the sampler can never beat it)", ok, f"exact {cost:.3f} vs SA {sa_best:.3f}")
            generic(nm, sol, md)
            rows.append({"network": nm, "status": md["status"], "exact": cost, "strict": sc, "continuous": ref, "sa_best": sa_best, "milp_seconds": md["execution_time_seconds"]["solve_cpu_milp"]})
        REPORT["networks"] = rows

    # ================================================================== [9] example record
    def s9():
        sol, md, sv = S["main"]
        doc = {"settings": md["solver_settings"], "solution": sol, "metadata": md}
        with open(OUT_CASE5, "w") as fh:
            json.dump(doc, fh, indent=1)
        with open(OUT_CASE5) as fh:
            back = json.load(fh)
        check("the example record was written and reloads", back["metadata"]["status"] == "Success" and back["solution"]["cost_eur_per_hr"] == sol["cost_eur_per_hr"])
        prev = copy.deepcopy(doc)
        prev["metadata"]["problem_complexity"] = {"keys": sorted(prev["metadata"]["problem_complexity"])}
        print(f"\n    ---- preview of {OUT_CASE5} (lists cut to 3 items; the file has everything) ----")
        print(json.dumps(trim(prev), indent=1))
        print("    ---- end of preview ----")

    guarded("[1] construction and validation", s1)
    guarded("[2] value sets of the encoded assets", s2)
    guarded("[3] end-to-end case5: solution, metadata, internal consistency", s3)
    guarded("[4] exhaustive enumeration of a coarse QUBO against the MILP (primary and strict)", s4)
    guarded("[5] every setting", matrix)
    guarded("[6] status paths: not proven optimal, infeasible, solver failure, decoder disagreement, exceptions", s6)
    guarded("[7] determinism and instance reuse", s7)
    guarded("[8] several networks, and the sampler can never beat the exact optimum", s8)
    guarded("[9] the example result record", s9)

    section("SUMMARY")
    failed = [c for c in CHECKS if not c[1]]
    print(f"checks: {len(CHECKS) - len(failed)} passed, {len(failed)} failed")
    for name, _, detail in failed:
        print(f"  FAILED: {name}  {detail}")
    with open(OUT_JSON, "w") as fh:
        json.dump({"settings": {"quick": QUICK, "no_brute_force": NO_BRUTE, "no_extra_cases": NO_EXTRA, "no_sa": NO_SA}, "checks": CHECKS, "report": REPORT}, fh, default=str, indent=1)
    print(f"details written to {OUT_JSON}; example record in {OUT_CASE5}")
    sys.exit(1 if failed else 0)