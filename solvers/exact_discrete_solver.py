"""Exact optimum of the DISCRETISED OPF: the baseline the samplers are judged against.

Model (solved to proven optimality by HiGHS, a deterministic branch-and-bound MILP):
  * Every dispatch asset takes one value from the set of values its QUBO encoding can represent (all subset sums of the
    encoding weights above the lower bound), so the search space is exactly the one the QUBO samplers explore. One binary
    per (asset, value), exactly one chosen per asset. Costs are the TRUE costs (exact PWL / polynomial), not the quadratic fit.
  * Constraints: power balance and line limits (full PTDF, the decoder's own physics).
Two solves, both reported:
  primary          feasibility exactly as the decoder / samplers define it: |imbalance| <= tolerance (default: the formulator's
                   feasibility tolerance), line flows <= limit + tolerance, and the reference ext_grid optionally absorbs the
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
from copy import copy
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
        strict reference. balance_tol_mw / line_tol_mw apply to the formulated dispatch grid after bound tightening
        (None = the decoder's tolerance)."""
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
        ref_lo, ref_hi = self._last._model.bounds["ext_grid", self._ref_ext]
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
            if np.isinf(ln["p_max"]):
                continue
            h = H[ln["idx"]]
            base = -sum(h[pos[b]] * ld for b, ld in self._load_mw.items())
            rows.append(block_row(lambda a: h[pos[a["bus"]]] * a["v"]))
            lb.append(-(ln["p_max"] + tol_l) - base); ub.append(ln["p_max"] + tol_l - base)

        if adjust_ref:                                                          # rebalanced reference stays inside its bounds
            rows.append(block_row(lambda a: 0.0 * a["v"] if a["ref"] else a["v"]))
            lb.append(L - ref_hi); ub.append(L - ref_lo)

        adjust = bool(adjust_ref and ref_linear)
        n_cuts = 0
        if use_cuts:
            r_lo, r_hi = ref_lo, ref_hi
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
        exact_cost = not adjust_ref or ref_linear
        proven = res.status == 0 and x is not None and gap == 0 and exact_cost
        info = {"status_code": int(res.status), "message": str(res.message), "proven_optimal": bool(proven),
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

    def _decode_dispatch(self, sample, net, balance_tol, line_tol, rebalance):
        # Reuse the formulator's output layout without changing its settings between solves.
        decoder = copy(self)
        decoder.feasibility_tol_mw = max(balance_tol, line_tol)
        decoder.rebalance_slack = rebalance
        result = decoder._decode_solution(sample, net)
        feas = result[-1]
        raw_balance_ok = abs(feas["raw_imbalance_mw"]) <= balance_tol
        lines_ok = feas["max_line_violation_mw"] <= line_tol
        feas.update(balance_tol_mw=balance_tol, line_tol_mw=line_tol)
        feas["raw_feasible"] &= raw_balance_ok and lines_ok
        feas["reported_feasible"] &= lines_ok and (rebalance or raw_balance_ok)
        feas["is_feasible"] = raw_balance_ok and feas["reported_feasible"]
        return result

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
            problem = self.formulate(net)
            bqm, complexity = problem.bqm, problem.complexity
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
            p, xp, offs = self._milp(assets, tol_b, tol_l, adjust_ref=self.rebalance_slack and tol_b > 0)
            strict = self._milp(assets, _STRICT_TOL, _STRICT_TOL, adjust_ref=False) if self.compute_strict else None
            solve_t = time.time() - t0

            t0 = time.time()
            stats = {"model": {"n_assets": len(assets), "n_binary_columns": p["columns"], "n_constraints": p["rows"],
                               "values_per_asset": {f"{a['et']}_{a['idx']}": len(a["v"]) for a in assets},
                               "log10_search_space": round(sum(math.log10(len(a["v"])) for a in assets), 2),
                               "angle_discretisation_modelled": False if self.formulation == "dc_theta" else None},
                     "decoder_tolerance_mw": tol_dec}
            stats["primary"] = {k: v for k, v in p.items()}
            if xp is not None:
                sample = self._sample(assets, offs, xp)
                dispatch, sgen_dispatch, slack_dispatch, cost, feasibility = self._decode_dispatch(sample, net, tol_b, tol_l, self.rebalance_slack)
                stats["primary"]["decoded_cost"] = cost
                stats["primary"]["objective_minus_decoded_cost"] = p["objective"] - cost
                if not feasibility["is_feasible"] or abs(p["objective"] - cost) > 0.01 + 1e-6 * abs(cost):
                    status = ("Failed: the MILP optimum disagrees with the decoder "
                              f"(feasible={feasibility['is_feasible']}, objective {p['objective']:.3f} vs decoded cost {cost:.3f})")
                elif p["proven_optimal"]:
                    status = "Success"
                else:
                    status = "Success (decoded dispatch feasible, dispatch-cost optimality unproven)"
            elif p["status_code"] == 2:
                status = (f"Infeasible: no discrete dispatch satisfies balance (+-{tol_b} MW) and the line limits (+{tol_l} MW)")
            else:
                status = f"Failed: HiGHS ended without a solution ({p['message'][:100]})"

            if strict is not None:
                sinfo, sx, soffs = strict
                ref_doc = {k: v for k, v in sinfo.items()}
                if sx is not None:
                    sd = self._decode_dispatch(self._sample(assets, soffs, sx), net, _STRICT_TOL, _STRICT_TOL, False)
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
            loads = [abs(feasibility["line_flows_mw"].get(ln["idx"], 0.0)) / ln["p_max"] * 100.0 for ln in self._lines if 0 < ln["p_max"] < np.inf]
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


if __name__ == "__main__":
    import pandapower as pp
    from pandapower.networks import case5

    # A 10 MW corridor connects a cheap generator to a 20 MW load.
    net = pp.create_empty_network()
    local, remote = (pp.create_bus(net, vn_kv=100) for _ in range(2))
    ext = pp.create_ext_grid(net, local, min_p_mw=0, max_p_mw=20)
    gen = pp.create_gen(net, remote, p_mw=0, min_p_mw=0, max_p_mw=20, controllable=True)
    pp.create_load(net, local, p_mw=20)
    pp.create_poly_cost(net, gen, "gen", cp1_eur_per_mw=1)
    pp.create_poly_cost(net, ext, "ext_grid", cp1_eur_per_mw=5)
    line = pp.create_line_from_parameters(net, remote, local, 1, 0.1, 1, 0, 10 / (100 * np.sqrt(3)))

    solver = ExactDiscreteSolver(mw_precision=10, tighten_bounds=False)
    for loading, cheap_mw, expected_cost in [(100, 10, 60), (0, 0, 100)]:
        net.line.at[line, "max_loading_percent"] = loading
        sol, meta = solver.solve_opf(net)
        assert meta["status"] == "Success", meta["status"]
        assert sol["grid_state"]["feasibility"]["is_feasible"]
        assert np.isclose(sol["generator_dispatch_mw"][gen]["p_mw"], cheap_mw)
        assert np.isclose(sol["slack_dispatch_mw"][ext]["p_mw"], 20 - cheap_mw)
        assert np.isclose(sol["cost_eur_per_hr"], expected_cost)
        strict = meta["algorithmic_metrics"]["solver_stats"]["strict_reference"]
        assert strict["proven_optimal"] and np.isclose(strict["decoded_cost"], expected_cost)
    # A 15 MW load sits between grid points. Slack repair should be an explicit choice.
    net.load.at[net.load.index[0], "p_mw"] = 15
    for repair, slack_mw in [(False, 10), (True, 15)]:
        solver = ExactDiscreteSolver(mw_precision=10, tighten_bounds=False, balance_tol_mw=5, rebalance_slack=repair)
        sol, meta = solver.solve_opf(net)
        assert meta["status"] == "Success", meta["status"]
        assert np.isclose(sol["slack_dispatch_mw"][ext]["p_mw"], slack_mw)
        assert np.isclose(sol["cost_eur_per_hr"], 5 * slack_mw)
        assert meta["algorithmic_metrics"]["solver_stats"]["strict_reference"]["status_code"] == 2
    print("Exact dispatch, corridor limit, and slack repair checks passed.")

    # Use the same network and dispatch grid in both solver demonstrations.
    net = case5()
    solver = ExactDiscreteSolver(mw_precision=10)
    print("\ncase5 | Exact discrete | DC-PTDF | radix | 10 MW grid")
    sol, meta = solver.solve_opf(net)
    print(f"Status = {meta['status']} | elapsed = {meta['execution_time_seconds']['total']:.3f} s | logical bits = {meta['hardware_metrics']['logical_qubits']}")
    assert sol["cost_eur_per_hr"] is not None, meta["status"]

    grid = sol["grid_state"]
    feas = grid["feasibility"]
    print(f"Dispatch cost = {sol['cost_eur_per_hr']:.2f} EUR/h | feasible = {feas['is_feasible']}")
    for group, key in [("gen", "generator_dispatch_mw"), ("sgen", "static_generator_dispatch_mw"), ("ext_grid", "slack_dispatch_mw")]:
        for idx, dispatch in sol[key].items():
            print(f"  {group} {idx} (bus {net[group].at[idx, 'bus']}) = {dispatch['p_mw']:.2f} MW")
    print(f"Generation = {feas['total_generation_mw']:.2f} MW | load = {feas['total_load_mw']:.2f} MW | imbalance = {feas['raw_imbalance_mw']:+.3f} MW")
    print(f"Peak line loading = {grid['max_line_loading_percent']:.2f}% | largest overload = {feas['max_line_violation_mw']:.3f} MW")
    primary = meta["algorithmic_metrics"]["solver_stats"]["primary"]
    print(f"Proven optimal = {primary['proven_optimal']} | MILP gap = {primary['gap_pct']}%")
    assert feas["is_feasible"], meta["status"]
    assert np.isclose(sol["cost_eur_per_hr"], primary["objective"])
