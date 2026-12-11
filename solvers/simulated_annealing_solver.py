"""Logical simulated annealing solver: the QUBO is sampled directly with SA, with no embedding and no hardware effects.

It is the perfect-logical reference of the pipeline. Its search error (against the discrete exact optimum) is what a
good classical annealer achieves on the discretised problem; whatever the emulated QPU loses relative to it comes from
embedding, chains, limited precision, control errors, temperature and the sampler's dynamics.

The output has the same layout as the emulated-QPU solver so the two can be compared directly: stage quality with a
feasibility rate and its 95% interval, violation counts, and the best costs.

postprocess : None (default) | "logical". "logical" runs greedy steepest descent (Ocean's SteepestDescentSolver) on every
              read, like the emulator's logical stage. The raw SA output is ALWAYS decoded and reported as well, so the
              effect of the descent is visible. For a like-for-like comparison with an emulator run, give both the same
              postprocess setting.
Penalty diagnostics: whether the lowest-QUBO-energy state is feasible, and how many distinct infeasible states lie below
              the best feasible one. These depend only on the formulation (penalty weights), not on any solver.
"""
import datetime
import json
import math
import time
from importlib import metadata as _md

import numpy as np

from solvers.qubo_formulator import QuboFormulator

try:
    from dwave.samplers import SimulatedAnnealingSampler as _SASampler
except ImportError:                                  # older installations
    from neal import SimulatedAnnealingSampler as _SASampler
try:
    from dwave.samplers import SteepestDescentSolver as _SteepestDescent
except ImportError:
    _SteepestDescent = None

_RESERVED = ("num_reads", "num_sweeps", "seed")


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


def _wilson(k, n, z=1.96):
    """95% Wilson interval for a proportion, in percent."""
    if n == 0:
        return [None, None]
    p, d = k / n, 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [100.0 * (c - h), 100.0 * (c + h)]


def _version(*names):
    for n in names:
        try:
            return {n: _md.version(n)}
        except _md.PackageNotFoundError:
            continue
    return {}


class SimulatedAnnealingSolver(QuboFormulator):
    def __init__(self, formulation="dc_ptdf", num_reads=500, num_sweeps=3000,
                 mw_precision=10.0, seed=42, max_decode=None, *,
                 postprocess=None, sampler_kwargs=None, **kwargs):
        """
        seed        : integer, or None for a random seed (the seed actually used is always recorded in the metadata).
                      The default was None in earlier versions.
        max_decode  : cap on how many DISTINCT states (lowest energy first) are decoded and feasibility-checked per stage.
                      None decodes all of them. With a cap, the feasibility percentages describe the decoded
                      (lowest-energy) part only; the metadata says so (decode_capped).
        postprocess : None | "logical", see the module docstring.
        sampler_kwargs : extra arguments of the SA sampler, e.g. {"beta_range": (0.1, 10.0), "beta_schedule_type": "linear",
                      "num_sweeps_per_beta": 2}. num_reads, num_sweeps and seed are set by this class.
        """
        super().__init__(formulation=formulation, mw_precision=mw_precision, **kwargs)
        if int(num_reads) < 1 or int(num_sweeps) < 1:
            raise ValueError("num_reads and num_sweeps must be >= 1")
        if postprocess not in (None, "logical"):
            raise ValueError("postprocess must be None or 'logical'")
        if postprocess == "logical" and _SteepestDescent is None:
            raise ValueError("postprocess='logical' needs dwave.samplers.SteepestDescentSolver")
        bad = [k for k in (sampler_kwargs or {}) if k in _RESERVED]
        if bad:
            raise ValueError(f"sampler_kwargs must not contain {bad}; set them through the constructor")
        self.num_reads = int(num_reads)
        self.num_sweeps = int(num_sweeps)
        self.seed = seed
        self.max_decode = max_decode
        self.postprocess = postprocess
        self.sampler_kwargs = dict(sampler_kwargs or {})
        self.sampler = _SASampler()

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _violation_flags(feas):
        """True = satisfied. Works with formulator versions that do not report balance_ok / lines_ok / bounds_ok."""
        tol = feas.get("tolerance_mw", 0.0)
        bal = feas.get("balance_ok", abs(feas.get("raw_imbalance_mw", 0.0)) <= tol)
        lin = feas.get("lines_ok", feas.get("max_line_violation_mw", 0.0) <= tol)
        bnd = feas.get("bounds_ok", not (bal and lin and not feas.get("is_feasible", True)))
        return {"balance": bool(bal), "lines": bool(lin), "bounds": bool(bnd)}

    @staticmethod
    def _energy_stats(ss):
        """Energy statistics over the READS of a sampleset (weighted by num_occurrences)."""
        e = np.asarray(ss.record.energy, dtype=float)
        w = np.asarray(ss.record.num_occurrences, dtype=float)
        mean = float(np.average(e, weights=w))
        emin = float(e.min())
        return {"best": emin, "mean": mean, "worst": float(e.max()),
                "std": float(math.sqrt(np.average((e - mean) ** 2, weights=w))),
                "fraction_of_reads_at_lowest_energy": float(w[e <= emin + 1e-9 * max(1.0, abs(emin))].sum() / w.sum())}

    def _decode_set(self, ss, net):
        """Decodes the distinct states of a sampleset, lowest energy first. Counts are weighted by num_occurrences."""
        agg = ss.aggregate()
        rows = list(agg.data(["sample", "energy", "num_occurrences"], sorted_by="energy"))
        n_total = int(sum(int(r.num_occurrences) for r in rows))
        capped = bool(self.max_decode) and len(rows) > int(self.max_decode)
        n_unique_total = len(rows)
        if capped:
            rows = rows[: int(self.max_decode)]
        n_reads = n_feas = n_infeasible_states_before = 0
        best_e = best_c = best_any = None
        viol = {"balance": 0, "lines": 0, "bounds": 0}
        for d in rows:
            occ = int(d.num_occurrences)
            disp, sgen_disp, slack_disp, c, feas = self._decode_solution(dict(d.sample), net)
            row = {"dispatch": disp, "sgen_dispatch": sgen_disp, "slack_dispatch": slack_disp,
                   "cost": c, "feasibility": feas, "qubo_energy": float(d.energy)}
            n_reads += occ
            if best_any is None:
                best_any = row                      # lowest-energy state, feasible or not
            if feas["is_feasible"]:
                n_feas += occ
                if best_e is None:
                    best_e = row                    # first feasible in energy order = lowest-energy feasible
                if best_c is None or c < best_c["cost"]:
                    best_c = row
            else:
                if best_e is None:
                    n_infeasible_states_before += 1
                for k, ok in self._violation_flags(feas).items():
                    if not ok:
                        viol[k] += occ
        return {"n_reads": n_reads, "n_reads_total": n_total, "capped": capped, "n_feasible": n_feas,
                "n_unique_decoded": len(rows), "n_unique_total": n_unique_total,
                "best_feasible_by_energy": best_e, "best_feasible_by_cost": best_c, "best_any": best_any,
                "violations_among_infeasible_reads": viol,
                "n_infeasible_states_below_first_feasible": n_infeasible_states_before}

    @staticmethod
    def _stage_quality(q, es):
        n, k = q["n_reads"], q["n_feasible"]
        be, bc, ba = q["best_feasible_by_energy"], q["best_feasible_by_cost"], q["best_any"]
        return {"n_reads": n, "n_reads_total": q["n_reads_total"], "decode_capped": q["capped"],
                "n_feasible": k, "feasible_pct": (100.0 * k / n) if n else None, "feasible_ci95_pct": _wilson(k, n),
                "n_unique_states_decoded": q["n_unique_decoded"], "n_unique_states_total": q["n_unique_total"],
                "cost_of_lowest_energy_feasible": be["cost"] if be else None,
                "lowest_cost_among_feasible": bc["cost"] if bc else None,
                "violations_among_infeasible_reads": q["violations_among_infeasible_reads"],
                "lowest_energy_state_is_feasible": bool(ba["feasibility"]["is_feasible"]) if ba else None,
                "infeasible_states_below_best_feasible": q["n_infeasible_states_below_first_feasible"],
                "energy": es}

    # ------------------------------------------------------------------ main entry
    def solve_opf(self, net):
        t_start = time.time()
        started = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
        status, cost = "Success", None
        dispatch, sgen_dispatch, slack_dispatch = {}, {}, {}
        feasibility = {"is_feasible": False, "line_flows_mw": {}}
        form_time = samp_time = post_time = decode_time = 0.0
        bqm, complexity, sampler_stats, run, error = None, {}, {}, {}, None
        seed_used = None

        try:
            # 1. Formulation (CPU)
            t0 = time.time()
            problem = self.formulate(net)
            bqm, complexity = problem.bqm, problem.complexity
            form_time = time.time() - t0
            n_vars = len(bqm.variables)

            if n_vars == 0:
                t1 = time.time()
                dispatch, sgen_dispatch, slack_dispatch, cost, feasibility = self._decode_solution({}, net)
                decode_time = time.time() - t1
                status = "Success (0 variables, trivial)" if feasibility["is_feasible"] else "Infeasible: fixed dispatch violates constraints"
            else:
                # 2. Sampling: plain classical SA on the QUBO
                seed_used = (int(self.seed) if self.seed is not None
                             else int(np.random.SeedSequence().entropy % (2 ** 31 - 1)))
                t1 = time.time()
                response = self.sampler.sample(bqm, num_reads=self.num_reads, num_sweeps=self.num_sweeps,
                                               seed=seed_used, **self.sampler_kwargs)
                samp_time = time.time() - t1
                run["sampler_info"] = _safe(dict(response.info))     # includes the beta range that was actually used

                # 3. Optional greedy descent on every read (the raw reads are kept)
                raw_ss, final_ss = response, response
                if self.postprocess == "logical":
                    t2 = time.time()
                    final_ss = _SteepestDescent().sample(bqm, initial_states=raw_ss, seed=seed_used)
                    post_time = time.time() - t2

                # 4. Decoding: every distinct state of each stage (lowest energy first)
                t3 = time.time()
                es_raw = self._energy_stats(raw_ss)
                raw_q = self._decode_set(raw_ss, net)
                if final_ss is raw_ss:
                    es_fin, final_q = es_raw, raw_q
                else:
                    es_fin = self._energy_stats(final_ss)
                    final_q = self._decode_set(final_ss, net)
                decode_time = time.time() - t3

                chosen = final_q["best_feasible_by_energy"]
                if chosen is not None:
                    status = "Success"
                else:
                    chosen = final_q["best_any"]
                    fl = self._violation_flags(chosen["feasibility"])
                    status = (f"Infeasible: no feasible sample among {final_q['n_unique_decoded']} decoded states "
                              f"({final_q['n_reads']} reads); lowest-energy sample violates: "
                              f"balance={not fl['balance']}, lines={not fl['lines']}, bounds={not fl['bounds']}")
                dispatch, sgen_dispatch = chosen["dispatch"], chosen["sgen_dispatch"]
                slack_dispatch, cost, feasibility = chosen["slack_dispatch"], chosen["cost"], chosen["feasibility"]

                stage_raw = self._stage_quality(raw_q, es_raw)
                stage_fin = stage_raw if final_ss is raw_ss else self._stage_quality(final_q, es_fin)
                sampler_stats = {
                    # keys of the earlier version (unique_states_found now counts distinct states, not rows)
                    "num_reads_requested": self.num_reads,
                    "num_sweeps_per_read": self.num_sweeps,
                    "unique_states_found": raw_q["n_unique_total"],
                    "energy_best": round(es_raw["best"], 2),
                    "energy_mean": round(es_raw["mean"], 2),
                    "energy_worst": round(es_raw["worst"], 2),
                    "energy_std_dev": round(es_raw["std"], 2),
                    "reads_checked_for_feasibility": final_q["n_unique_decoded"],
                    "feasible_read_found": final_q["best_feasible_by_energy"] is not None,
                    "chosen_sample_energy": chosen["qubo_energy"],
                    # new
                    "selected_stage": "logical" if final_ss is not raw_ss else "raw",
                    "postprocess": self.postprocess,
                    "fraction_of_raw_reads_at_lowest_energy": es_raw["fraction_of_reads_at_lowest_energy"],
                    "stage_quality": {"raw": stage_raw, "final": stage_fin}}

        except Exception as e:
            status = f"Failed: {e}"
            error = f"{type(e).__name__}: {e}"
            feasibility = {"is_feasible": False, "line_flows_mw": {}}
            cost, dispatch, sgen_dispatch, slack_dispatch = None, {}, {}, {}
            print(f"\nCRITICAL ERROR IN LOGICAL SA SOLVER: {e}\n")

        exec_time = round(time.time() - t_start, 4)

        max_load_pct = None
        if hasattr(self, "_lines") and self._lines and feasibility.get("line_flows_mw"):
            loadings = [abs(feasibility["line_flows_mw"].get(ln["idx"], 0.0)) / ln["p_max"] * 100.0
                        for ln in self._lines if 0 < ln["p_max"] < np.inf]
            if loadings:
                max_load_pct = round(max(loadings), 3)

        flat = self.formulation in ("dc_ptdf", "dc_theta")          # DC assumes flat voltages
        solution = {
            "cost_eur_per_hr": cost,
            "generator_dispatch_mw": dispatch,
            "static_generator_dispatch_mw": sgen_dispatch,
            "slack_dispatch_mw": slack_dispatch,
            "grid_state": {
                "max_line_loading_percent": max_load_pct,
                "max_voltage_pu": 1.0 if flat else None,
                "min_voltage_pu": 1.0 if flat else None,
                "feasibility": feasibility,
            },
        }

        nv = len(bqm.variables) if bqm is not None else 0
        run.update({"started_utc": started, "seed_given": self.seed, "seed_used": seed_used,
                    "software": {**_version("dwave-samplers", "dwave-neal"), **_version("dimod"), **_version("numpy")}})
        metadata = {
            "status": status,
            "solver_name": f"neal_simulated_annealing_{self.formulation}",
            "execution_time_seconds": {"total": exec_time, "formulation_cpu": round(form_time, 4),
                                       "sampling_cpu_sa": round(samp_time, 4),
                                       "postprocess_cpu": round(post_time, 4), "decoding_cpu": round(decode_time, 4)},
            "problem_complexity": complexity,
            "hardware_feasibility_report": {"applicable": False,
                                            "note": "logical solver: no embedding, scaling, quantisation or noise"},
            "qubo_parameters": {"mw_precision": self.mw_precision,
                                "angle_precision": getattr(self, "angle_precision", None),
                                "penalty_balance": getattr(self, "penalty_balance", None),
                                "penalty_line": getattr(self, "penalty_line", None), "seed": self.seed},
            "solver_settings": {"num_reads": self.num_reads, "num_sweeps": self.num_sweeps, "seed": self.seed,
                                "seed_used": seed_used, "max_decode": self.max_decode, "postprocess": self.postprocess,
                                "sampler_kwargs": self.sampler_kwargs,
                                "selection_rule": "lowest-energy feasible read of the final stage (else lowest-energy read)"},
            "algorithmic_metrics": {"framework": "pure_qubo_discretization", "num_iterations": 1,
                                    "optimality_gap_percent": None,      # earlier versions wrote 0.0, which claimed optimality
                                    "sampler_stats": sampler_stats},
            "hardware_metrics": {"qpu_target": "classical_cpu_simulated", "perfect_logical_solver": True,
                                 "logical_qubits": nv, "physical_qubits": nv, "qubit_overhead_factor": 1.0,
                                 "max_chain_length": 1, "mean_chain_length": 1.0, "circuit_depth": 0},
            "run": run,
        }
        if error is not None:
            metadata["error"] = error
        return solution, _safe(metadata)


if __name__ == "__main__":
    import pandapower as pp
    from pandapower.networks import case5

    # One dispatch bit can supply either 0 or 10 MW. Only 10 MW meets demand.
    net = pp.create_empty_network()
    bus = pp.create_bus(net, vn_kv=100)
    ext = pp.create_ext_grid(net, bus, min_p_mw=0, max_p_mw=10)
    load = pp.create_load(net, bus, p_mw=10)
    pp.create_poly_cost(net, ext, "ext_grid", cp1_eur_per_mw=3)
    solver = SimulatedAnnealingSolver(mw_precision=10, tighten_bounds=False, num_reads=16, num_sweeps=100, seed=17)

    sol, meta = solver.solve_opf(net)
    assert meta["status"] == "Success", meta["status"]
    assert meta["hardware_metrics"]["logical_qubits"] == 1
    assert meta["algorithmic_metrics"]["sampler_stats"]["feasible_read_found"]
    assert sol["grid_state"]["feasibility"]["is_feasible"]
    assert np.isclose(sol["slack_dispatch_mw"][ext]["p_mw"], 10) and np.isclose(sol["cost_eur_per_hr"], 30)

    # With fixed generation, the same dispatch can meet one load and miss another.
    net.ext_grid.at[ext, "min_p_mw"] = 10
    for demand in (10, 15):
        net.load.at[load, "p_mw"] = demand
        sol, meta = solver.solve_opf(net)
        assert meta["status"].startswith("Success" if demand == 10 else "Infeasible"), meta["status"]
        assert meta["hardware_metrics"]["logical_qubits"] == 0
        feas = sol["grid_state"]["feasibility"]
        assert feas["is_feasible"] == (demand == 10) and np.isclose(feas["raw_imbalance_mw"], 10 - demand)
        assert np.isclose(sol["slack_dispatch_mw"][ext]["p_mw"], 10) and np.isclose(sol["cost_eur_per_hr"], 30)
    print("Sampled and fixed-dispatch checks passed.")

    # Use the same network and dispatch grid in both solver demonstrations.
    net = case5()
    solver = SimulatedAnnealingSolver(mw_precision=10, num_reads=500, num_sweeps=1000, seed=17)
    print("\ncase5 | Simulated annealing | DC-PTDF | radix | 10 MW grid")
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
    stats = meta["algorithmic_metrics"]["sampler_stats"]
    stage = stats["stage_quality"]["final"]
    print(f"Seed = {solver.seed} | sweeps/read = {solver.num_sweeps} | distinct states = {stats['unique_states_found']}")
    print(f"Feasible reads = {stage['n_feasible']}/{stage['n_reads']} ({stage['feasible_pct']:.1f}%) | selected QUBO energy = {stats['chosen_sample_energy']:.3f}")
    if stage["n_feasible"]:
        print(f"Lowest cost among feasible reads = {stage['lowest_cost_among_feasible']:.2f} EUR/h")
    assert stage["n_reads"] == solver.num_reads and feas["is_feasible"] == bool(stage["n_feasible"])
