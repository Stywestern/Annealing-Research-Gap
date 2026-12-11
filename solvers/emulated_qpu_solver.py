"""DC-OPF solver using the general-purpose emulated QPU."""

from time import perf_counter

from solvers.qubo_formulator import QuboFormulator
from solvers.simulated_quantum_annealing.emulator import EmulatedQPU


class EmulatedQPUSolver(QuboFormulator):
    def __init__(self, formulation="dc_ptdf", mw_precision=10.0, *, qpu=None, num_reads=500,
                 reads_per_programming=100, postprocess="raw", chain_break_method="majority",
                 spin_reversal=False, seed=42, **formulator_options):
        super().__init__(formulation=formulation, mw_precision=mw_precision, **formulator_options)
        self.qpu = qpu
        self.num_reads = num_reads
        self.reads_per_programming = reads_per_programming
        self.postprocess = postprocess
        self.chain_break_method = chain_break_method
        self.spin_reversal = spin_reversal
        self.seed = seed

    def _evaluate_stage(self, sampleset, net, cache):
        """Decode each distinct dispatch once, weighting statistics by its read count."""
        labels = tuple(sampleset.variables)
        reads, feasible_reads, unique = 0, 0, 0
        first, selected, lowest_cost = None, None, None

        for row in sampleset.aggregate().data(["sample", "energy", "num_occurrences"], sorted_by="energy"):
            sample = {bit: int(row.sample[bit]) for bit in labels}
            key = frozenset(bit for bit, value in sample.items() if value)
            if key not in cache:
                cache[key] = self._decode_solution(sample, net)

            decoded = cache[key]
            count, energy = int(row.num_occurrences), float(row.energy)
            reads += count
            unique += 1
            if first is None:
                first = (decoded, energy)

            cost, feasibility = decoded[3], decoded[4]
            if feasibility["is_feasible"]:
                feasible_reads += count
                lowest_cost = cost if lowest_cost is None else min(lowest_cost, cost)
                if selected is None:
                    selected = (decoded, energy)

        if first is None:
            raise ValueError("The emulator returned an empty logical SampleSet")

        decoded, energy = selected if selected is not None else first
        quality = {
            "n_reads": reads, "n_feasible": feasible_reads, "n_unique_states_decoded": unique,
            "feasible_pct": 100.0 * feasible_reads / reads, "chosen_sample_energy": energy,
            "cost_of_lowest_energy_feasible": decoded[3] if selected is not None else None,
            "lowest_cost_among_feasible": lowest_cost,
        }
        return decoded, quality

    def solve_opf(self, net, *, embedding=None, builder=None, physical_bqm=None,
                  chain_strength=None, relative_chain_multiplier=None):
        started = perf_counter()
        solution = {
            "cost_eur_per_hr": None, "generator_dispatch_mw": {}, "static_generator_dispatch_mw": {},
            "slack_dispatch_mw": {}, "grid_state": {"max_line_loading_percent": None,
                "max_voltage_pu": None, "min_voltage_pu": None, "feasibility": {"is_feasible": False}},
        }
        stats = {}
        meta = {
            "solver_name": f"emulated_qpu_{self.formulation}", "problem_complexity": {},
            "execution_time_seconds": {}, "hardware_metrics": {},
            "algorithmic_metrics": {"framework": "emulated_qpu", "sampler_stats": stats},
        }

        try:
            problem = self.formulate(net)
            meta["execution_time_seconds"]["formulation_cpu"] = perf_counter() - started
            meta["problem_complexity"] = problem.complexity
            hardware = meta["hardware_metrics"]
            hardware.update(logical_qubits=len(problem.bqm.variables), physical_qubits=0)

            if problem.bqm.num_variables == 0:
                decoded = self._decode_solution({}, net)
                stats.update(selected_stage="fixed", stage_quality={})
            else:
                if self.qpu is None:
                    self.qpu = EmulatedQPU()

                result = self.qpu.sample(
                    problem.bqm, embedding=embedding, builder=builder, physical_bqm=physical_bqm,
                    chain_strength=chain_strength, relative_chain_multiplier=relative_chain_multiplier,
                    num_reads=self.num_reads, reads_per_programming=self.reads_per_programming,
                    spin_reversal=self.spin_reversal, chain_break_method=self.chain_break_method,
                    postprocess=self.postprocess, seed=self.seed,
                )
                meta["emulator"] = result.info
                footprint = result.embedding_stats
                hardware.update(physical_qubits=footprint["physical"], max_chain_length=footprint["max_chain"],
                                mean_chain_length=footprint["mean_chain"])

                cache = {}
                decoded, raw = self._evaluate_stage(result.raw_sampleset, net, cache)
                final = raw
                if result.selected_stage != "raw":
                    decoded, final = self._evaluate_stage(result.sampleset, net, cache)

                stats.update(selected_stage=result.selected_stage, stage_quality={"raw": raw, "final": final},
                             chosen_sample_energy=final["chosen_sample_energy"],
                             mean_chain_break_fraction_raw=result.chain_breaks["raw"]["mean"])

            gen, sgen, ext, cost, feas = decoded
            loadings = [100 * abs(feas["line_flows_mw"][line["idx"]]) / line["p_max"]
                        for line in self._lines if 0 < line["p_max"] < float("inf")]
            solution.update(cost_eur_per_hr=cost, generator_dispatch_mw=gen,
                            static_generator_dispatch_mw=sgen, slack_dispatch_mw=ext)
            solution["grid_state"].update(feasibility=feas, max_line_loading_percent=max(loadings, default=None),
                                          max_voltage_pu=1.0, min_voltage_pu=1.0)
            if feas["is_feasible"]:
                meta["status"] = "Success"
            elif stats["selected_stage"] == "fixed":
                meta["status"] = "Infeasible: fixed dispatch violates constraints"
            else:
                meta["status"] = "Infeasible: no feasible dispatch among the selected-stage reads"

        except Exception as exc:
            meta["status"] = f"Failed: {exc}"
            meta["error"] = f"{type(exc).__name__}: {exc}"

        meta["execution_time_seconds"]["total"] = perf_counter() - started
        return solution, meta


if __name__ == "__main__":
    import pandapower as pp
    from pandapower.networks import case5

    # A fixed 10 MW dispatch has a known cost and needs no physical qubits.
    net = pp.create_empty_network()
    bus = pp.create_bus(net, vn_kv=100)
    ext = pp.create_ext_grid(net, bus, min_p_mw=10, max_p_mw=10)
    pp.create_load(net, bus, p_mw=10)
    pp.create_poly_cost(net, ext, "ext_grid", cp1_eur_per_mw=3)

    solver = EmulatedQPUSolver(mw_precision=10, num_reads=100, reads_per_programming=50,
                               postprocess="logical", seed=17)
    sol, meta = solver.solve_opf(net)
    assert meta["status"] == "Success", meta["status"]
    assert sol["slack_dispatch_mw"][ext]["p_mw"] == 10 and sol["cost_eur_per_hr"] == 30
    assert meta["hardware_metrics"]["physical_qubits"] == 0
    print("Fixed-dispatch check passed.")

    # Compare raw and postprocessed results from the same case5 physical reads.
    sol, meta = solver.solve_opf(case5())
    print(f"\ncase5 | Emulated QPU | {meta['status']}")
    assert "error" not in meta, meta.get("error")
    stats = meta["algorithmic_metrics"]["sampler_stats"]
    hw, feas = meta["hardware_metrics"], sol["grid_state"]["feasibility"]

    print(f"Logical bits = {hw['logical_qubits']} | physical qubits = {hw['physical_qubits']} | longest chain = {hw['max_chain_length']}")
    print(f"Mean raw broken-chain fraction = {100 * stats['mean_chain_break_fraction_raw']:.2f}%")
    for name, stage in stats["stage_quality"].items():
        assert stage["n_reads"] == solver.num_reads
        best = stage["lowest_cost_among_feasible"]
        best_text = "none" if best is None else f"{best:.2f} EUR/h"
        print(f"{name:5} | feasible reads = {stage['n_feasible']}/{stage['n_reads']} | lowest feasible cost = {best_text}")

    final = stats["stage_quality"]["final"]
    assert feas["is_feasible"] == (final["n_feasible"] > 0)
    print(f"Selected stage = {stats['selected_stage']} | dispatch cost = {sol['cost_eur_per_hr']:.2f} EUR/h | feasible = {feas['is_feasible']}")
    for label, key in [("gen", "generator_dispatch_mw"), ("sgen", "static_generator_dispatch_mw"), ("ext_grid", "slack_dispatch_mw")]:
        for idx, dispatch in sol[key].items():
            print(f"  {label} {idx} = {dispatch['p_mw']:.2f} MW")
    print(f"Raw imbalance = {feas['raw_imbalance_mw']:+.3f} MW | largest overload = {feas['max_line_violation_mw']:.3f} MW")
    print(f"Elapsed = {meta['execution_time_seconds']['total']:.3f} s")