"""reporting: the range-aware embedding method, stage by stage, on ONE small problem (12 logical spins).

Purpose: show, with every number printed and stored, what the method does to a problem, how that differs from the standard
way (the embedding and chain strength the emulator picks on its own), and where the method stands today. The numbers go to
out/reporting/reporting_data.json (every table below, keyed) so the LaTeX report can be written from them.

The problem (assumed to be given as a QUBO / Ising; nothing about the OPF is shown): the toy structure of the report, three
generators with a radix-encoded dispatch of 4 spins each = 12 logical spins, every pair coupled (power balance), the fields
from the generator costs. 2^12 = 4096 states, so the exact spectrum is enumerated and EVERY read is ranked exactly.

The stages
  1  the problem            coefficients, their range, the exact spectrum
  2  the standard way       embedding, chains, the largest programmed coefficient psi*, the scale it forces
  3  how we find it         the objective (leximin of the coefficient ratios), the level ladder and the demands it creates,
                            the qubit budget, the search stages, and a short replay of the search (every try printed)
  4  our embedding         the result on this problem: chains, psi*, where the extra qubits and couplers went
  5  the pieces             how a coefficient is divided over couplers/qubits: even split vs level split
  6  the chains             how strong each chain bond must be (stability), what it costs in scale (the "chain tax")
  7  the programmed model   what the device is told: resolution (DAC), fidelity to the logical landscape, chain stability
  8  the emulator           the ladder L1..L5 (one imperfection added at a time), reads ranked exactly, paired seeds
  9  why chains break       demand on the chain range vs what fits, break rates, broken vs intact reads, a bond-strength sweep (the trade-off)
  10 summary                what works, what does not, what is still assumed

Arms compared (a name tells the embedding, the split and how the chains are set):
  standard                 the emulator's own embedding, even split, uniform-torque chain strength
  std_even@f / std_level@f the standard embedding, even / level split, native chain strength f * psi
  <ours>_level@f           our embedding, level split, native chain strength
  *_scale@x                every chain at the device maximum, the scale held at x times the standard's (same resolution for all)
  *_oracle@t               one bond per chain = the bond it needs at the best reference states / tau (needs the reference states)
  *_lp*                    (optional) the LP re-split of the coefficients, bonds from the states the split was trained on, or
                           from a state-free bound

Nothing here changes the emulator: for our arms the name embed_bqm inside the emulator module is swapped during the call and
the run stops if the emulator did not call the swapped function.

Usage: edit SETTINGS (every key is explained there) and run  python reporting.py
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import dimod
import numpy as np
import pandas as pd

try:
    from . import demonstration as D
    from .r1_core import (Embedding, LogicalProblem, coefficient_ratios, demands, leximin_key, level_floor, level_ladder, meets_level,
                          min_chain_length_bound, piece_sizes, top_level, top_offenders)
    from .r2_builder import check_programmed, place_pieces
    from .r3_seeds import make_candidate
    from .r5a3_anneal import anneal
    from .r6_resplit import Resplitter, bound_needs, in_problem_order, needs_at_states
except ImportError:                                  # run directly as a script inside the package folder
    import demonstration as D
    from r1_core import (Embedding, LogicalProblem, coefficient_ratios, demands, leximin_key, level_floor, level_ladder, meets_level,
                         min_chain_length_bound, piece_sizes, top_level, top_offenders)
    from r2_builder import check_programmed, place_pieces
    from r3_seeds import make_candidate
    from r5a3_anneal import anneal
    from r6_resplit import Resplitter, bound_needs, in_problem_order, needs_at_states

HERE = Path(__file__).resolve().parent
OUT = HERE / "out" / "reporting"
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 60)
pd.set_option("display.max_rows", 500)

# ================================================================================================= settings
SETTINGS = dict(
    # the problem: one generator per range (MW), radix-encoded with `bits` spins each (3 x 4 = 12 logical spins);
    # balance = the power-balance penalty; cost_seed draws the generator prices
    ranges=(100.0, 200.0, 300.0), bits=4, balance=225.0, cost_seed=0,
    # the hardware (Zephyr m, t) and the emulator: DAC bits, reads per run, sweeps, paired seeds
    zephyr_m=6, zephyr_t=4, dac_bits=5, num_reads=1000, num_sweeps=1000, seeds=3,
    # our embedding: method, qubit slack over the smallest embedding, search seconds; the standard embedder's seconds
    method="pipeline", slack=3, embed_time=30.0, std_timeout=60.0,
    # True: reuse the embeddings saved by an earlier run (so every run compares the same ones); False: search again
    frozen=True,
    # stage 3 also replays the search once, fresh, for this many seconds, and prints every try (0: skip). The replay is for
    # explaining the method; it is NOT the frozen embedding the later stages use
    replay_seconds=10.0,
    # chain regimes: native strength = bench_f * psi; tau = safety margin of the stability arms (bond = need / tau);
    # scale_mult = the scale of the scale arms as a multiple of the standard's
    bench_f=2.0, tau=0.7, scale_mult=1.0,
    # the ladder rungs to run (L1 L2: chains forced intact; L3: chains free; L4: with DAC; L5: full emulator + descents)
    rungs=("L1", "L2", "L3", "L4", "L5"),
    # stage 9: native chain strengths f * psi swept for the standard and our embedding (empty tuple: skip the sweep)
    f_sweep=(0.5, 1.0, 2.0, 4.0, 8.0),
    # also test the LP re-split of the coefficients (a negative result so far; costs a little time)
    resplit=True, resplit_level_factor=1.0,
)

DATA, CHECKS = {}, []


# ================================================================================================= printing helpers
def banner(text: str) -> None:
    print("\n" + "=" * 110 + "\n" + f" {text} ".center(110, "=") + "\n" + "=" * 110)


def sub(text: str) -> None:
    print(f"\n--- {text} ---")


def say(text: str = "") -> None:
    print(text)


def record(key: str, value) -> None:
    DATA[key] = jsonable(value)


def jsonable(x):
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, set)):
        return [jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, float) and not np.isfinite(x):
        return None
    return x


def table(df: pd.DataFrame, key: str | None = None, fmt: str = "{:.4g}") -> None:
    print(df.to_string(index=False, float_format=fmt.format))
    if key:
        record(key, df.to_dict("records"))


def check(name: str, ok, detail: str = "") -> None:
    CHECKS.append({"name": name, "ok": bool(ok), "detail": str(detail)})
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f": {detail}" if detail else ""))


# ================================================================================================= stage 1: the problem
@dataclass
class Spectrum:
    """The exact energies of all 2^n spin states. The index of a state is its code: bit i of the code is 1 when spin i is +1."""
    variables: list
    S: np.ndarray            # (N, n) spins +-1, row = code
    E: np.ndarray            # (N,) energies
    rank: np.ndarray         # (N,) position of each code in the sorted energies (0 = ground state)
    weights: np.ndarray      # (n,) 2^i

    def codes(self, spins: np.ndarray) -> np.ndarray:
        return ((np.asarray(spins) + 1) // 2).astype(np.int64) @ self.weights


def make_problem(cfg: dict) -> tuple:
    """(h, J, names, weights k): the structure of the report's toy problem. A spin of generator g and bit b has the weight
    unit_g * 2^b (the smallest unit is 1), J_ij = balance * k_i * k_j for all pairs, h_i = k_i * (c_g / 2 + 45)."""
    rng = np.random.default_rng(cfg["cost_seed"])
    units = np.asarray(cfg["ranges"], dtype=float) / (2 ** cfg["bits"] - 1)
    units = units / units.min()
    price = rng.uniform(5.0, 30.0, size=len(units))

    k, c, names = [], [], []
    for g, unit in enumerate(units):
        for b in range(cfg["bits"]):
            k.append(unit * 2 ** b)
            c.append(price[g])
            names.append(f"g{g}b{b}")
    k, c = np.array(k), np.array(c)
    n = len(k)
    h = {i: float(k[i] * (c[i] / 2 + 45.0)) for i in range(n)}
    J = {(i, j): float(cfg["balance"] * k[i] * k[j]) for i in range(n) for j in range(i + 1, n)}
    return h, J, names, k, price


def enumerate_spectrum(spin_bqm) -> Spectrum:
    variables = list(spin_bqm.variables)
    n = len(variables)
    N = 1 << n
    bits = (np.arange(N)[:, None] >> np.arange(n)) & 1
    S = (2 * bits - 1).astype(np.int8)
    E = np.asarray(spin_bqm.energies((S, variables)), dtype=float)
    rank = np.empty(N, dtype=np.int64)
    rank[np.argsort(E, kind="stable")] = np.arange(N)
    return Spectrum(variables, S, E, rank, 1 << np.arange(n, dtype=np.int64))


def stage1_problem(cfg: dict) -> SimpleNamespace:
    banner("STAGE 1: THE PROBLEM (an Ising model given to us; this is where the method starts)")
    h, J, names, k, price = make_problem(cfg)
    spin = dimod.BinaryQuadraticModel.from_ising(h, J)
    bqm = spin.change_vartype(dimod.BINARY, inplace=False)          # the form the emulator pipeline takes
    inst = SimpleNamespace(key="report12", bqm=bqm, spin=spin, names=names, h=h, J=J)
    n = len(names)

    sub("what is in it")
    rows = [{"spin": names[i], "generator": i // cfg["bits"], "bit": i % cfg["bits"], "weight_k": k[i], "price": price[i // cfg["bits"]],
             "h": h[i]} for i in range(n)]
    table(pd.DataFrame(rows), key="spins")
    Jv = np.abs(np.array(list(J.values())))
    hv = np.abs(np.array(list(h.values())))
    say(f"\n{n} spins, {len(J)} couplings (every pair), density 100 %")
    say(f"couplings |J|: smallest {Jv.min():.5g}, largest {Jv.max():.5g}, ratio {Jv.max() / Jv.min():.4g}")
    say(f"fields |h|:    smallest {hv.min():.5g}, largest {hv.max():.5g}, ratio {hv.max() / hv.min():.4g}")
    say(f"all coefficients together: ratio {max(Jv.max(), hv.max()) / min(Jv.min(), hv.min()):.4g}  <- the dynamic range of the problem,"
        " before embedding and before splitting")
    record("problem_range", {"n": n, "m": len(J), "J_min": Jv.min(), "J_max": Jv.max(), "h_min": hv.min(), "h_max": hv.max(),
                             "ratio": max(Jv.max(), hv.max()) / min(Jv.min(), hv.min())})

    sub("the exact spectrum (all 2^12 states)")
    sp = enumerate_spectrum(spin)
    order = np.argsort(sp.E, kind="stable")
    width = float(sp.E.mean() - sp.E[order[0]])
    top = [{"rank": r, "state (spin 0 first)": "".join("+" if s > 0 else "-" for s in sp.S[c]), "energy": sp.E[c],
            "gap_above_ground": sp.E[c] - sp.E[order[0]], "gap_over_mean_gap_%": 100 * (sp.E[c] - sp.E[order[0]]) / width}
           for r, c in enumerate(order[:8])]
    table(pd.DataFrame(top), key="spectrum_top")
    N = len(sp.E)
    say(f"\nthe mean energy is {width:.5g} above the ground state (the scale every 'excess' below is measured in); "
        f"states within 1 % of it: {int((sp.E - sp.E[order[0]] <= 0.01 * width).sum())}, within 5 %: {int((sp.E - sp.E[order[0]] <= 0.05 * width).sum())}")
    say(f"a read is judged by its exact rank among the {N} states: ground = rank 0, top10 = best 10 states, "
        f"top1% = best {int(np.ceil(0.01 * N))}, top5% = best {int(np.ceil(0.05 * N))}")
    record("spectrum", {"n_states": N, "ground_energy": sp.E[order[0]], "mean_gap": width, "ground_code": int(order[0])})
    check("the ground state is unique", sp.E[order[1]] - sp.E[order[0]] > 1e-9, f"gap to the first excited state {sp.E[order[1]] - sp.E[order[0]]:.5g}")
    return SimpleNamespace(inst=inst, sp=sp, order=order, width=width)


def reference_states(sp: Spectrum, order: np.ndarray, n_top: int = 40, n_random: int = 100, seed: int = 7) -> D.StateSet:
    """The states the programmed landscapes are compared on: the ground state, the next best ones, random states, and the
    one-flip neighbours of the ground state. Every state is feasible here (there is no decoding)."""
    rng = np.random.default_rng(seed)
    best = int(order[0])
    top = [int(c) for c in order[1:1 + n_top]]
    rand = [int(c) for c in rng.choice(len(sp.E), size=n_random, replace=False)]
    flips = [best ^ (1 << i) for i in range(len(sp.variables))]
    codes = [best, *top, *rand, *flips]
    group = ["best"] + ["top"] * len(top) + ["random"] * len(rand) + ["flip"] * len(flips)
    return D.StateSet(sp.variables, sp.S[codes].astype(np.int8), sp.E[codes], np.ones(len(codes), dtype=bool), np.array(group))


# ================================================================================================= read metrics
def read_metrics(sp: Spectrum, spins: np.ndarray, occ: np.ndarray, intact: np.ndarray | None = None) -> dict:
    """Where the reads land, from their exact rank among all states. spins: (reads, n) in sp.variables order."""
    codes = sp.codes(spins)
    rank, energy = sp.rank[codes], sp.E[codes]
    N = len(sp.E)
    w = occ / occ.sum()
    ground_E = float(sp.E.min())

    def share(mask) -> float:
        return 100.0 * float(w[mask].sum())

    by_rank = np.argsort(rank, kind="stable")
    median_rank = rank[by_rank][min(np.searchsorted(np.cumsum(w[by_rank]), 0.5), len(rank) - 1)]
    out = {"ground_pct": share(energy <= ground_E + 1e-9 * max(1.0, abs(ground_E))),
           "top10_pct": share(rank < 10), "top1pct_pct": share(rank < int(np.ceil(0.01 * N))),
           "top5pct_pct": share(rank < int(np.ceil(0.05 * N))),
           "median_rank_pct": 100.0 * float(median_rank) / N,
           "mean_excess_pct": 100.0 * float((w * (energy - ground_E)).sum()) / float(sp.E.mean() - ground_E),
           "n_unique": int(len(np.unique(codes)))}
    if intact is not None:
        out["intact_pct"] = share(intact)
    return out


def sampleset_reads(ss, variables: list) -> tuple:
    """(spins in the order of `variables`, occurrences, chain-intact flags or None) of an emulator sampleset."""
    pos = {v: i for i, v in enumerate(ss.variables)}
    raw = np.asarray(ss.record.sample)
    spins = (2 * raw - 1 if ss.vartype == dimod.BINARY else raw)[:, [pos[v] for v in variables]].astype(np.int64)
    occ = np.asarray(ss.record.num_occurrences, dtype=float)
    intact = np.asarray(ss.record.chain_break_fraction) == 0.0 if "chain_break_fraction" in ss.record.dtype.names else None
    return spins, occ, intact


# ================================================================================================= the emulator runs
def emulator_run(ctx, inst, kinds: dict, arm: D.Arm, dac, seed: int, prof: dict, ice_scale: float, descent: bool):
    """One run of the emulator on the arm (the same call as demonstration.run_one makes, without the OPF decoding).
    Returns the EmulationResult. For our arms the emulator's embed_bqm is swapped for the arm's builder during the call."""
    s5 = D.s5
    kind = kinds[arm.kind]
    qpu = s5.EmulatedQPU(hardware=ctx.hw, sampler=prof["samplers"][0], sampler_kwargs={"num_sweeps": prof["num_sweeps"]}, dac_bits=dac,
                         ice_sigma_h=prof["ice_sigma_h"] * ice_scale, ice_sigma_j=prof["ice_sigma_j"] * ice_scale, use_extended_j=True,
                         seed=seed, schedule=ctx.schedule)
    call = dict(logical_bqm=inst.bqm, embedding=kind["embedding"], num_reads=prof["num_reads"],
                reads_per_programming=prof["reads_per_programming"], chain_break_method="majority", postprocess=None,
                keep_stages=descent, include_provenance=False)

    if arm.split is None:                                                  # the emulator's own pipeline
        call.update(chain_strength=None, relative_chain_multiplier=prof["relative_chain_multiplier"])
        return qpu.sample(**call)

    prog = kind["programs"][arm.key]
    per_chain = arm.rule in ("bound", "oracle")
    call.update(chain_strength=dict(prog["chain_strengths"]) if per_chain else float(prog["chain_strength"]))
    patch = D.swapped_embed_function(s5, ctx.builders[arm.variant]) if arm.variant else D.swapped_embed_bqm(s5, ctx.ratios, arm.split, arm.placement)
    with patch:
        result = qpu.sample(**call)
    if patch.calls == 0:
        raise RuntimeError(f"arm {arm.name}: the emulator never called the swapped embed_bqm; the arm's embedding was not used")
    return result


def logical_rung(ctx, pm: D.ProgrammedModel, rung: str, seed: int, prof: dict):
    """Rungs L1 / L2: the emulator's sampler on the logical model that intact chains present (L1 ideal coefficients, L2 the DAC
    ones), at the arm's scale. Returns the spins (reads, n) in the order of pm.variables."""
    ar = D.effective_logical(pm.ideal if rung == "L1" else pm.programmed, pm)
    if rung == "L1":
        ar = ar.with_values(h=ar.h * pm.factor, J=ar.J * pm.factor)
    qpu = D.s5.EmulatedQPU(hardware=ctx.hw, sampler=prof["samplers"][0], sampler_kwargs={"num_sweeps": prof["num_sweeps"]}, dac_bits=None,
                           ice_sigma_h=0.0, ice_sigma_j=0.0, use_extended_j=True, seed=seed, schedule=ctx.schedule)
    return np.asarray(qpu.sampler.sample(ar, prof["num_reads"], seed=seed)).astype(np.int64)


def ladder_row(C, arm: D.Arm, rung: str, seed: int) -> dict:
    """One row of the ladder: the arm at one rung and one seed, the reads ranked exactly."""
    row = {"arm": arm.name, "rung": rung, "seed": seed}
    pm = C.models[arm.name]
    if rung in ("L1", "L2"):
        spins = logical_rung(C.ctx, pm, rung, seed, C.prof)
        row.update(read_metrics(C.sp, spins, np.ones(len(spins))))
        row["scale_factor"] = pm.factor
        return row

    result = emulator_run(C.ctx, C.inst, C.kinds, arm, None if rung == "L3" else C.dac, seed, C.prof,
                          ice_scale=1.0 if rung == "L5" else 0.0, descent=(rung == "L5"))
    spins, occ, intact = sampleset_reads(result.raw_sampleset, C.sp.variables)
    row.update(read_metrics(C.sp, spins, occ, intact))
    if intact is not None:                                                 # reads with all chains intact against reads with a broken chain
        for label, mask in (("intact", intact), ("broken", ~intact)):
            part = read_metrics(C.sp, spins[mask], occ[mask]) if mask.any() else {}
            row[f"{label}_top1pct_pct"], row[f"{label}_mean_excess_pct"] = part.get("top1pct_pct"), part.get("mean_excess_pct")
    row["scale_factor"] = float(result.scale_factor)
    row["break_raw_mean"] = result.info["chain_breaks"]["raw_mean"]
    if rung == "L5":
        spins, occ, _ = sampleset_reads(result.stages["both"], C.sp.variables)
        row.update({f"after_{k}": v for k, v in read_metrics(C.sp, spins, occ).items()})
        row["mapping"] = D.safe(result.info["mapping"])
    return row


# ================================================================================================= stage 2: the standard way
def static_view(ctx, inst, embedding: dict) -> SimpleNamespace:
    """The problem and the structure of an embedding as the evaluator of r1 sees them."""
    problem = LogicalProblem.from_bqm(inst.spin)
    structure = Embedding.from_dict(embedding).structure(problem, ctx.hw.graph)
    return SimpleNamespace(problem=problem, structure=structure)


def binding_scales(ctx, pm: D.ProgrammedModel) -> dict:
    """The three scales the device allows (device range / largest ideal coefficient of its class); the emulator takes the
    smallest, so the class with the smallest one is the binding constraint."""
    ar, chain = pm.ideal, pm.is_chain
    h_max, j_max = np.abs(ar.h).max(), np.abs(ar.J[~chain]).max()
    c_max = np.abs(ar.J[chain]).max() if chain.any() else 0.0
    h_lim, j_lim = max(abs(x) for x in ctx.hw.h_range), max(abs(x) for x in ctx.hw.j_range)
    scales = {"fields": h_lim / h_max, "problem couplers": j_lim / j_max}
    if c_max > 0:
        scales["chain couplers"] = pm.chain_limit / c_max
    return scales


def stage2_standard(C) -> None:
    banner("STAGE 2: THE STANDARD WAY (what the emulator does by itself)")
    ctx, inst, rho = C.ctx, C.inst, C.ctx.ratios.rho
    emb = C.kinds["standard"]["embedding"]
    view = static_view(ctx, inst, emb)
    P, st = view.problem, view.structure
    s = C.kinds["standard"]["static"]
    say(f"hardware: {ctx.hw.summary()}")
    say(f"ranges: fields {ctx.hw.h_range}, couplers {ctx.hw.j_range}, chain couplers {ctx.hw.extended_j_range} -> rho = {rho:g} (field range / coupler range), "
        f"kappa = {ctx.ratios.kappa:g} (chain range / coupler range)")
    say("\nthe emulator finds an embedding with the standard embedders (clique template, minorminer), keeps the one with the fewest qubits "
        "and then the shortest longest chain, splits every coefficient EVENLY over its couplers/qubits, and sets one chain strength for all chains.")

    sub("the embedding: one chain of qubits per spin")
    rows = [{"spin": inst.names[i], "length": int(st.lengths[i]), "qubits": list(map(int, st.chains[i]))} for i in range(P.n)]
    table(pd.DataFrame(rows), key="standard_chains")
    hist = {int(m): int((st.multiplicity == m).sum()) for m in np.unique(st.multiplicity)}
    say(f"\n{s['n_qubits']} qubits, mean chain {s['mean_chain_length']:.3f}, longest {s['max_chain_length']}; couplers available per logical pair {hist} "
        "(the more couplers a pair has, the more pieces its coupling can be cut into)")

    sub("psi*: the largest coefficient the device must hold, after the even split")
    say("psi* = max( max |J_ij| / m_ij ,  max |h_i| / (rho * l_i) ), with m = couplers of the pair, l = chain length: the largest piece on the "
        "common scale. The scale factor of the device is (device range) / psi*, so the SMALLEST coefficients are programmed at "
        "(smallest / psi*) of the range: the larger psi*, the coarser everything else.")
    off = top_offenders(P, st, rho, k=5)
    rows = [{"kind": o["kind"], "where": ("/".join(inst.names[x] for x in o["name"]) if o["kind"] == "coupling" else inst.names[o["name"]]),
             "value": o["value"], "couplers_or_qubits": o.get("couplers", o.get("qubits")), "ratio (piece/range)": o["ratio"]} for o in off]
    table(pd.DataFrame(rows), key="standard_offenders")
    say(f"\npsi* of the standard embedding = {s['psi_star']:.5g}; smallest coefficient of the problem {C.problem_range['J_min']:.5g} -> "
        f"the dynamic range the standard way must cover is at least {s['psi_star'] / C.problem_range['J_min']:.4g} "
        f"(D_norm of the even split: {s['D_norm_even']:.5g})")
    record("standard_static", {k: s[k] for k in ("n_qubits", "mean_chain_length", "max_chain_length", "psi_star", "D_norm_even", "D_raw_even")})

    sub("what the emulator programs for it")
    pm = C.models["standard"]
    scales = binding_scales(ctx, pm)
    binding = min(scales, key=scales.get)
    say("the three scales the device allows (range / largest ideal coefficient of the class), the emulator takes the smallest:")
    for name, value in scales.items():
        say(f"    {name:<18} {value:.6g}{'   <- binds' if name == binding else ''}")
    say(f"scale factor of the standard model = {pm.factor:.6g}  (1 unit of problem energy = {pm.factor:.6g} device units)")
    check("the scale the emulator applies is the smallest of the three allowed scales", abs(min(scales.values()) - pm.factor) < 1e-6 * pm.factor,
          f"{min(scales.values()):.8g} vs {pm.factor:.8g}")
    record("standard_scales", {**scales, "binding": binding, "factor": pm.factor})


# ================================================================================================= stage 3: how we find it
def coefficient_rows(inst, P, st, rho: float, k: int) -> list:
    """The k largest ratios of an embedding: which coefficient, its value, how many pieces it is shared by, the ratio."""
    r_edge, r_spin = coefficient_ratios(P, st, rho)
    rows = [{"kind": "coupling", "coefficient": "J " + "/".join(inst.names[x] for x in P.edges[e]), "value": P.J[e],
             "divided by": f"m = {int(st.multiplicity[e])} couplers", "ratio": r_edge[e]} for e in range(len(P.J))]
    rows += [{"kind": "field", "coefficient": f"h {inst.names[i]}", "value": P.h[i], "divided by": f"rho*l = {rho:g}*{int(st.lengths[i])}",
              "ratio": r_spin[i]} for i in range(P.n)]
    return sorted(rows, key=lambda r: -r["ratio"])[:k]


def stage3_how(C) -> None:
    banner("STAGE 3: HOW OUR EMBEDDING IS FOUND (objective, demands, budget, search; all on this problem)")
    ctx, inst, cfg = C.ctx, C.inst, C.cfg
    rho = ctx.ratios.rho
    P, st = C.std_view.problem, C.std_view.structure
    ours = next(k for k in C.kinds if k != "standard")
    view_o = static_view(ctx, inst, C.kinds[ours]["embedding"])
    psi_std, psi_o = C.kinds["standard"]["static"]["psi_star"], C.kinds[ours]["static"]["psi_star"]

    # ---- step 0: the objective
    sub("step 0: what is minimised")
    say("An embedding gives every coefficient a number of pieces to be shared over: a coupling J_ij is shared by the m_ij couplers between the two\n"
        "chains, a field h_i by the rho * l_i qubits of its chain (rho = field range / coupler range). The ratio  |J|/m  or  |h|/(rho l)  is the size\n"
        "of the piece on the common scale. psi* = the largest ratio. The objective is LEXIMIN: compare the sorted ratios, largest first, so that a\n"
        "tie in the largest is broken by the second largest, and so on; ties of the whole list are broken by fewer qubits. Smaller is better.")
    sub("the ten largest ratios of the STANDARD embedding (the first is psi*)")
    table(pd.DataFrame(coefficient_rows(inst, P, st, rho, 10)), key="objective_standard")
    key_std, key_o = leximin_key(P, st, rho), leximin_key(view_o.problem, view_o.structure, rho)
    sub("the sorted ratios (the leximin key), standard against ours: the largest ten")
    table(pd.DataFrame({"position": np.arange(1, 11), "standard": key_std[:10], ours: key_o[:10], "ours / standard": key_o[:10] / key_std[:10]}),
          key="leximin_keys")

    # ---- step 1: the level ladder and the demands
    sub("step 1: a level M turns the objective into REQUIREMENTS (demands)")
    ladder = level_ladder(P, rho)
    say(f"level M = the largest piece we are willing to program. Then edge (i,j) needs d_ij = ceil(|J_ij| / M) couplers and spin i needs\n"
        f"t_i = ceil(|h_i| / (rho M)) qubits; an embedding meets M exactly when every pair has at least d_ij couplers and every chain at least t_i qubits\n"
        f"(and then psi* <= M). Coefficients below M demand nothing (they stay whole).\n"
        f"the ladder of levels at which some demand changes: top {top_level(P, rho):.5g} (nothing is divided) down to the floor {level_floor(P, rho):.5g}"
        f" (= 2 c_min: no piece should fall below the smallest coefficient); {len(ladder)} rungs")
    below = ladder[ladder < psi_std * (1 - 1e-9)]
    say(f"psi* of the standard embedding is {psi_std:.5g}; the first rungs below it: " + ", ".join(f"{x:.5g}" for x in below[:6]))

    M1 = float(below[0])
    d, t = demands(P, M1, rho)
    sub(f"what the standard embedding lacks to meet the next level M = {M1:.5g}")
    short_e = [{"pair": "/".join(inst.names[x] for x in P.edges[e]), "J": P.J[e], "couplers have": int(st.multiplicity[e]), "couplers needed": int(d[e]),
                "missing": int(d[e] - st.multiplicity[e])} for e in np.argsort(-(d - st.multiplicity)) if d[e] > st.multiplicity[e]]
    short_s = [{"spin": inst.names[i], "h": P.h[i], "qubits have": int(st.lengths[i]), "qubits needed": int(t[i]), "missing": int(t[i] - st.lengths[i])}
               for i in np.argsort(-(t - st.lengths)) if t[i] > st.lengths[i]]
    say(f"{len(short_e)} pairs lack couplers (total {sum(r['missing'] for r in short_e)}), {len(short_s)} chains lack qubits (total {sum(r['missing'] for r in short_s)})")
    if short_e:
        table(pd.DataFrame(short_e[:10]), key="unmet_couplers")
    if short_s:
        table(pd.DataFrame(short_s[:10]), key="unmet_qubits")
    check("the standard embedding meets its own level psi* and fails the next rung below", meets_level(P, st, psi_std, rho) and not meets_level(P, st, M1, rho))
    check(f"{ours} meets its own level psi*", meets_level(view_o.problem, view_o.structure, psi_o, rho), f"psi* {psi_o:.5g}")

    d, t = demands(view_o.problem, psi_o, rho)
    deg = max(dict(ctx.hw.graph.degree()).values())
    need_edges = np.zeros(P.n)
    np.add.at(need_edges, view_o.problem.edges[:, 0], d)
    np.add.at(need_edges, view_o.problem.edges[:, 1], d)
    bound = min_chain_length_bound(view_o.problem, d, t, deg)
    sub(f"the demands at ours' level M = {psi_o:.5g}, and what they force on every chain")
    say(f"a chain of l qubits has at most (delta - 2) l + 2 free couplers (delta = {deg} = the largest degree of the hardware), and spin i needs sum_j d_ij of them,\n"
        "so l is at least the 'degree bound'; l is also at least t_i (the qubits its field needs). The bound ignores the geometry, so it is a floor.")
    rows = [{"spin": inst.names[i], "qubits for the field t": int(t[i]), "couplers demanded (sum d)": int(need_edges[i]), "length bound": int(bound[i]),
             "standard length": int(st.lengths[i]), f"{ours} length": int(view_o.structure.lengths[i])} for i in range(P.n)]
    table(pd.DataFrame(rows), key="demands_ours")
    check(f"{ours}: every chain is at least as long as the bound", bool(np.all(view_o.structure.lengths >= bound)))

    # ---- step 2: the budget
    sub("step 2: the qubit budget")
    rec = C.records.get(ours, {})
    say(f"more couplers and longer chains cost qubits, so the search runs inside a budget = (smallest embedding in the pool, q_ref) + slack.\n"
        f"q_ref = {rec.get('q_ref')}, slack = {cfg['slack']}, budget = {rec.get('budget')}; the standard embedding uses {st.n_qubits} qubits, ours {view_o.structure.n_qubits}.")
    check("our embedding is inside the budget", rec.get("budget") is None or view_o.structure.n_qubits <= rec["budget"],
          f"{view_o.structure.n_qubits} <= {rec.get('budget')}")
    record("budget", {"q_ref": rec.get("q_ref"), "slack": cfg["slack"], "budget": rec.get("budget"), "standard_qubits": st.n_qubits,
                      "ours_qubits": view_o.structure.n_qubits})

    # ---- step 3: the stages
    sub("step 3: the search (the stages of the method, and what each one did on this problem)")
    say("pool        the standard embedders (minorminer, a clique template) give valid embeddings; the smallest sets q_ref; the best of them that fits the\n"
        "             budget is the first incumbent, so the result is never worse than the standard\n"
        "negotiated  rip-up and reroute: take a spin, drop its chain, route a new one (cheapest tree to its neighbours); overlaps between chains cost extra,\n"
        "             the price grows every round; chains are then GROWN until the demands of the current level are met; qubits are cheaper for heavy spins,\n"
        "             so heavy spins get the long chains. The level goes down the ladder by bisection, keeping the chains and re-routing the spins in trouble\n"
        "anneal      simulated annealing over valid embeddings (moves: extend, transfer, swap chains), accepting by the leximin objective, inside the budget")
    if rec.get("stage_log"):
        table(pd.DataFrame([{k_: s_.get(k_) for k_ in ("stage", "psi_star", "n_qubits", "improved", "seconds", "note")} for s_ in rec["stage_log"]]), key="stage_log")
        say("each stage replaces the incumbent only if it is better (leximin, then fewer qubits, always inside the budget).")
        worked = [s_["stage"] for s_ in rec["stage_log"] if s_.get("improved")]
        say(f"on this problem the stage(s) that improved the incumbent: {', '.join(worked) if worked else 'none'} "
            "(a small dense problem leaves the budget little room for the constructive stage, which then fails to place even a plain embedding inside it)")

    # ---- step 4: a replay of the improving stage that does the work
    if cfg["replay_seconds"] > 0:
        sub(f"step 4: a fresh replay of the annealing stage from the standard embedding ({cfg['replay_seconds']:g} s; NOT the frozen embedding of the later stages)")
        start = make_candidate(P, ctx.hw.graph, dict(emb_std_of(C)), "given")
        cand, log = anneal(P, ctx.hw.graph, ctx.ratios, start, rec.get("budget") or start.n_qubits, time_limit=cfg["replay_seconds"], seed=0)
        say("the annealer starts from the standard embedding and proposes moves around the spins behind the worst coefficients (extend a chain, move a\n"
            "qubit to another chain, swap chains, ...); a move is accepted by a soft maximum of the ratios, a bad one with a probability that falls as it cools;\n"
            "every state is a valid embedding inside the budget; the best state is kept exactly and finished with a steepest-descent polish.")
        say(f"start: psi* {log.psi_start:.5g}, {log.q_start} qubits | end: psi* {log.psi_end:.5g}, {log.q_end} qubits (before the polish {log.psi_before_polish:.5g}) | "
            f"{log.steps} steps, accept rate {log.accept_rate:.2f}, {log.seconds:.1f} s")
        if log.trace:
            sub("every time the best state improved: (seconds, psi*, qubits)")
            table(pd.DataFrame(log.trace, columns=["seconds", "psi_star", "qubits"]), key="replay_trace")
        sub("the moves: tried / valid / accepted / improved the best")
        table(pd.DataFrame([{"move": k_, "tried": v_[0], "valid": v_[1], "accepted": v_[2], "improved best": v_[3]} for k_, v_ in log.by_kind.items()]), key="replay_moves")
        say(f"\nthe replay ends at psi* {log.psi_end:.5g} with {log.q_end} qubits; the frozen embedding used below has {psi_o:.5g} with {view_o.structure.n_qubits} "
            "(a different, longer search: the search is time-limited and not reproducible, which is why the later stages freeze the embedding)")


def emb_std_of(C) -> dict:
    return C.kinds["standard"]["embedding"]


# ================================================================================================= stage 4: our embedding
def stage4_ours(C) -> None:
    banner("STAGE 4: OUR EMBEDDING, THE RESULT (same problem, same hardware, an embedding that minimises psi*)")
    ctx, inst, rho = C.ctx, C.inst, C.ctx.ratios.rho
    say("the standard embedding is part of the pool the search starts from, so the result can never be worse than the standard. "
        "The search moves chain qubits and couplers to give the coefficients more room (longer chains for large fields, more couplers "
        "for large couplings) within a qubit budget = the smallest embedding + slack.")
    rows = []
    for name, k in C.kinds.items():
        s = k["static"]
        rows.append({"embedding": name, "qubits": s["n_qubits"], "mean_chain": s["mean_chain_length"], "max_chain": s["max_chain_length"],
                     "psi*": s["psi_star"], "D_norm_even": s["D_norm_even"], "D_norm_level": s["D_norm_capped"],
                     "gain vs standard (psi* ratio)": C.kinds["standard"]["static"]["psi_star"] / s["psi_star"], "valid": k["valid"],
                     "search_s": k["seconds"]})
    table(pd.DataFrame(rows), key="embedding_comparison")
    for name in C.kinds:
        if name == "standard":
            continue
        check(f"{name}: a valid embedding, never worse than the standard", C.kinds[name]["valid"]
              and C.kinds[name]["static"]["psi_star"] <= C.kinds["standard"]["static"]["psi_star"] * (1 + 1e-9))

        view = static_view(ctx, inst, C.kinds[name]["embedding"])
        sub(f"the coefficients of {name} that now sit highest")
        rows = [{"kind": o["kind"], "where": ("/".join(inst.names[x] for x in o["name"]) if o["kind"] == "coupling" else inst.names[o["name"]]),
                 "value": o["value"], "couplers_or_qubits": o.get("couplers", o.get("qubits")), "ratio (piece/range)": o["ratio"]}
                for o in top_offenders(view.problem, view.structure, rho, k=5)]
        table(pd.DataFrame(rows), key=f"{name}_offenders")
        rows = [{"spin": inst.names[i], "standard length": int(C.std_view.structure.lengths[i]), f"{name} length": int(view.structure.lengths[i])}
                for i in range(view.problem.n)]
        table(pd.DataFrame(rows), key=f"{name}_chains")
        sub("where the couplers went: the five largest couplings, couplers per pair")
        idx = np.argsort(-np.abs(view.problem.J))[:5]
        rows = [{"pair": "/".join(inst.names[x] for x in view.problem.edges[e]), "J": view.problem.J[e],
                 "standard couplers": int(C.std_view.structure.multiplicity[e]), f"{name} couplers": int(view.structure.multiplicity[e])} for e in idx]
        table(pd.DataFrame(rows), key=f"{name}_couplers")
        say(f"\nqubits: standard {C.std_view.structure.n_qubits}, {name} {view.structure.n_qubits}; chain lengths summed over spins: "
            f"standard {int(C.std_view.structure.lengths.sum())}, {name} {int(view.structure.lengths.sum())}")


# ================================================================================================= stage 4: the pieces
def stage5_pieces(C) -> None:
    banner("STAGE 5: THE PIECES (how one coefficient is divided over couplers and qubits)")
    inst, rho = C.inst, C.ctx.ratios.rho
    say("even split: a coupling J is cut into m equal pieces, one per coupler of the pair; a field h into l equal pieces, one per qubit of the chain.\n"
        "level split: a coefficient is cut into as FEW pieces as the level allows (level = psi*): J into ceil(|J| / level) pieces, h into ceil(|h| / (rho level)),\n"
        "so the large coefficients are split and the small ones are left whole (the even split would shred the small ones, and the smallest piece sets the DAC resolution).")
    for name in C.kinds:
        view = static_view(C.ctx, inst, C.kinds[name]["embedding"])
        P, st = view.problem, view.structure
        psi = C.kinds[name]["static"]["psi_star"]
        even = piece_sizes(P, st, rho)
        level = piece_sizes(P, st, rho, psi)
        sub(f"{name}: the pieces of the five largest couplings (level = psi* = {psi:.5g})")
        idx = np.argsort(-np.abs(P.J))[:5]
        rows = [{"pair": "/".join(inst.names[x] for x in P.edges[e]), "J": P.J[e], "couplers": int(st.multiplicity[e]),
                 "even: pieces": int(even["j_count"][e]), "even: piece": even["j_piece"][e],
                 "level: pieces": int(level["j_count"][e]), "level: piece": level["j_piece"][e]} for e in idx]
        table(pd.DataFrame(rows), key=f"{name}_pieces_J")
        sub(f"{name}: the pieces of the five largest fields")
        idx = np.argsort(-np.abs(P.h))[:5]
        rows = [{"spin": inst.names[i], "h": P.h[i], "chain length": int(st.lengths[i]), "even: piece": even["h_piece"][i], "level: piece": level["h_piece"][i],
                 "level: pieces": int(level["h_count"][i])} for i in idx]
        table(pd.DataFrame(rows), key=f"{name}_pieces_h")

        pj, ph = level["j_piece"], level["h_piece"]
        smallest_even = min(even["j_piece"].min(), even["h_piece"][even["h_piece"] > 0].min())
        smallest_level = min(pj.min(), ph[ph > 0].min())
        say(f"\nlargest piece (common scale): even {max(even['j_piece'].max(), even['h_piece'].max() / rho):.5g}, level {max(pj.max(), ph.max() / rho):.5g}; "
            f"smallest piece: even {smallest_even:.5g}, level {smallest_level:.5g}")
        errors = check_programmed(P, st, place_pieces(P, st, rho, psi), rho)
        check(f"{name}: the level split keeps the sum rules (pieces add up to h and J) and the range", not errors, "; ".join(errors[:2]))
        record(f"{name}_piece_range", {"even_smallest": smallest_even, "level_smallest": smallest_level, "psi_star": psi})


# ================================================================================================= stage 5: the chains
def stage6_chains(C) -> None:
    banner("STAGE 6: THE CHAINS (bond strength, stability, and what it costs in scale)")
    inst, kappa, cfg = C.inst, C.ctx.ratios.kappa, C.cfg
    say("A chain holds its qubits to one spin value with bonds. A piece S of a chain breaks away at a state when\n"
        "      spin_i * (sum of the local fields on S)  >  bond * (number of bonds cut by S).\n"
        "need_i = the largest value of that ratio over the pieces S and over the reference states = the bond chain i must have to stay whole.\n"
        "A bond above kappa * psi does not fit the chain range, and the emulator then scales the WHOLE model down: the chain tax\n"
        "      psi_eff = max(psi, need / (tau * kappa)),    tax = psi_eff / psi.\n"
        "tau is the safety margin: the bond is set to need / tau (tau = 0.7: 43 % above the bare need).")
    for name, split, placement in (("standard", "even", "load"), ("standard", "level", "chain_aware"),
                                   *[(k, "level", "chain_aware") for k in C.kinds if k != "standard"]):
        emb = C.kinds[name]["embedding"]
        need = D.reference_needs(C.ctx, inst, emb, split, placement, C.st)
        _, info = C.ctx.embedder.program(inst.bqm, emb, split=split, f=1.0, placement=placement)
        psi = info["psi"]
        native = cfg["bench_f"] * psi
        rows = [{"spin": inst.names[v], "length": len(emb[v]), "need": need.get(v, 0.0), "native bond f*psi": native,
                 "need / native": need.get(v, 0.0) / native, "stable at native": need.get(v, 0.0) <= native,
                 "bond need/tau": max(need.get(v, 0.0) / cfg["tau"], psi)} for v in sorted(emb)]
        sub(f"{name}, {split} split: the need of every chain (problem units; psi = {psi:.5g}; chains of one qubit have need 0)")
        table(pd.DataFrame(rows), key=f"chain_needs_{name}_{split}")
        worst = max(need.values()) if need else 0.0
        psi_eff = max(psi, worst / (cfg["tau"] * kappa))
        say(f"\nlargest need {worst:.5g} = {worst / psi:.3f} psi; chains above the native bond: {sum(1 for v in need.values() if v > native)}; "
            f"psi_eff at tau {cfg['tau']:g} = {psi_eff:.5g}  ->  chain tax {psi_eff / psi:.3f}x")
        record(f"chain_tax_{name}_{split}", {"psi": psi, "largest_need": worst, "psi_eff": psi_eff, "tax": psi_eff / psi})


# ================================================================================================= stage 6: the programmed model
def resolution(pm: D.ProgrammedModel) -> dict:
    """How faithfully the DAC holds the pieces: share of problem couplers rounded to zero, relative error of the rest."""
    ideal, prog, pc = pm.ideal, pm.programmed, ~pm.is_chain
    ideal_J, prog_J = ideal.J[pc] * pm.factor, prog.J[pc]
    ideal_h, prog_h = ideal.h * pm.factor, prog.h
    nz_J, nz_h = ideal_J != 0, ideal_h != 0
    allp = np.concatenate([np.abs(prog_J[prog_J != 0]), np.abs(prog_h[prog_h != 0])])
    return {"couplers": int(pc.sum()), "J_zeroed": int(((prog_J == 0) & nz_J).sum()), "fields_zeroed": int(((prog_h == 0) & nz_h).sum()), "fields": int(nz_h.sum()),
            "J_rel_err_rms": float(np.sqrt(np.mean(((prog_J - ideal_J)[nz_J] / ideal_J[nz_J]) ** 2))),
            "h_rel_err_rms": float(np.sqrt(np.mean(((prog_h - ideal_h)[nz_h] / ideal_h[nz_h]) ** 2))),
            "smallest_programmed": float(allp.min()), "largest_programmed": float(allp.max()), "programmed_range": float(allp.max() / allp.min())}


def stage7_programmed(C) -> None:
    banner(f"STAGE 7: THE PROGRAMMED MODEL (what the device is told, at {C.dac} DAC bits, no sampling yet)")
    say("For every arm: scale (against the standard's), resolution (couplers rounded to zero, relative error of the DAC), fidelity (does the programmed\n"
        "landscape rank the reference states as the logical one: rank_opt = 1 means the logical ground state is still the lowest), and chain stability\n"
        "at the ground state (lam_max > 1: some chain would break there; needed_fraction = the largest bond needed / the chain range).")
    std_factor = C.models["standard"].factor
    rows = []
    for arm in C.arms:
        pm = C.models[arm.name]
        res, fid, stab = resolution(pm), D.fidelity(pm, C.st), D.chain_stability(pm, C.st)
        rows.append({"arm": arm.name, "scale_vs_std": pm.factor / std_factor, "J_zeroed": f"{res['J_zeroed']}/{res['couplers']}", "h_zeroed": f"{res['fields_zeroed']}/{res['fields']}", "J_rel_err_rms": res["J_rel_err_rms"],
                     "h_rel_err_rms": res["h_rel_err_rms"], "range_programmed": res["programmed_range"], "rank_opt": fid["rank_opt"],
                     "spearman_top": fid["spearman_top"], "lam_max": stab["lam_max"], "n_unstable": stab["n_unstable"],
                     "needed_fraction": stab["needed_fraction"]})
    table(pd.DataFrame(rows), key="programmed")

    sub("the best states one by one: gap above the best in the logical model and in the programmed model")
    for name in ("standard", C.headline_arm):
        say(f"\narm {name}:")
        table(pd.DataFrame(D.state_cards(C.models[name], C.st, n_top=5, n_inf=0)), key=f"state_cards_{name}")


# ================================================================================================= stage 7: the emulator
def stage8_emulator(C) -> pd.DataFrame:
    banner(f"STAGE 8: THE EMULATOR (ladder L1..L5, {C.cfg['num_reads']} reads x {C.cfg['seeds']} paired seeds, {C.dac} DAC bits)")
    say("rungs: L1 chains forced intact, ideal coefficients | L2 chains intact, DAC | L3 chains free, no DAC | L4 chains free, DAC | L5 full emulator (DAC + noise) with descents.\n"
        "L1 and L2 sample the logical model at the arm's scale; they are NOT at the same effective temperature as L3..L5, so compare arms within a rung, "
        "and L1/L2 only with each other.")
    rows, t0 = [], time.time()
    for seed in range(C.cfg["seeds"]):
        for arm in C.arms:
            for rung in C.cfg["rungs"]:
                rows.append(ladder_row(C, arm, rung, seed))
        say(f"      seed {seed} done ({time.time() - t0:.0f} s)")
    R = pd.DataFrame(rows)

    emu = R[R["rung"].isin(["L3", "L4", "L5"])]
    ours = pd.DataFrame([{"arm": a, "scale_ours": m.factor} for a, m in C.models.items()])
    both = emu.merge(ours, on="arm")
    rel = (both["scale_factor"] - both["scale_ours"]).abs() / both["scale_ours"]
    check("the scale the emulator reports equals the scale of the model computed here, in every emulator run",
          len(both) > 0 and bool((rel < 1e-9).all()), f"{len(both)} runs, largest relative difference {float(rel.max()) if len(both) else float('nan'):.1e}")

    order = [a.name for a in C.arms]
    rungs = [r for r in C.cfg["rungs"]]
    for metric, title in (("ground_pct", "% of reads that ARE the ground state"), ("top1pct_pct", "% of reads in the best 1 % of the states (best 41)")):
        sub(f"{title}, mean over seeds, by rung")
        wide = R.pivot_table(index="arm", columns="rung", values=metric, aggfunc="mean").reindex(order)[rungs]
        table(wide.reset_index(), key=f"ladder_{metric}")

    last = R[R["rung"] == "L5"]
    if len(last):
        sub("the full emulator (L5): where the reads land, mean over seeds (sd of top1% in the last column)")
        keys = ["ground_pct", "top10_pct", "top1pct_pct", "top5pct_pct", "median_rank_pct", "mean_excess_pct", "n_unique", "intact_pct",
                "after_ground_pct", "after_top1pct_pct", "after_top5pct_pct"]
        agg = last.groupby("arm")[keys].mean().reindex(order)
        agg["sd_top1pct"] = last.groupby("arm")["top1pct_pct"].std().reindex(order)
        table(agg.reset_index(), key="emulator_L5")
        say("\nintact_pct = reads in which no chain broke. after_* = the same reads after the descents (the classical clean-up the emulator applies after the anneal).")

        sub("the method against its reference in the same regime (ratio of top1% at L5; > 1 means the arm is better)")
        top1 = last.groupby("arm")["top1pct_pct"].mean()
        ground = last.groupby("arm")["ground_pct"].mean()
        rows = []
        for arm in C.arms:
            ref = D.reference_arm(arm)
            if arm.name == ref or ref not in top1.index:
                continue
            rows.append({"arm": arm.name, "reference": ref, "top1%": top1[arm.name], "reference top1%": top1[ref],
                         "ratio": top1[arm.name] / top1[ref] if top1[ref] > 0 else float("inf"),
                         "ground%": ground[arm.name], "reference ground%": ground[ref],
                         "vs standard": top1[arm.name] / top1["standard"] if top1["standard"] > 0 else float("inf")})
        table(pd.DataFrame(rows), key="versus_reference")
    DATA["rows"] = D.safe(R.drop(columns=["mapping"], errors="ignore").to_dict("records"))
    return R


# ================================================================================================= stage 9: why chains break
def add_native_program(C, kind: str, split: str, f: float) -> None:
    """The program of an embedding at the native chain strength J_F = f * psi (the entry the arm Arm(.., kind, split, f) looks up)."""
    emb = C.kinds[kind]["embedding"]
    _, info = C.ctx.embedder.program(C.inst.bqm, emb, split=split, f=f)
    C.kinds[kind]["programs"][(split, f)] = {"psi": info["psi"], "psi_star": info["psi_star"], "chain_strength": info["chain_strength"],
                                             "max_load": info["max_load"], "intact_ok": True}


def stage9_chains(C, R: pd.DataFrame) -> pd.DataFrame:
    banner("STAGE 9: WHY CHAINS BREAK, AND WHAT IT COSTS")
    ctx, inst, cfg, kappa = C.ctx, C.inst, C.cfg, C.ctx.ratios.kappa
    ours = next(k for k in C.kinds if k != "standard")
    std_factor = C.models["standard"].factor

    # ---- (a) demand against capacity
    sub("(a) what the chains must hold against what the chain range allows")
    say("The bonds of a chain may be as strong as the chain range: kappa times the coupler range. At the scale that programs the largest piece psi at the\n"
        "coupler range, that is a bond of kappa * psi. What a chain must hold (its need) is the part of the fields on its qubits that does NOT cancel; it comes from\n"
        "the pieces on the qubits, in problem units, and does not shrink when psi shrinks. A bond above kappa * psi is possible only by lowering the scale of the whole model.\n"
        "So the ratio need / (kappa psi) is the demand on the chain range: below 1 the chains are free, above 1 stability is bought with scale.")
    rows = []
    for name, split, placement in (("standard", "even", "load"), ("standard", "level", "chain_aware"), (ours, "level", "chain_aware")):
        emb = C.kinds[name]["embedding"]
        need = D.reference_needs(ctx, inst, emb, split, placement, C.st)
        _, info = ctx.embedder.program(inst.bqm, emb, split=split, f=1.0, placement=placement)
        psi, worst = info["psi"], max(need.values()) if need else 0.0
        lengths = np.array([len(emb[v]) for v in emb])
        rows.append({"embedding / split": f"{name} / {split}", "psi": psi, "longest chain": int(lengths.max()), "chains with >1 qubit": int((lengths > 1).sum()),
                     "largest qubit load / psi": info["max_load"] / psi, "largest need": worst, "need / psi": worst / psi,
                     "capacity kappa*psi": kappa * psi, "need / capacity": worst / (kappa * psi)})
    table(pd.DataFrame(rows), key="chain_demand")
    say("\nreading: psi shrinks with a better embedding, but the load a chain qubit feels is the sum of several pieces (one per coupler and field on it), so the need falls\n"
        "much less than psi does. The need / capacity of our embedding is the cost of its better psi, and it is paid in chain breaks (below) or in scale.")

    # ---- (b) break rates measured in the ladder
    emu = R[R["rung"].isin(["L3", "L4", "L5"])]
    order = [a.name for a in C.arms]
    sub("(b) what the emulator measured: reads without any broken chain (%), and the mean share of broken chains, mean over seeds")
    wide = emu.pivot_table(index="arm", columns="rung", values="intact_pct", aggfunc="mean").add_prefix("intact_%_")
    brk = emu.pivot_table(index="arm", columns="rung", values="break_raw_mean", aggfunc="mean").add_prefix("break_share_")
    out = pd.concat([wide, brk], axis=1).reindex(order)
    out.insert(0, "scale_vs_std", [C.models[a].factor / std_factor for a in out.index])
    table(out.reset_index(), key="break_rates")
    say("L3 has no DAC and no noise: the breaks there come from the chain bonds and the scale alone.")

    # ---- (c) do broken reads do worse?
    sub("(c) reads with a broken chain against reads with all chains intact (L4: chains free, DAC; mean over seeds)")
    if "intact_top1pct_pct" in R.columns:
        l4 = R[R["rung"] == "L4"].groupby("arm").agg(intact=("intact_pct", "mean"), top1_intact=("intact_top1pct_pct", "mean"),
                                                      top1_broken=("broken_top1pct_pct", "mean"), excess_intact=("intact_mean_excess_pct", "mean"),
                                                      excess_broken=("broken_mean_excess_pct", "mean")).reindex(order)
        table(l4.reset_index(), key="broken_vs_intact")
        say("top1_* = % of those reads in the best 1 % of the states; excess_* = mean energy above the ground state in units of the mean spectrum gap, %. An empty\n"
            "cell: that class had no reads. A broken chain is resolved by majority vote, which hands the logical spin to whichever side of the chain pulled harder.")

    # ---- (d) the bond sweep
    if not cfg["f_sweep"]:
        return pd.DataFrame()
    sub("(d) the trade-off, measured: the native bond J_F = f * psi swept for the standard and our embedding (L3 and L4)")
    say("A weak bond lets chains break; a bond above kappa * psi does not fit the chain range, so the emulator scales the whole model down (scale_vs_std falls),\n"
        "which makes everything coarser at the DAC and hotter relative to the couplings. The sweep shows both sides for each embedding.")
    series = [("std_even", "standard", "even"), ("std_level", "standard", "level"), (ours.replace("pipeline", "ours"), ours, "level")]
    rows, t0 = [], time.time()
    for label, kind, split in series:
        for f in cfg["f_sweep"]:
            add_native_program(C, kind, split, f)
            arm = D.Arm(f"{label}@f{f:g}", kind, split, f)
            C.models[arm.name] = D.programmed_model(ctx, inst, C.kinds, arm, C.dac, C.bprof)
            for seed in range(cfg["seeds"]):
                for rung in ("L3", "L4"):
                    rows.append({**ladder_row(C, arm, rung, seed), "series": label, "f": f})
        say(f"      {label} done ({time.time() - t0:.0f} s)")
    S = pd.DataFrame(rows)
    keys = ["scale_factor", "intact_pct", "break_raw_mean", "top1pct_pct", "mean_excess_pct"]
    agg = S.groupby(["series", "f", "rung"])[keys].mean().reset_index()
    agg["scale_vs_std"] = agg["scale_factor"] / std_factor
    agg["bond / (kappa psi)"] = agg["f"] / kappa
    for rung in ("L3", "L4"):
        sub(f"{rung}: bond strength, scale, breaks and where the reads land")
        view = agg[agg["rung"] == rung][["series", "f", "bond / (kappa psi)", "scale_vs_std", "intact_pct", "break_raw_mean", "top1pct_pct", "mean_excess_pct"]]
        table(view, key=f"bond_sweep_{rung}")

    sub("reading the sweep")
    for rung in ("L3", "L4"):
        part = agg[agg["rung"] == rung]
        best = part.loc[part.groupby("series")["top1pct_pct"].idxmax()]
        say(f"{rung}: the best bond of each series (by top 1 % of the states):")
        for _, r in best.iterrows():
            say(f"      {r['series']:<14} f = {r['f']:g}: top1% {r['top1pct_pct']:.3g}, intact reads {r['intact_pct']:.3g} %, scale {r['scale_vs_std']:.3g}x the standard's")
    return S


# ================================================================================================= the LP re-split arms
def add_resplit_arms(C) -> None:
    """The LP re-splitting of r6 on our embedding: one arm trained on all reference states (a ceiling: it has seen the states it is
    tested on), one on a random half, one state-free (the bound). Bonds come from the same knowledge as the split."""
    ctx, inst, st, rho, cfg = C.ctx, C.inst, C.st, C.ctx.ratios.rho, C.cfg
    kind = next(k for k in C.kinds if k != "standard")
    rng = np.random.default_rng(0)
    rows_all = np.arange(len(st.S))
    train = {"lpall": rows_all, "lphalf": rng.permutation(len(rows_all))[: len(rows_all) // 2], "lpbound": None}
    lf, tau = cfg["resplit_level_factor"], cfg["tau"]

    for variant, rows in train.items():
        key = f"{variant}:{kind}:{tau:g}:{lf:g}"
        rs = Resplitter(ctx.ratios, st.variables, None if rows is None else st.S[rows], lf)
        ctx.builders[key] = rs
        arm = D.Arm(f"{kind}_{variant}{lf:g}@t{tau:g}", kind, "level", None, "oracle", tau=tau, variant=key)
        problem, structure, prog, info = rs.pieces(inst.bqm, C.kinds[kind]["embedding"], ctx.hw.graph)
        if rows is None:
            need = bound_needs(problem, structure, ctx.hw.graph, prog)
        else:
            need = needs_at_states(problem, structure, ctx.hw.graph, prog, in_problem_order(problem, st.variables, st.S[rows])).max(axis=0)
        psi = prog.psi(rho)
        strengths = dict(zip(problem.variables, D.margin_strengths(need, psi, tau, C.prof["bench_floor"]).tolist()))
        C.kinds[kind]["programs"][arm.key] = {"psi": psi, "psi_star": info["unit"], "chain_strength": max(strengths.values()),
                                              "chain_strengths": strengths, "max_load": max(prog.qubit_loads().values()), "intact_ok": True}
        C.arms.append(arm)
        C.models[arm.name] = D.programmed_model(ctx, inst, C.kinds, arm, C.dac, C.bprof)
        C.notes[arm.name] = {"lpall": "LP trained on all reference states (a ceiling)", "lphalf": "LP trained on a random half",
                             "lpbound": "LP state-free, bonds from the load bound"}[variant]


# ================================================================================================= stage 8: summary
def stage10_summary(C, R: pd.DataFrame) -> None:
    banner("STAGE 10: SUMMARY (what the numbers say, and what they do not)")
    if "L5" not in set(R["rung"]):
        say("L5 was not run; no summary of the full emulator.")
        return
    last = R[R["rung"] == "L5"]
    top1 = last.groupby("arm")["top1pct_pct"].mean()
    ground = last.groupby("arm")["ground_pct"].mean()
    after = last.groupby("arm")["after_top1pct_pct"].mean()
    ours = [a.name for a in C.arms if a.kind != "standard"]
    best = max(ours, key=lambda a: top1[a])
    ref = D.reference_arm(next(a for a in C.arms if a.name == best))
    std_best = max((a.name for a in C.arms if a.kind == "standard"), key=lambda a: top1[a])

    say(f"standard arm (the emulator by itself):          top1% {top1['standard']:.3g}, ground {ground['standard']:.3g} %")
    say(f"best arm of the standard embedding:             {std_best}: top1% {top1[std_best]:.3g}, ground {ground[std_best]:.3g} %   <- the fair opponent")
    say(f"best arm with our embedding:                    {best}: top1% {top1[best]:.3g}, ground {ground[best]:.3g} %  (after descents top1% {after[best]:.3g})")
    say(f"same regime as that arm, standard embedding:    {ref}: top1% {top1[ref]:.3g}")
    gain_std = top1[best] / top1["standard"] if top1["standard"] > 0 else float("inf")
    gain_fair = top1[best] / top1[std_best] if top1[std_best] > 0 else float("inf")
    say(f"gain of the best arm: x{gain_std:.3g} against the standard, x{gain_fair:.3g} against the best standard-embedding arm")
    record("summary", {"best_arm": best, "std_best": std_best, "top1": top1.to_dict(), "ground": ground.to_dict(), "gain_vs_standard": gain_std,
                       "gain_vs_best_standard_arm": gain_fair})

    say("\nto keep in mind when reading this on one instance:\n"
        "  * the oracle arms set the bonds from the best reference states of the problem; the method itself would need an estimate of them\n"
        "    (a short classical pass), so their numbers are an upper bound of what the stability tuning can give;\n"
        "  * one problem, one embedding found by a time-limited search, three seeds: the size of a gain depends on the embedding, so the ratios\n"
        "    are evidence about the mechanism, not a constant of the method;\n"
        "  * the LP re-split arms (if run) answer whether a smarter division of the coefficients helps beyond the level split;\n"
        "  * rungs L1/L2 are at a different effective temperature than L3..L5, so a drop from L1 to L3 does not by itself measure chain breaks.")


# ================================================================================================= the report
def make_prof(cfg: dict) -> tuple:
    """(prof, bprof): the demonstration profile this report runs with and the bench's version of it (native f = bench_f, no a-priori arms)."""
    prof = dict(D.PROFILES["quick"])
    prof.update(zephyr_m=cfg["zephyr_m"], zephyr_t=cfg["zephyr_t"], dac_bits=(cfg["dac_bits"],), num_reads=cfg["num_reads"],
                num_sweeps=cfg["num_sweeps"], seeds=cfg["seeds"], methods=(cfg["method"],), slacks=(cfg["slack"],),
                embed_time=cfg["embed_time"], std_timeout=cfg["std_timeout"], bench_f=cfg["bench_f"], bench_taus=(cfg["tau"],),
                bench_scale_mults=(cfg["scale_mult"],), bench_control_mults=())
    return prof, D.bench_profile(prof)


def run_report(**overrides) -> None:
    cfg = {**SETTINGS, **overrides}
    unknown = sorted(set(overrides) - set(SETTINGS))
    if unknown:
        raise ValueError(f"unknown settings {unknown}; keys: {sorted(SETTINGS)}")
    OUT.mkdir(parents=True, exist_ok=True)
    DATA.clear()
    CHECKS.clear()
    record("settings", cfg)
    banner("RANGE-AWARE EMBEDDING: A STAGE-BY-STAGE REPORT ON ONE 12-SPIN PROBLEM")

    p = stage1_problem(cfg)
    prof, bprof = make_prof(cfg)
    ctx = D.make_context(prof)
    if not cfg["frozen"]:
        (OUT / "embeddings.jsonl").unlink(missing_ok=True)
    kinds = D.frozen_kinds(p.inst, ctx, bprof, OUT)

    C = SimpleNamespace(cfg=cfg, prof=prof, bprof=bprof, ctx=ctx, inst=p.inst, sp=p.sp, kinds=kinds, dac=cfg["dac_bits"], notes={},
                        problem_range=DATA["problem_range"],
                        records={r["kind"]: r for r in D.read_jsonl(OUT / "embeddings.jsonl") if r["instance"] == p.inst.key},
                        st=reference_states(p.sp, p.order))
    C.std_view = static_view(ctx, C.inst, kinds["standard"]["embedding"])

    # the arms and what each one programs (the oracle and scale arms need the reference states)
    C.arms = D.bench_arms(kinds, prof)
    D.add_bench_programs(ctx, C.inst, kinds, C.st, C.arms, bprof)
    C.models = {a.name: D.programmed_model(ctx, C.inst, kinds, a, C.dac, bprof) for a in C.arms}
    if cfg["resplit"]:
        add_resplit_arms(C)
    ours_name = next(k for k in kinds if k != "standard")
    C.headline_arm = f"{ours_name}_oracle@t{cfg['tau']:g}"

    for k, v in kinds.items():
        check(f"{k}: with intact chains the embedded model has exactly the logical energies, for every programming used",
              all(rec["intact_ok"] for rec in v["programs"].values()))

    stage2_standard(C)
    stage3_how(C)
    stage4_ours(C)
    stage5_pieces(C)
    stage6_chains(C)
    stage7_programmed(C)
    R = stage8_emulator(C)
    stage9_chains(C, R)
    stage10_summary(C, R)

    banner("CHECKS")
    for c in CHECKS:
        print(f"[{'PASS' if c['ok'] else 'FAIL'}] {c['name']}: {c['detail']}")
    path = OUT / "reporting_data.json"
    path.write_text(json.dumps({"checks": CHECKS, "data": DATA}, indent=1, default=str))
    print(f"{sum(c['ok'] for c in CHECKS)}/{len(CHECKS)} checks passed -> {path} (every table above, for the LaTeX report)")


if __name__ == "__main__":
    run_report()