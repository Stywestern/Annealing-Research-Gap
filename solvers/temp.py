"""Constants through the pipeline: original -> QUBO -> Ising -> embedded -> scaled + quantised.
Question: does the chain strength or the problem itself set the scale factor (and so the DAC resolution)?
Writes test_constants_pipeline_selftest.json.   usage: python test_constants_pipeline.py [--case case5] [--bits 5]"""
import argparse, json, time, traceback
import numpy as np
import pandas as pd
import dimod
import pandapower.networks as pn
from dwave.embedding import embed_bqm
from dwave.embedding.chain_strength import uniform_torque_compensation

from solvers.qubo_formulator import QuboFormulator

CONFIG = {
    "formulation": "dc_ptdf", "encoding": "radix", "mw_precision": 10.0, "angle_precision": None,
    "penalty_balance": None, "penalty_line": None, "penalty_safety": 1.0, "penalty_mode": "heuristic",
    "ptdf_threshold": 0.05, "ptdf_rel_threshold": None, "ptdf_round_to": None, "feasibility_tol_mw": None,
    "rebalance_slack": True, "scale_line_constraints": True, "smart_slack_side": True, "slack_precision_factor": 1.0,
    "decode_with_full_ptdf": True, "snap_weights": True, "ext_fallback_mult": 2.0, "risk_noise_frac": 0.03125,
    "theta_smart_slack": True, "single_reference_angle": True, "bounded_mu": 4}

H_RANGE, J_RANGE, CHAIN_J = (-4.0, 4.0), (-1.0, 1.0), (-2.0, 1.0)
BETA_HW = 13.209446898726279                       # beta_nominal of the emulator, per programmed energy unit
# from the emulator report (case5, seed-independent)
REF_SCALE, REF_CHAIN, REF_PHYS, REF_MAXCHAIN = 6.157635467980296e-06, 151486.7865058092, 98, 4

CHECKS, REPORT = [], {}
pd.set_option("display.width", 220); pd.set_option("display.max_columns", 30)


def check(name, ok, detail=""):
    CHECKS.append({"name": name, "ok": bool(ok), "detail": str(detail)})
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")


class section:
    def __init__(self, name): self.name = name
    def __enter__(self): print(f"\n=== {self.name} ==="); return self
    def __exit__(self, et, ev, tb):
        if ev is not None:
            traceback.print_exception(et, ev, tb)
            check(f"{self.name}: no exception", False, f"{et.__name__}: {ev}")
        return True


def stats(vals):
    a = np.abs(np.asarray(list(vals), float))
    nz = a[a > 1e-12]
    if not nz.size:
        return {"n": int(a.size), "n_nonzero": 0, "max": None, "min_nz": None, "median_nz": None, "dyn_range": None}
    return {"n": int(a.size), "n_nonzero": int(nz.size), "max": float(nz.max()), "min_nz": float(nz.min()),
            "median_nz": float(np.median(nz)), "dyn_range": float(nz.max() / nz.min())}


def quad_of(b, x, y):
    try:
        return b.get_quadratic(x, y, default=0.0)
    except Exception:
        return 0.0


def quant(x, step, rng):
    return np.clip(np.round(x / step) * step, *rng)


def get_embedding(source):
    """The project's own embedding stack (same as the emulator), fallback minorminer seed 0."""
    try:
        from solvers.simulated_quantum_annealing.s1_hardware import Hardware
        from solvers.simulated_quantum_annealing.s1b_embedding import find_embeddings, select_best
        hw = Hardware.ideal_zephyr(m=12, t=4)
        embs = find_embeddings(source, hw, methods=["clique", "minorminer"], seeds=[0, 1, 2], timeout=120)
        label, emb = select_best(embs)
        return label, {k: list(v) for k, v in emb.items()}, hw.graph
    except Exception as e:
        print(f"  project embedding stack failed ({type(e).__name__}: {e}); falling back to minorminer seed 0")
        import dwave_networkx as dnx, minorminer
        g = dnx.zephyr_graph(12, 4)
        emb = minorminer.find_embedding(list(source.quadratic), g, random_seed=0)
        return "minorminer_fallback", {k: list(v) for k, v in emb.items()}, g


def main(case, bits):
    t0 = time.time()
    S, rows = {}, []
    rng = np.random.default_rng(0)

    def add(stage, lin=(), quad=()):
        a, b = stats(lin), stats(quad)
        rows.append({"stage": stage, "n_lin": a["n_nonzero"], "n_quad": b["n_nonzero"], "max_lin": a["max"], "max_quad": b["max"],
                     "min_nz": min([x for x in (a["min_nz"], b["min_nz"]) if x is not None], default=None),
                     "dyn_range": (max([x for x in (a["max"], b["max"]) if x is not None]) /
                                   min([x for x in (a["min_nz"], b["min_nz"]) if x is not None])) if (a["max"] or b["max"]) else None})

    # ------------------------------------------------------------------------------------------ 0-2: original, QUBO, Ising
    with section("0-2 original -> QUBO -> Ising"):
        net = getattr(pn, case)()
        net.ext_grid["min_p_mw"] = 0.0
        fm = QuboFormulator(**CONFIG)
        bqm, cx = fm._formulate_qubo(net)
        spin = bqm.change_vartype(dimod.SPIN, inplace=False)
        labels = list(bqm.variables)
        R = fm.var_registry
        prices, weights = [], []
        for et in fm._DISPATCH_TYPES:
            for i, reg in R[et].items():
                c0, c1, c2 = fm._cost_coeffs(et, i)
                for w in reg["weights"]:
                    prices.append(c1 * w + c2 * w * w); weights.append(w)
        lam = fm.lambda_balance
        obj, bal = dimod.BinaryQuadraticModel.empty(dimod.BINARY), dimod.BinaryQuadraticModel.empty(dimod.BINARY)
        fm._build_objective(obj, net); fm._build_power_balance_ptdf(bal, net)
        add("0 original: price per bit c1*w [EUR]", prices)
        add("0 original: bit weights w [MW]", weights)
        add("1a QUBO objective only", obj.linear.values(), obj.quadratic.values())
        add("1b QUBO balance penalty only", bal.linear.values(), bal.quadratic.values())
        add("1  QUBO total (objective + balance + lines)", bqm.linear.values(), bqm.quadratic.values())
        add("2  Ising logical (spins)", spin.linear.values(), spin.quadratic.values())
        S.update(net=net, fm=fm, bqm=bqm, spin=spin, labels=labels, obj=obj, bal=bal, prices=np.array(prices), lam=lam)

        # checks: Ising conversion, independent analytic balance maximum
        X = rng.integers(0, 2, (40, len(labels)))
        d = bqm.energies((X, labels)) - spin.energies((2 * X - 1, labels))
        check("QUBO -> Ising preserves energies", np.ptp(d) < 1e-6 * max(1.0, abs(d).max()) and abs(d).max() < 1e-6 * max(1, abs(bqm.energies((X, labels))).max()),
              f"max |diff| {abs(d).max():.3g}")
        w_sorted = sorted(weights, reverse=True)
        analytic = 2 * lam * w_sorted[0] * w_sorted[1]
        got = max(abs(v) for v in bal.quadratic.values())
        check("balance-only max |Q| == 2*lambda*w1*w2 (independent)", abs(got - analytic) < 1e-6 * analytic, f"{got:.6g} vs {analytic:.6g}")
        qmax = max(abs(v) for v in bqm.quadratic.values()); jmax = max(abs(v) for v in spin.quadratic.values())
        check("Ising max |J| == QUBO max |Q| / 4", abs(jmax - qmax / 4) < 1e-6 * jmax, f"{jmax:.6g} vs {qmax / 4:.6g}")

        top = sorted(bqm.quadratic.items(), key=lambda kv: -abs(kv[1]))[:8]
        tr = []
        for (a, b), q in top:
            qo, qb = quad_of(obj, a, b), quad_of(bal, a, b)
            tr.append({"pair": f"{a} | {b}", "Q total": q, "Ising J": q / 4, "from objective": qo, "from balance": qb, "from lines (rest)": q - qo - qb})
        print("\ntop QUBO couplings (where the largest constant comes from):")
        print(pd.DataFrame(tr).round(1).to_string(index=False))
        REPORT["top_pairs"] = tr
        print(f"\nload {sum(fm._load_mw.values())} MW | lambda_balance {lam:.6g} | largest weights {w_sorted[:3]} | "
              f"bit prices {min(prices):.0f}..{max(prices):.0f} EUR")

    # ------------------------------------------------------------------------------------------ 3: embedding
    with section("3 embedding (project stack, chain strength = the emulator's applied value)"):
        spin = S["spin"]
        label, chains, graph = get_embedding(S["bqm"])
        cs_spin = float(uniform_torque_compensation(spin, prefactor=1.414))
        cs_bin = float(uniform_torque_compensation(S["bqm"], prefactor=1.414))
        cs = REF_CHAIN
        emb = embed_bqm(spin, chains, graph, chain_strength=cs)
        q2l = {q: l for l, ch in chains.items() for q in ch}
        ev = list(emb.variables)
        h_phys = np.array([emb.linear[q] for q in ev])
        Jp, Jc, pair_n = [], [], {}
        for (u, v), b in emb.quadratic.items():
            if q2l[u] == q2l[v]:
                Jc.append(b)
            else:
                Jp.append(b); k = frozenset((q2l[u], q2l[v])); pair_n[k] = pair_n.get(k, 0) + 1
        Jp, Jc = np.array(Jp), np.array(Jc)
        lens = [len(c) for c in chains.values()]
        add("3  embedded: physical h", h_phys, [])
        add("3  embedded: problem couplers", [], Jp)
        add("3  embedded: chain couplers", [], Jc)
        print(pd.DataFrame(rows).round(4).to_string(index=False))
        lj = sorted(spin.quadratic.items(), key=lambda kv: -abs(kv[1]))[0]
        k = frozenset(lj[0])
        print(f"\nembedding '{label}': {len(ev)} physical qubits, chain lengths {min(lens)}..{max(lens)} (mean {np.mean(lens):.2f}), "
              f"{len(Jc)} chain couplers, {len(Jp)} problem couplers")
        print(f"largest logical |J| {abs(lj[1]):,.0f} (pair {lj[0]}) uses {pair_n.get(k, 0)} physical coupler(s); "
              f"largest physical problem |J| {abs(Jp).max():,.0f}; largest physical |h| {abs(h_phys).max():,.0f}")
        print(f"UTC chain strength (prefactor 1.414): on spin model {cs_spin:,.0f}, on binary model {cs_bin:,.0f}; emulator applied {REF_CHAIN:,.0f}")
        check("embedded problem couplers: sum over couplers == logical J", all(
            abs(sum(b for (u, v), b in emb.quadratic.items() if q2l[u] != q2l[v] and frozenset((q2l[u], q2l[v])) == kk) - spin.quadratic[tuple(kk)]) < 1e-6 * max(1, abs(spin.quadratic[tuple(kk)]))
            for kk in list(pair_n)[:30]), "first 30 pairs")
        check("chain couplers are all -chain_strength (spin)", np.allclose(Jc, -cs), f"min {Jc.min():.1f} max {Jc.max():.1f} vs {-cs:.1f}")
        lab = list(spin.variables); idx = {l: i for i, l in enumerate(lab)}
        Sl = rng.choice([-1, 1], size=(40, len(lab)))
        Sp = np.stack([Sl[:, idx[q2l[q]]] for q in ev], axis=1)
        dd = emb.energies((Sp, ev)) - spin.energies((Sl, lab))
        check("chain-consistent states: embedded - logical energy is constant", np.ptp(dd) < 1e-6 * max(1, abs(dd).max()), f"spread {np.ptp(dd):.3g}")
        check("UTC reproduces the emulator's chain strength (either model)", min(abs(cs_spin / REF_CHAIN - 1), abs(cs_bin / REF_CHAIN - 1)) < 0.02,
              f"spin {cs_spin:,.0f}, binary {cs_bin:,.0f}, emulator {REF_CHAIN:,.0f} (it may apply caps/multipliers)")
        check("embedding footprint == emulator's", len(ev) == REF_PHYS and max(lens) == REF_MAXCHAIN, f"{len(ev)} qubits, max chain {max(lens)} vs {REF_PHYS}/{REF_MAXCHAIN} ({label})")
        S.update(h_phys=h_phys, Jp=Jp, cs=cs)
        REPORT["embedding"] = {"label": label, "qubits": len(ev), "chain_len_min_max": [min(lens), max(lens)], "uct_spin": cs_spin, "uct_binary": cs_bin,
                               "max_logical_J": abs(lj[1]), "couplers_of_max_pair": pair_n.get(k, 0), "max_phys_problem_J": float(abs(Jp).max()), "max_phys_h": float(abs(h_phys).max())}

    # ------------------------------------------------------------------------------------------ 4: scaling variants
    with section(f"4 scaling variants ({bits}-bit DAC): who binds the scale factor?"):
        sh, sj = H_RANGE[1] / 2 ** (bits - 1), J_RANGE[1] / 2 ** (bits - 1)
        spin = S["spin"]
        hl = np.array([spin.linear[v] for v in spin.variables]); Jl = np.array(list(spin.quadratic.values()))
        hp, Jp, cs = S["h_phys"], S["Jp"], S["cs"]
        hmax, Jmax = abs(hp).max(), abs(Jp).max()
        out = []

        def variant(name, f, binding, chain_scaled, h, J):
            Jq, hq = quant(f * J, sj, J_RANGE), quant(f * h, sh, H_RANGE)
            out.append({"variant": name, "factor": f, "binds": binding,
                        "chain scaled": chain_scaled, "chain in QUBO units": (chain_scaled / f) if chain_scaled else None,
                        "J step (QUBO)": sj / f, "h step (QUBO)": sh / f,
                        "J zeroed %": 100 * np.mean(Jq[J != 0] == 0), "h zeroed %": 100 * np.mean(hq[h != 0] == 0),
                        "min bit price / J step": S["prices"][S["prices"] > 0].min() * f / sj, "kT (QUBO)": 1 / (BETA_HW * f)})
            return f

        lh, lj_, lc1, lc2 = H_RANGE[1] / hmax, J_RANGE[1] / Jmax, J_RANGE[1] / cs, abs(CHAIN_J[0]) / cs

        def pick(d):
            n = min(d, key=d.get); return d[n], n
        f_log = min(H_RANGE[1] / abs(hl).max(), J_RANGE[1] / abs(Jl).max())
        variant("logical, no embedding", f_log, "h" if H_RANGE[1] / abs(hl).max() < J_RANGE[1] / abs(Jl).max() else "problem J", None, hl, Jl)
        f1, b1 = pick({"h": lh, "problem J": lj_, "chain (plain J range)": lc1})
        variant("embedded, chain counted in the plain J range", f1, b1, f1 * cs, hp, Jp)
        f2, b2 = pick({"h": lh, "problem J": lj_, "chain (extended -2)": lc2})
        variant("embedded, chain counted in the extended range", f2, b2, f2 * cs, hp, Jp)
        f3, b3 = pick({"h": lh, "problem J": lj_})
        variant("PROPOSAL: problem sets the scale, chain fixed at -2", f3, b3, 2.0, hp, Jp)
        tab = pd.DataFrame(out)
        print(tab.round(6).to_string(index=False))
        print(f"\nlimits (factor): h {lh:.4g} | problem J {lj_:.4g} | chain plain {lc1:.4g} | chain extended {lc2:.4g}")
        print(f"chain strength {cs:,.0f} = {cs / Jmax:.3f} x the largest problem coupling ({Jmax:,.0f}); "
              f"it would start to bind at {Jmax:,.0f} (plain range) or {2 * Jmax:,.0f} (extended range)")
        print(f"under the proposal chains become {2 / f3:,.0f} QUBO units = {2 / f3 / cs:.2f} x the current strength")
        check("logical scale factor == emulator's", abs(f_log / REF_SCALE - 1) < 0.01, f"{f_log:.6g} vs {REF_SCALE:.6g}")
        check("embedded scale factor == emulator's (binding = problem J)", abs(f2 / REF_SCALE - 1) < 0.01 and b2 == "problem J", f"{f2:.6g}, binds {b2}")
        REPORT["variants"] = out
        REPORT["limits"] = {"h": lh, "problem_J": lj_, "chain_plain": lc1, "chain_extended": lc2, "cs_over_Jmax": cs / Jmax}

    json.dump({"case": case, "bits": bits, "seconds": round(time.time() - t0, 1), "checks": CHECKS, "stages": rows, "report": REPORT},
              open("test_constants_pipeline_selftest.json", "w"), indent=2,
              default=lambda o: o.item() if hasattr(o, "item") else (o.tolist() if hasattr(o, "tolist") else str(o)))
    bad = sum(not c["ok"] for c in CHECKS)
    print(f"\n{len(CHECKS) - bad}/{len(CHECKS)} checks passed -> test_constants_pipeline_selftest.json ({time.time() - t0:.1f} s)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", default="case5"); ap.add_argument("--bits", type=int, default=5)
    a = ap.parse_args()
    main(a.case, a.bits)