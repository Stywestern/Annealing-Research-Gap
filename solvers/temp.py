"""Sampler-free sweep of the encoding (radix / unary / bounded with global mu / bounded with per-variable mu).
Per configuration: qubits, largest weight, Ising max, predicted scale factor and binding constraint (h, problem J, chain),
J / h zeroed by the DAC, price resolution, thermal imbalance spread. Writes test_mu_sweep_selftest.json.
usage: python test_mu_sweep.py [--case case5] [--bits 5] [--safety 1.5] [--precision 10] [--mus 64,32,16,8,4]"""
import argparse, json, math, time, traceback
import numpy as np
import pandas as pd
import pandapower.networks as pn
from dwave.embedding.chain_strength import uniform_torque_compensation

from solvers.qubo_formulator import QuboFormulator

BASE = {
    "formulation": "dc_ptdf", "encoding": "radix", "mw_precision": 10.0, "angle_precision": None,
    "penalty_balance": None, "penalty_line": None, "penalty_safety": 1.5, "penalty_mode": "heuristic",
    "ptdf_threshold": 0.05, "ptdf_rel_threshold": None, "ptdf_round_to": None, "feasibility_tol_mw": None,
    "rebalance_slack": True, "scale_line_constraints": True, "smart_slack_side": True, "slack_precision_factor": 1.0,
    "decode_with_full_ptdf": True, "snap_weights": True, "ext_fallback_mult": 2.0, "risk_noise_frac": 0.03125,
    "theta_smart_slack": True, "single_reference_angle": True, "bounded_mu": 4}
H_RANGE, J_RANGE, CHAIN_EXT = 4.0, 1.0, 2.0
BETA_HW = 13.209446898726279                       # emulator beta_nominal, per programmed energy unit
CHECKS, ROWS = [], []
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)


def check(name, ok, detail=""):
    CHECKS.append({"name": name, "ok": bool(ok), "detail": str(detail)})
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")


class MuFormulator(QuboFormulator):
    """QuboFormulator whose bounded mu may depend on the variable: mu_rule(kappa, group, key) -> int."""
    def __init__(self, *a, mu_rule=None, **kw):
        super().__init__(*a, **kw)
        self.mu_rule = mu_rule

    def _register(self, group, key, prefix, abs_lo, abs_hi, precision):
        if self.encoding == "bounded" and self.mu_rule and precision and precision > 0 and abs_hi > abs_lo:
            kappa = int(math.floor((abs_hi - abs_lo) / precision + 1e-9))
            old, self.bounded_mu = self.bounded_mu, max(1, int(self.mu_rule(kappa, group, key)))
            try:
                return super()._register(group, key, prefix, abs_lo, abs_hi, precision)
            finally:
                self.bounded_mu = old
        return super()._register(group, key, prefix, abs_lo, abs_hi, precision)


def covers(reg):
    """Independent check: every multiple of the precision up to the sum of the weights is reachable."""
    u = reg["precision"]
    ws = [int(round(w / u)) for w in reg["weights"]]
    m = 1
    for w in ws:
        m |= m << w
    return m == (1 << (sum(ws) + 1)) - 1


def analyse(net, label, encoding, mu=4, rule=None, bits=5, safety=1.5, precision=10.0):
    fm = MuFormulator(**{**BASE, "encoding": encoding, "bounded_mu": mu, "penalty_safety": safety, "mw_precision": precision}, mu_rule=rule)
    bqm, cx = fm._formulate_qubo(net)
    spin = bqm.change_vartype("SPIN", inplace=False)
    h, J = np.array(list(spin.linear.values())), np.array(list(spin.quadratic.values()))
    sh, sj = H_RANGE / 2 ** (bits - 1), J_RANGE / 2 ** (bits - 1)
    cs = float(uniform_torque_compensation(spin, prefactor=1.414))
    lim = {"h": H_RANGE / abs(h).max(), "problem J": J_RANGE / abs(J).max(), "chain": CHAIN_EXT / cs}
    binds = min(lim, key=lim.get); f = lim[binds]
    R = fm.var_registry
    regs = [(g, k, r) for g, d in R.items() for k, r in d.items() if r["bits"]]
    disp = [(g, k, r) for g, k, r in regs if g in fm._DISPATCH_TYPES]
    c1 = sorted({round(fm._cost_coeffs(g, k)[1], 9) for g, k, r in disp})
    gap = min(np.diff(c1)) * precision if len(c1) > 1 else float("nan")      # smallest price gap per precision step (EUR)
    kT = 1.0 / (BETA_HW * f)
    row = {"config": label, "qubits": len(spin.variables), "slack bits": sum(len(r["bits"]) for g, k, r in regs if g == "slack_lines"),
           "max w MW": max(max(r["weights"]) for g, k, r in regs), "Ising max": max(abs(h).max(), abs(J).max()),
           "dyn range": cx["hardware_limits"].get("ising_dynamic_range"), "at-risk %": cx["hardware_limits"].get("ising_at_risk_percent"),
           "scale f": f, "binds": binds, "J zeroed %": 100 * np.mean(np.abs(f * J) < sj / 2), "h zeroed %": 100 * np.mean(np.abs(f * h) < sh / 2),
           "price gap / J step": gap * f / sj, "J step (EUR units)": sj / f, "kT (QUBO)": kT,
           "thermal imbalance MW": math.sqrt(kT / (2 * fm.lambda_balance)),
           "bits per var": " ".join(f"{g[:3]}{k}:{len(r['bits'])}" for g, k, r in regs), "_cover": all(covers(r) for g, k, r in regs)}
    return row


def main(case, bits, safety, precision, mus):
    t0 = time.time()
    net = getattr(pn, case)()
    net.ext_grid["min_p_mw"] = 0.0
    kw = dict(bits=bits, safety=safety, precision=precision)
    ROWS.append(analyse(net, "radix", "radix", **kw))
    ROWS.append(analyse(net, "unary", "unary", **kw))
    for mu in mus:
        ROWS.append(analyse(net, f"bounded mu={mu}", "bounded", mu=mu, **kw))
    for t in (1, 2, 3):
        ROWS.append(analyse(net, f"bounded rel t={t} (mu=kappa>>t)", "bounded", rule=lambda k, g, key, t=t: k >> t, **kw))
    ref = analyse(net, "bounded mu=1e6", "bounded", mu=10 ** 6, **kw)

    df = pd.DataFrame(ROWS)
    show = df.drop(columns=["bits per var", "_cover"])
    print(show.to_string(index=False, float_format=lambda x: f"{x:.4g}"))
    print("\nbits per variable:")
    for r in ROWS:
        print(f"  {r['config']:<34} {r['bits per var']}")

    check("every weight set reaches every grid value (independent subset-sum check)", all(r["_cover"] for r in ROWS), "all configurations")
    bnd = [r for r in ROWS if r["config"].startswith("bounded mu=")]
    q = [r["qubits"] for r in sorted(bnd, key=lambda r: int(r["config"].split("=")[1]))]
    check("qubits do not increase with mu", all(a >= b for a, b in zip(q, q[1:])), f"qubits by increasing mu: {q}")
    check("bounded with huge mu == radix qubit count", ref["qubits"] == ROWS[0]["qubits"], f"{ref['qubits']} vs {ROWS[0]['qubits']}")
    check("unary has the most qubits", ROWS[1]["qubits"] == max(r["qubits"] for r in ROWS), f"{ROWS[1]['qubits']} qubits")
    if case == "case5" and safety == 1.5 and precision == 10.0:           # anchors from the pipeline reports
        r4 = next((r for r in ROWS if r["config"] == "bounded mu=4"), None)
        check("anchor: radix 32 qubits, scale == P10R emulator 4.105e-6 (problem J)", ROWS[0]["qubits"] == 32 and abs(ROWS[0]["scale f"] / 4.105090e-6 - 1) < 0.01 and ROWS[0]["binds"] == "problem J",
              f"{ROWS[0]['qubits']} qubits, f {ROWS[0]['scale f']:.4g}, binds {ROWS[0]['binds']}")
        if r4:
            check("anchor: bounded mu=4 68 qubits, scale == P10B emulator 4.803e-5 (chain)", r4["qubits"] == 68 and abs(r4["scale f"] / 4.803457e-5 - 1) < 0.01 and r4["binds"] == "chain",
                  f"{r4['qubits']} qubits, f {r4['scale f']:.4g}, binds {r4['binds']}")
    json.dump({"case": case, "bits": bits, "safety": safety, "precision": precision, "seconds": round(time.time() - t0, 1), "checks": CHECKS, "rows": ROWS},
              open("test_mu_sweep_selftest.json", "w"), indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    bad = sum(not c["ok"] for c in CHECKS)
    print(f"\n{len(CHECKS) - bad}/{len(CHECKS)} checks passed -> test_mu_sweep_selftest.json ({time.time() - t0:.1f} s)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", default="case5"); ap.add_argument("--bits", type=int, default=5)
    ap.add_argument("--safety", type=float, default=1.5); ap.add_argument("--precision", type=float, default=10.0)
    ap.add_argument("--mus", default="64,32,16,8,4")
    a = ap.parse_args()
    main(a.case, a.bits, a.safety, a.precision, [int(x) for x in a.mus.split(",")])