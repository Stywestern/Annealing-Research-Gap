"""Lossless DC optimal power flow as a binary quadratic model."""

from __future__ import annotations

from copy import copy
from dataclasses import dataclass, field
from math import ceil, floor, sqrt

import dimod
import numpy as np
from scipy.optimize import linprog


ASSETS = ("gen", "sgen", "ext_grid")
PREFIX = {"gen": "g", "sgen": "sg", "ext_grid": "ext"}
EPS = 1e-9


# -----------------------------------------------------------------------------
# Binary encodings and affine expressions
# -----------------------------------------------------------------------------

def encoding_weights(span, step, encoding="radix", mu=8, snap=True):
    """Weights for x = lower + sum(w_i b_i). All bit strings stay within the span."""
    if not np.isfinite(span) or span < 0 or not np.isfinite(step) or step <= 0:
        raise ValueError("Expected a finite nonnegative span and positive precision")
    if encoding not in ("radix", "unary", "bounded"):
        raise ValueError(f"Unknown encoding {encoding!r}")
    if encoding == "bounded" and (isinstance(mu, bool) or int(mu) != mu or mu < 1):
        raise ValueError("bounded_mu must be a positive integer")
    if span == 0:
        return []

    # Preserve both endpoints of an interval smaller than one requested step.
    if span < step:
        return [float(span)]

    units = int(floor(span / step))
    remainder = span - units * step

    # Accommodate floating-point representations such as 0.3 / 0.1.
    if np.isclose(remainder, step, atol=1e-12 * step, rtol=0):
        units += 1
        remainder = 0.0

    if encoding == "unary":
        counts = [1] * units
    else:
        counts = []
        left, power = units, 1
        limit = units if encoding == "radix" else int(mu)
        while left:
            w = min(power, limit, left)
            counts.append(w)
            left -= w
            power *= 2

    weights = [float(step) * w for w in counts]
    if not snap and remainder > 1e-12 * step:
        # Radix historically included the remainder in its last weight.
        if encoding == "radix":
            weights[-1] += remainder
        else:
            weights.append(remainder)
    return weights


@dataclass
class Affine:
    constant: float = 0.0
    terms: dict = field(default_factory=dict)

    def add(self, other, factor=1.0):
        self.constant += factor * other.constant
        for bit, w in other.terms.items():
            self.terms[bit] = self.terms.get(bit, 0.0) + factor * w
            if self.terms[bit] == 0.0:
                del self.terms[bit]
        return self

    def value(self, sample):
        return self.constant + sum(w * sample[b] for b, w in self.terms.items())

    def bounds(self):
        lower = self.constant + sum(w for w in self.terms.values() if w < 0)
        upper = self.constant + sum(w for w in self.terms.values() if w > 0)
        return lower, upper

    def add_to(self, bqm, linear=0.0, square=0.0):
        """Add linear * x + square * x² to a BINARY BQM."""
        a = self.constant
        bqm.offset += linear * a + square * a * a
        items = list(self.terms.items())
        for i, (bit, w) in enumerate(items):
            bqm.add_linear(bit, linear * w + square * w * (2 * a + w))
            if square:
                for other, z in items[:i]:
                    bqm.add_quadratic(bit, other, 2 * square * w * z)


@dataclass
class Constraint:
    name: str
    kind: str
    residual: Affine       # In MW, including the encoded slack where applicable
    scale: float = 1.0     # Printed normalized residual = residual / scale
    penalty: float = 0.0  # Cost per MW² of physical residual

    def energy(self, sample):
        return self.penalty * self.residual.value(sample) ** 2

    @property
    def normalized_penalty(self):
        return self.penalty * self.scale ** 2


def coefficient_stats(bqm):
    def stats(values):
        a = np.abs(np.asarray(list(values), dtype=float))
        a = a[a > 0]
        if not len(a):
            return {"count": 0, "min_abs": None, "max_abs": None, "range": None}
        return {"count": len(a), "min_abs": float(a.min()), "max_abs": float(a.max()),
                "range": float(a.max() / a.min())}

    h, J = list(bqm.linear.values()), list(bqm.quadratic.values())
    return {"linear": stats(h), "quadratic": stats(J), "combined": stats(h + J)}


# -----------------------------------------------------------------------------
# Configuration and formulation result
# -----------------------------------------------------------------------------

@dataclass(frozen=True)
class FormulationConfig:
    formulation: str = "dc_ptdf"
    mw_precision: float = 10.0
    angle_precision: float | None = None
    encoding: str = "radix"
    bounded_mu: int = 8
    snap_weights: bool = True

    tighten_bounds: bool = True
    presolve_line_screen: bool = True
    tight_angle_bounds: bool = True
    single_reference_angle: bool = True
    ptdf_threshold: float = 0.05
    ptdf_rel_threshold: float | None = None
    ptdf_round_to: float | None = None
    decode_with_full_ptdf: bool = True

    scale_line_constraints: bool = True
    smart_slack_side: bool = True
    theta_smart_slack: bool = True
    slack_precision_factor: float = 1.0

    penalty_mode: str = "heuristic"
    penalty_safety: float = 1.1
    penalty_balance: float | None = None
    penalty_line: float | None = None
    exact_max_bits: int = 18

    feasibility_tol_mw: float = 1e-6
    rebalance_slack: bool = False
    default_max_mw: float = 500.0
    ext_fallback_mult: float = 2.0

    def __post_init__(self):
        if self.formulation not in ("dc", "dc_ptdf", "dc_theta"):
            raise ValueError(f"Unknown DC formulation {self.formulation!r}")
        if self.encoding not in ("radix", "unary", "bounded"):
            raise ValueError(f"Unknown encoding {self.encoding!r}")
        if self.penalty_mode not in ("heuristic", "dual", "exact"):
            raise ValueError("penalty_mode must be 'heuristic', 'dual' or 'exact'")
        if self.penalty_mode == "exact" and (self.penalty_line is not None or self.penalty_balance is not None):
            raise ValueError("Exact calibration chooses the weights itself")
        if self.penalty_mode == "exact" and self.penalty_safety < 1:
            raise ValueError("Exact calibration requires penalty_safety >= 1")
        if not self.single_reference_angle:
            raise ValueError("This connected DC model uses one reference angle")
        for name in ("mw_precision", "slack_precision_factor", "penalty_safety", "default_max_mw",
                     "ext_fallback_mult", "angle_precision", "penalty_line", "penalty_balance", "ptdf_round_to"):
            v = getattr(self, name)
            if v is not None and (not np.isfinite(v) or v <= 0):
                raise ValueError(f"{name} must be positive and finite")
        for name in ("feasibility_tol_mw", "ptdf_threshold", "ptdf_rel_threshold"):
            v = getattr(self, name)
            if v is not None and (not np.isfinite(v) or v < 0):
                raise ValueError(f"{name} must be nonnegative and finite")
        for name in ("bounded_mu", "exact_max_bits"):
            v = getattr(self, name)
            if isinstance(v, bool) or not isinstance(v, (int, np.integer)) or v < 1:
                raise ValueError(f"{name} must be a positive integer")


@dataclass
class FormulatedProblem:
    bqm: dimod.BinaryQuadraticModel
    objective: dimod.BinaryQuadraticModel
    constraints: dict
    variables: dict
    complexity: dict
    _model: object = field(repr=False)

    def decode(self, sample, *, tolerance_mw=None, rebalance_slack=None):
        """Decode a complete binary sample. Both raw and reported dispatches are returned."""
        missing = set(self.bqm.variables).difference(sample)
        if missing:
            raise ValueError(f"Missing {len(missing)} QUBO bits, including {next(iter(missing))!r}")
        return self._model.decode(sample, tolerance_mw, rebalance_slack)

    def energy_breakdown(self, sample):
        objective = float(self.objective.energy(sample))
        penalties = {name: con.energy(sample) for name, con in self.constraints.items()}
        return {"objective": objective, "penalties": penalties, "total": objective + sum(penalties.values())}


# -----------------------------------------------------------------------------
# Network data and generation costs
# -----------------------------------------------------------------------------

def _number(row, key, default):
    value = row.get(key, default)
    return default if value is None or np.isnan(value) else float(value)


def _active(net, table):
    frame = getattr(net, table, None)
    if frame is None or frame.empty:
        return ()
    return frame[frame.in_service.astype(bool)].iterrows() if "in_service" in frame else frame.iterrows()


def _pwl_value(segments, p):
    """Integral of interval slopes from the first breakpoint."""
    p = np.asarray(p, dtype=float)
    value = np.zeros_like(p)
    for a, b, slope in segments:
        value += slope * np.clip(p - a, 0, b - a)
    return value


class _DCModel:
    """Per-network state. Each call to formulate() constructs one instance."""

    def __init__(self, net, cfg):
        self.cfg = cfg
        self.formulation = "dc_ptdf" if cfg.formulation == "dc" else cfg.formulation
        self.vars = {k: {} for k in (*ASSETS, "bus", "slack_lines")}
        self.assets, self.lines, self.constraints = [], [], {}
        self.costs = {k: {} for k in ASSETS}
        self.notes, self.screen, self.tightening = [], {}, {}
        self.objective = dimod.BinaryQuadraticModel.empty(dimod.BINARY)
        self._read_network(net)
        self._read_costs(net)

    def _read_network(self, net):
        buses = sorted(int(i) for i, _ in _active(net, "bus"))
        self.pos = {b: i for i, b in enumerate(buses)}
        self.load = {b: 0.0 for b in buses}
        self.bounds = {}

        # These elements change the DC topology or active-power injections.
        for name in ("trafo3w", "impedance", "dcline", "storage", "ward", "xward", "asymmetric_load", "asymmetric_sgen"):
            if any(True for _ in _active(net, name)):
                raise ValueError(f"Active {name} elements require an explicit DC model")
        if any(abs(_number(r, "p_mw", 0)) > EPS for _, r in _active(net, "shunt")):
            raise ValueError("A shunt with active-power consumption needs a DC injection model")
        for _, sw in _active(net, "switch"):
            if (sw.et == "b" and sw.closed) or (sw.et != "b" and not sw.closed):
                raise ValueError("Apply bus merging or open-branch switch topology before formulation")

        for _, row in _active(net, "load"):
            if int(row.bus) in self.pos:
                self.load[int(row.bus)] += float(row.p_mw) * _number(row, "scaling", 1.0)

        for et in ASSETS:
            for i, row in _active(net, et):
                bus, i = int(row.bus), int(i)
                if bus not in self.pos:
                    continue
                default = _number(row, "p_mw", 0.0) if et == "sgen" else self.cfg.default_max_mw
                lo, hi = _number(row, "min_p_mw", 0.0), _number(row, "max_p_mw", default)
                if not np.isfinite(lo) or not np.isfinite(hi) or hi < lo:
                    raise ValueError(f"{et} {i} requires finite ordered dispatch bounds")
                self.assets.append((et, i, bus))
                self.bounds[et, i] = (lo, hi)

        refs = [(i, bus) for et, i, bus in self.assets if et == "ext_grid"]
        if not refs:
            raise ValueError("DC formulation requires an in-service external grid")
        self.ref, self.ref_bus = refs[0]

        def add_branch(name, f, t, b, rating):
            if f not in self.pos or t not in self.pos:
                return
            if f == t or not np.isfinite(b) or b == 0 or np.isnan(rating) or rating < 0:
                raise ValueError(f"Invalid branch {name}")
            self.lines.append(dict(idx=name, f=int(f), t=int(t), b=float(b), p_max=float(rating)))

        for i, r in _active(net, "line"):
            if r.from_bus not in self.pos or r.to_bus not in self.pos:
                continue
            parallel = _number(r, "parallel", 1)
            x = float(r.x_ohm_per_km * r.length_km)
            if x == 0 or parallel <= 0:
                raise ValueError(f"Line {i} needs nonzero reactance and positive parallel count")
            kv = float(net.bus.at[r.from_bus, "vn_kv"])
            current = _number(r, "max_i_ka", np.inf)
            factor = parallel * _number(r, "df", 1) * _number(r, "max_loading_percent", 100) / 100
            rating = 0.0 if factor == 0 else sqrt(3) * kv * current * factor
            add_branch(f"line_{i}", r.from_bus, r.to_bus, kv**2 * parallel / x, rating)

        for i, r in _active(net, "trafo"):
            if r.hv_bus not in self.pos or r.lv_bus not in self.pos:
                continue
            if abs(_number(r, "shift_degree", 0)) > EPS or _number(r, "tap_pos", 0) != _number(r, "tap_neutral", 0):
                raise ValueError(f"Transformer {i} requires a tap or phase-shift DC model")
            for side in ("hv", "lv"):
                if not np.isclose(r[f"vn_{side}_kv"], net.bus.at[r[f"{side}_bus"], "vn_kv"]):
                    raise ValueError(f"Transformer {i} has an off-nominal voltage ratio")
            x2 = float(r.vk_percent)**2 - _number(r, "vkr_percent", 0)**2
            capacity = float(r.sn_mva) * _number(r, "parallel", 1)
            if x2 <= 0 or capacity <= 0:
                raise ValueError(f"Invalid series reactance or capacity on transformer {i}")
            rating = capacity * _number(r, "df", 1) * _number(r, "max_loading_percent", 100) / 100
            add_branch(f"trafo_{i}", r.hv_bus, r.lv_bus, 100 * capacity / sqrt(x2), rating)

        # theta = X @ injections, with theta_ref = 0. Flows are positive from f to t.
        n = len(buses)
        B = np.zeros((n, n))
        for line in self.lines:
            f, t, b = self.pos[line["f"]], self.pos[line["t"]], line["b"]
            B[f, f] += b
            B[t, t] += b
            B[f, t] -= b
            B[t, f] -= b

        keep = [i for i in range(n) if i != self.pos[self.ref_bus]]
        self.X = np.zeros_like(B)
        if keep:
            block = np.ix_(keep, keep)
            try:
                self.X[block] = np.linalg.solve(B[block], np.eye(len(keep)))
            except np.linalg.LinAlgError as exc:
                raise ValueError("DC bus matrix is singular. Check islands and branch reactances.") from exc

        self.full_H, self.H = {}, {}
        for line in self.lines:
            lid = line["idx"]
            h = line["b"] * (self.X[self.pos[line["f"]]] - self.X[self.pos[line["t"]]])
            threshold = max(self.cfg.ptdf_threshold, (self.cfg.ptdf_rel_threshold or 0) * abs(h).max())
            truncated = np.where(abs(h) < threshold, 0.0, h)
            if self.cfg.ptdf_round_to:
                step = self.cfg.ptdf_round_to
                truncated = step * np.rint(truncated / step)
            self.full_H[lid], self.H[lid] = h, truncated

    def _read_costs(self, net):
        for _, r in net.poly_cost.iterrows():
            if (r.et, r.element) in self.bounds:
                self.costs[r.et][int(r.element)] = dict(pwl=None, coeffs=tuple(
                    _number(r, k, 0) for k in ("cp0_eur", "cp1_eur_per_mw", "cp2_eur_per_mw2")))

        for _, r in net.pwl_cost.iterrows():
            key = (r.et, int(r.element))
            if key not in self.bounds or r.get("power_type", "p") != "p":
                continue
            if key[1] in self.costs[r.et]:
                raise ValueError(f"Ambiguous active-power costs for {key}")
            segments = sorted(tuple(map(float, s)) for s in r.points)
            lo, hi = self.bounds[key]
            if not segments or segments[0][0] > lo or segments[-1][1] < hi:
                raise ValueError(f"PWL cost for {key} must cover its dispatch interval")
            for j, (a, b, slope) in enumerate(segments):
                if b <= a or (j and not np.isclose(a, segments[j-1][1])):
                    raise ValueError(f"PWL cost for {key} needs contiguous increasing intervals")
            if lo == hi:
                coeffs = (float(_pwl_value(segments, lo)), 0.0, 0.0)
            else:
                x = np.linspace(lo, hi, 201)
                c2, c1, c0 = np.polyfit(x, _pwl_value(segments, x), 2)
                coeffs = (c0, c1, c2)
            self.costs[r.et][key[1]] = dict(pwl=segments, coeffs=coeffs)
            self.notes.append(f"{key} uses a quadratic PWL fit for optimization and interval costs for decoding")

        base = max([100.0] + [e["coeffs"][1] for e in self.costs["gen"].values()])
        for et, i, _ in self.assets:
            if i not in self.costs[et]:
                slope = base * self.cfg.ext_fallback_mult if et == "ext_grid" else base
                self.costs[et][i] = dict(pwl=None, coeffs=(0.0, slope, 0.0))
                self.notes.append(f"{et} {i} uses fallback linear cost {slope:g}")

    def true_cost(self, et, i, p):
        entry = self.costs[et][i]
        if entry["pwl"] is not None:
            return float(_pwl_value(entry["pwl"], p))
        c0, c1, c2 = entry["coeffs"]
        return float(c0 + p * (c1 + p * c2))


# -----------------------------------------------------------------------------
# Presolve, dispatch registers and constraints
# -----------------------------------------------------------------------------

    def tighten(self):
        """Tighten continuous asset bounds, preserving the original encoded grid."""
        box = [self.bounds[et, i] for et, i, _ in self.assets]
        if not self.cfg.tighten_bounds:
            return box

        buses = [self.pos[bus] for _, _, bus in self.assets]
        loads = np.array(list(self.load.values()))
        demand, tol = loads.sum(), self.cfg.feasibility_tol_mw
        ones = np.ones(len(box))
        A, b = [ones, -ones], [demand + tol, -demand + tol]

        for line in self.lines:
            if np.isinf(line["p_max"]):
                continue
            # Use the physical flow model accepted by the dispatch decoder.
            h = (self.full_H if self.cfg.decode_with_full_ptdf else self.H)[line["idx"]]
            const = -float(h @ loads)
            limit = line["p_max"] + tol
            A.extend((h[buses], -h[buses]))
            b.extend((limit - const, limit + const))

        result = list(box)
        step = self.cfg.mw_precision
        for k, ((et, i, _), (lo, hi)) in enumerate(zip(self.assets, box)):
            weights = self.weights(hi - lo, step)
            # Off-grid endpoints can create a second lattice. Preserve its encoding intact.
            if not weights or any(abs(w / step - round(w / step)) > EPS for w in weights):
                continue
            c = np.zeros(len(box))
            c[k] = 1
            lower = linprog(c, A_ub=A, b_ub=b, bounds=box, method="highs")
            upper = linprog(-c, A_ub=A, b_ub=b, bounds=box, method="highs")
            if not (lower.success and upper.success):
                self.notes.append(f"LP tightening skipped for {et} {i}: {lower.status}/{upper.status}")
                continue

            top = round(sum(weights) / step)
            first = max(0, floor((lower.fun - lo) / step + 1e-9))
            last = min(top, ceil((-upper.fun - lo) / step - 1e-9))
            if first <= last:
                result[k] = (lo + step * first, lo + step * last)
            self.tightening[f"{et}_{i}"] = {"original": (lo, hi), "encoded_interval": result[k]}
        return result

    def weights(self, span, step):
        return encoding_weights(span, step, self.cfg.encoding, self.cfg.bounded_mu, self.cfg.snap_weights)

    def register(self, group, key, prefix, lo, hi, step):
        weights = self.weights(max(0.0, hi - lo), step)
        bits = [f"{prefix}_bit_{k}" for k in range(len(weights))]
        self.vars[group][key] = dict(min=lo, max=hi, encoded_max=lo + sum(weights),
                                     precision=step, bits=bits, weights=weights)
        for bit in bits:
            self.objective.add_variable(bit, 0.0)
        return Affine(lo, dict(zip(bits, weights)))

    def line_constraint(self, line, flow, sigma, physical_flow=None):
        lid, limit = line["idx"], line["p_max"]
        low, high = flow.bounds()
        report = self.screen[lid] = {"min_mw": low, "max_mw": high, "rating_mw": limit}
        if np.isinf(limit):
            report["reason"] = "unrated"
            return

        full_lo, full_hi = (physical_flow or flow).bounds()
        report.update(full_min_mw=full_lo, full_max_mw=full_hi)
        if self.cfg.presolve_line_screen and min(low, full_lo) >= -limit and max(high, full_hi) <= limit:
            report["reason"] = "all encoded flows within rating"
            return

        # If the truncated PTDF hides a possible overload, retain the full row for this line.
        if physical_flow is not None and ((full_hi > limit >= high) or (full_lo < -limit <= low)):
            flow, low, high, sigma = physical_flow, full_lo, full_hi, 1.0
            report["used_full_row"] = True

        smart = self.cfg.smart_slack_side if self.formulation == "dc_ptdf" else self.cfg.theta_smart_slack
        sign = -1 if smart and high > limit and low >= -limit else 1
        upper = min(2 * limit, limit + (high if sign == 1 else -low))
        upper = max(0.0, upper)
        sigma = sigma if self.cfg.scale_line_constraints and sigma > 0 else 1.0

        # slack stores (limit + sign * flow) / sigma. The residual below is always in MW.
        slack = self.register("slack_lines", lid, f"slack_{lid}", 0, upper / sigma,
                              self.cfg.mw_precision * self.cfg.slack_precision_factor)
        residual = Affine(limit).add(flow, sign).add(slack, -sigma)
        self.constraints[lid] = Constraint(lid, "line", residual, sigma)
        report.update(reason="encoded", sign=sign, sigma=sigma, slack_bits=len(slack.terms))

    def assemble(self, net):
        cfg = self.cfg
        injections = {b: Affine(-self.load[b]) for b in self.pos}
        box = self.tighten()

        for (et, i, bus), (lo, hi) in zip(self.assets, box):
            p = self.register(et, i, f"{PREFIX[et]}_{i}", lo, hi, cfg.mw_precision)
            injections[bus].add(p)
            c0, c1, c2 = self.costs[et][i]["coeffs"]
            self.objective.offset += c0
            p.add_to(self.objective, linear=c1, square=c2)

        def flow_from_row(h):
            expr = Affine()
            for bus, inj in injections.items():
                expr.add(inj, h[self.pos[bus]])
            return expr

        if self.formulation == "dc_ptdf":
            balance = Affine()
            for inj in injections.values():
                balance.add(inj)
            self.constraints["balance"] = Constraint("balance", "balance", balance)
            for line in self.lines:
                lid = line["idx"]
                h = self.H[lid]
                sigma = max((abs(h[self.pos[b]]) for et, i, b in self.assets if self.vars[et][i]["bits"]), default=1.0)
                self.line_constraint(line, flow_from_row(h), sigma, flow_from_row(self.full_H[lid]))
        else:
            angles = {}
            bounds = {b: flow_from_row(self.X[j]).bounds() for b, j in self.pos.items()}
            common = max(max(abs(lo), abs(hi)) for lo, hi in bounds.values())
            for bus in self.pos:
                # Symmetric lattice includes zero. Round outward to include both angle extremes.
                incident = [abs(l["b"]) for l in self.lines if bus in (l["f"], l["t"])]
                step = cfg.angle_precision or cfg.mw_precision / max(incident, default=1.0)
                lo, hi = bounds[bus]
                radius = max(abs(lo), abs(hi)) if cfg.tight_angle_bounds else common
                count = 0 if bus == self.ref_bus else ceil(radius / step)
                angles[bus] = self.register("bus", bus, f"theta_{bus}", -count * step, count * step, step)

            nodal = {b: Affine().add(inj) for b, inj in injections.items()}
            for line in self.lines:
                f, t, b = line["f"], line["t"], line["b"]
                flow = Affine().add(angles[f], b).add(angles[t], -b)
                nodal[f].add(flow, -1)
                nodal[t].add(flow)
                self.line_constraint(line, flow, 1.0)
            for bus, residual in nodal.items():
                name = f"balance_{bus}"
                self.constraints[name] = Constraint(name, "balance", residual)

        self.choose_penalties(net)
        bqm = self.objective.copy()
        for con in self.constraints.values():
            con.residual.add_to(bqm, square=con.penalty)
        for u, v, bias in list(bqm.iter_quadratic()):
            if bias == 0:
                bqm.remove_interaction(u, v)

        n = len(bqm.variables)
        counts = {g: sum(len(r["bits"]) for r in regs.values()) for g, regs in self.vars.items()}
        complexity = {
            "formulation": self.formulation, "encoding": cfg.encoding,
            "quantum_domain_qubo": {"total_logical_qubits": n, "bits_by_group": counts,
                                    "num_interactions": bqm.num_interactions,
                                    "density_percent": 200 * bqm.num_interactions / (n * (n-1)) if n > 1 else 0.0},
            "coefficient_statistics": {"qubo": coefficient_stats(bqm), "ising": coefficient_stats(bqm.spin)},
            "penalties": {"balance": next(c.penalty for c in self.constraints.values() if c.kind == "balance"),
                          "line": {c.name: c.penalty for c in self.constraints.values() if c.kind == "line"}},
            "screening": self.screen, "tightening": self.tightening, "notes": list(self.notes),
        }
        return FormulatedProblem(bqm, self.objective, self.constraints, self.vars, complexity, self)

    def choose_penalties(self, net):
        cfg = self.cfg
        if cfg.penalty_mode == "exact":
            weight = self.exact_weight()
        else:
            slopes = []
            for et, i, _ in self.assets:
                _, c1, c2 = self.costs[et][i]["coeffs"]
                lo, hi = self.bounds[et, i]
                slopes.extend((abs(c1 + 2*c2*lo), abs(c1 + 2*c2*hi)))
            marginal = max([1.0] + slopes)
            if cfg.penalty_mode == "dual":
                from copy import deepcopy
                import pandapower as pp
                ref = deepcopy(net)
                pp.rundcopp(ref)
                prices = np.asarray(ref.res_bus["lam_p"], dtype=float)
                if not np.all(np.isfinite(prices)):
                    raise ValueError("DC OPF returned nonfinite marginal prices")
                marginal = max(1.0, float(np.max(np.abs(prices))))
            weight = cfg.penalty_safety * marginal / cfg.mw_precision

        for con in self.constraints.values():
            explicit = cfg.penalty_balance if con.kind == "balance" else cfg.penalty_line
            con.penalty = weight if explicit is None else explicit

    def exact_weight(self):
        """Enumerate small models and separate their zero-residual assignments from the rest."""
        bits = list(self.objective.variables)
        if len(bits) > self.cfg.exact_max_bits:
            raise ValueError(f"Exact calibration needs 2^{len(bits)} states; cap is {self.cfg.exact_max_bits} bits")
        index = {b: i for i, b in enumerate(bits)}
        costs, penalties = [], []
        for start in range(0, 1 << len(bits), 2048):
            ids = np.arange(start, min(start + 2048, 1 << len(bits)), dtype=np.int64)
            x = ((ids[:, None] >> np.arange(len(bits))) & 1).astype(float)
            cost = np.full(len(x), self.objective.offset, dtype=float)
            for b, w in self.objective.linear.items():
                cost += w * x[:, index[b]]
            for (u, v), w in self.objective.quadratic.items():
                cost += w * x[:, index[u]] * x[:, index[v]]
            penalty = np.zeros(len(x))
            for con in self.constraints.values():
                r = np.full(len(x), con.residual.constant, dtype=float)
                for b, w in con.residual.terms.items():
                    r += w * x[:, index[b]]
                penalty += r*r
            costs.append(cost)
            penalties.append(penalty)

        cost, p = np.concatenate(costs), np.concatenate(penalties)
        zero = p <= 1e-18
        if not zero.any():
            raise ValueError("No zero-residual encoded state at this precision. Inspect slack and angle discretization.")
        if zero.all():
            return 1.0

        # Compare every violating state with one particular feasible incumbent.
        members = np.flatnonzero(zero)
        best = members[np.argmin(cost[members])]
        advantage = cost[best] - cost[~zero]
        gap = p[~zero] - p[best]
        bound = max(0.0, float(np.max(advantage / gap)))
        return self.cfg.penalty_safety * bound + 1e-8 * max(1.0, bound)


# -----------------------------------------------------------------------------
# Decode the original bit assignment and, optionally, a slack-adjusted dispatch
# -----------------------------------------------------------------------------

    def decode(self, sample, tolerance_mw=None, rebalance_slack=None):
        tol = self.cfg.feasibility_tol_mw if tolerance_mw is None else float(tolerance_mw)
        if not np.isfinite(tol) or tol < 0:
            raise ValueError("Invalid feasibility tolerance")
        if any(v not in (0, 1) for v in sample.values()):
            raise ValueError("Decode expects BINARY samples")

        def read(reg):
            return reg["min"] + sum(w * sample[b] for b, w in zip(reg["bits"], reg["weights"]))

        raw = {et: {i: read(reg) for i, reg in self.vars[et].items()} for et in ASSETS}
        H = self.full_H if self.cfg.decode_with_full_ptdf else self.H

        def assess(dispatch):
            inj = -np.array(list(self.load.values()), dtype=float)
            bounds_ok, cost = True, 0.0
            for et, i, bus in self.assets:
                p = dispatch[et][i]
                lo, hi = self.bounds[et, i]
                bounds_ok &= lo - EPS <= p <= hi + EPS
                inj[self.pos[bus]] += p
                cost += self.true_cost(et, i, p)
            flows = {lid: float(h @ inj) for lid, h in H.items()}
            overload = max([0.0] + [abs(flows[l["idx"]]) - l["p_max"] for l in self.lines])
            imbalance = float(inj.sum())
            theta = self.X @ inj
            return dict(cost=float(cost), imbalance_mw=imbalance, max_line_violation_mw=overload,
                        bounds_ok=bool(bounds_ok), feasible=bool(bounds_ok and abs(imbalance) <= tol and overload <= tol),
                        flows=flows, angles={b: float(theta[i]) for b, i in self.pos.items()})

        original = assess(raw)
        reported = {et: dict(values) for et, values in raw.items()}
        repair = self.cfg.rebalance_slack if rebalance_slack is None else rebalance_slack
        if repair:
            reported["ext_grid"][self.ref] -= original["imbalance_mw"]
        final = assess(reported) if repair else original

        complete = all(b in sample for b in self.objective.variables)
        residuals = {k: c.residual.value(sample) for k, c in self.constraints.items()} if complete else None
        encoded_ok = None if residuals is None else all(abs(r) <= tol for r in residuals.values())
        return dict(raw_dispatch=raw, dispatch=reported, raw=original, reported=final,
                    encoded_state_feasible=encoded_ok, residuals_mw=residuals)


# -----------------------------------------------------------------------------
# Public interface and compatibility with the existing solvers
# -----------------------------------------------------------------------------

class QuboFormulator:
    _DISPATCH_TYPES = ASSETS
    FORMULATIONS = ("dc_ptdf", "dc_theta")
    ENCODINGS = ("radix", "unary", "bounded")

    def __init__(self, formulation="dc_ptdf", mw_precision=10.0, **options):
        # Older callers used None to request a feasibility tolerance of one MW step.
        if "feasibility_tol_mw" in options and options["feasibility_tol_mw"] is None:
            options["feasibility_tol_mw"] = mw_precision
        cfg = FormulationConfig(formulation=formulation, mw_precision=mw_precision, **options)
        self.config = cfg
        for name in cfg.__dataclass_fields__:
            setattr(self, name, getattr(cfg, name))
        self.formulation = "dc_ptdf" if formulation == "dc" else formulation
        self._last = None

    def formulate(self, net):
        model = _DCModel(net, self.config)
        result = model.assemble(net)

        # Publish the legacy view only after successful formulation.
        self._last = result
        self.var_registry, self._lines, self._load_mw = model.vars, model.lines, model.load
        self._bus_pos, self._H_full, self._H, self._X = model.pos, model.full_H, model.H, model.X
        self._ref_ext, self._ref_bus, self._costs = model.ref, model.ref_bus, model.costs
        self.lambda_balance = result.complexity["penalties"]["balance"]
        self.lambda_line = result.complexity["penalties"]["line"]
        return result

    def _formulate_qubo(self, net):
        problem = self.formulate(net)
        return problem.bqm, problem.complexity

    def view_problem_definition(self, net):
        problem = self.formulate(net)
        print(f"{self.formulation}, {self.encoding}, {len(problem.bqm.variables)} bits, "
              f"{problem.bqm.num_interactions} interactions, {len(problem.constraints)} encoded equalities")
        return problem.bqm, problem.complexity

    @staticmethod
    def _variable_symbol(group, idx):
        prefix = {"gen": "P_gen", "sgen": "P_sgen", "ext_grid": "P_ext", "bus": "theta_"}
        return f"{prefix[group]}{idx}"

    def _dispatch_assets(self, net):
        for et, i, bus in self._last._model.assets:
            yield et, i, self.var_registry[et][i], bus

    def _cost_coeffs(self, et, idx):
        return self._costs[et][idx]["coeffs"]

    def _true_cost(self, et, idx, p):
        return self._last._model.true_cost(et, idx, p)

    def _decode_solution(self, sample, net):
        # The discrete comparator can supply dispatch bits alone.
        if self._last is None:
            raise ValueError("Formulate a network before decoding")
        decoded = self._last._model.decode(sample, self.feasibility_tol_mw, self.rebalance_slack)
        raw, final = decoded["raw"], decoded["reported"]
        dispatch = {et: {i: {"p_mw": float(p)} for i, p in dd.items()} for et, dd in decoded["dispatch"].items()}
        feasible = dict(raw_imbalance_mw=raw["imbalance_mw"], cost_raw_dispatch_eur=raw["cost"],
                        max_line_violation_mw=final["max_line_violation_mw"], line_flows_mw=final["flows"],
                        bus_angles_rad=final["angles"], tolerance_mw=self.feasibility_tol_mw,
                        total_load_mw=sum(self._load_mw.values()),
                        total_generation_mw=sum(sum(dd.values()) for dd in decoded["dispatch"].values()),
                        raw_feasible=raw["feasible"], reported_feasible=final["feasible"],
                        encoded_state_feasible=decoded["encoded_state_feasible"],
                        is_feasible=bool(abs(raw["imbalance_mw"]) <= self.feasibility_tol_mw and final["feasible"]))
        return dispatch["gen"], dispatch["sgen"], dispatch["ext_grid"], final["cost"], feasible


# -----------------------------------------------------------------------------
# Small standalone checks
# -----------------------------------------------------------------------------

if __name__ == "__main__":
    import pandapower as pp

    for enc in ("radix", "unary", "bounded"):
        assert encoding_weights(5, 10, enc) == [5]
        assert sum(encoding_weights(155, 10, enc)) == 150
        assert np.isclose(sum(encoding_weights(155, 10, enc, snap=False)), 155)

    # Two cheap generators share one 20 MW corridor feeding a 40 MW load.
    net = pp.create_empty_network()
    load_bus = pp.create_bus(net, vn_kv=100)
    cheap_bus = pp.create_bus(net, vn_kv=100)
    ext = pp.create_ext_grid(net, load_bus, min_p_mw=0, max_p_mw=40)
    pp.create_load(net, load_bus, p_mw=40)
    pp.create_poly_cost(net, ext, "ext_grid", cp1_eur_per_mw=5)
    for _ in range(2):
        g = pp.create_gen(net, cheap_bus, p_mw=0, min_p_mw=0, max_p_mw=20, controllable=True)
        pp.create_poly_cost(net, g, "gen", cp1_eur_per_mw=1)

    line = pp.create_line_from_parameters(net, cheap_bus, load_bus, length_km=1, r_ohm_per_km=0.1,
                                          x_ohm_per_km=1, c_nf_per_km=0, max_i_ka=20 / (sqrt(3) * 100))
    fm = QuboFormulator(mw_precision=10, ptdf_threshold=0, penalty_mode="exact", scale_line_constraints=False)
    congested = fm.formulate(net)
    lid = f"line_{line}"
    assert lid in congested.constraints
    assert congested.constraints[lid].scale == 1.0
    best = dimod.ExactSolver().sample(congested.bqm).first
    decoded = congested.decode(best.sample)
    assert decoded["raw"]["feasible"] and decoded["encoded_state_feasible"]
    assert np.isclose(decoded["raw"]["cost"], 120)
    assert np.isclose(congested.energy_breakdown(best.sample)["total"], best.energy)

    # Double the number of circuits. The 40 MW corridor is now redundant.
    net.line.at[line, "parallel"] = 2
    open_case = fm.formulate(net)
    assert lid not in open_case.constraints or open_case.complexity["screening"][lid]["max_mw"] <= 40 + EPS
    assert np.isclose(open_case.complexity["screening"][lid]["rating_mw"], 40)
    best_open = dimod.ExactSolver().sample(open_case.bqm).first
    assert np.isclose(open_case.decode(best_open.sample)["raw"]["cost"], 40)
    assert np.isclose(congested.decode(best.sample)["raw"]["cost"], 120)

    print("Encoding, congested dispatch, parallel rating, energy decomposition and independent decoding passed.")