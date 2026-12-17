"""Stage 1. Generate dispatch representations and exact data without sampling.

Edit the settings at the bottom and run this file to start or resume.
A DAC setting of 0 means continuous coefficients. All DAC widths are synthetic.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import sys
from itertools import combinations
from pathlib import Path

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "solvers.range_embedding"

import dimod
import numpy as np

from solvers.simulated_quantum_annealing import EmbeddedProblem, Hardware, ProgrammingConfig, Schedule, SAFreezeout
from solvers.simulated_quantum_annealing.s1_hardware import Programmer
from solvers.simulated_quantum_annealing.s2_embedding import (
    build_embedding, find_embeddings, select_best,
)
from .r1_model import PhysicalModel, reconstruct
from .r2_objectives import (
    chain_cut_ratios, coefficient_quantiles, evaluate, landscape_metrics, resolution_metrics,
    problem_peak, physical_peak, hardware_scale, logical_vectors, normalized_error, shape_loss,
)
from .r5_evaluation import Spectrum, benchmark, candidates


# 1. Experiment settings

ROOT = Path(__file__).resolve().parent / "out" / "dispatch12"


def profile_name(profile):
    """Keep existing main databases usable under the long preset."""
    if profile not in ("quick", "long", "main"):
        raise ValueError("Choose the quick or long profile")
    return "main" if profile == "long" else profile


def suite_folder(profile, output_dir):
    return Path(output_dir) if output_dir else ROOT / "sensitivity" / profile_name(profile)


def experiments(profile, output_dir, *, legacy=False):
    """Use a separate database per logical problem and penalty."""
    folder = suite_folder(profile, output_dir)
    if legacy:
        folder = Path(output_dir) if output_dir else ROOT / profile_name(profile)
    if (folder / "benchmark.sqlite").is_file():
        return [folder]
    manifest = folder / "cases.json"
    if not manifest.exists():
        raise FileNotFoundError(f"Run stage 1 first. No experiment manifest in {folder}")
    return [folder / name for name in json.loads(manifest.read_text())]


def programming(hw, bits):
    # Nominal width divided by 2**bits. Programmer clips the zero-centered grid.
    def step(limits):
        return (limits[1] - limits[0]) / (2 ** bits) if bits else None

    return ProgrammingConfig(dac_step_h=step(hw.h_range), dac_step_j=step(hw.j_range))


# 2. A one-bus economic dispatch problem. Costs are used for evaluation only
# after construction of the common logical BQM.

def dispatch(cfg):
    import pandapower as pp

    net = pp.create_empty_network()
    bus = pp.create_bus(net, vn_kv=110.)
    pp.create_load(net, bus, p_mw=cfg["demand"])
    for capacity, price in cfg["generators"]:
        gen = pp.create_gen(net, bus, p_mw=0., min_p_mw=0., max_p_mw=capacity, controllable=True)
        pp.create_poly_cost(net, gen, "gen", cp1_eur_per_mw=price)

    bits = cfg["bits_per_gen"]
    demand = float(net.load.p_mw.sum())
    costs = net.poly_cost.set_index("element").loc[net.gen.index]
    prices = costs.cp1_eur_per_mw.to_numpy(float)
    weights = net.gen.max_p_mw.to_numpy(float)[:, None] * (2. ** np.arange(bits)) / (2**bits - 1)
    powers = [sum(float(w) * dimod.Binary(i * bits + j) for j, w in enumerate(row))
              for i, row in enumerate(weights)]
    objective = sum(float(price) * p for price, p in zip(prices, powers))
    assert objective.num_interactions == 0, "Only the balance penalty should introduce couplings"
    imbalance = sum(powers) - demand
    # Apply the same exact threshold and safety margin as _DCModel.exact_weight
    # to this single balance residual and the custom generator-specific grids.
    ref = Spectrum(objective + (imbalance * imbalance), atol=1e-7)

    # Independently decode all states in the spectrum's exact variable order.
    order = [ref.labels.index(i) for i in range(weights.size)]
    binary = (ref.states[:, order] + 1) // 2
    mw = (binary.reshape(len(binary), *weights.shape) * weights).sum(axis=2)
    cost = mw @ prices
    error = np.abs(mw.sum(axis=1) - demand)
    feasible = error < 1e-8
    if not feasible.any() or feasible.all():
        raise ValueError("Calibration needs both feasible and infeasible dispatches")

    def threshold(values):
        advantage = values[feasible].min() - values[~feasible]
        return max(0., float(np.max(advantage / error[~feasible]**2)))

    cfg["critical"] = critical = threshold(cost)
    target = int(np.where(feasible, cost, np.inf).argmin())
    rival = int(np.where(feasible & (cost > cost[target] + ref.atol), cost, np.inf).argmin())
    if cfg.get("switch"):
        # Both cases use the larger exact threshold, so only G1's price changes.
        other = prices.copy()
        other[0] = cfg["other_price"]
        alternative = mw @ other
        critical = max(critical, threshold(alternative))
        rival = int(np.where(feasible, alternative, np.inf).argmin())
        if cost[rival] <= cost[target] + ref.atol or alternative[target] <= alternative[rival] + ref.atol:
            raise ValueError("The two prices must reverse the preferred feasible dispatch")
    if cfg["safety"] is not None:
        cfg["penalty"] = cfg["safety"] * critical + 1e-8 * max(1., critical)
    calibrated = Spectrum(objective + cfg["penalty"] * (imbalance * imbalance), atol=ref.atol)
    if calibrated.labels != ref.labels:
        raise ValueError("Calibration changed the state ordering")
    ref = calibrated
    total = cost + cfg["penalty"] * error**2
    np.testing.assert_allclose(ref.energy - ref.minimum, total - total.min(), rtol=0, atol=1e-7)
    if feasible.sum() < 2 or not feasible[ref.ground].all() or np.ptp(cost[feasible]) == 0:
        raise ValueError("Dispatch needs distinct feasible costs and a feasible optimum")
    assert ref.ground[target] and feasible[rival] and not ref.ground[rival]
    return ref, dict(labels=ref.labels, mw=mw, cost=cost, error=error, feasible=feasible,
                     target=target, rival=rival)


def economics(data, energy, atol):
    mask = data["feasible"]
    costs, values = data["cost"][mask], energy[mask]
    optimum = values[costs <= costs.min() + atol].min()
    i, j = np.triu_indices(len(costs), 1)
    distinct = np.abs(costs[i] - costs[j]) > atol
    gap = ((values[i] - values[j]) * np.sign(costs[i] - costs[j]))[distinct]
    return dict(feasible_correlation=float(np.corrcoef(costs, values)[0, 1])
                if np.ptp(values) > atol else None,
                feasible_ties=float(np.mean(np.abs(gap) <= atol)),
                feasible_reversals=float(np.mean(gap < -atol)),
                better_infeasible=int(np.sum(energy[~mask] < optimum - atol)),
                feasible_ground_pct=float(100 * mask[energy <= energy.min() + atol].mean()))


# 3. Persistence. Each representation is stored once, even if many allocation
# rules, strengths and placements coincide. Recipes preserve the matched groups.

def encode(value):
    def clean(x):
        if isinstance(x, np.ndarray):
            return clean(x.tolist())
        if isinstance(x, np.generic):
            return clean(x.item())
        if isinstance(x, float) and not np.isfinite(x):
            return None
        if isinstance(x, dict):
            return {str(k): clean(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [clean(v) for v in x]
        return x
    return json.dumps(clean(value), separators=(",", ":"), allow_nan=False)


def database(profile, output_dir=None, *, create=False):
    folder = ROOT / profile_name(profile) if output_dir is None else Path(output_dir)
    path = folder / "benchmark.sqlite"
    if not create and not path.is_file():
        raise FileNotFoundError(f"Run demonstration_v1 first: {path}")
    folder.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path)
    if create:
        db.executescript("""
            CREATE TABLE IF NOT EXISTS meta (name TEXT PRIMARY KEY, value TEXT);
            CREATE TABLE IF NOT EXISTS topology (name TEXT PRIMARY KEY, embedding TEXT, stats TEXT);
            CREATE TABLE IF NOT EXISTS candidate (id TEXT PRIMARY KEY, topology TEXT, bqm TEXT, stats TEXT);
            CREATE TABLE IF NOT EXISTS recipe (recipe TEXT PRIMARY KEY, id TEXT);
            CREATE TABLE IF NOT EXISTS program (id TEXT, bits INTEGER, stats TEXT, PRIMARY KEY(id,bits));
            CREATE INDEX IF NOT EXISTS program_bits ON program(bits);
            CREATE TABLE IF NOT EXISTS sample (id TEXT, bits INTEGER, sigma REAL, seed INTEGER,
                stats TEXT, PRIMARY KEY(id,bits,sigma,seed));
            CREATE TABLE IF NOT EXISTS thermal (id TEXT, bits INTEGER, temperature REAL, seed INTEGER,
                stats TEXT, PRIMARY KEY(id,bits,temperature,seed));
            CREATE TABLE IF NOT EXISTS placement (cohort TEXT, id TEXT, topology TEXT,
                bqm TEXT, stats TEXT, PRIMARY KEY(cohort,id));
            CREATE TABLE IF NOT EXISTS placement_sample (cohort TEXT, id TEXT, seed INTEGER,
                stats TEXT, PRIMARY KEY(cohort,id,seed));
        """)
    return db


def progress(message):
    """Refresh one terminal line without filling redirected logs."""
    if sys.stdout.isatty():
        print(f"\r{message:<64}", end="", flush=True)


def get(db, key):
    row = db.execute("SELECT value FROM meta WHERE name=?", (key,)).fetchone()
    return json.loads(row[0]) if row else None


def save(db, key, value):
    db.execute("INSERT OR REPLACE INTO meta VALUES (?,?)", (key, encode(value)))


def pack(bqm):
    return encode(dict(h=sorted(bqm.linear.items()), offset=bqm.offset,
                       J=sorted((min(q, r), max(q, r), j) for q, r, j in bqm.iter_quadratic())))


def unpack(text, labels=None):
    p = json.loads(text)
    fields = dict(p["h"])
    bqm = dimod.BinaryQuadraticModel.empty(dimod.SPIN)
    order = fields if labels is None else labels
    for q in order:
        bqm.add_variable(q, fields[q])
    for q, r, j in p["J"]:
        bqm.add_quadratic(q, r, j)
    bqm.offset = p["offset"]
    return bqm


def topology_stats(model):
    lengths = [len(c) for c in model.embedding.values()]
    mult = [len(edges) for edges in model.couplers.values()]
    weights = [abs(model.logical.get_quadratic(*e)) for e in model.couplers]
    bonds = sum(map(len, model.chain_edges.values()))
    edge = list(model.couplers)[int(np.argmax(weights))]
    return dict(heavy_edge=list(edge), heavy_multiplicity=len(model.couplers[edge]),
                level=model.level, qubits=sum(lengths), max_length=max(lengths), mean_length=np.mean(lengths),
                std_length=np.std(lengths), cycles=bonds - sum(lengths) + len(lengths),
                multiplicity=np.mean(mult), max_multiplicity=max(mult),
                weighted=np.average(mult, weights=weights), splittable=np.mean(np.array(mult) > 1))


def build_layouts(ref, hw, cfg):
    """Keep compact controls and reassign spins on the same clique minor.

    On a complete logical graph, permuting whole chains preserves every
    required adjacency. This isolates multiplicity at fixed qubit count.
    """
    found = find_embeddings(ref.logical, hw, methods=("minorminer",),
                            seeds=range(cfg["pool"]), timeout=30, verbose=False)
    first, _ = select_best(found)
    models = {k: PhysicalModel(ref.logical, hw, v["embedding"]) for k, v in found.items()}
    stats = {k: topology_stats(m) for k, m in models.items()}
    selected = {"standard": first}
    signatures = {tuple(models[first].embedding.values())}
    chain_sets = {frozenset(models[first].embedding.values())}
    choices = sorted(models, key=lambda k: (-stats[k]["max_multiplicity"], stats[k]["level"]))
    for k in choices:
        signature = tuple(models[k].embedding.values())
        if frozenset(signature) in chain_sets or len(selected) >= cfg["layouts"]:
            continue
        selected[f"minor_{len(selected)}"] = k
        signatures.add(signature)
        chain_sets.add(frozenset(signature))

    for name, key in list(selected.items()):
        base = models[key]
        u, v = stats[key]["heavy_edge"]
        # Pin the largest interaction to a pair with each available multiplicity.
        # Break ties by the peak over ALL terms, then weighted multiplicity.
        best = {}
        for (a, b), links in base.couplers.items():
            m = len(links)
            if m == stats[key]["heavy_multiplicity"]:
                continue
            for x, y in ((a, b), (b, a)):
                perm = {i: i for i in base.embedding}
                perm[u], perm[x] = perm[x], perm[u]
                z = next(i for i in perm if perm[i] == y)
                perm[v], perm[z] = perm[z], perm[v]
                mapping = {i: base.embedding[j] for i, j in perm.items()}
                candidate = PhysicalModel(ref.logical, hw, mapping)
                info = topology_stats(candidate)
                score = (info["level"], -info["weighted"])
                if m not in best or score < best[m][0]:
                    best[m] = score, candidate, info
        for m, (_, model, info) in sorted(best.items()):
            assert info["heavy_multiplicity"] == m
            if tuple(model.embedding.values()) in signatures:
                continue
            signatures.add(tuple(model.embedding.values()))
            label = f"{key}_m{m}"
            models[label], stats[label] = model, info
            selected[f"{name}_m{m}"] = label
    return {name: (key, models[key].embedding) for name, key in selected.items()}, stats


def topologies(db, ref, hw, cfg, shared):
    if not get(db, "pool"):
        if not shared:
            shared["layouts"], shared["stats"] = build_layouts(ref, hw, cfg)
        stats = shared["stats"]
        for name, (key, mapping) in shared["layouts"].items():
            model = PhysicalModel(ref.logical, hw, mapping)
            db.execute("INSERT INTO topology VALUES (?,?,?)",
                       (name, encode(mapping), encode(dict(source=key, **topology_stats(model)))))
        save(db, "pool", stats)
        db.commit()

    for name, mapping in db.execute("SELECT name,embedding FROM topology ORDER BY name").fetchall():
        yield name, PhysicalModel(ref.logical, hw, {int(v): c for v, c in json.loads(mapping).items()})


# 4. Baselines, allocation grid and exact comparisons

def grid(name, model, cfg):
    standard = build_embedding(model.logical, model.hardware, model.embedding)
    utc = standard.strengths.uniform
    yield dict(topology=name, fields="ocean", couplers="ocean", placement="base",
               multiplier=1., split=None, shuffle=None), standard

    strengths = [utc * f for f in cfg["multipliers"]]
    pool = candidates(model, topology=name, strengths=strengths, draws=cfg["draws"],
                      shuffles=cfg["shuffles"], seed=cfg["seed"], deduplicate=False,
                      modes=("fields", "couplers", "joint"))
    for item in pool:
        yield dict(topology=name, fields=item.fields, couplers=item.couplers,
                   multiplier=cfg["multipliers"][item.strength_index], placement=item.placement,
                   split=item.allocation_seed, shuffle=item.shuffle_seed), item.problem


def measure(problem, cycle, ref, data, beta):
    physical = reconstruct(problem, cycle)
    original = reconstruct(problem, cycle, original_units=True)
    energy = original.energies((ref.states, ref.labels))
    exact = ref.compare(original)
    top5 = ref.compare(original, fraction=.05)
    exact.update(top5_recall=top5["top_recall"], top5_precision=top5["top_precision"])
    # Ground-set agreement handles ties. A correlation of two single optima
    # would be undefined. Hamming distance compares decisions directly.
    targets = ref.states[ref.ground]
    winners = ref.states[energy <= energy.min() + ref.atol]
    distances = np.array([np.count_nonzero(targets != row, axis=1).min() for row in winners])
    exact.update(nearest_flips=int(distances.min()), mean_flips=float(distances.mean()),
                 optimum_gap=float(energy[ref.ground].min() - energy.min()))
    # Signed energy differences are evaluation diagnostics. They use the exact solution.
    target, rival = data["target"], data["rival"]
    gap = energy[rival] - energy[target]
    margin = energy[~ref.ground].min() - energy[ref.ground].min()
    exact.update(pair_gap=gap, margin=margin, beta_gap=beta * cycle.factor * gap,
                 beta_margin=beta * cycle.factor * margin)
    return dict(physical_id=programmed_id(cycle.corrected), landscape=landscape_metrics(problem, cycle),
                resolution=resolution_metrics(problem, cycle), exact=exact,
                economy=economics(data, energy, ref.atol), equilibrium=ref.boltzmann(physical, beta),
                corrected=pack(physical), corrections=cycle.correction)


def timings(hw, pool):
    """Measure full evaluation paths, including programming when required."""
    programmer = Programmer(hw, programming(hw, 5))

    def vectors(p):
        effective = reconstruct(p, programmer.program(p.ideal), original_units=True)
        return logical_vectors(p.logical, effective)

    functions = dict(problem_peak=lambda p: problem_peak(p, hw),
                     physical_peak=lambda p: physical_peak(p, hw),
                     scale=lambda p: hardware_scale(p, hw),
                     cut=lambda p: max(chain_cut_ratios(p).values()),
                     normalized_error=lambda p: normalized_error(*vectors(p)),
                     shape_loss=lambda p: shape_loss(*vectors(p)))
    return {name: benchmark(fn, pool) for name, fn in functions.items()}


# 5. Controls for rounding and chain stability

def scale_sweep(problem, programmer, ref, data, fractions):
    """Keep the physical allocation fixed and vary only the fraction of allowed scale."""
    cycle = programmer.program(problem.ideal)
    ar = cycle.scaled
    indices = programmer.group_indices(ar)
    # Follow the same competitor even when the programmed minimum changes.
    full = reconstruct(problem, cycle, original_units=True).energies((ref.states, ref.labels))
    rival = int(np.where(ref.ground, np.inf, full).argmin())
    target = data["target"]
    rows = []
    for f in fractions:
        scaled = ar.with_values(h=f * ar.h, J=f * ar.J)
        rounded = programmer.quantise(scaled)
        corrected, _, info = programmer.correct_groups(rounded, indices)
        if f == 1:
            np.testing.assert_array_equal(corrected.h, cycle.corrected.h)
            np.testing.assert_array_equal(corrected.J, cycle.corrected.J)
        logical = problem.effective_logical(corrected)
        logical.scale(1 / (f * cycle.factor))
        theta, actual = logical_vectors(ref.logical, logical)
        exact = ref.compare(logical)
        energy = logical.energies((ref.states, ref.labels))
        economy = economics(data, energy, ref.atol)
        rows.append(dict(fraction=f, factor=f * cycle.factor, corrections=info["couplers_changed"],
                         erased=np.count_nonzero((theta != 0) & (actual == 0)),
                         error=normalized_error(theta, actual), rank=exact["best_ground_rank"],
                         precision=exact["ground_precision"], regret=exact["mean_ground_regret"],
                         reversals=economy["feasible_reversals"], rival_code=rival,
                         rival_mw=encode(data["mw"][rival]), true_gap=ref.energy[rival] - ref.energy[target],
                         programmed_gap=energy[rival] - energy[target],
                         margin=energy[~ref.ground].min() - energy[ref.ground].min()))
    return rows


def placement_signature(model, bqm):
    """Include empty sites and keep every internal bond in its original position."""
    h = [sorted(bqm.get_linear(q) for q in chain) for chain in model.embedding.values()]
    J = [sorted(bqm.get_quadratic(*e, default=0.) for e in sites) for sites in model.couplers.values()]
    bonds = [bqm.get_quadratic(*e) for edges in model.chain_edges.values() for e in edges]
    return h, J, bonds


def programmed_id(ar):
    """Identify distinct physical Hamiltonians, ignoring explicitly stored zeros."""
    fields = sorted((q, h) for q, h in zip(ar.labels, ar.h) if h)
    edges = sorted((*sorted((ar.labels[i], ar.labels[j])), jval)
                   for i, j, jval in zip(ar.rows, ar.cols, ar.J) if jval)
    return hashlib.sha256(encode([fields, edges]).encode()).hexdigest()[:24]


def placement_loads(problem, ar):
    """Score cuts after programming. RMS assumes independent, unbiased neighboring spins."""
    # For an intact neighbor its couplers share one spin. Add them before squaring.
    owner = problem.owner
    force = np.zeros((len(owner), len(problem.variables) + 1))
    force[:, -1] = ar.h
    load = np.abs(ar.h)
    bonds = []
    for q, r, j in zip(ar.rows, ar.cols, ar.J):
        if owner[q] == owner[r]:
            bonds.append((q, r, -j))
        else:
            force[q, owner[r]] += j
            force[r, owner[q]] += j
            load[q] += abs(j)
            load[r] += abs(j)

    worst = {}
    for i in np.unique(owner):
        chain = np.flatnonzero(owner == i)
        if len(chain) == 1:
            continue
        if len(chain) > 16:
            raise ValueError("Placement diagnostics enumerate cuts of chains up to length 16")
        cuts = []
        for size in range(1, len(chain)):
            for side in combinations(chain[1:], size):
                capacity = sum(w for q, r, w in bonds if (q in side) != (r in side))
                if capacity <= 0:
                    raise ValueError("A programmed chain has no ferromagnetic support across a cut")
                left, right = list(side), [q for q in chain if q not in side]
                a, b = force[left].sum(axis=0), force[right].sum(axis=0)
                cuts.append([min(load[left].sum(), load[right].sum()) / capacity,
                             min(np.linalg.norm(a), np.linalg.norm(b)) / capacity,
                             np.linalg.norm(a - b) / (2 * capacity)])
        worst[problem.variables[i]] = np.max(cuts, axis=0)
    metrics = ("absolute", "rms", "imbalance")
    values = np.asarray(list(worst.values()) or [[0., 0., 0.]])
    summary = {f"{stat}_{metric}": value for stat, reduce in (("max", np.max), ("mean", np.mean))
               for metric, value in zip(metrics, reduce(values, axis=0))}
    summary["per_chain"] = {v: dict(zip(metrics, row)) for v, row in worst.items()}
    return summary


def placement_panel(db, name, model, base, rule, bits, programmer, cfg):
    """Store distinct permutations with identical scale, piece multisets and logical landscape."""
    cohort = f"{name}_{rule}_{bits}"
    if get(db, f"panel_{cohort}"):
        return
    target = cfg["placements"]
    audit = dict(cohort=cohort, topology=name, rule=rule, bits=bits, requested=target,
                 attempts=0, changed=0, duplicates=0, accepted=0)
    expected = placement_signature(model, base.physical)
    seen = set()
    draws = np.random.SeedSequence([cfg["seed"], 1001]).generate_state(10 * target)
    for attempt, seed in enumerate([None, *map(int, draws)]):
        trial = model.shuffle(base, seed=seed) if attempt else base
        packed = pack(trial.physical)
        # Use exactly the same reconstruction and physical index order as stage 2.
        problem = EmbeddedProblem.from_physical(model.logical, unpack(packed), model.embedding, model.hardware)
        if placement_signature(model, problem.physical) != expected:
            raise ValueError("Placement changed an original split or chain bond")
        cycle = programmer.program(problem.ideal)
        ar = cycle.corrected
        pieces = placement_signature(model, ar.to_bqm())
        _, theta = logical_vectors(model.logical, problem.effective_logical(ar))
        if not attempt:
            reference = pieces, theta
            audit["scale"] = cycle.factor
        else:
            audit["attempts"] += 1
            if (cycle.factor != audit["scale"] or pieces != reference[0]
                    or not np.array_equal(theta, reference[1])):
                audit["changed"] += 1
                continue
        key = programmed_id(ar)
        if key in seen:
            audit["duplicates"] += 1
            continue
        seen.add(key)
        stats = dict(anchor=not attempt, shuffle=seed, bits=bits, rule=rule, scale=cycle.factor,
                     **placement_loads(problem, ar))
        db.execute("INSERT INTO placement VALUES (?,?,?,?,?)", (cohort, key, name, packed, encode(stats)))
        audit["accepted"] = len(seen) - 1
        if audit["accepted"] == target:
            break
    assert audit["attempts"] == audit["accepted"] + audit["changed"] + audit["duplicates"]
    save(db, f"panel_{cohort}", audit)
    db.commit()


def diagnostics(db, name, model, ref, data, programmers, cfg):
    """Match the first allocation draw of the main grid at 1× UTC."""
    split = int(np.random.SeedSequence([cfg["seed"], 0]).generate_state(1)[0])
    rows = []
    for rule in ("uniform", "level", "random"):
        base = model.allocate(fields=rule, couplers=rule, seed=split)
        # On ideal coefficients the absolute load must reproduce the r2 bound.
        cut = placement_loads(base, base.ideal)
        np.testing.assert_allclose(cut["max_absolute"], max(chain_cut_ratios(base).values()))
        for bits in cfg["panel_bits"]:
            programmer = programmers[bits]
            sweep = scale_sweep(base, programmer, ref, data, cfg["fractions"])
            rows.extend(dict(topology=name, rule=rule, bits=bits, **row) for row in sweep)
            # Uniform pieces cannot be permuted. Use one mapping per minor and
            # one reassignment with a splittable largest interaction, if available.
            if rule != "uniform" and ("_m" not in name or name == "standard_m2"):
                progress(f"Placement controls  |  {name}  |  {rule}  |  {bits} bits")
                placement_panel(db, name, model, base, rule, bits, programmer, cfg)
    save(db, f"scale_{name}", rows)


# 6. Generate or resume a case

def generate(db, cfg, shared):
    fractions = cfg["fractions"]
    if (len(set(fractions)) != len(fractions) or len(fractions) < 2
            or 1. not in fractions or not all(0 < f <= 1 for f in fractions)):
        raise ValueError("Use distinct scale fractions in (0, 1], including 1 and at least one smaller value")
    if (not cfg["panel_bits"] or not set(cfg["panel_bits"]) <= set(cfg["bits"]) - {0}
            or cfg["placements"] < 1 or cfg["safety"] <= 1 or 1. not in cfg["multipliers"]):
        raise ValueError("Check the panel widths, placement count, penalty margin and 1× UTC control")
    ref, data = dispatch(cfg)
    if get(db, "pool") and not shared:
        shared["stats"] = get(db, "pool")
        shared["layouts"] = {n: (json.loads(s)["source"], {int(k): v for k, v in json.loads(e).items()})
                             for n, e, s in db.execute("SELECT name,embedding,stats FROM topology")}
    if get(db, "config") not in (None, cfg):
        raise ValueError("Different experiment settings. Choose a fresh output_dir.")
    if get(db, "complete"):
        print("Stage 1 already complete")
        return

    restored = Spectrum(unpack(pack(ref.logical), ref.labels), atol=ref.atol)
    assert ref.labels == restored.labels
    np.testing.assert_allclose(ref.energy, restored.energy, rtol=0, atol=ref.atol)
    hw = Hardware.ideal_zephyr(m=cfg["zephyr_m"])
    beta = SAFreezeout(hw, Schedule.from_csv(), freeze_s=cfg["freeze_s"]).beta_final()
    if get(db, "logical") not in (None, pack(ref.logical)) or get(db, "beta") not in (None, beta):
        raise ValueError("Reference changed. Choose a fresh output_dir.")
    save(db, "config", cfg)
    save(db, "logical", pack(ref.logical))
    save(db, "dispatch", data)
    save(db, "beta", beta)
    db.commit()

    programmers = {b: Programmer(hw, programming(hw, b)) for b in cfg["bits"]}
    done = {row[0] for row in db.execute("SELECT id FROM candidate")}
    for name, model in topologies(db, ref, hw, cfg, shared):
        if get(db, f"finished_{name}"):
            continue
        if not get(db, f"timing_{name}"):
            pool = [model.allocate(fields="random", couplers="random", seed=i) for i in range(10)]
            save(db, f"timing_{name}", timings(hw, pool))
            db.commit()
        for i, (recipe, problem) in enumerate(grid(name, model, cfg)):
            packed = pack(problem.physical)
            # A constant BQM offset cannot change a sample or programming scale.
            identity = json.loads(packed)
            identity.pop("offset")
            key = hashlib.sha256((name + encode(identity)).encode()).hexdigest()[:24]
            db.execute("INSERT OR IGNORE INTO recipe VALUES (?,?)", (encode(recipe), key))
            if key not in done:
                if recipe["fields"] == "ocean":
                    assert unpack(packed).is_equal(problem.physical)
                ar = problem.ideal
                stats = evaluate(problem, hw, include_cuts=True)
                stats["thresholds"] = chain_cut_ratios(problem, unit_bonds=True)
                stats["quantiles"] = {k: coefficient_quantiles(v) for k, v in
                                      [("h", ar.h), ("J", ar.J[~problem.is_chain]), ("F", ar.J[problem.is_chain])]}
                stats["external_edges"] = int((~problem.is_chain).sum())
                stats["chain_edges"] = int(problem.is_chain.sum())
                db.execute("INSERT INTO candidate VALUES (?,?,?,?)", (key, name, packed, encode(stats)))
                for bits, programmer in programmers.items():
                    cycle = programmer.program(ar)
                    result = measure(problem, cycle, ref, data, beta)
                    if not bits:
                        assert result["landscape"]["normalized_error"] < 1e-10
                        gap = data["cost"][data["rival"]] - data["cost"][data["target"]]
                        np.testing.assert_allclose(result["exact"]["pair_gap"], gap, atol=ref.atol, rtol=0)
                    db.execute("INSERT INTO program VALUES (?,?,?)", (key, bits, encode(result)))
                done.add(key)
            if i % 100 == 0:
                db.commit()
                progress(f"{name}  |  {i + 1:,} recipes  |  {len(done):,} unique candidates")
        db.commit()

        diagnostics(db, name, model, ref, data, programmers, cfg)
        save(db, f"finished_{name}", True)
        db.commit()

    assert db.execute("SELECT count(*) FROM program").fetchone()[0] == len(done) * len(programmers)
    # Freeze controls by recipe before sampling. Candidate IDs differ between prices.
    first = int(np.random.SeedSequence([cfg["seed"], 0]).generate_state(1)[0])
    controls = []
    for raw, key in db.execute("SELECT recipe,id FROM recipe"):
        r = json.loads(raw)
        rule = r["fields"]
        if r["placement"] != "base" or r["multiplier"] != 1. or rule != r["couplers"]:
            continue
        if rule == "ocean" or (rule in ("level", "random") and r["split"] == first):
            controls.append(dict(topology=r["topology"], rule=rule, id=key))
    assert len(controls) == 3 * db.execute("SELECT count(*) FROM topology").fetchone()[0]
    save(db, "controls", controls)
    save(db, "temperature_mk", hw.temperature_mk)
    save(db, "complete", True)
    db.commit()
    print(f"\rStage 1 complete. {len(done):,} unique candidates.".ljust(65))


if __name__ == "__main__":
    profile = "quick"       # "quick" or "long"
    output_dir = None       # Defaults to out/dispatch12/sensitivity/<profile>
    seed = 42
    zephyr_m = 6
    freeze_s = 0.6
    bits_per_gen = 4
    safety = 1.1            # Exact penalty threshold times this factor, plus a small margin
    generators = [[150., 12.], [225., 16.], [300., 10.]]
    close_prices = [[150., 10.5], [225., 11.5], [300., 10.]]
    switch_demand = 375.
    switch_prices = [9.9, 10.1]  # G1 crosses G3's price. Both cases share a calibrated penalty.
    panel_bits = [8, 12]
    fractions = [0.8, 0.85, 0.9, 0.95, 1.]

    # All cases share the same clique layouts. The close-price case divides
    # each price premium above the cheapest generator by four.
    if profile_name(profile) == "quick":
        demands = [300., 375.]
        pool, layout_count = 20, 5
        draws, shuffles, placements = 1, 1, 100
        multipliers = [0.5, 1., 2.]
        bits = [0, 5, 8, 12]
    else:
        demands = [300., 225., 375., 450.]
        pool, layout_count = 40, 8
        draws, shuffles, placements = 3, 2, 250
        multipliers = [0.5, 0.75, 1., 1.25, 1.5, 2., 3.]
        bits = [0, 5, 6, 8, 10, 12, 14, 16]

    folder = suite_folder(profile, output_dir)
    folder.mkdir(parents=True, exist_ok=True)
    cases = {f"d{d:g}_exact{safety:g}": (d, generators) for d in demands}
    cases[f"d375_close_exact{safety:g}"] = (375., close_prices)
    switches = {}
    low, high = switch_prices
    if not low < generators[2][1] < high:
        raise ValueError("Choose switch prices on either side of G3's price")
    for role, price, other in (("low", low, high), ("high", high, low)):
        name = f"d{switch_demand:g}_switch_{role}"
        cases[name] = (switch_demand, [[generators[0][0], price], *generators[1:]])
        switches[name] = dict(switch=role, other_price=other)
    manifest = folder / "cases.json"
    if (folder / "benchmark.sqlite").exists():
        raise ValueError("Choose a new output_dir to keep the original benchmark separate")
    if manifest.exists() and json.loads(manifest.read_text()) != list(cases):
        raise ValueError("Case list changed. Choose a new output_dir")
    manifest.write_text(encode(list(cases)))
    shared = {}
    for name, (demand, units) in cases.items():
        print(f"Preparing {name}...", flush=True)
        cfg = dict(version=5, cost_model="linear", profile=profile_name(profile), seed=seed, zephyr_m=zephyr_m,
                   freeze_s=freeze_s, demand=demand, safety=safety, bits_per_gen=bits_per_gen,
                   generators=units, pool=pool, layouts=layout_count, draws=draws, shuffles=shuffles,
                   multipliers=multipliers, bits=bits, placements=placements,
                   panel_bits=panel_bits, fractions=fractions, **switches.get(name, {}))
        with database(profile, folder / name, create=True) as db:
            generate(db, cfg, shared)
