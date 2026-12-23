"""Stage 1. Generate embedding candidates and exact outcomes without sampling.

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
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    __package__ = "solvers.range_embedding.experiments"

import dimod
import numpy as np

from solvers.simulated_quantum_annealing import EmbeddedProblem, Hardware, ProgrammingConfig, Schedule, SAFreezeout
from solvers.simulated_quantum_annealing.s1_hardware import Programmer
from solvers.simulated_quantum_annealing.s2_embedding import (
    build_embedding, find_embeddings, select_best,
)
from ..r1_model import PhysicalModel, reconstruct
from ..r2_objectives import (
    chain_cut_ratios, coefficient_quantiles, distinguishability, evaluate, hardware_scale,
    landscape_metrics, logical_vectors, move_gap_metrics, normalized_error, physical_peak, placement_loads,
    objective_values, ObjectiveValues, problem_peak, range_metrics, resolution_metrics, shape_loss,
)
from ..r5_evaluation import Spectrum, benchmark, candidates


# 1. Experiment settings

ROOT = Path(__file__).resolve().parents[1] / "out" / "dispatch12"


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
        raise FileNotFoundError(f"Run generate_embedding_candidates first: {path}")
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
    exact.update(distinguishability(energy, ref.ground, data["target"], data["rival"],
                                    scale=cycle.factor, beta=beta))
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
        loads = placement_loads(problem, ar)
        if not np.isfinite(loads["max_absolute"]):
            raise ValueError("A programmed chain has no ferromagnetic support across a cut")
        stats = dict(anchor=not attempt, shuffle=seed, bits=bits, rule=rule, scale=cycle.factor, **loads)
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
        for bits in cfg.get("scale_bits", cfg["panel_bits"]):
            programmer = programmers[bits]
            sweep = scale_sweep(base, programmer, ref, data, cfg["fractions"])
            rows.extend(dict(topology=name, rule=rule, bits=bits, **row) for row in sweep)
            # Uniform pieces cannot be permuted. Use one mapping per minor and
            # one reassignment with a splittable largest interaction, if available.
            if bits in cfg["panel_bits"] and rule != "uniform" and ("_m" not in name or name == "standard_m2"):
                progress(f"Placement controls  |  {name}  |  {rule}  |  {bits} bits")
                placement_panel(db, name, model, base, rule, bits, programmer, cfg)
    save(db, f"scale_{name}", rows)


# 6. Generate or resume a case

def generate(db, cfg, shared):
    fractions = cfg["fractions"]
    if (len(set(fractions)) != len(fractions) or len(fractions) < 2
            or 1. not in fractions or not all(0 < f <= 1 for f in fractions)):
        raise ValueError("Use distinct scale fractions in (0, 1], including 1 and at least one smaller value")
    scale_bits = set(cfg.get("scale_bits", cfg["panel_bits"]))
    if (not cfg["panel_bits"] or not set(cfg["panel_bits"]) <= scale_bits <= set(cfg["bits"]) - {0}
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


# Research Question A. Keep the original sensitivity suite and its databases independent.

STUDY = "research_a_v2"
STUDY_ROOT = ROOT.parent / STUDY
STUDY_WIDTHS = (0, 8, 12, 16)
CD_STUDY = "objective_cd_v1"
CD_ROOT = ROOT.parent / CD_STUDY
CD_WIDTHS = (8, 12, 16)
CD_CASES = ("dispatch_a", "independent_a", "frustrated_a", "dispatch_b", "independent_b", "frustrated_b")
CD_DELTA = .10
SELECTOR_METRICS = dict(scale="scale", dynamic_range="dynamic_range", exchange="exchange_rms",
                        stability="max_rms", max_absolute="max_absolute", joint="exchange_rms")
ARCHIVE = ROOT / "sensitivity" / "main"


def study_folder(profile, output_dir=None):
    if profile not in ("quick", "long"):
        raise ValueError("Choose quick or long")
    return Path(output_dir or STUDY_ROOT) / profile


def study_cases(profile, output_dir):
    root = study_folder(profile, output_dir)
    manifest = root / "cases.json"
    if not manifest.is_file():
        raise FileNotFoundError(f"Run generate_embedding_candidates first. Missing {manifest}")
    return [root / name for name in json.loads(manifest.read_text())]


def study_problem(cfg):
    """Only the evaluator uses the state table. All logical labels are integers."""
    case = cfg["case"]
    fresh = cfg.get("study") == CD_STUDY
    second = case.endswith("_b")
    if fresh and case.startswith("dispatch"):
        cfg.update(bits_per_gen=4 if second else 3, demand=415. if second else 340., safety=1.1,
                   generators=[[150., 19.], [225., 9.], [300., 14.]] if second else
                              [[140., 13.], [210., 18.], [280., 9.]])
        return dispatch(cfg)
    if case in ("dispatch9", "anchor12"):
        cfg.update(bits_per_gen=3 if case == "dispatch9" else 4,
                   demand=375. if case == "dispatch9" else 450., safety=1.1,
                   generators=[[150., 12.], [225., 16.], [300., 10.]])
        return dispatch(cfg)

    rng = np.random.default_rng(cfg["seed"])
    if fresh and case.startswith("independent"):
        n = 15 if second else 12
        weights = rng.uniform(1., 10., n).round(3)
        edges = sorted(set(combinations(range(6), 2)) | {(i, i + 1) for i in range(n - 1)}
                       | {e for e in combinations(range(n), 2) if rng.random() < (.32 if second else .18)})
    elif case == "independent13":
        # A dense core with sparse attachments. A conflict costs more than any vertex.
        weights = np.array([9., 8.95, 6., 8.9, 5., 3.1, 2., 4., 7., 3., 6., 1., 2.95])
        edges = sorted(set(combinations(range(5), 2)) | {(i, i + 1) for i in range(4, 12)}
                       | {(0, 5), (1, 7), (2, 9), (3, 11), (0, 12), (6, 10), (8, 12)})
    if case.startswith("independent"):
        penalty = float(1.1 * weights.max())
        cfg.update(weights=weights.tolist(), conflicts=[list(e) for e in edges], penalty=penalty)
        qubo = {(i, i): -float(w) for i, w in enumerate(weights)}
        qubo.update(dict.fromkeys(edges, penalty))
        ref = Spectrum(dimod.BinaryQuadraticModel.from_qubo(qubo), atol=1e-7)
        x = (ref.states[:, [ref.labels.index(i) for i in range(len(weights))]] + 1) // 2
        conflicts = sum(x[:, i] * x[:, j] for i, j in edges)
        reward = x @ weights
        total = penalty * conflicts - reward
        np.testing.assert_allclose(ref.energy - ref.minimum, total - total.min(), atol=ref.atol, rtol=0)
        assert (conflicts[ref.ground] == 0).all()
        return ref, dict(labels=ref.labels, feasible=conflicts == 0, reward=reward, conflicts=conflicts)

    if case not in ("frustrated15", "frustrated_a", "frustrated_b"):
        raise ValueError(f"Unknown study case {case}")
    # A signed ring with chords and an explicitly frustrated antiferromagnetic triangle.
    n = (16 if second else 12) if fresh else 15
    steps = ((1, 2, 3, 5, 7) if second else (1, 2, 5)) if fresh else (1, 2, 4, 7)
    h = {i: float(rng.uniform(-.3, .3)) for i in range(n)}
    edges = {tuple(sorted((i, (i + d) % n))) for i in range(n) for d in steps}
    J = {e: float(rng.choice([-1., 1.]) * 10.**rng.uniform(-1.5, .5)) for e in sorted(edges)}
    J.update({(0, 1): 1., (1, 2): 1., (0, 2): 1.})
    ref = Spectrum(dimod.BinaryQuadraticModel.from_ising(h, J), atol=1e-7)
    return ref, dict(labels=ref.labels)


def study_layouts(ref, hw, cfg):
    """Keep distinct sets of physical chains. Never permute a sparse problem as a clique."""
    if cfg["case"] == "anchor12":
        from contextlib import closing
        path = ARCHIVE / "d450_exact1.1" / "benchmark.sqlite"
        with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as source:
            if get(source, "logical") != pack(ref.logical):
                raise ValueError("The archived 450 MW Hamiltonian differs from the anchor")
            row = source.execute("SELECT embedding FROM topology WHERE name='minor_6_m2'").fetchone()
            if not row:
                raise ValueError("The archived minor_6_m2 layout is missing")
            mapping = {int(v): chain for v, chain in json.loads(row[0]).items()}
            control = next(r for r in get(source, "controls")
                           if r["topology"] == "minor_6_m2" and r["rule"] == "ocean")
            saved, = source.execute("SELECT stats FROM program WHERE id=? AND bits=16", (control["id"],)).fetchone()
            model = PhysicalModel(ref.logical, hw, mapping)
            ocean = build_embedding(model.logical, hw, model.embedding)
            cycle = Programmer(hw, programming(hw, 16)).program(ocean.ideal)
            if programmed_id(cycle.corrected) != json.loads(saved)["physical_id"]:
                raise ValueError("The 16-bit Ocean control differs from the archived 450 MW program")
            return {"minor_6_m2": mapping}

    fresh = cfg.get("study") == CD_STUDY
    start = cfg["seed"] if fresh else 0
    found = find_embeddings(ref.logical, hw, methods=("minorminer",), seeds=range(start, start + cfg["pool"]),
                            timeout=10, verbose=False)
    # The first compact layout with a chain is also the sampler diagnostic control.
    layouts, seen = {}, set()
    for name in sorted(found, key=lambda k: found[k]["stats"]["physical"]):
        mapping = found[name]["embedding"]
        signature = frozenset(tuple(sorted(c)) for c in mapping.values())
        if signature in seen or all(len(c) == 1 for c in mapping.values()):
            continue
        layouts[name] = mapping
        seen.add(signature)
        if not fresh and len(layouts) == cfg["layouts"]:
            break
    if fresh:
        if len(layouts) < cfg["layouts"]:
            raise ValueError("Too few distinct chained layouts. Increase the minorminer seed pool.")
        # Use a compact baseline, a second natural minor and a longer-chain stress case.
        names = list(layouts)
        chosen = {name: layouts[name] for name in names[:cfg["layouts"] - 1]}
        last = max((name for name in names if name not in chosen),
                   key=lambda name: max(map(len, layouts[name].values())))
        mapping = layouts[last]
        if max(map(len, mapping.values())) < 4:
            mapping = extend_chain(mapping, hw, 4)
            last += "_extended"
        chosen[last] = mapping
        return chosen
    if not layouts:
        raise ValueError("No chained layout found. Increase the minorminer seed pool.")
    if len(layouts) < cfg["layouts"]:
        print(f"Using {len(layouts)} distinct chained layouts out of {cfg['layouts']} requested")
    return layouts


def exchange_probes(logical):
    """Use the n most similar external coupling rows, including all equal-weight exchanges."""
    labels = sorted(logical.variables)
    scores = []
    for i, j in combinations(labels, 2):
        diff = [logical.get_quadratic(i, k, default=0.) - logical.get_quadratic(j, k, default=0.)
                for k in labels if k not in (i, j)]
        scores.append((float(np.linalg.norm(diff)), i, j))
    scores.sort()
    threshold = scores[len(labels) - 1][0] + 1e-10
    return [(i, j) for distance, i, j in scores if distance <= threshold]


def move_scores(logical, actual, probes, scale, beta):
    """Use coefficients only. Contexts in move_gap_metrics include infeasible states."""
    def score(before):
        return move_gap_metrics(logical, actual, before, scale=scale, beta=beta)

    flips = [score({v: 1}) for v in logical.variables]
    swaps = [score({i: 1, j: -1}) for i, j in probes]
    # Orient context-independent comparisons toward the preferred state. A nonpositive
    # lower bound means some context can tie or reverse the original strict ordering.
    margins = []
    for row in swaps:
        if row["ideal_gap_min"] > 1e-7:
            margins.append(row["beta_gap_min"])
        elif row["ideal_gap_max"] < -1e-7:
            margins.append(-row["beta_gap_max"])
    return dict(flip_rms=max(x["gap_error_rms"] for x in flips),
                flip_worst=max(x["gap_error_max"] for x in flips),
                exchange_rms=max(x["gap_error_rms"] for x in swaps),
                exchange_worst=max(x["gap_error_max"] for x in swaps),
                exchange_mean=np.mean([x["gap_error_rms"] for x in swaps]),
                strict_probes=len(margins), strict_beta_min=min(margins, default=None),
                lost_strict=sum(m <= 0 for m in margins))


def study_scores(problem, cycle, probes, beta):
    """All selection inputs come from the physical allocation and deterministic programmer."""
    actual = reconstruct(problem, cycle, original_units=True)
    cuts = placement_loads(problem, cycle.corrected)
    moves = move_scores(problem.logical, actual, probes, cycle.factor, beta)
    resolution = resolution_metrics(problem, cycle)["problem"]
    return dict(scale=cycle.factor, binding=cycle.binding, erased=resolution["erased_fraction"],
                error=landscape_metrics(problem, cycle)["normalized_error"],
                corrections=cycle.correction["couplers_changed"], **moves, **cuts)


def study_outcomes(problem, cycle, ref, data, beta):
    """Evaluation only. Neither the target nor the reference spectrum enters selection."""
    physical = reconstruct(problem, cycle)
    actual = reconstruct(problem, cycle, original_units=True)
    exact = ref.compare(actual)
    energy = actual.energies((ref.states, ref.labels))
    target = int(data["target"]) if "target" in data else int(ref.order[0])
    rival = int(data["rival"]) if "rival" in data else int(ref.order[~ref.ground[ref.order]][0])
    gaps = distinguishability(energy, ref.ground, target, rival, scale=cycle.factor, beta=beta)
    if "feasible" in data:
        exact["feasible_ground_pct"] = 100 * data["feasible"][energy <= energy.min() + ref.atol].mean()
    return dict(exact={**exact, **gaps}, equilibrium=ref.boltzmann(physical, beta))


def score_costs(model, programmer, probes, beta):
    """Time presampling scores on a small common pool including required programming."""
    hw = model.hardware
    pool = [model.allocate(fields="random", couplers="random", seed=i) for i in range(4)]

    def moves(p):
        cycle = programmer.program(p.ideal)
        actual = reconstruct(p, cycle, original_units=True)
        return move_scores(p.logical, actual, probes, cycle.factor, beta)

    paths = dict(peak=lambda p: physical_peak(p, hw), scale=lambda p: hardware_scale(p, hw),
                 landscape=lambda p: landscape_metrics(p, programmer.program(p.ideal)),
                 programmed_loads=lambda p: placement_loads(p, programmer.program(p.ideal).corrected),
                 all_move_errors=moves)
    return {name: benchmark(fn, pool, repeats=3) for name, fn in paths.items()}


def local_strengths(base):
    """Shrink chain RMS loads halfway toward their bond-weighted mean, holding total |F| fixed."""
    loads = placement_loads(base, base.ideal)["per_chain"]
    counts = {v: len(bonds) for v, bonds in base.physical_chain_strengths().items()}
    mean = sum(counts[v] * row["rms"] for v, row in loads.items()) / max(1, sum(counts.values()))
    utc = base.strengths.uniform
    strengths = {v: utc * (.5 + .5 * loads[v]["rms"] / mean) if v in loads and mean else utc
                 for v in base.variables}
    np.testing.assert_allclose(sum(counts[v] * f for v, f in strengths.items()), utc * sum(counts.values()))
    return strengths


def study_grid(model, cfg, layout_seed):
    """Rebuild both chain policies from identical field and coupler pieces."""
    draws = [("ocean", None), ("level", None), ("concentrated", None)]
    draws += [(f"random_{i:03d}", cfg["seed"] + i) for i in range(cfg["draws"])]
    for allocation, seed in draws:
        def build(strength=None):
            if allocation == "ocean":
                return build_embedding(model.logical, model.hardware, model.embedding, chain_strength=strength)
            rule = allocation if seed is None else "random"
            return model.allocate(fields=rule, couplers=rule, seed=seed, chain_strength=strength)

        base = build()
        local = build(local_strengths(base))
        ar, other = base.ideal, local.ideal
        assert ar.labels == other.labels
        np.testing.assert_array_equal(ar.h, other.h)
        np.testing.assert_array_equal(ar.rows, other.rows)
        np.testing.assert_array_equal(ar.cols, other.cols)
        np.testing.assert_array_equal(ar.J[~base.is_chain], other.J[~local.is_chain])
        yield allocation, "utc", base
        yield allocation, "local", local

    # Fresh UTC draws for validation only. Keep them out of every selector's pool.
    for i in range(cfg["cohort_size"]):
        problem = model.allocate(fields="random", couplers="random", seed=[*layout_seed, 1, i])
        yield f"cohort_{i:03d}", "utc", problem


def score_tie(value, best):
    return np.isclose(value, best, rtol=1e-12, atol=1e-15)


def choose_panel(pairs, estimates, rng):
    """Screen distinct UTC candidates once and replay each choice under both policies."""
    panel = []

    def select(selector, allocation, **details):
        for policy in ("utc", "local"):
            panel.append(dict(selector=selector, allocation=allocation, policy=policy,
                              id=pairs[allocation, policy], **details))

    select("ocean", "ocean")
    select("random", "random_000")
    # One random priority per distinct UTC model, shared across all selectors.
    unique = {}
    for a in estimates:
        unique.setdefault(pairs[a, "utc"], a)
    pool = rng.permutation(list(unique.values())).tolist()
    loads = {a: estimates[a]["max_rms"] for a in pool}
    cutoff = sorted(loads.values())[(len(pool) - 1) // 2]
    stable = [a for a in pool if loads[a] <= cutoff or score_tie(loads[a], cutoff)]
    for selector, metric in SELECTOR_METRICS.items():
        eligible = stable if selector == "joint" else pool
        best = max if selector == "scale" else min
        score = best(estimates[a][metric] for a in eligible)
        winners = [a for a in eligible if score_tie(estimates[a][metric], score)]
        select(selector, winners[0], metric=metric, best_score=score, eligible=len(eligible),
               winners=len(winners), tied_allocations=", ".join(winners))
    return panel


# C. Freeze per-width choices before any physical measurements.

def extend_chain(mapping, hw, length):
    """Grow one longest chain along unused hardware edges. PhysicalModel validates the result."""
    chains = {v: list(qs) for v, qs in mapping.items()}
    chain = max(chains.values(), key=len)
    occupied = {q for qs in chains.values() for q in qs}
    while len(chain) < length:
        free = {r for q in chain for r in hw.graph[q] if r not in occupied}
        if not free:
            raise ValueError("Cannot extend the chain on this hardware graph")
        site = max(free, key=lambda q: (len(set(hw.graph[q]) - occupied), -q))
        chain.append(site)
        occupied.add(site)
    return chains


def cd_rules(rows, ocean):
    """The same eligibility and ranking rules apply to search and held-out candidates."""
    values = [ObjectiveValues(r["error"], r["max_imbalance"], r["scale"]) for r in rows]

    def loss(delta, scale):
        return np.array([v.loss(min_scale=scale, max_imbalance=ocean["max_imbalance"] + delta)
                         for v in values])

    primary = loss(CD_DELTA, ocean["scale"])
    eligible = np.isfinite(primary)
    ranges = np.array([r["dynamic_range"] for r in rows])
    yield "Ocean", np.array([0. if r["id"] == ocean["id"] else np.inf for r in rows])
    yield "Random", np.array([np.inf if r["role"] == "ocean" else 0. for r in rows])
    yield "Range", ranges
    yield "Error", loss(np.inf, 0.)
    yield "Imbalance", np.array([v.max_imbalance for v in values])
    yield "Random eligible", np.where(eligible, 0., np.inf)
    yield "Range eligible", np.where(eligible, ranges, np.inf)
    yield "B7", loss(CD_DELTA, 0.)
    yield "B8", primary
    yield "B8 relaxed", loss(.20, ocean["scale"])


def cd_panel(rows, reference, seed):
    """A shared random order resolves ties uniformly and consistently across scopes."""
    rng = np.random.default_rng(seed)
    rng.shuffle(rows)
    bits = rows[0]["bits"]
    controls = {r["topology"]: r for r in rows if r["role"] == "ocean"}
    search = [r for r in rows if r["role"] != "cohort"]
    for r in rows:
        if r["role"] == "cohort":
            yield dict(scope="validation", selector="cohort", topology=r["topology"], bits=bits, id=r["id"])
    for name in [*controls, None]:
        scope = "within" if name else "across"
        pool = [r for r in search if not name or r["topology"] == name]
        ocean = controls[name or reference]
        for method, scores in cd_rules(pool, ocean):
            if not np.isfinite(scores).any():
                raise ValueError(f"No eligible candidate for {method} at {bits} bits")
            ties = np.flatnonzero(score_tie(scores, scores.min()))
            winner = pool[ties[0]]
            yield dict(scope=scope, selector=method, topology=winner["topology"], bits=bits, id=winner["id"],
                       reference=ocean["id"], candidates=len(pool), eligible=int(np.isfinite(scores).sum()),
                       ties=len(ties))


def cd_candidates(model, cfg, name):
    """Keep distinct UTC models. Validation uses a separate random stream."""
    seen = set()
    for cohort, count in enumerate((cfg["draws"], cfg["cohort_size"])):
        accepted = 0
        for i in range(count * 10):
            role = "cohort" if cohort else "random"
            if not cohort and i < 3:
                role = ("ocean", "level", "concentrated")[i]
            if role == "ocean":
                p = model.ocean()
            else:
                rule = "random" if cohort else role
                p = model.allocate(fields=rule, couplers=rule, seed=[cfg["seed"], *name.encode(), cohort, i])
            key = hashlib.sha256((name + programmed_id(p.ideal)).encode()).hexdigest()[:24]
            if key in seen:
                continue
            seen.add(key)
            yield key, role, pack(p.physical)
            accepted += 1
            if accepted == count:
                break
        else:
            raise ValueError(f"Insufficient distinct UTC allocations on {name}")


def cd_programs(db, bits):
    return [dict(id=k, bits=bits, topology=name, **json.loads(c), **json.loads(p))
            for k, name, c, p in db.execute("""SELECT c.id,c.topology,c.stats,p.stats
                FROM candidate c JOIN program p ON c.id=p.id WHERE p.bits=? ORDER BY c.id""", (bits,))]


def cd_sampling(profile):
    """Share the read budget between the stage 1 preview and stage 2 replay."""
    if profile == "quick":
        return dict(reads=50, sweeps=100, seeds=[701, 702])
    return dict(reads=500, sweeps=1000, seeds=list(range(801, 806)))


def prepare_cd(db, cfg, ref, hw, programmers):
    for name, raw in db.execute("SELECT name,embedding FROM topology ORDER BY name").fetchall():
        if get(db, f"ready_{name}"):
            continue
        model = PhysicalModel(ref.logical, hw, {int(v): q for v, q in json.loads(raw).items()})
        for key, role, packed in cd_candidates(model, cfg, name):
            p = EmbeddedProblem.from_physical(ref.logical, unpack(packed), model.embedding, hw)
            stats = dict(role=role, dynamic_range=range_metrics(p, hw)["range_physical_normalized"])
            db.execute("INSERT INTO candidate VALUES (?,?,?,?)", (key, name, packed, encode(stats)))
            for bits, programmer in programmers.items():
                cycle = programmer.program(p.ideal)
                values = objective_values(p, cycle)
                if not np.isfinite(values).all():
                    raise ValueError(f"Disconnected or nonfinite candidate {key} at {bits} bits")
                row = dict(physical_id=programmed_id(cycle.corrected), **values._asdict())
                db.execute("INSERT INTO program VALUES (?,?,?)", (key, bits, encode(row)))
        save(db, f"ready_{name}", True)
        db.commit()

    panel = []
    for bits in programmers:
        rows = cd_programs(db, bits)
        if len(rows) != cfg["layouts"] * (cfg["draws"] + cfg["cohort_size"]):
            raise ValueError("Incomplete C candidate pool")
        panel.extend(cd_panel(rows, get(db, "diagnostic_layout"), [cfg["seed"], bits, 91]))
    save(db, "panel", panel)
    save(db, "complete", True)
    db.commit()


def prepare_study(db, cfg):
    ref, data = study_problem(cfg)
    if get(db, "config") not in (None, cfg):
        raise ValueError("Stage 1 settings changed. Choose another output_dir.")
    if get(db, "complete"):
        print("Stage 1 already complete")
        return
    hw = Hardware.ideal_zephyr(m=cfg["zephyr_m"])
    beta = SAFreezeout(hw, Schedule.from_csv(), freeze_s=cfg["freeze_s"]).beta_final()
    fresh = cfg["study"] == CD_STUDY
    probes = [] if fresh else exchange_probes(ref.logical)
    restored = Spectrum(unpack(pack(ref.logical), ref.labels), atol=ref.atol)
    np.testing.assert_allclose(ref.energy, restored.energy, atol=ref.atol, rtol=0)
    if get(db, "logical") not in (None, pack(ref.logical)) or get(db, "beta") not in (None, beta):
        raise ValueError("Logical model or schedule changed. Choose another output_dir.")
    if not get(db, "config"):
        layouts = study_layouts(ref, hw, cfg)
        save(db, "config", cfg)
        save(db, "logical", pack(ref.logical))
        save(db, "data", data)
        save(db, "beta", beta)
        save(db, "temperature_mk", hw.temperature_mk)
        save(db, "probes", probes)
        save(db, "diagnostic_layout", next(iter(layouts)))
        for name, mapping in layouts.items():
            model = PhysicalModel(ref.logical, hw, mapping)
            db.execute("INSERT INTO topology VALUES (?,?,?)", (name, encode(mapping), encode(topology_stats(model))))
        db.commit()

    programmers = {b: Programmer(hw, programming(hw, b)) for b in cfg["bits"]}
    if fresh:
        return prepare_cd(db, cfg, ref, hw, programmers)
    layouts = db.execute("SELECT name,embedding FROM topology ORDER BY name").fetchall()
    panel = []
    for name, raw in layouts:
        if get(db, f"panel_{name}"):
            panel.extend(get(db, f"panel_{name}"))
            continue
        model = PhysicalModel(ref.logical, hw, {int(v): q for v, q in json.loads(raw).items()})
        if not get(db, "score_costs"):
            save(db, "score_costs", score_costs(model, programmers[cfg["screen_bits"]], probes, beta))
        layout_seed = [cfg["seed"], *f"{cfg['case']}/{name}".encode()]
        pairs, estimates, cache, cohort = {}, {}, {}, []
        total = 2 * (3 + cfg["draws"]) + cfg["cohort_size"]
        for allocation, policy, problem in study_grid(model, cfg, layout_seed):
            packed = pack(problem.physical)
            key = hashlib.sha256((name + programmed_id(problem.ideal)).encode()).hexdigest()[:24]
            pairs[allocation, policy] = key
            recipe = dict(topology=name, allocation=allocation, policy=policy)
            db.execute("INSERT INTO recipe VALUES (?,?)", (encode(recipe), key))
            if key not in cache:
                # Restore the same physical column order that the emulator will receive.
                replay = EmbeddedProblem.from_physical(ref.logical, unpack(packed), model.embedding, hw)
                stats = evaluate(replay, hw, include_cuts=True)
                stats["strengths"] = replay.physical_chain_strengths()
                db.execute("INSERT INTO candidate VALUES (?,?,?,?)", (key, name, packed, encode(stats)))
                for bits, programmer in programmers.items():
                    cycle = programmer.program(replay.ideal)
                    scores = study_scores(replay, cycle, probes, beta)
                    outcomes = study_outcomes(replay, cycle, ref, data, beta)
                    if not bits:
                        assert scores["error"] < 1e-10 and outcomes["exact"]["best_ground_rank"] == 1
                        assert scores["exchange_worst"] < 1e-6 and scores["flip_worst"] < 1e-6
                    if bits == cfg["screen_bits"]:
                        cache[key] = dict(dynamic_range=stats["range"]["range_physical_normalized"], **scores)
                    row = dict(physical_id=programmed_id(cycle.corrected), scores=scores, **outcomes)
                    db.execute("INSERT INTO program VALUES (?,?,?)", (key, bits, encode(row)))
            if allocation.startswith("cohort_"):
                cohort.append(dict(selector="cohort", id=key, **recipe))
            elif policy == "utc":
                estimates[allocation] = cache[key]
            progress(f"{name}  |  {len(pairs)}/{total} recipes")

        rng = np.random.default_rng([*layout_seed, 0])
        chosen = [dict(topology=name, **row) for row in choose_panel(pairs, estimates, rng)]
        chosen.extend(cohort)
        panel.extend(chosen)
        save(db, f"panel_{name}", chosen)
        # Commit a complete layout together with its frozen, outcome-blind selection.
        db.commit()

    count = db.execute("SELECT count(*) FROM candidate").fetchone()[0]
    assert db.execute("SELECT count(*) FROM program").fetchone()[0] == count * len(programmers)
    per_layout = 2 * (2 + len(SELECTOR_METRICS)) + cfg["cohort_size"]
    assert len(panel) == per_layout * len(layouts)
    save(db, "panel", panel)
    save(db, "complete", True)
    db.commit()
    print(f"\rStage 1 complete. {count:,} candidates, {len(layouts)} layouts.".ljust(68))


def new_study(profile, output_dir, cases, seed, layouts, draws, bits, screen_bits, pool, cohort_size, *, cd=False):
    allowed = set(CD_CASES) if cd else {"dispatch9", "independent13", "frustrated15", "anchor12"}
    if not cases or len(set(cases)) != len(cases) or not set(cases) <= allowed:
        raise ValueError("Check the study case names")
    if min(draws, layouts, pool, cohort_size) < 1 or len(set(bits)) != len(bits):
        raise ValueError("Check pool sizes and DAC widths")
    if cd:
        if set(bits) != set(CD_WIDTHS) or layouts < 2 or draws < 4:
            raise ValueError("C needs at least two layouts, four candidates and all three DAC widths")
        output_dir = output_dir or CD_ROOT
    elif not {*STUDY_WIDTHS, screen_bits} <= set(bits) or screen_bits <= 0 or min(bits) < 0:
        raise ValueError("Include continuous, 8, 12, 16 bits and a positive screening width")
    root = study_folder(profile, output_dir)
    root.mkdir(parents=True, exist_ok=True)
    manifest = root / "cases.json"
    if manifest.exists() and json.loads(manifest.read_text()) != cases:
        raise ValueError("Case list changed. Choose another output_dir.")
    manifest.write_text(encode(cases))
    total = 0
    for case in cases:
        cfg = dict(study=STUDY, profile=profile, case=case, seed=seed, zephyr_m=6, freeze_s=.6,
                   layouts=layouts, pool=pool, draws=draws, cohort_size=cohort_size, bits=bits, screen_bits=screen_bits)
        if cd:
            cfg.update(study=CD_STUDY, seed=seed + 100 * CD_CASES.index(case), delta=CD_DELTA, gamma=1.)
        print(f"Stage 1  |  {case}", flush=True)
        with database(profile, root / case, create=True) as db:
            prepare_study(db, cfg)
            if cd:
                count = len({(r["id"], r["bits"]) for r in get(db, "panel")})
                total += count
                print(f"Frozen {count} distinct candidate-width pairs")
    if cd:
        budget = cd_sampling(profile)
        reads = total * len(budget["seeds"]) * budget["reads"]
        print(f"C sampling plan  |  {total:,} programs, {reads:,} scheduled physical reads")


def original_experiment(profile, output_dir):
    seed = 42
    zephyr_m = 6
    freeze_s = 0.6
    bits_per_gen = 4
    safety = 1.1            # Exact penalty threshold times this factor, plus a small margin
    generators = [[150., 12.], [225., 16.], [300., 10.]]
    close_prices = [[150., 10.5], [225., 11.5], [300., 10.]]
    switch_demand = 375.
    # G1 crosses G3's price. Calibrate the penalty once per pair.
    price_pairs = {"switch": (9.9, 10.1)}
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
        price_pairs["wide"] = (5., 15.)
        scale_bits = [8, 12, 16]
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
    for pair, (low, high) in price_pairs.items():
        if not low < generators[2][1] < high:
            raise ValueError("Choose switch prices on either side of G3's price")
        for role, price, other in (("low", low, high), ("high", high, low)):
            name = f"d{switch_demand:g}_{pair}_{role}"
            cases[name] = (switch_demand, [[generators[0][0], price], *generators[1:]])
            switches[name] = dict(switch=role, other_price=other)
            if pair != "switch":
                switches[name]["switch_pair"] = pair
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
        if cfg["profile"] == "main":
            cfg["scale_bits"] = scale_bits
        with database(profile, folder / name, create=True) as db:
            generate(db, cfg, shared)


if __name__ == "__main__":
    profile = "long"              # "quick" checks every path, "long" uses fresh seeds
    output_dir = None             # Optional base folder, separate quick and long databases
    original_suite = False        # True restores the previous dispatch sensitivity experiment
    validation_cd = True          # False restores the previous Research A study

    cases = ["dispatch9", "independent13", "frustrated15"]
    reuse_450_layout = True       # Revisit the 100% intact Ocean control if the archive is available
    seed = 42
    screen_bits = 8               # Choose the panel once, then replay it at every sampled width
    bits = list(STUDY_WIDTHS)
    if profile == "quick":
        pool, layouts, draws, cohort_size = 6, 1, 4, 4
    else:
        pool, layouts, draws, cohort_size = 20, 4, 48, 10

    if original_suite:
        original_experiment(profile, output_dir)
    elif validation_cd:
        quick = profile == "quick"
        new_study(profile, output_dir, list(CD_CASES[:3] if quick else CD_CASES),
                  seed=3100 if quick else 4100, layouts=2 if quick else 3, draws=8 if quick else 100,
                  bits=list(CD_WIDTHS), screen_bits=None, pool=12 if quick else 30,
                  cohort_size=3 if quick else 10, cd=True)
    else:
        if reuse_450_layout and (ARCHIVE / "d450_exact1.1" / "benchmark.sqlite").is_file():
            cases.append("anchor12")
        new_study(profile, output_dir, cases, seed, layouts, draws, bits, screen_bits, pool, cohort_size)
