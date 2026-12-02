"""r5a4: a learned proposal policy for the annealing engine (PyTorch, REINFORCE).

THE QUESTION THIS FILE ANSWERS
  r5a3 anneals over valid embeddings. At every step it picks a spin and a kind of move (extend, shrink, transfer, swap,
  relocate) more or less at random, with fixed weights. Does a small neural network, trained on many random problems,
  pick better spins and moves than that? Everything else stays identical (same moves, same Metropolis acceptance, same
  temperature schedule, same energy), so ANY difference in the result comes from the proposal choice alone.

REINFORCEMENT LEARNING IN FIVE LINES (you said you are new to it)
  * An EPISODE is one annealing run of a fixed number of steps on one problem, started from a standard embedding.
  * At each step the POLICY looks at the current state (features of every spin) and chooses an ACTION = (spin, move kind).
  * The environment applies the move (valid or not, accepted by Metropolis or not) and returns a REWARD:
    positive when the best state found so far improves (scaled log of the energy), a small negative when the move was invalid.
  * REINFORCE: after a batch of episodes, make the actions that were followed by high total future reward more likely
    ("return" G_t = discounted sum of the rewards from step t on). To reduce noise we subtract a BASELINE (the average
    return over the batch at the same step), so only better-than-average actions are pushed up.
  * An ENTROPY bonus keeps the policy from becoming deterministic too early.

THE POLICY
  A small MLP scores every (spin, kind) pair from 16 numbers: how large the spin's ratios are relative to the current
  psi, how many of its edges are near the worst ratio, chain length, its weight, its degree, how many free neighbours it
  has, the mean coupler multiplicity, and three global numbers (qubit slack, progress through the episode, psi relative
  to the start), plus a one-hot of the move kind. The same network is applied to every pair, so it works for any problem
  size. Moves that cannot exist right now (extend without a free neighbour, shrink of a single qubit, ...) are masked out.

WHAT IS COMPARED (all with the same number of steps, paired by instance and seed)
  policy     actions sampled from the trained policy
  greedy     the policy's most probable action every time
  uniform    uniformly among the moves that currently exist (the fair "no learning" baseline)
  annealer   the r5a3 rule: 60% of the time a spin behind the worst coefficients, kinds by fixed weights, no mask
  r5a3       r5a3.anneal itself with one cooling cycle and the same number of steps (a cross-check of this file's environment)

ABOUT THE GPU
  The network is tiny and the time goes into the environment (validity checks, Python loops), so a GPU will not make this
  faster; the default device is the CPU. `device=cuda` is available for the update step. Parallel episodes (workers=N)
  are what speeds training up.

Run the checks from this folder:
  python r5a4_policy.py quick      about 5 minutes
  python r5a4_policy.py            full: training on 60 random problems, evaluation, reference problems (tens of minutes)
  options: workers=N (default cpu count - 1, at most 8), device=cuda
The learned weights go to r5a4_policy_<profile>.pt and all measurements to r5a4_results_<profile>.json.
"""
from __future__ import annotations

import json
import math
import multiprocessing as mp
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

import networkx as nx
import numpy as np

try:
    import torch
    import torch.nn as nn
except ImportError:                                   # the environment and the baselines work without torch
    torch, nn = None, None

try:
    from .r1_core import LogicalProblem, Ratios, psi_star
    from .r3_seeds import make_candidate, make_pool
    from .r4_stage1 import State, better
    from .r5a1_base import EmbeddingEnv
    from .r5a3_anneal import KINDS, AnnealParams, Mover, anneal, energy
except ImportError:
    from r1_core import LogicalProblem, Ratios, psi_star
    from r3_seeds import make_candidate, make_pool
    from r4_stage1 import State, better
    from r5a1_base import EmbeddingEnv
    from r5a3_anneal import KINDS, AnnealParams, Mover, anneal, energy

N_KINDS = len(KINDS)
N_SPIN_FEATURES, N_GLOBAL = 8, 3
N_FEATURES = N_SPIN_FEATURES + N_GLOBAL + N_KINDS        # 16


# ===================================================================================================== instances
@dataclass
class Instance:
    """One training or test case: a problem, the hardware, a valid embedding to start from and the qubit budget."""
    name: str
    problem: LogicalProblem
    graph: nx.Graph
    ratios: Ratios
    start_chains: dict
    budget: int


def random_problem(family: str, rng: np.random.Generator) -> LogicalProblem:
    if family == "dense":                                    # random dense Ising problem
        n = int(rng.integers(6, 11))
        return LogicalProblem.from_dicts({i: rng.normal() * 50 for i in range(n)},
                                         {(i, j): rng.normal() * 100 for i in range(n) for j in range(i + 1, n)})
    if family == "opf":                                      # radix-encoded dispatch: weights 2^bit times a generator unit
        n = int(rng.choice([8, 10, 12]))
        unit = {g: float(rng.choice([1, 2, 3])) for g in range(n // 4 + 1)}
        cost = {g: float(rng.uniform(10, 50)) for g in range(n // 4 + 1)}
        k = np.array([unit[i // 4] * 2 ** (i % 4) for i in range(n)])
        h = {i: k[i] * (cost[i // 4] / 2 + 45) for i in range(n)}
        return LogicalProblem.from_dicts(h, {(i, j): 225.0 * k[i] * k[j] for i in range(n) for j in range(i + 1, n)})
    n = int(rng.choice([10, 12, 14, 16, 18]))               # "sparse": 3-regular
    g = nx.random_regular_graph(3, n, seed=int(rng.integers(1 << 30)))
    return LogicalProblem.from_dicts({i: rng.normal() * 50 for i in range(n)}, {(a, b): rng.normal() * 100 for a, b in g.edges})


def make_instance(name: str, problem: LogicalProblem, graph: nx.Graph, ratios: Ratios, extra: int):
    """Start from the best standard embedding that fits q_ref + extra. None if no embedding is found."""
    pool, info = make_pool(problem, graph, n_minorminer=4)
    if not pool:
        return None
    budget = info["q_ref"] + extra
    fit = [c for c in pool if c.n_qubits <= budget] or [min(pool, key=lambda c: c.n_qubits)]
    start = min(fit, key=lambda c: (psi_star(problem, c.structure, ratios.rho), c.n_qubits))
    return Instance(name, problem, graph, ratios, start.embedding.chains, budget)


def make_instances(graph: nx.Graph, ratios: Ratios, count: int, seed: int, extras=(3, 6, 8),
                   families=("dense", "opf", "sparse")) -> list:
    rng = np.random.default_rng(seed)
    out = []
    for idx in range(count):
        fam = families[idx % len(families)]
        inst = make_instance(f"{fam}-{idx}", random_problem(fam, rng), graph, ratios, int(rng.choice(extras)))
        if inst is not None:
            out.append(inst)
    return out


# ================================================================================================== environment
class AnnealEnv:
    """One annealing episode seen as reset / observe / step. The state is always a valid embedding within the budget."""

    def __init__(self, inst: Instance, steps: int, seed: int = 0, params: AnnealParams | None = None,
                 reward_scale: float = 10.0, invalid_penalty: float = 0.02):
        self.inst, self.steps = inst, steps
        self.prm = params or AnnealParams()
        self.reward_scale, self.invalid_penalty = reward_scale, invalid_penalty
        self.rng = np.random.default_rng(seed)
        P = inst.problem
        cand = make_candidate(P, inst.graph, inst.start_chains, "given")
        self.state = State(P, inst.graph, inst.ratios, cand.structure.chains)
        self.helper = EmbeddingEnv(P, inst.graph, inst.ratios, seed=seed)        # router and spin weights for the relocate move
        self.mover = Mover(self.state, self.helper, self.rng)
        self.q_limit = max(inst.budget, self.state.n_qubits)
        self.psi0 = max(self.state.psi, 1e-12)
        self.r0 = self.psi0
        self.t, self.n_valid = 0, 0
        self.e_cur = self._energy(self.state.key(), self.state.n_qubits)
        self.best_chains, self.best_key, self.best_q = list(self.state.chains), self.state.key(), self.state.n_qubits
        self.e_best = self.e_cur

    def _energy(self, key, n_qubits) -> float:
        return energy(key, self.r0, n_qubits, self.q_limit, self.prm.p, self.prm.mu)

    def _has_pull(self, i: int) -> bool:
        st = self.state
        for w in st.chains[i]:
            for q in st.adj[w]:
                x = st.owner.get(q)
                if x is not None and x != i and len(st.chains[x]) > 1:
                    return True
        return False

    # ---- what the policy sees -----------------------------------------------------------------------------
    def observe(self):
        """Returns (features (n*5, 16) float32, mask (n*5,) bool). Row i*5 + k is spin i with move kind k."""
        st, P = self.state, self.inst.problem
        n = P.n
        psi = max(float(st.r_edge.max()) if len(st.r_edge) else 0.0, float(st.r_spin.max()), 1e-12)
        glob = [(self.q_limit - st.n_qubits) / self.q_limit, self.t / self.steps, psi / self.psi0]
        wn = self.helper.wn
        feat = np.zeros((n, N_KINDS, N_FEATURES), dtype=np.float32)
        mask = np.zeros((n, N_KINDS), dtype=bool)
        for i in range(n):
            inc = P.incident[i]
            re = st.r_edge[inc] if len(inc) else np.zeros(0)
            free = st.free_neighbours(i)
            base = [st.r_spin[i] / psi,
                    float(re.max()) / psi if len(re) else 0.0,                  # worst edge ratio at this spin
                    float(np.mean(re >= 0.9 * psi)) if len(re) else 0.0,         # share of its edges near the worst
                    st.lengths[i] / 8.0,
                    wn[i],
                    len(inc) / max(n - 1, 1),
                    min(len(free), 10) / 10.0,
                    float(np.mean(st.mult[inc])) / 4.0 if len(inc) else 0.0] + glob
            feat[i, :, :len(base)] = np.asarray(base, dtype=np.float32)
            feat[i, np.arange(N_KINDS), len(base) + np.arange(N_KINDS)] = 1.0
            mask[i] = [bool(free) and st.n_qubits < self.q_limit,                # extend
                       st.lengths[i] > 1,                                         # shrink
                       self._has_pull(i),                                         # transfer
                       n > 1,                                                     # swap
                       True]                                                      # relocate
        return feat.reshape(n * N_KINDS, N_FEATURES), mask.reshape(-1)

    def annealer_action(self, rng: np.random.Generator) -> int:
        """The r5a3 rule for choosing a spin and a kind (no mask: impossible moves just waste the step)."""
        n = self.inst.problem.n
        worst = self.state.worst_variables(self.prm.top)
        i = int(worst[int(rng.integers(len(worst)))]) if worst and rng.random() < self.prm.w_worst else int(rng.integers(n))
        probs = np.asarray(self.prm.weights, dtype=float) / sum(self.prm.weights)
        return i * N_KINDS + int(rng.choice(N_KINDS, p=probs))

    # ---- one step -----------------------------------------------------------------------------------------
    def step(self, action: int):
        """Apply action = spin * 5 + kind. Returns (reward, done)."""
        st, prm = self.state, self.prm
        i, k = divmod(int(action), N_KINDS)
        T = prm.t_hot * (prm.t_cold / prm.t_hot) ** (self.t / self.steps)
        self.t += 1

        change = self.mover.make(i, KINDS[k])
        prop = st.propose(change) if change is not None else None
        reward = 0.0
        if prop is None or prop.n_qubits > self.q_limit:
            reward = -self.invalid_penalty
        else:
            self.n_valid += 1
            e_new = self._energy(prop.key, prop.n_qubits)
            dE = (e_new - self.e_cur) / max(self.e_cur, 1e-12)
            if dE <= 0 or self.rng.random() < math.exp(-dE / T):                   # Metropolis, exactly as in r5a3
                st.commit(prop)
                self.e_cur = e_new
                if better(prop.key, prop.n_qubits, self.best_key, self.best_q):
                    self.best_chains, self.best_key, self.best_q = list(st.chains), prop.key, prop.n_qubits
                    e_best = self._energy(self.best_key, self.best_q)
                    reward = max(0.0, self.reward_scale * (math.log(self.e_best) - math.log(e_best)))      # leximin 'better' can raise the soft energy a hair: no negative reward for a new best
                    self.e_best = e_best
        return reward, self.t >= self.steps

    # ---- result -------------------------------------------------------------------------------------------
    def result(self) -> dict:
        best_psi = float(self.best_key[0])
        return {"best_psi": best_psi, "psi0": self.psi0, "ratio": best_psi / self.psi0, "best_q": int(self.best_q),
                "valid_rate": self.n_valid / max(self.t, 1)}

    def candidate(self):
        """The best embedding of the episode, validated from scratch."""
        self.state.restore(self.best_chains)
        return make_candidate(self.inst.problem, self.inst.graph, self.state.chains_dict(), "policy")


# ======================================================================================================= policy
if torch is not None:
    class Policy(nn.Module):
        """Scores every (spin, move kind) row; the same small network for every row, so any problem size works."""

        def __init__(self, n_features: int = N_FEATURES, hidden: int = 64):
            super().__init__()
            self.net = nn.Sequential(nn.Linear(n_features, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh(),
                                     nn.Linear(hidden, 1))
            with torch.no_grad():                    # start close to uniform: small output weights
                self.net[-1].weight.mul_(0.1)
                self.net[-1].bias.zero_()

        def forward(self, feats, mask):
            """feats (..., rows, F), mask (..., rows) -> logits (..., rows); impossible moves get a huge negative logit."""
            return self.net(feats).squeeze(-1).masked_fill(~mask, -1e9)

        def act(self, feats: np.ndarray, mask: np.ndarray, greedy: bool, rng: np.random.Generator) -> int:
            with torch.no_grad():
                logits = self(torch.as_tensor(feats), torch.as_tensor(mask))
            if greedy:
                return int(torch.argmax(logits))
            p = torch.softmax(logits.double(), dim=-1).numpy()
            return int(rng.choice(len(p), p=p / p.sum()))


def discounted(rewards: np.ndarray, gamma: float) -> np.ndarray:
    out = np.zeros(len(rewards), dtype=np.float32)
    run = 0.0
    for t in range(len(rewards) - 1, -1, -1):
        run = rewards[t] + gamma * run
        out[t] = run
    return out


def pg_loss(logps, entropies, returns, beta: float):
    """REINFORCE with a batch baseline. All arguments are tensors of shape (episodes, steps).
    advantage = return - (mean return over the episodes at the same step), scaled to unit spread; the entropy bonus
    (weight beta) keeps the policy exploring."""
    adv = returns - returns.mean(dim=0, keepdim=True)
    adv = adv / (adv.std() + 1e-8) if adv.numel() > 1 else adv
    return -(logps * adv.detach()).mean() - beta * entropies.mean()


# ===================================================================================== episodes and parallel runs
def run_episode(inst: Instance, mode: str, steps: int, seed: int, policy=None, record: bool = False,
                params: AnnealParams | None = None) -> dict:
    """One episode. mode: policy | greedy | uniform | annealer. With record=True the trajectory is returned for training."""
    env = AnnealEnv(inst, steps, seed, params)
    rng = np.random.default_rng(seed + 12345)
    feats, masks, acts, rews = [], [], [], []
    done = False
    while not done:
        f = m = None
        if mode == "annealer":
            a = env.annealer_action(rng)
        else:
            f, m = env.observe()
            if mode == "uniform":
                a = int(rng.choice(np.flatnonzero(m)))
            else:
                a = policy.act(f, m, greedy=(mode == "greedy"), rng=rng)
        r, done = env.step(a)
        if record:
            feats.append(f)
            masks.append(m)
            acts.append(a)
            rews.append(r)
    out = env.result()
    out["mode"] = mode
    if record:
        out.update(feats=np.stack(feats), masks=np.stack(masks), acts=np.array(acts), rews=np.array(rews, dtype=np.float32))
    return out


def _task(args) -> dict:
    """Runs in a worker process (so it must be a top-level function)."""
    inst, state, mode, steps, seed, kw, record = args
    if mode == "r5a3":
        start = make_candidate(inst.problem, inst.graph, inst.start_chains, "given")
        _, log = anneal(inst.problem, inst.graph, inst.ratios, start, inst.budget, time_limit=1e9, seed=seed,
                        params=AnnealParams(cycles=1, polish=False, **kw), steps=steps)
        return {"mode": mode, "best_psi": log.psi_end, "psi0": log.psi_start, "ratio": log.psi_end / max(log.psi_start, 1e-12),
                "best_q": log.q_end, "valid_rate": float("nan")}
    policy = None
    if state is not None:
        torch.set_num_threads(1)
        policy = Policy()
        policy.load_state_dict({k: torch.as_tensor(v) for k, v in state.items()})
    return run_episode(inst, mode, steps, seed, policy, record, AnnealParams(**kw) if kw else None)


def make_executor(workers: int):
    if workers <= 1:
        return None
    return ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn"))      # spawn: safe with torch


def run_tasks(tasks: list, ex) -> list:
    return [_task(t) for t in tasks] if ex is None else list(ex.map(_task, tasks))


def policy_state(policy) -> dict:
    return {k: v.detach().cpu().numpy() for k, v in policy.state_dict().items()}


# ======================================================================================================= training
def train(instances: list, iters: int, batch: int, steps: int, lr: float = 3e-3, gamma: float = 0.99, beta: float = 0.01,
          seed: int = 0, workers: int = 1, device: str = "cpu", every: int = 10, ex=None):
    """REINFORCE on random instances. Returns (policy, history). history: one dict per iteration."""
    dev = torch.device(device)
    policy = Policy().to(dev)
    opt = torch.optim.Adam(policy.parameters(), lr=lr)
    rng = np.random.default_rng(seed)
    history = []
    t0 = time.perf_counter()
    for it in range(iters):
        picks = rng.choice(len(instances), size=batch, replace=len(instances) < batch)
        state = policy_state(policy)
        tasks = [(instances[int(j)], state, "policy", steps, int(rng.integers(1 << 30)), {}, True) for j in picks]
        eps = run_tasks(tasks, ex)

        logps, ents, rets = [], [], []
        for e in eps:
            f = torch.as_tensor(e["feats"]).to(dev)
            m = torch.as_tensor(e["masks"]).to(dev)
            dist = torch.distributions.Categorical(logits=policy(f, m))
            logps.append(dist.log_prob(torch.as_tensor(e["acts"]).to(dev)))
            ents.append(dist.entropy())
            rets.append(torch.as_tensor(discounted(e["rews"], gamma)).to(dev))
        loss = pg_loss(torch.stack(logps), torch.stack(ents), torch.stack(rets), beta)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        opt.step()

        rec = {"iter": it, "loss": float(loss), "improvement": float(np.mean([-math.log(max(e["ratio"], 1e-12)) for e in eps])),
               "valid_rate": float(np.mean([e["valid_rate"] for e in eps])), "entropy": float(torch.stack(ents).mean()),
               "seconds": time.perf_counter() - t0}
        history.append(rec)
        if it % every == 0 or it == iters - 1:
            print(f"    iter {it:>4}  mean log improvement {rec['improvement']:.3f}  valid moves {100 * rec['valid_rate']:.0f}%  "
                  f"entropy {rec['entropy']:.2f}  loss {rec['loss']:+.3f}  ({rec['seconds']:.0f}s)")
    return policy, history


def evaluate(instances: list, modes: tuple, steps: int, seeds: int, state, ex) -> dict:
    """mode -> list of result dicts in the order (instance, seed); the same (instance, seed) pair is used for every mode."""
    out = {}
    for mode in modes:
        tasks = [(inst, state if mode in ("policy", "greedy") else None, mode, steps, 1000 * s + 7, {}, False)
                 for inst in instances for s in range(seeds)]
        out[mode] = run_tasks(tasks, ex)
    return out


def summarize(res: dict, base: str = "uniform") -> list:
    """Rows: mode, mean log improvement (higher is better), median ratio best/start psi, valid rate, win/tie/loss against `base`."""
    rows = []
    for mode, rs in res.items():
        ratio = np.array([r["ratio"] for r in rs])
        wtl = "-"
        if base in res and mode != base:
            b = np.array([r["ratio"] for r in res[base]])
            wtl = f"{int((ratio < b * (1 - 1e-9)).sum())}/{int((np.abs(ratio - b) <= 1e-9 * b).sum())}/{int((ratio > b * (1 + 1e-9)).sum())}"
        vr = [r["valid_rate"] for r in rs]
        rows.append((mode, float(np.mean(-np.log(np.maximum(ratio, 1e-12)))), float(np.median(ratio)),
                     float("nan") if any(np.isnan(vr)) else float(np.mean(vr)), wtl))
    return rows


def print_summary(res: dict, base: str = "uniform", indent: str = "  ") -> None:
    print(f"{indent}{'mode':<10}{'mean log impr.':>16}{'median ratio':>14}{'valid moves':>13}{'win/tie/loss vs ' + base:>24}")
    for mode, imp, med, valid, wtl in summarize(res, base):
        print(f"{indent}{mode:<10}{imp:>16.3f}{med:>14.3f}{'-' if np.isnan(valid) else f'{100 * valid:.0f}%':>13}{wtl:>24}")


PROFILES = {
    "quick": dict(train_n=12, test_n=9, iters=25, batch=6, steps=150, eval_seeds=2, ref_seeds=2, ref_steps=(1500,)),
    "full": dict(train_n=60, test_n=24, iters=250, batch=8, steps=300, eval_seeds=4, ref_seeds=4, ref_steps=(300, 3000)),
}


# ================================================================================================ checks
def _run_checks():
    results = []

    def section(title):
        print(f"\n=== {title} ===")

    def check(name, ok, detail=""):
        results.append(bool(ok))
        print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"   ({detail})" if detail and (not ok or len(detail) < 160) else ""))

    ratios = Ratios(rho=4.0, kappa=2.0)
    hw = nx.ladder_graph(5)                            # qubits 0..4 top row, 5..9 bottom row, rungs i - (i+5)
    prob = LogicalProblem.from_dicts({"a": 1.0, "b": 1.0}, {("a", "b"): 8.0})
    inst = Instance("ladder", prob, hw, ratios, {"a": (0,), "b": (1,)}, budget=4)

    # ------------------------------------------------------------------------------------------ features
    section("1. Features and masks (ladder case: a on qubit 0, b on qubit 1, J = 8)")
    env = AnnealEnv(inst, steps=100, seed=0)
    f, m = env.observe()
    check("shapes: (n*5, 16) and (n*5,)", f.shape == (10, N_FEATURES) and m.shape == (10,), f"{f.shape}, {m.shape}")
    check("move kinds are one-hot in the last five columns", all(f[r, N_SPIN_FEATURES + N_GLOBAL + (r % N_KINDS)] == 1.0 and f[r, -N_KINDS:].sum() == 1.0 for r in range(10)))
    mm = m.reshape(2, N_KINDS)
    check("mask: extend and swap and relocate exist, shrink and transfer do not",
          mm[0, 0] and not mm[0, 1] and not mm[0, 2] and mm[0, 3] and mm[0, 4], str(mm[0]))
    check("global features at the start: slack 0.5, progress 0, psi/psi0 = 1",
          np.allclose(f[0, N_SPIN_FEATURES:N_SPIN_FEATURES + N_GLOBAL], [0.5, 0.0, 1.0]), str(f[0, N_SPIN_FEATURES:N_SPIN_FEATURES + N_GLOBAL]))
    check("the worst edge carries the whole ratio: edge feature 1.0 for both spins", np.allclose(f[0::N_KINDS, 1], 1.0) and np.allclose(f[0::N_KINDS, 2], 1.0))

    # ------------------------------------------------------------------------------------------ environment
    section("2. Environment")
    r_u = [run_episode(inst, "uniform", 600, s) for s in (0, 1, 2)]
    check("uniform episodes reach the two-coupler layout (ratio 0.5) on the ladder", all(r["ratio"] <= 0.5 + 1e-9 for r in r_u), str([r["ratio"] for r in r_u]))
    r_a = run_episode(inst, "annealer", 600, 0)
    check("the r5a3 rule also never ends worse than the start", r_a["ratio"] <= 1.0 + 1e-9, str(r_a["ratio"]))
    e1, e2 = run_episode(inst, "uniform", 400, 5, record=True), run_episode(inst, "uniform", 400, 5, record=True)
    check("same seed gives the same episode", e1["ratio"] == e2["ratio"] and np.array_equal(e1["acts"], e2["acts"]))
    check("trajectory arrays line up: one row of features, mask, action, reward per step",
          e1["feats"].shape == (400, 10, N_FEATURES) and e1["masks"].shape == (400, 10) and len(e1["acts"]) == len(e1["rews"]) == 400)
    check("an improvement gives a positive reward; masked-in moves that fail give the small penalty", e1["rews"].max() > 0 and e1["rews"].min() >= -0.02 - 1e-9, f"{e1['rews'].min()}, {e1['rews'].max()}")
    en = AnnealEnv(inst, steps=300, seed=3)
    done = False
    while not done:
        _, mk = en.observe()
        _, done = en.step(int(np.random.default_rng(en.t).choice(np.flatnonzero(mk))))
    cand = en.candidate()
    check("the returned candidate is a valid embedding within the budget", cand.embedding.check(prob, hw) == [] and cand.n_qubits <= 4)

    if torch is None:
        print("\ntorch is not installed: the policy, the learning code and the training run are skipped")
        print(f"\n{sum(results)} of {len(results)} checks passed")
        return

    # ----------------------------------------------------------------------------------------------- policy
    section("3. Policy network")
    torch.manual_seed(0)
    pol = Policy()
    ft, mk = torch.as_tensor(f), torch.as_tensor(m)
    lg = pol(ft, mk)
    check("logits have one entry per (spin, kind) row", lg.shape == (10,))
    pr = torch.softmax(lg, dim=-1)
    check("impossible moves get probability 0", float(pr[~mk].sum().detach()) < 1e-12)
    check("initially close to uniform over the possible moves", float((pr[mk].max() / pr[mk].min()).detach()) < 1.5, f"{float((pr[mk].max() / pr[mk].min()).detach()):.3f}")
    perm = torch.randperm(10)
    check("the score of a row does not depend on its position or its neighbours", torch.allclose(pol(ft[perm], mk[perm]), lg[perm], atol=1e-6))
    pol.zero_grad()
    torch.distributions.Categorical(logits=lg).log_prob(torch.tensor(3)).backward()
    check("gradients reach the network weights", all(p.grad is not None and torch.isfinite(p.grad).all() for p in pol.parameters()))
    check("act() returns a possible move (sampled and greedy)", m[pol.act(f, m, False, np.random.default_rng(0))] and m[pol.act(f, m, True, np.random.default_rng(0))])

    # ----------------------------------------------------------------------------- the learning rule itself
    section("4. The REINFORCE update on a 3-armed bandit (arm 2 pays 1, the others 0)")
    torch.manual_seed(1)
    theta = nn.Parameter(torch.zeros(3))
    opt = torch.optim.Adam([theta], lr=0.1)
    for _ in range(150):
        dist = torch.distributions.Categorical(logits=theta.expand(64, 3))
        arm = dist.sample()
        ret = (arm == 2).float().unsqueeze(1)                            # (episodes=64, steps=1)
        loss = pg_loss(dist.log_prob(arm).unsqueeze(1), dist.entropy().unsqueeze(1), ret, beta=0.0)
        opt.zero_grad()
        loss.backward()
        opt.step()
    p2 = float(torch.softmax(theta, 0)[2])
    check("the policy learns to prefer the paying arm", p2 > 0.9, f"p(arm 2) = {p2:.3f}")
    check("discounted returns: [1, 0, 2] with gamma 0.5 -> [1.5, 1, 2]", np.allclose(discounted(np.array([1.0, 0.0, 2.0]), 0.5), [1.5, 1.0, 2.0]))

    # ---------------------------------------------------------------------------------- training and testing
    profile = "quick" if "quick" in sys.argv else "full"
    cfg = PROFILES[profile]
    workers = max(1, min(8, (os.cpu_count() or 2) - 1))
    device = "cpu"
    for a_ in sys.argv[1:]:
        if a_.startswith("workers="):
            workers = max(1, int(a_.split("=")[1]))
        if a_.startswith("device="):
            device = a_.split("=")[1]
    if device == "cuda" and not torch.cuda.is_available():
        print("cuda requested but not available: using cpu")
        device = "cpu"

    section(f"5. Training and evaluation, profile '{profile}': {cfg['train_n']} training problems, {cfg['iters']} iterations "
            f"of {cfg['batch']} episodes x {cfg['steps']} steps, {workers} worker process(es), device {device}")
    try:
        import dwave_networkx as dnx
        import minorminer  # noqa: F401
    except ImportError as exc:
        print(f"skipped: {exc}")
        print(f"\n{sum(results)} of {len(results)} checks passed")
        return

    zep = dnx.zephyr_graph(2, 3)
    t0 = time.perf_counter()
    train_inst = make_instances(zep, ratios, cfg["train_n"], seed=1)
    test_inst = make_instances(zep, ratios, cfg["test_n"], seed=2)
    print(f"  {len(train_inst)} training and {len(test_inst)} held-out problems built in {time.perf_counter() - t0:.0f}s "
          f"(families: dense, opf-like, sparse; extra qubits 3, 6 or 8; the held-out problems come from another random seed)")

    ex = make_executor(workers)
    try:
        print("  training:")
        policy, history = train(train_inst, cfg["iters"], cfg["batch"], cfg["steps"], seed=0, workers=workers, device=device,
                                every=max(cfg["iters"] // 10, 1), ex=ex)
        state = policy_state(policy)
        check("training ran and every loss is finite", all(np.isfinite(h["loss"]) for h in history))
        first = np.mean([h["improvement"] for h in history[:max(len(history) // 5, 1)]])
        last = np.mean([h["improvement"] for h in history[-max(len(history) // 5, 1):]])
        print(f"  mean log improvement of the sampled policy: first fifth of training {first:.3f}, last fifth {last:.3f}")
        check("TARGET the policy's own episodes improve during training", last > first)

        modes = ("policy", "greedy", "uniform", "annealer", "r5a3")
        print(f"\n  held-out problems, {cfg['steps']} steps, {cfg['eval_seeds']} seeds each (mean log improvement: higher is better; "
              f"ratio = best psi / start psi, lower is better)")
        held = evaluate(test_inst, modes, cfg["steps"], cfg["eval_seeds"], state, ex)
        print_summary(held)
        all_runs = [r for rs in held.values() for r in rs]
        check("every evaluated episode ends no worse than its start", all(r["ratio"] <= 1.0 + 1e-9 for r in all_runs))
        sm = {mode: imp for mode, imp, *_ in summarize(held)}
        check("TARGET the policy beats uniform choice on held-out problems", sm["policy"] > sm["uniform"], f"{sm['policy']:.3f} vs {sm['uniform']:.3f}")
        check("TARGET the policy beats the r5a3 selection rule on held-out problems", sm["policy"] > sm["annealer"], f"{sm['policy']:.3f} vs {sm['annealer']:.3f}")

        # ---- the three reference problems of the earlier files, with longer episodes than in training
        k = np.array([1, 2, 4, 8, 1, 2, 4, 3, 1, 2, 4, 8])
        opf = LogicalProblem.from_dicts({i: 675.0 * k[i] for i in range(12)},
                                        {(i, j): 225.0 * k[i] * k[j] for i in range(12) for j in range(i + 1, 12)})
        rng = np.random.default_rng(0)
        rand = LogicalProblem.from_dicts({i: rng.normal() * 50 for i in range(8)},
                                         {(i, j): rng.normal() * 100 for i in range(8) for j in range(i + 1, 8)})
        reg = nx.random_regular_graph(3, 20, seed=1)
        sparse = LogicalProblem.from_dicts({i: rng.normal() * 50 for i in range(20)},
                                           {(a, b): rng.normal() * 100 for a, b in reg.edges})
        ref_inst = []
        for name, p in (("opf-like K12", opf), ("random K8", rand), ("sparse 3-regular, 20 spins", sparse)):
            for extra in (3, 8):
                inst_ = make_instance(f"{name} +{extra}", p, zep, ratios, extra)
                if inst_ is not None:
                    ref_inst.append(inst_)

        ref_results = {}
        for steps in cfg["ref_steps"]:
            print(f"\n  reference problems, {steps} steps per episode, {cfg['ref_seeds']} seeds: median best psi per mode")
            res = evaluate(ref_inst, modes, steps, cfg["ref_seeds"], state, ex)
            ref_results[steps] = res
            print(f"  {'problem':<34}{'start psi':>10}" + "".join(f"{m:>10}" for m in modes))
            for ii, inst_ in enumerate(ref_inst):
                cells, start_psi = [], None
                for mode in modes:
                    rs = res[mode][ii * cfg["ref_seeds"]:(ii + 1) * cfg["ref_seeds"]]
                    start_psi = rs[0]["psi0"]
                    cells.append(float(np.median([r["best_psi"] for r in rs])))
                print(f"  {inst_.name:<34}{start_psi:>10.1f}" + "".join(f"{c:>10.1f}" for c in cells))
            print_summary(res)
            sm_ref = {mode: imp for mode, imp, *_ in summarize(res)}
            check(f"TARGET reference problems, {steps} steps: the policy beats uniform choice", sm_ref["policy"] > sm_ref["uniform"],
                  f"{sm_ref['policy']:.3f} vs {sm_ref['uniform']:.3f}")
    finally:
        if ex is not None:
            ex.shutdown()

    # ------------------------------------------------------------------------------------------------- output
    pt = f"r5a4_policy_{profile}.pt"
    torch.save(policy.state_dict(), pt)
    js = f"r5a4_results_{profile}.json"
    try:
        with open(js, "w") as fh:
            json.dump({"profile": profile, "config": cfg, "history": history,
                       "held_out": {m: rs for m, rs in held.items()},
                       "reference": {str(s): r for s, r in ref_results.items()}}, fh,
                      default=lambda o: o.item() if hasattr(o, "item") else str(o))
        print(f"\npolicy saved to {pt}, measurements to {js}")
    except OSError as exc:
        print(f"\ncould not write {js}: {exc}")

    print(f"\n{sum(results)} of {len(results)} checks passed")


if __name__ == "__main__":
    _run_checks()