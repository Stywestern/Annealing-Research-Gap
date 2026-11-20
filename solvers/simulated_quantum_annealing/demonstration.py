"""
End-to-End Demonstration Script for Quantum Annealing DC-OPF Solver
Submodule: solvers/simulated_quantum_annealing/run_dc_opf_demo.py

Stages 0-4 are the original demo. The report_* functions recompute every number that the LaTeX report quotes (sections
I-IX) and store it in demo_data.json next to the original tables, so that nothing has to be computed by hand.
"""

import itertools
from collections import Counter

import numpy as np
import pandapower as pp
import pandas as pd
import json
import pandapower.plotting as pp_plot
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import matplotlib.patches as mpatches
import matplotlib.path as mpath
import dimod

import networkx as nx
import dwave_networkx as dnx
import matplotlib.cm as cm

from scipy.optimize import linprog
from scipy.stats import binomtest
from dwave.embedding.chain_strength import uniform_torque_compensation
from solvers.classical_ip_solver import ClassicalIPSolver

from dwave.embedding import embed_bqm, majority_vote, unembed_sampleset

from solvers.qubo_formulator import QuboFormulator
from solvers.simulated_quantum_annealing.s1_hardware import Hardware, Schedule, beta_eff, KB_OVER_H_GHZ_PER_K
from solvers.simulated_quantum_annealing.s1b_embedding import find_embeddings, select_best
from solvers.simulated_quantum_annealing.s2_mapping import (
    IsingArrays, scale_to_hardware, quantise, add_ice_noise, mapping_diagnostics
)
from solvers.simulated_quantum_annealing.s3_samplers import make_sampler
from solvers.simulated_quantum_annealing.s4_postprocess import steepest_descent, GreedyDescent
from solvers.simulated_quantum_annealing.s5_emulators import EmulatedQPU

def custom_problem():
    """5 Buses, 3 Dispatchable Assets (1 Slack, 2 Gen), 2 Loads, 7 Lines (Meshed Ring + Radial Extension)."""
    net = pp.create_empty_network(name="5-Bus Natural OPF")
    
    b0 = pp.create_bus(net, vn_kv=230, min_vm_pu=0.9, max_vm_pu=1.1, name="Bus 0")
    b1 = pp.create_bus(net, vn_kv=230, min_vm_pu=0.9, max_vm_pu=1.1, name="Bus 1")
    b2 = pp.create_bus(net, vn_kv=230, min_vm_pu=0.9, max_vm_pu=1.1, name="Bus 2")
    b3 = pp.create_bus(net, vn_kv=230, min_vm_pu=0.9, max_vm_pu=1.1, name="Bus 3")
    b4 = pp.create_bus(net, vn_kv=230, min_vm_pu=0.9, max_vm_pu=1.1, name="Bus 4")

    # Slack and Generation Setup
    ext = pp.create_ext_grid(net, bus=b0, vm_pu=1.0, min_p_mw=0.0, max_p_mw=150.0, name="Slack")
    g1 = pp.create_gen(net, bus=b1, p_mw=0, min_p_mw=0.0, max_p_mw=150.0, controllable=True, name="Gen 1")
    g2 = pp.create_gen(net, bus=b3, p_mw=0, min_p_mw=0.0, max_p_mw=100.0, controllable=True, name="Gen 2")

    # Distributed Loads placed on separate load-serving buses (Bus 2 and Bus 4)
    pp.create_load(net, bus=b2, p_mw=120.0, name="Load 1")
    pp.create_load(net, bus=b4, p_mw=70.0, name="Load 2")

    # Natural Transmission Topology (Meshed core with radial load feeds)
    line_params = {'length_km': 1.0, 'r_ohm_per_km': 1.0, 'x_ohm_per_km': 10.0, 'c_nf_per_km': 0.0}
    pp.create_line_from_parameters(net, b0, b1, max_i_ka=0.3, name="L0-1", **line_params)
    pp.create_line_from_parameters(net, b1, b2, max_i_ka=0.25, name="L1-2", **line_params)
    pp.create_line_from_parameters(net, b0, b3, max_i_ka=0.3, name="L0-3", **line_params)
    pp.create_line_from_parameters(net, b1, b3, max_i_ka=0.2, name="L1-3", **line_params)
    pp.create_line_from_parameters(net, b2, b3, max_i_ka=0.25, name="L2-3", **line_params)
    pp.create_line_from_parameters(net, b2, b4, max_i_ka=0.2, name="L2-4", **line_params)
    pp.create_line_from_parameters(net, b3, b4, max_i_ka=0.2, name="L3-4", **line_params)

    # Cost Coefficients
    pp.create_poly_cost(net, ext, 'ext_grid', cp1_eur_per_mw=45.0)
    pp.create_poly_cost(net, g1, 'gen', cp1_eur_per_mw=25.0)
    pp.create_poly_cost(net, g2, 'gen', cp1_eur_per_mw=15.0)

    return net

def plot_grid(net):
    # 1. Generate artificial coordinates automatically
    pp_plot.create_generic_coordinates(net, library="igraph")

    # 2. Extract coordinates robustly
    if hasattr(net, "bus_geodata") and len(net.bus_geodata) > 0:
        coords = list(zip(net.bus_geodata['x'].values, net.bus_geodata['y'].values))
        get_xy = lambda b_idx: (net.bus_geodata.at[b_idx, 'x'], net.bus_geodata.at[b_idx, 'y'])
    else:
        coords = [json.loads(g)["coordinates"] for g in net.bus["geo"]]
        coord_dict = {i: c for i, c in zip(net.bus.index, coords)}
        get_xy = lambda b_idx: coord_dict[b_idx]

    # 3. Determine bus colors based on your exact network assets
    ext_buses = set(net.ext_grid.bus.values) if len(net.ext_grid) > 0 else set()
    gen_buses = set(net.gen.bus.values) if len(net.gen) > 0 else set()
    load_buses = set(net.load.bus.values) if len(net.load) > 0 else set()

    bus_colors = []
    for idx in net.bus.index:
        if idx in ext_buses:
            bus_colors.append('orange')  # Slack / External Grid (Bus 0)
        elif idx in gen_buses:
            bus_colors.append('green')   # Generators (Bus 1, Bus 3)
        elif idx in load_buses:
            bus_colors.append('red')     # Loads (Bus 2, Bus 4)
        else:
            bus_colors.append('blue')

    # 4. Create base network collections (Lines and Buses only - no annotation collection)
    bc = pp_plot.create_bus_collection(net, net.bus.index, size=0.04, color=bus_colors, zorder=2)
    lc = pp_plot.create_line_collection(net, net.line.index, color='grey', linewidth=1.5, zorder=1)
    
    collections = [lc, bc]
    
    if hasattr(net, "trafo") and len(net.trafo) > 0:
        tc = pp_plot.create_trafo_collection(net, net.trafo.index, size=0.03, color='green', zorder=2)
        collections.insert(1, tc)

    # Draw collections
    main_ax = pp_plot.draw_collections(collections, figsize=(8, 6))

    # --- CLEAN MANUALLY MANAGED BUS LABELS (Avoiding artifacts) ---
    for idx, row in net.bus.iterrows():
        name_val = row['name']
        b_name = name_val if pd.notna(name_val) and str(name_val).strip() != "" else f"Bus {idx}"
        label_text = f"{b_name}\n(B{idx})"
        
        bx, by = get_xy(idx)
        main_ax.text(bx, by + 0.12, label_text, 
                     fontsize=9, fontweight='bold', color='darkblue', 
                     ha='center', va='bottom',
                     bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.8, edgecolor='none'))

    # --- DRAW LINE LABELS MANUALLY ---
    for idx, row in net.line.iterrows():
        f_bus = int(row['from_bus'])
        t_bus = int(row['to_bus'])
        line_name = row['name'] if pd.notna(row['name']) and str(row['name']).strip() != "" else f"L{f_bus}-{t_bus}"
        
        fx, fy = get_xy(f_bus)
        tx, ty = get_xy(t_bus)
        
        mx, my = (fx + tx) / 2.0, (fy + ty) / 2.0
        main_ax.text(mx, my, line_name, fontsize=8, color='dimgrey', fontweight='semibold',
                     ha='center', va='center',
                     bbox=dict(boxstyle='square,pad=0.1', facecolor='white', alpha=0.7, edgecolor='none'))

    # --- LEGEND MATCHING ASSET COLOR CODING ---
    legend_elements = [
        Line2D([0], [0], marker='o', color='w', label='Slack Bus (Ext Grid)', markerfacecolor='orange', markersize=8),
        Line2D([0], [0], marker='o', color='w', label='Generator Bus', markerfacecolor='green', markersize=8),
        Line2D([0], [0], marker='o', color='w', label='Load Bus', markerfacecolor='red', markersize=8),
        Line2D([0], [0], color='grey', lw=2, label='Transmission Line')
    ]

    main_ax.legend(handles=legend_elements, loc='lower left', frameon=True, edgecolor='black')

    plt.savefig("custom_grid_topology.png", dpi=300, bbox_inches='tight')
    plt.close()
    print("\nGrid plotted with clean asset-based coloring, accurate labels, and legend successfully.")


def export_embedding_graphs(bqm, hw, embedding):
    # Color palette grouping logical variables by asset (ext_0, gen_0, gen_1)
    sorted_vars = sorted(bqm.variables, key=str)
    cmap = plt.get_cmap("tab20").resampled(len(sorted_vars))
    var_colors = {v: cmap(i) for i, v in enumerate(sorted_vars)}

    # -------------------------------------------------------------------------
    # 0. Unembedded Raw Zephyr Topology
    # -------------------------------------------------------------------------
    G_hw = getattr(hw, "graph", None) or getattr(hw, "G", None) or dnx.zephyr_graph(HW_M, HW_T)
    fig, ax = plt.subplots(figsize=(7, 7))
    dnx.draw_zephyr(G_hw, ax=ax, node_size=80, node_color="#4a7c59", edge_color="#888888", width=0.8)
    ax.set_title(f"Unembedded Zephyr Topology Z({HW_M},{HW_T}) ({G_hw.number_of_nodes()} Qubits, {G_hw.number_of_edges()} Couplers)", fontsize=11, pad=12)
    plt.tight_layout()
    plt.savefig("raw_zephyr_topology.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # -------------------------------------------------------------------------
    # 1. Logical Problem Graph (K_n)
    # -------------------------------------------------------------------------
    G_logical = dimod.to_networkx_graph(bqm)
    fig, ax = plt.subplots(figsize=(7, 7))
    pos_logical = nx.circular_layout(G_logical)

    labels = {
        v: str(v).replace("ext_0_bit_", "ext0_b").replace("gen_0_bit_", "g0_b").replace("gen_1_bit_", "g1_b")
        for v in sorted_vars
    }

    nx.draw_networkx_edges(G_logical, pos_logical, ax=ax, edge_color="gray", alpha=0.35, width=1.0)
    nx.draw_networkx_nodes(
        G_logical, pos_logical, ax=ax,
        nodelist=sorted_vars,
        node_color=[var_colors[v] for v in sorted_vars],
        node_size=900, edgecolors="black", linewidths=1.2
    )
    nx.draw_networkx_labels(G_logical, pos_logical, labels=labels, ax=ax, font_size=7.5, font_weight="bold")

    n_logical = len(sorted_vars)
    ax.set_title(f"Logical QUBO Graph $G_L = K_{{{n_logical}}}$ ({n_logical} Qubits, {G_logical.number_of_edges()} Edges)", fontsize=11, pad=12)
    ax.axis("off")
    plt.tight_layout()
    plt.savefig("logical_problem_graph.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # -------------------------------------------------------------------------
    # 2. Physical Embedded Subgraph on the Zephyr graph
    # -------------------------------------------------------------------------
    G_hw = getattr(hw, "graph", None) or getattr(hw, "G", None) or dnx.zephyr_graph(HW_M, HW_T)

    fig, ax = plt.subplots(figsize=(8, 8))
    pos_hw = dnx.zephyr_layout(G_hw)

    # Do not pass `pos` here; dnx.draw_zephyr computes zephyr_layout(G_hw) internally
    dnx.draw_zephyr(G_hw, ax=ax, node_size=15, node_color="#dddddd", edge_color="#eeeeee", width=0.4)

    # Do not pass `pos` here either for the same reason
    dnx.draw_zephyr_embedding(
        G_hw, emb=embedding, ax=ax,
        chain_color=var_colors,
        node_size=140,
        width=2.5,
        show_labels=False
    )

    # Zoom view onto the active physical qubits using pos_hw coordinates
    active_nodes = [q for chain in embedding.values() for q in chain]
    xs = [pos_hw[q][0] for q in active_nodes]
    ys = [pos_hw[q][1] for q in active_nodes]
    margin_x = (max(xs) - min(xs)) * 0.15 + 0.05
    margin_y = (max(ys) - min(ys)) * 0.15 + 0.05
    ax.set_xlim(min(xs) - margin_x, max(xs) + margin_x)
    ax.set_ylim(min(ys) - margin_y, max(ys) + margin_y)

    legend_handles = [
        plt.Line2D([0], [0], marker="o", color="w", label=f"{labels[v]} (len={len(embedding[v])})",
                   markerfacecolor=var_colors[v], markeredgecolor="black", markersize=8)
        for v in sorted_vars
    ]
    ax.legend(handles=legend_handles, loc="upper right", fontsize=7.5, framealpha=0.9, title="Logical Chains")
    ax.set_title(f"Minor-Embedded Subgraph on Zephyr Z({HW_M},{HW_T}) ({len(active_nodes)} Physical Qubits)", fontsize=11, pad=12)
    plt.tight_layout()
    plt.savefig("physical_embedded_graph.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved logical_problem_graph.png and physical_embedded_graph.png")


###############################################################################################################
# helpers
###############################################################################################################
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 60); pd.set_option("display.max_rows", 2000)

# ---- explicit run settings: nothing is left to a class default -------------------------------------------------
FORM = dict(formulation="dc_ptdf", mw_precision=10.0, encoding="radix", penalty_safety=1.0, tighten_bounds=True, presolve_line_screen=True)
HW_M, HW_T = 2, 3                 # Zephyr Z(m,t)
DAC_BITS, ICE_H, ICE_J = 5, 0.01, 0.01
NUM_SWEEPS, N_READS, SEED = 1000, 2000, 42
EMB_METHODS, EMB_SEEDS = ("clique", "minorminer", "layout", "mm_from_clique"), (0, 1, 2)
CHECKS, DATA = [], {}

NOTATION = """
NOTATION (one symbol = one object, the suffix says which stage it lives in)
 classical : P_a [MW] dispatch of asset a (ext0, gen0, gen1) | c_a [EUR/MW] | D [MW] total load | f_l [MW] line flow | PTDF[l,b]
 QUBO      : b_i in {0,1}, i = 0..n-1 (canonical index, FIXED for the whole run) | w_i [MW] bit weight | c_i price of the owner
             H(b) = E0 + sum_i a_i b_i + sum_{i<j} q_ij b_i b_j      lam_bal, lam_l = penalty multipliers
 Ising (L) : s_i = 2 b_i - 1 in {-1,+1}      H(s) = E0_I + sum_i h_L[i] s_i + sum_{i<j} J_L[i,j] s_i s_j
 embedded  : physical qubit u in chain C_i (owner i) | h_P[u], J_P[u,v] ideal physical (before scaling) | JF chain strength
 scaled    : h_S = alpha*h_P, J_S = alpha*J_P  (one global alpha)   | DAC: h_Q = Q(h_S), J_Q = Q(J_S) | noisy: h_N = h_Q + dh, J_N = J_Q + dJ
 thermal   : beta [1/programmed energy], kT_P = 1/beta (programmed units), kT_QUBO = 1/(beta*alpha) (QUBO units)
"""

def check(name, ok, detail=""):
    CHECKS.append({"name": name, "ok": bool(ok), "detail": str(detail)})
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")

def banner(t): print("\n" + "=" * 110 + "\n" + f" {t} ".center(110, "=") + "\n" + "=" * 110)
def sub(t): print(f"\n--- {t} ---")
def show(rows, fmt=".6g", key=None):
    df = pd.DataFrame(rows)
    print(df.to_string(index=False, float_format=lambda x: format(x, fmt)))
    if key: DATA[key] = df.to_dict("records")

def jsonable(x):
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, set)):
        return [jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    return x

def record(key, value):
    DATA[key] = jsonable(value)

def show_matrix(M, row_labels, col_labels, key=None, fmt=".6g"):
    df = pd.DataFrame(M, index=list(row_labels), columns=list(col_labels))
    print(df.to_string(float_format=lambda x: format(x, fmt)))
    if key:
        record(key, {"rows": list(row_labels), "cols": list(col_labels), "values": M})

def wilson(k, n):
    ci = binomtest(int(k), int(n)).proportion_ci(confidence_level=0.95, method="wilson")
    return round(100 * ci.low, 2), round(100 * ci.high, 2)

def all_states(n, lo, hi):
    idx = np.arange(lo, hi, dtype=np.int64)
    return (idx[:, None] >> np.arange(n)) & 1                   # bit i of the integer = b_i

def qubo_arrays(bqm, order):
    pos = {b: i for i, b in enumerate(order)}
    a = np.array([bqm.linear.get(b, 0.0) for b in order], float)
    Q = np.zeros((len(order),) * 2)
    for (u, v), c in bqm.quadratic.items():
        i, j = sorted((pos[u], pos[v])); Q[i, j] += c
    return a, Q, float(bqm.offset)

def qubo_energies(a, Q, E0, chunk=1 << 16):
    n = len(a); E = np.empty(1 << n)
    for s in range(0, 1 << n, chunk):
        X = all_states(n, s, min(s + chunk, 1 << n)).astype(float)
        E[s:s + len(X)] = E0 + X @ a + ((X @ Q) * X).sum(1)
    return E

def decode_idx(fm, net, order, idx):
    smp = {b: int((idx >> i) & 1) for i, b in enumerate(order)}
    d, sg, sk, c, f = fm._decode_solution(smp, net)
    P = {}
    for et, dd in (("gen", d), ("sgen", sg), ("ext_grid", sk)):
        for k, v in dd.items():
            P[fm._variable_symbol(et, k)] = v["p_mw"]
    return {**P, "cost": c, "imbalance": f["raw_imbalance_mw"], "line_viol": f["max_line_violation_mw"], "feasible": bool(f["is_feasible"])}

def bits_str(idx, n): return "".join(str((idx >> i) & 1) for i in range(n))

def affine_range(c0, coef, bounds):
    """Smallest and largest value of c0 + coef . P over the box `bounds`."""
    lo = hi = c0
    for c, (a, b) in zip(coef, bounds):
        lo += min(c * a, c * b)
        hi += max(c * a, c * b)
    return lo, hi

def lp_extent(obj, bounds, D, band, A_extra=None, b_extra=None):
    """Min and max of obj . P over the box, with |sum P - D| <= band and optional extra inequalities."""
    n = len(obj)
    A_ub = [np.ones(n), -np.ones(n)]
    b_ub = [D + band, -(D - band)]
    if A_extra is not None:
        A_ub += list(A_extra)
        b_ub += list(b_extra)

    lo = linprog(obj, A_ub=np.array(A_ub), b_ub=b_ub, bounds=bounds, method="highs")
    hi = linprog(-np.asarray(obj), A_ub=np.array(A_ub), b_ub=b_ub, bounds=bounds, method="highs")
    return float(lo.fun), float(-hi.fun)

def grid_arrays(net, fm):
    """Network data in plain arrays: assets, buses, lines, loads, bounds, costs, full and truncated PTDF (lines x buses)."""
    assets = [(et, int(i)) for et in fm._DISPATCH_TYPES for i in fm.var_registry[et]]
    buses = sorted(fm._bus_pos, key=fm._bus_pos.get)
    lines = list(fm._lines)

    G = {"assets": assets, "buses": buses, "lines": lines}
    G["names"] = [fm._variable_symbol(*a) for a in assets]
    G["bus_of"] = [int(getattr(net, et).at[i, "bus"]) for et, i in assets]
    G["load"] = np.array([fm._load_mw.get(b, 0.0) for b in buses])
    G["D"] = float(G["load"].sum())
    G["bounds"] = [fm._asset_bounds(net, *a) for a in assets]
    G["c"] = np.array([fm._cost_coeffs(*a)[1] for a in assets])
    G["H_full"] = np.array([[fm._H_full[ln["idx"]][fm._bus_pos[b]] for b in buses] for ln in lines])
    G["H_trunc"] = np.array([[fm._H[ln["idx"]][fm._bus_pos[b]] for b in buses] for ln in lines])
    return G

def phys_parts(coeffs, S, idx):
    """Fields, problem-coupler and chain-coupler parts of the physical energy of the intact state with logical code idx."""
    n = S["n"]
    b = (int(idx) >> np.arange(n)) & 1
    sigma = 2.0 * b[S["own"]] - 1

    fields = float(np.asarray(coeffs.h, float) @ sigma)
    products = sigma[np.asarray(coeffs.rows)] * sigma[np.asarray(coeffs.cols)] * np.asarray(coeffs.J, float)
    chain = float(products[S["is_chain"]].sum())
    problem = float(products[~S["is_chain"]].sum())
    return fields, problem, chain

def sampleset_codes(ss, S):
    """Bit-string codes (canonical index convention) and weights of a logical BINARY sampleset."""
    order, n = S["order"], S["n"]
    v = list(ss.variables)
    X = ss.record.sample[:, [v.index(b) for b in order]].astype(np.int64)
    return (X << np.arange(n)).sum(1), np.asarray(ss.record.num_occurrences)

def programmed_matrix(S):
    """Symmetric dense matrix of the programmed couplings (noise-free)."""
    if "Js_prog" not in S:
        prog, N = S["prog"], len(S["lab"])
        Js = np.zeros((N, N))
        np.add.at(Js, (np.asarray(prog.rows), np.asarray(prog.cols)), np.asarray(prog.J, float))
        S["Js_prog"] = Js + Js.T
    return S["Js_prog"]

def physical_read_stats(S, target):
    """Per read of a physical sampleset: broken chains, logical code (-1 if any chain is broken), noise-free programmed energy."""
    lab, own, n = S["lab"], S["own"], S["n"]
    pos = {v: i for i, v in enumerate(target.variables)}
    X = np.asarray(target.record.sample)[:, [pos[q] for q in lab]].astype(np.int8)
    Sg = X.astype(float)

    M = np.zeros((len(lab), n))
    M[np.arange(len(lab)), own] = 1
    L = M.sum(0)

    sums = Sg @ M
    broken = np.abs(sums) != L
    code = np.where(~broken.any(1), ((sums > 0).astype(np.int64) << np.arange(n)).sum(1), -1)

    h = np.asarray(S["prog"].h, float)
    Js = programmed_matrix(S)
    E_prog = Sg @ h + 0.5 * ((Sg @ Js) * Sg).sum(1)
    return X, broken, code, E_prog

def physical_state_info(S, idx):
    """Spins of the physical state with enumeration index idx and the chains that are broken in it."""
    N, n, own = len(S["lab"]), S["n"], S["own"]
    sigma = 2.0 * ((int(idx) >> np.arange(N)) & 1) - 1
    sums = np.array([sigma[own == i].sum() for i in range(n)])
    sizes = np.array([(own == i).sum() for i in range(n)])
    return {"sigma": sigma, "broken": [i for i in range(n) if abs(sums[i]) != sizes[i]]}

###############################################################################################################
# STAGE 0: the grid and the continuous problem
###############################################################################################################
def stage0(net, fm):
    banner("STAGE 0: ORIGINAL PROBLEM (classical DC-OPF)")
    D = sum(fm._load_mw.values()); S = {}
    sub("buses, loads, assets")
    show([{"bus": b, "vn_kv": net.bus.at[b, "vn_kv"], "load_MW": fm._load_mw.get(b, 0.0)} for b in net.bus.index])
    assets = [(et, int(i)) for et in fm._DISPATCH_TYPES for i in fm.var_registry[et]]
    show([{"asset": fm._variable_symbol(*k), "bus": int(getattr(net, k[0]).at[k[1], "bus"]), "P_min": fm._asset_bounds(net, *k)[0],
           "P_max": fm._asset_bounds(net, *k)[1], "c0": fm._cost_coeffs(*k)[0], "c1_EUR/MW": fm._cost_coeffs(*k)[1], "c2": fm._cost_coeffs(*k)[2]}
          for k in assets], key="assets")
    print(f"D = {D} MW")
    sub("line physics: B = S_base / x_pu,  x_pu = x_ohm / Z_base,  Z_base = V^2 / S_base")
    rows = []
    for ln in fm._lines:
        l = int(ln["idx"].split("_")[1]); vn = net.bus.at[ln["f"], "vn_kv"]; zb = vn ** 2 / net.sn_mva
        x = net.line.at[l, "x_ohm_per_km"] * net.line.at[l, "length_km"]
        rows.append({"line": ln["idx"], "from": ln["f"], "to": ln["t"], "x_ohm": x, "Z_base": zb, "x_pu": x / zb, "B_MW/rad": ln["b"],
                     "I_max_kA": net.line.at[l, "max_i_ka"], "Fmax_MW=sqrt3*V*I": ln["p_max"]})
    show(rows, key="lines")
    sub("PTDF  f_l = sum_b PTDF[l,b] * (injection_b);   columns = buses (reference bus column = 0)")
    buses = sorted(fm._bus_pos, key=fm._bus_pos.get)
    print("full PTDF (used by the decoder):"); show([{"line": k, **{f"bus{b}": v[fm._bus_pos[b]] for b in buses}} for k, v in fm._H_full.items()], key="ptdf_full")
    print(f"truncated PTDF (used in the QUBO; |entry| < ptdf_threshold={fm.ptdf_threshold} set to 0):")
    show([{"line": k, **{f"bus{b}": v[fm._bus_pos[b]] for b in buses}} for k, v in fm._H.items()], key="ptdf_trunc")
    dropped = [(k, b, fm._H_full[k][fm._bus_pos[b]]) for k in fm._H for b in buses if fm._H[k][fm._bus_pos[b]] == 0 and abs(fm._H_full[k][fm._bus_pos[b]]) > 1e-9]
    print("entries dropped by truncation (line, bus, full value):", [(k, b, round(v, 4)) for k, b, v in dropped] or "none")
    sub("affine flow of every line in the dispatch variables:  f_l = const_l + sum_a PTDF[l,bus(a)] * P_a")
    bus_of = {k: int(getattr(net, k[0]).at[k[1], "bus"]) for k in assets}
    const = {k: -sum(h[fm._bus_pos[b]] * ld for b, ld in fm._load_mw.items()) for k, h in fm._H_full.items()}
    show([{"line": k, "const_l": const[k], **{fm._variable_symbol(*a): h[fm._bus_pos[bus_of[a]]] for a in assets}} for k, h in fm._H_full.items()], key="flows_affine")
    sub("continuous LP (what the classical solver solves)")
    c = np.array([fm._cost_coeffs(*a)[1] for a in assets]); bnd = [fm._asset_bounds(net, *a) for a in assets]
    Aub, bub, names = [], [], []
    for ln in fm._lines:
        if ln["p_max"] > 0:
            h = fm._H_full[ln["idx"]]; coef = np.array([h[fm._bus_pos[bus_of[a]]] for a in assets])
            Aub += [coef, -coef]; bub += [ln["p_max"] - const[ln["idx"]], ln["p_max"] + const[ln["idx"]]]; names += [f"{ln['idx']} upper", f"{ln['idx']} lower"]
    r = linprog(c, A_ub=np.array(Aub), b_ub=bub, A_eq=np.ones((1, len(assets))), b_eq=[D], bounds=bnd, method="highs")
    if r.status == 0:
        P = r.x; slack = np.array(bub) - np.array(Aub) @ P
        print("optimum  :", {fm._variable_symbol(*a): round(float(p), 4) for a, p in zip(assets, P)}, f"| cost = {r.fun:.4f} EUR/h")
        print("active line constraints (slack ~ 0):", [n for n, s in zip(names, slack) if s < 1e-6] or "none")
        print("at bounds:", [fm._variable_symbol(*a) for a, p, (lo, hi) in zip(assets, P, bnd) if abs(p - lo) < 1e-6 or abs(p - hi) < 1e-6] or "none")
        show([{"line": ln["idx"], "flow_MW": float(fm._H_full[ln["idx"]][[fm._bus_pos[bus_of[a]] for a in assets]] @ P + const[ln["idx"]]), "Fmax": ln["p_max"]} for ln in fm._lines], key="lp_flows")
        S.update(lp_cost=float(r.fun), lp_x=P.tolist())
        try:
            sol, _ = ClassicalIPSolver(formulation="dc").solve_opf(copy_net(net))
            check("scipy LP cost == ClassicalIPSolver cost", abs(sol["cost_eur_per_hr"] - r.fun) < 1.0, f"{r.fun:.3f} vs {sol['cost_eur_per_hr']:.3f}")
        except Exception as e:
            print("ClassicalIPSolver comparison skipped:", type(e).__name__, e)
    else:
        print("LP failed:", r.message)
    return S

def copy_net(net):
    import copy; return copy.deepcopy(net)

###############################################################################################################
# REPORT DATA, SECTIONS I-II: topology, PTDF derivation, affine flows, presolve, open-form objective
###############################################################################################################
def report_network(net, fm, S0):
    banner("REPORT DATA, SECTIONS I-II: topology, PTDF derivation, affine flows, presolve, open-form objective")
    G = grid_arrays(net, fm)
    buses, lines, names = G["buses"], G["lines"], G["names"]
    N, L, D = len(buses), len(lines), G["D"]
    ref = int(net.ext_grid.bus.iloc[0])
    row = {b: k for k, b in enumerate(buses)}
    cols = [row[b] for b in G["bus_of"]]
    prec = fm.mw_precision
    tol = fm.feasibility_tol_mw or prec
    Hf, Ht = G["H_full"], G["H_trunc"]

    # ---- topology -------------------------------------------------------------------------------------------
    sub("topology")
    degree = {b: int(sum((ln["f"] == b) + (ln["t"] == b) for ln in lines)) for b in buses}
    capacity = float(sum(hi for lo, hi in G["bounds"]))
    print(f"N = {N} buses, L = {L} lines, independent loops L - N + 1 = {L - N + 1}")
    print(f"degree per bus: {degree}")
    print(f"total demand D = {D} MW | combined capacity of the dispatchable assets = {capacity} MW ({capacity / D:.3f} x D)")
    record("topology", {"N": N, "L": L, "loops": L - N + 1, "degree": degree, "capacity_MW": capacity, "D_MW": D})

    # ---- line parameters ------------------------------------------------------------------------------------
    sub("B = V^2 / X and Fmax = sqrt(3) V I, recomputed from the pandapower line data")
    rows = []
    for ln in lines:
        l = int(ln["idx"].split("_")[1])
        vn = net.bus.at[ln["f"], "vn_kv"]
        x = net.line.at[l, "x_ohm_per_km"] * net.line.at[l, "length_km"]
        rows.append({"line": ln["idx"], "V2/X": vn ** 2 / x, "B_code": ln["b"],
                     "Fmax_formula": np.sqrt(3) * vn * net.line.at[l, "max_i_ka"], "Fmax_code": ln["p_max"]})
    show(rows, key="line_check")
    check("B = V^2 / X for every line (independent of S_base)", all(np.isclose(r["V2/X"], r["B_code"]) for r in rows), "")
    check("Fmax = sqrt(3) V I for every line", all(np.isclose(r["Fmax_formula"], r["Fmax_code"]) for r in rows), "")

    # ---- PTDF from the incidence matrix ---------------------------------------------------------------------
    sub("PTDF derivation: incidence matrix A (bus x line), reduced Laplacian K_r, inverse W")
    A = np.zeros((N, L))
    for k, ln in enumerate(lines):
        A[row[ln["f"]], k] = 1.0
        A[row[ln["t"]], k] = -1.0

    Bd = np.diag([ln["b"] for ln in lines])
    keep = [k for k, b in enumerate(buses) if b != ref]
    Ar = A[keep, :]

    PT = np.zeros((L, N))
    PT[:, keep] = Bd @ Ar.T @ np.linalg.inv(Ar @ Bd @ Ar.T)

    line_labels = [ln["idx"] for ln in lines]
    show_matrix(A, [f"bus{b}" for b in buses], line_labels, key="incidence_A")
    check("own PTDF (D_B A_r^T (A_r D_B A_r^T)^-1) == formulator full PTDF", np.allclose(PT, Hf), "")

    unit_outflow = [float(A[row[b], :] @ PT[:, row[b]]) for b in buses if b != ref]
    check("a unit injection at bus b leaves bus b through its lines (outflow = 1 MW)", np.allclose(unit_outflow, 1.0), np.round(unit_outflow, 6).tolist())

    if np.allclose([ln["b"] for ln in lines], lines[0]["b"]):
        Kr = Ar @ Ar.T
        det = float(round(np.linalg.det(Kr)))
        W = np.linalg.inv(Kr)
        M = det * PT[:, keep]
        kept_labels = [f"bus{buses[k]}" for k in keep]

        print("reduced Laplacian K_r (bus 0 removed):")
        show_matrix(Kr, kept_labels, kept_labels, key="K_r")
        print(f"det K_r = {det:g}")
        print("det * W = det * K_r^-1:")
        show_matrix(det * W, kept_labels, kept_labels, key="W_times_det")
        print("integer PTDF  M = det * PTDF  (kept bus columns):")
        show_matrix(M, line_labels, kept_labels, key="ptdf_integer")

        check("K_r W = I", np.allclose(Kr @ W, np.eye(len(keep))), f"det = {det:g}")
        check("det * W is an integer matrix", np.allclose(det * W, np.round(det * W)), "")
        check("det * PTDF is an integer matrix", np.allclose(M, np.round(M)), "")
        check("PTDF = A_r^T W (the factors B cancel for equal B)", np.allclose(PT[:, keep], Ar.T @ W), "")
    else:
        print("lines have different B: integer PTDF and W skipped")

    # ---- truncation -----------------------------------------------------------------------------------------
    sub("truncation")
    thr = fm.ptdf_threshold
    own_trunc = np.where(np.abs(Hf) < thr, 0.0, Hf)
    check("own truncation (|PTDF| < threshold -> 0) == formulator truncated PTDF", np.allclose(own_trunc, Ht), f"threshold {thr}")
    dropped = [(lines[k]["idx"], buses[j], round(float(Hf[k, j]), 4)) for k in range(L) for j in range(N) if Ht[k, j] == 0 and abs(Hf[k, j]) > 1e-9]
    print(f"{len(dropped)} dropped entries:", dropped)
    record("truncation_dropped", dropped)

    # ---- affine flows ---------------------------------------------------------------------------------------
    sub("affine flows f_l = f0_l + sum_a Phi[l,a] P_a  (full and truncated)")
    const_f, const_t = -Hf @ G["load"], -Ht @ G["load"]
    Phi_f, Phi_t = Hf[:, cols], Ht[:, cols]

    rows = []
    for k, ln in enumerate(lines):
        r = {"line": ln["idx"], "f0_full": const_f[k], "f0_trunc": const_t[k]}
        for j, nm in enumerate(names):
            r[f"Phi_full_{nm}"] = Phi_f[k, j]
        for j, nm in enumerate(names):
            r[f"Phi_trunc_{nm}"] = Phi_t[k, j]
        rows.append(r)
    show(rows, key="affine_full_vs_trunc")

    sign = np.array([1.0 if ln["f"] == ref else (-1.0 if ln["t"] == ref else 0.0) for ln in lines])
    check("with all generators off, the lines at the reference bus carry the whole demand", np.isclose(sign @ const_f, D), f"{sign @ const_f:.6g} vs D = {D}")
    expected = [0.0 if b == ref else -1.0 for b in G["bus_of"]]
    check("each MW dispatched away from the reference bus lowers the reference-bus outflow by 1 MW", np.allclose(sign @ Phi_f, expected), np.round(sign @ Phi_f, 6).tolist())

    sub("worst-case flow error caused by the truncation, over the original dispatch bounds")
    rows = []
    for k, ln in enumerate(lines):
        lo, hi = affine_range(const_t[k] - const_f[k], Phi_t[k] - Phi_f[k], G["bounds"])
        rows.append({"line": ln["idx"], "const_error_MW": const_t[k] - const_f[k], "min_error_MW": lo, "max_error_MW": hi, "max_abs_error_MW": max(abs(lo), abs(hi))})
    show(rows, key="truncation_error")

    # ---- continuous optimum ---------------------------------------------------------------------------------
    if "lp_x" in S0:
        sub("line loading at the continuous optimum")
        x = np.array(S0["lp_x"])
        flows = const_f + Phi_f @ x
        show([{"line": ln["idx"], "flow_MW": flows[k], "Fmax": ln["p_max"], "loading_%": 100 * abs(flows[k]) / ln["p_max"]} for k, ln in enumerate(lines)], key="lp_loading")
        injections = np.zeros(N)
        for j, b in enumerate(G["bus_of"]):
            injections[row[b]] += x[j]
        injections -= G["load"]
        check("affine flows == full PTDF @ net injections at the LP optimum", np.allclose(flows, Hf @ injections), "")
        print(f"cost at the optimum = {G['c'] @ x:.4f} EUR/h")

    # ---- presolve recomputed --------------------------------------------------------------------------------
    sub("presolve recomputed with the FULL PTDF: bounds over the region the decoder accepts")
    A_x, b_x = [], []
    for k, ln in enumerate(lines):
        if ln["p_max"] > 0:
            A_x += [Phi_f[k], -Phi_f[k]]
            b_x += [ln["p_max"] + tol - const_f[k], ln["p_max"] + tol + const_f[k]]

    stored = fm.presolve_info.get("assets", {})
    rows, bounds_use = [], []
    for j, nm in enumerate(names):
        e = np.zeros(len(names)); e[j] = 1.0
        lo, hi = lp_extent(e, G["bounds"], D, tol, A_x, b_x)
        p0, p1 = G["bounds"][j]
        lo_r = max(p0, p0 + np.floor((lo - p0) / prec + 1e-9) * prec)
        hi_r = min(p1, p0 + np.ceil((hi - p0) / prec - 1e-9) * prec)
        st = stored.get(nm, {})
        bounds_use.append(tuple(st["final"]) if st.get("final") else (lo_r, hi_r))
        rows.append({"asset": nm, "original": [p0, p1], "own_LP": [round(lo, 4), round(hi, 4)], "stored_LP": st.get("lp"),
                     "own_rounded": [lo_r, hi_r], "stored_final": st.get("final")})
    show(rows, key="presolve_assets_recomputed")
    check("own presolve LP bounds == stored presolve LP bounds",
          all(r["stored_LP"] is None or np.allclose(r["own_LP"], r["stored_LP"], atol=1e-4) for r in rows), "")

    sub("line screening: flow range over the presolved bounds, for four variants (PTDF full/truncated, balance band tol / tol + step)")
    stored_l = fm.presolve_info.get("lines", {})
    variants = {"full, band tol": (Phi_f, const_f, tol), "full, band tol+step": (Phi_f, const_f, tol + prec),
                "trunc, band tol": (Phi_t, const_t, tol), "trunc, band tol+step": (Phi_t, const_t, tol + prec)}
    summary = []
    for vname, (Phi, c0, band) in variants.items():
        rows, worst_diff, margins = [], 0.0, []
        for k, ln in enumerate(lines):
            lo, hi = lp_extent(Phi[k], bounds_use, D, band)
            lo, hi = lo + c0[k], hi + c0[k]
            margin = ln["p_max"] - max(abs(lo), abs(hi))
            margins.append(margin)
            st = (stored_l.get(ln["idx"]) or {}).get("flow_range")
            if st:
                worst_diff = max(worst_diff, abs(st[0] - lo), abs(st[1] - hi))
            rows.append({"line": ln["idx"], "f_min": lo, "f_max": hi, "Fmax": ln["p_max"], "margin_MW": margin, "can_overload": bool(margin < -1e-9)})
        print(f"variant: {vname}")
        show(rows, key=f"screening_{vname.replace(', ', '_').replace(' ', '_').replace('+', 'plus')}")
        summary.append({"variant": vname, "max_diff_to_stored_range": worst_diff, "tightest_margin_MW": min(margins),
                        "any_line_can_overload": bool(min(margins) < -1e-9)})
    show(summary, key="screening_summary")
    full_wide = [s for s in summary if s["variant"] == "full, band tol+step"][0]
    check("no line can overload even with the FULL PTDF (band tol + step)", not full_wide["any_line_can_overload"],
          f"tightest margin {full_wide['tightest_margin_MW']:.4g} MW")

    # ---- open-form penalised objective ----------------------------------------------------------------------
    sub("penalised objective in open form (continuous variables):  H(P) = c.P + lam (sum P - D)^2")
    lam, c = fm.lambda_balance, G["c"]
    cmax = float(c.max())
    linear = c - 2 * lam * D
    print(f"E0 = lam D^2 = {lam * D ** 2:.6g} | linear coefficients c_a - 2 lam D = {np.round(linear, 6).tolist()} | square term lam = {lam} | cross term 2 lam = {2 * lam}")
    rng = np.random.default_rng(3)
    P = rng.uniform(0, 100, len(c))
    direct = c @ P + lam * (P.sum() - D) ** 2
    expanded = lam * D ** 2 + linear @ P + lam * (P ** 2).sum() + 2 * lam * sum(P[i] * P[j] for i in range(len(P)) for j in range(i + 1, len(P)))
    check("expanded open form == c.P + lam (sum P - D)^2", np.isclose(direct, expanded), f"{direct:.6g} vs {expanded:.6g}")
    check("lam_bal = penalty_safety * c_max / precision", np.isclose(lam, FORM["penalty_safety"] * cmax / prec), f"{lam} vs {FORM['penalty_safety'] * cmax / prec}")
    print(f"break-even: lam * step^2 = {lam * prec ** 2:.6g} EUR | c_max * step = {cmax * prec:.6g} EUR")
    record("open_form", {"E0": lam * D ** 2, "linear": linear, "square": lam, "cross": 2 * lam,
                         "lam_step2": lam * prec ** 2, "cmax_step": cmax * prec})

###############################################################################################################
# STAGE 1: QUBO
###############################################################################################################
def stage1(net, fm):
    banner("STAGE 1: QUBO  H(b) = E0 + sum a_i b_i + sum_{i<j} q_ij b_i b_j")
    bqm, cx = fm.view_problem_definition(net)                        # the formulator's own verbose print
    R = fm.var_registry
    order, rows = [], []
    for et in fm._DISPATCH_TYPES:
        for idx, reg in R[et].items():
            for b, w in zip(reg["bits"], reg["weights"]):
                rows.append({"i": len(order), "bit": b, "owner": fm._variable_symbol(et, idx), "kind": "dispatch", "w_MW": w, "c_EUR/MW": fm._cost_coeffs(et, idx)[1]}); order.append(b)
    for l, reg in R.get("slack_lines", {}).items():
        for b, w in zip(reg["bits"], reg["weights"]):
            rows.append({"i": len(order), "bit": b, "owner": f"s_{l}", "kind": "line-slack", "w_MW": w, "c_EUR/MW": 0.0}); order.append(b)
    n = len(order)
    check("every BQM variable is in the canonical order", set(order) == set(bqm.variables), f"n = {n}")
    sub("variable definitions: value = P_min + sum_k w_k b_k")
    for et in fm._DISPATCH_TYPES:
        for idx, reg in R[et].items():
            bi = [order.index(b) for b in reg["bits"]]
            print(f" {fm._variable_symbol(et, idx):<8} in [{reg['min']}, {reg['max']}] MW | bits b_{bi} | weights {reg['weights']} | reachable max {reg['min'] + sum(reg['weights'])}")
    for l, reg in R.get("slack_lines", {}).items():
        print(f" s_{l:<6} in [0, {reg['max']:.4g}] | bits b_{[order.index(b) for b in reg['bits']]} | weights {reg['weights']} | sign {fm._line_slack_sign.get(l)}")
    show(rows, key="bits")

    sub("presolve: asset bounds before/after (LP bounds, rounded outward onto the 10 MW lattice)")
    print(f"status: {fm.presolve_info.get('status')} | tolerance used: {fm.presolve_info.get('tolerance_mw')} MW")
    show([{"asset": k, "original": v["original"], "LP bounds": v["lp"], "final": v["final"],
           "bits before": v["bits_before"], "bits after": v["bits_after"]}
          for k, v in fm.presolve_info.get("assets", {}).items()], key="presolve_assets")
    show([{"line": k, "flow_min": v["flow_range"][0], "flow_max": v["flow_range"][1]}
          for k, v in fm.presolve_info.get("lines", {}).items()], key="presolve_lines")

    assets = [(et, int(i)) for et in fm._DISPATCH_TYPES for i in R[et]]
    scr = []
    for ln in fm._lines:
        rng = fm._line_flow_range.get(ln["idx"])
        h = fm._H[ln["idx"]]; base = -sum(h[fm._bus_pos[b]] * ld for b, ld in fm._load_mw.items()); mx = mn = base
        for et, i in assets:
            c = h[fm._bus_pos[int(getattr(net, et).at[i, "bus"])]]; reg = R[et][i]
            lo, hi = reg["min"] * c, (reg["min"] + sum(reg["weights"])) * c; mx += max(lo, hi); mn += min(lo, hi)
        if rng: mn, mx = max(mn, rng[0]), min(mx, rng[1])
        scr.append({"line": ln["idx"], "Fmax": ln["p_max"], "max_flow": mx, "min_flow": mn,
                    "can_overload": bool(ln["p_max"] > 0 and (mx > ln["p_max"] + 1e-9 or mn < -ln["p_max"] - 1e-9)),
                    "slack_bits": len(R.get("slack_lines", {}).get(ln["idx"], {}).get("bits", []))})
        
    show(scr, key="screening")
    print(f"=> {sum(len(r['bits']) for r in R.get('slack_lines', {}).values())} line-slack bits of {n} qubits in total")
    sub("penalties")
    print(f" lam_bal = {fm.lambda_balance} (= penalty_safety * c_max / precision)\n lam_l = {fm.lambda_line}")
    print(" H(b) = sum_i c_i w_i b_i  +  lam_bal * (sum_i w_i b_i + sum P_min - D)^2  +  sum_l lam_l * (line-l equality with slack bits)^2")
    parts = {}
    for nm, fn in (("obj", fm._build_objective), ("bal", fm._build_power_balance_ptdf), ("line", fm._build_line_limits_ptdf)):
        p = dimod.BinaryQuadraticModel.empty(dimod.BINARY); fn(p, net); parts[nm] = qubo_arrays(p, order)
    a, Q, E0 = qubo_arrays(bqm, order)
    check("parts sum to the total (a, q, E0)", all(np.allclose(sum(parts[k][i] for k in parts), (a, Q, E0)[i]) for i in range(3)), "obj + bal + line")
    w = np.array([r["w_MW"] for r in rows]); cc = np.array([r["c_EUR/MW"] for r in rows]); D = sum(fm._load_mw.values()); Pmin = sum(R[et][i]["min"] for et, i in assets)
    disp = np.array([r["kind"] == "dispatch" for r in rows]); lam = fm.lambda_balance
    check("independent: objective a_i = c_i w_i", np.allclose(parts["obj"][0], cc * w), "")
    check("independent: balance a_i = lam (w_i^2 + 2 w_i (Pmin - D)), q_ij = 2 lam w_i w_j (dispatch bits)",
          np.allclose(parts["bal"][0][disp], lam * (w[disp] ** 2 + 2 * w[disp] * (Pmin - D))) and np.allclose(np.triu(parts["bal"][1], 1)[np.ix_(disp, disp)], np.triu(2 * lam * np.outer(w, w), 1)[np.ix_(disp, disp)]), "")
    sub("linear coefficients a_i")
    show([{"i": i, "bit": order[i], "owner": rows[i]["owner"], "w_i": w[i], "c_i": cc[i], "a_i": a[i], "a_obj": parts["obj"][0][i], "a_bal": parts["bal"][0][i], "a_line": parts["line"][0][i]} for i in range(n)], key="a")
    sub(f"quadratic coefficients q_ij (i<j), all {int((Q != 0).sum())} nonzero")
    show([{"i": i, "j": j, "bit_i": order[i], "bit_j": order[j], "q_ij": Q[i, j], "q_bal": parts["bal"][1][i, j], "q_line": parts["line"][1][i, j]} for i in range(n) for j in range(i + 1, n) if Q[i, j] != 0], key="q")
    print(f"E0 = {E0:.6g}  (obj {parts['obj'][2]:.6g} + bal {parts['bal'][2]:.6g} + line {parts['line'][2]:.6g})")
    print(f"|a| in [{np.abs(a[a != 0]).min():.4g}, {np.abs(a).max():.4g}] | |q| in [{np.abs(Q[Q != 0]).min():.4g}, {np.abs(Q).max():.4g}] | density {100 * (Q != 0).sum() / (n * (n - 1) / 2):.1f}%")
    S = dict(bqm=bqm, order=order, n=n, a=a, Q=Q, E0=E0, rows=rows)
    if n <= 24:
        sub(f"exhaustive enumeration of all 2^{n} = {1 << n} bit strings")
        E = qubo_energies(a, Q, E0); S["E"] = E
        rng = np.random.default_rng(0); pick = rng.integers(0, 1 << n, 50)
        X = all_states(n, 0, 1 << n)[pick]
        check("enumerated E == dimod energies (50 random states)", np.allclose(E[pick], bqm.energies((X, order)), rtol=1e-9, atol=1e-6), "")
        if n <= 16:
            DEC = pd.DataFrame([decode_idx(fm, net, order, i) for i in range(1 << n)]); DEC["E"] = E; S["DEC"] = DEC
            S["feas"] = DEC["feasible"].to_numpy()
            print(f"feasible bit strings (decoder rules, tol = {fm.feasibility_tol_mw or fm.mw_precision} MW): {int(S['feas'].sum())} of {1 << n}")
        top = np.argsort(E)[:20]
        sub("20 lowest-energy states (energy ladder)")
        rows_l = []
        for rk, i in enumerate(top):
            rec = S["DEC"].iloc[i].to_dict() if "DEC" in S else decode_idx(fm, net, order, int(i))
            rows_l.append({"rank": rk, "idx": int(i), "b_0..b_n-1": bits_str(int(i), n), "E": E[i], **{k: v for k, v in rec.items() if k != "E"}})
        show(rows_l, key="ladder")
        g = int(top[0]); S["ground"] = g
        check("QUBO ground state is feasible", rows_l[0]["feasible"], f"cost {rows_l[0]['cost']}")
        if "DEC" in S:
            inf = S["DEC"][~S["DEC"]["feasible"]]
            if len(inf):
                j = inf["E"].idxmin(); print(f"lowest infeasible state: idx {j}, E = {E[j]:.6g}, gap to ground = {E[j] - E[g]:.6g}, rank {int((E < E[j]).sum())}")
            fe = S["DEC"][S["DEC"]["feasible"]]; print(f"cheapest feasible state anywhere: cost {fe['cost'].min()} (QUBO ground cost {rows_l[0]['cost']})")
    return bqm, S

###############################################################################################################
# STAGE 2: Ising
###############################################################################################################
def stage2(bqm, S):
    banner("STAGE 2: ISING  s_i = 2 b_i - 1;  h_L[i] = a_i/2 + (1/4) sum_j q_ij;  J_L[i,j] = q_ij/4;  E0_I = E0 + sum a/2 + sum q/4")
    a, Q, E0, order, n = S["a"], S["Q"], S["E0"], S["order"], S["n"]
    rs = (Q + Q.T).sum(1) / 4; hL = a / 2 + rs; JL = Q / 4; E0I = E0 + a.sum() / 2 + Q.sum() / 4
    sp = bqm.change_vartype(dimod.SPIN, inplace=False); a2, J2, E02 = qubo_arrays(sp, order)
    check("own h_L, J_L, E0_I == dimod", np.allclose(hL, a2) and np.allclose(JL, J2) and abs(E0I - E02) < 1e-6 * max(1, abs(E0I)), f"E0_I = {E0I:.6g}")
    show([{"i": i, "bit": order[i], "a_i/2": a[i] / 2, "(1/4)sum_j q_ij": rs[i], "h_L[i]": hL[i]} for i in range(n)], key="h_L")
    show([{"i": i, "j": j, "J_L[i,j]=q/4": JL[i, j]} for i in range(n) for j in range(i + 1, n) if JL[i, j] != 0], key="J_L")
    nz = np.concatenate([np.abs(hL[hL != 0]), np.abs(JL[JL != 0])])
    print(f"max|h_L| = {np.abs(hL).max():.6g} | max|J_L| = {np.abs(JL).max():.6g} | min nonzero = {nz.min():.6g} | dynamic range = {nz.max() / nz.min():.6g}")
    S.update(hL=hL, JL=JL, E0I=E0I, spin=sp)
    if "E" in S:
        mx = 0.0
        for s0 in range(0, 1 << n, 1 << 16):
            X = all_states(n, s0, min(s0 + (1 << 16), 1 << n)); Sg = 2.0 * X - 1
            EI = E0I + Sg @ hL + ((Sg @ JL) * Sg).sum(1); mx = max(mx, np.abs(EI - S["E"][s0:s0 + len(X)]).max())
        check("Ising energy == QUBO energy for ALL states", mx < 1e-6 * max(1, abs(S["E"]).max()), f"max |diff| {mx:.3g}")

###############################################################################################################
# REPORT DATA, SECTIONS III-IV: encoding, closed forms, state energies in QUBO and Ising form
###############################################################################################################
def report_qubo_ising(net, fm, S):
    banner("REPORT DATA, SECTIONS III-IV: encoding, closed-form coefficients, state energies in QUBO and Ising form")
    a, Q, E0, n, order = S["a"], S["Q"], S["E0"], S["n"], S["order"]
    hL, JL, E0I, E = S["hL"], S["JL"], S["E0I"], S["E"]
    rows_b = S["rows"]
    R = fm.var_registry
    G = grid_arrays(net, fm)
    D, lam, prec = G["D"], fm.lambda_balance, fm.mw_precision

    w = np.array([r["w_MW"] for r in rows_b])
    cc = np.array([r["c_EUR/MW"] for r in rows_b])
    disp = np.array([r["kind"] == "dispatch" for r in rows_b])
    Pmin = sum(R[et][i]["min"] for et, i in G["assets"])
    print(f"{int(disp.sum())} dispatch bits of {n} | sum of P_min = {Pmin} | D = {D} | lam_bal = {lam}")

    # ---- encoding of every asset ----------------------------------------------------------------------------
    sub("weighted-binary encoding: bits, weights, reachable values, redundancy")
    rows = []
    for (et, idx), nm in zip(G["assets"], G["names"]):
        reg = R[et][idx]
        ws = list(reg["weights"])
        values = Counter(reg["min"] + sum(x for x, bit in zip(ws, bits) if bit) for bits in itertools.product((0, 1), repeat=len(ws)))
        K = (reg["max"] - reg["min"]) / prec
        rows.append({"asset": nm, "bits": [order.index(b) for b in reg["bits"]], "weights": ws, "range_MW": reg["max"] - reg["min"],
                     "K_steps": K, "n_bits": len(ws), "ceil_log2(K+1)": int(np.ceil(np.log2(K + 1))),
                     "reachable_max": reg["min"] + sum(ws), "distinct_values": len(values), "bit_strings": 2 ** len(ws),
                     "values_with_several_encodings": {str(v): c for v, c in sorted(values.items()) if c > 1}})
    show(rows, key="encoding_summary")

    # ---- sums that enter the closed forms -------------------------------------------------------------------
    sub("sums used in the closed forms")
    Sw, Sw2 = w[disp].sum(), (w[disp] ** 2).sum()
    print(f"S = sum w = {Sw:g} | sum w^2 = {Sw2:g} | sum a = {a.sum():g} | sum q = {Q.sum():g} | E0 = {E0:g} | E0_I = {E0I:g}")
    print(f"sum a / 2 = {a.sum() / 2:g} | sum q / 4 = {Q.sum() / 4:g}")
    print(f"largest / smallest |q| = {np.abs(Q[Q != 0]).max():g} / {np.abs(Q[Q != 0]).min():g} = {np.abs(Q[Q != 0]).max() / np.abs(Q[Q != 0]).min():g}")
    record("sums", {"S": Sw, "sum_w2": Sw2, "sum_a": a.sum(), "sum_q": Q.sum(), "E0": E0, "E0_I": E0I})

    check("a_i = w_i (c_i + lam w_i + 2 lam (Pmin - D))", np.allclose(a[disp], (w * (cc + lam * w + 2 * lam * (Pmin - D)))[disp]), "")
    check("q_ij = 2 lam w_i w_j for all dispatch pairs", np.allclose(np.triu(Q, 1)[np.ix_(disp, disp)], np.triu(2 * lam * np.outer(w, w), 1)[np.ix_(disp, disp)]), "")
    check("sum of all q_ij = lam (S^2 - sum w^2)", np.isclose(Q.sum(), lam * (Sw ** 2 - Sw2)), f"{Q.sum():g} vs {lam * (Sw ** 2 - Sw2):g}")
    check("E0 = lam (D - Pmin)^2", np.isclose(E0, lam * (D - Pmin) ** 2), f"{E0:g}")
    check("E0_I = E0 + sum a / 2 + sum q / 4", np.isclose(E0I, E0 + a.sum() / 2 + Q.sum() / 4), f"{E0I:g}")
    check("h_L = w (c / 2 + lam (S / 2 + Pmin - D)), J_L = (lam / 2) w w", np.allclose(hL[disp], (w * (cc / 2 + lam * (Sw / 2 + Pmin - D)))[disp])
          and np.allclose(np.triu(JL, 1)[np.ix_(disp, disp)], np.triu(lam / 2 * np.outer(w, w), 1)[np.ix_(disp, disp)]), f"price-independent part of h_L / w = {lam * (Sw / 2 + Pmin - D):g}")

    sub("price part and balance part of the Ising field")
    show([{"i": i, "w_i": w[i], "c_i": cc[i], "h_L": hL[i], "price part w c / 2": w[i] * cc[i] / 2,
           "balance part lam w (S/2+Pmin-D)": lam * w[i] * (Sw / 2 + Pmin - D),
           "price share %": 100 * (w[i] * cc[i] / 2) / hL[i]} for i in range(n)], key="h_L_parts")

    # ---- energies of the states of interest -----------------------------------------------------------------
    sub("states of interest: ground, second best, lowest infeasible - energy in QUBO and Ising form")
    ranked = np.argsort(E)
    picks = {"ground": int(ranked[0]), "second": int(ranked[1])}
    if "DEC" in S:
        infeasible = S["DEC"][~S["DEC"]["feasible"]]
        if len(infeasible):
            picks["lowest_infeasible"] = int(infeasible["E"].idxmin())

    rows = []
    for tag, idx in picks.items():
        b = ((idx >> np.arange(n)) & 1).astype(float)
        s = 2 * b - 1
        rec = decode_idx(fm, net, order, idx)

        lin_q, pair_q = float(a @ b), float(b @ Q @ b)
        lin_i, pair_i = float(hL @ s), float(s @ JL @ s)
        pair_q_closed = lam * ((w @ b) ** 2 - (w * w) @ b)
        pair_i_closed = lam / 4 * ((w @ s) ** 2 - w @ w)

        check(f"{tag}: QUBO energy parts add up to the enumerated energy", np.isclose(E0 + lin_q + pair_q, E[idx]), f"{E0 + lin_q + pair_q:g}")
        check(f"{tag}: Ising energy parts add up to the enumerated energy", np.isclose(E0I + lin_i + pair_i, E[idx]), f"{E0I + lin_i + pair_i:g}")
        check(f"{tag}: closed-form pair sums (QUBO and Ising)", np.isclose(pair_q, pair_q_closed) and np.isclose(pair_i, pair_i_closed), f"{pair_q:g} / {pair_i:g}")

        rows.append({"state": tag, "idx": idx, "bits": bits_str(idx, n), **{k: v for k, v in rec.items()},
                     "sum_w_b": w @ b, "sum_w2_b": (w * w) @ b, "QUBO_E0": E0, "QUBO_linear": lin_q, "QUBO_pair": pair_q, "QUBO_total": E0 + lin_q + pair_q,
                     "Ising_E0": E0I, "Ising_linear": lin_i, "Ising_pair": pair_i, "Ising_total": E0I + lin_i + pair_i,
                     "sum_w_s": w @ s, "balance_condition_2(D-Pmin)-S": 2 * (D - Pmin) - Sw})
    show(rows, key="state_trace")
    print(f"gap second - ground = {E[picks['second']] - E[picks['ground']]:g}", end="")
    if "lowest_infeasible" in picks:
        print(f" | gap lowest infeasible - ground = {E[picks['lowest_infeasible']] - E[picks['ground']]:g}", end="")
    print()

###############################################################################################################
# STAGE 3: embedding, scaling, DAC, noise
###############################################################################################################
def stage3(net, fm, bqm, S):
    banner("STAGE 3: MINOR EMBEDDING -> PHYSICAL HAMILTONIAN -> SCALING -> DAC -> NOISE")
    order, n, spin = S["order"], S["n"], S["spin"]
    hw = Hardware.ideal_zephyr(m=HW_M, t=HW_T); print(hw.summary()); G = hw.graph
    embs = find_embeddings(bqm, hw, methods=EMB_METHODS, seeds=EMB_SEEDS)
    sub("embedding attempts")
    show([{"label": t.get("label"), "ok": t.get("ok"), "seconds": t.get("seconds"), **{k: v for k, v in (t.get("footprint") or {}).items() if k in ("physical", "max_chain", "mean_chain", "chain_couplers")}} for t in embs.attempts])
    label, emb = select_best(embs, key=("physical", "max_chain", "mean_chain")); print("chosen:", label)

    export_embedding_graphs(bqm, hw, emb)

    pos = {b: i for i, b in enumerate(order)}; chains = {pos[v]: list(c) for v, c in emb.items()}
    qown = {q: i for i, c in chains.items() for q in c}
    sub("chains C_i (logical index i -> physical qubits)")
    show([{"i": i, "bit": order[i], "chain C_i": chains[i], "|C_i|": len(chains[i])} for i in range(n)], key="chains")
    E_ij = {}
    for i in range(n):
        for j in range(i + 1, n):
            ed = [(u, v) for u in chains[i] for v in G[u] if v in chains[j]]
            if ed: E_ij[(i, j)] = ed
    chain_edges = [(u, v) for i in range(n) for u in chains[i] for v in G[u] if v in chains[i] and u < v]
    print(f"{sum(len(c) for c in chains.values())} physical qubits | {len(chain_edges)} intra-chain edges | {sum(len(v) for v in E_ij.values())} inter-chain couplers for {len(E_ij)} logical pairs")
    check("every logical coupling has >= 1 physical coupler", all(((i, j) in E_ij) for i in range(n) for j in range(i + 1, n) if S["JL"][i, j] != 0), "")
    sub("emulator probe run (supplies chain strength, scale factor and the settings it actually used)")
    emu = EmulatedQPU(hardware=hw, sampler="sa", sampler_kwargs={"num_sweeps": NUM_SWEEPS}, dac_bits=DAC_BITS, ice_sigma_h=ICE_H, ice_sigma_j=ICE_J, seed=SEED)
    res = emu.sample(logical_bqm=bqm, embedding=emb, num_reads=50, reads_per_programming=50, chain_break_method="majority", postprocess="logical")
    for k, v in res.info.get("mapping", {}).items(): print(f"  mapping.{k}: {v}")
    JF = float(res.chain_strength)
    cs_utc = float(uniform_torque_compensation(spin, prefactor=1.414))
    print(f"chain strength: UTC on the spin model (1.414 * rms(J,h-free) * sqrt(mean degree)) = {cs_utc:.6g} | emulator reports (uncapped) {JF:.6g}")
    print(f"chain_strength_capped = {res.info.get('chain_strength_capped')} | applied range = {res.info.get('chain_strength_range')}")
    check("chain strength: demo UTC value == emulator value, and it is not capped", np.isclose(cs_utc, JF) and not res.info.get("chain_strength_capped"), f"{cs_utc:.6g} vs {JF:.6g}")
    embq = embed_bqm(spin, emb, G, chain_strength=JF)
    ar = IsingArrays.from_bqm(embq); lab = list(ar.labels)
    own = np.array([qown[l] for l in lab]); is_chain = own[ar.rows] == own[ar.cols]
    cjr = hw.extended_j_range if emu.use_extended_j else hw.j_range
    scaled, alpha = scale_to_hardware(ar, hw.h_range, hw.j_range, is_chain=is_chain, chain_j_range=cjr)
    prog = quantise(scaled, hw.h_range, hw.j_range, DAC_BITS, is_chain=is_chain, chain_j_range=cjr); prog = prog[0] if isinstance(prog, tuple) else prog
    sub("scaling: alpha = min over constraints of (range limit / largest coefficient)")
    hmax, jmax, cmax = np.abs(ar.h).max(), np.abs(ar.J[~is_chain]).max(), np.abs(ar.J[is_chain]).max()
    lim = {"h": hw.h_range[1] / hmax, "problem J": hw.j_range[1] / jmax, "chain": abs(cjr[0]) / cmax}
    show([{"constraint": k, "range": {"h": hw.h_range[1], "problem J": hw.j_range[1], "chain": abs(cjr[0])}[k], "largest": {"h": hmax, "problem J": jmax, "chain": cmax}[k], "alpha limit": v} for k, v in lim.items()], fmt=".8g")
    print(f"alpha = {alpha:.10g} (binding: {min(lim, key=lim.get)}) | emulator scale_factor = {res.scale_factor:.10g}")
    check("own alpha == emulator scale factor", abs(alpha / res.scale_factor - 1) < 1e-6, f"{alpha:.6g} vs {res.scale_factor:.6g}")
    sub(f"physical qubits: h_P (ideal) -> h_S = alpha h_P -> h_Q (DAC {DAC_BITS} bit, step {hw.h_range[1] / 2 ** (DAC_BITS - 1)})")
    show([{"u": lab[k], "owner i": own[k], "bit": order[own[k]], "|C|": len(chains[own[k]]), "h_P": ar.h[k], "h_S": scaled.h[k], "h_Q": prog.h[k], "zeroed": bool(prog.h[k] == 0 and ar.h[k] != 0)} for k in range(len(lab))], fmt=".8g", key="h_phys")
    sub(f"couplers: J_P -> J_S -> J_Q (step {hw.j_range[1] / 2 ** (DAC_BITS - 1)})")
    show([{"u": lab[r], "v": lab[c], "kind": "chain" if is_chain[k] else "problem", "pair (i,j)": "-" if is_chain[k] else f"({min(own[r], own[c])},{max(own[r], own[c])})",
           "n_couplers(ij)": "-" if is_chain[k] else len(E_ij[(min(own[r], own[c]), max(own[r], own[c]))]), "J_P": ar.J[k], "J_S": scaled.J[k], "J_Q": prog.J[k],
           "zeroed": bool(prog.J[k] == 0 and ar.J[k] != 0)} for k, (r, c) in enumerate(zip(ar.rows, ar.cols))], fmt=".8g", key="J_phys")
    pz = int(((prog.J == 0) & (ar.J != 0) & ~is_chain).sum()); hz = int(((prog.h == 0) & (ar.h != 0)).sum())
    nzJ = np.abs(prog.J[prog.J != 0]); nzI = np.abs(ar.J[ar.J != 0])
    print(f"zeroed biases {hz}/{int((ar.h != 0).sum())} | zeroed problem couplers {pz}/{int((~is_chain & (ar.J != 0)).sum())} | dynamic range: ideal {nzI.max() / nzI.min():.5g}, programmed {nzJ.max() / nzJ.min():.5g}")
    sub("embedding consistency (ideal physical Hamiltonian must project exactly onto the logical one)")
    hP = np.zeros(n); JP = np.zeros((n, n))
    for k in range(len(lab)): hP[own[k]] += ar.h[k]
    for k, (r, c) in enumerate(zip(ar.rows, ar.cols)):
        if not is_chain[k]: i, j = sorted((own[r], own[c])); JP[i, j] += ar.J[k]
    check("sum over chain of h_P == h_L", np.allclose(hP, S["hL"]), ""); check("sum over couplers of J_P == J_L", np.allclose(JP, S["JL"]), "")
    check("all chain couplers == -JF", np.allclose(ar.J[is_chain], -JF), f"{-JF:.6g}")
    sub("noise model (ICE), applied afresh at each programming cycle")
    print(f"sigma_h = {ICE_H}, sigma_J = {ICE_J} in programmed units = {ICE_H / alpha:.6g}, {ICE_J / alpha:.6g} in QUBO units; smallest surviving |J_Q| = {nzJ.min():.4g} = {nzJ.min() / ICE_J:.3g} sigma_J")
    # ---- effect of scaling/DAC/noise on the LOGICAL energy landscape, exact -------------------------------------------
    hQ = np.zeros(n); JQ = np.zeros((n, n)); nh = np.zeros(n); nJ = np.zeros((n, n))
    for k in range(len(lab)): hQ[own[k]] += prog.h[k]; nh[own[k]] += 1
    for k, (r, c) in enumerate(zip(prog.rows, prog.cols)):
        if not is_chain[k]: i, j = sorted((own[r], own[c])); JQ[i, j] += prog.J[k]; nJ[i, j] += 1
    S.update(hw=hw, emb=emb, chains=chains, own=own, lab=lab, ar=ar, prog=prog, is_chain=is_chain, alpha=alpha, JF=JF, E_ij=E_ij, emu_probe=emu,
             scaled=scaled, cjr=cjr, hQ=hQ, JQ=JQ, cs_utc=cs_utc,
             step_h=hw.h_range[1] / 2 ** (DAC_BITS - 1), step_j=hw.j_range[1] / 2 ** (DAC_BITS - 1),
             step_chain=(cjr[1] - cjr[0]) / 2 ** DAC_BITS,
             embs_attempts=embs.attempts, emb_label=label)
    S["probe_info"] = {k: v for k, v in res.info.items() if "thermal" in str(k).lower()} or None
    if "E" in S and n <= 16:
        sub("exact effect of scale + DAC on the logical landscape (chains assumed intact: h_eff_i = sum_{u in C_i} h_Q, J_eff = sum of couplers)")
        X = all_states(n, 0, 1 << n); Sg = 2.0 * X - 1
        Ep = Sg @ hQ + ((Sg @ JQ) * Sg).sum(1); Ei = S["E"]
        gi, gp = int(np.argmin(Ei)), int(np.argmin(Ep))
        print(f"Spearman(ideal E, programmed E) over all {1 << n} states = {pd.Series(Ei).corr(pd.Series(Ep), method='spearman'):.4f}")
        print(f"ideal ground idx {gi} has programmed rank {int((Ep < Ep[gi]).sum())}; programmed ground idx {gp} has ideal rank {int((Ei < Ei[gp]).sum())}")
        rec = [{"rank_prog": r, "idx": int(i), "E_prog": Ep[i], "rank_ideal": int((Ei < Ei[i]).sum()), **{k: v for k, v in S["DEC"].iloc[i].items() if k in ("cost", "imbalance", "line_viol", "feasible")}} for r, i in enumerate(np.argsort(Ep)[:10])]
        show(rec, key="programmed_ladder")

        rng = np.random.default_rng(1); K = 300
        hit = fe = hit_ideal = 0
        for _ in range(K):
            h2 = hQ + rng.normal(0, ICE_H, n) * np.sqrt(nh)
            J2 = JQ + rng.normal(0, ICE_J, (n, n)) * np.sqrt(nJ) * (nJ > 0)
            g = int(np.argmin(Sg @ h2 + ((Sg @ J2) * Sg).sum(1)))

            hit += g == gp
            fe += bool(S["feas"][g])
            hit_ideal += g == gi

        print(f"ICE only ({K} programming cycles): ground state of the noisy logical model = programmed ground in {100 * hit / K:.1f}% of cycles, feasible in {100 * fe / K:.1f}%")
        S.update(Ep=Ep, gi=gi, gp=gp, ice=dict(K=K, hit_prog=hit, feasible=fe, hit_ideal=hit_ideal))
    return hw, emb

###############################################################################################################
# exact enumeration of a physical Hamiltonian, split so that the chain strength can be varied afterwards
###############################################################################################################
def physical_decomposition(S, coeffs, chunk=1 << 16):
    """E(sigma) = E_nc(sigma) + c_chain * chain_sum(sigma): E_nc holds the fields and the problem couplers, chain_sum is
    the sum of sigma_u sigma_v over the chain couplers (all of which carry the same coefficient c_chain)."""
    N, n, is_chain = len(S["lab"]), S["n"], S["is_chain"]
    rows, cols = np.asarray(coeffs.rows), np.asarray(coeffs.cols)
    Jv = np.asarray(coeffs.J, float)
    h = np.asarray(coeffs.h, float)

    chain_values = np.unique(np.round(Jv[is_chain], 9))
    assert len(chain_values) == 1, "chain couplers do not share one coefficient"

    Jp = np.zeros((N, N))
    np.add.at(Jp, (rows[~is_chain], cols[~is_chain]), Jv[~is_chain])
    Jp = Jp + Jp.T
    cu, cv = rows[is_chain], cols[is_chain]

    M = np.zeros((N, n))
    M[np.arange(N), S["own"]] = 1
    L = M.sum(0)

    tot = 1 << N
    Enc = np.empty(tot)
    Cs = np.empty(tot, np.int8)
    nb = np.empty(tot, np.uint8)
    code = np.full(tot, -1, np.int64)

    for s in range(0, tot, chunk):
        e = min(s + chunk, tot)
        Sg = 2.0 * all_states(N, s, e) - 1

        Enc[s:e] = Sg @ h + 0.5 * ((Sg @ Jp) * Sg).sum(1)
        Cs[s:e] = (Sg[:, cu] * Sg[:, cv]).sum(1)

        sums = Sg @ M
        broken = np.abs(sums) != L
        nb[s:e] = broken.sum(1)
        code[s:e] = np.where(~broken.any(1), ((sums > 0).astype(np.int64) << np.arange(n)).sum(1), -1)

    return {"Enc": Enc, "Cs": Cs, "nb": nb, "code": code, "chain_value": float(chain_values[0])}

def chain_strength_scan(dec, multiples, label):
    """Ground level of the physical Hamiltonian as the chain strength is varied (chain coupling = multiple * original)."""
    Enc, Cs, nb, code = dec["Enc"], dec["Cs"], dec["nb"], dec["code"]
    intact = code >= 0
    rows = []
    for m in multiples:
        E = Enc + (dec["chain_value"] * m) * Cs
        Emin = float(E.min())
        tol_e = 1e-9 * max(1.0, abs(Emin))
        g = int(np.argmin(E))
        lowest_intact = float(E[intact].min())
        rows.append({"multiple": m, "chain_coupling": dec["chain_value"] * m, "ground_energy": Emin, "breaks_in_first_ground_state": int(nb[g]),
                     "n_ground_states": int((E <= Emin + tol_e).sum()), "lowest_intact_energy": lowest_intact,
                     "broken_states_below_intact_ground": int((E[~intact] < lowest_intact - tol_e).sum())})
    print(f"chain-strength scan, {label}:")
    show(rows, key=f"chain_scan_{label.replace(' ', '_')}")
    return rows

###############################################################################################################
# REPORT DATA, SECTIONS V-VI: hardware graph, chains, coupler splits, chain strength, intact-state relation, tracing
###############################################################################################################
def report_embedding(net, fm, S):
    banner("REPORT DATA, SECTIONS V-VI: hardware graph, chains, coupler splits, chain strength, intact-state relation, tracing")
    hw = S["hw"]; Ghw = hw.graph
    n, order, chains, own, lab = S["n"], S["order"], S["chains"], S["own"], S["lab"]
    ar, is_chain, JF, alpha = S["ar"], S["is_chain"], S["JF"], S["alpha"]
    hL, JL, E0I, E_ij, E = S["hL"], S["JL"], S["E0I"], S["E_ij"], S["E"]
    N = len(lab)
    rows_b = S["rows"]
    w = np.array([r["w_MW"] for r in rows_b])
    cc = np.array([r["c_EUR/MW"] for r in rows_b])

    # ---- hardware graph -------------------------------------------------------------------------------------
    sub("hardware graph")
    degrees = np.array([d for _, d in Ghw.degree()])
    clique_number = max(len(c) for c in nx.find_cliques(Ghw))
    expected_qubits = 4 * HW_T * HW_M * (2 * HW_M + 1)
    print(f"Z({HW_M},{HW_T}): {Ghw.number_of_nodes()} qubits (formula 4 t m (2m+1) = {expected_qubits}), {Ghw.number_of_edges()} couplers")
    print(f"degree min / mean / max = {degrees.min()} / {degrees.mean():.3f} / {degrees.max()} (4t + 4 = {4 * HW_T + 4}) | degree histogram {dict(sorted(Counter(degrees.tolist()).items()))}")
    print(f"largest clique = {clique_number} | average clustering = {nx.average_clustering(Ghw):.4f} | density = {nx.density(Ghw):.4f}")
    logical_degree = ((JL != 0) | (JL.T != 0)).sum(1)
    print(f"logical graph: {n} nodes, {int(((JL != 0)).sum())} edges, degrees {sorted(set(logical_degree.tolist()))}")
    record("hardware_graph", {"qubits": Ghw.number_of_nodes(), "couplers": Ghw.number_of_edges(), "formula_qubits": expected_qubits,
                              "max_degree": degrees.max(), "mean_degree": degrees.mean(), "degree_histogram": dict(Counter(degrees.tolist())),
                              "clique_number": clique_number, "clustering": nx.average_clustering(Ghw)})
    check("qubit count == 4 t m (2m+1)", Ghw.number_of_nodes() == expected_qubits, f"{Ghw.number_of_nodes()}")
    check("maximum degree <= 4t + 4", degrees.max() <= 4 * HW_T + 4, f"{degrees.max()}")
    check("largest clique of the hardware graph is smaller than n (so one qubit per spin is impossible)", clique_number < n, f"clique number {clique_number} < {n}")

    sub("coupler types by qubit orientation (cross-orientation = internal couplers, same orientation = external / odd couplers)")
    try:
        coords = dnx.zephyr_coordinates(HW_M, HW_T)
        orient = {q: coords.linear_to_zephyr(q)[0] for q in Ghw.nodes}
        cross_edges = sum(1 for u, v in Ghw.edges if orient[u] != orient[v])
        same_edges = Ghw.number_of_edges() - cross_edges
        per_qubit = Counter((sum(1 for v in Ghw[u] if orient[v] != orient[u]), sum(1 for v in Ghw[u] if orient[v] == orient[u])) for u in Ghw.nodes)
        print(f"cross-orientation couplers {cross_edges} | same-orientation couplers {same_edges}")
        print("qubits by (cross-orientation neighbours, same-orientation neighbours):", dict(sorted(per_qubit.items(), reverse=True)))
        record("coupler_types", {"cross": cross_edges, "same": same_edges, "per_qubit": {str(k): v for k, v in per_qubit.items()}})
    except Exception as e:
        print("coupler-type analysis skipped:", type(e).__name__, e)

    # ---- embedding attempts ---------------------------------------------------------------------------------
    sub("embedding attempts: ties and savings")
    attempts = [t for t in S["embs_attempts"] if t.get("ok") and t.get("footprint")]
    keys = {t["label"]: (t["footprint"]["physical"], t["footprint"]["max_chain"], round(t["footprint"]["mean_chain"], 9)) for t in attempts}
    best_key = min(keys.values())
    tied = sorted(lab_ for lab_, k in keys.items() if k == best_key)
    clique_q = next((k[0] for lab_, k in keys.items() if lab_ == "clique"), None)
    print(f"best key (physical, max chain, mean chain) = {best_key} | tied attempts ({len(tied)}): {tied}")
    print(f"chosen: {S['emb_label']} | qubit saving of the best attempt against the clique embedding: "
          + (f"{100 * (clique_q - best_key[0]) / clique_q:.1f}%" if clique_q else "n/a"))
    check("the chosen embedding is one of the tied best attempts", S["emb_label"] in tied, S["emb_label"])
    record("embedding_ties", {"best_key": best_key, "tied": tied, "chosen": S["emb_label"]})

    # ---- chains ---------------------------------------------------------------------------------------------
    sub("chains: qubits, internal couplers, connectivity")
    rows, chain_pairs = [], set()
    for i in range(n):
        qubits = sorted(int(u) for u in chains[i])
        sg = Ghw.subgraph(qubits)
        edges = sorted(tuple(sorted((int(u), int(v)))) for u, v in sg.edges())
        chain_pairs.update(edges)
        rows.append({"i": i, "owner": rows_b[i]["owner"], "w_MW": w[i], "qubits": qubits, "|C|": len(qubits),
                     "chain_couplers": edges, "connected": nx.is_connected(sg), "tree": nx.is_connected(sg) and len(edges) == len(qubits) - 1})
    show(rows, key="chain_table")

    all_qubits = [int(u) for i in range(n) for u in chains[i]]
    check("chains are disjoint", len(all_qubits) == len(set(all_qubits)), f"{len(all_qubits)} qubits")
    check("every chain is connected", all(r["connected"] for r in rows), "")
    check("every chain is a tree (|C| - 1 couplers), so the chain-coupler count is qubits - chains", all(r["tree"] for r in rows),
          f"{len(chain_pairs)} chain couplers = {len(all_qubits)} - {n}")
    ar_chain = {tuple(sorted((int(lab[r]), int(lab[c])))) for r, c, ch in zip(ar.rows, ar.cols, is_chain) if ch}
    check("chain couplers in the programmed Hamiltonian == chain edges of the hardware subgraphs", ar_chain == chain_pairs, f"{len(ar_chain)} couplers")

    reverse = {int(u): i for i in range(n) for u in chains[i]}
    print("reverse lookup u -> i:", dict(sorted(reverse.items())))
    record("reverse_lookup", dict(sorted(reverse.items())))

    # ---- couplers per logical pair --------------------------------------------------------------------------
    sub("couplers per logical pair and the even split J_P = J_L / n_ij")
    Jmap = {}
    for k, (r, c) in enumerate(zip(ar.rows, ar.cols)):
        Jmap[tuple(sorted((int(lab[r]), int(lab[c]))))] = float(ar.J[k])

    rows, split_ok = [], True
    for (i, j), edges in sorted(E_ij.items()):
        values = [Jmap.get(tuple(sorted((int(u), int(v))))) for u, v in edges]
        ok = all(v is not None and np.isclose(v, JL[i, j] / len(edges)) for v in values)
        split_ok &= ok
        rows.append({"i": i, "j": j, "n": len(edges), "couplers": " ".join(f"({int(u)},{int(v)})" for u, v in edges),
                     "J_L": JL[i, j], "J_P_each": values[0]})
    show(rows, key="pair_couplers")
    check("every problem coupler carries J_L / n_ij", split_ok, "")

    hist = Counter(len(edges) for edges in E_ij.values())
    n_prob = sum(len(edges) for edges in E_ij.values())
    print(f"pairs by number of couplers: {dict(sorted(hist.items()))} | problem couplers {n_prob} | chain couplers {len(chain_pairs)} | total programmed {n_prob + len(chain_pairs)}")
    print(f"extra couplers beyond one per pair: {n_prob - len(E_ij)} | pairs with more than one coupler: {sum(1 for v in hist if v > 1 for _ in range(hist[v]))} | qubits used {N} of {Ghw.number_of_nodes()} ({100 * N / Ghw.number_of_nodes():.1f}%)")
    record("coupler_histogram", {"pairs_by_n": dict(sorted(hist.items())), "problem_couplers": n_prob, "chain_couplers": len(chain_pairs),
                                 "extra": n_prob - len(E_ij), "multi_coupler_pairs": sum(v for k, v in hist.items() if k > 1),
                                 "qubit_share_pct": 100 * N / Ghw.number_of_nodes()})

    check("every physical field is h_L / |C_i|", all(np.isclose(ar.h[k], hL[own[k]] / len(chains[own[k]])) for k in range(N)), "")

    # ---- chain strength -------------------------------------------------------------------------------------
    sub("chain strength (uniform torque compensation) recomputed")
    upper = JL[np.triu_indices(n, 1)]
    upper = upper[upper != 0]
    J_rms = float(np.sqrt(np.mean(upper ** 2)))
    d_mean = float(logical_degree.mean())
    JF_formula = 1.414 * J_rms * np.sqrt(d_mean)
    print(f"J_rms over the {len(upper)} logical couplings = {J_rms:.6g} | mean degree = {d_mean:g} | 1.414 J_rms sqrt(d) = {JF_formula:.6g}")
    print(f"JF used = {JF:.6g} | dwave UTC function = {S['cs_utc']:.6g}")
    print(f"JF / max|J_L| = {JF / np.abs(JL).max():.4f} | JF / max|h_L| = {JF / np.abs(hL).max():.4f} | 2 JF = {2 * JF:.6g}")
    check("JF = 1.414 J_rms sqrt(mean degree)", np.isclose(JF, JF_formula, rtol=1e-3), f"{JF:.6g} vs {JF_formula:.6g}")
    record("chain_strength", {"J_rms": J_rms, "mean_degree": d_mean, "JF": JF, "JF_formula": JF_formula, "ratio_max_J": JF / np.abs(JL).max(),
                              "ratio_max_h": JF / np.abs(hL).max()})

    # ---- coefficient range ----------------------------------------------------------------------------------
    sub("coefficient range before and after embedding (ideal units)")
    hP_abs = np.abs(np.asarray(ar.h, float))
    JP_prob = np.abs(np.asarray(ar.J, float)[~is_chain])
    rows = [{"quantity": "largest field", "logical": np.abs(hL).max(), "physical": hP_abs.max()},
            {"quantity": "largest problem coupling", "logical": np.abs(JL).max(), "physical": JP_prob.max()},
            {"quantity": "chain coupling", "logical": None, "physical": JF},
            {"quantity": "smallest nonzero field", "logical": np.abs(hL[hL != 0]).min(), "physical": hP_abs[hP_abs != 0].min()},
            {"quantity": "smallest nonzero problem coupling", "logical": np.abs(JL[JL != 0]).min(), "physical": JP_prob[JP_prob != 0].min()}]
    show(rows, key="range_table")
    nz_log = np.concatenate([np.abs(hL[hL != 0]), np.abs(JL[JL != 0])])
    nz_phys = np.concatenate([hP_abs[hP_abs != 0], np.abs(np.asarray(ar.J, float))])
    print(f"dynamic range: logical {nz_log.max() / nz_log.min():.5g} | physical {nz_phys.max() / nz_phys.min():.5g}")

    # ---- exact enumeration of the IDEAL physical Hamiltonian ------------------------------------------------
    if N <= 24:
        sub(f"EXACT enumeration of the IDEAL physical Hamiltonian (all 2^{N} states, no scaling, no DAC, no noise)")
        dec = physical_decomposition(S, ar)
        S["dec_ideal"] = dec
        Eph = dec["Enc"] + dec["chain_value"] * dec["Cs"]
        nb, code = dec["nb"], dec["code"]

        Emin = Eph.min()
        tol_e = 1e-6 * max(1.0, abs(Emin))
        ground = np.where(Eph <= Emin + tol_e)[0]
        intact = code >= 0
        n_chain = int(is_chain.sum())

        print(f"ground energy = {Emin:.6g} | {len(ground)} ground state(s) | breaks in ground state(s): {sorted(set(nb[ground].tolist()))}")
        for g in ground[:10]:
            c = int(code[g])
            info = physical_state_info(S, g)
            print(f"  physical index {g}: breaks {int(nb[g])}, broken chains {info['broken']}, logical code {c}" + (f", feasible {bool(S['feas'][c])}" if c >= 0 and 'feas' in S else ""))

        expected = E[code[intact]] - E0I - n_chain * JF
        diff = np.abs(Eph[intact] - expected).max()
        check("all intact physical states: H_P = H_Ising - E0_I - n_chain JF", diff < 1e-6 * max(1.0, abs(Emin)), f"{int(intact.sum())} intact states, max |diff| {diff:.3g}")

        lowest_intact, lowest_broken = Eph[intact].min(), Eph[~intact].min()
        below = np.where((~intact) & (Eph < lowest_intact - tol_e))[0]
        print(f"lowest intact energy {lowest_intact:.6g} | lowest broken energy {lowest_broken:.6g} | broken states below the intact ground: {len(below)} of {int((~intact).sum())}")
        print(f"intact states: {int(intact.sum())} | broken states: {int((~intact).sum())}")

        sub("the broken states that lie below the intact ground: which chains are broken and how far below")
        order_below = below[np.argsort(Eph[below])]
        rows, tally, nb_tally = [], Counter(), Counter()
        for g in order_below:
            info = physical_state_info(S, g)
            tally.update(info["broken"])
            nb_tally[len(info["broken"])] += 1
        for g in order_below[:15]:
            info = physical_state_info(S, g)
            rows.append({"physical_index": int(g), "E": Eph[g], "below_intact_ground_by": lowest_intact - Eph[g], "breaks": int(nb[g]), "broken_chains": info["broken"]})
        show(rows, key="broken_below_intact")
        print(f"broken chains over all {len(below)} states below the intact ground: {dict(sorted(tally.items()))} | number of breaks: {dict(sorted(nb_tally.items()))}")
        print(f"largest gap below the intact ground = {lowest_intact - Emin:.6g} ideal units = {(lowest_intact - Emin) / abs(JF):.4f} x JF")
        record("ideal_physical_enumeration", {"ground_energy": Emin, "n_ground_states": len(ground), "ground_breaks": nb[ground],
                                              "lowest_intact": lowest_intact, "lowest_broken": lowest_broken, "broken_below_intact_ground": len(below),
                                              "broken_chain_tally": dict(tally), "n_intact": int(intact.sum()), "n_total": 1 << N, "n_chain_couplers": n_chain})
        chain_strength_scan(dec, (0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0, 4.0), "ideal Hamiltonian")
        del Eph

    # ---- local field bound ----------------------------------------------------------------------------------
    sub("local field bound per qubit: |h_u| + sum |J_uv| over problem couplers (compare with the chain strength)")
    rows_idx = np.asarray(ar.rows); cols_idx = np.asarray(ar.cols)
    Jprob = np.zeros((N, N))
    Jprob[rows_idx[~is_chain], cols_idx[~is_chain]] = np.asarray(ar.J, float)[~is_chain]
    Jprob = Jprob + Jprob.T
    bound = np.abs(np.asarray(ar.h, float)) + np.abs(Jprob).sum(1)
    rows = [{"qubit": int(lab[k]), "owner i": int(own[k]), "|C_i|": len(chains[own[k]]), "h_P": ar.h[k], "bound": bound[k], "JF": JF, "bound / JF": bound[k] / JF}
            for k in np.argsort(-bound)[:5]]
    show(rows, key="local_field_bound")
    print("flipping one qubit changes the problem energy by at most 2 * bound and costs 2 JF per chain neighbour it leaves behind")

    # ---- tracing tables -------------------------------------------------------------------------------------
    sub("trace thread 1: field of every bit through the stages")
    rows = []
    for i in range(n):
        qubits = sorted(int(u) for u in chains[i])
        a_i = S["a"][i]
        rows.append({"i": i, "asset": rows_b[i]["owner"], "w_MW": w[i], "c_i w_i": cc[i] * w[i], "a_i": a_i, "a_balance": a_i - cc[i] * w[i],
                     "price share of a_i %": 100 * cc[i] * w[i] / abs(a_i), "h_L": hL[i], "price part of h_L": w[i] * cc[i] / 2,
                     "price share of h_L %": 100 * (w[i] * cc[i] / 2) / hL[i], "qubits": qubits, "h_P each": hL[i] / len(qubits)})
    show(rows, key="trace_fields")

    sub("trace thread 2: coupling of every logical pair through the stages")
    rows = []
    for i in range(n):
        for j in range(i + 1, n):
            edges = E_ij.get((i, j), [])
            rows.append({"i": i, "j": j, "w_i": w[i], "w_j": w[j], "q_ij": S["Q"][i, j], "J_L": JL[i, j], "n": len(edges),
                         "J_P each": JL[i, j] / len(edges) if edges else None})
    show(rows, key="trace_couplings")

    sub("trace thread 3: energy of the ground and second-best state at every stage")
    ranked = np.argsort(E)
    rows = []
    for tag, idx in (("ground", int(ranked[0])), ("second", int(ranked[1]))):
        b = ((idx >> np.arange(n)) & 1).astype(float)
        s = 2 * b - 1
        fields, problem, chain = phys_parts(ar, S, idx)
        cost = S["DEC"].iloc[idx]["cost"] if "DEC" in S else None
        rows.append({"state": tag, "idx": idx, "original_cost": cost,
                     "QUBO_const": S["E0"], "QUBO_linear": S["a"] @ b, "QUBO_pair": b @ S["Q"] @ b, "QUBO_total": E[idx],
                     "Ising_const": E0I, "Ising_linear": hL @ s, "Ising_pair": s @ JL @ s, "Ising_total": E0I + hL @ s + s @ JL @ s,
                     "embedded_fields": fields, "embedded_problem": problem, "embedded_chain": chain, "embedded_total": fields + problem + chain,
                     "recovered_logical": fields + problem + chain + E0I - chain})
    show(rows, key="trace_energy")
    gaps = {"QUBO": rows[1]["QUBO_total"] - rows[0]["QUBO_total"], "Ising": rows[1]["Ising_total"] - rows[0]["Ising_total"],
            "embedded": rows[1]["embedded_total"] - rows[0]["embedded_total"]}
    print("gap second - ground:", gaps)
    check("gap between the two best states is the same in QUBO, Ising and embedded form", np.allclose(list(gaps.values()), gaps["QUBO"]), gaps)
    check("embedded energy + E0_I - chain term == logical energy (ground state)", np.isclose(rows[0]["recovered_logical"], E[int(ranked[0])]), "")
    record("trace_energy_gaps", gaps)

###############################################################################################################
# REPORT DATA, SECTION VII (a): scaling, DAC, effective logical model, programmed landscape, ICE
###############################################################################################################
def report_hardware(net, fm, S):
    banner("REPORT DATA, SECTION VII: scaling, DAC, effective logical model, programmed landscape, ICE")
    hw, ar, prog, scaled = S["hw"], S["ar"], S["prog"], S["scaled"]
    is_chain, own, lab, alpha, JF = S["is_chain"], S["own"], S["lab"], S["alpha"], S["JF"]
    hQ, JQ, hL, JL, E0I, E, E_ij = S["hQ"], S["JQ"], S["hL"], S["JL"], S["E0I"], S["E"], S["E_ij"]
    cjr, step_h, step_j, step_c, n, order = S["cjr"], S["step_h"], S["step_j"], S["step_chain"], S["n"], S["order"]
    N = len(lab)
    ar_J = np.asarray(ar.J, float); ar_h = np.asarray(ar.h, float)

    # ---- hardware limits ------------------------------------------------------------------------------------
    sub("hardware limits and settings")
    print(f"h range {hw.h_range} | problem J range {hw.j_range} | extended J range (chain couplers) {cjr} | DAC bits {DAC_BITS} | ICE sigma_h, sigma_J = {ICE_H}, {ICE_J}")
    print(f"DAC steps = (range width) / 2^bits: h {step_h} | problem J {step_j} | chain J {step_c} (the chain couplers are quantised on the extended range)")

    # ---- alpha limits and usage -----------------------------------------------------------------------------
    sub("candidate scale factors and the share of each range used after scaling")
    largest = {"h": np.abs(ar_h).max(), "problem J": np.abs(ar_J[~is_chain]).max(), "chain": np.abs(ar_J[is_chain]).max()}
    ranges = {"h": hw.h_range[1], "problem J": hw.j_range[1], "chain": abs(cjr[0])}
    rows = []
    for k in ("h", "problem J", "chain"):
        rows.append({"constraint": k, "range": ranges[k], "largest": largest[k], "alpha_limit": ranges[k] / largest[k],
                     "used_after_scaling": alpha * largest[k], "used_%": 100 * alpha * largest[k] / ranges[k]})
    show(rows, fmt=".8g", key="alpha_usage")
    print(f"alpha = {alpha:.10g} = 1/{1 / alpha:.6g}")

    sub("unit dictionary: hardware quantity -> Ising / EUR units (divide by alpha)")
    show([{"quantity": "DAC step, problem couplings", "programmed": step_j, "ising": step_j / alpha},
          {"quantity": "DAC step, chain couplings", "programmed": step_c, "ising": step_c / alpha},
          {"quantity": "DAC step, fields", "programmed": step_h, "ising": step_h / alpha},
          {"quantity": "ICE sigma_h", "programmed": ICE_H, "ising": ICE_H / alpha},
          {"quantity": "ICE sigma_J", "programmed": ICE_J, "ising": ICE_J / alpha}], key="unit_dictionary")

    # ---- quantiser behaviour --------------------------------------------------------------------------------
    sub("quantiser: programmed value == step * round-half-even(scaled / step), with the step of its own range")
    qh = step_h * np.round(np.asarray(scaled.h, float) / step_h)
    qJ = np.where(is_chain, step_c * np.round(np.asarray(scaled.J, float) / step_c), step_j * np.round(np.asarray(scaled.J, float) / step_j))
    check("programmed h == step_h * round(h_S / step_h)", np.allclose(qh, prog.h), f"max diff {np.abs(qh - prog.h).max():.3g}")
    check("programmed J == step * round(J_S / step) (step_j for problem couplers, step_chain for chain couplers)", np.allclose(qJ, prog.J), f"max diff {np.abs(qJ - prog.J).max():.3g}")

    ratio = np.asarray(scaled.J, float) / step_j
    ties = [k for k in range(len(ratio)) if not is_chain[k] and abs((ratio[k] - np.floor(ratio[k])) - 0.5) < 1e-9]
    print("problem couplers exactly half-way between two grid points (J_P, J_S/step, programmed steps):")
    show([{"J_P": ar_J[k], "J_S/step": ratio[k], "programmed_steps": prog.J[k] / step_j} for k in ties])
    record("rounding_ties", [{"J_P": ar_J[k], "ratio": ratio[k], "steps": prog.J[k] / step_j} for k in ties])

    kc = int(np.where(is_chain)[0][0])
    print(f"chain coupler: J_S = {scaled.J[kc]:.8g} | J_S / step_chain = {scaled.J[kc] / step_c:.6g} | rounds to {np.round(scaled.J[kc] / step_c):g} steps -> J_Q = {prog.J[kc]:.8g} "
          f"(= {prog.J[kc] / step_j:.6g} problem-coupler steps, a coincidence of the two grids)")

    # ---- fields ---------------------------------------------------------------------------------------------
    sub("fields h_P -> h_S -> h_Q, grouped by value; error in Ising units")
    rows = []
    for val in sorted(set(np.round(ar_h, 6)), reverse=True):
        ks = [k for k in range(N) if np.isclose(ar_h[k], val)]
        k0 = ks[0]
        rows.append({"qubits": [int(lab[k]) for k in ks], "h_P": val, "h_S": scaled.h[k0], "h_Q": prog.h[k0],
                     "steps": prog.h[k0] / step_h, "error_ising": (prog.h[k0] - scaled.h[k0]) / alpha})
    show(rows, fmt=".8g", key="dac_fields")

    # ---- problem couplers -----------------------------------------------------------------------------------
    sub("problem couplers J_P -> J_S -> J_Q, tallied by value")
    prob = np.where(~is_chain)[0]
    rows = []
    for val in sorted(set(np.round(ar_J[prob], 6)), reverse=True):
        ks = [k for k in prob if np.isclose(ar_J[k], val)]
        k0 = ks[0]
        rows.append({"J_P": val, "J_S": scaled.J[k0], "J_Q": prog.J[k0], "steps": prog.J[k0] / step_j,
                     "error_ising": (prog.J[k0] - scaled.J[k0]) / alpha, "count": len(ks)})
    show(rows, fmt=".8g", key="dac_couplers")

    zeroed_prob = int(((prog.J == 0) & (ar_J != 0) & ~is_chain).sum())
    zeroed_h = int(((prog.h == 0) & (ar_h != 0)).sum())
    err_J = np.abs(np.asarray(prog.J, float) - np.asarray(scaled.J, float))[~is_chain]
    print(f"problem couplers {len(prob)} (tally sums to {sum(r['count'] for r in rows)}) | zeroed {zeroed_prob} | zeroed fields {zeroed_h} of {int((ar_h != 0).sum())}")
    print(f"largest coupler rounding error = {err_J.max():.6g} programmed = {err_J.max() / alpha:.6g} Ising | out-of-range couplers: {int((np.abs(prog.J[~is_chain]) > hw.j_range[1] + 1e-12).sum())}")
    check("coupler tally covers all problem couplers", sum(r["count"] for r in rows) == len(prob), f"{len(prob)}")
    record("dac_summary", {"zeroed_problem_couplers": zeroed_prob, "zeroed_fields": zeroed_h, "max_coupler_error_prog": err_J.max(),
                           "max_coupler_error_ising": err_J.max() / alpha})

    sub("chain couplers")
    chain_J = np.unique(np.round(np.asarray(prog.J, float)[is_chain], 9))
    print(f"JF = {JF:.6g} -> JF alpha = {JF * alpha:.6g} -> programmed {chain_J.tolist()} ({(chain_J / step_c).tolist()} chain-grid steps) "
          f"-> Ising {(chain_J / alpha).tolist()} | relative change {100 * (abs(chain_J[0]) / alpha / JF - 1):+.3f}%")
    nz_prog = np.concatenate([np.abs(np.asarray(prog.h, float)[prog.h != 0]), np.abs(np.asarray(prog.J, float)[prog.J != 0])])
    nz_prog_J = np.abs(np.asarray(prog.J, float)[prog.J != 0])
    print(f"programmed dynamic range: couplings only {nz_prog_J.max() / nz_prog_J.min():.5g} | fields and couplings {nz_prog.max() / nz_prog.min():.5g}")

    # ---- effective logical model ----------------------------------------------------------------------------
    sub("effective logical fields of the programmed model (chains intact)")
    show([{"i": i, "h_L": hL[i], "alpha h_L": alpha * hL[i], "h_eff": hQ[i], "h_eff in Ising units": hQ[i] / alpha, "vanishes": bool(hQ[i] == 0)} for i in range(n)], key="effective_fields")
    print(f"effective fields that vanish: {int((hQ == 0).sum())} of {n}")

    sub("effective logical couplings of the programmed model (chains intact)")
    rows, erased, grown = [], [], []
    for i in range(n):
        for j in range(i + 1, n):
            if JL[i, j] == 0:
                continue
            eff = JQ[i, j] / alpha
            status = "erased" if JQ[i, j] == 0 else ("grown" if eff > JL[i, j] + 1e-9 else ("shrunk" if eff < JL[i, j] - 1e-9 else "same"))
            rows.append({"i": i, "j": j, "J_L": JL[i, j], "J_eff_ising": eff, "n_couplers": len(E_ij[(i, j)]), "status": status})
            if status == "erased": erased.append((i, j))
            if status == "grown": grown.append((i, j))
    show(rows, key="effective_couplings")
    zeroed_in_erased = sum(sum(1 for u, v in E_ij[p] if prog.J[[k for k in range(len(prog.J)) if {int(lab[prog.rows[k]]), int(lab[prog.cols[k]])} == {int(u), int(v)}][0]] == 0) for p in erased)
    print(f"erased pairs ({len(erased)}): {erased}")
    print(f"grown pairs ({len(grown)}): {grown}")
    print(f"zeroed couplers that sit in erased pairs: {zeroed_in_erased} of {zeroed_prob}")
    record("effective_summary", {"erased": erased, "grown": grown, "zeroed_in_erased_pairs": zeroed_in_erased})

    # ---- programmed landscape -------------------------------------------------------------------------------
    if "Ep" in S:
        sub("programmed landscape: ten lowest states with their dispatch")
        Ep, gi, gp = S["Ep"], S["gi"], S["gp"]
        rows = []
        for r, i in enumerate(np.argsort(Ep)[:10]):
            rec = decode_idx(fm, net, order, int(i))
            rows.append({"prog_rank": r, "idx": int(i), "E_prog": Ep[i], "ideal_rank": int((E < E[i]).sum()), **rec})
        show(rows, key="programmed_ladder_dispatch")

        sub("energy of the ideal ground state and of the programmed ground state in scaled units")
        rows = []
        for tag, idx in (("ideal ground", gi), ("programmed ground", gp)):
            rows.append({"state": tag, "idx": idx, "E_qubo": E[idx], "alpha (E_qubo - E0_I)": alpha * (E[idx] - E0I), "E_prog": Ep[idx],
                         "E_prog - alpha (E_qubo - E0_I)": Ep[idx] - alpha * (E[idx] - E0I)})
        show(rows, fmt=".6g", key="scaled_energies")
        ranked = np.argsort(E)
        print(f"gap best - second best: {E[ranked[1]] - E[ranked[0]]:g} EUR = {alpha * (E[ranked[1]] - E[ranked[0]]):.6g} programmed")

    # ---- ICE ------------------------------------------------------------------------------------------------
    if "ice" in S:
        sub("ICE: ground state of the noisy logical model over the programming cycles")
        ice = S["ice"]
        rows = []
        for tag, k in (("equals the programmed ground", ice["hit_prog"]), ("is feasible", ice["feasible"]), ("equals the ideal ground", ice["hit_ideal"])):
            lo, hi = wilson(k, ice["K"])
            rows.append({"event": tag, "count": k, "of": ice["K"], "percent": 100 * k / ice["K"], "wilson_lo": lo, "wilson_hi": hi})
        show(rows, key="ice_counts")
        print(f"sigma_J / step_J = {ICE_J / step_j:.4f} | smallest surviving |J_Q| / sigma_J = {nz_prog_J.min() / ICE_J:.4g}")

    sub("how ICE is applied by the emulator (s2_mapping.add_ice_noise, read from the code and exercised here)")
    rng = np.random.default_rng(5)
    reps = 4000
    dh = np.array([add_ice_noise(prog, ICE_H, ICE_J, rng, is_chain=is_chain).h - prog.h for _ in range(reps)])
    dJ = np.array([add_ice_noise(prog, ICE_H, ICE_J, rng, is_chain=is_chain).J - prog.J for _ in range(reps)])
    zero_h = (np.asarray(prog.h) == 0)
    zero_J = (np.asarray(prog.J) == 0)
    print(f"std of the added error: fields {dh.std():.5f} (zeroed fields {dh[:, zero_h].std():.5f}) | couplers {dJ.std():.5f} "
          f"(zeroed couplers {dJ[:, zero_J].std():.5f}, chain couplers {dJ[:, is_chain].std():.5f})")
    print(f"mean of the added error: fields {dh.mean():.5f} | couplers {dJ.mean():.5f} | correlation between two different couplers {np.corrcoef(dJ[:, 0], dJ[:, 1])[0, 1]:+.4f}")
    check("ICE: independent zero-mean errors of the nominal size on fields and couplers (also on zeroed and chain coefficients)",
          abs(dh.std() - ICE_H) < 2e-3 and abs(dJ.std() - ICE_J) < 2e-3 and abs(dh[:, zero_h].std() - ICE_H) < 3e-3 and abs(dJ[:, is_chain].std() - ICE_J) < 3e-3
          and abs(np.corrcoef(dJ[:, 0], dJ[:, 1])[0, 1]) < 0.05, "")

###############################################################################################################
# STAGE 4: samplers
###############################################################################################################
def physical_enumeration(S, coeffs=None):
    """(energies, breaks, logical code) of all 2^N physical states of the programmed (default) or a given Hamiltonian."""
    coeffs = S["prog"] if coeffs is None else coeffs
    dec = physical_decomposition(S, coeffs)
    return dec["Enc"] + dec["chain_value"] * dec["Cs"], dec["nb"], dec["code"]

def score(ss, S, label, stage):
    order, n = S["order"], S["n"]; v = list(ss.variables); X = ss.record.sample[:, [v.index(b) for b in order]].astype(np.int64)
    wt = ss.record.num_occurrences; codes = (X << np.arange(n)).sum(1)
    feas = S["feas"][codes] if "feas" in S else np.array([decode_idx(S["fm"], S["net"], order, int(c))["feasible"] for c in codes])
    N = int(wt.sum()); k = int(wt[feas].sum()); lo, hi = wilson(k, N)
    return {"config": label, "stage": stage, "reads": N, "feasible_%": round(100 * k / N, 2), "CI95": f"{lo}-{hi}",
            "ground_%": round(100 * wt[codes == S.get("ground", -1)].sum() / N, 2), "mean_E": float((S["E"][codes] * wt).sum() / N) if "E" in S else None,
            "feasible_n": k, "ground_n": int(wt[codes == S.get("ground", -1)].sum()),
            "mean_decoded_cost": float((S["DEC"]["cost"].to_numpy()[codes] * wt).sum() / N) if "DEC" in S else None}

def config_summary(S, run):
    """Everything measured on one sampled run: physical reads (chain breaks, programmed energy), resolved reads and descended reads."""
    r = run["r"]
    ground, gp = S.get("ground", -1), S.get("gp", -2)
    codes_raw, w_raw = sampleset_codes(r.raw_sampleset, S)
    codes_fin, w_fin = sampleset_codes(r.sampleset, S)
    X, broken, pcode, E_prog = physical_read_stats(S, r.target_sampleset)

    intact = ~broken.any(1)
    n_int = max(int(intact.sum()), 1)
    out = {"reads": int(len(codes_raw)), "weights_all_one": bool(np.all(w_raw == 1)),
           "chain_break_alignment_ok": bool(np.allclose(np.asarray(r.raw_sampleset.record["chain_break_fraction"], float), broken.mean(1))),
           "P_intact": float(intact.mean()), "E_break_fraction": float(broken.mean()),
           "P_feasible_given_intact": float(S["feas"][pcode[intact]].mean()) if intact.any() else float("nan"),
           "P_logical_ground_given_intact": float((pcode[intact] == ground).sum() / n_int),
           "P_programmed_ground_given_intact": float((pcode[intact] == gp).sum() / n_int),
           "mean_E_prog": float(E_prog.mean()), "mean_E_prog_given_intact": float(E_prog[intact].mean()) if intact.any() else float("nan"),
           "per_chain_break_rate": broken.mean(0).tolist(),
           "feasible_raw_pct": float(100 * S["feas"][codes_raw].mean()), "feasible_final_pct": float(100 * S["feas"][codes_fin].mean()),
           "mean_E_raw": float(S["E"][codes_raw].mean()), "mean_E_final": float(S["E"][codes_fin].mean()),
           "mean_cost_raw": float(S["DEC"]["cost"].to_numpy()[codes_raw].mean()), "mean_cost_final": float(S["DEC"]["cost"].to_numpy()[codes_fin].mean()),
           "ground_raw_n": int((codes_raw == ground).sum()), "ground_final_n": int((codes_fin == ground).sum())}
    run.update(codes_raw=codes_raw, codes_final=codes_fin, X=X, broken=broken, pcode=pcode, E_prog=E_prog, summary=out)
    return out

def stage4(net, fm, bqm, S):
    banner("STAGE 4: SAMPLERS -- what the emulated annealer does with the programmed Hamiltonian")
    hw, emu = S["hw"], S["emu_probe"]; prov = emu.provenance(); alpha = S["alpha"]
    print("""
 SAFreezeout ('sa'): the quantum anneal is replaced by classical Metropolis sweeps from beta_hot to beta_eff over num_sweeps.
   * beta_eff = (B(s*)/2) / kT, kT = kB*T (kB/h = 20.8366 GHz/K); s* = freeze point (UNCALIBRATED default 0.6); A(s) is not used.
   * the programmed energies are dimensionless, so the Boltzmann weight is exp(-beta_eff * E_programmed).
   * each programming cycle (reads_per_programming reads) draws fresh ICE noise on h, J (and an optional spin-reversal gauge).
   * after sampling: chain resolution (majority vote), optional greedy descent on the logical model.
   * 'pt' (parallel tempering) equilibrates to exp(-beta E); the plain anneal does NOT equilibrate (known double-well test).""")
    try:
        sched = Schedule.from_csv(); T = prov["hardware"]["temperature_used_by_beta_mk"]; rows = []
        for s in np.linspace(0, 1, 11):
            A, B = sched.at(float(s)); rows.append({"s": s, "A_GHz": A, "B_GHz": B, "beta_eff(s)": beta_eff(B, T)})
        sub(f"annealing schedule (T = {T} mK)"); show(rows, key="schedule")
    except Exception as e:
        print("schedule table skipped:", type(e).__name__, e)
    sub("sampler settings and thermal scales actually used"); print(json.dumps(prov.get("sampler"), indent=1, default=str))
    beta = float(prov["sampler"]["beta_nominal"]); print(f"beta_eff = {beta:.6g} | kT_P = {1 / beta:.6g} | kT_QUBO = 1/(beta alpha) = {1 / (beta * alpha):.6g}")
    print("thermal_resolution diagnostic:", json.dumps(S.get("probe_info"), default=str))
    S["beta_eff"] = beta
    if len(S["lab"]) <= 24:
        sub(f"EXACT Boltzmann distribution of the programmed Hamiltonian (all 2^{len(S['lab'])} physical states, no sampler)")
        dec = physical_decomposition(S, S["prog"])
        S["dec_prog"] = dec
        E = dec["Enc"] + dec["chain_value"] * dec["Cs"]
        nb, code = dec["nb"], dec["code"]
        S["Eph"], S["nbph"], S["codeph"] = E, nb, code
        g = int(np.argmin(E))
        print(f"physical ground state: E = {E[g]:.6g}, chain breaks = {int(nb[g])}, logical code = {int(code[g])}" + (f", feasible = {bool(S['feas'][code[g]])}" if code[g] >= 0 and 'feas' in S else ""))
        rows = []
        for f in (np.inf, 4, 2, 1, 0.5, 0.25, 0.125):
            b = np.inf if f == np.inf else beta * f; w = np.exp(-(0 if f == np.inf else b) * (E - E.min())) if f != np.inf else (E == E.min()).astype(float)
            Z = w.sum(); ok = code >= 0; wi = w[ok]
            pf = w[ok & (S["feas"][np.where(ok, code, 0)] if "feas" in S else True)].sum() / wi.sum() if wi.sum() > 0 else np.nan
            rows.append({"beta/beta_eff": f, "kT_QUBO": 0 if f == np.inf else 1 / (b * alpha), "P(all chains intact)": wi.sum() / Z, "E[break fraction]": (w * nb).sum() / Z / S["n"],
                         "P(feasible | intact)": pf, "P(logical ground | intact)": w[ok & (code == S.get("ground", -2))].sum() / wi.sum() if wi.sum() > 0 else np.nan,
                         "P(programmed ground | intact)": w[ok & (code == S.get("gp", -3))].sum() / wi.sum() if wi.sum() > 0 else np.nan,
                         "E[E_prog]": (w * E).sum() / Z, "E[E_prog | intact]": (w[ok] * E[ok]).sum() / wi.sum() if wi.sum() > 0 else np.nan})
        show(rows, fmt=".5g", key="exact_boltzmann")
        S["exact_rows"] = rows
    sub(f"sampled runs ({N_READS} reads each; one run = noise of order +-1-2 points, see CI)")
    cfgs = [("ideal numbers: DAC 20 bit, ICE 0", dict(dac_bits=20, ice_sigma_h=0.0, ice_sigma_j=0.0)),
            ("VALIDATION vs exact table: DAC5, ICE 0", dict(ice_sigma_h=0.0, ice_sigma_j=0.0)),
            ("nominal: DAC5 + ICE", dict()),
            ("nominal, PT sampler", dict(sampler_kwargs={"num_sweeps": NUM_SWEEPS, "method": "pt"}))]
    cfgs += [(f"nominal, beta x {f}", dict(sampler_kwargs={"num_sweeps": NUM_SWEEPS, "beta_override": beta * f})) for f in (0.25, 0.5, 2, 4)]
    cfgs += [("VALIDATION: DAC5, ICE 0, PT", dict(ice_sigma_h=0.0, ice_sigma_j=0.0, sampler_kwargs={"num_sweeps": NUM_SWEEPS, "method": "pt"})),
             ("VALIDATION: DAC5, ICE 0, 20000 sweeps", dict(ice_sigma_h=0.0, ice_sigma_j=0.0, sampler_kwargs={"num_sweeps": 20 * NUM_SWEEPS}))]
    out = []
    S["runs"] = {}
    for name, kw in cfgs:
        args = dict(hardware=hw, sampler="sa", sampler_kwargs={"num_sweeps": NUM_SWEEPS}, dac_bits=DAC_BITS, ice_sigma_h=ICE_H, ice_sigma_j=ICE_J, seed=SEED); args.update(kw)
        qpu = EmulatedQPU(**args)
        r = qpu.sample(logical_bqm=bqm, embedding=S["emb"], num_reads=N_READS, reads_per_programming=100, chain_break_method="majority", postprocess="logical", keep_target=True)
        S["runs"][name] = {"r": r, "qpu": qpu, "kwargs": kw}
        cb = (r.info.get("chain_breaks") or {}).get("raw_mean")
        for stg, ss in (("raw", r.raw_sampleset), ("+logical descent", r.sampleset)):
            row = score(ss, S, name, stg); row["chain_break_%"] = None if cb is None or stg != "raw" else round(100 * cb, 2); out.append(row)
    show(out, key="sampler_runs")
    for name, run in S["runs"].items():
        config_summary(S, run)

###############################################################################################################
# REPORT DATA, SECTION VII (b): thermal scales and the programmed physical ground states
###############################################################################################################
def report_thermal(net, fm, S):
    banner("REPORT DATA, SECTION VII: thermal scales, energy comparison, programmed physical ground states")
    alpha, lam, prec = S["alpha"], fm.lambda_balance, fm.mw_precision
    prog, scaled, is_chain, lab, own = S["prog"], S["scaled"], S["is_chain"], S["lab"], S["own"]
    E, n = S["E"], S["n"]
    step_h, step_j, step_c = S["step_h"], S["step_j"], S["step_chain"]

    # ---- temperature chain ----------------------------------------------------------------------------------
    prov = S["emu_probe"].provenance()
    T_mk = prov["hardware"]["temperature_used_by_beta_mk"]
    s_star = prov["sampler"]["freeze_s"]
    beta_nominal = float(prov["sampler"]["beta_nominal"])

    kT_ghz = KB_OVER_H_GHZ_PER_K * T_mk / 1000.0
    sub("temperature chain: T -> kT (GHz) -> beta_eff -> kT in programmed and in Ising / EUR units")
    try:
        A_s, B_s = Schedule.from_csv().at(float(s_star))
        beta_own = beta_eff(B_s, T_mk)
        print(f"T = {T_mk} mK | kB T / h = {kT_ghz:.6g} GHz | s* = {s_star} | A(s*) = {A_s:.6g} GHz | B(s*) = {B_s:.6g} GHz")
        print(f"beta_eff = (B/2) / kT = {beta_own:.6g} | sampler beta_nominal = {beta_nominal:.6g}")
        check("own beta_eff == sampler beta_nominal", np.isclose(beta_own, beta_nominal, rtol=1e-6), f"{beta_own:.6g} vs {beta_nominal:.6g}")
    except Exception as e:
        print("schedule lookup skipped:", type(e).__name__, e)

    kT_P = 1.0 / beta_nominal
    kT_ising = kT_P / alpha
    print(f"kT_P = {kT_P:.6g} programmed | kT_QUBO = kT_P / alpha = {kT_ising:.6g} EUR")
    record("temperature", {"T_mK": T_mk, "kT_GHz": kT_ghz, "s_star": s_star, "beta_eff": beta_nominal, "kT_P": kT_P, "kT_QUBO": kT_ising})

    # ---- energy scales --------------------------------------------------------------------------------------
    sub("energy scales next to the thermal energy")
    ranked = np.argsort(E)
    gap_second = float(E[ranked[1]] - E[ranked[0]])
    gap_infeasible = None
    if "DEC" in S:
        infeasible = S["DEC"][~S["DEC"]["feasible"]]
        gap_infeasible = float(E[int(infeasible["E"].idxmin())] - E[ranked[0]])
    max_dac_err = float(np.abs(np.asarray(prog.J, float) - np.asarray(scaled.J, float))[~is_chain].max() / alpha)
    chain_value = float(np.abs(np.asarray(prog.J, float)[is_chain]).max())
    span20 = float(E[ranked[19]] - E[ranked[0]])

    scales = [("gap best - second best", gap_second), ("ICE standard deviation", ICE_J / alpha), ("penalty of a one-step imbalance (lam step^2)", lam * prec ** 2),
              ("largest DAC rounding error, couplings", max_dac_err), ("gap to the lowest infeasible state", gap_infeasible),
              ("DAC step, problem couplings", step_j / alpha), ("DAC step, chain couplings", step_c / alpha), ("DAC step, fields", step_h / alpha),
              ("energy of one broken chain coupler, 2 |J_Q|", 2 * chain_value / alpha)]
    rows = [{"quantity": name, "programmed": None if v is None else v * alpha, "ising_EUR": v, "in_kT": None if v is None else v / kT_ising} for name, v in scales]
    rows.append({"quantity": "kT", "programmed": kT_P, "ising_EUR": kT_ising, "in_kT": 1.0})
    show(rows, key="energy_scales")
    print(f"span of the 20 lowest states = {span20:g} EUR -> Boltzmann weight ratio exp(span / kT) = {np.exp(span20 / kT_ising):.4g}")
    record("ladder_span", {"span20_EUR": span20, "weight_ratio": np.exp(span20 / kT_ising)})

    # ---- programmed physical ground states ------------------------------------------------------------------
    if "Eph" in S:
        sub("ground states of the programmed physical Hamiltonian (exact enumeration)")
        Eph, nb, code = S["Eph"], S["nbph"], S["codeph"]
        Emin = Eph.min()
        tol_e = 1e-9 * max(1.0, abs(Emin))
        ground = np.where(Eph <= Emin + tol_e)[0]

        rows = []
        for g in ground[:20]:
            c = int(code[g])
            rows.append({"physical_index": int(g), "breaks": int(nb[g]), "broken_chains": physical_state_info(S, g)["broken"], "logical_code": c,
                         "feasible": bool(S["feas"][c]) if c >= 0 and "feas" in S else None})
        show(rows, key="programmed_ground_states")

        intact_share = float((nb[ground] == 0).mean())
        break_fraction = float(nb[ground].mean() / n)
        print(f"E_min = {Emin:.6g} | {len(ground)} ground state(s) | share intact {intact_share:.4f} | mean break fraction {break_fraction:.4f}")
        print("(a ground level with one intact and two single-break states would give 0.3333 and 0.0556)")
        record("programmed_ground_level", {"E_min": Emin, "n_states": len(ground), "intact_share": intact_share, "mean_break_fraction": break_fraction})

        intact = code >= 0
        lowest_intact = Eph[intact].min()
        print(f"broken states below the intact ground of the programmed Hamiltonian: {int((Eph[~intact] < lowest_intact - tol_e).sum())}")
        chain_strength_scan(S["dec_prog"], (0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0), "programmed Hamiltonian")

        sub("local field bound per qubit of the programmed model (problem couplers only)")
        N = len(lab)
        rows_idx, cols_idx = np.asarray(prog.rows), np.asarray(prog.cols)
        Jp = np.zeros((N, N))
        Jp[rows_idx[~is_chain], cols_idx[~is_chain]] = np.asarray(prog.J, float)[~is_chain]
        Jp = Jp + Jp.T
        bound = np.abs(np.asarray(prog.h, float)) + np.abs(Jp).sum(1)
        show([{"qubit": int(lab[k]), "owner i": int(own[k]), "h_Q": prog.h[k], "bound": bound[k], "chain |J_Q|": chain_value, "bound / chain": bound[k] / chain_value}
              for k in np.argsort(-bound)[:5]], key="programmed_local_field")

    # ---- one number through every step ----------------------------------------------------------------------
    sub("one qubit through every step: the qubit with the largest ideal field")
    k = int(np.argmax(np.abs(np.asarray(S["ar"].h, float))))
    ratio = scaled.h[k] / step_h
    print(f"qubit {int(lab[k])}: h_P = {S['ar'].h[k]:.6g} -> h_S = {scaled.h[k]:.8g} -> h_S / step = {ratio:.6g} -> round = {np.round(ratio):g} -> h_Q = {prog.h[k]:.6g} "
          f"-> Ising {prog.h[k] / alpha:.6g} (error {(prog.h[k] - scaled.h[k]) / alpha:+.6g})")
    kc = int(np.where(is_chain)[0][0])
    print(f"a chain coupler: J = {-S['JF']:.6g} -> J_S = {scaled.J[kc]:.8g} -> J_S / chain step = {scaled.J[kc] / step_c:.6g} -> round = {np.round(scaled.J[kc] / step_c):g} -> J_Q = {prog.J[kc]:.6g} -> Ising {prog.J[kc] / alpha:.6g}")

###############################################################################################################
# REPORT DATA, SECTION VIII: sampler settings, schedule, raw output, comparison with the exact distribution
###############################################################################################################
def equilibrium_check(S, run, beta):
    """Compares the physical reads of a noise-free run with the exact Boltzmann distribution of the programmed Hamiltonian."""
    E = S["Eph"]
    Emin = E.min()
    p = np.exp(-beta * (E - Emin))
    p /= p.sum()

    mean_ex = float((p * E).sum())
    std_ex = float(np.sqrt(max((p * E * E).sum() - mean_ex ** 2, 0.0)))
    Es = run["E_prog"]

    ground_level = E <= Emin + 1e-9
    edges = np.concatenate([Emin + np.arange(0.0, 10.0001, 0.25), [E.max() + 1.0]])
    pe, _ = np.histogram(E, bins=edges, weights=p)
    pm = np.histogram(Es, bins=edges)[0] / len(Es)

    return {"mean_E_exact": mean_ex, "std_E_exact": std_ex, "mean_E_sampled": float(Es.mean()),
            "z_score_of_mean": float((Es.mean() - mean_ex) / max(std_ex / np.sqrt(len(Es)), 1e-300)),
            "P_ground_level_exact": float(p[ground_level].sum()), "P_ground_level_sampled": float(np.mean(Es <= Emin + 1e-9)),
            "TV_energy_histogram": float(0.5 * np.abs(pe - pm).sum()),
            "TV_noise_floor": float(0.5 * np.sum(np.sqrt(2.0 * pe * (1.0 - pe) / (np.pi * len(Es)))))}

def report_sampling(net, fm, S):
    banner("REPORT DATA, SECTION VIII: sampler settings, annealing schedule, raw output, comparison with the exact distribution")
    alpha, hw, runs = S["alpha"], S["hw"], S["runs"]
    emu = S["emu_probe"]
    prov = emu.provenance()
    sp = prov["sampler"]
    beta, beta_hot, sweeps = float(sp["beta_nominal"]), float(sp["beta_hot"]), int(sp["num_sweeps"])
    nominal = runs["nominal: DAC5 + ICE"]
    step_j, step_h = S["step_j"], S["step_h"]
    chain_value = float(np.abs(np.asarray(S["prog"].J, float)[S["is_chain"]]).max())

    # ---- settings -------------------------------------------------------------------------------------------
    sub("sampler settings of the nominal run")
    info = nominal["r"].info
    settings = [("sampler class / method", f"{sp['class']} / {sp['method']}"), ("sweeps per read", sweeps), ("beta_hot", beta_hot), ("beta_eff", beta),
                ("reads in total", info["num_reads"]), ("reads per programming", info["reads_per_programming"]),
                ("programming cycles", info["run"]["n_programming_cycles"]), ("chain resolution", info["chain_break_method"]),
                ("spin reversal (gauge)", info["spin_reversal"]), ("seed", prov["emulator"]["seed"]), ("temperature [mK] and its source", f"{info['temperature_used_mk']} ({info['temperature_source']})"),
                ("freeze point s*", sp["freeze_s"]), ("freeze point calibrated?", not sp.get("uncalibrated_defaults", True))]
    show([{"setting": k, "value": v} for k, v in settings], key="sampler_settings")
    check("reads / reads per programming == programming cycles", info["num_reads"] / info["reads_per_programming"] == info["run"]["n_programming_cycles"], "")

    # ---- what neal does with the beta range -----------------------------------------------------------------
    sub("the annealing schedule that the SA back-end actually uses (neal info on the programmed model)")
    try:
        try:
            from dwave.samplers import SimulatedAnnealingSampler
        except ImportError:
            from neal import SimulatedAnnealingSampler
        beta_range = (min(beta_hot, beta / 10.0), beta)
        probe = SimulatedAnnealingSampler().sample(S["prog"].to_bqm(), num_reads=5, num_sweeps=sweeps, beta_range=beta_range, seed=1)
        print("neal info:", json.dumps(dict(probe.info), default=str))
        kind = str(probe.info.get("beta_schedule_type", "unknown"))
        if kind == "geometric":
            ladder = np.geomspace(beta_range[0], beta_range[1], sweeps)
            rows = [{"sweep": k, "beta": ladder[k], "kT_QUBO_EUR": 1.0 / (ladder[k] * alpha)} for k in (0, sweeps // 4, sweeps // 2, 3 * sweeps // 4, sweeps - 1)]
            show(rows, key="beta_ladder")
        record("neal_info", dict(probe.info))
    except Exception as e:
        print("neal probe skipped:", type(e).__name__, e)

    # ---- acceptance probabilities ---------------------------------------------------------------------------
    sub("Metropolis acceptance probability exp(-beta dE) of an uphill move, at the start and at the end of the anneal")
    moves = [("one DAC step of a problem coupling", step_j), ("one DAC step of a field", step_h),
             ("chain coupler part of a one-qubit flip, 2 |J_Q|", 2 * chain_value), ("gap best - second best state (100 EUR)", 100 * alpha)]
    rows = [{"uphill move": name, "dE_programmed": dE, "dE_EUR": dE / alpha, "p_accept at beta_hot": np.exp(-beta_hot * dE), "p_accept at beta_eff": np.exp(-beta * dE)} for name, dE in moves]
    show(rows, fmt=".4g", key="acceptance")
    print(f"thermal energy in EUR: at beta_hot {1 / (beta_hot * alpha):.6g} | at beta_eff {1 / (beta * alpha):.6g}")

    A_s, B_s = Schedule.from_csv().at(float(sp["freeze_s"]))
    print(f"at s* = {sp['freeze_s']}: A = {A_s:.6g} GHz, B = {B_s:.6g} GHz, A / (B/2) = {A_s / (B_s / 2):.4f} | crossing of A and B at s = {sp['schedule']['crossing_s']}")

    # ---- cycles ---------------------------------------------------------------------------------------------
    sub("programming cycles of the nominal run (each cycle = one draw of ICE noise shared by its reads)")
    show(info["run"]["cycles"], key="nominal_cycles")

    sub("probe run (50 reads, one programming cycle): physical energies against the noise-free programmed ground level")
    li = emu.sampler.last_info
    Emin = S["Eph"].min()
    kT_P = 1.0 / beta
    print(f"mean energy {li['mean_energy']:.6g} | min energy {li['min_energy']:.6g} | noise-free ground {Emin:.6g} | mean excess {(li['mean_energy'] - Emin):.6g} = {(li['mean_energy'] - Emin) / kT_P:.4g} kT_P")
    print("(the probe energies are measured on the NOISY Hamiltonian of its cycle, so they can lie below the noise-free ground level)")

    # ---- PT diagnostics -------------------------------------------------------------------------------------
    sub("parallel tempering diagnostics")
    for name, run in runs.items():
        li = run["qpu"].sampler.last_info
        if li.get("method") == "pt":
            acc = li.get("pt_swap_acceptance", [])
            print(f"{name}: replicas {li.get('pt_replicas')} | sweeps {li.get('pt_sweeps')} | beta ladder {li['pt_beta_ladder'][0]:.4g} ... {li['pt_beta_ladder'][-1]:.4g} (geometric) "
                  f"| swap acceptance min {min(acc):.3f} mean {np.mean(acc):.3f} max {max(acc):.3f}")
            record(f"pt_{name}", {"replicas": li.get("pt_replicas"), "swap_acceptance": acc})

    # ---- raw results, extended -----------------------------------------------------------------------------
    sub("raw results of every configuration, extended (all quantities are per read, before any descent)")
    rows = []
    for name, run in runs.items():
        sm = run["summary"]
        rows.append({"config": name, "reads": sm["reads"], "feasible_raw_%": sm["feasible_raw_pct"], "mean_E_raw": sm["mean_E_raw"], "mean_decoded_cost_raw": sm["mean_cost_raw"],
                     "P(intact)": sm["P_intact"], "E[break fraction]": sm["E_break_fraction"], "P(feasible|intact)": sm["P_feasible_given_intact"],
                     "P(logical ground|intact)": sm["P_logical_ground_given_intact"], "P(prog ground|intact)": sm["P_programmed_ground_given_intact"],
                     "mean E_prog": sm["mean_E_prog"], "ground raw n": sm["ground_raw_n"]})
        check(f"{name}: physical rows line up with the resolved rows (chain-break fraction matches) and every row is one read",
              sm["chain_break_alignment_ok"] and sm["weights_all_one"], "")
    show(rows, fmt=".5g", key="raw_results_extended")

    sub("chain-break rate per chain (share of reads in which the chain is broken)")
    show([{"config": name, **{f"chain {i}": v for i, v in enumerate(run["summary"]["per_chain_break_rate"])}} for name, run in runs.items()], fmt=".4f", key="per_chain_breaks")

    # ---- comparison with the exact distribution -------------------------------------------------------------
    exact = {r["beta/beta_eff"]: r for r in S["exact_rows"]}
    ex = exact[1]
    sub("sampled noise-free runs against the EXACT Boltzmann distribution of the programmed Hamiltonian at beta_eff")
    names_cmp = ["VALIDATION vs exact table: DAC5, ICE 0", "VALIDATION: DAC5, ICE 0, PT", "VALIDATION: DAC5, ICE 0, 20000 sweeps"]
    quantities = [("P(all chains intact)", "P_intact"), ("E[break fraction]", "E_break_fraction"), ("P(feasible | intact)", "P_feasible_given_intact"),
                  ("P(logical ground | intact)", "P_logical_ground_given_intact"), ("P(programmed ground | intact)", "P_programmed_ground_given_intact"), ("E[E_prog]", "mean_E_prog"),
                  ("E[E_prog | intact]", "mean_E_prog_given_intact")]
    rows = [{"quantity": q, "exact": ex[q], **{nm: runs[nm]["summary"][key] for nm in names_cmp}} for q, key in quantities]
    show(rows, fmt=".5g", key="sampled_vs_exact")
    print(f"ratio of the exact to the plain-anneal break fraction: {ex['E[break fraction]'] / runs[names_cmp[0]]['summary']['E_break_fraction']:.3f}")

    sub("equilibrium test of the noise-free runs (energy statistics against the exact distribution at beta_eff)")
    rows = []
    for nm in names_cmp:
        eq = equilibrium_check(S, runs[nm], beta)
        rows.append({"config": nm, **eq})
    show(rows, fmt=".5g", key="equilibrium_check")
    plain = rows[0]
    check("hypothesis 'the plain 1000-sweep anneal does not equilibrate': its mean energy differs from the exact mean by more than 3 standard errors",
          abs(plain["z_score_of_mean"]) > 3, f"z = {plain['z_score_of_mean']:.2f}")

    # ---- expected ideal-ground count ------------------------------------------------------------------------
    sub("expected number of ideal-ground reads in one run, if the sampler followed the exact distribution")
    expected_n = N_READS * ex["P(all chains intact)"] * ex["P(logical ground | intact)"]
    print(f"{N_READS} reads x P(intact) {ex['P(all chains intact)']:.5g} x P(logical ground | intact) {ex['P(logical ground | intact)']:.5g} = {expected_n:.4g} reads")
    record("expected_ground_reads", {"reads": N_READS, "expected": expected_n})

    sub("Wilson intervals of the feasible shares of the raw runs")
    show([{"config": name, "feasible_n": int(round(run['summary']['feasible_raw_pct'] * N_READS / 100)), "reads": N_READS,
           "percent": run["summary"]["feasible_raw_pct"], "wilson": wilson(round(run["summary"]["feasible_raw_pct"] * N_READS / 100), N_READS)} for name, run in runs.items()], key="raw_wilson")

###############################################################################################################
# REPORT DATA, SECTION IX: chain resolution, greedy descent, decoding, worked examples, effect on the run
###############################################################################################################
def qubo_flip_deltas(S, X):
    """Energy change of flipping each single bit, for every row of X (rows x n bits, 0/1 floats)."""
    Qs = S["Q"] + S["Q"].T
    return (1 - 2 * X) * (S["a"] + X @ Qs)

def descend_all(S, rank, tol):
    """Steepest descent (lowest-rank bit among exact ties, moves only if it lowers the energy by more than tol) from all 2^n states."""
    n = S["n"]
    X = all_states(n, 0, 1 << n).astype(float)
    for _ in range(10 * n):
        dE = qubo_flip_deltas(S, X)
        best = dE.min(axis=1)
        active = best < -tol
        if not active.any():
            break
        near = dE <= best[:, None] + 1e-9
        pick = np.where(near, rank[None, :], n + 1).argmin(axis=1)
        rows = np.nonzero(active)[0]
        X[rows, pick[rows]] = 1 - X[rows, pick[rows]]
    return (X.astype(np.int64) << np.arange(n)).sum(1)

def descent_path(S, idx, rank, tol):
    """List of the single-bit flips of the steepest descent started at idx."""
    n = S["n"]
    b = ((int(idx) >> np.arange(n)) & 1).astype(float)
    path = []
    for _ in range(10 * n):
        dE = qubo_flip_deltas(S, b[None, :])[0]
        best = dE.min()
        if best >= -tol:
            break
        near = dE <= best + 1e-9
        i = int(np.where(near, rank, n + 1).argmin())
        b[i] = 1 - b[i]
        path.append({"bit": i, "dE": float(dE[i]), "state_after": int((b.astype(np.int64) << np.arange(n)).sum())})
    return path

def feasibility_parts(fm, net, S, idx):
    """The four conditions of the decoder, recomputed: balance, lines, bounds, rebalance of the reference ext_grid."""
    order, R = S["order"], fm.var_registry
    sample = {b: int((int(idx) >> i) & 1) for i, b in enumerate(order)}
    raw = {et: {k: fm._decode_value(reg, sample) for k, reg in R[et].items()} for et in fm._DISPATCH_TYPES}

    D = sum(fm._load_mw.values())
    imbalance = sum(v for et in raw for v in raw[et].values()) - D
    raw_ref = raw["ext_grid"][fm._ref_ext]
    new_ref = raw_ref - imbalance
    ref_reg = R["ext_grid"][fm._ref_ext]
    tol = fm.feasibility_tol_mw if fm.feasibility_tol_mw is not None else fm.mw_precision

    rec = decode_idx(fm, net, order, int(idx))
    parts = {"raw_imbalance_MW": imbalance, "balance_ok": abs(imbalance) <= tol, "lines_ok": rec["line_viol"] <= tol,
             "bounds_ok": all(reg["min"] - 1e-6 <= raw[et][k] <= reg["max"] + 1e-6 for et in raw for k, reg in R[et].items()),
             "rebalanced_ext_MW": new_ref, "rebalance_ok": ref_reg["min"] - 1e-6 <= new_ref <= ref_reg["max"] + 1e-6,
             "cost_raw_dispatch": fm._total_true_cost(raw), "cost_reported": rec["cost"], "feasible_code": rec["feasible"]}
    parts["feasible_recomputed"] = bool(parts["balance_ok"] and parts["lines_ok"] and parts["bounds_ok"] and parts["rebalance_ok"])
    return parts

def report_postprocessing(net, fm, S):
    banner("REPORT DATA, SECTION IX: chain resolution, greedy descent, decoding, worked examples, effect on the run")
    n, order, E, DEC = S["n"], S["order"], S["E"], S["DEC"]
    G = grid_arrays(net, fm)
    names, D = G["names"], G["D"]
    lam, prec = fm.lambda_balance, fm.mw_precision
    rows_b = S["rows"]
    w = np.array([r["w_MW"] for r in rows_b])
    cc = np.array([r["c_EUR/MW"] for r in rows_b])
    R = fm.var_registry
    Pmin = sum(R[et][i]["min"] for et, i in G["assets"])
    runs = S["runs"]
    ground = S["ground"]

    ar_l = IsingArrays.from_bqm(S["spin"])
    label_pos = {name: k for k, name in enumerate(ar_l.labels)}
    rank = np.array([label_pos[b] for b in order])

    Jd = np.zeros((n, n))
    np.add.at(Jd, (ar_l.rows, ar_l.cols), ar_l.J)
    Jd = Jd + Jd.T
    scale = float(np.max(np.abs(ar_l.h) + np.abs(Jd).sum(1)))
    tol_dE = 2 * 1e-9 * scale

    # ---- chain resolution: tie behaviour --------------------------------------------------------------------
    sub("chain resolution by majority vote: what happens to a 1-1 tie (empirical, via dwave.embedding.unembed_sampleset)")
    lab, own, emb = S["lab"], S["own"], S["emb"]
    b1911 = ((1911 >> np.arange(n)) & 1)
    sigma = (2 * b1911[own] - 1).astype(np.int8)
    q_to_k = {int(q): k for k, q in enumerate(lab)}
    for q, v in ((30, 1), (84, -1), (85, -1), (88, 1), (89, -1)):
        sigma[q_to_k[q]] = v

    tests = 4000
    target = dimod.SampleSet.from_samples((np.tile(sigma, (tests, 1)), lab), energy=np.zeros(tests), vartype=dimod.SPIN)
    np.random.seed(0)
    import random as _random
    _random.seed(0)
    resolved = unembed_sampleset(target, emb, S["spin"], chain_break_method=majority_vote, chain_break_fraction=True)
    rpos = {v: i for i, v in enumerate(resolved.variables)}
    Rs = np.asarray(resolved.record.sample)
    b7 = float(np.mean(Rs[:, rpos[order[7]]] == 1))
    b11 = float(np.mean(Rs[:, rpos[order[11]]] == 1))
    print(f"chain 7 = (qubits 30, 84, 85) with spins (+1, -1, -1): fraction resolved to bit 1 = {b7:.4f} (a genuine 2-of-3 majority for -1)")
    print(f"chain 11 = (qubits 88, 89) with spins (+1, -1): fraction resolved to bit 1 = {b11:.4f} (a tie)")
    check("tie rule: a 2-of-3 majority is always followed, and a 1-1 tie goes either way with about equal frequency", b7 == 0.0 and 0.45 < b11 < 0.55, f"{b7:.3f} / {b11:.3f}")
    record("tie_test", {"tests": tests, "chain7_bit1": b7, "chain11_bit1": b11})

    rcodes = (((Rs[:, [rpos[b] for b in order]] + 1) // 2).astype(np.int64) << np.arange(n)).sum(1)

    # ---- the descent engine ---------------------------------------------------------------------------------
    sub("descent engine settings and the call report of the nominal run")
    nominal = runs["nominal: DAC5 + ICE"]
    eng = nominal["qpu"].pp_logical.describe()
    print("settings:", json.dumps(eng["settings"], default=str))
    last = nominal["r"].info["postprocess_runs"]["logical"]
    keys = ["n_reads", "tol_used", "scale", "flips", "reads_changed_pct", "steps_mean", "steps_max", "reads_not_converged", "one_flip_local_minima_pct",
            "energy_before_mean", "energy_after_mean", "energy_drop_mean", "energy_increased_reads", "hamming_mean", "hamming_max"]
    show([{"quantity": k, "value": last[k]} for k in keys], key="descent_call_report")
    print(f"own scale = {scale:.6g}, own tolerance in energy units = {tol_dE:.6g} (engine: scale {last['scale']:.6g}, tol_used {last['tol_used']:.6g} in Ising gain units)")
    check("descent never raises the energy of a read", last["energy_increased_reads"] == 0, "")
    check("every read ends in a one-flip local minimum", last["reads_not_converged"] == 0, "")

    # ---- the flip energy formulas ---------------------------------------------------------------------------
    sub("flip energy: Delta E_i = (1 - 2 b_i)(a_i + sum_j q_ij b_j), and its split into price and penalty parts")
    X = all_states(n, 0, 1 << n).astype(float)
    dE_formula = qubo_flip_deltas(S, X)
    dE_direct = np.empty_like(dE_formula)
    base = E[:, None]
    for i in range(n):
        flipped = np.arange(1 << n) ^ (1 << i)
        dE_direct[:, i] = E[flipped] - E
    check("Delta E_i formula == energy difference of the enumerated states, for all 4096 states and 12 bits", np.allclose(dE_formula, dE_direct), f"max |diff| {np.abs(dE_formula - dE_direct).max():.3g}")

    r_all = X @ w + Pmin - D
    sgn = 1 - 2 * X
    dE_pen = sgn * (cc * w) + lam * ((r_all[:, None] + sgn * w) ** 2 - r_all[:, None] ** 2)
    check("Delta E_i = +-c_i w_i + lam ((r +- w_i)^2 - r^2) for all states and bits", np.allclose(dE_formula, dE_pen), f"max |diff| {np.abs(dE_formula - dE_pen).max():.3g}")

    # ---- the descent over all 4096 start states -------------------------------------------------------------
    sub("steepest descent from all 4096 start states (lowest-index tie-break as in GreedyDescent 'first')")
    final_map = descend_all(S, rank, tol_dE)
    minima = np.unique(final_map)
    check("every endpoint of the descent is a one-flip local minimum", all(not (qubo_flip_deltas(S, ((m >> np.arange(n)) & 1).astype(float)[None, :])[0] < -tol_dE).any() for m in minima), f"{len(minima)} local minima")

    basin = Counter(final_map.tolist())
    rows = []
    for m in minima:
        rows.append({"idx": int(m), "bits": bits_str(int(m), n), **{nm: DEC.iloc[int(m)][nm] for nm in names}, "cost": DEC.iloc[int(m)]["cost"], "imbalance": DEC.iloc[int(m)]["imbalance"],
                     "feasible": bool(DEC.iloc[int(m)]["feasible"]), "E_qubo": E[int(m)], "start_states_in_basin": basin[int(m)]})
    rows.sort(key=lambda r: r["E_qubo"])
    show(rows, key="local_minima")
    print(f"{len(minima)} local minima | start states reaching the ideal ground {basin[ground]} of {1 << n} | final states feasible: {100 * S['feas'][final_map].mean():.2f}% of start states")
    print(f"start states that are feasible and stay unchanged: {int(((final_map == np.arange(1 << n)) & S['feas']).sum())} | start states infeasible: {int((~S['feas']).sum())}")
    record("descent_basins", {"n_minima": len(minima), "ground_basin": basin[ground], "final_feasible_pct": 100 * S["feas"][final_map].mean()})

    sub("first flip of the steepest descent: does it move the raw imbalance towards zero?")
    first_dE = dE_formula
    best = first_dE.min(axis=1)
    near = first_dE <= best[:, None] + 1e-9
    first = np.where(near, rank[None, :], n + 1).argmin(axis=1)
    moves = best < -tol_dE
    r_after = r_all + sgn[np.arange(1 << n), first] * w[first]
    out_of_band = np.abs(r_all) > prec
    sel = moves & out_of_band
    toward = np.abs(r_after[sel]) < np.abs(r_all[sel])
    print(f"states with |r| > {prec:g} MW: {int(out_of_band.sum())} | of these with an improving first flip: {int(sel.sum())} | whose first flip reduces |r|: {int(toward.sum())} ({100 * toward.mean():.2f}%)")
    record("first_flip", {"states_out_of_band": int(out_of_band.sum()), "first_flip_reduces_imbalance_pct": 100 * float(toward.mean())})

    # ---- worked examples ------------------------------------------------------------------------------------
    examples = [("A: programmed ground state", 1911), ("B: lowest feasible programmed state", 2035), ("C: A with chain 11 resolved to 1", 1911 + (1 << 11))]
    for tag, idx in examples:
        sub(f"example {tag} (index {idx}, bits {bits_str(idx, n)}): energy change of every single-bit flip")
        b = ((idx >> np.arange(n)) & 1).astype(float)
        dE = qubo_flip_deltas(S, b[None, :])[0]
        r = float(w @ b + Pmin - D)
        sg = 1 - 2 * b
        rows = []
        for i in range(n):
            rows.append({"i": i, "asset": rows_b[i]["owner"], "bit is": "on" if b[i] else "off", "move": f"{'+' if sg[i] > 0 else '-'}{w[i]:g} MW", "price part": sg[i] * cc[i] * w[i],
                         "penalty part": lam * ((r + sg[i] * w[i]) ** 2 - r ** 2), "dE": dE[i]})
        show(rows, key=f"flip_table_{idx}")
        rec = DEC.iloc[idx]
        print(f"start: dispatch {tuple(rec[nm] for nm in names)} | raw imbalance r = {r:g} MW | QUBO energy {E[idx]:g} | feasible {bool(rec['feasible'])}")
        path = descent_path(S, idx, rank, tol_dE)
        for step, p in enumerate(path, 1):
            rec2 = DEC.iloc[p["state_after"]]
            print(f"  step {step}: flip b_{p['bit']} (dE {p['dE']:g}) -> dispatch {tuple(rec2[nm] for nm in names)} | r {rec2['imbalance']:g} | E {E[p['state_after']]:g} | feasible {bool(rec2['feasible'])}")
        end = path[-1]["state_after"] if path else idx
        print(f"  end: index {end} | decoded cost {DEC.iloc[end]['cost']:g} | distance to the optimum: {DEC.iloc[end]['cost'] - DEC.iloc[ground]['cost']:g} EUR ({100 * (DEC.iloc[end]['cost'] / DEC.iloc[ground]['cost'] - 1):.1f}%)")
        record(f"descent_path_{idx}", {"path": path, "end": end})

        sample_spin = np.array([2 * int((idx >> order.index(lbl)) & 1) - 1 for lbl in ar_l.labels], dtype=np.int8)[None, :]
        out, _, _ = GreedyDescent(label="report").run(ar_l, sample_spin)
        code_out = int(sum(((int(out[0, label_pos[order[i]]]) + 1) // 2) << i for i in range(n)))
        check(f"example {tag}: GreedyDescent.run on the logical spin model ends where the independent replay ends", code_out == end, f"{code_out} vs {end}")

    sub("distribution of the resolved states in the chain-tie test and where the descent takes them")
    rows = []
    for code, count in sorted(Counter(rcodes.tolist()).items()):
        end = int(final_map[code])
        rows.append({"resolved_code": code, "share_%": 100 * count / tests, "raw_dispatch": tuple(DEC.iloc[code][nm] for nm in names), "raw_imbalance": DEC.iloc[code]["imbalance"],
                     "raw_feasible": bool(DEC.iloc[code]["feasible"]), "after_descent_dispatch": tuple(DEC.iloc[end][nm] for nm in names), "after_feasible": bool(DEC.iloc[end]["feasible"]),
                     "E_before": E[code], "E_after": E[end]})
    show(rows, key="tie_outcomes")

    # ---- decoder --------------------------------------------------------------------------------------------
    sub("decoder: the four feasibility conditions and the cost, for the states used in the report")
    rows = []
    for idx in (249, 1911, 2035, 250, 1911 + (1 << 11), 504, 248):
        p = feasibility_parts(fm, net, S, idx)
        rows.append({"idx": idx, "bits": bits_str(idx, n), "raw_dispatch": tuple(sum(R[et][k]["weights"][j] * ((idx >> order.index(R[et][k]["bits"][j])) & 1) for j in range(len(R[et][k]["bits"]))) + R[et][k]["min"] for et, k in G["assets"]),
                     **p})
        check(f"decoder conditions recomputed for state {idx}", p["feasible_recomputed"] == p["feasible_code"], f"feasible = {p['feasible_code']}")
    show(rows, key="decoder_parts")

    # ---- effect of the descent on every run -----------------------------------------------------------------
    sub("raw versus descended result of every configuration (same reads)")
    rows = []
    for name, run in runs.items():
        sm = run["summary"]
        predicted = final_map[run["codes_raw"]]
        mism = int((predicted != run["codes_final"]).sum())
        check(f"{name}: descended reads == independent descent of the resolved reads", mism == 0, f"{mism} mismatches of {len(predicted)}")
        lo, hi = wilson(sm["ground_final_n"], sm["reads"])
        rows.append({"config": name, "feasible_raw_%": sm["feasible_raw_pct"], "feasible_final_%": sm["feasible_final_pct"], "mean_E_raw": sm["mean_E_raw"], "mean_E_final": sm["mean_E_final"],
                     "mean_cost_raw": sm["mean_cost_raw"], "mean_cost_final": sm["mean_cost_final"], "ground_final_n": sm["ground_final_n"], "ground_final_%": 100 * sm["ground_final_n"] / sm["reads"],
                     "wilson_lo": lo, "wilson_hi": hi, "mean_E_final_above_optimum_%": 100 * (sm["mean_E_final"] / E[ground] - 1)})
    show(rows, key="descent_effect")

    sub("split of the mean energy drop into the dispatch cost part and the balance penalty part (raw dispatch, before rebalancing)")
    rows = []
    for name, run in runs.items():
        parts = {}
        for stage, codes in (("raw", run["codes_raw"]), ("final", run["codes_final"])):
            Bm = ((codes[:, None] >> np.arange(n)) & 1).astype(float)
            r = Bm @ w + Pmin - D
            parts[stage] = {"cost_part": float((Bm @ (cc * w)).mean()), "penalty_part": float((lam * r ** 2).mean())}
        rows.append({"config": name, "cost_raw": parts["raw"]["cost_part"], "cost_final": parts["final"]["cost_part"], "penalty_raw": parts["raw"]["penalty_part"],
                     "penalty_final": parts["final"]["penalty_part"], "drop_from_cost": parts["raw"]["cost_part"] - parts["final"]["cost_part"],
                     "drop_from_penalty": parts["raw"]["penalty_part"] - parts["final"]["penalty_part"]})
    show(rows, key="descent_drop_split")

    sub("most frequent final dispatches (after descent) of every configuration")
    for name, run in runs.items():
        counts = Counter(run["codes_final"].tolist()).most_common(6)
        rows = [{"idx": c, "dispatch": tuple(DEC.iloc[c][nm] for nm in names), "cost": DEC.iloc[c]["cost"], "E": E[c], "share_%": 100 * k / len(run["codes_final"]), "feasible": bool(DEC.iloc[c]["feasible"])} for c, k in counts]
        print(f"[{name}]")
        show(rows, key=f"top_final_{name.replace(' ', '_').replace(':', '').replace(',', '')}")

    # ---- traces of single reads of the nominal run ----------------------------------------------------------
    sub("traces of single reads of the nominal run: physical spins -> resolved bits -> descent -> dispatch")
    codes_raw, codes_fin = nominal["codes_raw"], nominal["codes_final"]
    X, broken, E_prog = nominal["X"], nominal["broken"], nominal["E_prog"]
    feas_fin = S["feas"][codes_fin]
    Efin = E[codes_fin]
    selected = int(np.argmin(np.where(feas_fin, Efin, np.inf)))
    picks = {"selected solution (lowest-energy feasible read of the final stage)": selected}
    if broken.any(1).any():
        picks["first read with a broken chain"] = int(np.argmax(broken.any(1)))
    if (~S["feas"][codes_raw]).any():
        picks["first read that is infeasible before the descent"] = int(np.argmax(~S["feas"][codes_raw]))
    if (codes_fin == ground).any():
        picks["first read that ends in the ideal ground state"] = int(np.argmax(codes_fin == ground))
    picks["read with the largest energy drop"] = int(np.argmax(E[codes_raw] - Efin))

    rows = []
    for tag, k in picks.items():
        c0, c1 = int(codes_raw[k]), int(codes_fin[k])
        path = descent_path(S, c0, rank, tol_dE)
        spins = " ".join(f"{int(q)}:{'+' if X[k, j] > 0 else '-'}" for j, q in enumerate(lab))
        rows.append({"read": tag, "row": k, "broken_chains": [i for i in range(n) if broken[k, i]], "E_prog_of_physical_state": E_prog[k],
                     "raw_bits": bits_str(c0, n), "raw_dispatch": tuple(DEC.iloc[c0][nm] for nm in names), "raw_E": E[c0], "raw_feasible": bool(DEC.iloc[c0]["feasible"]),
                     "descent_flips": [p["bit"] for p in path], "final_bits": bits_str(c1, n), "final_dispatch": tuple(DEC.iloc[c1][nm] for nm in names), "final_E": E[c1],
                     "final_feasible": bool(DEC.iloc[c1]["feasible"]), "decoded_cost": DEC.iloc[c1]["cost"], "replay_matches": bool(path and path[-1]["state_after"] == c1 or (not path and c0 == c1)),
                     "physical_spins": spins})
        check(f"trace '{tag}': the independent replay of the descent reproduces the stored final state", rows[-1]["replay_matches"], "")
    show(rows, key="read_traces")
    print(f"the solver reports the selected solution: dispatch {tuple(DEC.iloc[int(codes_fin[selected])][nm] for nm in names)}, decoded cost {DEC.iloc[int(codes_fin[selected])]['cost']:g}")

###############################################################################################################
# driver
###############################################################################################################
def run_pipeline():
    print(NOTATION)
    net = custom_problem()
    fm = QuboFormulator(**FORM)
    fm._formulate_qubo(net)                                   # fills the formulator internals used by stage 0
    S0 = stage0(net, fm)
    report_network(net, fm, S0)
    bqm, S = stage1(net, fm)
    S.update(S0, fm=fm, net=net)
    stage2(bqm, S)
    report_qubo_ising(net, fm, S)
    stage3(net, fm, bqm, S)
    report_embedding(net, fm, S)
    report_hardware(net, fm, S)
    stage4(net, fm, bqm, S)
    report_thermal(net, fm, S)
    report_sampling(net, fm, S)
    report_postprocessing(net, fm, S)
    banner("CHECKS")
    for c in CHECKS: print(f"[{'PASS' if c['ok'] else 'FAIL'}] {c['name']}: {c['detail']}")
    json.dump({"checks": CHECKS, "data": DATA}, open("demo_data.json", "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print(f"{sum(c['ok'] for c in CHECKS)}/{len(CHECKS)} checks passed -> demo_data.json (every table above, for the LaTeX macros)")

if __name__ == "__main__":
    run_pipeline()