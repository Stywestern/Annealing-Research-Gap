"""
End-to-End Demonstration Script for Quantum Annealing DC-OPF Solver
Submodule: solvers/simulated_quantum_annealing/run_dc_opf_demo.py
"""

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

import itertools
from scipy.optimize import linprog
from scipy.stats import binomtest
from dwave.embedding.chain_strength import uniform_torque_compensation
from solvers.classical_ip_solver import ClassicalIPSolver

from dwave.embedding import embed_bqm

from solvers.qubo_formulator import QuboFormulator
from solvers.simulated_quantum_annealing.s1_hardware import Hardware, Schedule, beta_eff
from solvers.simulated_quantum_annealing.s1b_embedding import find_embeddings, select_best
from solvers.simulated_quantum_annealing.s2_mapping import (
    IsingArrays, scale_to_hardware, quantise, add_ice_noise, mapping_diagnostics
)
from solvers.simulated_quantum_annealing.s3_samplers import make_sampler
from solvers.simulated_quantum_annealing.s4_postprocess import steepest_descent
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
    G_hw = getattr(hw, "graph", None) or getattr(hw, "G", None) or dnx.zephyr_graph(1, 4)
    fig, ax = plt.subplots(figsize=(7, 7))
    dnx.draw_zephyr(G_hw, ax=ax, node_size=80, node_color="#4a7c59", edge_color="#888888", width=0.8)
    ax.set_title(f"Unembedded Zephyr Topology ({G_hw.number_of_nodes()} Qubits, {G_hw.number_of_edges()} Couplers)", fontsize=11, pad=12)
    plt.tight_layout()
    plt.savefig("raw_zephyr_topology.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # -------------------------------------------------------------------------
    # 1. Logical Problem Graph (K_12)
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

    ax.set_title("Logical QUBO Graph $G_L = K_{12}$ (12 Qubits, 66 Edges)", fontsize=11, pad=12)
    ax.axis("off")
    plt.tight_layout()
    plt.savefig("logical_problem_graph.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # -------------------------------------------------------------------------
    # 2. Physical Embedded Subgraph on Zephyr Z(4,4)
    # -------------------------------------------------------------------------
    G_hw = getattr(hw, "graph", None) or getattr(hw, "G", None) or dnx.zephyr_graph(4, 4)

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

    # Zoom view onto the active 22 physical qubits using pos_hw coordinates
    active_nodes = [q for chain in embedding.values() for q in chain]
    xs = [pos_hw[q][0] for q in active_nodes]
    ys = [pos_hw[q][1] for q in active_nodes]
    margin_x = (max(xs) - min(xs)) * 0.15 + 0.05
    margin_y = (max(ys) - min(ys)) * 0.15 + 0.05

    legend_handles = [
        plt.Line2D([0], [0], marker="o", color="w", label=f"{labels[v]} (len={len(embedding[v])})",
                   markerfacecolor=var_colors[v], markeredgecolor="black", markersize=8)
        for v in sorted_vars
    ]
    ax.legend(handles=legend_handles, loc="upper right", fontsize=7.5, framealpha=0.9, title="Logical Chains")
    ax.set_title("Minor-Embedded Subgraph on Zephyr Z(4,4) (22 Physical Qubits)", fontsize=11, pad=12)
    plt.tight_layout()
    plt.savefig("physical_embedded_graph.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved logical_problem_graph.png and physical_embedded_graph.png")


###############################################################################################################
# helpers (put above run_pipeline) -- extra imports needed at the top of the file:
#   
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
    print("NOTE: the emulator may apply a lower capped value (see mapping above); the tables below use JF as reported.")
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
    S.update(hw=hw, emb=emb, chains=chains, own=own, lab=lab, ar=ar, prog=prog, is_chain=is_chain, alpha=alpha, JF=JF, E_ij=E_ij, emu_probe=emu)
    if "E" in S and n <= 16:
        sub("exact effect of scale + DAC on the logical landscape (chains assumed intact: h_eff_i = sum_{u in C_i} h_Q, J_eff = sum of couplers)")
        X = all_states(n, 0, 1 << n); Sg = 2.0 * X - 1
        Ep = Sg @ hQ + ((Sg @ JQ) * Sg).sum(1); Ei = S["E"]
        gi, gp = int(np.argmin(Ei)), int(np.argmin(Ep))
        print(f"Spearman(ideal E, programmed E) over all {1 << n} states = {pd.Series(Ei).corr(pd.Series(Ep), method='spearman'):.4f}")
        print(f"ideal ground idx {gi} has programmed rank {int((Ep < Ep[gi]).sum())}; programmed ground idx {gp} has ideal rank {int((Ei < Ei[gp]).sum())}")
        rec = [{"rank_prog": r, "idx": int(i), "E_prog": Ep[i], "rank_ideal": int((Ei < Ei[i]).sum()), **{k: v for k, v in S["DEC"].iloc[i].items() if k in ("cost", "imbalance", "line_viol", "feasible")}} for r, i in enumerate(np.argsort(Ep)[:10])]
        show(rec, key="programmed_ladder")
        rng = np.random.default_rng(1); hit = fe = 0; K = 300
        for _ in range(K):
            h2 = hQ + rng.normal(0, ICE_H, n) * np.sqrt(nh); J2 = JQ + rng.normal(0, ICE_J, (n, n)) * np.sqrt(nJ) * (nJ > 0)
            g = int(np.argmin(Sg @ h2 + ((Sg @ J2) * Sg).sum(1))); hit += g == gp; fe += bool(S["feas"][g])
        print(f"ICE only ({K} programming cycles): ground state of the noisy logical model = programmed ground in {100 * hit / K:.1f}% of cycles, feasible in {100 * fe / K:.1f}%")
    return hw, emb

###############################################################################################################
# STAGE 4: samplers
###############################################################################################################
def physical_enumeration(S, chunk=1 << 16):
    N = len(S["lab"]); n = S["n"]; prog = S["prog"]
    h = np.asarray(prog.h, float); Js = np.zeros((N, N)); Js[prog.rows, prog.cols] += prog.J; Js = Js + Js.T
    M = np.zeros((N, n)); M[np.arange(N), S["own"]] = 1; L = M.sum(0)
    tot = 1 << N; E = np.empty(tot); nb = np.empty(tot, np.uint8); code = np.full(tot, -1, np.int64)
    for s in range(0, tot, chunk):
        e = min(s + chunk, tot); Sg = 2.0 * all_states(N, s, e) - 1
        E[s:e] = Sg @ h + 0.5 * ((Sg @ Js) * Sg).sum(1)
        sums = Sg @ M; br = np.abs(sums) != L; nb[s:e] = br.sum(1)
        code[s:e] = np.where(~br.any(1), ((sums > 0).astype(np.int64) << np.arange(n)).sum(1), -1)
    return E, nb, code

def score(ss, S, label, stage):
    order, n = S["order"], S["n"]; v = list(ss.variables); X = ss.record.sample[:, [v.index(b) for b in order]].astype(np.int64)
    wt = ss.record.num_occurrences; codes = (X << np.arange(n)).sum(1)
    feas = S["feas"][codes] if "feas" in S else np.array([decode_idx(S["fm"], S["net"], order, int(c))["feasible"] for c in codes])
    N = int(wt.sum()); k = int(wt[feas].sum()); lo, hi = wilson(k, N)
    return {"config": label, "stage": stage, "reads": N, "feasible_%": round(100 * k / N, 2), "CI95": f"{lo}-{hi}",
            "ground_%": round(100 * wt[codes == S.get("ground", -1)].sum() / N, 2), "mean_E": float((S["E"][codes] * wt).sum() / N) if "E" in S else None}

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
    if len(S["lab"]) <= 24:
        sub(f"EXACT Boltzmann distribution of the programmed Hamiltonian (all 2^{len(S['lab'])} physical states, no sampler)")
        E, nb, code = physical_enumeration(S); S["Eph"] = E; g = int(np.argmin(E))
        print(f"physical ground state: E = {E[g]:.6g}, chain breaks = {int(nb[g])}, logical code = {int(code[g])}" + (f", feasible = {bool(S['feas'][code[g]])}" if code[g] >= 0 and 'feas' in S else ""))
        rows = []
        for f in (np.inf, 4, 2, 1, 0.5, 0.25, 0.125):
            b = np.inf if f == np.inf else beta * f; w = np.exp(-(0 if f == np.inf else b) * (E - E.min())) if f != np.inf else (E == E.min()).astype(float)
            Z = w.sum(); ok = code >= 0; wi = w[ok]
            pf = w[ok & (S["feas"][np.where(ok, code, 0)] if "feas" in S else True)].sum() / wi.sum() if wi.sum() > 0 else np.nan
            rows.append({"beta/beta_eff": f, "kT_QUBO": 0 if f == np.inf else 1 / (b * alpha), "P(all chains intact)": wi.sum() / Z, "E[break fraction]": (w * nb).sum() / Z / S["n"],
                         "P(feasible | intact)": pf, "P(logical ground | intact)": w[ok & (code == S.get("ground", -2))].sum() / wi.sum() if wi.sum() > 0 else np.nan})
        show(rows, fmt=".5g", key="exact_boltzmann")
    sub(f"sampled runs ({N_READS} reads each; one run = noise of order +-1-2 points, see CI)")
    cfgs = [("ideal numbers: DAC 20 bit, ICE 0", dict(dac_bits=20, ice_sigma_h=0.0, ice_sigma_j=0.0)),
            ("VALIDATION vs exact table: DAC5, ICE 0", dict(ice_sigma_h=0.0, ice_sigma_j=0.0)),
            ("nominal: DAC5 + ICE", dict()),
            ("nominal, PT sampler", dict(sampler_kwargs={"num_sweeps": NUM_SWEEPS, "method": "pt"}))]
    cfgs += [(f"nominal, beta x {f}", dict(sampler_kwargs={"num_sweeps": NUM_SWEEPS, "beta_override": beta * f})) for f in (0.25, 0.5, 2, 4)]
    out = []
    for name, kw in cfgs:
        args = dict(hardware=hw, sampler="sa", sampler_kwargs={"num_sweeps": NUM_SWEEPS}, dac_bits=DAC_BITS, ice_sigma_h=ICE_H, ice_sigma_j=ICE_J, seed=SEED); args.update(kw)
        r = EmulatedQPU(**args).sample(logical_bqm=bqm, embedding=S["emb"], num_reads=N_READS, reads_per_programming=100, chain_break_method="majority", postprocess="logical")
        cb = (r.info.get("chain_breaks") or {}).get("raw_mean")
        for stg, ss in (("raw", r.raw_sampleset), ("+logical descent", r.sampleset)):
            row = score(ss, S, name, stg); row["chain_break_%"] = None if cb is None or stg != "raw" else round(100 * cb, 2); out.append(row)
    show(out, key="sampler_runs")

###############################################################################################################
# driver
###############################################################################################################
def run_pipeline():
    print(NOTATION)
    net = custom_problem()
    fm = QuboFormulator(**FORM)
    fm._formulate_qubo(net)                                   # fills the formulator internals used by stage 0
    S0 = stage0(net, fm)
    bqm, S = stage1(net, fm)
    S.update(S0, fm=fm, net=net)
    stage2(bqm, S)
    stage3(net, fm, bqm, S)
    stage4(net, fm, bqm, S)
    banner("CHECKS")
    for c in CHECKS: print(f"[{'PASS' if c['ok'] else 'FAIL'}] {c['name']}: {c['detail']}")
    json.dump({"checks": CHECKS, "data": DATA}, open("demo_data.json", "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print(f"{sum(c['ok'] for c in CHECKS)}/{len(CHECKS)} checks passed -> demo_data.json (every table above, for the LaTeX macros)")

if __name__ == "__main__":
    run_pipeline()