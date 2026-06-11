#!/usr/bin/env python3
"""
SABRE-layout-only + fixed Alon-style 2D permutation routing.

For each n_controls:
  1. Build Jacques-style n-MCT -> Toffoli tree.
  2. Decompose each Toffoli to Clifford+T using one clean auxiliary qubit.
  3. For the required size 2*n+1, find the minimum non-linear grid area >= size.
  4. For every factor grid of that minimum area, run Qiskit SABRE layout ONLY.
  5. Extract the SABRE initial layout as a physical permutation.
  6. Route that permutation using the embedded route_permutation_2d Alon-style router.
  7. Report max/min SWAP depth in the compact format:

       [(((rows_max, cols_max), d_max), ((rows_min, cols_min), d_min)), ...]

Important:
  - SABRE is used only for layout.
  - Alon-style route_permutation_2d is embedded below and is the only router used.
  - No import from your placement folder is used.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import math
from collections import defaultdict
from typing import Any, Dict, List, Tuple

import networkx as nx
import networkx.algorithms.bipartite as bip_alg
from qiskit import QuantumCircuit
from qiskit.transpiler import CouplingMap, PassManager
from qiskit.transpiler.passes import SabreLayout


Swap = Tuple[int, int]
Permutation = Dict[int, int]  # physical source -> physical destination


# ============================================================
# Grid utilities and embedded Alon-style route_permutation_2d
# ============================================================

def flat_to_xy(flat: int, width: int) -> Tuple[int, int]:
    return flat % width, flat // width


def xy_to_flat(x: int, y: int, width: int) -> int:
    return x + y * width


def grid_coupling_edges(rows: int, cols: int, bidirectional: bool = True) -> List[Tuple[int, int]]:
    edges: List[Tuple[int, int]] = []
    for r in range(rows):
        for c in range(cols):
            u = r * cols + c
            if c + 1 < cols:
                v = u + 1
                edges.append((u, v))
                if bidirectional:
                    edges.append((v, u))
            if r + 1 < rows:
                v = u + cols
                edges.append((u, v))
                if bidirectional:
                    edges.append((v, u))
    return edges


def path_permute(mapping: Dict[int, int], length: int) -> List[List[Swap]]:
    """
    Route a permutation on a path using odd-even transposition sort.
    mapping[i] = desired destination of the item currently at position i.
    """
    if not mapping:
        return []
    arr = [mapping.get(i, i) for i in range(length)]
    steps: List[List[Swap]] = []
    for _ in range(length):
        progressed = False
        for phase in (0, 1):
            step: List[Swap] = []
            for i in range(phase, length - 1, 2):
                if arr[i] > arr[i + 1]:
                    arr[i], arr[i + 1] = arr[i + 1], arr[i]
                    step.append((i, i + 1))
            if step:
                steps.append(step)
                progressed = True
        if not progressed:
            break
    return steps


def _merge_parallel(parallel: List[List[List[Swap]]]) -> List[List[Swap]]:
    result: List[List[Swap]] = []
    for time_step in itertools.zip_longest(*parallel, fillvalue=[]):
        merged = list(itertools.chain.from_iterable(time_step))
        if merged:
            result.append(merged)
    return result


def _apply_dest_swaps(
    swap_steps: List[List[Swap]],
    dest: Dict[Tuple[int, int], Tuple[int, int]],
    width: int,
) -> None:
    for step in swap_steps:
        for a, b in step:
            pa = flat_to_xy(a, width)
            pb = flat_to_xy(b, width)
            dest[pa], dest[pb] = dest[pb], dest[pa]


def route_permutation_2d(
    perm: Permutation,
    width: int,
    height: int,
) -> Tuple[List[List[Swap]], Dict[str, Any]]:
    """
    3-phase matching-based routing on a width x height grid.

    perm maps physical source position -> physical destination position.
    Returns swap layers and routing info. SWAP depth = len(all_swaps).
    """
    n = width * height
    if len(perm) != n:
        raise ValueError(f"Permutation size {len(perm)} != grid size {n}")
    if sorted(perm.keys()) != list(range(n)):
        raise ValueError("Permutation keys must be exactly 0..N-1")
    if sorted(perm.values()) != list(range(n)):
        raise ValueError("Permutation values must be exactly 0..N-1")

    dest: Dict[Tuple[int, int], Tuple[int, int]] = {}
    for src_flat, dst_flat in perm.items():
        sx, sy = flat_to_xy(src_flat, width)
        dx, dy = flat_to_xy(dst_flat, width)
        dest[(sx, sy)] = (dx, dy)

    edge_items: Dict[Tuple[int, int], List[Tuple[int, int]]] = defaultdict(list)
    for x in range(width):
        for y in range(height):
            x_dest = dest[(x, y)][0]
            edge_items[(x, x_dest)].append((x, y))

    goto_y: List[Dict[int, int]] = [dict() for _ in range(width)]
    remaining = {k: list(v) for k, v in edge_items.items()}

    for row_slot in range(height):
        G = nx.Graph()
        left = [("L", x) for x in range(width)]
        right = [("R", x) for x in range(width)]
        G.add_nodes_from(left, bipartite=0)
        G.add_nodes_from(right, bipartite=1)
        for (lx, rx), items in remaining.items():
            if items:
                G.add_edge(("L", lx), ("R", rx))
        top_nodes = {node for node, data in G.nodes(data=True) if data.get("bipartite") == 0}
        matching = bip_alg.maximum_matching(G, top_nodes=top_nodes)
        for l_node in left:
            r_node = matching.get(l_node)
            if r_node is None:
                continue
            key = (l_node[1], r_node[1])
            if remaining.get(key):
                cx, cy = remaining[key].pop()
                goto_y[cx][cy] = row_slot

    # Safety fallback, should not trigger for valid permutations.
    for x in range(width):
        used = set(goto_y[x].values())
        free = [r for r in range(height) if r not in used]
        fi = 0
        for y in range(height):
            if y not in goto_y[x]:
                goto_y[x][y] = free[fi]
                fi += 1

    col_swaps_p1 = [
        [[(xy_to_flat(x, y0, width), xy_to_flat(x, y1, width)) for y0, y1 in step]
         for step in path_permute(goto_y[x], height)]
        for x in range(width)
    ]
    phase1_swaps = _merge_parallel(col_swaps_p1)
    _apply_dest_swaps(phase1_swaps, dest, width)

    row_swaps_p2 = [
        [[(xy_to_flat(x0, y, width), xy_to_flat(x1, y, width)) for x0, x1 in step]
         for step in path_permute({x: dest[(x, y)][0] for x in range(width)}, width)]
        for y in range(height)
    ]
    phase2_swaps = _merge_parallel(row_swaps_p2)
    _apply_dest_swaps(phase2_swaps, dest, width)

    col_swaps_p3 = [
        [[(xy_to_flat(x, y0, width), xy_to_flat(x, y1, width)) for y0, y1 in step]
         for step in path_permute({y: dest[(x, y)][1] for y in range(height)}, height)]
        for x in range(width)
    ]
    phase3_swaps = _merge_parallel(col_swaps_p3)
    _apply_dest_swaps(phase3_swaps, dest, width)

    all_swaps = list(itertools.chain(phase1_swaps, phase2_swaps, phase3_swaps))
    info = {
        "phase1_steps": len(phase1_swaps),
        "phase2_steps": len(phase2_swaps),
        "phase3_steps": len(phase3_swaps),
        "total_steps": len(all_swaps),
        "total_swaps": sum(len(step) for step in all_swaps),
    }
    return all_swaps, info


# ============================================================
# Minimum-size non-linear grids
# ============================================================

def factor_pairs(n: int) -> List[Tuple[int, int]]:
    pairs: List[Tuple[int, int]] = []
    for a in range(2, int(math.sqrt(n)) + 1):
        if n % a == 0:
            b = n // a
            pairs.append((a, b))
    return pairs


def all_minimum_size_non_linear_grids(required_size: int) -> Tuple[int, List[Tuple[int, int]]]:
    """
    Find the smallest area A >= required_size that has a non-linear grid factorization,
    then return all factor grids (rows, cols) with rows >= 2 and cols >= 2.
    """
    area = required_size
    while True:
        pairs = factor_pairs(area)
        if pairs:
            return area, pairs
        area += 1


# ============================================================
# Circuit construction: Jacques MCT -> Toffoli -> Clifford+T
# ============================================================

def create_jacques_mct_to_toffoli(n_controls: int) -> QuantumCircuit:
    qc = QuantumCircuit(2 * n_controls + 1)
    active = list(range(n_controls))
    next_anc = n_controls

    while len(active) > 1:
        new_active: List[int] = []
        for i in range(0, len(active) - 1, 2):
            c1, c2 = active[i], active[i + 1]
            out = next_anc
            qc.ccx(c1, c2, out)
            new_active.append(out)
            next_anc += 1
        if len(active) % 2 == 1:
            new_active.append(active[-1])
        active = new_active
    return qc


def append_clifford_t_toffoli(qc: QuantumCircuit, c1: int, c2: int, t: int, a: int) -> None:
    qc.h(t)
    qc.cx(c2, a)
    qc.cx(c1, t)
    qc.cx(c2, t)
    qc.cx(c1, a)
    qc.tdg(c1)
    qc.tdg(c2)
    qc.t(t)
    qc.t(a)
    qc.cx(c2, t)
    qc.cx(c1, t)
    qc.cx(c2, a)
    qc.cx(c1, a)
    qc.h(t)
    qc.s(t)


def decompose_ccx_to_clifford_t(original: QuantumCircuit, n_controls: int) -> QuantumCircuit:
    decomp_ancilla = 2 * n_controls
    new_qc = QuantumCircuit(original.num_qubits)
    for inst, qargs, cargs in original.data:
        qidx = [original.qubits.index(q) for q in qargs]
        if inst.name == "ccx":
            c1, c2, t = qidx
            append_clifford_t_toffoli(new_qc, c1, c2, t, decomp_ancilla)
        else:
            new_qc.append(inst, qidx, [])
    return new_qc


# ============================================================
# Real SABRE layout extraction
# ============================================================

def run_sabre_layout_only(qc: QuantumCircuit, rows: int, cols: int, seed: int = 0) -> Dict[int, int]:
    """
    Use Qiskit's actual SabreLayout pass to compute an initial layout.

    Returns:
        logical_index -> physical_index
    """
    num_logical = qc.num_qubits
    num_physical = rows * cols
    if num_physical < num_logical:
        raise ValueError(f"Grid {rows}x{cols} has {num_physical} sites, but circuit needs {num_logical}")

    coupling = CouplingMap(grid_coupling_edges(rows, cols, bidirectional=True))

    # This is the actual Qiskit SABRE layout pass.
    sabre = SabreLayout(coupling_map=coupling, seed=seed, skip_routing=True)
    pm = PassManager([sabre])
    laid_out = pm.run(qc)

    layout = laid_out.layout
    initial_layout = getattr(layout, "initial_layout", None)
    if initial_layout is None:
        initial_layout = layout

    logical_to_physical: Dict[int, int] = {}

    # Robust extraction across Qiskit versions.
    for logical_idx, q in enumerate(qc.qubits):
        physical = None
        try:
            physical = initial_layout[q]
        except Exception:
            pass
        if physical is None:
            try:
                physical = initial_layout.get_virtual_bits()[q]
            except Exception:
                pass
        if physical is None:
            raise RuntimeError(f"Could not extract physical location for logical qubit {logical_idx}")
        logical_to_physical[logical_idx] = int(physical)

    return logical_to_physical


def layout_to_full_physical_permutation(
    logical_to_physical: Dict[int, int],
    num_physical: int,
) -> Permutation:
    """
    Convert initial placement into a full physical permutation from identity placement.

    Assumption:
      Before layout, logical qubit q is at physical q.
      SABRE layout wants logical q at physical p.

    Therefore permutation[q] = p for real logical qubits.
    Unused physical sites are mapped bijectively to remaining unused destination sites.
    """
    perm: Dict[int, int] = {}
    used_dst = set()

    for logical_q, physical_p in sorted(logical_to_physical.items()):
        perm[logical_q] = physical_p
        used_dst.add(physical_p)

    unused_src = [i for i in range(num_physical) if i not in perm]
    unused_dst = [i for i in range(num_physical) if i not in used_dst]

    for s, d in zip(unused_src, unused_dst):
        perm[s] = d

    if sorted(perm.keys()) != list(range(num_physical)):
        raise ValueError("Generated permutation has invalid keys")
    if sorted(perm.values()) != list(range(num_physical)):
        raise ValueError("Generated permutation has invalid values")

    return perm


# ============================================================
# Experiment
# ============================================================

def compute_sabre_layout_alon_depth_for_grid(n_controls: int, rows: int, cols: int, seed: int) -> Dict[str, Any]:
    required_size = 2 * n_controls + 1
    qc_toff = create_jacques_mct_to_toffoli(n_controls)
    qc_ct = decompose_ccx_to_clifford_t(qc_toff, n_controls)

    logical_to_physical = run_sabre_layout_only(qc_ct, rows, cols, seed=seed)
    perm = layout_to_full_physical_permutation(logical_to_physical, rows * cols)

    swap_layers, info = route_permutation_2d(perm, width=cols, height=rows)
    swap_depth = len(swap_layers)

    return {
        "n_controls": n_controls,
        "required_size": required_size,
        "grid": (rows, cols),
        "grid_area": rows * cols,
        "logical_clifford_t_depth": qc_ct.depth(),
        "sabre_layout": logical_to_physical,
        "alon_swap_depth": swap_depth,
        "alon_total_swaps": info["total_swaps"],
        "phase1_steps": info["phase1_steps"],
        "phase2_steps": info["phase2_steps"],
        "phase3_steps": info["phase3_steps"],
    }


def sweep_grids_for_n(n_controls: int, seed: int) -> Tuple[Tuple[Tuple[int, int], int], Tuple[Tuple[int, int], int], List[Dict[str, Any]]]:
    required_size = 2 * n_controls + 1
    minimum_area, dims = all_minimum_size_non_linear_grids(required_size)

    all_results: List[Dict[str, Any]] = []
    for rows, cols in dims:
        result = compute_sabre_layout_alon_depth_for_grid(n_controls, rows, cols, seed)
        result["minimum_grid_area"] = minimum_area
        all_results.append(result)

    max_result = max(all_results, key=lambda x: x["alon_swap_depth"])
    min_result = min(all_results, key=lambda x: x["alon_swap_depth"])

    max_pair = (max_result["grid"], max_result["alon_swap_depth"])
    min_pair = (min_result["grid"], min_result["alon_swap_depth"])
    return max_pair, min_pair, all_results


def run_sweep(n_min: int, n_max: int, seed: int, csv_path: str) -> List[Tuple[Tuple[Tuple[int, int], int], Tuple[Tuple[int, int], int]]]:
    compact: List[Tuple[Tuple[Tuple[int, int], int], Tuple[Tuple[int, int], int]]] = []
    all_rows: List[Dict[str, Any]] = []

    for n in range(n_min, n_max + 1):
        max_pair, min_pair, all_results = sweep_grids_for_n(n, seed)
        compact.append((max_pair, min_pair))
        all_rows.extend(all_results)
        print(f"n={n}: ({max_pair}, {min_pair})")

    with open(csv_path, "w", newline="") as f:
        fieldnames = [
            "n_controls",
            "required_size",
            "minimum_grid_area",
            "grid",
            "grid_area",
            "logical_clifford_t_depth",
            "alon_swap_depth",
            "alon_total_swaps",
            "phase1_steps",
            "phase2_steps",
            "phase3_steps",
            "sabre_layout",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in all_rows:
            writer.writerow(row)

    return compact


def main() -> None:
    parser = argparse.ArgumentParser(description="SABRE layout only + embedded Alon 2D router on minimum-size grids")
    parser.add_argument("--n-min", type=int, default=3)
    parser.add_argument("--n-max", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--csv", type=str, default="sabre_layout_alon_min_grid_all.csv")
    args = parser.parse_args()

    compact = run_sweep(args.n_min, args.n_max, args.seed, args.csv)
    print("\nCompact result array:")
    print(compact)


if __name__ == "__main__":
    main()