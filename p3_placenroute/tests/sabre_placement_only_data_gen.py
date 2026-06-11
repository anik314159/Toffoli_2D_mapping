#!/usr/bin/env python3
"""
P3 setting: Q = 2*n - 1.
Qiskit SABRE-layout-only + fixed embedded Alon-style 2D permutation routing.

- Toffoli layers are imported from a driver(controls) function.
- Each Toffoli triple is decomposed to a no-ancilla Clifford+T-style CX pattern.
- Routing metric is Alon SWAP depth summed over CX layers.
- Candidate grids use the minimum non-linear grid area >= 2*n - 1.

Default driver module can be changed with --driver-module.
Expected driver output:
    layers = [ [triple, triple, ...], [triple, ...], ... ]
where each triple is either [c1, t, c2] by default or [c1, c2, t] if requested.
"""

from __future__ import annotations

import argparse
import csv
import importlib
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
Permutation = Dict[int, int]
Placement = Dict[int, int]

# -----------------------------------------------------------------------------
# Grid + Alon router. The width < height normalization is intentionally kept.
# -----------------------------------------------------------------------------

def flat_to_xy(flat: int, width: int) -> Tuple[int, int]:
    return flat % width, flat // width


def xy_to_flat(x: int, y: int, width: int) -> int:
    return x + y * width


def grid_edges_undirected(rows: int, cols: int) -> List[Tuple[int, int]]:
    edges = []
    for r in range(rows):
        for c in range(cols):
            u = r * cols + c
            if c + 1 < cols:
                edges.append((u, u + 1))
            if r + 1 < rows:
                edges.append((u, u + cols))
    return edges


def grid_edges_directed(rows: int, cols: int) -> List[Tuple[int, int]]:
    edges = []
    for u, v in grid_edges_undirected(rows, cols):
        edges.append((u, v))
        edges.append((v, u))
    return edges


def are_adjacent(p: int, q: int, width: int) -> bool:
    px, py = flat_to_xy(p, width)
    qx, qy = flat_to_xy(q, width)
    return abs(px - qx) + abs(py - qy) == 1


def all_non_linear_grids(q: int) -> Tuple[int, List[Tuple[int, int]]]:
    def factor_pairs(n: int) -> List[Tuple[int, int]]:
        pairs = []
        for a in range(2, int(math.sqrt(n)) + 1):
            if n % a == 0:
                pairs.append((a, n // a))
        return pairs

    pairs = factor_pairs(q)
    if pairs:
        return q, pairs

    n = q + 1
    while True:
        pairs = factor_pairs(n)
        if pairs:
            return n, pairs
        n += 1


def path_permute(mapping: Dict[int, int], length: int) -> List[List[Swap]]:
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


def _apply_dest_swaps(swap_steps: List[List[Swap]], dest: Dict[Tuple[int, int], Tuple[int, int]], width: int) -> None:
    for step in swap_steps:
        for a, b in step:
            pa = flat_to_xy(a, width)
            pb = flat_to_xy(b, width)
            dest[pa], dest[pb] = dest[pb], dest[pa]


def route_permutation_2d(perm: Permutation, width: int, height: int) -> Tuple[List[List[Swap]], Dict[str, Any]]:
    n = width * height

    # Kept from your P3 routing code.
    if width < height:
        width, height = height, width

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

# -----------------------------------------------------------------------------
# Toffoli layers from driver + no-ancilla Clifford+T-style CNOT pattern.
# -----------------------------------------------------------------------------

NO_ANCILLA_CCX_CX_PATTERN = [
    (1, 2),  # CX(c2, t) if triple is (c1, t, c2)
    (0, 1),  # CX(c1, t)
    (1, 2),  # CX(c2, t)
    (0, 1),  # CX(c1, t)
    (0, 2),  # CX(c1, c2)
    (0, 2),  # CX(c1, c2)
]


def import_driver(module_name: str):
    module = importlib.import_module(module_name)
    if not hasattr(module, "driver"):
        raise AttributeError(f"Module {module_name!r} does not contain driver(controls)")
    return module.driver


def normalize_triple(triple: List[int], order: str) -> Tuple[int, int, int]:
    if len(triple) != 3:
        raise ValueError(f"Expected Toffoli triple of length 3, got {triple}")
    if order == "c1_t_c2":
        c1, t, c2 = triple
    elif order == "c1_c2_t":
        c1, c2, t = triple
    else:
        raise ValueError(f"Unknown triple order: {order}")
    return c1, t, c2


def cx_layers_from_toffoli_layers(toffoli_layers: List[List[List[int]]], triple_order: str) -> List[List[Tuple[int, int]]]:
    """
    For each Toffoli layer returned by driver(), combine the same CX stage across
    all Toffolis, preserving the parallelism of the original Toffoli layer.
    """
    cx_layers: List[List[Tuple[int, int]]] = []
    for toff_layer in toffoli_layers:
        stage_layers: List[List[Tuple[int, int]]] = [[] for _ in NO_ANCILLA_CCX_CX_PATTERN]
        for triple in toff_layer:
            c1, t, c2 = normalize_triple(triple, triple_order)
            wires = [c1, t, c2]
            for stage_i, (a, b) in enumerate(NO_ANCILLA_CCX_CX_PATTERN):
                stage_layers[stage_i].append((wires[a], wires[b]))
        cx_layers.extend([layer for layer in stage_layers if layer])
    return cx_layers


def circuit_from_cx_layers(num_qubits: int, cx_layers: List[List[Tuple[int, int]]]) -> QuantumCircuit:
    qc = QuantumCircuit(num_qubits)
    for layer in cx_layers:
        for u, v in layer:
            qc.cx(u, v)
    return qc

# -----------------------------------------------------------------------------
# Qiskit SABRE layout only.
# -----------------------------------------------------------------------------

def coupling_map_for_grid(rows: int, cols: int) -> CouplingMap:
    return CouplingMap(grid_edges_directed(rows, cols))


def qiskit_layout_placement(qc: QuantumCircuit, rows: int, cols: int, seed: int) -> Placement:
    coupling_map = coupling_map_for_grid(rows, cols)
    try:
        layout_pass = SabreLayout(coupling_map=coupling_map, seed=seed, skip_routing=True)
    except TypeError:
        layout_pass = SabreLayout(coupling_map=coupling_map, seed=seed)
    pm = PassManager([layout_pass])
    _ = pm.run(qc)
    layout = pm.property_set.get("layout", None)
    if layout is None:
        raise RuntimeError("SABRE layout pass did not produce a layout")

    placement: Placement = {}
    virtual_bits = None
    try:
        virtual_bits = layout.get_virtual_bits()
    except Exception:
        pass

    for i, q in enumerate(qc.qubits):
        phys = None
        try:
            phys = layout[q]
        except Exception:
            pass
        if phys is None and virtual_bits is not None:
            phys = virtual_bits.get(q, None)
        if phys is None:
            raise RuntimeError(f"Could not extract physical qubit for logical qubit {i}")
        placement[i] = int(phys)
    return placement

# -----------------------------------------------------------------------------
# Fixed Alon routing over CX layers.
# -----------------------------------------------------------------------------

def shortest_path_distances(rows: int, cols: int) -> Dict[int, Dict[int, int]]:
    G = nx.Graph()
    G.add_nodes_from(range(rows * cols))
    G.add_edges_from(grid_edges_undirected(rows, cols))
    return dict(nx.all_pairs_shortest_path_length(G))


def build_target_placement_for_cx_layer(layer: List[Tuple[int, int]], current: Placement, rows: int, cols: int, dist: Dict[int, Dict[int, int]]) -> Placement:
    N = rows * cols
    edges = grid_edges_undirected(rows, cols)
    target: Placement = {}
    used_positions = set()

    for c, t in layer:
        if c in target or t in target:
            continue
        pc, pt = current[c], current[t]
        if are_adjacent(pc, pt, cols) and pc not in used_positions and pt not in used_positions:
            target[c] = pc
            target[t] = pt
            used_positions.add(pc)
            used_positions.add(pt)
            continue

        best = None
        best_cost = None
        for u, v in edges:
            if u in used_positions or v in used_positions:
                continue
            cost_uv = dist[pc][u] + dist[pt][v]
            cost_vu = dist[pc][v] + dist[pt][u]
            if best_cost is None or cost_uv < best_cost:
                best_cost = cost_uv
                best = (u, v)
            if best_cost is None or cost_vu < best_cost:
                best_cost = cost_vu
                best = (v, u)
        if best is None:
            raise RuntimeError("Could not find a free grid edge for a CX layer")
        target[c], target[t] = best
        used_positions.add(best[0])
        used_positions.add(best[1])

    for q in sorted(current.keys()):
        if q in target:
            continue
        p = current[q]
        if p not in used_positions:
            target[q] = p
            used_positions.add(p)

    free_positions = [p for p in range(N) if p not in used_positions]
    for q in sorted(current.keys()):
        if q not in target:
            target[q] = free_positions.pop(0)
    return target


def placement_to_full_permutation(current: Placement, target: Placement, N: int) -> Permutation:
    perm: Permutation = {}
    for q, src in current.items():
        perm[src] = target[q]
    dummy_sources = [p for p in range(N) if p not in set(current.values())]
    dummy_targets = [p for p in range(N) if p not in set(target.values())]
    for s, d in zip(dummy_sources, dummy_targets):
        perm[s] = d
    if sorted(perm.keys()) != list(range(N)) or sorted(perm.values()) != list(range(N)):
        raise ValueError("Constructed full permutation is invalid")
    return perm


def layout_plus_alon_swap_depth(qc: QuantumCircuit, cx_layers: List[List[Tuple[int, int]]], rows: int, cols: int, seed: int, verbose: bool = False) -> Dict[str, Any]:
    N = rows * cols
    if N < qc.num_qubits:
        raise ValueError(f"Grid {rows}x{cols} has {N} sites but circuit needs {qc.num_qubits}")

    placement = qiskit_layout_placement(qc, rows, cols, seed)
    dist = shortest_path_distances(rows, cols)
    total_swap_depth = 0
    total_swaps = 0

    for layer_i, layer in enumerate(cx_layers):
        target = build_target_placement_for_cx_layer(layer, placement, rows, cols, dist)
        perm = placement_to_full_permutation(placement, target, N)
        swaps, info = route_permutation_2d(perm, width=cols, height=rows)
        total_swap_depth += info["total_steps"]
        total_swaps += info["total_swaps"]
        placement = target
        if verbose:
            print(f"    CX layer {layer_i}: gates={len(layer)}, swap_depth={info['total_steps']}, swaps={info['total_swaps']}")

    return {"swap_depth": total_swap_depth, "total_swaps": total_swaps, "num_cx_layers": len(cx_layers)}

# -----------------------------------------------------------------------------
# Sweep.
# -----------------------------------------------------------------------------

def run_sweep(n_min: int, n_max: int, seed: int, csv_path: str, driver_module: str, triple_order: str, verbose: bool):
    driver = import_driver(driver_module)
    compact_results = []
    all_rows = []

    for n_controls in range(n_min, n_max + 1):
        required_size = 2 * n_controls - 1
        grid_size_used, dims = all_non_linear_grids(required_size)
        toffoli_layers = driver(n_controls)
        cx_layers = cx_layers_from_toffoli_layers(toffoli_layers, triple_order)
        qc = circuit_from_cx_layers(required_size, cx_layers)

        grid_depths: Dict[Tuple[int, int], int] = {}
        if verbose:
            print(f"\nn={n_controls}, required={required_size}, grid_size_used={grid_size_used}, dims={dims}, cx_layers={len(cx_layers)}")

        for rows, cols in dims:
            metrics = layout_plus_alon_swap_depth(qc, cx_layers, rows, cols, seed, verbose)
            d = metrics["swap_depth"]
            grid_depths[(rows, cols)] = d
            all_rows.append({
                "layout": "sabre",
                "n_controls": n_controls,
                "required_size_2n_minus_1": required_size,
                "grid_size_used": grid_size_used,
                "rows": rows,
                "cols": cols,
                "swap_depth": d,
                "total_swaps": metrics["total_swaps"],
                "num_cx_layers": metrics["num_cx_layers"],
            })
            if verbose:
                print(f"  grid=({rows},{cols}) swap_depth={d} total_swaps={metrics['total_swaps']}")

        max_val = max(grid_depths.items(), key=lambda x: x[1])
        min_val = min(grid_depths.items(), key=lambda x: x[1])
        compact_results.append((max_val, min_val))
        print(f"n={n_controls}: ({max_val}, {min_val})")

    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()) if all_rows else [])
        if all_rows:
            writer.writeheader()
            writer.writerows(all_rows)
    return compact_results


def main():
    parser = argparse.ArgumentParser(description="P3 SABRE layout only + embedded Alon routing, no-ancilla CCX decomposition")
    parser.add_argument("--n-min", type=int, default=4)
    parser.add_argument("--n-max", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--csv", type=str, default="p3_sabre_layout_alon_noanc.csv")
    parser.add_argument("--driver-module", type=str, default="binary_tree_mapping_grid")
    parser.add_argument("--triple-order", choices=["c1_t_c2", "c1_c2_t"], default="c1_t_c2")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    results = run_sweep(args.n_min, args.n_max, args.seed, args.csv, args.driver_module, args.triple_order, args.verbose)
    print("\nCompact result array:")
    print(results)
    print(f"\nWrote per-grid results to: {args.csv}")


if __name__ == "__main__":
    main()