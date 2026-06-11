#!/usr/bin/env python3
"""
DenseLayout-only + embedded Alon-style 2D permutation routing grid sweep.

Goal:
  Use Qiskit's DenseLayout pass only to generate the initial layout/placement.
  Use the same embedded Alon-style route_permutation_2d router for routing.

Output compact format, for each n_controls:
  [(((rows_max, cols_max), d_max), ((rows_min, cols_min), d_min)), ...]

Also writes CSV with all grid results.

Dependencies:
  pip install qiskit networkx

Example:
  python dense_layout_alon_routing_grid_sweep.py --n-min 3 --n-max 20
"""

from __future__ import annotations

from typing import Dict, List, Tuple, Any
from collections import defaultdict
import argparse
import csv
import itertools
import math
import networkx as nx
import networkx.algorithms.bipartite as bip_alg

from qiskit import QuantumCircuit
from qiskit.converters import circuit_to_dag
from qiskit.transpiler import CouplingMap, PassManager
from qiskit.transpiler.passes import DenseLayout


Swap = Tuple[int, int]
Permutation = Dict[int, int]      # flat_source_position -> flat_target_position
Placement = Dict[int, int]        # logical_qubit -> flat_physical_position


# -----------------------------------------------------------------------------
# Grid utilities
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
    """
    Return all factor-pair grid dimensions (rows, cols) for q if q is composite.
    If q is prime or has no non-linear grid, increment until a composite size is found.

    This follows the previous behavior:
      size = 2*n + 1
      if no non-linear grid exists, use the next size that has factor pairs.
    """
    def factor_pairs(n: int) -> List[Tuple[int, int]]:
        pairs = []
        for a in range(2, int(math.sqrt(n)) + 1):
            if n % a == 0:
                b = n // a
                pairs.append((a, b))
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


# -----------------------------------------------------------------------------
# Embedded Alon-style route_permutation_2d from your previous code
# -----------------------------------------------------------------------------

def path_permute(mapping: Dict[int, int], length: int) -> List[List[Swap]]:
    """
    Route a permutation on a path 0...length-1 using odd-even transposition sort.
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

    Input:
      perm[src_flat] = dst_flat

    Output:
      all_swaps: list of parallel swap layers
      info: total_steps is the swap depth under this router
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

    # Phase 1: column staging using repeated bipartite matching.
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

    # Fallback for any unscheduled items.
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

    # Phase 2: row routing.
    row_swaps_p2 = [
        [[(xy_to_flat(x0, y, width), xy_to_flat(x1, y, width)) for x0, x1 in step]
         for step in path_permute({x: dest[(x, y)][0] for x in range(width)}, width)]
        for y in range(height)
    ]
    phase2_swaps = _merge_parallel(row_swaps_p2)
    _apply_dest_swaps(phase2_swaps, dest, width)

    # Phase 3: final column routing.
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
# Circuit generation: n-MCT -> Toffoli tree -> Clifford+T CCX blocks
# -----------------------------------------------------------------------------

def create_jacques_mct_to_toffoli(n_controls: int) -> QuantumCircuit:
    """
    Binary-tree style MCT-to-Toffoli circuit.

    Qubits:
      controls: 0 ... n_controls-1
      tree ancillas / outputs: n_controls ... 2*n_controls-1
      spare clean ancilla: 2*n_controls

    Total qubits = 2*n_controls + 1.
    """
    qc = QuantumCircuit(2 * n_controls + 1, name=f"jacques_mct_{n_controls}")

    active = list(range(n_controls))
    next_anc = n_controls

    while len(active) > 1:
        new_active = []
        for i in range(0, len(active) - 1, 2):
            c1 = active[i]
            c2 = active[i + 1]
            out = next_anc
            qc.ccx(c1, c2, out)
            new_active.append(out)
            next_anc += 1
        if len(active) % 2 == 1:
            new_active.append(active[-1])
        active = new_active

    return qc


def append_clifford_t_toffoli(qc: QuantumCircuit, c1: int, c2: int, t: int, a: int) -> None:
    """
    One clean-ancilla Clifford+T Toffoli block, using H/S/T/Tdg/CX.
    The exact gate order follows the earlier image-based decomposition used in the previous scripts.
    """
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
    new_qc = QuantumCircuit(original.num_qubits, name=original.name + "_ct")

    for inst, qargs, cargs in original.data:
        qidx = [original.qubits.index(q) for q in qargs]
        if inst.name == "ccx":
            c1, c2, t = qidx
            append_clifford_t_toffoli(new_qc, c1, c2, t, decomp_ancilla)
        else:
            new_qc.append(inst, qidx, [])

    return new_qc


def cnot_layers(qc: QuantumCircuit) -> List[List[Tuple[int, int]]]:
    """Return CX layers as [(control, target), ...] from DAG layers."""
    dag = circuit_to_dag(qc)
    layers: List[List[Tuple[int, int]]] = []

    for layer in dag.layers():
        subdag = layer["graph"]
        current = []
        for node in subdag.topological_op_nodes():
            if node.op.name == "cx":
                q0, q1 = [qc.qubits.index(q) for q in node.qargs]
                current.append((q0, q1))
        if current:
            layers.append(current)

    return layers


# -----------------------------------------------------------------------------
# Qiskit DenseLayout initial layout only
# -----------------------------------------------------------------------------

def coupling_map_for_grid(rows: int, cols: int) -> CouplingMap:
    # Directed edges are safest for Qiskit CX coupling maps.
    return CouplingMap(grid_edges_directed(rows, cols))


def extract_logical_to_physical_layout(qc: QuantumCircuit, layout_obj) -> Placement:
    """
    Extract logical_qubit_index -> physical_qubit_index from a Qiskit Layout.

    Qiskit Layout normally supports:
        layout[virtual_qubit] -> physical_index
    and:
        layout.get_virtual_bits() -> {virtual_qubit: physical_index}
    """
    placement: Placement = {}

    for logical_idx, qubit in enumerate(qc.qubits):
        phys = None

        try:
            phys = layout_obj[qubit]
        except Exception:
            pass

        if phys is None:
            try:
                phys = layout_obj.get_virtual_bits().get(qubit, None)
            except Exception:
                pass

        if phys is None:
            raise RuntimeError(
                f"Could not extract physical qubit for logical qubit {logical_idx}. "
                "Check your Qiskit Layout object format."
            )

        placement[logical_idx] = int(phys)

    return placement


def dense_initial_placement(qc: QuantumCircuit, rows: int, cols: int) -> Placement:
    """
    Run Qiskit's DenseLayout pass only and return logical_qubit -> flat_physical_position.

    Important:
        This does NOT use SABRE layout, SABRE routing, or any Qiskit routing pass.
        The output placement is routed by the embedded Alon router below.
    """
    coupling_map = coupling_map_for_grid(rows, cols)
    layout_pass = DenseLayout(coupling_map=coupling_map)
    pm = PassManager([layout_pass])
    _ = pm.run(qc)

    layout = pm.property_set.get("layout", None)
    if layout is None:
        raise RuntimeError("DenseLayout pass did not produce a layout.")

    return extract_logical_to_physical_layout(qc, layout)

# -----------------------------------------------------------------------------
# Alon-routing of CX layers after DenseLayout initial layout
# -----------------------------------------------------------------------------

def shortest_path_distances(rows: int, cols: int) -> Dict[int, Dict[int, int]]:
    G = nx.Graph()
    G.add_nodes_from(range(rows * cols))
    G.add_edges_from(grid_edges_undirected(rows, cols))
    return dict(nx.all_pairs_shortest_path_length(G))


def build_target_placement_for_cx_layer(
    layer: List[Tuple[int, int]],
    current: Placement,
    rows: int,
    cols: int,
    dist: Dict[int, Dict[int, int]],
) -> Placement:
    """
    Given a CX layer and current logical->physical placement, choose a target placement
    where every CX pair in the layer occupies one grid edge.

    SABRE is not used here. This is only the deterministic target construction needed
    so the fixed Alon permutation router has a concrete permutation to route.
    """
    N = rows * cols
    edges = grid_edges_undirected(rows, cols)

    target: Placement = {}
    used_positions = set()

    for c, t in layer:
        if c in target or t in target:
            # DAG CX layers should be qubit-disjoint, but skip defensively.
            continue

        pc = current[c]
        pt = current[t]

        # If already adjacent and positions are free, keep them.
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
            raise RuntimeError("Could not find free edge for CX layer target placement.")

        target[c] = best[0]
        target[t] = best[1]
        used_positions.add(best[0])
        used_positions.add(best[1])

    # Keep inactive logical qubits as close as possible: first keep current position if free,
    # then fill remaining positions arbitrarily.
    all_positions = set(range(N))
    free_positions = [p for p in range(N) if p not in used_positions]

    for q in sorted(current.keys()):
        if q in target:
            continue
        p = current[q]
        if p in all_positions and p not in used_positions:
            target[q] = p
            used_positions.add(p)

    free_positions = [p for p in range(N) if p not in used_positions]
    for q in sorted(current.keys()):
        if q not in target:
            target[q] = free_positions.pop(0)

    return target


def placement_to_full_permutation(current: Placement, target: Placement, N: int) -> Permutation:
    """
    Convert logical placement movement into a full physical permutation.

    Each physical position contains either a logical token or a dummy token.
    perm[src_position] = target_position.
    """
    perm: Dict[int, int] = {}

    occupied_current = set(current.values())
    occupied_target = set(target.values())

    if len(occupied_current) != len(current):
        raise ValueError("Current placement is not injective.")
    if len(occupied_target) != len(target):
        raise ValueError("Target placement is not injective.")

    for q, src in current.items():
        perm[src] = target[q]

    # Dummy tokens occupy all remaining physical positions and move to remaining target positions.
    dummy_sources = [p for p in range(N) if p not in occupied_current]
    dummy_targets = [p for p in range(N) if p not in occupied_target]

    for src, dst in zip(dummy_sources, dummy_targets):
        perm[src] = dst

    if sorted(perm.keys()) != list(range(N)) or sorted(perm.values()) != list(range(N)):
        raise ValueError("Constructed full permutation is invalid.")

    return perm


def dense_dense_layout_plus_alon_swap_depth(
    qc: QuantumCircuit,
    rows: int,
    cols: int,
    verbose: bool = False,
) -> Dict[str, Any]:
    N = rows * cols
    if N < qc.num_qubits:
        raise ValueError(f"Grid {rows}x{cols} has {N} sites but circuit has {qc.num_qubits} qubits")

    placement = dense_initial_placement(qc, rows, cols)
    layers = cnot_layers(qc)
    dist = shortest_path_distances(rows, cols)

    total_swap_depth = 0
    total_swaps = 0
    routed_layers = 0

    for layer_i, layer in enumerate(layers):
        target = build_target_placement_for_cx_layer(layer, placement, rows, cols, dist)
        perm = placement_to_full_permutation(placement, target, N)
        swaps, info = route_permutation_2d(perm, width=cols, height=rows)

        total_swap_depth += info["total_steps"]
        total_swaps += info["total_swaps"]
        routed_layers += 1
        placement = target

        if verbose:
            print(
                f"    CX layer {layer_i}: gates={len(layer)}, "
                f"swap_depth={info['total_steps']}, swaps={info['total_swaps']}"
            )

    return {
        "swap_depth": total_swap_depth,
        "total_swaps": total_swaps,
        "num_cx_layers": len(layers),
        "routed_layers": routed_layers,
    }


# -----------------------------------------------------------------------------
# Sweep
# -----------------------------------------------------------------------------

def run_sweep(n_min: int, n_max: int, csv_path: str, verbose: bool = False):
    compact_results = []
    all_rows = []

    for n_controls in range(n_min, n_max + 1):
        size = 2 * n_controls + 1
        grid_size_used, dims = all_non_linear_grids(size)

        qc_toff = create_jacques_mct_to_toffoli(n_controls)
        qc_ct = decompose_ccx_to_clifford_t(qc_toff, n_controls)

        grid_depths: Dict[Tuple[int, int], int] = {}

        if verbose:
            print(f"\nn={n_controls}, requested_size={size}, grid_size_used={grid_size_used}, dims={dims}")

        for rows, cols in dims:
            metrics = dense_dense_layout_plus_alon_swap_depth(
                qc_ct,
                rows=rows,
                cols=cols,
                verbose=verbose,
            )
            d = metrics["swap_depth"]
            grid_depths[(rows, cols)] = d

            all_rows.append({
                "layout_method": "dense",
                "n_controls": n_controls,
                "requested_size_2n_plus_1": size,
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

    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "layout_method",
                "n_controls",
                "requested_size_2n_plus_1",
                "grid_size_used",
                "rows",
                "cols",
                "swap_depth",
                "total_swaps",
                "num_cx_layers",
            ],
        )
        writer.writeheader()
        writer.writerows(all_rows)

    return compact_results


def main():
    parser = argparse.ArgumentParser(
        description="Qiskit DenseLayout only + embedded Alon-style routing over all non-linear grids."
    )
    parser.add_argument("--n-min", type=int, default=4)
    parser.add_argument("--n-max", type=int, default=64)
    parser.add_argument("--csv", type=str, default="dense_layout_alon_all.csv")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    results = run_sweep(
        n_min=args.n_min,
        n_max=args.n_max,
        csv_path=args.csv,
        verbose=args.verbose,
    )

    print(results)
    print(f"\nWrote per-grid results to: {args.csv}")


if __name__ == "__main__":
    main()