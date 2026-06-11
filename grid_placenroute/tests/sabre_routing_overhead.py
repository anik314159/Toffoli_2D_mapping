#!/usr/bin/env python3
"""
Sweep SABRE routing over all minimal rectangular grid coupling graphs for each n.

For each n_controls:
    required qubits Q = 2*n_controls + 1
    candidate grids = all unique minimal rectangles (r, ceil(Q/r)) with r <= c
                      and optionally excluding 1 x Q line grids by default.

For each candidate grid, the script:
    1. builds the Jacques-style MCT-to-Toffoli circuit,
    2. decomposes each CCX to the Clifford+T Toffoli gadget from the provided diagram,
    3. routes with SABRE,
    4. computes routing depth overhead:
           routed_depth_after_SABRE - logical_Clifford_T_depth_before_routing
    5. returns the max/min overhead with the corresponding grid dimensions.

Main output list format:
    [
        (((dim_for_max), d_max), ((dim_for_min), d_min)),
        ...
    ]
where the index/order corresponds to n = n_min, n_min+1, ..., n_max.

Example:
    python sabre_grid_sweep_minmax.py --n-min 3 --n-max 20

Optional CSV output includes all candidate grids and their metrics.
"""

from __future__ import annotations

import argparse
import ast
import csv
import math
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

from qiskit import QuantumCircuit
from qiskit.transpiler import CouplingMap, generate_preset_pass_manager


Edge = Tuple[int, int]
Dim = Tuple[int, int]


# -----------------------------------------------------------------------------
# Hardware graph helpers
# -----------------------------------------------------------------------------
from qiskit.converters import circuit_to_dag

def swap_depth_f(qc):
    dag = circuit_to_dag(qc)
    depth = 0

    for layer in dag.layers():
        subdag = layer["graph"]
        has_swap = any(
            node.op.name == "swap"
            for node in subdag.topological_op_nodes()
        )
        if has_swap:
            depth += 1

    return depth

def grid_edges(rows: int, cols: int, bidirectional: bool = True) -> List[Edge]:
    """Return nearest-neighbour edges for a rows x cols rectangular grid."""
    edges: List[Edge] = []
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


def minimal_grid_dims_for_size(
    num_qubits: int,
    include_line: bool = False,
    max_extra_qubits: int | None = None,
) -> List[Dim]:
    """
    Generate all unique minimal rectangular grids for a required number of qubits.

    For each possible smaller side r, choose the smallest c such that r*c >= num_qubits.
    This gives finite candidates such as:
        Q=11 -> (2,6), (3,4)
        Q=15 -> (2,8), (3,5), (4,4)

    By default, line grids (1, Q) are excluded because they are usually too degenerate
    for the grid-routing comparison. Use --include-line to include them.
    """
    if num_qubits <= 0:
        raise ValueError("num_qubits must be positive")

    dims: List[Dim] = []
    seen = set()

    start = 1 if include_line else 2
    max_small_side = int(math.ceil(math.sqrt(num_qubits)))

    for r in range(start, max_small_side + 1):
        c = int(math.ceil(num_qubits / r))
        a, b = min(r, c), max(r, c)

        if max_extra_qubits is not None and a * b - num_qubits > max_extra_qubits:
            continue

        if (a, b) not in seen:
            seen.add((a, b))
            dims.append((a, b))

    return dims


# -----------------------------------------------------------------------------
# Jacques-style MCT-to-Toffoli construction
# -----------------------------------------------------------------------------

def create_jacques_mct_to_toffoli(n_controls: int) -> QuantumCircuit:
    """
    Binary-tree decomposition of an n-controlled Toffoli into CCX gates.

    Qubit convention:
        controls:                  0, ..., n_controls - 1
        tree-output ancillas:       n_controls, ..., 2*n_controls - 1
        reusable CT clean ancilla:  2*n_controls

    Total qubits:
        2*n_controls + 1
    """
    if n_controls < 2:
        raise ValueError("n_controls must be at least 2")

    qc = QuantumCircuit(2 * n_controls + 1, name=f"jacques_mct_{n_controls}")

    active = list(range(n_controls))
    next_ancilla = n_controls

    while len(active) > 1:
        next_active: List[int] = []

        for i in range(0, len(active) - 1, 2):
            c1 = active[i]
            c2 = active[i + 1]
            target = next_ancilla
            qc.ccx(c1, c2, target)
            next_active.append(target)
            next_ancilla += 1

        if len(active) % 2 == 1:
            next_active.append(active[-1])

        active = next_active

    return qc


# -----------------------------------------------------------------------------
# Clifford+T Toffoli decomposition
# -----------------------------------------------------------------------------

def append_clifford_t_toffoli(
    qc: QuantumCircuit,
    c1: int,
    c2: int,
    target: int,
    clean_ancilla: int,
) -> None:
    """
    Clifford+T Toffoli gadget matching the provided image.

    Gate set:
        H, S, T, Tdg, CX
    """
    qc.h(target)

    qc.cx(c2, clean_ancilla)
    qc.cx(c1, target)
    qc.cx(c2, target)
    qc.cx(c1, clean_ancilla)

    qc.tdg(c1)
    qc.tdg(c2)
    qc.t(target)
    qc.t(clean_ancilla)

    qc.cx(c2, target)
    qc.cx(c1, target)
    qc.cx(c2, clean_ancilla)
    qc.cx(c1, clean_ancilla)

    qc.h(target)
    qc.s(target)


def decompose_ccx_to_clifford_t(original: QuantumCircuit, n_controls: int) -> QuantumCircuit:
    """Replace every CCX by the Clifford+T gadget using qubit 2*n as reusable clean ancilla."""
    clean_ancilla = 2 * n_controls
    new_qc = QuantumCircuit(original.num_qubits, name=original.name + "_clifford_t")

    for inst, qargs, cargs in original.data:
        qidx = [original.qubits.index(q) for q in qargs]

        if inst.name == "ccx":
            c1, c2, target = qidx
            append_clifford_t_toffoli(new_qc, c1, c2, target, clean_ancilla)
        else:
            new_qc.append(inst, qidx, [])

    return new_qc


# -----------------------------------------------------------------------------
# SABRE routing
# -----------------------------------------------------------------------------

def route_with_sabre(
    qc: QuantumCircuit,
    coupling_edges: Sequence[Edge],
    seed: int = 42,
    optimization_level: int = 0,
    keep_swap_gate: bool = True,
) -> QuantumCircuit:
    """Route a Clifford+T circuit using SABRE."""
    coupling_map = CouplingMap(list(coupling_edges))

    if keep_swap_gate:
        basis_gates = ["cx", "h", "s", "sdg", "t", "tdg", "swap"]
    else:
        basis_gates = ["cx", "h", "s", "sdg", "t", "tdg"]

    pm = generate_preset_pass_manager(
        optimization_level=optimization_level,
        coupling_map=coupling_map,
        basis_gates=basis_gates,
        layout_method="sabre",
        routing_method="sabre",
        seed_transpiler=seed,
    )

    return pm.run(qc)


def metric_value(row: Dict[str, int | float | str], metric: str) -> int | float:
    if metric not in row:
        raise KeyError(f"Unknown metric {metric!r}. Available keys: {sorted(row.keys())}")
    value = row[metric]
    if not isinstance(value, (int, float)):
        raise TypeError(f"Metric {metric!r} is not numeric")
    return value


def evaluate_one_grid(
    qc_ct: QuantumCircuit,
    n_controls: int,
    dim: Dim,
    seed: int,
    optimization_level: int,
    keep_swap_gate: bool,
) -> Dict[str, int | float | str]:
    rows, cols = dim
    routed = route_with_sabre(
        qc_ct,
        coupling_edges=grid_edges(rows, cols, bidirectional=True),
        seed=seed,
        optimization_level=optimization_level,
        keep_swap_gate=keep_swap_gate,
    )

    before_depth = qc_ct.depth()
    after_depth = routed.depth()
    routed_ops = routed.count_ops()
    swap_depth = swap_depth_f(routed)
    return {
        "n_controls": n_controls,
        "required_qubits": 2 * n_controls + 1,
        "grid_rows": rows,
        "grid_cols": cols,
        "grid_qubits": rows * cols,
        "logical_ct_depth_before_routing": before_depth,
        "sabre_routed_depth": after_depth,
        "sabre_depth_overhead": swap_depth,
        "sabre_depth_ratio": after_depth / before_depth if before_depth else 0.0,
        "sabre_swap_count": routed_ops.get("swap", 0),
        "routed_cx_count": routed_ops.get("cx", 0),
        "total_ops_after_routing": sum(routed_ops.values()),
    }


def sweep_grids_for_n(
    n_controls: int,
    seed: int = 42,
    optimization_level: int = 0,
    keep_swap_gate: bool = True,
    include_line: bool = False,
    max_extra_qubits: int | None = None,
) -> List[Dict[str, int | float | str]]:
    """Evaluate all candidate minimal grids for one n_controls value."""
    qc_toffoli = create_jacques_mct_to_toffoli(n_controls)
    # qc_ct = decompose_ccx_to_clifford_t(qc_toffoli, n_controls)
    qc_ct = qc_toffoli

    dims = minimal_grid_dims_for_size(
        num_qubits=qc_ct.num_qubits,
        include_line=include_line,
        max_extra_qubits=max_extra_qubits,
    )

    if not dims:
        raise ValueError(f"No candidate grids found for n={n_controls}, Q={qc_ct.num_qubits}")

    return [
        evaluate_one_grid(
            qc_ct=qc_ct,
            n_controls=n_controls,
            dim=dim,
            seed=seed,
            optimization_level=optimization_level,
            keep_swap_gate=keep_swap_gate,
        )
        for dim in dims
    ]


def minmax_summary_for_n(
    n_controls: int,
    metric: str = "sabre_depth_overhead",
    seed: int = 42,
    optimization_level: int = 0,
    keep_swap_gate: bool = True,
    include_line: bool = False,
    max_extra_qubits: int | None = None,
) -> Tuple[Tuple[Dim, int | float], Tuple[Dim, int | float], List[Dict[str, int | float | str]]]:
    """
    Return:
        ((dim_max, value_max), (dim_min, value_min), all_rows)
    """
    rows = sweep_grids_for_n(
        n_controls=n_controls,
        seed=seed,
        optimization_level=optimization_level,
        keep_swap_gate=keep_swap_gate,
        include_line=include_line,
        max_extra_qubits=max_extra_qubits,
    )

    max_row = max(rows, key=lambda r: metric_value(r, metric))
    min_row = min(rows, key=lambda r: metric_value(r, metric))

    dim_max = (int(max_row["grid_rows"]), int(max_row["grid_cols"]))
    dim_min = (int(min_row["grid_rows"]), int(min_row["grid_cols"]))

    return (
        (dim_max, metric_value(max_row, metric)),
        (dim_min, metric_value(min_row, metric)),
        rows,
    )


def minmax_summary_array(
    n_min: int,
    n_max: int,
    metric: str = "sabre_depth_overhead",
    seed: int = 42,
    optimization_level: int = 0,
    keep_swap_gate: bool = True,
    include_line: bool = False,
    max_extra_qubits: int | None = None,
) -> Tuple[List[Tuple[Tuple[Dim, int | float], Tuple[Dim, int | float]]], List[Dict[str, int | float | str]]]:
    """
    Returns:
        compact_array, all_rows

    compact_array format:
        [
            (((r_max, c_max), d_max), ((r_min, c_min), d_min)),
            ...
        ]
    """
    compact = []
    all_rows: List[Dict[str, int | float | str]] = []

    for n in range(n_min, n_max + 1):
        max_pair, min_pair, rows = minmax_summary_for_n(
            n_controls=n,
            metric=metric,
            seed=seed,
            optimization_level=optimization_level,
            keep_swap_gate=keep_swap_gate,
            include_line=include_line,
            max_extra_qubits=max_extra_qubits,
        )
        compact.append((max_pair, min_pair))
        all_rows.extend(rows)

    return compact, all_rows


# -----------------------------------------------------------------------------
# Output helpers and CLI
# -----------------------------------------------------------------------------

def write_csv(rows: Sequence[Dict[str, int | float | str]], outfile: Path) -> None:
    if not rows:
        return
    outfile.parent.mkdir(parents=True, exist_ok=True)
    with outfile.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def write_array(compact_array, outfile: Path) -> None:
    outfile.parent.mkdir(parents=True, exist_ok=True)
    with outfile.open("w", encoding="utf-8") as f:
        f.write(repr(compact_array))
        f.write("\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Sweep SABRE over all minimal grid dimensions and return max/min routing overhead."
    )
    parser.add_argument("--n-min", type=int, default=4, help="Minimum number of controls")
    parser.add_argument("--n-max", type=int, default=40, help="Maximum number of controls")
    parser.add_argument("--seed", type=int, default=42, help="SABRE/Qiskit transpiler seed")
    parser.add_argument("--optimization-level", type=int, default=0, choices=[0, 1, 2, 3])
    parser.add_argument("--decompose-swaps", action="store_true", help="Do not keep SWAP as visible basis gate")
    parser.add_argument("--include-line", action="store_true", help="Also include 1 x Q line grids")
    parser.add_argument(
        "--max-extra-qubits",
        type=int,
        default=None,
        help="Optional filter: keep only grids with rows*cols - (2*n+1) <= this value",
    )
    parser.add_argument(
        "--metric",
        type=str,
        default="sabre_depth_overhead",
        choices=[
            "sabre_depth_overhead",
            "sabre_routed_depth",
            "sabre_swap_count",
            "routed_cx_count",
            "total_ops_after_routing",
        ],
        help="Metric used to select max/min grid",
    )
    parser.add_argument("--csv-out", type=Path, default=Path("sabre_grid_sweep_all.csv"))
    parser.add_argument("--array-out", type=Path, default=Path("sabre_grid_minmax_array.txt"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    compact_array, all_rows = minmax_summary_array(
        n_min=args.n_min,
        n_max=args.n_max,
        metric=args.metric,
        seed=args.seed,
        optimization_level=args.optimization_level,
        keep_swap_gate=not args.decompose_swaps,
        include_line=args.include_line,
        max_extra_qubits=args.max_extra_qubits,
    )

    write_csv(all_rows, args.csv_out)
    write_array(compact_array, args.array_out)

    print("Compact max/min array:")
    print(compact_array)
    print(f"\nWrote all grid results to: {args.csv_out}")
    print(f"Wrote compact array to:    {args.array_out}")


if __name__ == "__main__":
    main()
