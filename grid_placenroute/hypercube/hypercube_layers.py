"""
hypercube_layers.py

Layer-generation file.  Keep this file in the same directory as
`driver_hypercube_square_plots.py`.

The main public function is:

    driver(controls)

It returns the actual Toffoli layers produced by the binary-tree circuit.
The plotting driver uses len(layer) for each returned layer, rather than
assuming layer counts internally.
"""

from __future__ import annotations

from typing import List

try:
    from qiskit import QuantumCircuit
    from qiskit.converters import circuit_to_dag
except Exception as exc:  # pragma: no cover
    QuantumCircuit = None
    circuit_to_dag = None
    _QISKIT_IMPORT_ERROR = exc
else:
    _QISKIT_IMPORT_ERROR = None


def create_circuit(n: int):
    """
    Create the binary-tree style CCX circuit used to return layers.

    This follows the user's original code.  The circuit allocation is kept as
    2*n + 1 because that is how the layer-returning code was written.  The
    placement driver separately chooses the minimum hypercube dimension using
    the requested physical requirement 2*n - 1.
    """
    if QuantumCircuit is None:
        raise ImportError(
            "qiskit is required for create_circuit/driver. Original import error: "
            f"{_QISKIT_IMPORT_ERROR}"
        )

    qc = QuantumCircuit(2 * n + 1)
    anc = n
    ctr = 0

    for i in range(0, n, 2):
        if i + 1 < n:
            qc.ccx(i, i + 1, anc)
            anc += 1
            ctr = i

    ctr += 2

    while anc != 2 * n - 1:
        qc.ccx(ctr, ctr + 1, anc)
        ctr += 2
        anc += 1

    return qc


def binary_tree_layer_counts(n_leaves: int):
    active = n_leaves
    layers = []

    while active > 1:
        gates = active // 2
        leftover = active % 2
        layers.append(
            {
                "active_inputs": active,
                "nodes_or_gates": gates,
                "outputs": gates + leftover,
            }
        )
        active = gates + leftover

    return layers


def toffolis_by_layer(qc, names=("ccx",)) -> List[List[List[int]]]:
    """
    Return Toffoli-like gates grouped by DAG layer.

    Return format:
        layers[layer_i] = [gate_0, gate_1, ...]
        gate_j = list of global qubit indices
    """
    if circuit_to_dag is None:
        raise ImportError(
            "qiskit is required for toffolis_by_layer. Original import error: "
            f"{_QISKIT_IMPORT_ERROR}"
        )

    dag = circuit_to_dag(qc)
    layers = []

    n = (qc.num_qubits - 1) // 2
    k = 0
    input_count_arr = binary_tree_layer_counts(n)

    for layer_i, layer in enumerate(dag.layers()):
        if layer_i < len(input_count_arr):
            k += input_count_arr[layer_i]["nodes_or_gates"]

        subdag = layer["graph"]
        layer_toffs = []

        for i, node in enumerate(subdag.topological_op_nodes(), start=0):
            if node.op.name in names:
                qargs_p = list(node.qargs)
                # Same convention as the user's uploaded layer code.
                layer_toffs.append([qc.qubits.index(q) for q in qargs_p] + [n + k + i])

        if layer_toffs:
            layers.append(layer_toffs)

    return layers


def driver(controls: int) -> List[List[List[int]]]:
    qc = create_circuit(controls)
    return toffolis_by_layer(qc, names=("ccx",))


if __name__ == "__main__":
    import argparse
    import json

    parser = argparse.ArgumentParser()
    parser.add_argument("-c", "--controls", type=int, default=15)
    args = parser.parse_args()

    layers = driver(args.controls)
    print(json.dumps(layers, indent=2))
    print("layer_counts =", [len(layer) for layer in layers])