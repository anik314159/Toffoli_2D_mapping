from qiskit import QuantumCircuit
from qiskit.converters import circuit_to_dag
from qiskit.circuit import QuantumCircuit
# from decomposing.decomposer import replace_ccx_with_decomp
def create_circuit(n):
    qc = QuantumCircuit(2*n +1) #@n+1 because of grid 
    anc = n
    ctr = 0
    for i in range(0,n,2):
        qc.ccx(i,i+1,anc)
        anc+=1
        ctr = i

    ctr += 2
    while(anc != 2*n - 1):
        qc.ccx(ctr,ctr+1,anc)
        ctr += 2
        anc += 1
   
    return qc

qc = create_circuit(15)

def barrier_each_layer(qc: QuantumCircuit) -> QuantumCircuit:
    
    # Return a new circuit where a barrier is inserted after each DAG layer.
    # Preserves registers + operation ordering within each layer.
    
    dag = circuit_to_dag(qc)

    new_qc = QuantumCircuit(*qc.qregs, *qc.cregs, name=(qc.name + "_layer_barriers"))

    for layer in dag.layers():
        subdag = layer["graph"]
        # Append all ops in this layer
        for node in subdag.topological_op_nodes():
            new_qc.append(node.op, node.qargs, node.cargs)
        # Barrier across all qubits (you can also restrict if you want)
        new_qc.barrier(*new_qc.qubits)

    return new_qc


def list_toffolis_by_data_index(qc):
    toffoli_names = {"ccx", "mcx"}  # include multi-controlled-X too
    out = []
    for idx, (inst, qargs, cargs) in enumerate(qc.data):
        if inst.name in toffoli_names:
            out.append((idx, inst.name, [qc.qubits.index(q) for q in qargs]))
    return out

from qiskit.converters import circuit_to_dag

def qubit_indices_in_circuit(qc, qargs):
    # Works across many qiskit versions:
    return [qc.qubits.index(q) for q in qargs]

def list_ccx_qubit_indices(qc,n):
    ccx_list = []
    for i, (inst, qargs, cargs) in enumerate(qc.data):
        if inst.name == "ccx":
            qargs_p = qargs
            # qargs_p[1] , qargs_p[2] = qargs_p[2] , qargs_p[1]
            ccx_list.append({
                "instruction_i": i,  # where it appears in qc.data
                "qubits_global": [qc.qubits.index(q) for q in qargs_p]  # [c1, c2, t]
            })
    return ccx_list

# ccx_info = list_ccx_qubit_indices(qc)
from qiskit.converters import circuit_to_dag

def toffolis_by_layer(qc, names=("ccx",)):
    
    # Returns a list: layers[layer_i] = list of toffoli records in that layer.
    # Each record includes global qubit indices (indices in qc.qubits).
    def binary_tree_layer_counts(n_leaves):
        active = n_leaves
        layers = []

        while active > 1:
            gates = active // 2
            leftover = active % 2

            layers.append({
                "active_inputs": active,
                "nodes_or_gates": gates,
                "outputs": gates + leftover
            })

            active = gates + leftover

        return layers
    dag = circuit_to_dag(qc)
    layers = []
    n = (qc.num_qubits - 1) // 2
    k = 0
    input_count_arr = binary_tree_layer_counts(n)
    for layer_i, layer in enumerate(dag.layers()):
        # k += n//(2**(layer_i)) + n % (2**(layer_i)) 
        k += input_count_arr[layer_i]["nodes_or_gates"]

        subdag = layer["graph"]
        layer_toffs = []
        # "left-to-right" within the layer (topological within that layer)
        for i,node in enumerate(subdag.topological_op_nodes(),start=0):
            if node.op.name in names:
                qargs_p = list(node.qargs)
                # qargs_p[1] , qargs_p[2] = qargs_p[2] , qargs_p[1] #No need to think about placement at this stage
                # print(k) 
                layer_toffs.append({
                    "op": node.op.name,
                    "qubits_global": [qc.qubits.index(q) for q in qargs_p] + [n+k + i],  # controls...target
                })
        # keep only layers that have at least one toffoli (optional)
            # k+=1
        layers.append(layer_toffs)
    return layers

def print_toffolis_by_layer(qc, names=("ccx",), skip_empty=True,verbose=False):
    layers = toffolis_by_layer(qc, names=names)
    perm_final_set = []
    for layer_i, layer_toffs in enumerate(layers):
        if skip_empty and not layer_toffs:
            continue
        perm_final_p = []
        if verbose:
            print(f"Layer {layer_i}: {len(layer_toffs)} Toffoli-like ops")
        for j, rec in enumerate(layer_toffs):
            # j is the index *within this layer*
            if verbose:
                print(f"  [{j}] {rec['op']}  global_qubits={rec['qubits_global']}")
            perm_final_p.append(rec['qubits_global'])
        # perm_final_set.append(perm_final_p + [x for x in list(range(len(qc.qubits))) if x not in perm_final_p])
        perm_final_set.append(perm_final_p)
    return perm_final_set


def print_cnot_by_layer(qc, names=("cx",), skip_empty=True):
    dag = circuit_to_dag(qc)
    layers = []
    for layer in dag.layers():
        subdag = layer["graph"]
        layer_xors = []
        # "left-to-right" within the layer (topological within that layer)
        for node in subdag.topological_op_nodes():
            if node.op.name in names:
                qargs_p = list(node.qargs)
                qargs_p[1] , qargs_p[2] = qargs_p[2] , qargs_p[1]
                layer_xors.append({
                    "op": node.op.name,
                    "qubits_global": [qc.qubits.index(q) for q in qargs_p],  # controls...target
                })
        layers.append(layer_xors)
    perm_final_set = []
    for layer_i, layer_toffs in enumerate(layers):
        if skip_empty and not layer_toffs:
            continue
        perm_final_p = []
        cnot_gate_locations =[]
        print(f"Layer {layer_i}: {len(layer_toffs)} Toffoli-like ops")
        for j, rec in enumerate(layer_toffs):
            # j is the index *within this layer*
            print(f"  [{j}] {rec['op']}  global_qubits={rec['qubits_global']}")
            # perm_final_p
            cnot_gate_locations.append(rec["qubits_global"])
            # perm_final_p += rec['qubits_global']

        perm_final_set.append(cnot_gate_locations)
    return perm_final_set

# usage

# print(perm_final_set)

# from decomposing.logical_and_decomp import ccx_logical_and_gidney
# from placement.placement_simple import place_3qubit_nn

def driver(controls):
    qc = create_circuit(controls)
    perm_triples = print_toffolis_by_layer(qc, names=("ccx",), skip_empty=True)
    return perm_triples

import argparse
import json

# if __name__ == "__main__":
#         parser = argparse.ArgumentParser(description="Example: command-line args in Python")
#         parser.add_argument("-n", "--controls", type=int, default=15, help="Count")# optional
#         args = parser.parse_args()
#         ##zs
#         qc = create_circuit(args.controls)
#         perm_triples = print_toffolis_by_layer(qc, names=("ccx",), skip_empty=True)
        # print(perm_triples)
        # print(qc.depth())

        # qc = replace_ccx_with_decomp(qc,ccx_logical_and_gidney)
        # perm_tuples = print_cnot_by_layer(qc)
        # print(perm_final_set)
        #<Write code for generating perms for 2 qubit interaction layers> 
        # print(qc.depth())
        # with open("perm_triples.json", "w", encoding="utf-8") as f:
        #     json.dump(perm_tuples, f)
        # with open("/home/anikbb/2D_Toffoli/mapping_to_graphs/grid_placenroute/perm_tuples_grid.json", "w", encoding="utf-8") as f:
        #     json.dump(perm_triples, f)