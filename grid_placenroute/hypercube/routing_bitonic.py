import math
import itertools
import random
from collections import defaultdict

import matplotlib.pyplot as plt
from qiskit import QuantumCircuit

def bitonic_comparator_layers(num_vertices):
    """
    Generate bitonic sorting comparator layers.

    The wire index is the hypercube vertex label 0, ..., 2^r - 1.

    Each comparator is:
        (i, j, ascending)

    The pair (i, j) always differs in exactly one bit, so it corresponds
    to a hypercube edge.
    """
    N = num_vertices
    if N & (N - 1) != 0:
        raise ValueError("Bitonic sorting requires N to be a power of two.")

    layers = []

    k = 2
    while k <= N:
        j = k // 2
        while j > 0:
            layer = []

            for i in range(N):
                ixj = i ^ j

                if ixj > i:
                    ascending = (i & k) == 0
                    layer.append((i, ixj, ascending))

            layers.append(layer)
            j //= 2

        k *= 2

    return layers


def route_by_bitonic_actual_swaps(vertex_to_token, target_vertex_by_token):
    """
    Use bitonic sorting to route tokens to their target vertices.

    Each token has a key:
        key(token) = target_vertex_by_token[token]

    Sorting tokens by this key places each token at its target vertex.

    We insert only the compare-exchanges that actually swap into a
    Qiskit circuit, layer by layer.

    Returns:
        new_vertex_to_token
        qiskit_circuit
        actual_swap_layers
    """
    N = len(vertex_to_token)

    array = [vertex_to_token[v] for v in range(N)]
    layers = bitonic_comparator_layers(N)

    qc = QuantumCircuit(N)
    actual_swap_layers = []

    for layer in layers:
        swaps_this_layer = []

        for i, j, ascending in layer:
            key_i = target_vertex_by_token[array[i]]
            key_j = target_vertex_by_token[array[j]]

            do_swap = False

            if ascending:
                if key_i > key_j:
                    do_swap = True
            else:
                if key_i < key_j:
                    do_swap = True

            if do_swap:
                array[i], array[j] = array[j], array[i]
                swaps_this_layer.append((i, j))

        if swaps_this_layer:
            for i, j in swaps_this_layer:
                qc.swap(i, j)

            actual_swap_layers.append(swaps_this_layer)

    new_vertex_to_token = {v: array[v] for v in range(N)}

    # Verify routing correctness.
    for v in range(N):
        token = new_vertex_to_token[v]
        assert target_vertex_by_token[token] == v

    return new_vertex_to_token, qc, actual_swap_layers


def qiskit_swap_depth(qc):
    """
    Since the circuit only contains SWAP gates, circuit.depth()
    is the SWAP depth.
    """
    return qc.depth()
