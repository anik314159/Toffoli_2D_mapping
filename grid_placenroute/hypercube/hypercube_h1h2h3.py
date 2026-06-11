import math
import itertools
import random

import matplotlib.pyplot as plt

from routing_bitonic import route_by_bitonic_actual_swaps, qiskit_swap_depth
from binary_tree_mapping_grid import driver


# ============================================================
# Basic hypercube utilities
# ============================================================

def min_hypercube_dim(num_qubits):
    return math.ceil(math.log2(num_qubits))


def hypercube_vertices(r):
    return list(range(2 ** r))


def flip_bit(x, i):
    return x ^ (1 << i)


def hamming_distance(u, v):
    return (u ^ v).bit_count()


def bitonic_worst_case_depth(r):
    """
    Worst-case bitonic comparator-layer depth on Q_r.
    """
    return r * (r + 1) // 2


# ============================================================
# Optimal 4-cycle packing in the hypercube
# ============================================================

def optimal_square_motifs_hypercube(r, dims=(0, 1)):
    """
    Optimal vertex-disjoint square packing in Q_r.

    The square is stored in cyclic order:
        v00, v10, v11, v01

    Therefore the diagonal pairs are:
        (v00, v11)
        (v10, v01)
    """
    if r < 2:
        raise ValueError("Need r >= 2 to form 4-cycles in Q_r.")

    i, j = dims
    motifs = []

    for v in hypercube_vertices(r):
        if ((v >> i) & 1) == 0 and ((v >> j) & 1) == 0:
            v00 = v
            v10 = flip_bit(v, i)
            v01 = flip_bit(v, j)
            v11 = flip_bit(flip_bit(v, i), j)

            square = (v00, v10, v11, v01)

            motifs.append({
                "id": len(motifs),
                "vertices": square,
                "base": v,
                "dims": dims,
                "diagonals": ((v00, v11), (v10, v01))
            })

    return motifs


def optimal_square_packing_number(r):
    return 2 ** (r - 2)


# ============================================================
# Driver layer utilities
# ============================================================

def get_driver_layers(num_controls):
    """
    Get the 4-qubit Toffoli-unit layers from the external driver.

    Expected structure:
        layers = [
            [(q0, q1, q2, q3), ...],
            [(q4, q5, q6, q7), ...],
            ...
        ]
    """
    layers = driver(num_controls)

    if not layers:
        raise ValueError("driver(num_controls) returned no layers.")

    for li, layer in enumerate(layers):
        for gi, gadget in enumerate(layer):
            if len(gadget) != 4:
                raise ValueError(
                    f"Expected every driver unit to have 4 qubits. "
                    f"Layer {li}, gadget {gi} has length {len(gadget)}: {gadget}"
                )

    return layers


def num_logical_qubits_from_layers(layers):
    """
    Compute logical-qubit count from the labels produced by the driver.

    Assumption:
        logical qubits are integer-labelled and lie in 0, ..., max_label.
    """
    all_qubits = set()

    for layer in layers:
        for gadget in layer:
            all_qubits.update(gadget)

    if not all_qubits:
        raise ValueError("No qubits found in driver layers.")

    if not all(isinstance(q, int) and q >= 0 for q in all_qubits):
        raise ValueError(
            "This script expects driver qubit labels to be non-negative integers."
        )

    return max(all_qubits) + 1


# ============================================================
# 1. Placement by the heuristics
# ============================================================

def initial_vertex_to_token(num_logical_qubits, num_vertices, seed=7):
    """
    Random initial placement.

    Tokens:
        logical qubits are integers 0, ..., num_logical_qubits - 1.
        dummy tokens are tuples ("dummy", k).
    """
    rng = random.Random(seed)

    vertices = list(range(num_vertices))
    rng.shuffle(vertices)

    vertex_to_token = {}

    for q in range(num_logical_qubits):
        vertex_to_token[vertices[q]] = q

    dummy_id = 0
    for v in range(num_vertices):
        if v not in vertex_to_token:
            vertex_to_token[v] = ("dummy", dummy_id)
            dummy_id += 1

    return vertex_to_token


def logical_position_map(vertex_to_token, num_logical_qubits):
    """
    pi(q) = current physical vertex of logical qubit q.
    """
    pi = {}

    for v, token in vertex_to_token.items():
        if isinstance(token, int) and 0 <= token < num_logical_qubits:
            pi[token] = v

    return pi


def best_assignment_for_gadget(
    gadget,
    motif,
    pi,
    heuristic,
    alpha=1.0,
    beta=1.0
):
    """
    Assign one driver-generated 4-qubit Toffoli unit to one square motif.

    Driver encoding:
        gadget = [c1, c2, t, a]

    Placement rule:
        c1 and c2 must be placed on one diagonal.
        t and a must be placed on the other diagonal.

    Heuristics:
        H1 = total displacement
        H2 = worst-case displacement
        H3 = alpha * H1 + beta * H2
    """

    if len(gadget) != 4:
        raise ValueError(
            f"Expected gadget [c1, c2, t, a], got {gadget}"
        )

    c1, c2, t, a = gadget

    # Square vertices are assumed to be in cyclic order:
    # v00, v10, v11, v01
    v00, v10, v11, v01 = motif["vertices"]

    # Diagonal pair 1: v00 -- v11
    # Diagonal pair 2: v10 -- v01
    diag_1 = (v00, v11)
    diag_2 = (v10, v01)

    candidate_assignments = []

    # Case A:
    # controls occupy diagonal 1, target/ancilla occupy diagonal 2.
    pc1, pc2 = diag_1
    pt, pa = diag_2

    candidate_assignments.append({
        c1: pc1,
        c2: pc2,
        t: pt,
        a: pa
    })

    candidate_assignments.append({
        c1: pc2,
        c2: pc1,
        t: pt,
        a: pa
    })

    candidate_assignments.append({
        c1: pc1,
        c2: pc2,
        t: pa,
        a: pt
    })

    candidate_assignments.append({
        c1: pc2,
        c2: pc1,
        t: pa,
        a: pt
    })

    # Case B:
    # controls occupy diagonal 2, target/ancilla occupy diagonal 1.
    pc1, pc2 = diag_2
    pt, pa = diag_1

    candidate_assignments.append({
        c1: pc1,
        c2: pc2,
        t: pt,
        a: pa
    })

    candidate_assignments.append({
        c1: pc2,
        c2: pc1,
        t: pt,
        a: pa
    })

    candidate_assignments.append({
        c1: pc1,
        c2: pc2,
        t: pa,
        a: pt
    })

    candidate_assignments.append({
        c1: pc2,
        c2: pc1,
        t: pa,
        a: pt
    })

    best = None

    for assignment in candidate_assignments:
        d_c1 = hamming_distance(pi[c1], assignment[c1])
        d_c2 = hamming_distance(pi[c2], assignment[c2])
        d_t = hamming_distance(pi[t], assignment[t])
        d_a = hamming_distance(pi[a], assignment[a])

        distances = [d_c1, d_c2, d_t, d_a]

        H1_cost = sum(distances)
        H2_cost = max(distances)
        H3_cost = alpha * H1_cost + beta * H2_cost

        if heuristic == "H1":
            score = (H1_cost, H2_cost)

        elif heuristic == "H2":
            score = (H2_cost, H1_cost)

        elif heuristic == "H3":
            score = (H3_cost, H1_cost, H2_cost)

        else:
            raise ValueError(f"Unknown heuristic: {heuristic}")

        candidate = {
            "score": score,
            "assignment": assignment,

            # Store all costs explicitly.
            "H1_cost": H1_cost,
            "H2_cost": H2_cost,
            "H3_cost": H3_cost,

            # Keep old names too so the rest of your script still works.
            "total_dist": H1_cost,
            "max_dist": H2_cost,
            "balanced_cost": H3_cost,

            "motif_id": motif["id"]
        }

        if best is None or candidate["score"] < best["score"]:
            best = candidate

    return best


def choose_layer_placements(
    layer,
    motifs,
    vertex_to_token,
    num_logical_qubits,
    heuristic,
    alpha=1.0,
    beta=2.0,
):
    """
    Place all 4-qubit Toffoli units of one logical layer into
    vertex-disjoint square motifs.

    A greedy global choice is made repeatedly: among all remaining
    (gadget, motif) pairs, select the assignment with the best score
    under H1/H2/H3, then remove that gadget and motif.
    """
    if len(layer) > len(motifs):
        raise ValueError(
            f"Layer has {len(layer)} gadgets, but only {len(motifs)} square motifs."
        )

    pi = logical_position_map(vertex_to_token, num_logical_qubits)

    remaining_gadgets = list(layer)
    available_motifs = list(motifs)
    chosen = []

    while remaining_gadgets:
        best_global = None

        for gi, gadget in enumerate(remaining_gadgets):
            for mi, motif in enumerate(available_motifs):
                cand = best_assignment_for_gadget(
                gadget=gadget,
                motif=motif,
                pi=pi,
                heuristic=heuristic,
                alpha=alpha,
                beta=beta
            )

                cand["gadget"] = gadget
                cand["motif"] = motif
                cand["gadget_index"] = gi
                cand["motif_index"] = mi

                if best_global is None or cand["score"] < best_global["score"]:
                    best_global = cand

        chosen.append(best_global)

        del remaining_gadgets[best_global["gadget_index"]]
        del available_motifs[best_global["motif_index"]]

    return chosen


def complete_target_mapping(vertex_to_token, chosen_assignments):
    """
    Convert selected logical-qubit target positions into a full
    token-to-target-vertex map for routing.

    Returns:
        target_vertex_by_token[token] = target vertex
    """
    num_vertices = len(vertex_to_token)

    forced_token_to_vertex = {}
    for item in chosen_assignments:
        for q, target_v in item["assignment"].items():
            forced_token_to_vertex[q] = target_v

    target_vertex_by_token = {}
    used_targets = set()

    # First assign forced logical qubits.
    for token, target_v in forced_token_to_vertex.items():
        target_vertex_by_token[token] = target_v
        used_targets.add(target_v)

    # Then keep every other token in place if possible.
    displaced_tokens = []

    for v in range(num_vertices):
        token = vertex_to_token[v]

        if token in target_vertex_by_token:
            continue

        if v not in used_targets:
            target_vertex_by_token[token] = v
            used_targets.add(v)
        else:
            displaced_tokens.append(token)

    # Fill remaining target vertices with displaced tokens.
    empty_targets = [v for v in range(num_vertices) if v not in used_targets]

    for token, target_v in zip(displaced_tokens, empty_targets):
        target_vertex_by_token[token] = target_v
        used_targets.add(target_v)

    assert len(target_vertex_by_token) == num_vertices
    assert len(set(target_vertex_by_token.values())) == num_vertices

    return target_vertex_by_token


# ============================================================
# 2. Routing through Bitonic sorting and depth-overhead measure
# ============================================================

def run_one_heuristic(num_controls, heuristic, seed=7, alpha=1.0, beta=1.0):
    """
    Run all driver-generated 4-qubit Toffoli-unit layers.

    For each logical layer:
        1. choose square placements using H1/H2/H3,
        2. complete the induced placement to a full permutation,
        3. route using actual bitonic SWAPs,
        4. add the Qiskit SWAP depth to the depth overhead.

    Only the depth overhead is returned as the experimental value.
    """
    layers = get_driver_layers(num_controls)
    num_logical_qubits = num_logical_qubits_from_layers(layers)

    r = min_hypercube_dim(num_logical_qubits)
    N = 2 ** r

    motifs = optimal_square_motifs_hypercube(r)

    vertex_to_token = initial_vertex_to_token(
        num_logical_qubits=num_logical_qubits,
        num_vertices=N,
        seed=seed,
    )

    depth_overhead = 0

    for layer in layers:
        chosen = choose_layer_placements(
            layer=layer,
            motifs=motifs,
            vertex_to_token=vertex_to_token,
            num_logical_qubits=num_logical_qubits,
            heuristic=heuristic,
            alpha=alpha,
            beta=beta,
        )

        target_vertex_by_token = complete_target_mapping(
            vertex_to_token=vertex_to_token,
            chosen_assignments=chosen,
        )

        vertex_to_token, qc, _actual_swap_layers = route_by_bitonic_actual_swaps(
            vertex_to_token=vertex_to_token,
            target_vertex_by_token=target_vertex_by_token,
        )

        depth_overhead += qiskit_swap_depth(qc)

    return {
        "heuristic": heuristic,
        "num_controls": num_controls,
        "num_logical_qubits": num_logical_qubits,
        "r": r,
        "num_vertices": N,
        "packing_number": len(motifs),
        "num_logical_layers": len(layers),
        "alpha": alpha,
        "beta": beta,
        "depth_overhead": depth_overhead,
    }


# ============================================================
# 3. Plotting depth overhead against theoretical bound
# ============================================================

def theoretical_bound_depth(num_controls):
    """
    Hypercube theoretical worst-case depth-overhead bound.

    D_theory = D_pi(Q_r) * number_of_driver_layers

    where D_pi(Q_r) is the bitonic worst-case routing depth:
        D_pi(Q_r) = r(r+1)/2.
    """
    layers = get_driver_layers(num_controls)
    num_logical_qubits = num_logical_qubits_from_layers(layers)
    r = min_hypercube_dim(num_logical_qubits)

    return bitonic_worst_case_depth(r) * len(layers)


def run_sweep(control_start=4, control_end=64, seed=7, alpha=1.0, beta=1.0):
    results = {
        "H1": [],
        "H2": [],
        "H3": [],
        "theory": [],
    }

    for n in range(control_start, control_end + 1):
        theory = theoretical_bound_depth(n)
        results["theory"].append(theory)

        print(f"n={n}, theoretical_depth_overhead={theory}")

        for h in ["H1", "H2", "H3"]:
            out = run_one_heuristic(
                num_controls=n,
                heuristic=h,
                seed=seed,
                alpha=alpha,
                beta=beta,
            )

            results[h].append(out)

            print(
                f"  {h}: "
                f"depth_overhead={out['depth_overhead']}"
            )

        print()

    return results


def plot_depth_overhead_comparison(
    results,
    control_start=4,
    save_prefix="hypercube_h123_driver_depth_overhead",
):
    controls = list(range(control_start, control_start + len(results["theory"])))

    plt.figure(figsize=(8, 5))

    for h, marker in [("H1", "o"), ("H2", "o"), ("H3", "o")]:
        depths = [x["depth_overhead"] for x in results[h]]
        plt.scatter(
        controls,
        depths,
        alpha=0.7,
        marker=marker,
        s=10,
        label=f"{h} depth overhead"
    )
        

    plt.plot(
        controls,
        results["theory"],
        linestyle="--",
        linewidth=2,
        label="Theoretical worst-case bound",
        color="red"
    )

    plt.xlabel("Number of controls")
    plt.ylabel("Depth overhead")
    plt.title("Hypercube H1/H2/H3 depth overhead vs theory")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend()
    plt.tight_layout()

    plt.savefig(f"{save_prefix}.pdf", bbox_inches="tight")
    plt.savefig(f"{save_prefix}.png", dpi=300, bbox_inches="tight")
    plt.show()


# ============================================================
# 4. Main function to execute it all
# ============================================================

def main():
    CONTROL_START = 4
    CONTROL_END = 64
    SEED = 7

    # H3 = alpha * H1 + beta * H2.
    ALPHA = 1.0
    BETA = 2.0

    results = run_sweep(
        control_start=CONTROL_START,
        control_end=CONTROL_END,
        seed=SEED,
        alpha=ALPHA,
        beta=BETA,
    )

    plot_depth_overhead_comparison(
        results=results,
        control_start=CONTROL_START,
        save_prefix="hypercube_h123_driver_depth_overhead",
    )

    return results


if __name__ == "__main__":
    results = main()