#!/usr/bin/env python3

import networkx as nx
from itertools import combinations
from concurrent.futures import ProcessPoolExecutor, as_completed
from tqdm import tqdm
from networkx.algorithms import isomorphism as iso


MOTIF_SIZE = 7


# ============================================================
# 1. Heavy-hex-like topology
# ============================================================

def build_heavy_hex_lattice(num_rows, num_cols, offset_period=4):
    """
    Connected heavy-hex-like architecture.

    Nodes:
        integer-labelled nodes arranged as num_rows x num_cols.

    Edges:
        horizontal chains on every row,
        plus staggered vertical couplers.
    """

    G = nx.Graph()

    def node_id(r, c):
        return r * num_cols + c

    for r in range(num_rows):
        for c in range(num_cols):
            v = node_id(r, c)
            G.add_node(v, row=r, col=c, pos=(c, -r))

    # Horizontal edges
    for r in range(num_rows):
        for c in range(num_cols - 1):
            G.add_edge(node_id(r, c), node_id(r, c + 1))

    # Staggered vertical edges
    for r in range(num_rows - 1):
        offset = 0 if r % 2 == 0 else offset_period // 2

        for c in range(offset, num_cols, offset_period):
            G.add_edge(node_id(r, c), node_id(r + 1, c))

    return G


# ============================================================
# 2. Lowest feasible topology size
# ============================================================

def all_lowest_heavy_hex_shapes(required_qubits, max_dim=80):
    """
    Find smallest heavy-hex-like graph size Q >= required_qubits.

    Here Q = rows * cols because the topology uses node rows/cols.

    Returns:
        Q, [(rows, cols), ...]
    """

    candidates = []

    for rows in range(2, max_dim + 1):
        for cols in range(2, max_dim + 1):
            Q = rows * cols

            if Q >= required_qubits:
                candidates.append((Q, rows, cols))

    if not candidates:
        raise RuntimeError("Increase max_dim.")

    min_Q = min(x[0] for x in candidates)

    shapes = [
        (rows, cols)
        for Q, rows, cols in candidates
        if Q == min_Q
    ]

    return min_Q, shapes


# ============================================================
# 3. 4-MCT H-tree motif
# ============================================================

def build_4mct_htree_motif():
    """
    Build the 7-node 4-MCT H-tree motif.

    Shape:
        (CH3)2 -- CH2 -- (CH3)2

    Degree sequence:
        3, 3, 2, 1, 1, 1, 1

    Edges:
        A -- M -- B
        A -- L1
        A -- L2
        B -- R1
        B -- R2
    """

    F = nx.Graph()

    F.add_edges_from([
        ("A", "M"),
        ("M", "B"),
        ("A", "L1"),
        ("A", "L2"),
        ("B", "R1"),
        ("B", "R2"),
    ])

    return F


def enumerate_4mct_htree_motifs(G):
    """
    Enumerate all subgraph embeddings of the 4-MCT H-tree motif.

    Returns:
        list of motifs, where each motif is a tuple of architecture nodes.
    """

    F = build_4mct_htree_motif()

    matcher = iso.GraphMatcher(G, F)

    motifs = set()

    for mapping in matcher.subgraph_isomorphisms_iter():
        motif_nodes = tuple(sorted(mapping.keys()))
        motifs.add(motif_nodes)

    return sorted(motifs)


# ============================================================
# 4. Exact motif packing by bitmask branch-and-bound
# ============================================================

def solve_motif_packing_exact(G, motifs, motif_size=MOTIF_SIZE):
    """
    Exact maximum vertex-disjoint motif packing using bitmask B&B.
    """

    nodes = list(G.nodes())
    node_to_idx = {node: idx for idx, node in enumerate(nodes)}

    N = len(nodes)
    M = len(motifs)

    if M == 0:
        return 0, []

    motif_masks = []

    for motif in motifs:
        mask = 0
        for node in motif:
            mask |= 1 << node_to_idx[node]
        motif_masks.append(mask)

    vertex_to_motifs = [[] for _ in range(N)]

    for m_idx, motif in enumerate(motifs):
        for node in motif:
            vertex_to_motifs[node_to_idx[node]].append(m_idx)

    all_vertices_mask = (1 << N) - 1

    best_count = 0
    best_solution_indices = []

    def dfs(used_mask, alive_indices, current_solution):
        nonlocal best_count, best_solution_indices

        current_count = len(current_solution)

        unused_vertices = N - used_mask.bit_count()
        vertex_bound = current_count + unused_vertices // motif_size

        if vertex_bound <= best_count:
            return

        if current_count + len(alive_indices) <= best_count:
            return

        if not alive_indices:
            if current_count > best_count:
                best_count = current_count
                best_solution_indices = current_solution[:]
            return

        alive_set = set(alive_indices)

        best_vertex = None
        best_incident = None

        unused_mask = all_vertices_mask & ~used_mask
        temp = unused_mask
        v_idx = 0

        while temp:
            if temp & 1:
                incident = [
                    m_idx
                    for m_idx in vertex_to_motifs[v_idx]
                    if m_idx in alive_set and (motif_masks[m_idx] & used_mask) == 0
                ]

                if incident:
                    if best_incident is None or len(incident) < len(best_incident):
                        best_vertex = v_idx
                        best_incident = incident

                        if len(best_incident) == 1:
                            break

            temp >>= 1
            v_idx += 1

        if best_incident is None:
            if current_count > best_count:
                best_count = current_count
                best_solution_indices = current_solution[:]
            return

        # Branch 1: choose one motif incident to best_vertex
        for m_idx in best_incident:
            motif_mask = motif_masks[m_idx]

            if motif_mask & used_mask:
                continue

            new_used_mask = used_mask | motif_mask

            new_alive = [
                x
                for x in alive_indices
                if x != m_idx and (motif_masks[x] & new_used_mask) == 0
            ]

            current_solution.append(m_idx)
            dfs(new_used_mask, new_alive, current_solution)
            current_solution.pop()

        # Branch 2: leave best_vertex unused
        vertex_bit = 1 << best_vertex
        new_used_mask = used_mask | vertex_bit

        new_alive = [
            x
            for x in alive_indices
            if (motif_masks[x] & vertex_bit) == 0
        ]

        dfs(new_used_mask, new_alive, current_solution)

    dfs(0, list(range(M)), [])

    best_solution = [motifs[i] for i in best_solution_indices]

    return best_count, best_solution


# ============================================================
# 5. Conflict graph and MIS heuristics
# ============================================================

def build_motif_conflict_graph(motifs):
    H = nx.Graph()

    for idx, motif in enumerate(motifs):
        H.add_node(idx, motif=tuple(motif))

    for i, j in combinations(range(len(motifs)), 2):
        if not set(motifs[i]).isdisjoint(set(motifs[j])):
            H.add_edge(i, j)

    return H


def mis_min_degree_greedy(H):
    G = H.copy()
    sol = []

    while G.number_of_nodes() > 0:
        v = min(G.nodes, key=lambda x: G.degree[x])
        sol.append(v)

        remove_set = set(G.neighbors(v))
        remove_set.add(v)
        G.remove_nodes_from(remove_set)

    return sol


def mis_max_degree_removal(H):
    G = H.copy()

    while G.number_of_edges() > 0:
        v = max(G.nodes, key=lambda x: G.degree[x])
        G.remove_node(v)

    return list(G.nodes())


def improve_1_to_2(H, initial_solution):
    solution = set(initial_solution)
    improved = True

    while improved:
        improved = False
        outside = set(H.nodes()) - solution

        for s in list(solution):
            candidates = []

            for v in outside:
                conflicts = set(H.neighbors(v)) & solution

                if conflicts <= {s}:
                    candidates.append(v)

            for u, v in combinations(candidates, 2):
                if not H.has_edge(u, v):
                    solution.remove(s)
                    solution.add(u)
                    solution.add(v)
                    improved = True
                    break

            if improved:
                break

    return list(solution)


def mis_min_degree_plus_local(H):
    initial = mis_min_degree_greedy(H)
    return improve_1_to_2(H, initial)


# ============================================================
# 6. Solve one control value
# ============================================================

def solve_one_control(control):
    """
    For 4-MCT H-tree motifs, each motif uses 7 physical qubits.

    If controls are counted in multiples of 4, the required physical
    qubits are still taken as 2*control - 1 unless you want a different
    decomposition-size rule.
    """

    required_qubits = 2 * control - 1

    graph_size, shapes = all_lowest_heavy_hex_shapes(required_qubits)

    exact_values = []

    heuristic_values = {
        "Min-degree MIS": [],
        "Max-degree removal": [],
        "MIS + local search": [],
    }

    heuristics = {
        "Min-degree MIS": mis_min_degree_greedy,
        "Max-degree removal": mis_max_degree_removal,
        "MIS + local search": mis_min_degree_plus_local,
    }

    for rows, cols in shapes:
        # G = build_heavy_hex_lattice(rows, cols)
        G = build_brick_hex_lattice(rows,cols)

        motifs = enumerate_4mct_htree_motifs(G)

        exact_count, _ = solve_motif_packing_exact(
            G,
            motifs,
            motif_size=MOTIF_SIZE
        )

        exact_values.append(exact_count)

        H = build_motif_conflict_graph(motifs)

        for name, heuristic in heuristics.items():
            sol = heuristic(H)
            heuristic_values[name].append(len(sol))

    return control, exact_values, heuristic_values


# ============================================================
# 7. Metrics
# ============================================================

def evaluate_heuristic(optimal_raw, heuristic_raw):
    """
    Uses best-per-control evaluation.
    """

    gaps = []
    ratios = []

    for opt_list, heu_list in zip(optimal_raw, heuristic_raw):
        opt = max(opt_list)
        heu = max(heu_list)

        gap = opt - heu
        ratio = heu / opt if opt > 0 else 1.0

        gaps.append(gap)
        ratios.append(ratio)

    match_rate = sum(1 for g in gaps if g == 0) / len(gaps)
    avg_ratio = sum(ratios) / len(ratios)
    max_gap = max(gaps)

    return {
        "match_rate": match_rate,
        "avg_ratio": avg_ratio,
        "max_gap": max_gap,
    }

def build_brick_hex_lattice(rows, cols, orientation="vertical"):
    """
    Build a brick-wall hexagonal lattice graph.

    This is NOT heavy-hex:
        - no auxiliary / subdivider nodes
        - every node is a physical lattice vertex
        - max degree is at most 3

    Nodes:
        (i, j), 0 <= i < rows, 0 <= j < cols

    Edges:
        horizontal edges on every row
        staggered vertical edges to create brick-wall hex pattern

    orientation:
        "vertical" gives horizontal brick rows with staggered vertical links.
    """

    if orientation != "vertical":
        raise ValueError("Only orientation='vertical' is implemented.")

    G = nx.Graph()

    # Add nodes with drawing positions
    for i in range(rows):
        for j in range(cols):
            G.add_node((i, j), pos=(j, -i))

    # Horizontal edges
    for i in range(rows):
        for j in range(cols - 1):
            G.add_edge((i, j), (i, j + 1))

    # Staggered vertical edges
    # Even rows connect vertical links at even columns,
    # odd rows connect vertical links at odd columns.
    for i in range(rows - 1):
        for j in range(cols):
            if (i + j) % 2 == 0:
                G.add_edge((i, j), (i + 1, j))

    return G
# ============================================================
# 8. Main
# ============================================================

def main(control_min=4, control_max=60, control_step=4, num_workers=8):
    """
    Controls are counted in multiples of 4.

    Default controls:
        4, 8, 12, ..., 56
    """

    controls = list(range(control_min, control_max, control_step))

    results = {}

    with ProcessPoolExecutor(max_workers=num_workers) as executor:
        futures = [
            executor.submit(solve_one_control, control)
            for control in controls
        ]

        for future in tqdm(
            as_completed(futures),
            total=len(futures),
            desc="4-MCT H-tree packing"
        ):
            control, exact_values, heuristic_values = future.result()
            results[control] = (exact_values, heuristic_values)

    optimal_raw = []

    heuristic_raw = {
        "Min-degree MIS": [],
        "Max-degree removal": [],
        "MIS + local search": [],
    }

    for control in controls:
        exact_values, heuristic_values = results[control]

        optimal_raw.append(exact_values)

        for name in heuristic_raw:
            heuristic_raw[name].append(heuristic_values[name])

    print("Controls:")
    print(controls)
    print()

    print("Optimal raw:")
    print(optimal_raw)
    print()

    for name, values in heuristic_raw.items():
        print(name)
        print(values)
        print()

    print("Metrics:")
    for name, values in heuristic_raw.items():
        metrics = evaluate_heuristic(optimal_raw, values)

        print(
            f"{name:22s} "
            f"Match Rate={metrics['match_rate']:.4f}, "
            f"Avg Ratio={metrics['avg_ratio']:.4f}, "
            f"Max Gap={metrics['max_gap']}"
        )

    return controls, optimal_raw, heuristic_raw


if __name__ == "__main__":
    main(
        control_min=4,
        control_max=50,
        control_step=1,
        num_workers=8
    )