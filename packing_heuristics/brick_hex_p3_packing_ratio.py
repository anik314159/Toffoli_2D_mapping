#!/usr/bin/env python3

import networkx as nx
from itertools import combinations
from concurrent.futures import ProcessPoolExecutor, as_completed
from tqdm import tqdm


# ============================================================
# 1. Brick-hex lattice generator
# ============================================================

def build_brick_hex_lattice(rows, cols):
    """
    Build a brick-wall hexagonal lattice graph.

    This is NOT heavy-hex:
        - no auxiliary/subdivider nodes
        - every node is a physical lattice vertex
        - max degree is at most 3

    Nodes:
        (i, j), 0 <= i < rows, 0 <= j < cols

    Edges:
        horizontal edges on every row
        staggered vertical edges to create brick-wall hex pattern

    Node count:
        Q = rows * cols
    """

    G = nx.Graph()

    for i in range(rows):
        for j in range(cols):
            G.add_node((i, j), pos=(j, -i))

    # Horizontal edges
    for i in range(rows):
        for j in range(cols - 1):
            G.add_edge((i, j), (i, j + 1))

    # Staggered vertical edges
    for i in range(rows - 1):
        for j in range(cols):
            if (i + j) % 2 == 0:
                G.add_edge((i, j), (i + 1, j))

    return G


# ============================================================
# 2. Lowest feasible brick-hex shapes
# ============================================================

def all_lowest_brick_hex_shapes(required_qubits, max_dim=80):
    """
    Find smallest brick-hex graph size Q >= required_qubits.

    Since Q = rows * cols, this searches over rows, cols and
    returns all shapes that attain the smallest feasible Q.

    Returns:
        min_Q, [(rows, cols), ...]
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
# 3. Enumerate P3 motifs
# ============================================================

def enumerate_p3_motifs(G):
    """
    Enumerate all P3 motifs u-v-w.

    A P3 is a length-2 path with 3 distinct vertices.
    """

    motifs = set()

    for v in G.nodes():
        nbrs = list(G.neighbors(v))

        for u, w in combinations(nbrs, 2):
            motif = tuple(sorted([u, v, w]))
            motifs.add(motif)

    return sorted(motifs)


# ============================================================
# 4. Exact P3 packing by bitmask branch-and-bound
# ============================================================

def solve_p3_packing_exact(G, motifs):
    """
    Exact maximum vertex-disjoint P3 packing using bitmask B&B.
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

        # Upper bound: every future P3 uses 3 unused vertices
        unused_vertices = N - used_mask.bit_count()
        vertex_bound = current_count + unused_vertices // 3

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
    """
    Build conflict graph for motif packing.

    Node:
        one P3 motif

    Edge:
        two motifs share at least one topology vertex.
    """

    H = nx.Graph()

    for idx, motif in enumerate(motifs):
        H.add_node(idx, motif=tuple(motif))

    for i, j in combinations(range(len(motifs)), 2):
        if not set(motifs[i]).isdisjoint(set(motifs[j])):
            H.add_edge(i, j)

    return H


def mis_min_degree_greedy(H):
    """
    Minimum-degree greedy MIS.
    """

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
    """
    Max-degree removal heuristic.

    Repeatedly remove highest-degree node until no conflict edges remain.
    Remaining nodes form an independent set.
    """

    G = H.copy()

    while G.number_of_edges() > 0:
        v = max(G.nodes, key=lambda x: G.degree[x])
        G.remove_node(v)

    return list(G.nodes())


def improve_1_to_2(H, initial_solution):
    """
    Local improvement:
        replace 1 selected motif by 2 compatible unselected motifs.
    """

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
    """
    Min-degree greedy followed by 1-to-2 local improvement.
    """

    initial = mis_min_degree_greedy(H)
    return improve_1_to_2(H, initial)


# ============================================================
# 6. Solve one control
# ============================================================

def solve_one_control(control):
    """
    For control n:
        required_qubits = 2n - 1

    Then:
        find minimum brick-hex size,
        compute exact P3 packing,
        compute heuristic P3 packings.
    """

    required_qubits = 2 * control - 1

    graph_size, shapes = all_lowest_brick_hex_shapes(required_qubits)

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
        G = build_brick_hex_lattice(rows, cols)

        motifs = enumerate_p3_motifs(G)

        exact_count, _ = solve_p3_packing_exact(G, motifs)
        exact_values.append(exact_count)

        H = build_motif_conflict_graph(motifs)

        for name, heuristic in heuristics.items():
            sol = heuristic(H)
            heuristic_values[name].append(len(sol))

    return control, exact_values, heuristic_values


# ============================================================
# 7. Aggregate metrics
# ============================================================

def evaluate_heuristic(optimal_raw, heuristic_raw):
    """
    Best-per-control evaluation.

    Metrics:
        Match Rate = fraction where heuristic == exact optimum
        Avg Ratio  = average heuristic / optimum
        Max Gap    = max(optimum - heuristic)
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


# ============================================================
# 8. Visualization helper
# ============================================================

def draw_brick_hex_lattice(rows=5, cols=8):
    """
    Draw a sample brick-hex lattice.
    """

    import matplotlib.pyplot as plt

    G = build_brick_hex_lattice(rows, cols)
    pos = nx.get_node_attributes(G, "pos")

    plt.figure(figsize=(10, 5))

    nx.draw(
        G,
        pos=pos,
        with_labels=True,
        node_size=450,
        font_size=8,
        width=2
    )

    plt.title(f"Brick-hex lattice: {rows} x {cols}")
    plt.axis("equal")
    plt.axis("off")
    plt.show()


# ============================================================
# 9. Main
# ============================================================

def main(control_min=4, control_max=30, num_workers=8):
    controls = list(range(control_min, control_max))

    results = {}

    with ProcessPoolExecutor(max_workers=num_workers) as executor:
        futures = [
            executor.submit(solve_one_control, control)
            for control in controls
        ]

        for future in tqdm(
            as_completed(futures),
            total=len(futures),
            desc="Brick-hex P3 packing"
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

    return optimal_raw, heuristic_raw


if __name__ == "__main__":
    # Uncomment this to inspect the topology.
    # draw_brick_hex_lattice(rows=5, cols=8)

    main(
        control_min=4,
        control_max=60,
        num_workers=8
    )