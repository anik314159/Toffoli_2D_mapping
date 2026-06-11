#!/usr/bin/env python3

import math
import networkx as nx
from itertools import combinations
from concurrent.futures import ProcessPoolExecutor, as_completed
from tqdm import tqdm


# ============================================================
# 1. Heavy-hex-like graph
# ============================================================

def build_heavy_hex_like(rows, cols):
    """
    Heavy-hex-like sparse graph.

    Starts from rows x cols base nodes and subdivides selected
    horizontal/vertical edges. This creates degree-2 intermediate
    nodes similar to heavy-hex style.
    """

    G = nx.Graph()

    for i in range(rows):
        for j in range(cols):
            G.add_node(("q", i, j))

    aux_id = 0

    def add_subdivided_edge(u, v):
        nonlocal aux_id
        a = ("a", aux_id)
        aux_id += 1
        G.add_node(a)
        G.add_edge(u, a)
        G.add_edge(a, v)

    for i in range(rows):
        for j in range(cols - 1):
            if (i + j) % 2 == 0:
                add_subdivided_edge(("q", i, j), ("q", i, j + 1))

    for i in range(rows - 1):
        for j in range(cols):
            if (i + j) % 2 == 1:
                add_subdivided_edge(("q", i, j), ("q", i + 1, j))

    return G


# ============================================================
# 2. Lowest feasible heavy-hex sizes
# ============================================================

def all_lowest_heavy_hex_shapes(required_qubits, max_dim=40):
    """
    Find the smallest heavy-hex-like graph size Q >= required_qubits.

    Returns:
        Q, [(rows, cols), ...]
    """

    candidates = []

    for rows in range(2, max_dim + 1):
        for cols in range(2, max_dim + 1):
            # G = build_heavy_hex_lattice(rows, cols)
            G = build_brick_hex_lattice(rows,cols)

            Q = G.number_of_nodes()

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
    """

    motifs = set()

    for v in G.nodes():
        nbrs = list(G.neighbors(v))

        for u, w in combinations(nbrs, 2):
            motif = tuple(sorted([u, v, w]))
            motifs.add(motif)

    return sorted(motifs)


# ============================================================
# 4. Exact P3 packing by bitmask B&B
# ============================================================

def solve_p3_packing_exact(G, motifs):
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
# 6. Solve one control
# ============================================================

def solve_one_control(control):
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
    records = []

    for opt_list, heu_list in zip(optimal_raw, heuristic_raw):
        opt = max(opt_list)
        heu = max(heu_list)

        gap = opt - heu
        ratio = heu / opt if opt > 0 else 1.0

        records.append((gap, ratio))

    gaps = [x[0] for x in records]
    ratios = [x[1] for x in records]

    match_rate = sum(1 for g in gaps if g == 0) / len(gaps)
    avg_ratio = sum(ratios) / len(ratios)
    max_gap = max(gaps)

    return {
        "match_rate": match_rate,
        "avg_ratio": avg_ratio,
        "max_gap": max_gap,
    }
import networkx as nx


def build_heavy_hex_lattice(num_rows, num_cols, offset_period=4):
    """
    Build a connected heavy-hex-like architecture.

    Nodes are integer-labelled, but each node has a "pos" attribute.

    Pattern:
        - horizontal chains on every row
        - vertical couplers between adjacent rows
        - vertical couplers alternate by row pair, similar to heavy-hex

    Example:
        row pair 0-1: vertical links at columns 0, 4, 8, ...
        row pair 1-2: vertical links at columns 2, 6, 10, ...
        row pair 2-3: vertical links at columns 0, 4, 8, ...
    """

    G = nx.Graph()

    def node_id(r, c):
        return r * num_cols + c

    # Add nodes
    for r in range(num_rows):
        for c in range(num_cols):
            v = node_id(r, c)
            G.add_node(v, row=r, col=c, pos=(c, -r))

    # Horizontal edges
    for r in range(num_rows):
        for c in range(num_cols - 1):
            G.add_edge(node_id(r, c), node_id(r, c + 1))

    # Alternating vertical heavy-hex-style edges
    for r in range(num_rows - 1):
        offset = 0 if r % 2 == 0 else offset_period // 2

        for c in range(offset, num_cols, offset_period):
            G.add_edge(node_id(r, c), node_id(r + 1, c))

    return G
import networkx as nx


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
            desc="Heavy-hex P3 packing"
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
def draw_heavy_hex_lattice(G):
    import matplotlib.pyplot as plt

    pos = nx.get_node_attributes(G, "pos")

    plt.figure(figsize=(14, 6))

    nx.draw(
        G,
        pos=pos,
        with_labels=True,
        node_size=500,
        font_size=7,
        width=2
    )

    plt.axis("equal")
    plt.axis("off")
    plt.show()
def inspect_heavy_hex_topology(rows=4, cols=5, save_path=None):
    """
    Helper to visually inspect the generated heavy-hex-like topology.

    Example:
        inspect_heavy_hex_topology(rows=4, cols=5)
        inspect_heavy_hex_topology(rows=4, cols=5, save_path="heavy_hex_4x5.png")
    """

    import matplotlib.pyplot as plt

    # G = build_heavy_hex_like(rows, cols)
    # G = build_heavy_hex_like(rows=4, cols=5)
    
    G = build_brick_hex_lattice(rows=7, cols=18)
    draw_heavy_hex_lattice(G)

    

if __name__ == "__main__":
    # inspect_heavy_hex_topology(rows=4, cols=5)
    main(
        control_min=4,
        control_max=60,
        num_workers=8
    )