#!/usr/bin/env python3

import math
import networkx as nx
from concurrent.futures import ProcessPoolExecutor, as_completed


# ============================================================
# 1. Build IBM-QX-like chessboard X-coupler grid
# ============================================================

def build_ibm_qx_chessboard_graph(m, n):
    """
    Build IBM-QX-like chessboard architecture graph.

    Fixed parity = 1.

    Nodes:
        (i, j), where 0 <= i < m and 0 <= j < n

    Base graph:
        m x n rectangular grid with horizontal and vertical edges.

    Extra X-couplers:
        If (i + j) % 2 == 1, then plaquette (i, j) gets both diagonals:
            (i, j)     -- (i+1, j+1)
            (i+1, j)   -- (i, j+1)
    """

    G = nx.Graph()

    # Add vertices
    for i in range(m):
        for j in range(n):
            G.add_node((i, j))

    # Horizontal edges
    for i in range(m):
        for j in range(n - 1):
            G.add_edge((i, j), (i, j + 1))

    # Vertical edges
    for i in range(m - 1):
        for j in range(n):
            G.add_edge((i, j), (i + 1, j))

    # X-couplers with fixed parity = 1
    for i in range(m - 1):
        for j in range(n - 1):
            if (i + j) % 2 == 1:
                G.add_edge((i, j), (i + 1, j + 1))
                G.add_edge((i + 1, j), (i, j + 1))

    return G


# ============================================================
# 2. Enumerate triangles
# ============================================================

def enumerate_triangles(G):
    """
    Enumerate all 3-cycles in G.

    Returns:
        List of triangles, where each triangle is a tuple of 3 nodes.
    """

    triangles = set()

    for u in G.nodes():
        neighbors_u = set(G.neighbors(u))

        for v in neighbors_u:
            if u >= v:
                continue

            common_neighbors = neighbors_u.intersection(G.neighbors(v))

            for w in common_neighbors:
                if v < w:
                    tri = tuple(sorted([u, v, w]))
                    triangles.add(tri)

    return sorted(triangles)


# ============================================================
# 3. Faster exact branch-and-bound triangle packing
# ============================================================

def solve_triangle_packing_branch_and_bound_fast(G, triangles):
    """
    Exact maximum vertex-disjoint triangle packing.

    Faster branch-and-bound strategy:
        Pick an unused vertex that appears in the fewest currently
        available triangles.

    Branches:
        1. Select one triangle incident on that vertex.
        2. Mark that vertex unusable and continue.

    Returns:
        best_count, best_solution
    """

    nodes = list(G.nodes())
    node_to_idx = {node: idx for idx, node in enumerate(nodes)}

    num_vertices = len(nodes)
    num_triangles = len(triangles)

    if num_triangles == 0:
        return 0, []

    # Triangle bitmasks
    tri_masks = []

    for tri in triangles:
        mask = 0
        for node in tri:
            mask |= 1 << node_to_idx[node]
        tri_masks.append(mask)

    # vertex -> list of triangle indices containing that vertex
    vertex_to_tris = [[] for _ in range(num_vertices)]

    for t_idx, tri in enumerate(triangles):
        for node in tri:
            v_idx = node_to_idx[node]
            vertex_to_tris[v_idx].append(t_idx)

    all_vertices_mask = (1 << num_vertices) - 1

    best_count = 0
    best_solution_indices = []

    def dfs(used_mask, alive_tri_indices, current_solution):
        nonlocal best_count, best_solution_indices

        current_count = len(current_solution)

        # Upper bound 1: every additional triangle needs 3 unused vertices
        unused_vertices = num_vertices - used_mask.bit_count()
        vertex_bound = current_count + unused_vertices // 3

        if vertex_bound <= best_count:
            return

        # Upper bound 2: cannot use more triangles than alive candidates
        if current_count + len(alive_tri_indices) <= best_count:
            return

        if not alive_tri_indices:
            if current_count > best_count:
                best_count = current_count
                best_solution_indices = current_solution[:]
            return

        alive_set = set(alive_tri_indices)

        # Pick an unused vertex with minimum positive number of incident alive triangles
        best_vertex = None
        best_incident = None

        unused_mask = all_vertices_mask & ~used_mask

        temp = unused_mask
        v_idx = 0

        while temp:
            if temp & 1:
                incident = []

                for t_idx in vertex_to_tris[v_idx]:
                    if t_idx in alive_set and (tri_masks[t_idx] & used_mask) == 0:
                        incident.append(t_idx)

                if incident:
                    if best_incident is None or len(incident) < len(best_incident):
                        best_vertex = v_idx
                        best_incident = incident

                        if len(best_incident) == 1:
                            break

            temp >>= 1
            v_idx += 1

        # No triangle can still be selected
        if best_incident is None:
            if current_count > best_count:
                best_count = current_count
                best_solution_indices = current_solution[:]
            return

        # Branch 1: choose one triangle containing best_vertex
        for t_idx in best_incident:
            tri_mask = tri_masks[t_idx]

            if tri_mask & used_mask:
                continue

            new_used_mask = used_mask | tri_mask

            new_alive = [
                t
                for t in alive_tri_indices
                if t != t_idx and (tri_masks[t] & new_used_mask) == 0
            ]

            current_solution.append(t_idx)
            dfs(new_used_mask, new_alive, current_solution)
            current_solution.pop()

        # Branch 2: leave this vertex unused
        vertex_bit = 1 << best_vertex

        new_used_mask = used_mask | vertex_bit

        new_alive = [
            t
            for t in alive_tri_indices
            if (tri_masks[t] & vertex_bit) == 0
        ]

        dfs(new_used_mask, new_alive, current_solution)

    dfs(
        used_mask=0,
        alive_tri_indices=list(range(num_triangles)),
        current_solution=[]
    )

    best_solution = [
        triangles[t_idx]
        for t_idx in best_solution_indices
    ]

    return best_count, best_solution


# ============================================================
# 4. Factor-pair grid search
# ============================================================

def factor_pairs_at_least_2(q):
    """
    Return all factor pairs (m, n) with m * n = q and m, n >= 2.
    """

    pairs = []

    for m in range(2, int(math.sqrt(q)) + 1):
        if q % m == 0:
            n = q // m
            pairs.append((m, n))

    return pairs


def all_non_linear_grids(q):
    """
    Given required qubits q, find the smallest Q >= q
    that admits a non-linear grid factorization.

    Returns:
        Q, [(m, n), ...]
    """

    Q = q

    while True:
        pairs = factor_pairs_at_least_2(Q)

        if pairs:
            return Q, pairs

        Q += 1


# ============================================================
# 5. Solve one control value
# ============================================================

def solve_one_control(control):
    """
    Compute the exact optimal triangle-packing count for one control value.

    Uses:
        required_qubits = 2 * control - 1

    Returns:
        control, best_count
    """

    required_qubits = 2 * control - 1

    grid_size, grids = all_non_linear_grids(required_qubits)

    best_cnt = []

    for m, n in grids:
        G = build_ibm_qx_chessboard_graph(m, n)

        triangles = enumerate_triangles(G)

        best_count, best_solution = solve_triangle_packing_branch_and_bound_fast(
            G,
            triangles
        )

        best_cnt.append(best_count)

    return control, best_cnt


# ============================================================
# 6. Parallel main
# ============================================================

def main(control_min=4, control_max=30, num_workers=8):
    """
    Parallel exact computation with tqdm progress bar.

    Default:
        controls 4 to 29 inclusive because range(4, 30).

    If you want 4 to 28 inclusive, set control_max=29.

    Returns:
        list of optimal packing counts in control order.
    """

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
            desc="Solving controls"
        ):
            control, best_cnt = future.result()
            results[control] = best_cnt

    list_optimal = [
        results[control]
        for control in controls
    ]

    return list_optimal

# ============================================================
# 7. Run
# ============================================================
from tqdm import tqdm 
if __name__ == "__main__":
    optimal_values = main(
        control_min=4,
        control_max=30,
        num_workers=8
    )

    print(optimal_values)