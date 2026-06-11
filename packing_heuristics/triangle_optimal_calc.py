#!/usr/bin/env python3

import math
import networkx as nx
from concurrent.futures import ProcessPoolExecutor, as_completed
from tqdm import tqdm


def build_diagonal_grid(m, n, diagonal="slash"):
    G = nx.Graph()

    for i in range(m):
        for j in range(n):
            G.add_node((i, j))

    for i in range(m):
        for j in range(n - 1):
            G.add_edge((i, j), (i, j + 1))

    for i in range(m - 1):
        for j in range(n):
            G.add_edge((i, j), (i + 1, j))

    for i in range(m - 1):
        for j in range(n - 1):
            if diagonal == "slash":
                G.add_edge((i + 1, j), (i, j + 1))
            elif diagonal == "backslash":
                G.add_edge((i, j), (i + 1, j + 1))
            elif diagonal == "alternating":
                if (i + j) % 2 == 0:
                    G.add_edge((i, j), (i + 1, j + 1))
                else:
                    G.add_edge((i + 1, j), (i, j + 1))
            else:
                raise ValueError("Invalid diagonal type.")

    return G


def enumerate_triangles(G):
    triangles = set()

    for u in G.nodes():
        neighbors_u = set(G.neighbors(u))

        for v in neighbors_u:
            if u >= v:
                continue

            common_neighbors = neighbors_u.intersection(G.neighbors(v))

            for w in common_neighbors:
                if v < w:
                    triangles.add(tuple(sorted([u, v, w])))

    return sorted(triangles)


def solve_triangle_packing(G, triangles):
    """
    Exact maximum vertex-disjoint triangle packing using bitmask branch-and-bound.

    Faster branching:
        choose an unused vertex that appears in the fewest remaining triangles,
        then branch on selecting each incident triangle or leaving that vertex unused.

    Returns:
        best_count, best_solution
    """

    nodes = list(G.nodes())
    node_to_idx = {node: idx for idx, node in enumerate(nodes)}

    N = len(nodes)
    T = len(triangles)

    if T == 0:
        return 0, []

    # Convert triangles to vertex bitmasks
    tri_masks = []
    for tri in triangles:
        mask = 0
        for node in tri:
            mask |= 1 << node_to_idx[node]
        tri_masks.append(mask)

    # vertex index -> triangle indices containing that vertex
    vertex_to_tris = [[] for _ in range(N)]

    for t_idx, tri in enumerate(triangles):
        for node in tri:
            v_idx = node_to_idx[node]
            vertex_to_tris[v_idx].append(t_idx)

    all_vertices_mask = (1 << N) - 1

    best_count = 0
    best_solution_indices = []

    def dfs(used_mask, alive_tri_indices, current_solution):
        nonlocal best_count, best_solution_indices

        current_count = len(current_solution)

        # Upper bound 1: every additional triangle needs 3 unused vertices
        unused_vertices = N - used_mask.bit_count()
        vertex_bound = current_count + unused_vertices // 3

        if vertex_bound <= best_count:
            return

        # Upper bound 2: cannot take more than remaining alive triangles
        if current_count + len(alive_tri_indices) <= best_count:
            return

        if not alive_tri_indices:
            if current_count > best_count:
                best_count = current_count
                best_solution_indices = current_solution[:]
            return

        alive_set = set(alive_tri_indices)

        # Pick unused vertex with smallest positive number of incident alive triangles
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

        # No selectable triangle remains
        if best_incident is None:
            if current_count > best_count:
                best_count = current_count
                best_solution_indices = current_solution[:]
            return

        # Branch 1: choose one triangle incident to best_vertex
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

        # Branch 2: leave best_vertex unused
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
        alive_tri_indices=list(range(T)),
        current_solution=[]
    )

    best_solution = [
        triangles[t_idx]
        for t_idx in best_solution_indices
    ]

    return best_count, best_solution


def all_non_linear_grids(q):
    def factor_pairs(num):
        pairs = []
        for a in range(2, int(math.sqrt(num)) + 1):
            if num % a == 0:
                pairs.append((a, num // a))
        return pairs

    n = q
    while True:
        pairs = factor_pairs(n)
        if pairs:
            return n, pairs
        n += 1


def solve_one_control(control):
    required_qubits = 2 * control - 1
    grid_size, grids = all_non_linear_grids(required_qubits)

    best_cnt = []

    for m, n in grids:
        G = build_diagonal_grid(m, n, "slash")
        triangles = enumerate_triangles(G)

        best_count, _ = solve_triangle_packing(G, triangles)

        best_cnt.append(best_count)

    return control, best_cnt


def main(control_min=4, control_max=28, num_workers=8):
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
            desc="Solving branch-and-bound"
        ):
            control, best_cnt = future.result()
            results[control] = best_cnt

    list_optimal = [
        results[control]
        for control in controls
    ]

    return list_optimal


if __name__ == "__main__":
    optimal_values = main(
        control_min=4,
        control_max=61,
        num_workers=10
    )

    print(optimal_values)