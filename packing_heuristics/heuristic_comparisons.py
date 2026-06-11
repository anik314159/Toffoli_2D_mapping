# import networkx as nx
# from itertools import combinations
# import math 
# from triangle_optimal_calc import all_non_linear_grids, enumerate_triangles, build_diagonal_grid


# def build_triangle_conflict_graph(triangles):
#     """
#     Build the conflict graph for triangle packing.

#     Parameters
#     ----------
#     triangles : list
#         List of triangles.
#         Each triangle should be an iterable of 3 grid vertices.

#         Example:
#             triangles = [
#                 ((0, 0), (1, 0), (0, 1)),
#                 ((1, 0), (1, 1), (0, 1)),
#                 ...
#             ]

#     Returns
#     -------
#     H : networkx.Graph
#         Conflict graph.

#         Nodes:
#             triangle indices 0, 1, 2, ...

#         Node attributes:
#             H.nodes[i]["triangle"] stores the actual triangle.

#         Edges:
#             Edge (i, j) exists if triangle i and triangle j share
#             at least one grid vertex.
#     """

#     H = nx.Graph()

#     # Add one node per triangle
#     for idx, tri in enumerate(triangles):
#         H.add_node(idx, triangle=tuple(tri))

#     # Add conflict edges
#     for i, j in combinations(range(len(triangles)), 2):
#         tri_i = set(triangles[i])
#         tri_j = set(triangles[j])

#         if not tri_i.isdisjoint(tri_j):
#             H.add_edge(i, j)

#     return H

# def mis_min_degree_greedy(H):
#     """
#     Greedy MIS heuristic.

#     Repeatedly selects a node with minimum degree in the remaining
#     conflict graph.

#     For triangle packing:
#         node = triangle
#         edge = conflict / shared vertex

#     Returns
#     -------
#     solution : list
#         List of selected triangle-node indices.
#     """

#     G = H.copy()
#     solution = []

#     while G.number_of_nodes() > 0:
#         v = min(G.nodes, key=lambda x: G.degree[x])

#         solution.append(v)

#         remove_set = set(G.neighbors(v))
#         remove_set.add(v)

#         G.remove_nodes_from(remove_set)

#     return solution
# def get_packed_triangles(H, solution):
#     """
#     Convert MIS node indices back to actual grid triangles.
#     """

#     return [H.nodes[v]["triangle"] for v in solution]
# def driver_optimal():
#     controls = range(4,28)
#     all_grids = []
#     for control in controls:
#         # layers = driver(control)
#         grids = all_non_linear_grids(2*control - 1)
#         all_grids.append(grids)
#         # num_qubits

#     print(all_grids)
#     list_min_degree = []
    

#     for grids in all_grids:

#         # print("control", (grids[0] + 1 )//2)
#         best_cnt = 0
#         for grid in grids[1]:
#             m = grid[0]
#             n = grid[1]           
#             G = build_diagonal_grid(m, n, "slash")
#             triangles = enumerate_triangles(G)
#             conflict_graph = build_triangle_conflict_graph(triangles)
#             I1 = mis_min_degree_greedy(conflict_graph)
#             packed_1 = get_packed_triangles(conflict_graph, I1)
#             # print("Minimum-degree greedy:", len(packed_1))
#             best_cnt = max(len(packed_1),best_cnt)
            
#             # best_count, best_packing = solve_triangle_packing(G, triangles)
#             # print(f"Grid size: {args.m} x {args.n}")
#             # print(f"Diagonal type: {args.diagonal}")
#             # print(f"Number of vertices: {G.number_of_nodes()}")
#             # print(f"Number of edges: {G.number_of_edges()}")
#             # print(f"Number of triangles found: {len(triangles)}")
#             # print(f"Maximum number of vertex-disjoint triangle packings: {best_count}")

#             # print()
#         list_min_degree.append(best_cnt)
#     print(list_min_degree)
# if __name__ == "__main__":
#     driver_optimal()


import networkx as nx
from itertools import combinations
from triangle_optimal_calc import (
    all_non_linear_grids,
    enumerate_triangles,
    build_diagonal_grid,
)


def build_triangle_conflict_graph(triangles):
    """
    Build the conflict graph for triangle packing.

    Node:
        one node per triangle

    Edge:
        two triangle-nodes are adjacent if the corresponding
        triangles share at least one physical vertex.
    """

    H = nx.Graph()

    for idx, tri in enumerate(triangles):
        H.add_node(idx, triangle=tuple(tri))

    for i, j in combinations(range(len(triangles)), 2):
        if not set(triangles[i]).isdisjoint(set(triangles[j])):
            H.add_edge(i, j)

    return H


def get_packed_triangles(H, solution):
    """
    Convert MIS node indices back to actual grid triangles.
    """

    return [H.nodes[v]["triangle"] for v in solution]


# ============================================================
# Heuristic 1: Minimum-degree greedy MIS
# ============================================================

def mis_min_degree_greedy(H):
    """
    Repeatedly selects a node with minimum degree in the remaining graph.
    """

    G = H.copy()
    solution = []

    while G.number_of_nodes() > 0:
        v = min(G.nodes, key=lambda x: G.degree[x])

        solution.append(v)

        remove_set = set(G.neighbors(v))
        remove_set.add(v)

        G.remove_nodes_from(remove_set)

    return solution


# ============================================================
# Heuristic 2: Maximum-degree removal
# ============================================================

def mis_max_degree_removal(H):
    """
    Repeatedly remove the highest-degree node until no edges remain.

    The remaining nodes form an independent set.
    """

    G = H.copy()

    while G.number_of_edges() > 0:
        v = max(G.nodes, key=lambda x: G.degree[x])
        G.remove_node(v)

    return list(G.nodes())


# ============================================================
# Heuristic 3: Min-degree + 1-to-2 local improvement
# ============================================================

def improve_1_to_2(H, initial_solution):
    """
    Local improvement:
        replace 1 selected node by 2 compatible non-selected nodes
        whenever possible.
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

                # v is allowed if it conflicts only with s,
                # because s will be removed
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
# Run one heuristic over all slashed-grid instances
# ============================================================

def run_heuristic_on_slashed_grids(
    heuristic,
    control_min=4,
    control_max=28,
    diagonal="slash",
):
    """
    Returns:
        result

    where:
        result[i] is a list of heuristic packing counts for
        all candidate grids of one control value.
    """

    results = []

    for control in range(control_min, control_max):
        required_qubits = 2 * control - 1

        grid_size, grids = all_non_linear_grids(required_qubits)

        control_values = []

        for m, n in grids:
            G = build_diagonal_grid(m, n, diagonal)

            triangles = enumerate_triangles(G)

            conflict_graph = build_triangle_conflict_graph(triangles)

            solution = heuristic(conflict_graph)

            packed_triangles = get_packed_triangles(conflict_graph, solution)

            control_values.append(len(packed_triangles))

        results.append(control_values)

    return results


# ============================================================
# Run all heuristics
# ============================================================

def driver_heuristics():
    heuristics = {
        "min_degree": mis_min_degree_greedy,
        "max_degree_removal": mis_max_degree_removal,
        "min_degree_local": mis_min_degree_plus_local,
    }

    all_results = {}

    for name, heuristic in heuristics.items():
        values = run_heuristic_on_slashed_grids(
            heuristic=heuristic,
            control_min=4,
            control_max=61,
            diagonal="slash",
        )

        all_results[name] = values

    return all_results


if __name__ == "__main__":
    all_results = driver_heuristics()

    for name, values in all_results.items():
        print(name)
        print(values)
        print()