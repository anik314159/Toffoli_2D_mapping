import networkx as nx
from itertools import combinations
import random

from chessboard_optimal_calc import (
    all_non_linear_grids,
    enumerate_triangles,
    build_ibm_qx_chessboard_graph,
)


# ============================================================
# Conflict graph
# ============================================================

def build_triangle_conflict_graph(triangles):
    """
    Build the conflict graph for triangle packing.

    Node:
        one triangle

    Edge:
        two triangles share at least one physical vertex.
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
    Convert MIS node indices back to actual graph triangles.
    """

    return [H.nodes[v]["triangle"] for v in solution]


# ============================================================
# Heuristic 1: Min-degree greedy MIS
# ============================================================

def mis_min_degree_greedy(H):
    """
    Repeatedly select the triangle with the fewest conflicts.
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
# Heuristic 2: Max-degree removal MIS
# ============================================================

def mis_max_degree_removal(H):
    """
    Repeatedly remove the node with the largest conflict degree
    until the graph has no edges.

    The remaining nodes form an independent set.
    """

    G = H.copy()

    while G.number_of_edges() > 0:
        v = max(G.nodes, key=lambda x: G.degree[x])
        G.remove_node(v)

    return list(G.nodes())


# ============================================================
# Heuristic 3: Randomized min-degree greedy MIS
# ============================================================

def mis_randomized_min_degree_greedy(H, trials=200, top_k=5, seed=0):
    """
    Randomized version of min-degree greedy.

    At each step:
        sort nodes by degree
        randomly choose from the top_k lowest-degree nodes

    Runs multiple trials and returns the best solution.
    """

    random.seed(seed)

    best_solution = []

    for _ in range(trials):
        G = H.copy()
        solution = []

        while G.number_of_nodes() > 0:
            nodes = sorted(G.nodes, key=lambda x: G.degree[x])

            candidate_list = nodes[:min(top_k, len(nodes))]
            v = random.choice(candidate_list)

            solution.append(v)

            remove_set = set(G.neighbors(v))
            remove_set.add(v)

            G.remove_nodes_from(remove_set)

        if len(solution) > len(best_solution):
            best_solution = solution

    return best_solution


# ============================================================
# Optional: local improvement 1-to-2
# ============================================================

def improve_1_to_2(H, initial_solution):
    """
    Local improvement:
        replace 1 selected node by 2 non-selected compatible nodes
        whenever possible.
    """

    solution = set(initial_solution)
    improved = True

    while improved:
        improved = False
        outside = set(H.nodes) - solution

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


def mis_min_degree_plus_local_improvement(H):
    """
    Min-degree greedy followed by 1-to-2 local improvement.
    """

    initial = mis_min_degree_greedy(H)
    improved = improve_1_to_2(H, initial)

    return improved


# ============================================================
# Main evaluator
# ============================================================

def main(
    heuristic,
    control_min=4,
    control_max=30,
):
    """
    Run a given MIS heuristic on all generated chessboard graphs.

    Returns:
        list_results

    where:
        list_results[i] = list of heuristic packing counts
        for all candidate grids of that control value.
    """

    controls = range(control_min, control_max)

    list_results = []

    for control in controls:
        required_qubits = 2 * control - 1

        grid_size, grids = all_non_linear_grids(required_qubits)

        control_results = []

        for m, n in grids:
            G = build_ibm_qx_chessboard_graph(
                m=m,
                n=n
            )

            triangles = enumerate_triangles(G)

            conflict_graph = build_triangle_conflict_graph(triangles)

            I = heuristic(conflict_graph)

            packed_triangles = get_packed_triangles(conflict_graph, I)

            control_results.append(len(packed_triangles))

        list_results.append(control_results)

    return list_results


# ============================================================
# Run different heuristics
# ============================================================

if __name__ == "__main__":

    min_degree_results = main(
        heuristic=mis_min_degree_greedy,
        control_min=4,
        control_max=30
    )

    max_degree_removal_results = main(
        heuristic=mis_max_degree_removal,
        control_min=4,
        control_max=30
    )

    randomized_results = main(
        heuristic=lambda H: mis_randomized_min_degree_greedy(
            H,
            trials=200,
            top_k=5,
            seed=42
        ),
        control_min=4,
        control_max=30
    )

    local_improvement_results = main(
        heuristic=mis_min_degree_plus_local_improvement,
        control_min=4,
        control_max=30
    )

    print("Min-degree greedy:")
    print(min_degree_results)

    print("\nMax-degree removal:")
    print(max_degree_removal_results)

    print("\nRandomized min-degree greedy:")
    print(randomized_results)

    print("\nMin-degree + 1-to-2 local improvement:")
    print(local_improvement_results)