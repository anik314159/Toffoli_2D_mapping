import itertools
import networkx as nx


# ------------------------------------------------------------
# 1. Enumerate all physical P3 motifs in a topology
# ------------------------------------------------------------

def all_physical_p3_motifs(topology):
    """
    Enumerate all P3 subgraphs in the topology.

    A P3 motif is a 3-vertex path:

        endpoint1 -- center -- endpoint2

    For every node v, we choose every unordered pair of distinct neighbors
    (u, w). This gives the P3:

        u -- v -- w

    Returned format:
        (endpoint1, center, endpoint2)

    Note:
        (u, v, w) and (w, v, u) are the same physical P3 motif.
        We only store one of them.
    """
    p3_motifs = set()

    for center in topology.nodes():
        neighbors = sorted(topology.neighbors(center))

        for i in range(len(neighbors)):
            for j in range(i + 1, len(neighbors)):
                u = neighbors[i]
                w = neighbors[j]

                p3_motifs.add((u, center, w))

    return sorted(p3_motifs)


# ------------------------------------------------------------
# 2. Generate role-aware assignments inside one P3
# ------------------------------------------------------------

def p3_assignments_role_aware(p3):
    """
    For one physical P3 motif:

        endpoint1 -- center -- endpoint2

    Generate role-aware assignments for a logical triple:

        (control1, target, control2)

    Constraint:
      - target must be placed at the center of the P3
      - control1 and control2 must be placed at the endpoints

    Returns dicts:
      {
        "control_positions": (p_c1, p_c2),
        "target_position": p_t,
        "physical_assignment": (p_c1, p_t, p_c2),
        "reserved_vertices": all 3 P3 vertices
      }

    The physical_assignment preserves the logical ordering:
        logical_triple = (c1, t, c2)
        physical_assignment = (p_c1, p_t, p_c2)
    """
    endpoint1, center, endpoint2 = p3

    out = []

    # Assignment 1:
    # c1 -> endpoint1, target -> center, c2 -> endpoint2
    out.append({
        "control_positions": (endpoint1, endpoint2),
        "target_position": center,
        "physical_assignment": (endpoint1, center, endpoint2),
        "reserved_vertices": set(p3),
    })

    # Assignment 2:
    # c1 -> endpoint2, target -> center, c2 -> endpoint1
    out.append({
        "control_positions": (endpoint2, endpoint1),
        "target_position": center,
        "physical_assignment": (endpoint2, center, endpoint1),
        "reserved_vertices": set(p3),
    })

    return out


# ------------------------------------------------------------
# 3. Generate placement candidates for one logical layer
# ------------------------------------------------------------

def generate_layer_candidates_p3(layer_triples, topology):
    """
    For one logical layer:
        layer_triples = [[c1, t, c2], [c1, t, c2], ...]

    Generate one candidate per:
        (logical triple, physical P3 assignment)

    Assumed logical ordering:
        (control1, target, control2)

    Physical placement ordering:
        (physical_control1, physical_target, physical_control2)

    The target is always placed at the middle vertex of the P3.
    """
    physical_p3s = all_physical_p3_motifs(topology)
    candidates = []

    for tidx, triple in enumerate(layer_triples):
        triple = tuple(triple)

        if len(triple) != 3:
            raise ValueError(
                f"Expected triple [c1, t, c2], got {triple}"
            )

        c1, t, c2 = triple

        for pidx, p3 in enumerate(physical_p3s):
            for aidx, assn in enumerate(p3_assignments_role_aware(p3)):
                candidates.append({
                    "id": f"T{tidx}_P3{pidx}_A{aidx}",
                    "triple_index": tidx,
                    "logical_triple": triple,                         # (c1,t,c2)
                    "physical_p3": tuple(p3),                         # (endpoint,center,endpoint)
                    "control_positions": tuple(assn["control_positions"]),
                    "target_position": assn["target_position"],
                    "physical_assignment": tuple(assn["physical_assignment"]),  # (pc1,pt,pc2)
                    "reserved_vertices": set(assn["reserved_vertices"]),
                    "used_vertices": set(assn["physical_assignment"]),
                    "weight": 1,
                })

    return candidates


# ------------------------------------------------------------
# 4. Build conflict graph H
# ------------------------------------------------------------

def build_conflict_graph_p3(candidates):
    """
    Node = one candidate placement.
    Edge = conflict.

    Conflicts if:
      1. same logical triple
         A logical triple cannot be placed more than once.

      2. reserved P3 vertices overlap
         This enforces vertex-disjoint P3 motif packings.
    """
    H = nx.Graph()

    for c in candidates:
        H.add_node(
            c["id"],
            triple_index=c["triple_index"],
            logical_triple=c["logical_triple"],
            physical_p3=c["physical_p3"],
            control_positions=c["control_positions"],
            target_position=c["target_position"],
            physical_assignment=c["physical_assignment"],
            reserved_vertices=c["reserved_vertices"],
            used_vertices=c["used_vertices"],
            weight=c["weight"],
        )

    for c1, c2 in itertools.combinations(candidates, 2):
        conflict = False

        # Same logical triple -> only one placement may be chosen
        if c1["triple_index"] == c2["triple_index"]:
            conflict = True

        # Overlap in reserved P3 vertices -> not vertex-disjoint P3 packings
        elif c1["reserved_vertices"] & c2["reserved_vertices"]:
            conflict = True

        if conflict:
            H.add_edge(c1["id"], c2["id"])

    return H


# ------------------------------------------------------------
# 5. Minimum-degree MIS Greedy Local Search heuristic
# ------------------------------------------------------------

def solve_mis_greedy_local_search(H):
    """
    Greedy MIS + local improvement.

    Step 1:
        Build an initial independent set using min-degree greedy.

    Step 2:
        Repeatedly try 1-for-2 improvements:
            remove one chosen node,
            add two unchosen non-conflicting nodes.
    """

    # --------------------------------------------------
    # Step 1: Min-degree greedy initialization
    # --------------------------------------------------
    remaining = set(H.nodes())
    chosen = []

    while remaining:
        def degree_in_remaining(n):
            return sum(1 for nbr in H.neighbors(n) if nbr in remaining)

        best = min(remaining, key=degree_in_remaining)
        chosen.append(best)

        to_remove = {best} | {nbr for nbr in H.neighbors(best) if nbr in remaining}
        remaining -= to_remove

    chosen = set(chosen)

    # --------------------------------------------------
    # Step 2: Local improvement by 1-for-2 exchange
    # --------------------------------------------------
    improved = True

    while improved:
        improved = False
        not_chosen = set(H.nodes()) - chosen

        for u in list(chosen):
            # Try removing u
            base = chosen - {u}

            candidates = list(not_chosen)

            # Try adding two non-conflicting outside nodes
            for i in range(len(candidates)):
                for j in range(i + 1, len(candidates)):
                    a = candidates[i]
                    b = candidates[j]

                    # a and b must not conflict with each other
                    if H.has_edge(a, b):
                        continue

                    # a and b must not conflict with current base set
                    if any(H.has_edge(a, x) for x in base):
                        continue

                    if any(H.has_edge(b, x) for x in base):
                        continue

                    # valid improvement: replace 1 by 2
                    chosen = base | {a, b}
                    improved = True
                    break

                if improved:
                    break

            if improved:
                break

    return list(chosen), len(chosen)


# ------------------------------------------------------------
# 6. Solve one logical layer using P3 motifs
# ------------------------------------------------------------

def solve_one_layer_p3(layer_triples, topology, verbose=False):
    """
    Solve one logical layer using:
      - P3 placement candidates
      - conflict graph
      - min-degree MIS greedy local-search heuristic

    Each logical triple is ordered as:
        (c1, t, c2)

    The chosen physical assignment is ordered as:
        (p_c1, p_t, p_c2)

    with p_t always the center vertex of the P3.
    """
    candidates = generate_layer_candidates_p3(layer_triples, topology)
    H = build_conflict_graph_p3(candidates)
    chosen, packed_count = solve_mis_greedy_local_search(H)

    if verbose:
        print("Logical triples in this layer (c1, t, c2):")
        for triple in layer_triples:
            print(" ", tuple(triple))

        print("\nChosen P3 placements:")
        for node in chosen:
            data = H.nodes[node]
            print(
                f"logical {data['logical_triple']} "
                f"-> controls {data['control_positions']}, "
                f"target {data['target_position']} "
                f"inside P3 {data['physical_p3']}"
            )

        print("\nPacked P3 motifs in this round:", packed_count)

    return H, chosen


# ------------------------------------------------------------
# 7. Convert chosen placements to a 2D logical placement array
# ------------------------------------------------------------

def placements_to_2d_array_p3(grid_graph, chosen_placements):
    """
    Build a 2D array arr[row][col] = logical qubit at that physical location.

    For chosen P3 placements:
      - place the 3 qubits of each logical triple into the chosen 3 positions
      - fill remaining grid positions with leftover logical qubits in increasing order

    Assumes logical labels are integer qubit indices.

    Logical triple order:
        (c1, t, c2)

    Physical assignment order:
        (p_c1, p_t, p_c2)
    """
    max_r = max(r for r, c in grid_graph.nodes())
    max_c = max(c for r, c in grid_graph.nodes())

    arr = [[-1 for _ in range(max_c + 1)] for _ in range(max_r + 1)]

    used_logicals = set()

    for placement in chosen_placements:
        logical = placement["logical_triple"]              # (c1,t,c2)
        physical = placement["physical_assignment"]        # (pc1,pt,pc2)

        if len(logical) != 3 or len(physical) != 3:
            raise ValueError("Expected 3 logical qubits mapped to 3 physical positions.")

        for lq, pq in zip(logical, physical):
            r, c = pq

            if arr[r][c] != -1 and arr[r][c] != lq:
                raise ValueError(
                    f"Conflict at physical node {pq}: "
                    f"{arr[r][c]} already placed, cannot place {lq}."
                )

            arr[r][c] = lq
            used_logicals.add(lq)

    # Fill remaining cells with leftover logical qubits
    n_phys = (max_r + 1) * (max_c + 1)
    all_logicals = list(range(n_phys))
    leftovers = [q for q in all_logicals if q not in used_logicals]

    for r in range(max_r + 1):
        for c in range(max_c + 1):
            if arr[r][c] == -1:
                arr[r][c] = leftovers.pop(0)

    return arr


def print_2d_array(arr):
    for row in arr:
        print(row)


# ------------------------------------------------------------
# 8. Generate target permutation from the final placement array
# ------------------------------------------------------------

def grid_index(node, ncols):
    """
    Convert (row, col) -> flat physical index in row-major order.
    """
    r, c = node
    return r * ncols + c


def array_to_target_permutation(arr):
    """
    If initial placement is identity:
        logical qubit q starts at physical node q

    and final placement array says:
        arr[r][c] = q

    then target permutation is:
        q -> final_physical_index

    Returns:
        perm : dict[int, int]
    """
    nrows = len(arr)
    ncols = len(arr[0])
    perm = {}

    for r in range(nrows):
        for c in range(ncols):
            logical_q = arr[r][c]
            final_phys = r * ncols + c
            perm[logical_q] = final_phys

    return perm


# ------------------------------------------------------------
# 9. Convenience wrapper
# ------------------------------------------------------------

def place_one_layer_on_grid(layer_triples, topology, verbose=True):
    """
    Solve one logical layer on a grid topology using:
      - P3 candidates
      - conflict graph
      - min-degree MIS heuristic

    Returns:
      H, chosen_nodes, chosen_data, placement_array, target_perm
    """
    H, chosen_nodes = solve_one_layer_p3(layer_triples, topology, verbose=verbose)
    chosen_data = [H.nodes[n] for n in chosen_nodes]

    arr = placements_to_2d_array_p3(topology, chosen_data)
    perm = array_to_target_permutation(arr)

    if verbose:
        print("\n2D logical placement array:")
        print_2d_array(arr)

        print("\nTarget permutation (logical -> final physical):")
        for q in sorted(perm):
            print(f"{q} -> {perm[q]}")

    return H, chosen_nodes, chosen_data, arr, perm


# ------------------------------------------------------------
# 10. Optional topology helper: slash diagonal grid
# ------------------------------------------------------------

def build_slash_diagonal_grid(m, n):
    """
    Build an m x n grid with slash diagonals in every cell.

    Nodes:
        (r, c), where 0 <= r < m and 0 <= c < n

    Edges:
        - horizontal grid edges
        - vertical grid edges
        - slash diagonal in each cell:
              (r + 1, c) -- (r, c + 1)

    This is useful if you want P3 motifs in the diagonal-grid topology
    instead of the plain grid topology.
    """
    G = nx.Graph()

    for r in range(m):
        for c in range(n):
            G.add_node((r, c))

    # Horizontal edges
    for r in range(m):
        for c in range(n - 1):
            G.add_edge((r, c), (r, c + 1))

    # Vertical edges
    for r in range(m - 1):
        for c in range(n):
            G.add_edge((r, c), (r + 1, c))

    # Slash diagonals
    for r in range(m - 1):
        for c in range(n - 1):
            G.add_edge((r + 1, c), (r, c + 1))

    return G


# ------------------------------------------------------------
# 11. Example usage
# ------------------------------------------------------------

if __name__ == "__main__":
    import copy

    # Each triple is assumed to be:
    # [control1, target, control2]
    #
    # The physical placement will preserve this order:
    #   control1 -- target -- control2
    #
    # where target is placed at the center of a physical P3.
    original_layers = [
        [[0, 15, 1], [2, 16, 3], [4, 17, 5],
         [6, 18, 7], [8, 19, 9], [10, 20, 11],
         [12, 21, 13]],

        [[14, 22, 15], [16, 23, 17],
         [18, 24, 19], [20, 25, 21]],

        [[22, 26, 23], [24, 27, 25]],

        [[26, 28, 27]]
    ]

    p3_layers = copy.deepcopy(original_layers)

    # Option 1: plain rectangular grid
    topology = nx.grid_2d_graph(16, 2)

    # Option 2: slash diagonal grid
    # topology = build_slash_diagonal_grid(16, 2)

    N = topology.number_of_nodes()

    layer_index = 0

    while layer_index < len(p3_layers):
        print("\n==============================")
        print("Layer index:", layer_index)
        print("Current layer:", p3_layers[layer_index])

        H, chosen_nodes, chosen_data, arr, perm = place_one_layer_on_grid(
            p3_layers[layer_index],
            topology,
            verbose=False
        )

        # -----------------------------
        # Validate arr
        # -----------------------------
        flat_arr = []
        for row in arr:
            flat_arr += row

        duplicates = sorted([x for x in set(flat_arr) if flat_arr.count(x) > 1])
        missing = sorted(set(range(N)) - set(flat_arr))

        print("flat_arr:", flat_arr)
        print("len(flat_arr):", len(flat_arr))
        print("unique:", len(set(flat_arr)))
        print("duplicates:", duplicates)
        print("missing:", missing)

        assert len(flat_arr) == N, "arr does not contain N entries"
        assert len(set(flat_arr)) == N, "arr is not a valid permutation"
        assert set(flat_arr) == set(range(N)), "arr does not contain exactly 0 to N-1"

        # -----------------------------
        # Validate placed triple IDs
        # -----------------------------
        placed_triples_id = []

        for data in chosen_data:
            tid = data["triple_index"]

            assert 0 <= tid < len(p3_layers[layer_index]), \
                f"Invalid triple index {tid}"

            placed_triples_id.append(tid)

        assert len(placed_triples_id) == len(set(placed_triples_id)), \
            "Same triple placed more than once"

        # Prevent infinite loop
        if len(chosen_data) == 0 and len(p3_layers[layer_index]) > 0:
            raise RuntimeError(
                f"No triple could be placed at layer_index={layer_index}. "
                f"This would cause an infinite loop. Layer = {p3_layers[layer_index]}"
            )

        placed_triples_id = set(placed_triples_id)

        new_triples = [
            triple for i, triple in enumerate(p3_layers[layer_index])
            if i not in placed_triples_id
        ]

        print("Chosen data:", chosen_data)
        print("Chosen nodes:", chosen_nodes)
        print("Placed triple IDs:", placed_triples_id)
        print("Remaining triples:", new_triples)

        # -----------------------------
        # Validate chosen P3 placements
        # -----------------------------
        seen_vertices = set()

        for data in chosen_data:
            vertices = set(data["reserved_vertices"])

            overlap = seen_vertices & vertices
            assert not overlap, (
                f"Two placed triples share physical vertices: {overlap}\n"
                f"Current triple: {data['logical_triple']}\n"
                f"Current P3: {data['physical_p3']}"
            )

            seen_vertices |= vertices

            # Check that target is at the middle of the physical P3
            logical_c1, logical_t, logical_c2 = data["logical_triple"]
            physical_c1, physical_t, physical_c2 = data["physical_assignment"]

            assert physical_t == data["target_position"], \
                "Target physical location does not match target_position."

            endpoint1, center, endpoint2 = data["physical_p3"]

            assert physical_t == center, \
                "Target is not placed at the center of the P3."

            assert topology.has_edge(physical_c1, physical_t), \
                "control1 is not adjacent to target."

            assert topology.has_edge(physical_t, physical_c2), \
                "target is not adjacent to control2."

        print("No physical overlap among chosen P3 placements.")
        print("All chosen P3 placements have target in the middle.")

        # -----------------------------
        # Insert unplaced triples into next layer
        # -----------------------------
        if new_triples:
            p3_layers.insert(layer_index + 1, new_triples)

        print("perm:", perm)

        layer_index += 1