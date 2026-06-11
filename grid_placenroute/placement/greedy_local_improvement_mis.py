import itertools
import networkx as nx


# ------------------------------------------------------------
# 1. Enumerate all unit squares in a rectangular grid graph
# ------------------------------------------------------------

def all_physical_squares(grid_graph):
    """
    Enumerate all axis-aligned 2x2 squares in an nx.grid_2d_graph.

    Each square is returned in a fixed clockwise order:
        (top_left, top_right, bottom_right, bottom_left)
    """
    nodes = set(grid_graph.nodes())
    squares = []

    for (r, c) in nodes:
        tl = (r, c)
        tr = (r, c + 1)
        br = (r + 1, c + 1)
        bl = (r + 1, c)

        if tr in nodes and br in nodes and bl in nodes:
            needed_edges = [(tl, tr), (tr, br), (br, bl), (bl, tl)]
            if all(grid_graph.has_edge(u, v) or grid_graph.has_edge(v, u) for u, v in needed_edges):
                squares.append((tl, tr, br, bl))

    return sorted(squares)


# ------------------------------------------------------------
# 2. Generate role-aware assignments inside one square
# ------------------------------------------------------------

def square_assignments_role_aware(square):
    """
    For one square with 4 corners in clockwise order:
        (top_left, top_right, bottom_right, bottom_left)

    Generate role-aware assignments for a logical quadruple:
        (control1, control2, target, ancilla)

    Constraint:
      - controls must be diagonally opposite
      - target and ancilla occupy the other two corners

    Returns dicts:
      {
        "control_positions": (p_c1, p_c2),
        "target_position": p_t,
        "ancilla_position": p_a,
        "physical_assignment": (p_c1, p_c2, p_t, p_a),
        "reserved_vertices": all 4 square vertices
      }
    """
    tl, tr, br, bl = square

    out = []

    # Controls on diagonal (tl, br)
    out.append({
        "control_positions": (tl, br),
        "target_position": tr,
        "ancilla_position": bl,
        "physical_assignment": (tl, br, tr, bl),
        "reserved_vertices": set(square),
    })
    out.append({
        "control_positions": (tl, br),
        "target_position": bl,
        "ancilla_position": tr,
        "physical_assignment": (tl, br, bl, tr),
        "reserved_vertices": set(square),
    })

    # Controls on diagonal (tr, bl)
    out.append({
        "control_positions": (tr, bl),
        "target_position": tl,
        "ancilla_position": br,
        "physical_assignment": (tr, bl, tl, br),
        "reserved_vertices": set(square),
    })
    out.append({
        "control_positions": (tr, bl),
        "target_position": br,
        "ancilla_position": tl,
        "physical_assignment": (tr, bl, br, tl),
        "reserved_vertices": set(square),
    })

    return out


# ------------------------------------------------------------
# 3. Generate placement candidates for one logical layer
# ------------------------------------------------------------

def generate_layer_candidates_square(layer_quadruples, topology):
    """
    For one logical Toffoli layer:
        layer_quadruples = [[c1,c2,t,a], [c1,c2,t,a], ...]

    Generate one candidate per:
        (logical quadruple, physical square assignment)

    Assumed order of logical quadruple:
        (control1, control2, target, ancilla)
    """
    physical_squares = all_physical_squares(topology)
    candidates = []

    for qidx, quad in enumerate(layer_quadruples):
        quad = tuple(quad)

        if len(quad) != 4:
            raise ValueError(
                f"Expected quadruple [c1, c2, t, a], got {quad}"
            )

        for sidx, sq in enumerate(physical_squares):
            for aidx, assn in enumerate(square_assignments_role_aware(sq)):
                candidates.append({
                    "id": f"Q{qidx}_S{sidx}_A{aidx}",
                    "quadruple_index": qidx,
                    "logical_quadruple": quad,                     # (c1,c2,t,a)
                    "physical_square": tuple(sq),
                    "control_positions": tuple(assn["control_positions"]),
                    "target_position": assn["target_position"],
                    "ancilla_position": assn["ancilla_position"],
                    "physical_assignment": tuple(assn["physical_assignment"]),  # (pc1,pc2,pt,pa)
                    "reserved_vertices": set(assn["reserved_vertices"]),
                    "used_vertices": set(assn["physical_assignment"]),
                    "weight": 1,
                })

    return candidates


# ------------------------------------------------------------
# 4. Build conflict graph H
# ------------------------------------------------------------

def build_conflict_graph_square(candidates):
    """
    Node = one candidate placement.
    Edge = conflict.

    Conflicts if:
      1. same logical quadruple (cannot choose two placements for same gate)
      2. reserved square vertices overlap
         (this enforces vertex-disjoint square packings)
    """
    H = nx.Graph()

    for c in candidates:
        H.add_node(
            c["id"],
            quadruple_index=c["quadruple_index"],
            logical_quadruple=c["logical_quadruple"],
            physical_square=c["physical_square"],
            control_positions=c["control_positions"],
            target_position=c["target_position"],
            ancilla_position=c["ancilla_position"],
            physical_assignment=c["physical_assignment"],
            reserved_vertices=c["reserved_vertices"],
            used_vertices=c["used_vertices"],
            weight=c["weight"],
        )

    for c1, c2 in itertools.combinations(candidates, 2):
        conflict = False

        # Same logical quadruple -> only one placement may be chosen
        if c1["quadruple_index"] == c2["quadruple_index"]:
            conflict = True

        # Overlap in reserved square vertices -> not vertex-disjoint square packings
        elif c1["reserved_vertices"] & c2["reserved_vertices"]:
            conflict = True

        if conflict:
            H.add_edge(c1["id"], c2["id"])

    return H


# ------------------------------------------------------------
# 5. Minimum-degree MIS Greedy Local search heuristic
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
    # Helper: check if a set of nodes is independent
    # --------------------------------------------------
    def is_independent(node_set):
        node_list = list(node_set)
        for i in range(len(node_list)):
            for j in range(i + 1, len(node_list)):
                if H.has_edge(node_list[i], node_list[j]):
                    return False
        return True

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
# 6. Solve one logical layer
# ------------------------------------------------------------

def solve_one_layer_square(layer_quadruples, topology, verbose=False):
    candidates = generate_layer_candidates_square(layer_quadruples, topology)
    H = build_conflict_graph_square(candidates)
    chosen, packed_count = solve_mis_greedy_local_search(H)

    if verbose:
        print("Logical Toffoli quadruples in this layer (c1, c2, t, a):")
        for q in layer_quadruples:
            print(" ", tuple(q))

        print("\nChosen placements:")
        for node in chosen:
            data = H.nodes[node]
            print(
                f"logical {data['logical_quadruple']} "
                f"-> controls {data['control_positions']}, "
                f"target {data['target_position']}, "
                f"ancilla {data['ancilla_position']} "
                f"inside square {data['physical_square']}"
            )

        print("\nPacked Toffolis in this round:", packed_count)

    return H, chosen


# ------------------------------------------------------------
# 7. Convert chosen placements to a 2D logical placement array
# ------------------------------------------------------------

def placements_to_2d_array_square(grid_graph, chosen_placements):
    """
    Build a 2D array arr[row][col] = logical qubit at that physical location.

    For chosen square placements:
      - place the 4 qubits of each logical quadruple into the chosen 4 positions
      - fill remaining grid positions with leftover logical qubits in increasing order

    Assumes logical labels are integer qubit indices.
    """
    max_r = max(r for r, c in grid_graph.nodes())
    max_c = max(c for r, c in grid_graph.nodes())

    arr = [[-1 for _ in range(max_c + 1)] for _ in range(max_r + 1)]

    used_logicals = set()

    for placement in chosen_placements:
        logical = placement["logical_quadruple"]            # (c1,c2,t,a)
        physical = placement["physical_assignment"]         # (pc1,pc2,pt,pa)

        if len(logical) != 4 or len(physical) != 4:
            raise ValueError("Expected 4 logical qubits mapped to 4 physical positions.")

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

def place_one_layer_on_grid(layer_quadruples, topology, verbose=True):
    """
    Solve one logical layer on a grid topology using:
      - square candidates
      - conflict graph
      - min-degree MIS heuristic

    Returns:
      H, chosen_nodes, chosen_data, placement_array, target_perm
    """
    H, chosen_nodes = solve_one_layer_square(layer_quadruples, topology, verbose=verbose)
    chosen_data = [H.nodes[n] for n in chosen_nodes]

    arr = placements_to_2d_array_square(topology, chosen_data)
    perm = array_to_target_permutation(arr)

    if verbose:
        print("\n2D logical placement array:")
        print_2d_array(arr)

        print("\nTarget permutation (logical -> final physical):")
        for q in sorted(perm):
            print(f"{q} -> {perm[q]}")

    return H, chosen_nodes, chosen_data, arr, perm


# ------------------------------------------------------------
# 10. Example usage
# ------------------------------------------------------------

if __name__ == "__main__":
    import networkx as nx
    import copy

    # Each quadruple is assumed to be:
    # [control1, control2, target, ancilla]
    original_layers = [
        [[0, 1, 15, 22], [2, 3, 16, 23], [4, 5, 17, 24],
         [6, 7, 18, 25], [8, 9, 19, 26], [10, 11, 20, 27],
         [12, 13, 21, 28]],

        [[14, 15, 22, 22], [16, 17, 23, 23],
         [18, 19, 24, 24], [20, 21, 25, 25]],

        [[22, 23, 26, 22], [24, 25, 27, 23]],

        [[26, 27, 28, 22]]
    ]

    toffoli_layers = copy.deepcopy(original_layers)

    topology = nx.grid_2d_graph(16, 2)
    N = topology.number_of_nodes()

    layer_index = 0

    while layer_index < len(toffoli_layers):
        print("\n==============================")
        print("Layer index:", layer_index)
        print("Current layer:", toffoli_layers[layer_index])

        H, chosen_nodes, chosen_data, arr, perm = place_one_layer_on_grid(
            toffoli_layers[layer_index],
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
        # Validate placed quadruple IDs
        # -----------------------------
        placed_quadruples_id = []

        for data in chosen_data:
            qid = data["quadruple_index"]

            assert 0 <= qid < len(toffoli_layers[layer_index]), \
                f"Invalid quadruple index {qid}"

            placed_quadruples_id.append(qid)

        assert len(placed_quadruples_id) == len(set(placed_quadruples_id)), \
            "Same quadruple placed more than once"

        # Prevent infinite loop
        if len(chosen_data) == 0 and len(toffoli_layers[layer_index]) > 0:
            raise RuntimeError(
                f"No quadruple could be placed at layer_index={layer_index}. "
                f"This would cause an infinite loop. Layer = {toffoli_layers[layer_index]}"
            )

        placed_quadruples_id = set(placed_quadruples_id)

        new_quadruples = [
            quad for i, quad in enumerate(toffoli_layers[layer_index])
            if i not in placed_quadruples_id
        ]

        print("Chosen data:", chosen_data)
        print("Chosen nodes:", chosen_nodes)
        print("Placed quadruple IDs:", placed_quadruples_id)
        print("Remaining quadruples:", new_quadruples)

        # -----------------------------
        # Optional: validate chosen nodes
        # -----------------------------
        seen_vertices = set()

        for data in chosen_data:
            vertices = set(data["reserved_vertices"])

            overlap = seen_vertices & vertices
            assert not overlap, (
                f"Two placed quadruples share physical vertices: {overlap}\n"
                f"Current quadruple: {data['logical_quadruple']}\n"
                f"Current square: {data['physical_square']}"
            )

            seen_vertices |= vertices

        print("No physical overlap among chosen square placements.")
        # -----------------------------
        # Insert unplaced quadruples into next layer
        # -----------------------------
        if new_quadruples:
            toffoli_layers.insert(layer_index + 1, new_quadruples)

        print("perm:", perm)

        layer_index += 1