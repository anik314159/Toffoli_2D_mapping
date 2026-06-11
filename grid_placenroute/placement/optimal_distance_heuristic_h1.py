import copy
import networkx as nx


# ------------------------------------------------------------
# 1. Grid helpers
# ------------------------------------------------------------

def grid_shape_from_topology(topology):
    rows = max(r for r, c in topology.nodes()) + 1
    cols = max(c for r, c in topology.nodes()) + 1
    return rows, cols


def grid_index(node, ncols):
    r, c = node
    return r * ncols + c


def index_to_grid(idx, ncols):
    return (idx // ncols, idx % ncols)


def identity_logical_placement(topology):
    rows, cols = grid_shape_from_topology(topology)
    n = rows * cols
    return {q: index_to_grid(q, cols) for q in range(n)}


# ------------------------------------------------------------
# 2. Canonical optimal square slots
# ------------------------------------------------------------

def generate_canonical_square_slots(rows, cols):
    """
    Generates floor(rows/2) * floor(cols/2) disjoint 2x2 square slots.

    Each square is:
        (top_left, top_right, bottom_right, bottom_left)
    """
    slots = []

    for r in range(0, rows - 1, 2):
        for c in range(0, cols - 1, 2):
            tl = (r, c)
            tr = (r, c + 1)
            br = (r + 1, c + 1)
            bl = (r + 1, c)
            slots.append((tl, tr, br, bl))

    return slots


def square_assignments_role_aware(square):
    """
    Logical quadruple:
        (control1, control2, target, ancilla)

    Controls are placed on diagonals.
    Target and ancilla occupy the other two corners.
    """
    tl, tr, br, bl = square

    return [
        {
            "control_positions": (tl, br),
            "target_position": tr,
            "ancilla_position": bl,
            "physical_assignment": (tl, br, tr, bl),
            "reserved_vertices": set(square),
        },
        {
            "control_positions": (tl, br),
            "target_position": bl,
            "ancilla_position": tr,
            "physical_assignment": (tl, br, bl, tr),
            "reserved_vertices": set(square),
        },
        {
            "control_positions": (tr, bl),
            "target_position": tl,
            "ancilla_position": br,
            "physical_assignment": (tr, bl, tl, br),
            "reserved_vertices": set(square),
        },
        {
            "control_positions": (tr, bl),
            "target_position": br,
            "ancilla_position": tl,
            "physical_assignment": (tr, bl, br, tl),
            "reserved_vertices": set(square),
        },
    ]


# ------------------------------------------------------------
# 3. H1 distance cost
# ------------------------------------------------------------

def h1_quad_to_assignment_cost(quad, assignment, current_placement, dist):
    """
    quad:
        (c1, c2, target, ancilla)

    Controls are symmetric, so c1/c2 may be swapped.
    Target and ancilla are fixed roles.
    """
    c1, c2, t, a = tuple(quad)
    pc1, pc2, pt, pa = assignment["physical_assignment"]

    c1_pos = current_placement[c1]
    c2_pos = current_placement[c2]
    t_pos = current_placement[t]
    a_pos = current_placement[a]

    cost_1 = (
        dist[c1_pos][pc1]
        + dist[c2_pos][pc2]
        + dist[t_pos][pt]
        + dist[a_pos][pa]
    )

    cost_2 = (
        dist[c1_pos][pc2]
        + dist[c2_pos][pc1]
        + dist[t_pos][pt]
        + dist[a_pos][pa]
    )

    if cost_1 <= cost_2:
        return cost_1, (pc1, pc2, pt, pa)
    else:
        return cost_2, (pc2, pc1, pt, pa)


# ------------------------------------------------------------
# 4. H1 solve one layer on grid
# ------------------------------------------------------------

def solve_one_layer_square_h1(layer_quadruples, topology, current_placement, verbose=False):
    """
    H1 replacement for solve_one_layer_square(...).

    Unlike the MIS version:
      - no candidate conflict graph
      - no MIS
      - packing capacity is fixed by floor(p/2) floor(q/2)
      - physical slots are canonical disjoint 2x2 squares
      - logical quadruples are assigned greedily to closest square assignments

    Returns:
        chosen_data
    """
    rows, cols = grid_shape_from_topology(topology)
    square_slots = generate_canonical_square_slots(rows, cols)

    P = len(square_slots)

    if len(layer_quadruples) > P:
        raise ValueError(
            f"This single layer has {len(layer_quadruples)} quadruples, "
            f"but grid packing capacity is only {P}. "
            f"Split the layer into batches first."
        )

    dist = dict(nx.all_pairs_shortest_path_length(topology))

    remaining_quads = list(enumerate(layer_quadruples))
    remaining_squares = list(enumerate(square_slots))

    chosen_data = []

    while remaining_quads:
        best = None

        for qidx, quad in remaining_quads:
            if len(quad) != 4:
                raise ValueError(f"Expected [c1,c2,t,a], got {quad}")

            for sidx, square in remaining_squares:
                for aidx, assignment in enumerate(square_assignments_role_aware(square)):
                    cost, physical_assignment = h1_quad_to_assignment_cost(
                        quad=quad,
                        assignment=assignment,
                        current_placement=current_placement,
                        dist=dist,
                    )

                    item = {
                        "id": f"Q{qidx}_S{sidx}_A{aidx}",
                        "cost": cost,
                        "quadruple_index": qidx,
                        "logical_quadruple": tuple(quad),
                        "physical_square": tuple(square),
                        "control_positions": tuple(physical_assignment[:2]),
                        "target_position": physical_assignment[2],
                        "ancilla_position": physical_assignment[3],
                        "physical_assignment": tuple(physical_assignment),
                        "reserved_vertices": set(square),
                        "used_vertices": set(physical_assignment),
                    }

                    if best is None or item["cost"] < best["cost"]:
                        best = item

        chosen_data.append(best)

        used_qidx = best["quadruple_index"]
        used_square = best["physical_square"]

        remaining_quads = [
            (qidx, quad)
            for qidx, quad in remaining_quads
            if qidx != used_qidx
        ]

        remaining_squares = [
            (sidx, square)
            for sidx, square in remaining_squares
            if tuple(square) != tuple(used_square)
        ]

    if verbose:
        print("Logical Toffoli quadruples in this layer:")
        for q in layer_quadruples:
            print(" ", tuple(q))

        print("\nChosen H1 placements:")
        for data in chosen_data:
            print(
                f"logical {data['logical_quadruple']} "
                f"-> controls {data['control_positions']}, "
                f"target {data['target_position']}, "
                f"ancilla {data['ancilla_position']} "
                f"inside square {data['physical_square']} "
                f"cost={data['cost']}"
            )

        print("\nPlaced Toffolis in this round:", len(chosen_data))

    return chosen_data


# ------------------------------------------------------------
# 5. Convert chosen H1 placements to active target placement
# ------------------------------------------------------------

def chosen_data_to_active_target_placement(chosen_data):
    """
    Returns:
        active_target_placement:
            logical qubit -> target physical node
    """
    active_target_placement = {}

    for placement in chosen_data:
        logical = placement["logical_quadruple"]
        physical = placement["physical_assignment"]

        for lq, pq in zip(logical, physical):
            if lq in active_target_placement and active_target_placement[lq] != pq:
                raise ValueError(
                    f"Logical qubit {lq} assigned inconsistently."
                )
            active_target_placement[lq] = pq

    return active_target_placement


# ------------------------------------------------------------
# 6. Complete the placement array
# ------------------------------------------------------------

def complete_target_placement(current_placement, active_target_placement, topology):
    """
    H1 places only active qubits.
    This completes the placement for every logical qubit.

    Inactive qubits stay fixed if possible.
    If their old physical node is taken, they are moved to remaining free nodes.
    """
    all_nodes = list(topology.nodes())
    all_logicals = list(current_placement.keys())

    new_placement = {}

    # Place active qubits first.
    for q, tgt in active_target_placement.items():
        new_placement[q] = tgt

    used_targets = set(new_placement.values())
    remaining_targets = [v for v in all_nodes if v not in used_targets]
    remaining_target_set = set(remaining_targets)

    # Place inactive qubits.
    for q in all_logicals:
        if q in new_placement:
            continue

        old_pos = current_placement[q]

        if old_pos in remaining_target_set:
            new_placement[q] = old_pos
            remaining_target_set.remove(old_pos)
        else:
            tgt = remaining_target_set.pop()
            new_placement[q] = tgt

    if len(set(new_placement.values())) != len(new_placement):
        raise ValueError("Completed placement is not a valid one-to-one placement.")

    return new_placement


def placement_dict_to_2d_array(topology, logical_to_physical):
    rows, cols = grid_shape_from_topology(topology)
    arr = [[-1 for _ in range(cols)] for _ in range(rows)]

    for logical_q, physical_node in logical_to_physical.items():
        r, c = physical_node

        if arr[r][c] != -1:
            raise ValueError(f"Physical node {physical_node} is occupied twice.")

        arr[r][c] = logical_q

    return arr


def placement_dict_to_target_permutation(logical_to_physical, topology):
    """
    Same type as your old perm:
        logical_q -> final_physical_index
    """
    rows, cols = grid_shape_from_topology(topology)

    perm = {}
    for logical_q, physical_node in logical_to_physical.items():
        perm[logical_q] = grid_index(physical_node, cols)

    return perm


def build_source_permutation(current_placement, target_placement, topology):
    """
    For Alon routing:
        source_perm[source_physical_index] = target_physical_index
    """
    rows, cols = grid_shape_from_topology(topology)
    n = rows * cols

    source_perm = [None for _ in range(n)]

    for logical_q, old_node in current_placement.items():
        new_node = target_placement[logical_q]

        old_idx = grid_index(old_node, cols)
        new_idx = grid_index(new_node, cols)

        source_perm[old_idx] = new_idx

    if any(x is None for x in source_perm):
        raise ValueError("Incomplete source permutation.")

    if sorted(source_perm) != list(range(n)):
        raise ValueError("source_perm is not a valid permutation.")

    return source_perm


# ------------------------------------------------------------
# 7. Main one-layer wrapper, matching your old style
# ------------------------------------------------------------

def place_one_layer_on_grid(
    layer_quadruples,
    topology,
    current_placement=None,
    verbose=True,
):
    """
    H1 version of place_one_layer_on_grid(...).

    Returns:
        chosen_data,
        placement_array,
        target_perm,
        source_perm,
        new_placement

    target_perm:
        logical_q -> final physical index

    source_perm:
        source physical index -> target physical index
        This is what the Alon router should use.
    """
    if current_placement is None:
        current_placement = identity_logical_placement(topology)

    chosen_data = solve_one_layer_square_h1(
        layer_quadruples=layer_quadruples,
        topology=topology,
        current_placement=current_placement,
        verbose=verbose,
    )

    active_target_placement = chosen_data_to_active_target_placement(chosen_data)

    new_placement = complete_target_placement(
        current_placement=current_placement,
        active_target_placement=active_target_placement,
        topology=topology,
    )

    arr = placement_dict_to_2d_array(topology, new_placement)

    target_perm = placement_dict_to_target_permutation(
        logical_to_physical=new_placement,
        topology=topology,
    )

    source_perm = build_source_permutation(
        current_placement=current_placement,
        target_placement=new_placement,
        topology=topology,
    )

    if verbose:
        print("\n2D logical placement array:")
        for row in arr:
            print(row)

        print("\nTarget permutation, logical -> final physical:")
        for q in sorted(target_perm):
            print(f"{q} -> {target_perm[q]}")

        print("\nSource permutation for Alon, source physical -> target physical:")
        print(source_perm)
        # H, chosen_nodes, chosen_data, arr, perm

    return chosen_data, arr, target_perm, source_perm, new_placement

if __name__ == "__main__":
    original_layers = [[[0, 1, 30, 45], [2, 3, 31, 46], [4, 5, 32, 47], [6, 7, 33, 48], [8, 9, 34, 49], [10, 11, 35, 50], [12, 13, 36, 51], [14, 15, 37, 52], [16, 17, 38, 53], [18, 19, 39, 54], [20, 21, 40, 55], [22, 23, 41, 56], [24, 25, 42, 57], [26, 27, 43, 58], [28, 29, 44, 59]], [[30, 31, 45, 52], [32, 33, 46, 53], [34, 35, 47, 54], [36, 37, 48, 55], [38, 39, 49, 56], [40, 41, 50, 57], [42, 43, 51, 58]], [[44, 45, 52, 56], [46, 47, 53, 57], [48, 49, 54, 58], [50, 51, 55, 59]], [[52, 53, 56, 58], [54, 55, 57, 59]], [[56, 57, 58, 59]]]

    toffoli_layers = copy.deepcopy(original_layers)

    topology = nx.grid_2d_graph(15,4)
    rows, cols = grid_shape_from_topology(topology)
    P = (rows // 2) * (cols // 2)

    current_placement = identity_logical_placement(topology)

    layer_index = 0

    while layer_index < len(toffoli_layers):
        print("\n==============================")
        print("Layer index:", layer_index)
        print("Current layer:", toffoli_layers[layer_index])

        current_layer = toffoli_layers[layer_index]

        # If the layer is larger than the optimal square packing capacity,
        # place only the first P gates and push the rest to the next layer.
        batch = current_layer[:P]
        remaining = current_layer[P:]

        chosen_data, arr, target_perm, source_perm, new_placement = place_one_layer_on_grid(
            layer_quadruples=batch,
            topology=topology,
            current_placement=current_placement,
            verbose=False,
        )

        # Validate arr
        flat_arr = []
        for row in arr:
            flat_arr += row

        N = topology.number_of_nodes()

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

        print("Chosen data:", chosen_data)
        print("target_perm logical -> physical:", target_perm)
        print("source_perm for Alon:", source_perm)

        # Here you would call Alon routing using source_perm.
        #
        # swap_layers = alon_route_from_perm(source_perm, rows, cols)
        #
        # Since Alon realizes this permutation, update the current placement:
        current_placement = new_placement

        # If there were leftover gates, insert them into the next layer.
        if remaining:
            toffoli_layers.insert(layer_index + 1, remaining)

        layer_index += 1