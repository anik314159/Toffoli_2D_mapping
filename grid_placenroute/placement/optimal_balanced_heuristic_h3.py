"""
Grid square placement heuristic for 4-tuple Toffoli gadgets.

Logical quadruple format:
    [control1, control2, target, ancilla]

Return format of place_one_layer_on_grid_*:
    chosen_data, arr, target_perm, source_perm, new_placement

where:
    chosen_data  : list of chosen placement dictionaries
    arr          : 2D array arr[row][col] = logical qubit
    target_perm  : dict logical_q -> target physical flat index
    source_perm  : list where source_perm[source_flat] = target_flat
    new_placement: dict logical_q -> physical node (row, col)

This file does not use MIS.
It assumes canonical optimal square packing:
    P = floor(rows/2) * floor(cols/2)
"""

from typing import Dict, List, Tuple, Any, Optional
import networkx as nx


GridNode = Tuple[int, int]
Quadruple = List[int]
Placement = Dict[int, GridNode]


# ------------------------------------------------------------
# 1. Grid helpers
# ------------------------------------------------------------

def grid_shape_from_topology(topology: nx.Graph) -> Tuple[int, int]:
    rows = max(r for r, c in topology.nodes()) + 1
    cols = max(c for r, c in topology.nodes()) + 1
    return rows, cols


def grid_index(node: GridNode, ncols: int) -> int:
    r, c = node
    return r * ncols + c


def index_to_grid(idx: int, ncols: int) -> GridNode:
    return (idx // ncols, idx % ncols)


def identity_logical_placement(topology: nx.Graph) -> Placement:
    rows, cols = grid_shape_from_topology(topology)
    n = rows * cols
    return {q: index_to_grid(q, cols) for q in range(n)}


def optimal_square_packing_number(rows: int, cols: int) -> int:
    return (rows // 2) * (cols // 2)


# ------------------------------------------------------------
# 2. Canonical optimal square slots
# ------------------------------------------------------------

def generate_canonical_square_slots(rows: int, cols: int) -> List[Tuple[GridNode, GridNode, GridNode, GridNode]]:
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

    Constraint:
        controls are diagonally opposite.
        target and ancilla occupy the other two corners.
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
# 3. Shared cost helpers
# ------------------------------------------------------------

def _quad_distances_for_assignment(quad, assignment, current_placement, dist):
    """
    Returns two possible distance lists because the two controls are symmetric.

    quad:
        (c1, c2, target, ancilla)

    assignment["physical_assignment"]:
        (pc1, pc2, pt, pa)
    """
    c1, c2, t, a = tuple(quad)
    pc1, pc2, pt, pa = assignment["physical_assignment"]

    c1_pos = current_placement[c1]
    c2_pos = current_placement[c2]
    t_pos = current_placement[t]
    a_pos = current_placement[a]

    distances_order_1 = [
        dist[c1_pos][pc1],
        dist[c2_pos][pc2],
        dist[t_pos][pt],
        dist[a_pos][pa],
    ]

    physical_order_1 = (pc1, pc2, pt, pa)

    distances_order_2 = [
        dist[c1_pos][pc2],
        dist[c2_pos][pc1],
        dist[t_pos][pt],
        dist[a_pos][pa],
    ]

    physical_order_2 = (pc2, pc1, pt, pa)

    return distances_order_1, physical_order_1, distances_order_2, physical_order_2


# ------------------------------------------------------------
# 4. Placement completion and permutation helpers
# ------------------------------------------------------------

def chosen_data_to_active_target_placement(chosen_data):
    active_target_placement = {}

    for placement in chosen_data:
        logical = placement["logical_quadruple"]
        physical = placement["physical_assignment"]

        for lq, pq in zip(logical, physical):
            if lq in active_target_placement and active_target_placement[lq] != pq:
                raise ValueError(
                    f"Logical qubit {lq} assigned inconsistently: "
                    f"{active_target_placement[lq]} vs {pq}"
                )
            active_target_placement[lq] = pq

    return active_target_placement


def complete_target_placement(
    current_placement: Placement,
    active_target_placement: Placement,
    topology: nx.Graph,
) -> Placement:
    """
    H2/H3 places only active qubits.
    This completes the placement for every logical qubit.

    Inactive qubits stay fixed when possible.
    If their old physical node is taken, they are moved to remaining free nodes.
    """
    all_nodes = list(topology.nodes())
    all_logicals = list(current_placement.keys())

    new_placement = {}

    # Place active qubits first.
    for q, tgt in active_target_placement.items():
        new_placement[q] = tgt

    used_targets = set(new_placement.values())
    remaining_target_set = set(v for v in all_nodes if v not in used_targets)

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
        raise ValueError("Completed placement is not one-to-one.")

    return new_placement


def placement_dict_to_2d_array(topology: nx.Graph, logical_to_physical: Placement) -> List[List[int]]:
    rows, cols = grid_shape_from_topology(topology)
    arr = [[-1 for _ in range(cols)] for _ in range(rows)]

    for logical_q, physical_node in logical_to_physical.items():
        r, c = physical_node

        if arr[r][c] != -1:
            raise ValueError(f"Physical node {physical_node} is occupied twice.")

        arr[r][c] = logical_q

    return arr


def placement_dict_to_target_permutation(
    logical_to_physical: Placement,
    topology: nx.Graph,
) -> Dict[int, int]:
    """
    Returns:
        target_perm[logical_q] = target physical flat index
    """
    _rows, cols = grid_shape_from_topology(topology)

    return {
        logical_q: grid_index(physical_node, cols)
        for logical_q, physical_node in logical_to_physical.items()
    }


def build_source_permutation(
    current_placement: Placement,
    target_placement: Placement,
    topology: nx.Graph,
) -> List[int]:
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
# 5. H3 cost: total-distance + minimax-distance
# ------------------------------------------------------------

def h3_quad_to_assignment_cost(
    quad,
    assignment,
    current_placement,
    dist,
    alpha: float = 1.0,
    beta: float = 2.0,
):
    """
    H3 objective:
        combine total movement and worst movement.

    For a candidate assignment phi:
        C_H3(phi) = alpha * sum_q d(current(q), phi(q))
                  + beta  * max_q d(current(q), phi(q))

    Controls are symmetric, so the cheaper control orientation is selected.
    """
    d1, physical1, d2, physical2 = _quad_distances_for_assignment(
        quad=quad,
        assignment=assignment,
        current_placement=current_placement,
        dist=dist,
    )

    cost1 = alpha * sum(d1) + beta * max(d1)
    cost2 = alpha * sum(d2) + beta * max(d2)

    if cost1 <= cost2:
        return cost1, physical1
    return cost2, physical2


def solve_one_layer_square_h3(
    layer_quadruples,
    topology: nx.Graph,
    current_placement: Optional[Placement] = None,
    alpha: float = 1.0,
    beta: float = 2.0,
    verbose: bool = False,
):
    """
    Places one topology-feasible layer/batch using H3.

    H3 is not a packing heuristic. It assumes the canonical optimal square
    packing and chooses placements by a balanced movement objective.
    """
    if current_placement is None:
        current_placement = identity_logical_placement(topology)

    rows, cols = grid_shape_from_topology(topology)
    square_slots = generate_canonical_square_slots(rows, cols)
    P = len(square_slots)

    if len(layer_quadruples) > P:
        raise ValueError(
            f"This layer has {len(layer_quadruples)} quadruples, "
            f"but grid square capacity is {P}. Split the layer first."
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
                    cost, physical_assignment = h3_quad_to_assignment_cost(
                        quad=quad,
                        assignment=assignment,
                        current_placement=current_placement,
                        dist=dist,
                        alpha=alpha,
                        beta=beta,
                    )

                    item = {
                        "id": f"Q{qidx}_S{sidx}_A{aidx}",
                        "heuristic": "H3_total_plus_minimax_distance",
                        "alpha": alpha,
                        "beta": beta,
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

        if best is None:
            raise RuntimeError("H3 failed to find a placement candidate.")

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
        print("\nChosen H3 placements:")
        for data in chosen_data:
            print(
                f"logical {data['logical_quadruple']} "
                f"-> physical {data['physical_assignment']} "
                f"inside square {data['physical_square']} "
                f"balanced-cost={data['cost']}"
            )

    return chosen_data


def place_one_layer_on_grid_h3(
    layer_quadruples,
    topology: nx.Graph,
    current_placement: Optional[Placement] = None,
    alpha: float = 1.0,
    beta: float = 2.0,
    verbose: bool = True,
):
    """
    Main H3 one-layer wrapper.

    Returns:
        chosen_data, arr, target_perm, source_perm, new_placement
    """
    if current_placement is None:
        current_placement = identity_logical_placement(topology)

    chosen_data = solve_one_layer_square_h3(
        layer_quadruples=layer_quadruples,
        topology=topology,
        current_placement=current_placement,
        alpha=alpha,
        beta=beta,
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
        print("\nsource_perm for Alon:")
        print(source_perm)

    return chosen_data, arr, target_perm, source_perm, new_placement


# Alias, so a driver can import this as place_one_layer_on_grid
place_one_layer_on_grid = place_one_layer_on_grid_h3