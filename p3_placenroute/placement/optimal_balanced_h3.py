"""
P3 placement heuristic using Hamiltonian-path/snake P3 slots.

This module keeps the same driver interface as your existing square H1/H2/H3 code.

Expected driver call:

    result = place_one_layer_on_grid(
        batch,
        topology,
        current_placement=current_placement,
        verbose=False,
    )

Return signature:

    chosen_data, arr, target_perm, source_perm, new_placement

Compatibility:
    - chosen_data[i]["quadruple_index"] is included, even though the logical object is a P3 triple.
    - chosen_data[i]["logical_quadruple"] is included as an alias for the triple.
    - chosen_data[i]["logical_triple"] is also included.
    - source_perm[source_physical_index] = target_physical_index.
    - new_placement is logical qubit -> physical node (row, col).

Logical P3 motif format:
    [q_left, q_middle, q_right]

Physical P3 slots:
    Consecutive triples along a snake Hamiltonian path of the rectangular grid.

If the grid has |V| = rows * cols vertices, then the snake path gives:
    floor(|V| / 3)
vertex-disjoint P3 motifs.

This is optimal for P3 packing whenever the topology admits a Hamiltonian path,
because every P3 uses 3 vertices and therefore no packing can exceed floor(|V|/3).

No MIS is used here.
"""

from typing import Dict, Tuple, Optional
import networkx as nx


GridNode = Tuple[int, int]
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


# Optional alias if your driver uses this name.
def identity_node_placement(rows: int, cols: int) -> Placement:
    return {q: index_to_grid(q, cols) for q in range(rows * cols)}


# ------------------------------------------------------------
# 2. Snake Hamiltonian path and P3 slots
# ------------------------------------------------------------

def snake_hamiltonian_path(rows: int, cols: int):
    """
    Row-wise snake Hamiltonian path for a rectangular grid.

    Example for rows=3, cols=4:

        (0,0), (0,1), (0,2), (0,3),
        (1,3), (1,2), (1,1), (1,0),
        (2,0), (2,1), (2,2), (2,3)

    Consecutive vertices are adjacent in the grid.
    """
    path = []

    for r in range(rows):
        if r % 2 == 0:
            for c in range(cols):
                path.append((r, c))
        else:
            for c in range(cols - 1, -1, -1):
                path.append((r, c))

    return path


def validate_path_is_hamiltonian_p3_path(topology: nx.Graph, path):
    """
    Basic safety check:
      1. path uses every topology node exactly once
      2. consecutive path vertices are adjacent
    """
    if len(path) != topology.number_of_nodes():
        raise ValueError("Snake path does not contain all topology nodes.")

    if len(set(path)) != len(path):
        raise ValueError("Snake path repeats vertices.")

    if set(path) != set(topology.nodes()):
        raise ValueError("Snake path node set does not match topology nodes.")

    for u, v in zip(path, path[1:]):
        if not topology.has_edge(u, v):
            raise ValueError(f"Consecutive snake path nodes are not adjacent: {u}, {v}")


def generate_hamiltonian_p3_slots(rows: int, cols: int, topology: nx.Graph):
    """
    Generate optimal disjoint P3 slots by partitioning the snake Hamiltonian path
    into consecutive triples.

    Count:
        floor(rows * cols / 3)

    Each slot is:
        (path[3k], path[3k+1], path[3k+2])
    """
    path = snake_hamiltonian_path(rows, cols)
    validate_path_is_hamiltonian_p3_path(topology, path)

    slots = []

    for i in range(0, len(path) - 2, 3):
        slots.append((path[i], path[i + 1], path[i + 2]))

    return slots


def p3_assignments_role_aware(slot):
    """
    Logical triple:
        (endpoint_1, middle, endpoint_2)

    Physical P3:
        u -- v -- w

    The middle is fixed at v.
    Endpoints are symmetric, so both orientations are allowed.
    """
    u, v, w = slot

    return [
        {
            "physical_assignment": (u, v, w),
            "reserved_vertices": set(slot),
        },
        {
            "physical_assignment": (w, v, u),
            "reserved_vertices": set(slot),
        },
    ]


# ------------------------------------------------------------
# 3. Cost helper
# ------------------------------------------------------------

def _distances_for_p3_assignment(triple, assignment, current_placement, dist):
    q1, q2, q3 = tuple(triple)
    p1, p2, p3 = assignment["physical_assignment"]

    distances = [
        dist[current_placement[q1]][p1],
        dist[current_placement[q2]][p2],
        dist[current_placement[q3]][p3],
    ]

    return distances, (p1, p2, p3)


# ------------------------------------------------------------
# 4. Placement completion/permutation helpers
# ------------------------------------------------------------

def chosen_data_to_active_target_placement(chosen_data):
    active_target_placement = {}

    for placement in chosen_data:
        logical = placement["logical_triple"]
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
    all_nodes = list(topology.nodes())
    all_logicals = list(current_placement.keys())

    new_placement = {}

    # Active qubits first.
    for q, tgt in active_target_placement.items():
        new_placement[q] = tgt

    used_targets = set(new_placement.values())
    remaining_target_set = set(v for v in all_nodes if v not in used_targets)

    # Inactive qubits stay fixed when possible.
    for q in all_logicals:
        if q in new_placement:
            continue

        old_pos = current_placement[q]

        if old_pos in remaining_target_set:
            new_placement[q] = old_pos
            remaining_target_set.remove(old_pos)
        else:
            if not remaining_target_set:
                raise ValueError("No remaining free target nodes.")
            new_placement[q] = remaining_target_set.pop()

    if len(set(new_placement.values())) != len(new_placement):
        raise ValueError("Completed placement is not one-to-one.")

    return new_placement


def placement_dict_to_2d_array(topology: nx.Graph, logical_to_physical: Placement):
    rows, cols = grid_shape_from_topology(topology)
    arr = [[-1 for _ in range(cols)] for _ in range(rows)]

    for logical_q, physical_node in logical_to_physical.items():
        r, c = physical_node

        if arr[r][c] != -1:
            raise ValueError(f"Physical node {physical_node} is occupied twice.")

        arr[r][c] = logical_q

    return arr


def placement_dict_to_target_permutation(logical_to_physical: Placement, topology: nx.Graph):
    _rows, cols = grid_shape_from_topology(topology)

    return {
        logical_q: grid_index(physical_node, cols)
        for logical_q, physical_node in logical_to_physical.items()
    }


def build_source_permutation(
    current_placement: Placement,
    target_placement: Placement,
    topology: nx.Graph,
):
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


def _make_chosen_item(
    *,
    triple_index,
    slot_index,
    assignment_index,
    triple,
    slot,
    physical_assignment,
    cost,
    heuristic_name,
):
    """
    Keeps the same keys expected by your existing driver.

    The driver expects data["quadruple_index"], so we provide it.
    For P3 this is really the triple index.
    """
    return {
        "id": f"T{triple_index}_S{slot_index}_A{assignment_index}",
        "heuristic": heuristic_name,
        "cost": cost,

        # Compatibility with existing square-gadget driver.
        "quadruple_index": triple_index,
        "logical_quadruple": tuple(triple),

        # P3-specific names.
        "triple_index": triple_index,
        "logical_triple": tuple(triple),
        "physical_p3": tuple(slot),

        # Generic physical placement fields.
        "physical_assignment": tuple(physical_assignment),
        "reserved_vertices": set(slot),
        "used_vertices": set(physical_assignment),
    }


def _solve_one_layer_p3_generic(
    *,
    layer_triples,
    topology: nx.Graph,
    current_placement: Optional[Placement],
    cost_function,
    heuristic_name: str,
    verbose: bool = False,
):
    if current_placement is None:
        current_placement = identity_logical_placement(topology)

    rows, cols = grid_shape_from_topology(topology)
    p3_slots = generate_hamiltonian_p3_slots(rows, cols, topology)

    if len(layer_triples) > len(p3_slots):
        raise ValueError(
            f"This layer has {len(layer_triples)} P3 triples, "
            f"but Hamiltonian-path P3 capacity is {len(p3_slots)} = floor(|V|/3). "
            "Split the layer before calling place_one_layer_on_grid."
        )

    dist = dict(nx.all_pairs_shortest_path_length(topology))

    remaining_triples = list(enumerate(layer_triples))
    remaining_slots = list(enumerate(p3_slots))
    chosen_data = []

    while remaining_triples:
        best = None

        for tidx, triple in remaining_triples:
            if len(triple) != 3:
                raise ValueError(
                    f"P3 placement expects triples [q_left,q_middle,q_right], got {triple}"
                )

            for sidx, slot in remaining_slots:
                for aidx, assignment in enumerate(p3_assignments_role_aware(slot)):
                    cost, physical_assignment = cost_function(
                        triple=triple,
                        assignment=assignment,
                        current_placement=current_placement,
                        dist=dist,
                    )

                    item = _make_chosen_item(
                        triple_index=tidx,
                        slot_index=sidx,
                        assignment_index=aidx,
                        triple=triple,
                        slot=slot,
                        physical_assignment=physical_assignment,
                        cost=cost,
                        heuristic_name=heuristic_name,
                    )

                    if best is None or item["cost"] < best["cost"]:
                        best = item

        if best is None:
            raise RuntimeError(f"{heuristic_name} failed to find a P3 placement candidate.")

        chosen_data.append(best)

        used_tidx = best["triple_index"]
        used_slot = best["physical_p3"]

        remaining_triples = [
            (tidx, triple)
            for tidx, triple in remaining_triples
            if tidx != used_tidx
        ]

        remaining_slots = [
            (sidx, slot)
            for sidx, slot in remaining_slots
            if tuple(slot) != tuple(used_slot)
        ]

    if verbose:
        print(f"\nChosen {heuristic_name} placements:")
        for data in chosen_data:
            print(
                f"logical {data['logical_triple']} "
                f"-> physical {data['physical_assignment']} "
                f"inside P3 {data['physical_p3']} "
                f"cost={data['cost']}"
            )

    return chosen_data


def _place_one_layer_on_grid_generic(
    *,
    layer_triples,
    topology: nx.Graph,
    current_placement: Optional[Placement],
    cost_function,
    heuristic_name: str,
    verbose: bool = True,
):
    if current_placement is None:
        current_placement = identity_logical_placement(topology)

    chosen_data = _solve_one_layer_p3_generic(
        layer_triples=layer_triples,
        topology=topology,
        current_placement=current_placement,
        cost_function=cost_function,
        heuristic_name=heuristic_name,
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

    # EXACT required return pattern:
    return chosen_data, arr, target_perm, source_perm, new_placement


ALPHA = 1.0
BETA = 2.0


def _h3_cost(triple, assignment, current_placement, dist):
    distances, physical = _distances_for_p3_assignment(
        triple=triple,
        assignment=assignment,
        current_placement=current_placement,
        dist=dist,
    )

    cost = ALPHA * sum(distances) + BETA * max(distances)
    return cost, physical


def place_one_layer_on_grid(
    layer_triples,
    topology: nx.Graph,
    current_placement: Optional[Placement] = None,
    verbose: bool = True,
):
    return _place_one_layer_on_grid_generic(
        layer_triples=layer_triples,
        topology=topology,
        current_placement=current_placement,
        cost_function=_h3_cost,
        heuristic_name="P3_H3_total_plus_minimax_distance_snake",
        verbose=verbose,
    )


place_one_layer_on_grid_p3_h3 = place_one_layer_on_grid