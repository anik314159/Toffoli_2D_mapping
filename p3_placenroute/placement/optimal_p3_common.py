"""
Common helpers for P3 placement heuristics.

Logical P3 motif format:
    [q_left, q_middle, q_right]

Physical P3 slot:
    (u, v, w), where u--v--w is a length-2 path.

The middle logical qubit is assigned to the middle physical vertex.
The two endpoints are symmetric and may be swapped.
"""

from typing import Dict, List, Tuple, Optional
import networkx as nx

GridNode = Tuple[int, int]
Placement = Dict[int, GridNode]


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


def generate_horizontal_p3_slots(rows: int, cols: int):
    """Disjoint horizontal slots: (r,c)--(r,c+1)--(r,c+2)."""
    slots = []
    for r in range(rows):
        for c in range(0, cols - 2, 3):
            slots.append(((r, c), (r, c + 1), (r, c + 2)))
    return slots


def generate_vertical_p3_slots(rows: int, cols: int):
    """Disjoint vertical slots: (r,c)--(r+1,c)--(r+2,c)."""
    slots = []
    for c in range(cols):
        for r in range(0, rows - 2, 3):
            slots.append(((r, c), (r + 1, c), (r + 2, c)))
    return slots


def generate_canonical_p3_slots(rows: int, cols: int, orientation: str = "best"):
    """
    orientation:
        horizontal: use horizontal disjoint P3 slots
        vertical: use vertical disjoint P3 slots
        best: choose whichever orientation gives more slots
    """
    horizontal = generate_horizontal_p3_slots(rows, cols)
    vertical = generate_vertical_p3_slots(rows, cols)

    if orientation == "horizontal":
        return horizontal
    if orientation == "vertical":
        return vertical
    if orientation == "best":
        return horizontal if len(horizontal) >= len(vertical) else vertical

    raise ValueError("orientation must be 'horizontal', 'vertical', or 'best'")


def p3_assignments_role_aware(slot):
    """
    Logical triple: (endpoint_1, middle, endpoint_2)
    Physical slot: u--v--w

    Middle is fixed at v; endpoints are symmetric.
    """
    u, v, w = slot
    return [
        {"physical_assignment": (u, v, w), "reserved_vertices": set(slot)},
        {"physical_assignment": (w, v, u), "reserved_vertices": set(slot)},
    ]


def triple_distances_for_assignment(triple, assignment, current_placement, dist):
    q1, q2, q3 = tuple(triple)
    p1, p2, p3 = assignment["physical_assignment"]
    distances = [
        dist[current_placement[q1]][p1],
        dist[current_placement[q2]][p2],
        dist[current_placement[q3]][p3],
    ]
    return distances, (p1, p2, p3)


def chosen_data_to_active_target_placement(chosen_data):
    active_target_placement = {}
    for placement in chosen_data:
        logical = placement["logical_triple"]
        physical = placement["physical_assignment"]
        for lq, pq in zip(logical, physical):
            if lq in active_target_placement and active_target_placement[lq] != pq:
                raise ValueError(f"Logical qubit {lq} assigned inconsistently")
            active_target_placement[lq] = pq
    return active_target_placement


def complete_target_placement(current_placement: Placement, active_target_placement: Placement, topology: nx.Graph) -> Placement:
    all_nodes = list(topology.nodes())
    all_logicals = list(current_placement.keys())
    new_placement = {}

    for q, tgt in active_target_placement.items():
        new_placement[q] = tgt

    used_targets = set(new_placement.values())
    remaining_target_set = set(v for v in all_nodes if v not in used_targets)

    for q in all_logicals:
        if q in new_placement:
            continue
        old_pos = current_placement[q]
        if old_pos in remaining_target_set:
            new_placement[q] = old_pos
            remaining_target_set.remove(old_pos)
        else:
            if not remaining_target_set:
                raise ValueError("No remaining free target nodes")
            new_placement[q] = remaining_target_set.pop()

    if len(set(new_placement.values())) != len(new_placement):
        raise ValueError("Completed placement is not one-to-one")
    return new_placement


def placement_dict_to_2d_array(topology: nx.Graph, logical_to_physical: Placement):
    rows, cols = grid_shape_from_topology(topology)
    arr = [[-1 for _ in range(cols)] for _ in range(rows)]
    for logical_q, physical_node in logical_to_physical.items():
        r, c = physical_node
        if arr[r][c] != -1:
            raise ValueError(f"Physical node {physical_node} is occupied twice")
        arr[r][c] = logical_q
    return arr


def placement_dict_to_target_permutation(logical_to_physical: Placement, topology: nx.Graph):
    _, cols = grid_shape_from_topology(topology)
    return {logical_q: grid_index(physical_node, cols) for logical_q, physical_node in logical_to_physical.items()}


def build_source_permutation(current_placement: Placement, target_placement: Placement, topology: nx.Graph):
    rows, cols = grid_shape_from_topology(topology)
    n = rows * cols
    source_perm = [None for _ in range(n)]
    for logical_q, old_node in current_placement.items():
        new_node = target_placement[logical_q]
        old_idx = grid_index(old_node, cols)
        new_idx = grid_index(new_node, cols)
        source_perm[old_idx] = new_idx
    if any(x is None for x in source_perm):
        raise ValueError("Incomplete source permutation")
    if sorted(source_perm) != list(range(n)):
        raise ValueError("source_perm is not a valid permutation")
    return source_perm


def solve_one_layer_p3_generic(layer_triples, topology: nx.Graph, current_placement: Optional[Placement], orientation: str, cost_function, heuristic_name: str, verbose: bool = False):
    if current_placement is None:
        current_placement = identity_logical_placement(topology)

    rows, cols = grid_shape_from_topology(topology)
    p3_slots = generate_canonical_p3_slots(rows, cols, orientation=orientation)
    P = len(p3_slots)

    if len(layer_triples) > P:
        raise ValueError(
            f"This layer has {len(layer_triples)} P3 triples, but constructive P3 capacity is {P}. Split the layer first."
        )

    dist = dict(nx.all_pairs_shortest_path_length(topology))
    remaining_triples = list(enumerate(layer_triples))
    remaining_slots = list(enumerate(p3_slots))
    chosen_data = []

    while remaining_triples:
        best = None
        for tidx, triple in remaining_triples:
            if len(triple) != 3:
                raise ValueError(f"Expected [q1,q2,q3], got {triple}")
            for sidx, slot in remaining_slots:
                for aidx, assignment in enumerate(p3_assignments_role_aware(slot)):
                    distances, physical_assignment = triple_distances_for_assignment(triple, assignment, current_placement, dist)
                    cost = cost_function(distances)
                    item = {
                        "id": f"T{tidx}_S{sidx}_A{aidx}",
                        "heuristic": heuristic_name,
                        "cost": cost,
                        "triple_index": tidx,
                        "logical_triple": tuple(triple),
                        "physical_p3": tuple(slot),
                        "physical_assignment": tuple(physical_assignment),
                        "reserved_vertices": set(slot),
                        "used_vertices": set(physical_assignment),
                    }
                    if best is None or item["cost"] < best["cost"]:
                        best = item

        if best is None:
            raise RuntimeError(f"{heuristic_name} failed to find a P3 placement candidate")

        chosen_data.append(best)
        used_tidx = best["triple_index"]
        used_slot = best["physical_p3"]
        remaining_triples = [(tidx, triple) for tidx, triple in remaining_triples if tidx != used_tidx]
        remaining_slots = [(sidx, slot) for sidx, slot in remaining_slots if tuple(slot) != tuple(used_slot)]

    if verbose:
        print(f"\nChosen {heuristic_name} placements:")
        for data in chosen_data:
            print(
                f"logical {data['logical_triple']} -> physical {data['physical_assignment']} "
                f"inside P3 {data['physical_p3']} cost={data['cost']}"
            )
    return chosen_data


def finish_p3_placement(chosen_data, topology, current_placement):
    active_target_placement = chosen_data_to_active_target_placement(chosen_data)
    new_placement = complete_target_placement(current_placement, active_target_placement, topology)
    arr = placement_dict_to_2d_array(topology, new_placement)
    target_perm = placement_dict_to_target_permutation(new_placement, topology)
    source_perm = build_source_permutation(current_placement, new_placement, topology)
    return chosen_data, arr, target_perm, source_perm, new_placement