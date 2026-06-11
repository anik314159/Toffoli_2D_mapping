import networkx as nx
from typing import Dict, List, Tuple, Set


LogicalTriple = Tuple[int, int, int]   # (c1, t, c2)
PhysicalP3 = Tuple[Tuple[int, int], Tuple[int, int], Tuple[int, int]]


def hamiltonian_path_grid_xy(topology: nx.Graph):
    """
    Snake Hamiltonian path for a rectangular grid whose nodes are (x, y).
    Assumes topology is nx.grid_2d_graph(width, height).
    """
    max_x = max(x for x, y in topology.nodes())
    max_y = max(y for x, y in topology.nodes())

    path = []
    for y in range(max_y + 1):
        xs = range(max_x + 1) if y % 2 == 0 else range(max_x, -1, -1)
        for x in xs:
            path.append((x, y))
    return path


def p3_slots_from_hamiltonian_path(topology: nx.Graph) -> List[PhysicalP3]:
    """
    Construct fixed disjoint P3 slots by chopping a Hamiltonian path
    into consecutive 3-vertex blocks.
    """
    path = hamiltonian_path_grid_xy(topology)
    slots: List[PhysicalP3] = []

    for i in range(0, len(path) - 2, 3):
        u, v, w = path[i], path[i + 1], path[i + 2]
        if topology.has_edge(u, v) and topology.has_edge(v, w):
            slots.append((u, v, w))
        else:
            raise ValueError(f"Path block {(u, v, w)} is not a valid P3.")
    return slots


def all_pairs_dist(topology: nx.Graph):
    return dict(nx.all_pairs_shortest_path_length(topology))


def triple_to_p3_cost(
    triple: LogicalTriple,
    p3: PhysicalP3,
    current_placement: Dict[int, Tuple[int, int]],
    dists: Dict[Tuple[int, int], Dict[Tuple[int, int], int]],
):
    """
    Cost of assigning logical triple (c1, t, c2) to physical P3 (e1, center, e2).

    Target must go to the center.
    Controls can occupy the two endpoints in either orientation.

    Returns:
        (best_cost, best_physical_assignment)
    where best_physical_assignment preserves logical order:
        (p_c1, p_t, p_c2)
    """
    c1, t, c2 = triple
    e1, center, e2 = p3

    curr_c1 = current_placement[c1]
    curr_t = current_placement[t]
    curr_c2 = current_placement[c2]

    cost1 = dists[curr_c1][e1] + dists[curr_t][center] + dists[curr_c2][e2]
    cost2 = dists[curr_c1][e2] + dists[curr_t][center] + dists[curr_c2][e1]

    if cost1 <= cost2:
        return cost1, (e1, center, e2)
    return cost2, (e2, center, e1)


def triple_hardness(
    triple: LogicalTriple,
    current_placement: Dict[int, Tuple[int, int]],
    dists: Dict[Tuple[int, int], Dict[Tuple[int, int], int]],
) -> int:
    """
    Routing hardness score for a logical triple.

    Larger means harder to route, so it should be placed earlier.
    """
    c1, t, c2 = triple
    p1 = current_placement[c1]
    pt = current_placement[t]
    p2 = current_placement[c2]

    return dists[p1][pt] + dists[p2][pt] + dists[p1][p2]


def assign_triples_to_p3_slots_greedy(
    layer_triples: List[LogicalTriple],
    p3_slots: List[PhysicalP3],
    current_placement: Dict[int, Tuple[int, int]],
    topology: nx.Graph,
):
    """
    Routing-aware greedy assignment.

    Strategy:
      1. Compute a hardness score for each logical triple.
      2. Sort triples in descending hardness.
      3. For each triple in that order, assign it to the cheapest still-free P3 slot.

    Returns:
      chosen_data, packed_count
    """
    dists = all_pairs_dist(topology)
    triples = [tuple(x) for x in layer_triples]
    free_slots = list(p3_slots)

    indexed_triples = list(enumerate(triples))
    indexed_triples.sort(
        key=lambda item: (
            -triple_hardness(item[1], current_placement, dists),
            item[0],
        )
    )

    chosen_data = []

    for original_idx, triple in indexed_triples:
        if not free_slots:
            break

        best_slot_idx = None
        best_cost = None
        best_assignment = None

        for j, slot in enumerate(free_slots):
            cost, phys_assignment = triple_to_p3_cost(
                triple, slot, current_placement, dists
            )

            if best_cost is None or cost < best_cost:
                best_cost = cost
                best_slot_idx = j
                best_assignment = phys_assignment

        chosen_slot = free_slots.pop(best_slot_idx)
        chosen_data.append({
            "triple_index": original_idx,
            "logical_triple": triple,
            "physical_p3": chosen_slot,
            "physical_assignment": best_assignment,
            "control_positions": (best_assignment[0], best_assignment[2]),
            "target_position": best_assignment[1],
            "reserved_vertices": set(chosen_slot),
            "used_vertices": set(best_assignment),
            "routing_cost": best_cost,
            "hardness": triple_hardness(triple, current_placement, dists),
        })

    return chosen_data, len(chosen_data)


def placements_to_flat_array_p3(
    grid_graph: nx.Graph,
    chosen_placements: List[dict],
    current_placement_flat: List[int],
):
    """
    Build final_flat[pos] = logical qubit at physical flat position pos.

    Uses flattening:
        flat = x + y * width
    for node coordinates (x, y).
    """
    max_x = max(x for x, y in grid_graph.nodes())
    max_y = max(y for x, y in grid_graph.nodes())
    width = max_x + 1
    height = max_y + 1
    n = width * height

    final_flat = [-1] * n
    placed_logicals = set()

    def xy_to_flat_local(x, y):
        return x + y * width

    for placement in chosen_placements:
        logical = placement["logical_triple"]
        physical = placement["physical_assignment"]

        for lq, pq in zip(logical, physical):
            x, y = pq
            flat = xy_to_flat_local(x, y)
            if final_flat[flat] != -1 and final_flat[flat] != lq:
                raise ValueError(f"Conflict at physical node {pq}")
            final_flat[flat] = lq
            placed_logicals.add(lq)

    # Routing-aware leftover completion:
    # keep unassigned qubits as close as possible to their current physical locations.
    empty_positions = [pos for pos in range(n) if final_flat[pos] == -1]
    leftover_qubits = [q for q in current_placement_flat if q not in placed_logicals]

    # Greedy nearest-empty assignment for leftovers in current order
    for q in leftover_qubits:
        curr_pos = current_placement_flat.index(q)
        best_pos = min(empty_positions, key=lambda p: abs(p - curr_pos))
        final_flat[best_pos] = q
        empty_positions.remove(best_pos)

    return final_flat


def flat_array_to_target_permutation(final_flat):
    """
    If initial placement is identity:
        logical qubit q starts at physical node q

    and final_flat[pos] = q,
    then target permutation is:
        q -> pos
    """
    perm = {}
    for pos, logical_q in enumerate(final_flat):
        perm[logical_q] = pos
    return perm


def print_flat_as_grid(flat_arr, width):
    for i in range(0, len(flat_arr), width):
        print(flat_arr[i:i + width])


def place_one_layer_on_grid(
    layer_triples,
    topology,
    current_placement_flat,
    verbose=True,
):
    """
    Fixed-slot routing-aware greedy assignment for a single logical layer.

    P3 slots are selected from a Hamiltonian path of the rectangular grid.
    """
    p3_slots = p3_slots_from_hamiltonian_path(topology)

    max_x = max(x for x, y in topology.nodes())
    width = max_x + 1

    current_placement = {}
    for flat_pos, logical_q in enumerate(current_placement_flat):
        x = flat_pos % width
        y = flat_pos // width
        current_placement[logical_q] = (x, y)

    chosen_data, packed_count = assign_triples_to_p3_slots_greedy(
        layer_triples=[tuple(x) for x in layer_triples],
        p3_slots=p3_slots,
        current_placement=current_placement,
        topology=topology,
    )

    final_flat = placements_to_flat_array_p3(
        topology,
        chosen_data,
        current_placement_flat,
    )
    perm = flat_array_to_target_permutation(final_flat)

    if verbose:
        print("Fixed Hamiltonian-path P3 slots:", p3_slots)
        print("Chosen assignments:")
        for data in chosen_data:
            print(
                f"logical {data['logical_triple']} -> {data['physical_assignment']} "
                f"cost={data['routing_cost']} hardness={data['hardness']}"
            )

        print("\nFinal flat placement:")
        print(final_flat)

        print("\nFinal flat placement as grid:")
        print_flat_as_grid(final_flat, width)

        print("\nTarget permutation (logical -> final physical):")
        for q in sorted(perm):
            print(f"{q} -> {perm[q]}")

    return chosen_data, final_flat, perm, packed_count