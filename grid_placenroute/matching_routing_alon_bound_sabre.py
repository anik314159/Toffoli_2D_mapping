from typing import Dict, List, Tuple, Any
from collections import defaultdict
import networkx.algorithms.bipartite as bip_alg
import networkx as nx
import itertools
import argparse
import math
import copy

# Import H1 placement from your placement module.
# Preferred function name: place_one_layer_on_grid_h1
# Fallback: place_one_layer_on_grid, if you saved the H1 version under the old name.


# from placement.optimal_distance_heuristic import place_one_layer_on_grid 
# from placement.minimax_heuristic import place_one_layer_on_grid 
from placement.optimal_balanced_heuristic_h3 import place_one_layer_on_grid
Swap        = Tuple[int, int]         # pair of flat grid indices
Permutation = Dict[int, int]          # flat_src -> flat_dst
Placement   = Dict[int, int]          # qubit_id -> flat_grid_pos
Gate        = Tuple[str, List[int]]   # (gate_name, [qubit_ids])
Layer       = List[Gate]


def flat_to_xy(flat: int, width: int) -> Tuple[int, int]:
    return flat % width, flat // width


def xy_to_flat(x: int, y: int, width: int) -> int:
    return x + y * width


def all_adjacent_pairs(width: int, height: int) -> List[Tuple[int, int]]:
    """All (p0, p1) edges of the grid graph, p0 < p1."""
    pairs = []
    for y in range(height):
        for x in range(width):
            flat = xy_to_flat(x, y, width)
            if x + 1 < width:
                pairs.append((flat, flat + 1))
            if y + 1 < height:
                pairs.append((flat, flat + width))
    return pairs


def path_permute(mapping: Dict[int, int], length: int) -> List[List[Swap]]:
    """
    Route a permutation on 0…length-1 using odd-even transposition sort.

    mapping[i] = desired destination of the item currently at position i.
    Returns a list of parallel swap steps (each step: list of disjoint adjacent swaps).
    Depth = O(length); worst-case optimal for path graphs.
    """
    if not mapping:
        return []
    arr = [mapping.get(i, i) for i in range(length)]
    steps: List[List[Swap]] = []
    for _ in range(length):
        progressed = False
        for phase in (0, 1):
            step: List[Swap] = []
            for i in range(phase, length - 1, 2):
                if arr[i] > arr[i + 1]:
                    arr[i], arr[i + 1] = arr[i + 1], arr[i]
                    step.append((i, i + 1))
            if step:
                steps.append(step)
                progressed = True
        if not progressed:
            break
    return steps


def _merge_parallel(parallel: List[List[List[Swap]]]) -> List[List[Swap]]:
    """Zip independently-computed swap sequences and merge each time-step."""
    result: List[List[Swap]] = []
    for time_step in itertools.zip_longest(*parallel, fillvalue=[]):
        merged = list(itertools.chain.from_iterable(time_step))
        if merged:
            result.append(merged)
    return result


def _apply_dest_swaps(swap_steps: List[List[Swap]],
                      dest: Dict[Tuple[int,int], Tuple[int,int]],
                      width: int) -> None:
    """Apply flat-index swaps to a (col,row)→(col,row) destination dict."""
    for step in swap_steps:
        for a, b in step:
            pa = flat_to_xy(a, width)
            pb = flat_to_xy(b, width)
            dest[pa], dest[pb] = dest[pb], dest[pa]

def flat_to_node(flat: int, cols: int) -> Tuple[int, int]:
    """
    Convert flat physical index back to nx.grid_2d_graph node.
    Your graph nodes are (row, col).
    """
    return (flat // cols, flat % cols)


def extract_final_placement_from_sabre(
    routed_qc,
    original_qc,
    cols: int,
) -> Dict[int, Tuple[int, int]]:
    """
    Extract logical_qubit -> final grid node after SABRE routing.

    Returns:
        current_placement-compatible dict:
            logical qubit id -> (row, col)
    """

    if not hasattr(routed_qc, "layout") or routed_qc.layout is None:
        raise ValueError("Routed circuit has no layout information.")

    layout_info = routed_qc.layout

    final_placement = {}

    # Qiskit's transpiler layout object provides final_index_layout().
    # This returns the final physical index for each input/original qubit index.
    if hasattr(layout_info, "final_index_layout"):
        final_indices = layout_info.final_index_layout()

        for logical_q, physical_flat in enumerate(final_indices):
            final_placement[logical_q] = flat_to_node(physical_flat, cols)

        return final_placement

    raise ValueError(
        "Could not extract final layout. Your Qiskit version may not expose "
        "final_index_layout()."
    )
def route_permutation_2d(
    perm: Permutation,
    width: int,
    height: int,
) -> Tuple[List[List[Swap]], Dict[str, Any]]:
    """
    3-phase matching-based routing on a (width × height) grid.

    Phase 1 — Column staging via bipartite matching
        Build bipartite graph: left = source columns (0…W-1),
                               right = destination-x columns (0…W-1).
        Iterate H times; at each iteration find a maximum bipartite matching.
        For each matched edge pop one item and assign it to the current row slot.
        Then route per column (path_permute) to those staging rows.

    Phase 2 — Row routing
        After phase 1 each row has at most one item per destination column,
        so the per-row permutation (x → dest_x) is a valid path permutation.
        Route each row independently.

    Phase 3 — Final column routing
        Items are now in the correct column; route each column to correct row.

    Returns (all_swap_steps, info_dict).
    """
    n = width * height
    if len(perm) != n:
        raise ValueError(f"Permutation size {len(perm)} ≠ grid size {n}")

    # dest[(col,row)] = (dest_col, dest_row) of item currently at (col,row)
    dest: Dict[Tuple[int,int], Tuple[int,int]] = {}
    for src_flat, dst_flat in perm.items():
        sx, sy = flat_to_xy(src_flat, width)
        dx, dy = flat_to_xy(dst_flat, width)
        dest[(sx, sy)] = (dx, dy)

    # ── Phase 1: bipartite matching → assign items to staging rows ─────────
    # edge_items[(col_x, x_dest)] = list of (col, row) points in column col_x
    #                                whose destination has x-coord x_dest
    edge_items: Dict[Tuple[int,int], List[Tuple[int,int]]] = defaultdict(list)
    for x in range(width):
        for y in range(height):
            x_dest = dest[(x, y)][0]
            edge_items[(x, x_dest)].append((x, y))

    # goto_y[col_x][row_y] = the staging row assigned to item at (col_x, row_y)
    goto_y: List[Dict[int,int]] = [dict() for _ in range(width)]
    remaining = {k: list(v) for k, v in edge_items.items()}

    for row_slot in range(height):
        G = nx.Graph()
        left  = [("L", x) for x in range(width)]
        right = [("R", x) for x in range(width)]
        G.add_nodes_from(left,  bipartite=0)
        G.add_nodes_from(right, bipartite=1)
        for (lx, rx), items in remaining.items():
            if items:
                G.add_edge(("L", lx), ("R", rx))
        top_nodes = {n for n, d in G.nodes(data=True) if d.get("bipartite") == 0}
        matching = bip_alg.maximum_matching(G, top_nodes=top_nodes)
        for l_node in left:
            r_node = matching.get(l_node)
            if r_node is None:
                continue
            key = (l_node[1], r_node[1])
            if remaining.get(key):
                cx, cy = remaining[key].pop()
                goto_y[cx][cy] = row_slot

    # Fallback: assign any remaining unscheduled items (shouldn't happen for valid perms)
    for x in range(width):
        used = set(goto_y[x].values())
        free = [r for r in range(height) if r not in used]
        fi = 0
        for y in range(height):
            if y not in goto_y[x]:
                goto_y[x][y] = free[fi]; fi += 1

    # Translate per-column y-permutations → flat swap steps
    col_swaps_p1 = [
        [[( xy_to_flat(x, y0, width), xy_to_flat(x, y1, width) )
          for y0, y1 in step]
         for step in path_permute(goto_y[x], height)]
        for x in range(width)
    ]
    phase1_swaps = _merge_parallel(col_swaps_p1)
    _apply_dest_swaps(phase1_swaps, dest, width)

    # ── Phase 2: row routing ─────────────────────────────────────────────────
    row_swaps_p2 = [
        [[( xy_to_flat(x0, y, width), xy_to_flat(x1, y, width) )
          for x0, x1 in step]
         for step in path_permute({x: dest[(x,y)][0] for x in range(width)}, width)]
        for y in range(height)
    ]
    phase2_swaps = _merge_parallel(row_swaps_p2)
    _apply_dest_swaps(phase2_swaps, dest, width)

    # ── Phase 3: final column routing ────────────────────────────────────────
    col_swaps_p3 = [
        [[( xy_to_flat(x, y0, width), xy_to_flat(x, y1, width) )
          for y0, y1 in step]
         for step in path_permute({y: dest[(x,y)][1] for y in range(height)}, height)]
        for x in range(width)
    ]
    phase3_swaps = _merge_parallel(col_swaps_p3)
    _apply_dest_swaps(phase3_swaps, dest, width)

    all_swaps = list(itertools.chain(phase1_swaps, phase2_swaps, phase3_swaps))

    info = {
        "phase1_steps": len(phase1_swaps),
        "phase2_steps": len(phase2_swaps),
        "phase3_steps": len(phase3_swaps),
        "total_steps":  len(all_swaps),
        "total_swaps":  sum(len(s) for s in all_swaps),
    }
    return all_swaps, info


def all_non_linear_grids(q):
    def factor_pairs(n):
        pairs = []
        for a in range(2, int(math.sqrt(n)) + 1):
            if n % a == 0:
                b = n // a
                pairs.append((a, b))
        return pairs

    pairs = factor_pairs(q)
    if pairs:
        return q, pairs

    n = q + 1
    while True:
        pairs = factor_pairs(n)
        if pairs:
            return n, pairs
        n += 1


def identity_node_placement(rows: int, cols: int) -> Dict[int, Tuple[int, int]]:
    """logical qubit -> nx.grid_2d_graph node (row, col)."""
    return {q: (q // cols, q % cols) for q in range(rows * cols)}


def normalize_source_perm(source_perm, n: int) -> Dict[int, int]:
    """
    route_permutation_2d expects a dict: flat_source -> flat_target.
    The H1 placement may return source_perm either as a list or a dict.
    """
    if isinstance(source_perm, list):
        if len(source_perm) != n:
            raise ValueError(f"source_perm length {len(source_perm)} != grid size {n}")
        perm = {i: source_perm[i] for i in range(n)}
    else:
        perm = dict(source_perm)

    if len(perm) != n:
        raise ValueError(f"Permutation size {len(perm)} != grid size {n}")
    if sorted(perm.keys()) != list(range(n)):
        raise ValueError("Permutation keys must be exactly 0..N-1")
    if sorted(perm.values()) != list(range(n)):
        raise ValueError("Permutation values must be exactly 0..N-1")

    return perm

def grid_edges_for_qiskit(rows: int, cols: int) -> List[Tuple[int, int]]:
    """
    Undirected grid edges as bidirectional Qiskit coupling edges.
    Flat index convention matches your code:
        flat = col + row * cols
    """
    edges = []
    for r in range(rows):
        for c in range(cols):
            u = r * cols + c
            if c + 1 < cols:
                v = r * cols + (c + 1)
                edges.append((u, v))
                edges.append((v, u))
            if r + 1 < rows:
                v = (r + 1) * cols + c
                edges.append((u, v))
                edges.append((v, u))
    return edges


def node_to_flat(node, cols: int) -> int:
    """
    Your current_placement uses nx.grid_2d_graph nodes: (row, col).
    Convert that to Qiskit's flat physical qubit index.
    """
    r, c = node
    return r * cols + c


def qiskit_initial_layout_from_placement(current_placement, cols: int):
    """
    Qiskit initial_layout as a list:
        virtual/logical qubit i -> physical qubit initial_layout[i]
    """
    n_logical = max(current_placement.keys()) + 1
    layout = [None] * n_logical

    for q, node in current_placement.items():
        layout[q] = node_to_flat(node, cols)

    if any(x is None for x in layout):
        raise ValueError("current_placement is missing some logical qubits")

    return layout


def build_batch_circuit(batch, N: int):
    """
    Build the circuit for one placed layer/batch.

    Assumption:
        each item in batch is [c1, c2, t, a]
    as you mentioned before.

    Since SABRE only routes 1q/2q gates, decompose CCX before routing.
    """
    from qiskit import QuantumCircuit

    qc = QuantumCircuit(N)

    for quad in batch:
        c1, c2, t, a = quad

        # If your 4-qubit gadget has a different decomposition,
        # replace this part with your exact gadget.
        qc.ccx(c1, c2, a)
        qc.ccx(a, t, c2)
        qc.ccx(c1, c2, a)

    return qc.decompose(reps=10)
def sabre_swap_overhead_depth(routed_qc) -> int:
    """
    Return only the depth contribution of SWAP gates inserted by SABRE.

    This builds a new circuit containing only the SWAP operations from
    the routed circuit and computes its depth.
    """
    from qiskit import QuantumCircuit

    swap_qc = QuantumCircuit(routed_qc.num_qubits)

    for instr, qargs, cargs in routed_qc.data:
        if instr.name == "swap":
            q0 = routed_qc.find_bit(qargs[0]).index
            q1 = routed_qc.find_bit(qargs[1]).index
            swap_qc.swap(q0, q1)

    return swap_qc.depth()

def sabre_route_batch_depth(
    batch,
    current_placement,
    rows: int,
    cols: int,
    seed: int = 42,
    optimization_level: int = 0,
):
    from qiskit import transpile
    from qiskit.transpiler import CouplingMap

    N = rows * cols

    qc = build_batch_circuit(batch, N)

    coupling_map = CouplingMap(grid_edges_for_qiskit(rows, cols))
    initial_layout = qiskit_initial_layout_from_placement(current_placement, cols)

    routed_qc = transpile(
        qc,
        coupling_map=coupling_map,
        initial_layout=initial_layout,
        layout_method="trivial",
        routing_method="sabre",
        optimization_level=optimization_level,
        seed_transpiler=seed,
    )

    routing_depth = sabre_swap_overhead_depth(routed_qc)
    swap_count = routed_qc.count_ops().get("swap", 0)

    final_placement = extract_final_placement_from_sabre(
        routed_qc=routed_qc,
        original_qc=qc,
        cols=cols,
    )

    return routed_qc, routing_depth, swap_count, final_placement
def main():
    parser = argparse.ArgumentParser(description="H1 placement + unchanged Alon-style grid routing")
    parser.add_argument("-n", "--size", type=int, default=31, help="Number of physical/logical qubits to fit")
    parser.add_argument("-c", "--controls", type=int, default=15, help="Number of controls for binary-tree MCT driver")
    parser.add_argument("--verbose", action="store_true", help="Print per-layer debug output")
    args = parser.parse_args()

    size = args.size

    from logical_circuit_layering.binary_tree_mapping_grid import driver
    toffoli_layers = driver(args.controls)

    grid_dims = all_non_linear_grids(size)[1]
    grid_topologies = []
    for rows, cols in grid_dims:
        G = nx.grid_2d_graph(rows, cols)
        grid_topologies.append(((rows, cols), G))

    grid_confs_w_depth = {}

    for topo_inf in grid_topologies:
        topology = topo_inf[1]
        rows, cols = topo_inf[0]
        width = cols
        height = rows
        N = rows * cols

        net_depth = 0
        toffoli_layers_curr = copy.deepcopy(toffoli_layers)
        current_placement = identity_node_placement(rows, cols)

        layer_index = 0
        while layer_index < len(toffoli_layers_curr):
            current_layer = toffoli_layers_curr[layer_index]
            P = (rows // 2) * (cols // 2)

            if P <= 0:
                raise ValueError(f"Grid {rows}x{cols} has no 2x2 square packing slots")

            batch = current_layer[:P]
            overflow_quadruples = current_layer[P:]

            if args.verbose:
                print("\n==============================")
                print("Grid:", (rows, cols))
                print("Layer index:", layer_index)
                print("Current layer size:", len(current_layer))
                print("Batch size:", len(batch))
                print("Overflow:", len(overflow_quadruples))

            if not batch:
                layer_index += 1
                continue

            # Expected H1 return signature:
            # chosen_data, arr, target_perm, source_perm, new_placement
            result = place_one_layer_on_grid(
                batch,
                topology,
                current_placement=current_placement,
                verbose=False,
            )

            if len(result) != 5:
                raise ValueError(
                    "H1 placement function must return exactly 5 values: "
                    "chosen_data, arr, target_perm, source_perm, new_placement"
                )

            chosen_data, arr, target_perm, source_perm, new_placement = result

            # Validate placed quadruples.
            placed_quadruples_id = []
            for data in chosen_data:
                placed_quadruples_id.append(data["quadruple_index"])

            if len(placed_quadruples_id) != len(set(placed_quadruples_id)):
                raise ValueError("Same quadruple placed more than once")

            # Validate placement array.
            flat_arr = []
            for row in arr:
                flat_arr += row

            if len(flat_arr) != N:
                raise ValueError("arr does not contain N entries")
            if len(set(flat_arr)) != N:
                raise ValueError("arr is not a valid permutation")
            if set(flat_arr) != set(range(N)):
                raise ValueError("arr does not contain exactly 0 to N-1")

            # Route using unchanged Alon routing.
            # perm = normalize_source_perm(source_perm, N)
            # all_swaps, info = route_permutation_2d(perm, width, height)

            # try:
            #     from qiskit import QuantumCircuit
            #     qc = QuantumCircuit(N)
            #     for swap_set in all_swaps:
            #         for swap in swap_set:
            #             qc.swap(swap[0], swap[1])
            #     routing_depth = qc.depth()
            # except ImportError:
            #     # Fallback if qiskit is not installed: swap-layer count.
            #     routing_depth = len(all_swaps)

            # net_depth += routing_depth

            # Route using SABRE instead of route_permutation_2d.
            routed_qc, routing_depth, swap_count, sabre_final_placement = sabre_route_batch_depth(
                batch=batch,
                current_placement=current_placement,
                rows=rows,
                cols=cols,
                seed=42,
                optimization_level=0,
            )

            net_depth += routing_depth

            # Important:
            # update using SABRE's actual final permutation,
            # not the heuristic's intended new_placement.
            current_placement = sabre_final_placement

            if args.verbose:
                print("SABRE routed depth:", routing_depth)
                print("SABRE swap count:", swap_count)

            if args.verbose:
                print("Placed quadruple IDs:", sorted(set(placed_quadruples_id)))
                # print("Routing info:", info)
                print("Routing depth:", routing_depth)
                print("Net depth so far:", net_depth)

            # current_placement = new_placement

            if overflow_quadruples:
                toffoli_layers_curr.insert(layer_index + 1, overflow_quadruples)

            layer_index += 1

        grid_confs_w_depth[topo_inf[0]] = net_depth

    max_val = max(grid_confs_w_depth.items(), key=lambda x: x[1])
    min_val = min(grid_confs_w_depth.items(), key=lambda x: x[1])
    print((max_val, min_val))


if __name__ == "__main__":
    main()