from typing import Dict, List, Tuple, Optional, Set, Any
from collections import defaultdict
import networkx.algorithms.bipartite as bip_alg
import networkx as nx
import itertools


Swap        = Tuple[int, int]         # pair of flat grid indices
Permutation = Dict[int, int]          # flat_src → flat_dst
Placement   = Dict[int, int]          # qubit_id → flat_grid_pos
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

# from mwis_trial import solve_one_layer,placements_to_2d_array
# from placement.weighted_min_degree_mis import place_one_layer_on_grid
from mapping_to_graphs.grid_placenroute.placement.optimal_distance_heuristic_h1 import place_one_layer_on_grid
cnotpairs = [
    [[0, 22, 1], [2, 23, 3], [4, 24, 5], [6, 25, 7], [8, 26, 9],
     [10, 27, 11], [12, 28, 13], [14, 29, 15], [16, 30, 17],
     [18, 31, 19], [20, 32, 21]],

    [[22, 33, 23], [24, 34, 25], [26, 35, 27], [28, 36, 29], [30, 37, 31]],

    [[32, 38, 33], [34, 39, 35], [36, 40, 37]],

    [[38, 41, 39]],

    [[40, 42, 41]]
]
import argparse
parser = argparse.ArgumentParser(description="Example: command-line args in Python")
parser.add_argument("-n", "--size", type=int, default=31, help="Count")# optional
parser.add_argument("-c", "--controls", type=int, default=15, help="Count")# optional

#This size will change to the number fo qubits (2n+1)
args = parser.parse_args()
size = args.size

start = list(range(size))
from logical_circuit_layering.binary_tree_mapping_grid import driver

# import json
# with open("/home/anikbb/2D_Toffoli/mapping_to_graphs/grid_placenroute/perm_tuples_grid.json", "r", encoding="utf-8") as f:
#     toffoli_layers = json.load(f)
toffoli_layers = driver(args.controls)
import math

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
        return q, pairs   # exact cases exist

    # q is effectively prime for non-linear factorization
    n = q + 1
    while True:
        pairs = factor_pairs(n)
        if pairs:
            return n, pairs
        n += 1

grid_dims = all_non_linear_grids(size)[1]
grid_topologies = []
for m, n in grid_dims:
    G = nx.grid_2d_graph(m, n)
    grid_topologies.append(((m,n),G))



# for layer_index in range(len(perm_final_set)):
#     H, chosen = solve_one_layer(perm_final_set[layer_index], topology, draw=False)
#     data_net = [H.nodes[node] for node in chosen]

#     arr = placements_to_2d_array(topology,data_net)
#     final_placement = []
#     for row in arr:
#         final_placement += row
#     perm ={initial_placement[q]:final_placement[q] for q in range(size**2)}
#     all_swaps, _ = route_permutation_2d(perm,size,size)
#     # print(len(all_swaps))
#     from qiskit import QuantumCircuit

#     qc = QuantumCircuit(size**2)
#     for swap_set in all_swaps:
#         for swap in swap_set:
#             qc.swap(swap[0],swap[1])
#     net_depth += qc.depth()
#     initial_placement = final_placement

# print(net_depth)
toffoli_layer_temp = toffoli_layers

grid_confs_w_depth = {}
for topo_inf in grid_topologies:
    net_depth = 0
    topology = topo_inf[1]
    curr_grid_dims = topo_inf[0]
    initial_placement = list(range(curr_grid_dims[0]*curr_grid_dims[1]))
    layer_index = 0
    net_depth = 0
    toffoli_layers = toffoli_layer_temp
    # print(curr_grid_dims)
    while layer_index < len(toffoli_layers):
        H, chosen_nodes, chosen_data, arr, _ = place_one_layer_on_grid(
            toffoli_layers[layer_index],
            topology,
            verbose=False
        )

        placed_quadruples_id = []
        new_quadruples = []

        for data in chosen_data:
            placed_quadruples_id.append(data["quadruple_index"])

        for i, quad in enumerate(toffoli_layers[layer_index]):
            if i not in placed_quadruples_id:
                new_quadruples.append(quad)
        final_placement = []
        # print(arr)
        for row in arr:
            final_placement += row
       
        perm ={initial_placement[q]:final_placement[q] for q in range(curr_grid_dims[0]*curr_grid_dims[1])}
        # print("Remaining quadruples:", new_quadruples)
        # print(perm)
        all_swaps, _ = route_permutation_2d(perm,curr_grid_dims[0],curr_grid_dims[1])

        from qiskit import QuantumCircuit

        qc = QuantumCircuit(curr_grid_dims[0]*curr_grid_dims[1])
        for swap_set in all_swaps:
            for swap in swap_set:
                qc.swap(swap[0],swap[1])
        net_depth += qc.depth()

        initial_placement = final_placement
        if new_quadruples:
            toffoli_layers.insert(layer_index + 1, new_quadruples)

        layer_index += 1

    grid_confs_w_depth[topo_inf[0]] = net_depth
max_val = max(grid_confs_w_depth.items(), key=lambda x: x[1])
min_val = min(grid_confs_w_depth.items(), key=lambda x: x[1])
print((max_val,min_val))