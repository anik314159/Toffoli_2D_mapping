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
    n = width * height
    if len(perm) != n:
        raise ValueError(f"Permutation size {len(perm)} ≠ grid size {n}")

    if width < height:
        width,height = height,width
    # Sanity: perm must be a full permutation of 0..n-1
    assert set(perm.keys()) == set(range(n)), "perm keys must be exactly 0..n-1"
    assert set(perm.values()) == set(range(n)), "perm values must be exactly 0..n-1"

    # IMPORTANT: do NOT swap width/height here.
    # The flat indices in perm were built using the caller's flattening convention.

    dest: Dict[Tuple[int, int], Tuple[int, int]] = {}
    for src_flat, dst_flat in perm.items():
        sx, sy = flat_to_xy(src_flat, width)
        dx, dy = flat_to_xy(dst_flat, width)
        dest[(sx, sy)] = (dx, dy)

    edge_items: Dict[Tuple[int, int], List[Tuple[int, int]]] = defaultdict(list)
    for x in range(width):
        for y in range(height):
            x_dest = dest[(x, y)][0]
            edge_items[(x, x_dest)].append((x, y))

    goto_y: List[Dict[int, int]] = [dict() for _ in range(width)]
    remaining = {k: list(v) for k, v in edge_items.items()}

    for row_slot in range(height):
        G = nx.Graph()
        left  = [("L", x) for x in range(width)]
        right = [("R", x) for x in range(width)]
        G.add_nodes_from(left, bipartite=0)
        G.add_nodes_from(right, bipartite=1)

        for (lx, rx), items in remaining.items():
            if items:
                G.add_edge(("L", lx), ("R", rx))

        top_nodes = {node for node, d in G.nodes(data=True) if d.get("bipartite") == 0}
        matching = bip_alg.maximum_matching(G, top_nodes=top_nodes)

        for l_node in left:
            r_node = matching.get(l_node)
            if r_node is None:
                continue
            key = (l_node[1], r_node[1])
            if remaining.get(key):
                cx, cy = remaining[key].pop()
                goto_y[cx][cy] = row_slot

    for x in range(width):
        used = set(goto_y[x].values())
        free = [r for r in range(height) if r not in used]
        fi = 0
        for y in range(height):
            if y not in goto_y[x]:
                goto_y[x][y] = free[fi]
                fi += 1

    col_swaps_p1 = [
        [[(xy_to_flat(x, y0, width), xy_to_flat(x, y1, width)) for y0, y1 in step]
         for step in path_permute(goto_y[x], height)]
        for x in range(width)
    ]
    phase1_swaps = _merge_parallel(col_swaps_p1)
    _apply_dest_swaps(phase1_swaps, dest, width)

    row_swaps_p2 = [
        [[(xy_to_flat(x0, y, width), xy_to_flat(x1, y, width)) for x0, x1 in step]
         for step in path_permute({x: dest[(x, y)][0] for x in range(width)}, width)]
        for y in range(height)
    ]
    phase2_swaps = _merge_parallel(row_swaps_p2)
    _apply_dest_swaps(phase2_swaps, dest, width)

    col_swaps_p3 = [
        [[(xy_to_flat(x, y0, width), xy_to_flat(x, y1, width)) for y0, y1 in step]
         for step in path_permute({y: dest[(x, y)][1] for y in range(height)}, height)]
        for x in range(width)
    ]
    phase3_swaps = _merge_parallel(col_swaps_p3)
    _apply_dest_swaps(phase3_swaps, dest, width)

    # Final correctness check
    for x in range(width):
        for y in range(height):
            assert dest[(x, y)] == (x, y), (
                f"Routing failed at position {(x, y)}: "
                f"item there still wants to go to {dest[(x, y)]}"
            )

    all_swaps = list(itertools.chain(phase1_swaps, phase2_swaps, phase3_swaps))

    info = {
        "phase1_steps": len(phase1_swaps),
        "phase2_steps": len(phase2_swaps),
        "phase3_steps": len(phase3_swaps),
        "total_steps": len(all_swaps),
        "total_swaps": sum(len(s) for s in all_swaps),
    }
    return all_swaps, info

# from mwis_trial import solve_one_layer,placements_to_2d_array
from placement.greedy_local_improvement_mis import place_one_layer_on_grid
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
parser.add_argument("-n", "--size", type=int, default=29, help="Count")# optional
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
import copy 
grid_confs_w_depth = {}
# toffoli_layer_temp = toffoli_layers
original_layers = copy.deepcopy(toffoli_layers)
for topo_inf in grid_topologies:
    net_depth = 0
    topology = topo_inf[1]
    curr_grid_dims = topo_inf[0]
    initial_placement = list(range(curr_grid_dims[0]*curr_grid_dims[1]))
    layer_index = 0
    net_depth = 0
    toffoli_layers_curr = copy.deepcopy(original_layers)
    # print(curr_grid_dims)
    while layer_index < len(toffoli_layers_curr):
        H, chosen_nodes, chosen_data, arr, _ = place_one_layer_on_grid(
            toffoli_layers[layer_index],
            topology,
            verbose=False
        )
        
        placed_quadruples_id = []
        new_quadruples = []

        for data in chosen_data:
            placed_quadruples_id.append(data["triple_index"])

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
        net_depth += len(all_swaps)
        if len(chosen_nodes) < math.floor((curr_grid_dims[0]*curr_grid_dims[1] )/3):
            with open("/home/anikbb/2D_Toffoli/mapping_to_graphs/p3_placenroute/outs/outfile_data.txt","a") as f:
                f.write(f"{curr_grid_dims[0]} ")
                f.write(f"{curr_grid_dims[1]} ")
                f.write(f"control: {args.controls}")
                f.write("\n")
        # assert initial_placement == 
        initial_placement = final_placement
        if new_quadruples:
            toffoli_layers.insert(layer_index + 1, new_quadruples)

        layer_index += 1

    grid_confs_w_depth[topo_inf[0]] = net_depth
max_val = max(grid_confs_w_depth.items(), key=lambda x: x[1])
min_val = min(grid_confs_w_depth.items(), key=lambda x: x[1])
print((max_val,min_val))



# from typing import Dict, List, Tuple, Any
# from collections import defaultdict
# import networkx.algorithms.bipartite as bip_alg
# import networkx as nx
# import itertools
# import copy
# import math

# from placement.routing_aware_assignment import place_one_layer_on_grid

# Swap = Tuple[int, int]
# Permutation = Dict[int, int]


# def flat_to_xy(flat: int, width: int) -> Tuple[int, int]:
#     return flat % width, flat // width


# def xy_to_flat(x: int, y: int, width: int) -> int:
#     return x + y * width


# def path_permute(mapping: Dict[int, int], length: int) -> List[List[Swap]]:
#     if not mapping:
#         return []
#     arr = [mapping.get(i, i) for i in range(length)]
#     steps: List[List[Swap]] = []

#     for _ in range(length):
#         progressed = False
#         for phase in (0, 1):
#             step: List[Swap] = []
#             for i in range(phase, length - 1, 2):
#                 if arr[i] > arr[i + 1]:
#                     arr[i], arr[i + 1] = arr[i + 1], arr[i]
#                     step.append((i, i + 1))
#             if step:
#                 steps.append(step)
#                 progressed = True
#         if not progressed:
#             break
#     return steps


# def _merge_parallel(parallel: List[List[List[Swap]]]) -> List[List[Swap]]:
#     result: List[List[Swap]] = []
#     for time_step in itertools.zip_longest(*parallel, fillvalue=[]):
#         merged = list(itertools.chain.from_iterable(time_step))
#         if merged:
#             result.append(merged)
#     return result


# def _apply_dest_swaps(
#     swap_steps: List[List[Swap]],
#     dest: Dict[Tuple[int, int], Tuple[int, int]],
#     width: int
# ) -> None:
#     for step in swap_steps:
#         for a, b in step:
#             pa = flat_to_xy(a, width)
#             pb = flat_to_xy(b, width)
#             dest[pa], dest[pb] = dest[pb], dest[pa]


# def route_permutation_2d(
#     perm: Permutation,
#     width: int,
#     height: int,
# ) -> Tuple[List[List[Swap]], Dict[str, Any]]:
#     n = width * height
#     if len(perm) != n:
#         raise ValueError(f"Permutation size {len(perm)} != grid size {n}")
#     if width < height:
#         width,height = height,width
#     # print(width)
#     dest: Dict[Tuple[int, int], Tuple[int, int]] = {}
#     for src_flat, dst_flat in perm.items():
#         sx, sy = flat_to_xy(src_flat, width)
#         dx, dy = flat_to_xy(dst_flat, width)
#         dest[(sx, sy)] = (dx, dy)

#     # Phase 1
#     edge_items: Dict[Tuple[int, int], List[Tuple[int, int]]] = defaultdict(list)
#     for x in range(width):
#         for y in range(height):
#             x_dest = dest[(x, y)][0]
#             edge_items[(x, x_dest)].append((x, y))

#     goto_y: List[Dict[int, int]] = [dict() for _ in range(width)]
#     remaining = {k: list(v) for k, v in edge_items.items()}

#     for row_slot in range(height):
#         G = nx.Graph()
#         left = [("L", x) for x in range(width)]
#         right = [("R", x) for x in range(width)]
#         G.add_nodes_from(left, bipartite=0)
#         G.add_nodes_from(right, bipartite=1)

#         for (lx, rx), items in remaining.items():
#             if items:
#                 G.add_edge(("L", lx), ("R", rx))

#         top_nodes = {node for node, d in G.nodes(data=True) if d.get("bipartite") == 0}
#         matching = bip_alg.maximum_matching(G, top_nodes=top_nodes)

#         for l_node in left:
#             r_node = matching.get(l_node)
#             if r_node is None:
#                 continue
#             key = (l_node[1], r_node[1])
#             if remaining.get(key):
#                 cx, cy = remaining[key].pop()
#                 goto_y[cx][cy] = row_slot

#     for x in range(width):
#         used = set(goto_y[x].values())
#         free = [r for r in range(height) if r not in used]
#         fi = 0
#         for y in range(height):
#             if y not in goto_y[x]:
#                 goto_y[x][y] = free[fi]
#                 fi += 1

#     col_swaps_p1 = [
#         [[(xy_to_flat(x, y0, width), xy_to_flat(x, y1, width)) for y0, y1 in step]
#          for step in path_permute(goto_y[x], height)]
#         for x in range(width)
#     ]
#     phase1_swaps = _merge_parallel(col_swaps_p1)
#     _apply_dest_swaps(phase1_swaps, dest, width)

#     # Phase 2
#     row_swaps_p2 = [
#         [[(xy_to_flat(x0, y, width), xy_to_flat(x1, y, width)) for x0, x1 in step]
#          for step in path_permute({x: dest[(x, y)][0] for x in range(width)}, width)]
#         for y in range(height)
#     ]
#     phase2_swaps = _merge_parallel(row_swaps_p2)
#     _apply_dest_swaps(phase2_swaps, dest, width)

#     # Phase 3
#     col_swaps_p3 = [
#         [[(xy_to_flat(x, y0, width), xy_to_flat(x, y1, width)) for y0, y1 in step]
#          for step in path_permute({y: dest[(x, y)][1] for y in range(height)}, height)]
#         for x in range(width)
#     ]
#     phase3_swaps = _merge_parallel(col_swaps_p3)
#     _apply_dest_swaps(phase3_swaps, dest, width)

#     all_swaps = list(itertools.chain(phase1_swaps, phase2_swaps, phase3_swaps))

#     info = {
#         "phase1_steps": len(phase1_swaps),
#         "phase2_steps": len(phase2_swaps),
#         "phase3_steps": len(phase3_swaps),
#         "total_steps": len(all_swaps),
#         "total_swaps": sum(len(s) for s in all_swaps),

#     }
#     return all_swaps, info



# def all_non_linear_grids(q: int):
#     """
#     Return all non-linear factor pairs (a, b) such that:
#         a * b = q, with a > 1 and b > 1.

#     If q is prime (or has no non-linear factorization), returns:
#         (q, [])
#     """
#     pairs = []
#     for a in range(2, int(math.sqrt(q)) + 1):
#         if q % a == 0:
#             b = q // a
#             pairs.append((a, b))
#     return q, pairs


# def evaluate_topologies(toffoli_layers, size: int):
#     _, grid_dims = all_non_linear_grids(size)

#     # No valid non-linear grids
#     if not grid_dims:
#         return {}

#     grid_topologies = []
#     for p, q in grid_dims:
#         G = nx.grid_2d_graph(p, q)
#         grid_topologies.append(((p, q), G))

#     original_layers = copy.deepcopy(toffoli_layers)
#     grid_confs_w_depth = {}

#     for topo_inf in grid_topologies:
#         topology = topo_inf[1]
#         curr_grid_dims = topo_inf[0]
#         width, height = curr_grid_dims

#         initial_placement = list(range(width * height))
#         toffoli_layers_curr = copy.deepcopy(original_layers)

#         layer_index = 0
#         net_depth = 0

#         while layer_index < len(toffoli_layers_curr):
#             chosen_data, final_placement, _, packed_count = place_one_layer_on_grid(
#                 toffoli_layers_curr[layer_index],
#                 topology,
#                 current_placement_flat=initial_placement,
#                 verbose=False,
#             )

#             placed_triples_id = [data["triple_index"] for data in chosen_data]

#             new_triples = [
#                 triple
#                 for i, triple in enumerate(toffoli_layers_curr[layer_index])
#                 if i not in placed_triples_id
#             ]

#             if len(final_placement) != width * height:
#                 raise ValueError(
#                     f"final_placement has length {len(final_placement)} "
#                     f"but grid has {width * height} positions for grid {curr_grid_dims}"
#                 )

#             perm = {
#                 initial_placement[q]: final_placement[q]
#                 for q in range(width * height)
#             }

#             all_swaps, info = route_permutation_2d(perm, width, height)
#             from qiskit import QuantumCircuit

#             qc = QuantumCircuit(curr_grid_dims[0]*curr_grid_dims[1])
#             # print("lrn:",len(all_swaps))
#             for swap_set in all_swaps:
#                 for swap in swap_set:
#                     qc.swap(swap[0],swap[1])
#             # print(qc.depth())
#             net_depth += qc.depth()

#             initial_placement = final_placement

#             if new_triples:
#                 toffoli_layers_curr.insert(layer_index + 1, new_triples)

#             layer_index += 1

#         grid_confs_w_depth[curr_grid_dims] = net_depth

#     return grid_confs_w_depth

# if __name__ == "__main__":
#     import argparse
#     from logical_circuit_layering.binary_tree_mapping_grid import driver

#     parser = argparse.ArgumentParser(description="Routing-aware P3 placement + 2D routing")
#     parser.add_argument("-n", "--size", type=int, default=29, help="Required physical qubits")
#     parser.add_argument("-c", "--controls", type=int, default=15, help="Number of controls")
#     args = parser.parse_args()

#     toffoli_layers = driver(args.controls)
#     results = evaluate_topologies(toffoli_layers, args.size)
#     if not results:
#         print((None))
#     else:
#         max_val = max(results.items(), key=lambda x: x[1])
#         min_val = min(results.items(), key=lambda x: x[1])

#         print((max_val,min_val))
#     # print("Max:", max_val)
#     # print("Min:", min_val)