import subprocess
import sys
# size_ls3 = 16
size_shear = 3
size_hypercube = 3
num_ancilla = 16
output_dutta = []
k_values = []
m1= []
output_matching = []
output_shear=[]
for control in range(4,64):
    # 1) Generate outfile.py by capturing stdout of conditionally_clean_ancilla.py
    # with open("outfile.py", "w") as f:
    # subprocess.run(
    #     [sys.executable, "dutta_mapping.py", "--controls", str(control)],
    #     stderr=subprocess.PIPE,
    #     text=True,
    #     check=True,
    # )
    # while control // 2 > num_ancilla - 2:
    #       num_ancilla +=1
          
    #To run with ancilla bound 
    # k_value = subprocess.run(
    #     [sys.executable, "dutta_mapping.py", "--controls", str(control), "--num_ancilla", str(num_ancilla)],
    #     stderr=subprocess.PIPE,
    #     text=True,
    #     check=True,
    # )

    # with open("./k_value.txt","r") as f:
    #     k = int(f.read().strip())
    #     print(k)
    #     k_values.append(k)
    #     m1.append(num_ancilla-2)


    # # 2) Run the generated outfile.py
    # subprocess.run(
    #     [sys.executable, "outfile.py"],
    #     check=True
    # )
    # subprocess.run(
    #     [sys.executable, "/home/anikbb/2D_Toffoli/mapping_to_graphs/grid_placenroute/logical_circuit_layering/binary_tree_mapping_grid.py", "--controls", str(control)],
    #      stderr=subprocess.PIPE,
    #     text=True,
    #     check=True,
    # )
    binary_total_qubits = 2*control + 1

    p_grid_alon = subprocess.run(
        [sys.executable, "/home/anikbb/2D_Toffoli/mapping_to_graphs/grid_placenroute/matching_routing_alon.py", "--size", str(binary_total_qubits), "--controls",str(control)],
        capture_output=True,
        text=True
    )  
    import ast

    result = ast.literal_eval(p_grid_alon.stdout.strip())
    output_matching.append(result)    
    print(result)
   

with open("/home/anikbb/2D_Toffoli/mapping_to_graphs/grid_placenroute/outs/matching_grid_alon.txt","a",) as f:
        f.write("Greedy Local Search\n")
        f.write(f"{output_matching}\n")
        f.write("_______________________________________\n")

