import subprocess
import sys
import ast
from concurrent.futures import ProcessPoolExecutor, as_completed
from tqdm import tqdm

# BINARY_TREE_SCRIPT = "/home/anikbb/2D_Toffoli/mapping_to_graphs/grid_placenroute/logical_circuit_layering/binary_tree_mapping_grid.py"
MATCHING_SCRIPT = "/home/anikbb/2D_Toffoli/mapping_to_graphs/p3_placenroute/matching_routing_alon_bound.py"
OUTFILE = "/home/anikbb/2D_Toffoli/mapping_to_graphs/p3_placenroute/outs/matching_grid_alon_bound.txt"

def run_one_control(control):
    """
    Runs both scripts for one value of control.
    Returns (control, result), so ordering can be restored later.
    """

    
    binary_total_qubits = 2 * control - 1

    p_grid_alon = subprocess.run(
        [
            sys.executable,
            MATCHING_SCRIPT,
            "--size",
            str(binary_total_qubits),
            "--controls",
            str(control),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    # print(f"\ncontrol={control} raw stdout:")
    # print(repr(p_grid_alon.stdout))

    result = ast.literal_eval(p_grid_alon.stdout.strip())
    # print(result)
    return control, result


if __name__ == "__main__":
    control_start = 4
    control_end = 64

    results_with_control = []

    max_workers = 6

    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(run_one_control, control): control
            for control in range(control_start, control_end)
        }

        for future in tqdm(
            as_completed(futures),
            total=len(futures),
            desc="Running controls",
            unit="control",
        ):
            control = futures[future]

            try:
                control, result = future.result()
                results_with_control.append((control, result))

            except subprocess.CalledProcessError as e:
                print(f"\nFailed for control={control}")
                print("stderr:")
                print(e.stderr)

            except Exception as e:
                print(f"\nUnexpected error for control={control}: {e}")

    # Restore order: control = 4, 5, 6, ...
    results_with_control.sort(key=lambda x: x[0])

    # Old-style ordered list
    output_matching = [result for control, result in results_with_control]

    # Safer list with explicit control values
    output_matching_with_control = results_with_control

    with open(OUTFILE, "a") as f:
        f.write("h3")

        f.write("Plain ordered list:\n")
        f.write(f"{output_matching}\n")

        # f.write("List with control values:\n")
        # f.write(f"{output_matching_with_control}\n")

        f.write("_______________________________________\n")

    print("\nFinished all runs.")
    print(f"Saved results to: {OUTFILE}")
