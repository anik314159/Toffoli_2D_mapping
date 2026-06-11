import numpy as np

optimal_raw = [[1], [2], [2, 3], [3], [4], [4, 5], [4, 6], [6], [5, 7, 6], [7], [8], [7, 9, 9], [7, 9], [10], [11], [9], [12], [10, 13, 13], [10, 14], [14, 14], [11, 15, 14, 14], [15], [16], [13, 17, 17], [17], [18]]

greedy_raw = [[1], [2], [2, 3], [3], [4], [4, 5], [4, 6], [6], [5, 7, 6], [7], [8], [7, 9, 9], [7, 9], [10], [10], [9], [12], [10, 13, 13], [10, 13], [14, 13], [11, 15, 14, 14], [15], [16], [13, 17, 17], [16], [18]]

max_degree_removal = [[1], [2], [2, 3], [3], [4], [4, 4], [4, 5], [6], [5, 6, 6], [7], [8], [7, 8, 7], [7, 8], [10], [9], [9], [12], [10, 12, 11], [10, 11], [14, 12], [11, 14, 12, 13], [12], [16], [13, 16, 14], [15], [18]]
# greedy_raw = max_degree_removal

randomized_greedy = [[1], [2], [2, 3], [3], [4], [4, 5], [4, 6], [6], [5, 7, 6], [7], [8], [7, 9, 9], [7, 9], [10], [11], [9], [12], [10, 13, 13], [10, 14], [14, 14], [11, 15, 14, 14], [15], [16], [13, 17, 17], [17], [18]]
greedy_local_improvement = [[1], [2], [2, 3], [3], [4], [4, 5], [4, 6], [6], [5, 7, 6], [7], [8], [7, 9, 9], [7, 9], [10], [10], [9], [12], [10, 13, 13], [10, 13], [14, 13], [11, 15, 14, 14], [15], [16], [13, 17, 17], [16], [18]]

all_arrs = [greedy_raw,max_degree_removal,randomized_greedy,greedy_local_improvement]
optimal_raw_slashed = [[2], [2], [4, 4], [4], [4], [6, 6], [6, 6], [6], [8, 8, 8], [8], [8], [10, 10, 10], [10, 10], [10], [11], [12], [12], [14, 14, 14], [14, 14], [14, 14], [16, 16, 16, 16], [16], [16], [18, 18, 18], [18], [18], [20, 20, 20, 20, 20], [20], [20, 20], [21], [22, 22], [22], [24, 24, 24, 24, 24], [24], [24, 24], [25], [26, 26, 26, 26], [26, 26], [28, 28, 28, 28, 28], [28], [28], [30, 30, 30, 30, 30], [30], [30], [31], [32, 32], [32, 32], [34, 34, 34], [34, 34, 34], [34, 34, 34], [36, 36, 36, 36, 36], [36, 36, 36], [36], [38, 38, 38], [38], [38, 38], [39]]
min_degree_slashed = [[2], [2], [4, 4], [4], [4], [6, 6], [6, 6], [6], [8, 8, 8], [8], [8], [10, 10, 10], [10, 10], [10], [11], [12], [12], [14, 14, 14], [14, 14], [14, 14], [16, 16, 16, 16], [16], [16], [18, 18, 18], [18], [18], [20, 20, 20, 20, 20], [20], [20, 20], [21], [22, 22], [22], [24, 24, 24, 24, 24], [24], [24, 24], [25], [26, 26, 26, 26], [26, 26], [28, 28, 28, 28, 28], [28], [28], [30, 30, 30, 30, 30], [30], [30], [31], [32, 32], [32, 32], [34, 34, 34], [34, 34, 34], [34, 34, 34], [36, 36, 36, 36, 36], [36, 36, 36], [36], [38, 38, 38], [38], [38, 38], [39]]
max_degree_slashed = [[2], [2], [3, 4], [4], [4], [5, 6], [5, 6], [6], [6, 8, 6], [6], [8], [8, 10, 9], [8, 8], [10], [10], [10], [12], [11, 14, 12], [11, 12], [14, 12], [12, 16, 12, 12], [13], [16], [14, 18, 15], [15], [18], [15, 20, 16, 18, 15], [16], [20, 16], [18], [17, 18], [22], [18, 24, 18, 18, 20], [19], [24, 21], [20], [20, 20, 24, 20], [26, 23], [21, 28, 22, 21, 24], [24], [28], [23, 30, 27, 24, 25], [24], [30], [27], [25, 28], [32, 27], [26, 34, 27], [26, 26, 28], [34, 30, 28], [27, 36, 28, 27, 30], [28, 33, 31], [36], [29, 38, 30], [33], [38, 32], [32]]
min_degree_local = [[2], [2], [4, 4], [4], [4], [6, 6], [6, 6], [6], [8, 8, 8], [8], [8], [10, 10, 10], [10, 10], [10], [11], [12], [12], [14, 14, 14], [14, 14], [14, 14], [16, 16, 16, 16], [16], [16], [18, 18, 18], [18], [18], [20, 20, 20, 20, 20], [20], [20, 20], [21], [22, 22], [22], [24, 24, 24, 24, 24], [24], [24, 24], [25], [26, 26, 26, 26], [26, 26], [28, 28, 28, 28, 28], [28], [28], [30, 30, 30, 30, 30], [30], [30], [31], [32, 32], [32, 32], [34, 34, 34], [34, 34, 34], [34, 34, 34], [36, 36, 36, 36, 36], [36, 36, 36], [36], [38, 38, 38], [38], [38, 38], [39]]
all_arrs_slashed = [min_degree_slashed,max_degree_slashed,min_degree_local]

def evaluate_heuristic(
    optimal_raw,
    heuristic_raw,
    control_min=4,
    use_best_per_control=True,
    heuristic_name="Heuristic",
    print_non_optimal=True,
):
    """
    Evaluate a heuristic result array against exact optimal values.

    Parameters
    ----------
    optimal_raw : list[list[int]]
        Exact optimal packing values.
        Each sublist corresponds to one control value and may contain
        multiple candidate-grid results.

    heuristic_raw : list[list[int]]
        Heuristic packing values with the same structure as optimal_raw.

    control_min : int
        First control value. Default is 4.

    use_best_per_control : bool
        If True:
            compare max value per control.

        If False:
            compare every generated grid value individually.

    heuristic_name : str
        Name used in printed output.

    print_non_optimal : bool
        Whether to print the failed cases.

    Returns
    -------
    summary : dict
        Dictionary containing all evaluation metrics.
    """

    if len(optimal_raw) != len(heuristic_raw):
        raise ValueError(
            f"Outer length mismatch: "
            f"optimal has {len(optimal_raw)}, "
            f"heuristic has {len(heuristic_raw)}"
        )

    records = []

    for idx, (opt_list, heu_list) in enumerate(zip(optimal_raw, heuristic_raw)):
        control = control_min + idx

        if len(opt_list) != len(heu_list):
            raise ValueError(
                f"Length mismatch at control={control}: "
                f"optimal has {len(opt_list)}, "
                f"heuristic has {len(heu_list)}"
            )

        if use_best_per_control:
            opt = max(opt_list)
            heu = max(heu_list)

            gap = opt - heu
            ratio = heu / opt if opt != 0 else 1.0

            records.append({
                "control": control,
                "grid_idx": None,
                "optimal": opt,
                "heuristic": heu,
                "gap": gap,
                "ratio": ratio,
                "matched": gap == 0,
            })

        else:
            for grid_idx, (opt, heu) in enumerate(zip(opt_list, heu_list)):
                gap = opt - heu
                ratio = heu / opt if opt != 0 else 1.0

                records.append({
                    "control": control,
                    "grid_idx": grid_idx,
                    "optimal": opt,
                    "heuristic": heu,
                    "gap": gap,
                    "ratio": ratio,
                    "matched": gap == 0,
                })

    gaps = np.array([r["gap"] for r in records])
    ratios = np.array([r["ratio"] for r in records])

    num_cases = len(records)
    num_matched = int(sum(r["matched"] for r in records))

    summary = {
        "heuristic_name": heuristic_name,
        "use_best_per_control": use_best_per_control,
        "num_cases": num_cases,
        "num_matched": num_matched,
        "match_rate": num_matched / num_cases,
        "average_ratio": float(np.mean(ratios)),
        "minimum_ratio": float(np.min(ratios)),
        "maximum_absolute_gap": int(np.max(gaps)),
        "average_absolute_gap": float(np.mean(gaps)),
        "records": records,
    }

    mode = "best per control" if use_best_per_control else "all generated values"

    print("=" * 70)
    print(f"{heuristic_name} evaluation ({mode})")
    print("=" * 70)

    print("Number of cases:", summary["num_cases"])
    print("Number matched optimal:", summary["num_matched"])
    print("Match rate:", summary["match_rate"])
    print("Average ratio:", summary["average_ratio"])
    print("Minimum ratio:", summary["minimum_ratio"])
    print("Maximum absolute gap:", summary["maximum_absolute_gap"])
    print("Average absolute gap:", summary["average_absolute_gap"])

    if print_non_optimal:
        print("\nNon-optimal cases:")

        found = False

        for r in records:
            if not r["matched"]:
                found = True

                if use_best_per_control:
                    print(
                        f"control={r['control']}, "
                        f"optimal={r['optimal']}, "
                        f"{heuristic_name}={r['heuristic']}, "
                        f"gap={r['gap']}, "
                        f"ratio={r['ratio']:.4f}"
                    )
                else:
                    print(
                        f"control={r['control']}, "
                        f"grid_idx={r['grid_idx']}, "
                        f"optimal={r['optimal']}, "
                        f"{heuristic_name}={r['heuristic']}, "
                        f"gap={r['gap']}, "
                        f"ratio={r['ratio']:.4f}"
                    )

        if not found:
            print("None")

    print()

    return summary


for arr in all_arrs_slashed:
    summary_min_degree = evaluate_heuristic(
    optimal_raw=optimal_raw_slashed,
    heuristic_raw=arr,
    control_min=4,
    use_best_per_control=True,
    heuristic_name="Min-degree MIS"
)