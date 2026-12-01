"""Recompute published PRISM comparisons from the public CSVs (Python 3.10+)."""
from collections import Counter, defaultdict
import csv
from math import isclose
from pathlib import Path
from statistics import mean, stdev

RESULTS = Path(__file__).resolve().parents[2] / "results"
MAIN_SEEDS = {42, 123, 456}
SHARED_SEEDS = {20261006, 20261007, 20261008}
TOLERANCE = 1e-12


def read_csv(path):
    with (RESULTS / path).open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def insert_score(grouped, key, seed, score):
    if seed in grouped[key]:
        raise ValueError(f"Duplicate score for {key}, seed {seed}")
    grouped[key][seed] = float(score)


def pair(scores, other, seeds):
    if set(scores) != seeds or set(other) != seeds:
        raise ValueError("Incomplete or unmatched seed records")
    return [(scores[seed], other[seed]) for seed in sorted(seeds)]


def shared_table():
    grouped = defaultdict(dict)
    methods = ("Full_neural_experts", "original_Full")
    for row in read_csv("E1/frozen_prism_per_seed.csv"):
        if row["N"] != "5" or row["method"] not in methods:
            continue
        endpoint, tag_seed = row["source"].rsplit("__", 1)
        seed = int(row["seed"])
        if seed != int(tag_seed):
            raise ValueError(f"Inconsistent E1 seed in {row['source']}")
        metric = "auc" if row["task"] == "classification" else "rmse"
        insert_score(grouped, (endpoint, metric, row["method"]), seed, row[metric])

    endpoints = sorted({(endpoint, metric) for endpoint, metric, _ in grouped})
    counts = Counter()
    changes = defaultdict(list)
    split_changes = defaultdict(list)
    print("Figure 3 | endpoint effects (positive favors PRISM)")
    for endpoint, metric in endpoints:
        ours = grouped[endpoint, metric, methods[0]]
        prefix = grouped[endpoint, metric, methods[1]]
        pairs = pair(ours, prefix, SHARED_SEEDS)
        a, b = mean(ours.values()), mean(prefix.values())
        effect = 100 * (a - b if metric == "auc" else 1 - a / b)
        counts[metric] += effect > 0
        for seed, (current, baseline) in zip(sorted(SHARED_SEEDS), pairs):
            gain = 100 * (current - baseline if metric == "auc" else 1 - current / baseline)
            changes[metric].append(gain)
            split_changes[seed, metric].append(gain)
        print(f"  {endpoint:34} {metric:4} {effect:+6.2f}")
    reg = changes["rmse"]
    wins = sum(gain > TOLERANCE for gain in reg)
    ties = sum(abs(gain) <= TOLERANCE for gain in reg)
    print(f"  {sum(counts.values())}/{len(endpoints)} improved endpoint means")
    print(f"  AUC: {mean(changes['auc']):+.2f} pp over {len(changes['auc'])} pairs")
    print(f"  RMSE: {mean(reg):.2f}% reduction over {len(reg)} pairs "
          f"({wins} better, {ties} tied, {len(reg)-wins-ties} worse)")
    for seed in sorted(SHARED_SEEDS):
        print(f"  Seed {seed}: {mean(split_changes[seed, 'auc']):+.2f} pp AUC; "
              f"{mean(split_changes[seed, 'rmse']):.2f}% relative RMSE reduction")



def system_comparison():
    print("Table 4 | N=5 external comparison")
    for condition, metric in (("clean_regression", "rmse"), ("composite_corruption", "auc")):
        per_seed = defaultdict(dict)
        for row in read_csv(f"E2/{condition}_per_seed.csv"):
            if row["budget"] == "5" and row["metric"] == metric:
                insert_score(per_seed, (row["dataset"], row["method"]),
                             int(row["seed"]), row["value"])
        stored = {
            (row["dataset"], row["method"]): row
            for row in read_csv(f"E2/{condition}_summary.csv")
            if row["budget"] == "5" and row["metric"] == metric
        }
        if per_seed.keys() != stored.keys():
            raise ValueError(f"Inconsistent E2 summaries for {condition}")
        results = defaultdict(list)
        for (dataset, method), scores in sorted(per_seed.items()):
            if set(scores) != MAIN_SEEDS:
                raise ValueError(f"Incomplete E2 seeds for {dataset} / {method}")
            avg, sd = mean(scores.values()), stdev(scores.values())
            reference = stored[dataset, method]
            if not (isclose(avg, float(reference["mean"]), abs_tol=TOLERANCE)
                    and isclose(sd, float(reference["sd"]), abs_tol=TOLERANCE)):
                raise ValueError(f"E2 summary discrepancy for {dataset} / {method}")
            if method == "old_Full":
                continue
            results[dataset].append((method, avg))
            scale = {"Ailerons": 1e4, "houses": 1e-4}.get(dataset, 1)
            precision = 1 if dataset == "diamonds" else 3
            print(f"  {dataset:15} {method:24} "
                  f"{avg*scale:.{precision}f} ± {sd*scale:.{precision}f}")
        for dataset, methods in results.items():
            others = [m for m in methods if m[0] != "ours"]
            best = (min if metric == "rmse" else max)(others, key=lambda m: m[1])
            ours = dict(methods)["ours"]
            if dataset == "german_credit":
                print(f"  German Credit gain over {best[0]}: {100*(ours-best[1]):.2f} pp")


def controlled_injection():
    scores = defaultdict(dict)
    tallies = Counter()
    for row in read_csv("E3/paper_injection_per_seed.csv"):
        value = float(row["value"])
        if row["dataset"] == "diamonds" and float(row["rate"]) == .2:
            insert_score(scores, (row["error"], row["method"]), int(row["seed"]), value)
        if row["method"] == "ours":
            delta = value - float(row["raw_value"])
            gain = delta if row["metric"] == "auc" else -delta
            outcome = "tie" if abs(gain) <= TOLERANCE else ("win" if gain > 0 else "loss")
            tallies[outcome] += 1
    print("Table 5 | Tree-only predecessor ('ours') and other methods")
    for (error, method), group in sorted(scores.items()):
        if set(group) != MAIN_SEEDS:
            raise ValueError(f"Incomplete E3 seeds for {error} / {method}")
        print(f"  {error:10} {method:18} {mean(group.values()):.1f} ± {stdev(group.values()):.1f}")
    print(f"  Predecessor vs. corrupted Raw: {tallies['win']} wins, "
          f"{tallies['tie']} ties, {tallies['loss']} losses")


def tree_policy():
    grouped = defaultdict(dict)
    for row in read_csv("E4/ablation_per_seed.csv"):
        if row["predictor"] == "xgboost" and row["budget"] == "10":
            key = row["dataset"], row["metric"], row["variant"]
            insert_score(grouped, key, int(row["seed"]), row["value"])

    comparisons = [("german_credit", "auc", "without_fusion"),
                   ("default_credit", "auc", "without_fusion")]
    comparisons.extend(("default_credit", metric, variant)
                       for metric in ("auc", "f1")
                       for variant in ("without_lm", "without_native_expert"))
    print("Figure 4 | mean difference ± sample SD (pp)")
    for dataset, metric, variant in comparisons:
        full = grouped[dataset, metric, "full"]
        control = grouped[dataset, metric, variant]
        changes = [100 * (a - b) for a, b in pair(full, control, MAIN_SEEDS)]
        print(f"  {dataset:14} {metric:3} {variant:22} "
              f"{mean(changes):+.2f} ± {stdev(changes):.2f}")


def transfer():
    telco = defaultdict(dict)
    for row in read_csv("E5/historical_baselines_per_seed.csv"):
        if (row["dataset"], row["phase"], row["metric"]) == (
            "telco_churn", "historical_final_test", "auc"
        ):
            insert_score(telco, row["method"], int(row["seed"]), row["value"])

    current = defaultdict(dict)
    regression = defaultdict(dict)
    for row in read_csv("E5/frozen_prism_per_seed.csv"):
        if row["method"] == "current_Full" and row["status"] == "passed":
            if row["task"] == "regression":
                insert_score(regression, row["dataset"], int(row["seed"]), row["rmse"])
            else:
                insert_score(current, row["dataset"], int(row["seed"]), row["auc"])
    telco["PRISM"] = current["telco_churn"]
    print("Figure 5(a) | Telco, matched test ROC-AUC")
    for method, scores in sorted(telco.items()):
        if set(scores) != MAIN_SEEDS:
            raise ValueError(f"Incomplete Telco seeds for {method}")
        print(f"  {method:13} {mean(scores.values()):.3f} ± {stdev(scores.values()):.3f}")
    scores = current["retinopathy"]
    if set(scores) != MAIN_SEEDS:
        raise ValueError("Incomplete Retinopathy seeds")
    print(f"Figure 5(b) | Retinopathy, PRISM on fixed cohort: "
          f"{mean(scores.values()):.3f} ± {stdev(scores.values()):.3f} ROC-AUC")


    for dataset, precision, expected in (
        ("seoul_bike", 1, (349.4, 7.6)),
        ("garment_productivity", 3, (.141, .000)),
    ):
        group = regression[dataset]
        if set(group) != MAIN_SEEDS:
            raise ValueError(f"Incomplete transfer regression: {dataset}")
        avg, sd = mean(group.values()), stdev(group.values())
        if (round(avg, precision), round(sd, precision)) != expected:
            raise ValueError(f"Unexpected transfer result: {dataset}")
        print(f"Section 5.6 | {dataset}: {avg:.{precision}f} ± {sd:.{precision}f} RMSE")


def normalized_comparison():
    arms = defaultdict(dict)
    for r in read_csv("E2/composite_diagnostics_per_seed.csv"):
        insert_score(arms, (r["source"], r["method"]), int(r["seed"]), r["auc"])
    datasets = {source for source, _ in arms}
    if len(datasets) != 4:
        raise ValueError("Expected four export-stress datasets")
    for dataset in sorted(datasets):
        direct = arms[dataset, "direct_neural_reference"]
        full = arms[dataset, "Full_neural_experts"]
        if any(abs(a-b) > TOLERANCE for a, b in pair(direct, full, MAIN_SEEDS)):
            raise ValueError(f"Direct TabICL and PRISM mismatch: {dataset}")
    print("Section 5.5 | direct TabICL and PRISM AUC match on 12 paired assessments")
    print("  German Credit tree / blend / full:",
          [round(mean(arms["german_credit", m].values()), 3)
           for m in ("original_Full", "fixed_blend_reference", "Full_neural_experts")])


def secondary_ablations():
    groups = defaultdict(dict)
    fallbacks = Counter()
    for row in read_csv("E4/paper_prompt_per_seed.csv"):
        key = row["dataset"], row["metric"], row["variant"]
        insert_score(groups, key, int(row["seed"]), row["value"])
        fallbacks[key] += row["status"] == "fallback"
    print("Section 5.5 | six November 19 prompt conditions")
    for key, values in sorted(groups.items()):
        if set(values) != MAIN_SEEDS or fallbacks[key]:
            raise ValueError(f"Incomplete or failed prompt result: {key}")
        print(f"  {' '.join(key)}: {mean(values.values()):.6f} ± "
              f"{stdev(values.values()):.6f}; {fallbacks[key]} fallbacks")
    bank = [mean(scores.values()) for (ds, _, _), scores in groups.items()
            if ds == "bank_marketing"]
    spread = max(bank) - min(bank)
    if len(bank) != 6 or (round(min(bank), 3), round(max(bank), 3), round(spread, 3)) != (.773, .777, .004):
        raise ValueError("Unexpected six-condition Bank Marketing AUC range")
    print(f"  Bank Marketing range: {spread:.6f} AUC ({min(bank):.3f}–{max(bank):.3f})")
    diamonds = [scores for (ds, _, _), scores in groups.items() if ds == "diamonds"]
    if len(diamonds) != 6 or any((round(mean(v.values()), 1), round(stdev(v.values()), 1))
                                  != (712.3, 97.7) for v in diamonds):
        raise ValueError("Unexpected six-condition Diamonds RMSE")
    order = read_csv("E4/paper_order_intervention.csv")
    applicable = sum(r["applicable"] == "True" for r in order)
    changed = sum(r["primary_predictions_changed"] == "True" for r in order)
    if len(order) != 6 or applicable != 1 or changed:
        raise ValueError("Unexpected randomized-order intervention outcome")
    print(f"  Order intervention: {applicable}/{len(order)} applicable; {changed} prediction changes")
    print("Section 5.5 | four-source contract audit")
    groups = defaultdict(dict)
    for row in read_csv("E4/export_contract_per_seed.csv"):
        metric = "auc" if row["task"] == "classification" else "rmse"
        insert_score(groups, (row["source"], row["method"], metric),
                     int(row["seed"]), row[metric])
    for key, values in sorted(groups.items()):
        if set(values) != MAIN_SEEDS:
            raise ValueError(f"Incomplete contract result: {key}")
        print(f"  {' '.join(key)}: {mean(values.values()):.6f}")


def planner_scale():
    grouped = defaultdict(list)
    for row in read_csv("E6/scale_quantization_per_seed.csv"):
        grouped[row["condition"]].append(float(row["value"]))
    print("Table 7 | Core Pressure RMSE and validity")
    quality = read_csv("E6/proposal_quality.csv")
    costs = {row["condition"]: row for row in read_csv("E6/condition_costs.csv")}
    for row in read_csv("E6/scale_quantization_summary.csv"):
        condition = row["condition"]
        values = grouped[condition]
        if len(values) != 3 or not (
            isclose(mean(values), float(row["mean"]), abs_tol=TOLERANCE)
            and isclose(stdev(values), float(row["sd"]), abs_tol=TOLERANCE)
        ):
            raise ValueError(f"Unexpected E6 summary: {condition}")
        proposals = [x for x in quality if x["condition"] == condition]
        valid = sum(int(x["executable_proposals"]) for x in proposals)
        total = sum(int(x["logical_proposals"]) for x in proposals)
        if total != 120:
            raise ValueError(f"Incomplete E6 proposal records: {condition}")
        seconds = float(costs[condition]["fixed_gpu_timing_unit_mean_seconds"])
        gib = int(costs[condition]["peak_allocated_bytes"]) / 2**30
        print(f"  {condition:21} {mean(values):.4f} ± {stdev(values):.4f}; "
              f"{valid}/{total}; {gib:.1f} GiB; {seconds:.0f} s")


def costs():
    rows = {(r["dataset"], r["method"]): r for r in read_csv("E7/quality_cost_summary.csv")
            if r["scope"] == "dataset"}
    print("Figure 6 | tokens and recorded GPU stages")
    for dataset in ("qsar-biodeg", "cpu_act", "houses"):
        ours, llmfe = rows[dataset, "ours"], rows[dataset, "llmfe"]
        a, b = [
            sum(float(row[k]) for k in ("input_tokens_mean", "output_tokens_mean"))
            for row in (ours, llmfe)
        ]
        t, c, u = [float(row[k]) for row, k in
                   ((ours, "lm_generation_seconds_mean"), (ours, "expert_seconds_mean"),
                    (llmfe, "lm_generation_seconds_mean"))]
        print(f"  {dataset:12} {a/1000:.1f}k vs {b/1000:.1f}k tokens "
              f"({100*(1-a/b):.1f}% reduction); {t+c:.0f}s vs {u:.0f}s")


if __name__ == "__main__":
    shared_table()
    system_comparison()
    controlled_injection()
    normalized_comparison()
    secondary_ablations()
    tree_policy()
    transfer()
    planner_scale()
    costs()
