# PRISM: Planned Repair and In-Context Synthesis for Task-Aware Tabular Data Quality

PRISM separates documented export normalization from task-aware pipeline selection. It compares a tree prefix, a frozen tabular expert, and an equal-weight blend on development folds, then freezes predictions before opening the assessment labels.

## Recompute the paper's results

From the repository root, run the following with Python 3.10 or newer. The command uses only the standard library and the included score CSVs.

```bash
python3 reproduction/scripts/audit_paper_results.py
```

The audit recomputes the reported comparisons from archived results. Full model replay additionally requires the original dataset versions, grouped split manifests, model checkpoints, and dependencies. The historical runners in `reproduction/scripts/` document the original execution. Some runners depend on server-only prepared inputs, configs, or adapters. This release supports score-level verification with the command above. The verification command above uses none of those dependencies.

## Paper references

| Location | Data and evaluation protocol |
| --- | --- |
| Figure 3, shared-table results | [E1](results/E1). Compare PRISM (`Full_neural_experts`) with Full Prefix (`original_Full`) on matched development-pool holdouts at N=5. PRISM improves 19 of 20 endpoint means. Across the 51 regression task–seed pairs, the average relative RMSE reduction is 12.29%. The historical Raw and Standard comparison uses a separate set of test records. The shared-table classification rerun uses four-estimator TabPFN. |
| Table 4 and Table 6, system comparison and internal control | [E2](results/E2). Table 4 at N=5 reports clean regression and composite export-stress classification. Table 6 reports the clean-regression comparison with the tree-only Old Full. On German Credit the system scores 0.792 AUC against 0.580 for Standard, a 21.16 pp gain using unrounded scores. Direct normalized TabICL matches the full system's AUC on all 12 table–seed pairs in that export-stress panel. |
| Table 5, error injection | [Four-table score export](results/E3/paper_injection_per_seed.csv). In this file, `ours` is the tree-only predecessor. Table 5 displays Diamonds at 20% training corruption. The 180-condition summary pools all four tables, five error types, three rates, and three seeds. The [detection export](results/E3/paper_detection_per_seed.csv) supports the missingness and outlier F1 summaries. |
| Figure 4, tree-policy sensitivity | [E4](results/E4). The archived full tree policy is compared with first non-Raw (`without_fusion`), the restricted pool (`without_lm`), and removal of native interactions (`without_native_expert`). Whiskers show the sample SD of three paired differences. The [contract audit](results/E4/export_contract_per_seed.csv) and [six prompt conditions](results/E4/paper_prompt_per_seed.csv) have separate files. |
| Figure 5, transfer evaluation | [E5](results/E5). Telco compares methods on three matched test splits. Retinopathy reports PRISM's 0.819 AUC on a fixed 230-row final cohort. The archived Retinopathy baseline scores refer to development CV. The same release includes three runs each for Seoul Bike (349.4 ± 7.6 RMSE) and Garment Productivity (0.141 ± 0.000 RMSE). |
| Table 7, planner scale | [E6](results/E6). Validity pools four pressure datasets. The RMSE column covers the Core Pressure `cpu_act` task. |
| Figure 6, cost | [E7](results/E7). Tokens include input and output. GPU times cover recorded generation and neural conditioning for PRISM, and generation for LLM-FE. The records do not contain end-to-end PRISM wall times for these cases. |

## Prompt and schema checks in Section 5.5

The six conditions use the completed November 19 evaluation. The Bank Marketing means range from 0.772849 to 0.776724 AUC with zero fallbacks. Diamonds reports 712.3 ± 97.7 RMSE in all six conditions. The [order intervention records](results/E4/paper_order_intervention.csv) indicate whether a legal nonidentity permutation existed in each run. One of six runs was applicable, and its primary predictions were unchanged.

## Implementation and data

- [System source and version manifest](system/)
- [Historical runner scripts and configurations](reproduction/)
- [Experiment provenance](results/PROVENANCE.json)
- Public source tables come from [OpenML](https://www.openml.org/) and the [UCI Machine Learning Repository](https://archive.ics.uci.edu/). Model checkpoints and third-party datasets remain subject to their upstream terms.
