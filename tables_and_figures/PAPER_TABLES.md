# Aggregated Paper Tables & Figure Source Data

This directory contains aggregated, privacy-safe summary CSV files corresponding to the tables and figures in **Semantic Identity Clouds: Auditing Multi-Coordinate Semantic IDs in Learned Retrieval Indexes** (KDD '27). No raw user histories, member IDs, or per-user prediction vectors are redistributed.

## Mapping to Camera-Ready Paper

| Paper Artifact | CSV Source File | Experiment Stage |
|---|---|---|
| **Table 1** (Amazon benchmarks & official RPG budgets) | `csv/02_amazon.csv` | Official Setup |
| **Table 2** (Official three-seed RPG audit & user-clustered CIs) | `csv/03_three_seed.csv` | `E01` |
| **Figure 2** (Strict geometry- & static-indegree-matched forest plot) | `csv/fig01_geometry.csv` | `E05` |
| **Table 3** (Known-signal positive & negative synthetic audit) | `csv/04_known_signal.csv` | `E04` |
| **Table 4** (Strict collision-free cloud-size sweep $M\in\{2,4,8\}$) | `csv/05_cloud_size.csv` | `E02` |
| **Table 5** (All-digit OPQ/PQ single-digit & random-digit sweep) | `csv/06_positions.csv` | `E07` |
| **Table 6** (Four train-only coordinate constructions at native beam) | `csv/07_allocations.csv` | `E06` |
| **Figure 3** (Path-local Recall@10 decomposition across beam scales) | `csv/e08_156_runs.csv` & `csv/08_paths.csv` | `E08` |
| **Table 7** ($3\times 3$ target-support stratification & catalog coverage) | `csv/09_tail.csv` | `E12` |
| **Table 8** (Joint differentiable PQ + RPG + gate & within-ckpt toggle) | `csv/10_joint_training.csv` | `E13` |
| **Table 9** (Paired GPU memory, graph build, and evaluation timing) | `csv/11_costs.csv` | `E15` |
| **Table 10** (Appendix A: Official 3-seed replay vs. strict comparison) | `csv/01_design.csv` | `E01` / `E02` |
| **Table 11** (Appendix A: SHA-256 prefixes for SID caches & checkpoints) | `csv/12_cache_ids.csv` & `../configs/sha256_manifest.json` | Reproducibility Manifest |
| **Table 12** (Appendix B: Per-seed breakdown underlying Table 2) | `csv/13_seeds.csv` | `E01` |

## Regenerating Figures 1–3

```bash
python tables_and_figures/generate_paper_figures.py
```

Vector PDFs and preview PNGs are written to `tables_and_figures/output/`.
