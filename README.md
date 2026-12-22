# Semantic Identity Clouds: Auditing Multi-Coordinate Semantic IDs in Learned Retrieval Indexes

Official reproducibility package and auditing framework for the **KDD 2027 Research Track** paper:

> **Semantic Identity Clouds: Auditing Multi-Coordinate Semantic IDs in Learned Retrieval Indexes**  
> Hengyi Yuan, Zesheng Cheng, and Hongyu Yuan  
> *Proceedings of the 33rd ACM SIGKDD Conference on Knowledge Discovery and Data Mining (KDD '27), August 1–5, 2027, San Jose, CA, USA.*

---

## Overview

Generative recommenders increasingly treat discrete semantic IDs as learned retrieval-index keys. Once an item is assigned multiple retrievable coordinates, however, a positive gain over a single-coordinate static map becomes under-identified (**identity confounding**): it may reflect genuine facet grounding, extra coordinate capacity under max pooling, local interaction context, or high-support graph hubness.

**Semantic Identity Clouds** decouples *catalog identity* $i \in \mathcal{I}$ from its bounded cloud $C_i$ of $m_i \le M$ distinct valid semantic coordinates and provides:
1. **Auditable multi-coordinate index hooks** with explicit valid-slot masking ($m_i \le M$) and pre-commit cross-item collision rejection.
2. **Matched counterfactual controls** (in-context random, global random, support-matched random, and single-digit edit-geometry + static-indegree matched controls) paired with **100,000-draw user-clustered bootstrap** inference.
3. **Path-local decomposition** ($\Delta_{\mathrm{score}}, \Delta_{\mathrm{graph}}, I$), **$3 \times 3$ popularity-by-incoming-support stratification**, fixed-denominator **catalog coverage**, and **five-rung Cloud-Claim Protocol** rules across parallel quantized indexes (**RPG**), constrained autoregressive decoders (**TIGER**, **LETTER**), and jointly trained straight-through PQ recommenders.

---

## Repository Structure

```text
semantic-identity-clouds/
├── run_audit.py                        # Unified CLI entry point for all audit stages & hash checks
├── requirements.txt                    # Python package dependencies
├── LICENSE                             # MIT License for original Semantic Identity Clouds code
├── THIRD_PARTY_NOTICES.md              # License isolation for third_party/{RPG,TIGER} & datasets
├── CITATION.cff                        # Citation metadata
├── configs/
│   ├── sha256_manifest.json            # SHA-256 prefixes for SID caches & 150-epoch RPG checkpoints (Table 11)
│   ├── amazon_support_bins.json        # Train-only popularity & incoming-support bin thresholds (0 member IDs)
│   ├── e11_external_protocols.csv      # MovieLens-1M & HetRec Last.fm LOO / temporal / catalog-scale protocols
│   └── external_protocols/             # 8 JSON split specifications for external domains
├── program/
│   └── src/                            # Core audit protocol, matched controls, and E01–E13 / E15–E16 runners
├── third_party/
│   ├── RPG/                            # RPG backbone + identity-cloud evaluation hooks (CC BY-NC 4.0)
│   └── TIGER/                          # TIGER backbone for prefix-trie beam auditing (MIT)
└── tables_and_figures/
    ├── PAPER_TABLES.md                 # Mapping from paper Tables 1–14 & Figures 1–3 to aggregated CSVs
    ├── generate_paper_figures.py       # Reproduces vector PDFs for Figures 1, 2, and 3
    └── csv/                            # Aggregated, privacy-safe summary CSV tables
```

---

## Quick Start

### 1. Environment Setup

```bash
python -m venv .venv
# Linux / macOS:
source .venv/bin/activate
# Windows PowerShell:
# .\.venv\Scripts\Activate.ps1

pip install -r requirements.txt
```

### 2. List All Registered Audit Stages

```bash
python run_audit.py --list
```

### 3. Reproduce Figures 1–3 Immediately (No GPU or Raw Data Required)

```bash
python run_audit.py --plot-figures
```

Vector PDFs (`fig1_framework_overview.pdf`, `fig2_geometry_matched_forest.pdf`, `fig3_path_beam_decomposition.pdf`) are written to `tables_and_figures/output/`.

### 4. Run the Known-Signal Positive & Negative Synthetic Audit (Table 3, `E04`)

`e04_known_signal.py` is completely self-contained and verifies detection power ($\alpha \in \{0, 0.25, 0.50, 0.75, 1.00\}$) and false-promotion control ($0/32$ no-signal worlds) on CPU:

```bash
python run_audit.py --run e04_known_signal
```

---

## Full Benchmark Reproduction (RPG, TIGER, LETTER, External Domains)

In accordance with dataset redistribution licenses and API terms of service, raw datasets, commercial embedding dumps, and per-user prediction vectors are not bundled in this repository.

1. **Amazon Reviews 2014 (`Beauty`, `Toys_and_Games`, `Sports_and_Outdoors`, `CDs_and_Vinyl`)**:
   - Prepare the four public 5-core categories following `third_party/RPG/README.md` (using `OPENAI_API_KEY` in your environment if regenerating `text-embedding-3-large` embeddings from scratch), placing processed caches under `third_party/RPG/cache/AmazonReviews2014/<Category>/processed/` and 150-epoch checkpoints (seeds `2024`, `2025`, `2026`) under `third_party/RPG/ckpt/`.
   - Verify cache and checkpoint bindings against Appendix Table 11:
     ```bash
     python run_audit.py --check-hashes
     ```

2. **Official Three-Seed Export & User-Clustered Bootstrap (`E01`, Table 2 & Table 12)**:
   ```bash
   python run_audit.py --run e01_export
   python run_audit.py --run e01_bootstrap -- --bootstrap-samples 100000
   ```

3. **Strict Variable Cloud-Size, Aggregation, Geometry, Digit, Construction & Path Audits (`E02`, `E05`–`E10`, `E12`)**:
   ```bash
   python run_audit.py --run e02_matrix -- --seed 2024
   python run_audit.py --run e05_geometry -- --seed 2024
   python run_audit.py --run e06_constructions -- --seed 2024
   python run_audit.py --run e07_positions -- --seed 2024
   python run_audit.py --run e08_paths -- --seed 2024
   python run_audit.py --run e10_learned_pool -- --seed 2024
   python run_audit.py --run e12_tail_coverage
   ```

4. **External Domains (`MovieLens-1M` & `HetRec Last.fm`, `E11`, Table 13)**:
   ```bash
   python run_audit.py --run prepare_assets -- --assets-root ./assets --results-root ./results/assets --local-root ./third_party
   python run_audit.py --run e11_external_domains -- --seed 2024
   ```

5. **Constrained Autoregressive Decoders (`E03`: TIGER & LETTER), Joint Learning (`E13`, Table 8), Serving (`E15`, Tables 9 & 14), and Donor Caps (`E16`)**:
   ```bash
   python run_audit.py --run e03_tiger_positions
   python run_audit.py --run e13_joint_training -- --seed 2024
   python run_audit.py --run e13_rank_change
   python run_audit.py --run e15_serving -- --seed 2024
   python run_audit.py --run e16_donor_caps -- --seed 2024
   ```

---

## License & Attribution

- Original **Semantic Identity Clouds** auditing code, statistical protocols, configurations, and plotting scripts are licensed under the **[MIT License](LICENSE)**.
- Adapted baseline substrates under `third_party/` remain under their original upstream licenses (`third_party/RPG` under **CC BY-NC 4.0**; `third_party/TIGER` under **MIT**). See **[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)** for full details.

## Citation

```bibtex
@inproceedings{yuan2027semantic,
  author    = {Yuan, Hengyi and Cheng, Zesheng and Yuan, Hongyu},
  title     = {Semantic Identity Clouds: Auditing Multi-Coordinate Semantic IDs in Learned Retrieval Indexes},
  booktitle = {Proceedings of the 33rd ACM SIGKDD Conference on Knowledge Discovery and Data Mining (KDD '27)},
  year      = {2027}
}
```
