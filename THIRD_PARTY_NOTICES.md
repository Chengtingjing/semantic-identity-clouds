# Third-Party Notices and License Isolation

To maintain clear intellectual-property boundaries, all original auditing protocol implementations authored for **Semantic Identity Clouds** (`run_audit.py`, `program/src/`, `configs/`, and `tables_and_figures/`) are released under the **MIT License** (`LICENSE`), whereas adapted third-party baseline substrates live exclusively under `third_party/` under their original upstream licenses:

1. **RPG (`third_party/RPG/`) — CC BY-NC 4.0**
   - Upstream project: *Generating Long Semantic IDs in Parallel for Recommendation* (Hou et al., KDD 2025).
   - License: **Creative Commons Attribution-NonCommercial 4.0 International (`CC BY-NC 4.0`)**, preserved verbatim in `third_party/RPG/LICENSE.md`.
   - Modifications: Evaluation-time hooks for bounded coordinate version tensors, mask-aware score reductions, path-local replay (`eval_only.py`, `timed_eval.py`, `bootstrap_eval.py`, `analyze_graph_churn.py`, `analyze_collision_regimes.py`), and semantic-ID drift diagnostics were added for non-commercial academic research auditing.

2. **TIGER (`third_party/TIGER/`) — MIT License**
   - Upstream project: PyTorch implementation of *Recommender Systems with Generative Retrieval* (Rajput et al., NeurIPS 2023), Copyright (c) 2025 Vladimir Baikalov.
   - License: **MIT License**, preserved verbatim in `third_party/TIGER/LICENCE`.

3. **External Reference Repositories Acquired Locally via `prepare_assets.py` (Not Redistributed)**
   - **LETTER** (`HonghuiBao2000/LETTER`, Wang et al., CIKM 2024): Downloaded locally from GitHub on demand by `prepare_assets.py` for `E03` cross-substrate evaluation; not redistributed in this repository.
   - **SASRec** (`kang205/SASRec`, Kang & McAuley, ICDM 2018, Apache-2.0): Referenced for collaborative-filtering teacher supervision in `E03` LETTER tokenization.

4. **Public Benchmark Datasets (Not Redistributed)**
   - **Amazon Reviews 2014** (McAuley et al., SIGIR 2015), **MovieLens-1M** (Harper & Konstan, ACM TIIS 2015; see `configs/MovieLens_1M_LICENSE_NOTICE.txt`), and **HetRec 2011 Last.fm** (Cantador et al., RecSys 2011; see `configs/HetRec_LastFM_LICENSE_NOTICE.txt`) prohibit raw or processed user-level dataset redistribution. Only aggregate bin thresholds (`configs/amazon_support_bins.json`), chronological/LOO split protocols (`configs/external_protocols/`), and official download/preparation scripts (`program/src/prepare_assets.py`) are provided.
