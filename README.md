# PREDICTING or Processing

Foundational quantitative AI research infrastructure for **PREDICTING or Processing** — starting with COMEX Gold Futures (`GC`) on `GLBX.MDP3` via Databento.

## Research Preview (GitHub-Hosted Artifacts)

- **Living Research Progress Log (Paper Notes):** [PROGRESS.md](PROGRESS.md)
- **Initial Research Report:** [reports/gc_initial_research_report.md](reports/gc_initial_research_report.md)
- **Adaptive Learning Report (Cloud-Only):** [reports/adaptive_learning_report.md](reports/adaptive_learning_report.md)
- **2001–2026 Aging & Game-Engine Report:** [reports/aging_2001_2026_report.md](reports/aging_2001_2026_report.md)
- **Machine-Readable Summary:** [reports/gc_foundation_summary.json](reports/gc_foundation_summary.json)
- **Experiment Ledger:** [experiments/registry.jsonl](experiments/registry.jsonl) and [experiments/runs/](experiments/runs/)
- **Dataset Manifest (GCS Migration):** [datasets/manifests/gc_20261113_20261228_manifest.json](datasets/manifests/gc_20261113_20261228_manifest.json)
- **Cloud-Only Colab Notebooks:** [notebooks/colab/adaptive_learning.ipynb](notebooks/colab/adaptive_learning.ipynb) and [notebooks/gc_foundation_colab.ipynb](notebooks/gc_foundation_colab.ipynb)
- **Cloud Execution & Migration Scripts:** [cloud/migrate_to_gcs.ps1](cloud/migrate_to_gcs.ps1), [cloud/run_gcp_vertex_job.ps1](cloud/run_gcp_vertex_job.ps1), and [cloud/Dockerfile](cloud/Dockerfile)

> **Cloud-Only Execution Policy:** All data processing, training, backtesting, and optimization MUST execute on cloud runtimes (Google Colab / Google Cloud) reading directly from Google Cloud Storage (`gs://BUCKET/...`). Raw market data (`data/raw/`, `data/processed/`, `*.parquet`, `*.dbn*`) and `.env` secrets are excluded from git via `.gitignore`.

## Local Setup

1. Create `.env` from `.env.example` and set `DATABENTO_API_KEY`.
2. Sync dependencies:
   ```powershell
   uv sync --extra dev
   ```
3. Run tests:
   ```powershell
   uv run pytest -v
   ```
4. Run the GC foundational pipeline:
   ```powershell
   uv run python -m pop.pipelines.gc_foundation
   ```
