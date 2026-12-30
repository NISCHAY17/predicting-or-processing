# PREDICTING or Processing

Foundational quantitative AI research infrastructure for **PREDICTING or Processing** — starting with COMEX Gold Futures (`GC`) on `GLBX.MDP3` via Databento.

## Research Preview (GitHub-Hosted Artifacts)

- **Initial Research Report:** [reports/gc_initial_research_report.md](reports/gc_initial_research_report.md)
- **Machine-Readable Summary:** [reports/gc_foundation_summary.json](reports/gc_foundation_summary.json)
- **Experiment Ledger:** [experiments/registry.jsonl](experiments/registry.jsonl) and [experiments/runs/](experiments/runs/)
- **Google Colab Notebook:** [notebooks/gc_foundation_colab.ipynb](notebooks/gc_foundation_colab.ipynb)

> Raw market data (`data/raw/`, `data/processed/`, `*.parquet`, `*.dbn*`) and `.env` secrets are excluded from git via `.gitignore`.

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
