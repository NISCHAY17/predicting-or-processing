# Adaptive Outcome-Driven Learning Report — COMEX Gold Futures (`GC`)

**Project:** PREDICTING or Processing  
**Status:** `AWAITING_CLOUD_EXECUTION` *(no metrics fabricated; no local research compute executed)*  
**Compliance Mode:** `CLOUD-ONLY EXECUTION`  

---

## 1. Execution Status & Cloud Blockers

Per the **Cloud-Only Execution Directive**, zero Python research scripts, Pandas/Polars/NumPy/ML workloads, or Databento API calls were executed on the local workstation. Two environment blockers prevented immediate autonomous cloud dispatch:

1. **Colab MCP Not Connected:** No Google Colab MCP server or plugin is currently attached to this session.
2. **`gcloud` OAuth Token Expired:** `gcloud storage buckets list --project=nidal-dev-66b40` failed with:
   > `Reauthentication failed. cannot prompt during non-interactive execution. Please run: gcloud auth login`

As required, failure was reported directly and **no silent fallback to local execution** occurred.

---

## 2. Canonical Dataset Manifest (Pending GCS Migration)

All existing cached Databento `GC.FUT` (`GLBX.MDP3`, `ohlcv-1m`, `2026-11-13` – `2026-12-28`, original cost `$0.5266`) files have been hashed locally (OS file utility only; zero Python data inspection) and indexed in [gc_20261113_20261228_manifest.json](file:///c:/Users/anujd/OneDrive/Documents/research/PREDICTING%20or%20Processing/datasets/manifests/gc_20261113_20261228_manifest.json):

| File | Target GCS Path | Size (bytes) | SHA-256 |
|---|---|---:|---|
| `gc_fut_ohlcv1m_20261113_20261228.dbn.zst` | `gs://BUCKET/datasets/raw/...` | `2,087,076` | `4EFB4A8CD3DA0F44DCF055BD83C89F1C9A6C47671E6C0B06133A04C08AE4CEA6` |
| `gc_fut_raw_1m.parquet` | `gs://BUCKET/datasets/raw/...` | `1,761,064` | `A80756D88EF83F01D9F2179543E160350A00654E81CA1608B0D632AD763658E9` |
| `gc_1m_continuous.parquet` | `gs://BUCKET/datasets/processed/...` | `854,089` | `32E9A413B0E0702870D981ACA22FAB0C23F3B6891B6FCC06DF1D3653678156A5` |
| `gc_1m_features.parquet` | `gs://BUCKET/datasets/processed/...` | `4,578,453` | `ABF68376B12A7B8E9ED9AEC9FEA199FBDAC41CF335663A10F0F3496207F9EAC0` |

Databento will **not** be called by the adaptive learning engine.

---

## 3. Implemented Architecture

### Independent Horizons (`15m` and `60m`)
Both learners maintain isolated reward engines, replay buffers, LinUCB contextual bandits, update schedulers, champion lineages, and GCS artifact prefixes (`experiments/15m/`, `experiments/60m/`, `replay_buffers/15m/`, `replay_buffers/60m/`).

### Delivered Modules

| Deliverable | Responsibility |
|---|---|
| [reward_engine.py](file:///c:/Users/anujd/OneDrive/Documents/research/PREDICTING%20or%20Processing/feedback/reward_engine.py) | `PredictionOutcomeRecord` schema, Brier/Log-Loss/Huber/Pinball scoring, 10-bin ECE, baseline-relative rewards, anti-leakage maturity timestamp check. |
| [replay_buffer.py](file:///c:/Users/anujd/OneDrive/Documents/research/PREDICTING%20or%20Processing/feedback/replay_buffer.py) | Pending immature queue, `mature_due(...)` gate, append-only matured buffer preserving wins & failures, recency/failure-weighted batch sampling, GCS JSONL persistence. |
| [ttm_trainer.py](file:///c:/Users/anujd/OneDrive/Documents/research/PREDICTING%20or%20Processing/learning/ttm_trainer.py) | IBM Granite TimeSeries TTM-R2 (`ibm-granite/granite-timeseries-ttm-r2`, `512-96-r2`) causal window builder, Huber trajectory+cumulative fine-tuning, GCS weights + optimizer checkpointing. |
| [chronos_benchmark.py](file:///c:/Users/anujd/OneDrive/Documents/research/PREDICTING%20or%20Processing/learning/chronos_benchmark.py) | Frozen Amazon Chronos-3 Tiny (`amazon/chronos-3-tiny`) zero-shot probabilistic quantile benchmark on roll-free cumulative log returns. |
| [xgb_model.py](file:///c:/Users/anujd/OneDrive/Documents/research/PREDICTING%20or%20Processing/learning/xgb_model.py) | Nonlinear XGBoost classifier (binary logistic) + pseudo-Huber regressor benchmark with GCS serialization. |
| [baselines.py](file:///c:/Users/anujd/OneDrive/Documents/research/PREDICTING%20or%20Processing/learning/baselines.py) | Unified `ForecastOutput` contract with `ClimatologyLearner`, `LogisticBaselineLearner`, `RidgeBaselineLearner`, and `LogisticRidgePairLearner`. |
| [contextual_bandit.py](file:///c:/Users/anujd/OneDrive/Documents/research/PREDICTING%20or%20Processing/learning/contextual_bandit.py) | Disjoint `LinUCBBandit` over causal 10-dim Globex regime context, updated strictly on matured relative rewards, serialized to GCS. |
| [champion_challenger.py](file:///c:/Users/anujd/OneDrive/Documents/research/PREDICTING%20or%20Processing/learning/champion_challenger.py) | Non-overlapping paired block-bootstrap + t-test promotion gates, ECE calibration guard, immutable version history, rollback, GCS governance audit log. |
| [failure_diagnosis.py](file:///c:/Users/anujd/OneDrive/Documents/research/PREDICTING%20or%20Processing/learning/failure_diagnosis.py) | Regime-level error breakdown and structured hypothesis generation from matured replay failures only. |
| [online_update_scheduler.py](file:///c:/Users/anujd/OneDrive/Documents/research/PREDICTING%20or%20Processing/learning/online_update_scheduler.py) | Controlled batch gating (`min_new_matured_for_update` and `min_bars_between_updates`), preventing per-tick retraining. |
| [gcs_store.py](file:///c:/Users/anujd/OneDrive/Documents/research/PREDICTING%20or%20Processing/cloud/gcs_store.py) | Canonical GCS-native I/O via `gcsfs` + PyArrow (`POP_GCS_BUCKET` required; zero local fallback). |
| [adaptive_pipeline.py](file:///c:/Users/anujd/OneDrive/Documents/research/PREDICTING%20or%20Processing/learning/adaptive_pipeline.py) | End-to-end cloud runner executing Train → Simulated Online Feedback (Val) → Untouched Holdout Test for both horizons and overwriting this report in GCS. |
| [adaptive_learning.ipynb](file:///c:/Users/anujd/OneDrive/Documents/research/PREDICTING%20or%20Processing/notebooks/colab/adaptive_learning.ipynb) | Cloud-only Google Colab execution notebook. |

---

## 4. Scientific Safeguards Enforced in Code

- Strict chronological splits (`50%` Train / `30%` Val simulated online / `20%` untouched Test) with `embargo_bars >= max(horizon_bars, 60)`.
- Hard maturity guard in both `RewardEngine.score_record(...)` and `ExperienceReplayBuffer.mature_due(...)` refusing any outcome with `outcome_ts < matured_at_ts`.
- Non-overlapping horizon evaluation (`step = horizon_bars`) for champion-challenger significance tests and final test metrics.
- Complete preservation of every model version, decision audit entry, and negative-reward prediction.
- No live-money execution and no unrestricted autonomous champion replacement.

---

## 5. Results Comparison (Populated After Cloud Execution)

| Horizon | Model | n_eff | Brier | Log Loss | Huber | ECE (10-bin) |
|---|---|---:|---:|---:|---:|---:|
| `15m` | `climatology_null` | `PENDING_CLOUD_RUN` | — | — | — | — |
| `15m` | `logistic_l2_baseline` | `PENDING_CLOUD_RUN` | — | — | — | — |
| `15m` | `ridge_return_baseline` | `PENDING_CLOUD_RUN` | — | — | — | — |
| `15m` | `xgb_frozen_baseline` | `PENDING_CLOUD_RUN` | — | — | — | — |
| `15m` | `active_champion_adaptive` | `PENDING_CLOUD_RUN` | — | — | — | — |
| `15m` | `ttm_r2_primary` | `PENDING_CLOUD_RUN` | — | — | — | — |
| `15m` | `chronos3_tiny_frozen` | `PENDING_CLOUD_RUN` | — | — | — | — |
| `60m` | `climatology_null` | `PENDING_CLOUD_RUN` | — | — | — | — |
| `60m` | `logistic_l2_baseline` | `PENDING_CLOUD_RUN` | — | — | — | — |
| `60m` | `ridge_return_baseline` | `PENDING_CLOUD_RUN` | — | — | — | — |
| `60m` | `xgb_frozen_baseline` | `PENDING_CLOUD_RUN` | — | — | — | — |
| `60m` | `active_champion_adaptive` | `PENDING_CLOUD_RUN` | — | — | — | — |
| `60m` | `ttm_r2_primary` | `PENDING_CLOUD_RUN` | — | — | — | — |
| `60m` | `chronos3_tiny_frozen` | `PENDING_CLOUD_RUN` | — | — | — | — |

---

## 6. How to Execute in the Cloud (Once Auth Is Refreshed)

1. Re-authenticate `gcloud`:
   ```powershell
   gcloud auth login
   ```
2. Migrate the cached GC dataset to GCS (and remove local `data/` copies after verification):
   ```powershell
   .\cloud\migrate_to_gcs.ps1 -Bucket "<YOUR_BUCKET>" -Project "nidal-dev-66b40" -RemoveLocalAfterVerify
   ```
3. Run via **Google Colab** ([adaptive_learning.ipynb](file:///c:/Users/anujd/OneDrive/Documents/research/PREDICTING%20or%20Processing/notebooks/colab/adaptive_learning.ipynb)) **or** via **Vertex AI Custom Job** ([run_gcp_vertex_job.ps1](file:///c:/Users/anujd/OneDrive/Documents/research/PREDICTING%20or%20Processing/cloud/run_gcp_vertex_job.ps1)) using [Dockerfile](file:///c:/Users/anujd/OneDrive/Documents/research/PREDICTING%20or%20Processing/cloud/Dockerfile).
4. Once cloud execution finishes, `gs://<YOUR_BUCKET>/reports/adaptive_learning_report.md` will contain the measured results for every model and horizon.
