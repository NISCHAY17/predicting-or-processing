# PREDICTING / Processing

**A Multi-Horizon Machine Learning Framework for Gold-Market Forecasting**  
*From Baseline Failures to Adaptive Ensemble Forecasting — Research Closure Snapshot (30 December 2026)*

**Team — LGP AI/ML CL Team 2**
- **Nischay** — Team Lead
- **Arjun Patil** — Team Member
- **Shashwat** — Team Member

> **Standalone PDF Submission Notice:** The full research-paper-style PDF report (`LGP_AI_ML_CL_Team_2_Research_Report.pdf`) is maintained as a **separate submission deliverable** and is intentionally **not included** in this repository, Git LFS, or any GitHub release.

> **Research-Only Notice:** This project is a quantitative forecasting and scientific evaluation framework — **not** an automated real-money trading bot. No live execution code is included.

---

## 1. Project Overview & Research Objectives

**PREDICTING / Processing** investigates whether evolving conditional relationships in gold markets (spot `XAUUSD` and COMEX `GC` futures) can be learned out-of-sample using strictly causal multi-timeframe price structure, macroeconomic/real-yield context, positioning data, and adaptive ensemble learning — rather than overfitting static technical rules or mistaking gold's secular upward drift for genuine skill.

Core research questions:
1. Do static short-horizon (`5m`–`60m`) models generalize after costs on COMEX `GC`?
2. How do spot (`XAUUSD`) and futures (`GC.v.0`) differ in timezone alignment, basis, and rollovers?
3. Do adaptive ensembles (`DiscountedPrequentialHedge`, `TwoRegimeSoftMoE`, `Val-Stacked`) and calibration (`HAR-RV`, `CQR`, Huber shrinkage, `Diagonal Dirichlet`) beat drift-adjusted nulls and zero-shot foundation models (`amazon/chronos-3-tiny`) across `1d`, `5d`, and `20d` horizons?
4. When does probabilistic forecasting skill fail to translate into trading profitability?

---

## 2. System Architecture (Cloud-Only Execution)

All research data processing, feature engineering, training, backtesting, and evaluation execute strictly on **Google Cloud Colab Enterprise** CPU runtimes reading from and writing to a private **Google Cloud Storage (GCS)** bucket — never locally.

```
[Kaggle XAUUSD 1m–1M]  [Databento GC.v.0 1h / GC.FUT 1m]  [Yahoo / FRED / ALFRED / CFTC / Fed FOMC / GDELT]
          │                           │                                           │
          └──────────────► Canonical Private GCS Warehouse ◄──────────────────────┘
                                      │
                        Phase A Cross-Source Audit (Europe/Athens → UTC, basis, 78 rolls)
                                      │
                        Causal Multi-Timeframe Feature Store (v1 → v2 → v3, SHA-256 manifests)
                                      │
              ┌───────────────────────┴────────────────────────┐
              ▼                                                ▼
   Base Multi-Head Learners                         Calibration & Uncertainty
   • HistoricalDriftNull                            • Residual Gamma / Diagonal Dirichlet
   • ElasticLinear / Logistic / Ridge               • Huber Return-Mean Shrinkage (α ∈ [0,1])
   • XGBoost v2 / LightGBM v2 / CatBoost            • Causal HAR-RV Volatility Scaling
   • Compact ResMLP v2 / Causal TCN / PatchTST      • Split-Conformalized Quantile Reg. (CQR)
   • Frozen TTM-R2 / Chronos-3 Tiny Benchmarks
              │
              ▼
   Adaptive Meta-Ensembles: Val-Stacked • 2-Regime Soft MoE • Continuous Discounted Prequential Hedge
              │
              ▼
   Game Engine v2 Strictly Proper Scoring Ledger (Brier, LogLoss, Huber, Pinball, ECE, PICP, Block Bootstrap)
```

---

## 3. Dataset Provenance & Redistribution Policy

**No raw or processed market datasets, API outputs, or trained model weights are committed to this repository.** All datasets reside exclusively in private GCS storage with SHA-256 manifests.

| Source | Instrument / Series | Coverage & Frequency | Access | Redistribution / License Note |
|---|---|---|---|---|
| **Kaggle** (`novandraanugrah/xauusd-gold-price-historical-data-2004-2024`) | Spot `XAUUSD` | `2004-06` – `2026-01`, `1m`–`1M` (`6.79M` `1m` rows) | Kaggle API (Secret Manager) | Not redistributed; broker timestamp audited as `Europe/Athens` (EET/EEST). |
| **Databento** (`GLBX.MDP3`) | `GC.v.0` (`1h`) & `GC.FUT` (`1m`, 45d) | `2010-06` – `2026-12` (`$1.5059` total spend) | Databento API (Secret Manager) | CME licensed — **never redistributed**. Kept separate from spot channel. |
| **Yahoo Finance** (`yfinance`) | `GC=F`, `SI=F`, `DX-Y.NYB`, `^TNX`, `^VIX`, `^GVZ`, `GLD`, `TIP`, `CL=F` | `2000-08` – `2026-12`, daily (`6,608` rows) | Public feed | Research use only; not redistributed. |
| **FRED / ALFRED** | `GVZCLS`, `VIXCLS`, `DFII10`/`5`, `T10YIE`/`T5YIE`, `T10Y2Y`, `BAMLH0A0HYM2`, unrevised `output_type=4` CPI/PCE/NFP/UNRATE | `2000` – `2026`, daily / vintage | FRED API (Secret Manager) | FRED ToS restricts commercial ML training; not redistributed. |
| **CFTC COT** (Socrata) | Disaggregated Gold Futures-Only (`088691`) | `5,164`–`5,165` aligned rows, weekly (`+7d` lag) | Public Socrata API | Public domain; stored in GCS. |
| **Federal Reserve** | Official scheduled FOMC statement calendar (`federalreserve.gov`) | `162` scheduled statements (`2000–2026`, 8 emergency cuts excluded) | Public webpage | Public domain (`~216` expected; early `2000–2005` links flagged for audit). |
| **GDELT 2.0 Events** (BigQuery) | `gdelt-bq.gdeltv2.events_partitioned` | `2015-02` – `2026-12`, daily (`4,333` rows, `24.16 GB` billed, `$0`) | BigQuery free tier | Stored in GCS; DOC API hit HTTP `429`; `gkg_partitioned` (`2,332.81 GB`) aborted safely. |

---

## 4. Experiment History Summary (`Exp 01` – `Exp 07b`)

Full chronological logs (including failed iterations and negative results) live in [PROGRESS.md](PROGRESS.md).

| Exp | Focus & Evaluation Window | Headline Verified Outcome |
|---|---|---|
| **Exp 01** | `GC.FUT` `1m` → `5m` linear baselines (`45d`, `n=8,128`) | **Negative:** Logistic Test AUC `0.5067`, BSS `-0.000374`, net `-0.2418 bps/trade`. |
| **Exp 02** | `15m`/`60m` adaptive TTM-R2 + Chronos-3 Tiny + XGB + LinUCB (`45d`) | **Negative:** None beat `climatology_null`; all 60 noisy challenger promotions safely rejected. |
| **Exp 03** | `2001–2026` sequential aging `5d` + Game Engine v1 | **Negative vs null:** `climatology_null +656.08` pts; evo search discovered `gvz_vix_ratio` & `fred_real_yield_10y`. |
| **Phase A** | Cross-source audit (`XAU_1h` vs `GC.v.0 1h`, `90k+` bars) | Discovered broker **`Europe/Athens`→UTC** DST offset (`winter=0.9014`, `summer=0.9016`, `dst=0.9090`), `78` rolls, growing basis (`~$1 → +$14.73/oz`). |
| **Exp 04** | `2024–2026` 20y walk-forward (`1d`/`5d`/`20d`) + DSR/BY-FDR + Collective Intel | Rolling 20y beat Expanding (`1d` XGB `+437.60`, `5d` LGBM `+289.65`, `20d` XGB `+359.92`). **`0/1,800`** discovery trials survived DSR+BY-FDR. Consensus beat all 5 disjoint agents (`K_eff=4.106`). |
| **Exp 05** | `2015–2026` Feature Store `v2` (ALFRED `output_type=4`), 4 policies, ensembles | **`9/36` `1d` configs `PASS`** (`rolling_15y__prequential_hedge_meta` `+887.14 XP`, `p=0.0047`). Unshrunk `mu_hat` dragged `huber_skill` negative. |
| **Exp 06** | `2015–2026` Feature Store `v3` + `HAR-RV` + `CQR` + Huber shrinkage + `CatBoost` + `PatchTST` + `Soft MoE` + continuous `DiscountedPrequentialHedge` | **`10/16` `1d` non-null `PASS`** (`+1,794.37 XP`, `p=0.0007`), **FIRST `5d` `PASS`** (`+295.44 XP`, `p=0.0247`), `20d` `+171.33 XP` (`REJECT`, `p=0.2538`). |
| **Exp 07b** | Zero-shot daily `amazon/chronos-3-tiny` benchmark | **Outperformed by Exp 06:** `1d -138.60 XP` (`n=312`), `5d -1,588.94 XP` (`n=608`), `20d -1,204.54 XP` (`n=155`). |
| **Exp 07a** | GDELT 2.0 Events `v4` vs `v3` ablation (`us-east1`) | Running at 30 Dec 2026 closure — left to finish naturally; no results claimed. |

### Latest Verified Results — Exp 06 vs Zero-Shot `Chronos-3 Tiny` (`Exp 07b`)

| Horizon | Best Exp 06 Model (`2015–2026`) | `n_eff` | Cum XP | Brier Skill | Huber Skill | Pinball Skill | `PICP80` | ECE | Boot `p` | Gate | `Chronos-3 Tiny` XP |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| **`1d`** | `rolling_15y__discounted_hedge_meta` | `3,014` | **`+1,794.37`** | `+0.001828` | `+0.000199` | `+0.025278` | `0.8059` | `0.0161` | `0.0007` | **`PASS`** | `-138.60` (`n=312`) |
| **`5d`** | `rolling_15y__discounted_hedge_meta` | `608` | **`+295.44`** | `+0.001176` | `+0.000199` | `+0.017856` | `0.8158` | `0.0418` | `0.0247` | **`PASS`** | `-1,588.94` (`n=608`) |
| **`20d`** | `rolling_15y__discounted_hedge_meta` | `155` | **`+171.33`** | `+0.013793` | `-0.001549` | `+0.015074` | `0.8000` | `0.0618` | `0.2538` | `REJECT` | `-1,204.54` (`n=155`) |

> **Forecasting Skill ≠ Trading Profitability:** Game Engine v2 XP rewards strictly proper probabilistic accuracy (Brier, LogLoss, Huber, Pinball) relative to the drift null. Secondary `argmax` trading returns (`net_excess_bps`) varied widely across policies and turnover (e.g., in Exp 05, `expanding__prequential_hedge_meta` returned `+4,010.8 bps` while `rolling_15y__prequential_hedge_meta` returned `-418.6 bps` despite higher XP!).

---

## 5. Key Repository Documents & Code

- **Historical Progress & Closure:** [PROGRESS.md](PROGRESS.md)
- **Future Work & Roadmap (Post-Closure):** [FUTURE_WORK_AND_RESEARCH_ROADMAP.md](FUTURE_WORK_AND_RESEARCH_ROADMAP.md)
- **Reports:** [reports/gold_exp06_har_cqr_report.md](reports/gold_exp06_har_cqr_report.md), [reports/gold_exp05_smarter_models_report.md](reports/gold_exp05_smarter_models_report.md), [reports/gold_self_evolving_market_research.md](reports/gold_self_evolving_market_research.md), [reports/reconciliation_xau_vs_gcv0.md](reports/reconciliation_xau_vs_gcv0.md), [reports/adaptive_learning_report.md](reports/adaptive_learning_report.md), [reports/aging_2001_2026_report.md](reports/aging_2001_2026_report.md), [reports/gc_initial_research_report.md](reports/gc_initial_research_report.md)
- **Core Modules:** `feature_store/` (`build_mtf_store.py`, `build_v2_enriched.py`, `build_v3_har_fomc.py`, `build_v4_gdelt.py`), `learning/` (`exp06_models.py`, `exp06_runner.py`, `smarter_models.py`, `game_engine_v2.py`, `collective_intel.py`, `deap_discovery.py`, `champion_challenger.py`), `reconciliation/phase_a_reconcile.py`, `cloud/gcs_store.py`
- **Unexecuted Pre-Closure Drafts:** `learning/exp08a_null_decomp.py` and `learning/exp08b_ablation_21y.py` were drafted before closure and **have not been executed**.

---

## 6. Safe Credential Setup & Reproducibility

1. **Never commit credentials or raw datasets.** Copy [.env.example](.env.example) to `.env` for local reference only, or store keys in **GCP Secret Manager** (`DATABENTO_API_KEY`, `FRED_API_KEY`, `KAGGLE_API_TOKEN`) for cloud runtimes.
2. Set `POP_GCP_PROJECT` and `POP_GCS_BUCKET` to your own private GCP project and bucket (uniform bucket-level access, public-access prevention enabled). Note that legacy notebooks reference the original research environment's non-secret project/bucket identifiers protected by GCP IAM.
3. Run pipelines on Google Colab Enterprise via `notebooks/colab/` — dependencies are installed inside the remote runtime.
4. Static lint & unit test suite (no market datasets required):
   ```powershell
   uv sync --extra dev
   uv run ruff check
   uv run pytest -v
   ```

---

## 7. Key Limitations & Future Research

- **Null-fairness caveat (Exp 06):** `historical_drift_null` used constant unscaled empirical quantiles while ML models used causal `HAR-RV` + `CQR`; matched `HAR+CQR` null decomposition is queued in [FUTURE_WORK_AND_RESEARCH_ROADMAP.md](FUTURE_WORK_AND_RESEARCH_ROADMAP.md).
- **Multiple testing & sample size:** Family-wise correction across all Exp 04–06 model/policy trials and extended `2006–2026` evaluation remain future work (`20d` has `n_eff=155`).
- **API & quota constraints:** `GPUS_ALL_REGIONS=0` blocked GPU fine-tuning benchmarks; GDELT DOC API hit `429` and `gkg_partitioned` exceeded free BigQuery scan limits.
- **Data licensing:** `ProsusAI/finbert` and `FNSPID` are non-commercial (`CC BY-NC`); FRED ToS restricts commercial ML training.

See [FUTURE_WORK_AND_RESEARCH_ROADMAP.md](FUTURE_WORK_AND_RESEARCH_ROADMAP.md) for the prioritized post-closure research plan.
