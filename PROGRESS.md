# PREDICTING / Processing — Research Progress Log

> **Submission:** LGP AI/ML CL Team 2 — **Nischay** (Team Lead), **Arjun Patil** (Team Member), **Shashwat** (Team Member)  
> **Closure Date:** **30 December 2026**  
> **Purpose:** Living chronological lab notebook for **PREDICTING / Processing**, documenting exact data provenance, costs, experiments (including failed runs, unexecuted drafts, and negative results), statistical safeguards, findings, and limitations.  
> **Guiding Question:** *Is the system genuinely learning to predict changing market behaviour—or merely processing and overfitting patterns from the past?*  
> **Execution Policy:** Strict **Cloud-Only Execution** on GCP Colab Enterprise (`us-central1`, `us-east1`, `us-west1`) with canonical storage in Google Cloud Storage (private bucket, uniform bucket-level access, public-access prevention enabled).

---

## RESEARCH CLOSURE — 30 DECEMBER 2026

> **Closure Principle:** No new experiments, training jobs, sweeps, retries, or automatic continuation loops were started after receiving the closure directive. In-flight cloud execution was **left running untouched** to finish normally without interruption. Whatever valid research state exists as of **30 December 2026** is recorded faithfully below.

### Snapshot of Closing State

| Dimension | Actual Verified State as of 30 December 2026 |
|---|---|
| **What has been built** | End-to-end cloud-only quantitative research pipeline (`src/pop/`, `cloud/`, `data_sources/`, `reconciliation/`, `feature_store/`, `feedback/`, `learning/`), versioned GCS feature stores (`v1`–`v3`), Game Engine v2 strictly proper scoring ledger, 9-check Audit 3 cloud verification suite, experiment registry (`experiments/registry.jsonl`), and Colab Enterprise execution notebooks. |
| **Research completed** | **Exp 01** (45d `GC.FUT` `5m` linear baselines), **Exp 02** (`15m`/`60m` adaptive TTM-R2 / Chronos-3 Tiny / XGB / LinUCB), **Exp 03** (`2001–2026` aging `5d` + Game Engine v1), **Phase A** cross-source audit (`XAU_1h` vs `GC.v.0 1h`), **Audit 3** (`9/9` passed), **Exp 04** (`2024–2026` 20y expanding vs rolling walk-forward + DSR/BY-FDR discovery + Phase E collective intelligence), **Exp 05** (`2015–2026` 4-policy smarter models & charts), **Exp 06** (`2015–2026` `HAR-RV` + `CQR` + Huber shrinkage + `CatBoost` + `PatchTST` + `Soft MoE` + continuous `DiscountedPrequentialHedge`), and **Exp 07b** (zero-shot daily `amazon/chronos-3-tiny` benchmark). |
| **Latest verified results demonstrate** | Domain-specific multi-feature probabilistic models + ensembles improved steadily from negative short-horizon baselines (**Exp 01–02**) to statistically significant 12-year (`2015–2026`) out-of-sample proper-scoring gains (**Exp 06**): `1d rolling_15y__discounted_hedge_meta` **`+1,794.37 XP`** (`p_boot=0.0007`, `ECE=0.0161`, `PICP80=0.8059`, `PASS`), **`5d rolling_15y__discounted_hedge_meta` `+295.44 XP`** (first `5d` strict gate **`PASS`**, `p_boot=0.0247`), and **`20d rolling_15y__discounted_hedge_meta` `+171.33 XP`** (`p_boot=0.2538`, `REJECT` due to `n_eff=155` & `Huber=-0.001549`). Exp 06 outperformed frozen zero-shot `amazon/chronos-3-tiny` (**Exp 07b**: `-138.60 / -1,588.94 / -1,204.54 XP`) across all three horizons. **Crucial caveat:** forecasting skill ≠ automatic trading profitability (`net_excess_bps` varied sharply with policy and turnover). |
| **Infrastructure in place** | GCP Colab Enterprise across 3 CPU regions (`e2-standard-4`, 50 GB disk, 30m idle shutdown; global `CPUS_ALL_REGIONS=12`, **`GPUS_ALL_REGIONS=0`**, regional `SSD_TOTAL_GB=250`), private GCS bucket with uniform bucket-level access, GCP Secret Manager (`DATABENTO_API_KEY`, `FRED_API_KEY`, `KAGGLE_API_TOKEN`), GitHub source repository (`NISCHAY17/predicting-or-processing`). Total historical Databento API spend: **`$1.5059`**. |
| **Data collected & processed** | Kaggle Spot `XAUUSD` `2004–2026` (9 timeframes, `6.79M` `1m` rows, `$0`), Databento `GC.v.0` `1h` (`2010–2026`, `98,827` rows, `$0.9793`), Databento `GC.FUT` `1m` (`45d`, `40,906` rows, `$0.5266`), Yahoo Finance daily cross-assets (`2000–2026`, `6,608` rows, `$0`), FRED/ALFRED macro & unrevised `output_type=4` prints (`$0`), CFTC COT `088691` (`5,164`–`5,165` rows, `$0`), official `federalreserve.gov` FOMC dates (`162` scheduled statements, excluding 8 emergency cuts), and GDELT 2.0 Events BigQuery daily (`2015–2026`, `4,333` rows, `24.16 GB` billed, `$0` free tier). **Raw/processed datasets and model weights are stored exclusively in GCS, never committed to Git.** |
| **Key limitations remaining** | (1) **Null fairness caveat in Exp 06:** `historical_drift_null` kept constant unscaled empirical quantiles while ML models used causal `HAR-RV` + `CQR` intervals; (2) No family-wise multiple-testing correction across all Exp 04–06 model/policy trials; (3) `20d` sample size (`n_eff=155`) lacks statistical power; (4) `fomc_official_count=162` vs `~216` expected suggests some early 2000–2005 URLs may have been skipped; (5) `GDELT` DOC API hit HTTP `429` and `gkg_partitioned` (`2,332.81 GB`) exceeded free BigQuery cap; (6) `GPUS_ALL_REGIONS=0` blocked GPU fine-tuning benchmarks; (7) Licensing traps (`ProsusAI/finbert` & `FNSPID` are `CC BY-NC`; FRED ToS restricts commercial ML training). |
| **NOT yet independently validated** | Independent forward holdout (`2027+`), matched `HAR+CQR` null decomposition, leave-one-feature-group-out causal ablation, paired Diebold–Mariano test against `Chronos-3 Tiny` on identical indices, `2006–2026` extended walk-forward (including GFC 2008), full slippage/cost break-even sweep, and conditional coverage stress tests across crisis regimes. |
| **Active / in-flight task at closure** | **`pop-exp07a-gdelt-ablation-01`** (Colab Enterprise Job `6128714097107140608`, `us-east1`, started `2026-12-30T17:53:26Z`) remained `JOB_STATE_RUNNING` during closure audit — **deliberately NOT killed or interrupted**, allowed to complete naturally. No results from Exp 07a are claimed here. |
| **Deliberately paused work** | Automatic loops, retries, and launches of **Exp 08a** (`learning/exp08a_null_decomp.py`) and **Exp 08b** (`learning/exp08b_ablation_21y.py`) were **halted prior to execution** (draft files exist in the repo as committed pre-closure at `258960d`, **never executed**). All subsequent work is captured in [FUTURE_WORK_AND_RESEARCH_ROADMAP.md](FUTURE_WORK_AND_RESEARCH_ROADMAP.md). |

### Historical Content Map (Sections A–G)

- **A. Project Overview & Objectives** → Section 1 & Guiding Question above (`PREDICTING` probabilistic forecasting system; research only, not a buy/sell bot).
- **B. Technical Architecture** → Ingestion, canonical GCS warehouse, Phase A reconciliation, causal multi-timeframe feature stores (`v1`–`v3`), baseline/GBDT/neural/ensemble models, calibration (`residual gamma`, `Diagonal Dirichlet`, Huber shrinkage, `CQR`), `Soft MoE`, `DiscountedPrequentialHedge`, and Game Engine v2 evaluation (Sections 1–3).
- **C. Dataset Provenance & Licensing** → Section 2 (plus redistribution note: no raw Kaggle, CME/Databento, or restricted datasets are published in Git).
- **D. Timestamp & Data-Quality Discoveries** → `Europe/Athens -> UTC` DST correction & spot/futures separation documented under Experiment 04 Phase A (Section 3) and `reports/reconciliation_xau_vs_gcv0.md`.
- **E. Complete Research History (`Exp 01`–`Exp 06` + `07b`)** → Section 3 below (chronological, preserving failed iterations and negative results).
- **F. Latest Results & Forecasting vs Profitability** → Exp 06 & Exp 07b tables in Section 3 (explicitly separating proper-scoring skill from `net_excess_bps`).
- **G. Failures, Limitations & Future Phase** → Sections 3–4 below, plus [FUTURE_WORK_AND_RESEARCH_ROADMAP.md](FUTURE_WORK_AND_RESEARCH_ROADMAP.md).

---

## 1. Current Status Summary (`2026-12-30`)

| Milestone | Status | Key Artifact / Verification |
|---|---|---|
| Foundational GC pipeline & experiment registry | Complete | `reports/gc_initial_research_report.md`, `experiments/registry.jsonl` |
| Cloud-only architecture & GCS migration | Complete | `gs://pop-research-nidal-dev-66b40/`, `cloud/gcs_store.py` |
| Secret management (`DATABENTO`, `FRED`, `KAGGLE`) | Complete | Stored in GCP Secret Manager (`nidal-dev-66b40`); never committed to git |
| GitHub source & report hosting | Complete | Private repo `NISCHAY17/predicting-or-processing` (`master`) |
| GCP Colab Enterprise autonomous runtime | Complete | Template `pop-cpu-template` (`e2-standard-4`, 50 GB, 30m idle shutdown) |
| Outcome-driven learning engine (`15m` & `60m`) | Complete & Executed | Job `8430914149420105728` (`JOB_STATE_SUCCEEDED`), `reports/adaptive_learning_report.md` |
| 2001–2026 aging curriculum & game engine (`1d`) | Complete & Executed | Job `7273066832720822272` (`JOB_STATE_SUCCEEDED`), `reports/aging_2001_2026_report.md` |
| Redundant 2000–2026 multi-source data warehouse | Complete | Total Databento spend **`$1.5059`** (see Section 2) |
| Multi-timeframe (`1m`/`5m`/`15m`/`30m`/`1h`/`4h`/`1d` + Macro + COT + Calendar) feature store (`v1`) | Complete & Verified | `datasets/feature_store/v1/` (`SHA-256: 3736c8b0...41ab23`, `cot_rows=5,164`, `Europe/Athens→UTC`) |
| Phase A Cross-Source Audit (`XAU_1h` vs `GC.v.0 1h`) | Complete & Verified | Job `6555164904620294144`, `reports/reconciliation_xau_vs_gcv0.md` |
| Audit 3 Cloud Verification Suite (9 checks) | **Passed (100%)** | `reports/audit3_verification.json` (`AUDIT_3_PASSED`) |
| Exp 04 — 20y Walk-Forward (`1d`/`5d`/`20d`), Discovery (DSR+BY-FDR), & Phase E Collective Intelligence | Complete & Executed | Job `2532324537471598592` (`JOB_STATE_SUCCEEDED`), `reports/gold_self_evolving_market_research.md` |
| Feature Store `v2` (ALFRED `output_type=4` + stationary MTF + cross-asset spreads) | Complete & Verified | `datasets/feature_store/v2/` (`214` cols, `SHA-256: c000ef33...e4afe`) |
| Exp 05 — 12-Year (`2015–2026`) Smarter Models, 4 Window Policies, Ensembles & Charts | Complete & Executed | Job `1927294075032043520` (`JOB_STATE_SUCCEEDED`), `9/36` `1d` models **`PASS`** (`p=0.0047`), `reports/gold_exp05_smarter_models_report.md` |
| Exp 06 — `HAR-RV`, `CQR`, Huber Return Shrinkage, `CatBoost`, `PatchTST`, `Soft MoE`, Official FOMC | **Complete & Executed** | Job `6985258669034176512` (`JOB_STATE_SUCCEEDED`, `32m55s`), `1d` **`+1,794.37 XP`** (`p=0.0007`), **`5d` `+295.44 XP` FIRST `PASS` (`p=0.0247`)**, `reports/gold_exp06_har_cqr_report.md` |
| GDELT 2.0 Events BigQuery (`2015–2026`, `$0` free tier) | Complete & Verified | Job `8136140854449405952` (`us-west1`, `1m26s`), `4,333` rows (`24.16 GB` billed, `SHA-256: 8ad52c49...c29`) |
| Exp 07b — Pretrained `amazon/chronos-3-tiny` Daily Zero-Shot Benchmark | Complete & Executed | Job `5310132088274419712` (`us-west1`, `3m18s`), outperformed by Exp 06 on all 3 horizons (`-138.6` / `-1,588.9` / `-1,204.5 XP`) |
| Exp 07a — GDELT v4 Single-Factor Ablation (`us-east1`) | Running at closure (not killed) | Job `6128714097107140608` (`JOB_STATE_RUNNING`, `exp_decay_5y`, `2016–2026`; left to finish naturally) |
| Exp 08a/08b — `HAR+CQR` Null Decomposition, Leave-One-Group-Out Ablation & 21y Walk-Forward | **Drafted pre-closure — NOT executed** | Paused at 30 Dec 2026 closure; queued in [FUTURE_WORK_AND_RESEARCH_ROADMAP.md](FUTURE_WORK_AND_RESEARCH_ROADMAP.md) |

---

## 2. Canonical Cloud Data Warehouse (`gs://pop-research-nidal-dev-66b40/`)

All research runs read directly from GCS; **no repeated Databento API fetches are performed**.

### 2.1 Market Price & Futures Archives

| Source | Dataset / Symbol | Timeframe | Coverage (UTC) | Rows | Quality Audit | Cost | GCS Path / SHA-256 |
|---|---|---|---|---:|---|---:|---|
| **Kaggle** (`novandraanugrah/xauusd-gold-price-historical-data-2004-2024`) | Spot `XAUUSD` | `1m` | `2004-06-11` – `2026-01-30` | `6,789,606` | `0` dupes, `0` OHLC err | `$0.00` | `datasets/kaggle_xauusd_2004_2024/XAU_1m_data.parquet` (`160D7290...793F1`) |
| Kaggle | Spot `XAUUSD` | `5m` | `2004-06-11` – `2026-01-30` | `1,443,451` | `0` dupes, `0` OHLC err | `$0.00` | `.../XAU_5m_data.parquet` (`FBFC3FEB...3FBC2`) |
| Kaggle | Spot `XAUUSD` | `15m` | `2004-06-11` – `2026-01-30` | `494,235` | `0` dupes, `0` OHLC err | `$0.00` | `.../XAU_15m_data.parquet` (`E16FF04D...18A45`) |
| Kaggle | Spot `XAUUSD` | `30m` | `2004-06-11` – `2026-01-30` | `248,912` | `0` dupes, `0` OHLC err | `$0.00` | `.../XAU_30m_data.parquet` (`4808A80E...988AF`) |
| Kaggle | Spot `XAUUSD` | `1h` | `2004-06-11` – `2026-01-30` | `125,206` | `0` dupes, `0` OHLC err | `$0.00` | `.../XAU_1h_data.parquet` (`37FD47ED...6CC60`) |
| Kaggle | Spot `XAUUSD` | `4h` | `2004-06-11` – `2026-01-30` | `32,960` | `0` dupes, `0` OHLC err | `$0.00` | `.../XAU_4h_data.parquet` (`61FA8012...DB51`) |
| Kaggle | Spot `XAUUSD` | `1d` | `2004-06-11` – `2026-01-30` | `5,531` | `0` dupes, `0` OHLC err | `$0.00` | `.../XAU_1d_data.parquet` (`503F14EF...ACDC0`) |
| Kaggle | Spot `XAUUSD` | `1w` / `1M` | `2004-06` – `2026-01` | `1,126` / `260` | `0` dupes, `0` OHLC err | `$0.00` | `.../XAU_{1w,1Month}_data.parquet` |
| **Databento** (`GLBX.MDP3`) | `GC.v.0` (continuous front-month) | `1h` | `2010-06-06` – `2026-12-28` | `98,827` | Exchange-verified CME | `$0.9793` | `datasets/processed/gc_v0_1h_2010_2026.parquet` (`3D305E90...42F22`) |
| **Databento** (`GLBX.MDP3`) | `GC.FUT` (outright front-month) | `1m` | `2026-11-13` – `2026-12-28` | `40,906` | `0` dupes, `0` OHLC err, `1` roll (`GCZ6→GCG7`) | `$0.5266` | `datasets/processed/gc_1m_features.parquet` (`ABF68376...9EAC0`) |
| **Yahoo Finance** (`yfinance`) | `GC=F`, `SI=F`, `DX-Y.NYB`, `^TNX`, `^VIX`, `^GVZ`, `GLD`, `TIP`, `CL=F` | `1d` | `2000-08-30` – `2026-12-29` | `6,608` | Daily baseline & cross-asset | `$0.00` | `datasets/macro/gold_macro_2001_2026.parquet` |

*Note on Stooq redundancy check:* `stooq.com` returned HTTP `404` for `xauusd` and `xagusd` during job `9196526086073090048`; no data fabricated.

### 2.2 Macro, Fear, Positioning & News Archives

| Source | Series / Content | Coverage & Lag Rule | Cost |
|---|---|---|---|
| **FRED API** | `GVZCLS` (Gold Fear, `4,672` rows), `VIXCLS`, `DFII10` (10Y Real Yield), `T10YIE`, `DGS10`, `T10Y2Y`, `DTWEXBGS`, `FEDFUNDS`, `BAMLH0A0HYM2` | Shifted `+1` trading day for causal availability | `$0.00` |
| **CFTC COT** (Socrata) | Disaggregated Gold Futures-Only (Managed Money, Producer/Merchant net `% OI`, `5,165` rows) | Shifted `+4` calendar days (Tuesday snapshot published Friday) | `$0.00` |
| **GDELT DOC 2.0** | Global news volume/tone query | Returned `0` rows in initial run (HTTP `429` rate limits); left null, never fabricated | `$0.00` |
| **GDELT 2.0 Events (BigQuery)** | `gdelt-bq.gdeltv2.events_partitioned` (`2015-02-18` – `2026-12-29`, `4,333` daily rows, lagged `+1 BDay`) | Numeric tone/Goldstein/conflict/force/mentions (`24.16 GB` billed; `gkg_partitioned` aborted at `2,332.81 GB` dry-run cap) | `$0.00` |

### 2.3 Reference Cost Check (Unfetched — Requires Approval)
Read-only cloud check (`3954336119813832704`, `reports/databento_cost_estimate.json`) for `GLBX.MDP3` `2010-06-06` → `2026-12-28`:
- `GC.v.0` `ohlcv-1m`: `306.62 MB`, `$20.9606`
- `GC.FUT` `ohlcv-1m`: `860.10 MB`, `$58.7961`
- `SI.v.0` `ohlcv-1m`: `283.58 MB`, `$19.3850`

---

## 3. Chronological Experiment Log (Including Negative Results & Failures)

### Experiment 01 — Baseline Linear Models on 45-Day `GC` 1-Minute (`5m` Horizon)
- **Date:** `2026-12-30` | **Report:** `reports/gc_initial_research_report.md` | **Registry:** `experiments/registry.jsonl`
- **Setup:** `GC.FUT` front-month (`2026-11-13` – `2026-12-28`), `40,756` usable bars, chronological `60/20/20` split with `15m` embargo, `11` causal baseline features (`ret_1m/5m/15m/60m`, Globex VWAP dist, RSI-14, ATR-14, log volume, volume z-score, 15m/60m realized vol), `1.0 bps` one-way cost, non-overlapping evaluation.
- **Test Results (`n = 8,128`, `base_rate_up = 0.4926`):**
  - `climatology_null` (`20261230T131533Z_12f6bb6e`): Brier `0.250107`, BSS `-0.000646`, AUC `0.500000`.
  - `logistic_l2_baseline` (`20261230T131533Z_24075e28`): Val AUC `0.5250` → **Test AUC `0.506733`**, BSS `-0.000374`, Net `-0.2418 bps/trade`.
  - `ridge_return_baseline` (`20261230T131533Z_089f9cfc`): Test AUC `0.492561`, BSS `-0.001227`, Pearson IC `-0.027348`, Net `-0.2097 bps/trade`.
- **Conclusion (Negative Result):** Static linear combinations of raw 1m technical indicators on a 5m horizon do not generalize out-of-sample or survive transaction costs.

### Experiment 02 — Outcome-Driven Adaptive Engine (`15m` & `60m` Horizons, GCP Colab Enterprise)
- **Date:** `2026-12-30` | **Successful Job:** `8430914149420105728` (`pop-gc-adaptive-live-05`) | **Run Tag:** `20261230T143437Z` | **Report:** `reports/adaptive_learning_report.md`
- **Failed Engineering Iterations Preserved:**
  - `9106031881060614144` (live-01): Failed — IBM package name on GitHub was `granite-tsfm`, not `tsfm_public` (`1acf3d0`).
  - `2130378270728781824` (live-02): Completed TTM-R2 training + all 40 `15m` update cycles (`12,000` matured records), then failed in Chronos-3 due to irregular Globex timestamps (`e70bff1`).
  - `6413301516358123520` (live-03): Failed — `chronos 3.0.0` `predict_df()` expects `df=` rather than `context_df=` (`c06dff4`).
  - `5156797220321755136` (live-04): Failed — `chronos/df_utils.py:176` calls `.to_numpy().view("int64")`, incompatible with tz-aware pandas 2.3 Series (`5a400da`). Fixed using naive `datetime64[ns]` + pre-flight smoke test.
- **Model Stack:** IBM Granite TTM-R2 (`ibm-granite/granite-timeseries-ttm-r2`, `512-96-r2`, fine-tuned `2048` windows per horizon, checkpoints saved in GCS), Amazon Chronos-3 Tiny (`amazon/chronos-3-tiny`, frozen zero-shot), XGBoost (logistic + pseudo-Huber), Logistic, Ridge, Climatology Null, Disjoint LinUCB contextual bandit, non-overlapping paired block-bootstrap + t-test champion-challenger governance.
- **Untouched Holdout Test Results (Non-Overlapping Horizon Steps):**
  - **`15m` (`40` update cycles, `12,220` matured Val replay records):** `climatology_null` Brier `0.250141` (`n_eff=536`) > `ridge_return_baseline` `0.250967` > `logistic_l2_baseline` `0.251888` > `xgb_frozen_baseline` & `active_champion_adaptive` `0.253036` > `chronos3_tiny_frozen` `0.258262` (`n_eff=268`) > `ttm_r2_primary` `0.260782` (`n_eff=535`).
  - **`60m` (`20` update cycles, `12,175` matured Val replay records):** `climatology_null` Brier `0.248643` (`n_eff=134`) > `chronos3_tiny_frozen` `0.252641` (best non-null Log Loss `0.695490`) > `ridge_return_baseline` `0.252817` > `logistic_l2_baseline` `0.256201` > `xgb_frozen_baseline` & `active_champion_adaptive` `0.256392` > `ttm_r2_primary` `0.262378` (`n_eff=133`).
- **Conclusion:** No model beat `climatology_null` out-of-sample over the 45-day window. Across `60` challenger cycles, **statistical promotion gates rejected all noisy replacements**, preventing churn. Chronos-3 Tiny improved relatively from `15m` to `60m` (though overconfident: `ECE = 0.1034`).

### Experiment 03 — 2001–2026 Year-by-Year Sequential Aging & Game-Engine Run (`5d` Daily Horizon)
- **Date:** `2026-12-30` | **Job:** `7273066832720822272` (`pop-aging-2001-2026-01`) | **Run Tag:** `20261230T145835Z` | **Report:** `reports/aging_2001_2026_report.md`
- **Setup:** `2000-08-30` – `2026-12-29` (`6,608` daily rows), `25` strict expanding annual out-of-sample folds (`2002` → `2026`), `5d` purge at every year boundary, `2.0 bps` round-trip cost, zero-free-points `AgentScoreboard` (hits earn `+10..+20` pts only if net > 0 & Brier ≥ baseline; misses lose `10..20` pts scaled by overconfidence).
- **Cumulative Game-Engine Scoreboard:**
  - `climatology_null`: **`+656.08`** pts (`670` hits / `545` misses / `50` abstained, `55.1%` active hit rate, max DD `492.37`).
  - `evo_strategy_genome`: `-813.77` pts (`521` / `598` / `146`, `46.6%` active hit rate).
  - `logistic_l2`: `-1139.80` pts (`499` / `588` / `178`, `45.9%`).
  - `xgb_aging_replay`: `-1194.85` pts (`509` / `603` / `153`, `45.8%`).
  - `small_mlp_replay`: `-1949.40` pts (`452` / `619` / `194`, `42.2%`).
- **Key Scientific Findings:**
  1. **Structural drift dominance:** Gold exhibits a ~`55.1%` 5-day upward base rate over 2002–2026; naive tactical shorting without drift adjustment incurs severe penalties.
  2. **Consistent macro drivers discovered autonomously:** Without hard-coding rules, evolutionary genomes repeatedly selected **`gvz_vix_ratio`** (gold fear vs equity fear, dominant `2010–2024`), **`fred_real_yield_10y`** (10Y TIPS real yield, dominant across 11 annual folds including `2020–2026`), and **`rvol_10d_bps` / `rvol_30d_bps` / `atr_14_bps`** (volatility regime).
  3. **Regime-dependent ML edge:** `xgb_aging_replay` beat `climatology_null` Brier in **8/25** years (`2003`, `2007`, `2012`, `2013`, `2019`, `2020`, `2021`, `2024`) — supporting conditional/regime-gated modeling rather than always-on directional betting.

### Experiment 04 — Phase A–F Master 20-Year Longitudinal Programme (`1d`, `5d`, `20d`)
- **Date:** `2026-12-30` | **Commit:** `f4fc76d` | **Successful Job:** `2532324537471598592` (`pop-master-research-run-07`, `8m34s`, `JOB_STATE_SUCCEEDED`, `cpu`) | **Run Tag:** `20261230T162849Z`
- **Reports & Artifacts:** [gold_self_evolving_market_research.md](reports/gold_self_evolving_market_research.md), [gold_self_evolving_20261230T162849Z.json](reports/gold_self_evolving_20261230T162849Z.json), `gs://pop-research-nidal-dev-66b40/models/checkpoints/master_20261230T162849Z/xgb_{1d,5d,20d}_2026.ubj`, `gs://pop-research-nidal-dev-66b40/collective/20261230T162849Z/disagreement/panel_5d.parquet`.
- **Feature Store (`v1`):** `gs://pop-research-nidal-dev-66b40/datasets/feature_store/v1/daily_mtf_macro_fused.parquet` (`6,608` rows, `146` cols, `2000-08-30` – `2026-12-29`, `SHA-256: 3736c8b05faf449e833fa446f47b231f4e36e03a338297eb0bed67a8bd41ab23`, `schema_sha256: 1a6d486f...c7fcc5`). Includes 6 lagged `+1 bday` Kaggle intraday rollups (`m1`..`h4`, `5,582` daily rows each), remediated PIT FRED/Yahoo `v2` (`cot_rows=5,164`, `gvz_rows=4,672`, `fred_hy_oas=776` free rolling window, `gdelt_rows=0` due to HTTP `429`), and ALFRED CPI/NFP/PCE release calendar (`342` / `330` / `335` dates).
- **Phase A Key Discovery (`6555164904620294144`):** Kaggle `XAUUSD` timestamps are broker server time **`Europe/Athens` (EET/EEST)**, NOT UTC. Converting `Europe/Athens -> UTC` snapped `90,691` overlap-bar correlations to `winter=0.9014`, `summer=0.9016`, `dst_mismatch=0.9090`.
- **Failed Engineering Iterations Preserved:**
  - `6111560341324300288` (run-01): `HorizonLabel` missing `1d`/`5d`/`20d` (`815e909`).
  - `4402444282737197056` (run-02): Polars `nonexistent` → `non_existent` kwarg (`1fd4a00`).
  - `1407550530535817216` (run-03): Missing `import numpy as np` in `build_mtf_store.py` (fixed in `4191319` along with TCN impute tuple `_, X_all_imp` and briefing row alignment).
  - `1829762995601801216` (run-04): Passed Audit 3 & Phase B, crashed in `XGBMultiHead` `reg:pseudohubererror` (`base_score` NaN/Inf on tiny raw returns) and surfaced silent `cot_rows=0` (`9d9efeb`).
  - `3860886427545894912` (run-05): Passed Audit 3 (including new `tabular_multihead_smoke`), gated out `cot_rows=0` (`skipped_null=1073` Socrata schema mismatch); fixed via dynamic `_resolve_cot_keys` (`a61f942`).
  - `1185748248887820288` (run-06): Transient GCP `Quota 'SSD_TOTAL_GB' exceeded (250 GB)` during Run 05 tenant teardown (`0` user runtimes/disks). Meanwhile, parallel Deep Code Bug Auditor caught P0 `NaN h_scale` cascade (rows 10–19 `sig1=NaN`), P1/P2 finite/tz/empty-panel guards (`f4fc76d`).
- **Audit 3 (`AUDIT_3_PASSED`, `16:28:08Z`):** All 9 cloud checks passed (`disjoint_agents`, `game_engine_v2_null_identity`, `rollback_no_ping_pong`, `block_bootstrap_valid` `null_p_val=0.7705`, `resmlp_weight_change` `4.600177→4.608288`, `tcn_strict_causality` `future_perturb_diff=0.0`, `jensen_price_scenarios`, `tabular_multihead_smoke`, `gcs_roundtrip_sha256`).
- **20-Year Expanding vs Rolling Window Results (Non-Overlapping `2024–2026`, Game Engine v2 strictly proper XP):**

| Horizon (`n_eff`) | Best Model | Cum XP | Brier Skill | LogLoss Skill | Huber Skill | Pinball Skill | Expanding Best (XP) |
|---|---|---:|---:|---:|---:|---:|---|
| **`1d`** (`752`) | `rolling_20y__xgboost_cal` | **`+437.60`** | `+0.002496` | `+0.002203` | `+0.005854` | `+0.017767` | `xgboost_cal` (`+403.32`) |
| **`5d`** (`151`) | `rolling_20y__lightgbm` | **`+289.65`** | `+0.017989` | `+0.016313` | `+0.029847` | `+0.014710` | `xgboost_cal` (`+188.95`) |
| **`20d`** (`38`) | `rolling_20y__xgboost_cal` | **`+359.92`** | `+0.057391` | `+0.043229` | `+0.172970` | `+0.070183` | `lightgbm` (`+173.41`) |

  *Neural verification:* **`36/36`** PyTorch runs (`12/12` per horizon) verified genuinely updated parameters. `rolling_20y__resmlp_cal` achieved `+52.95` XP on `5d` (BSS `+0.008634`); `rolling_20y__causal_tcn_cal` improved Brier/LL/Pinball on `20d` (`+0.030243` / `+0.028362` / `+0.051251`, `-22.66` XP due to Huber `-0.144724`), while tabular GBDTs led overall. `linear_multihead` underperformed severely across all horizons.
- **Discovery Negative Result (`DSR >= 0.95` & `BY-FDR q <= 0.05`):** **`0 / 1,800`** total trials (`600` per horizon) survived multiple-testing correction.
- **Phase E Collective Intelligence (`5d`, `n = 964` common 5-agent non-overlapping steps):**
  - Effective independent agents **`K_eff = 4.106` / `5.0`** (disjoint feature spaces).
  - **Consensus Brier `0.248383`** beat EVERY individual agent (`agent_fear_vol=0.248719`, `agent_momentum=0.249231`, `agent_mean_reversion=0.249699`, `agent_macro_rates=0.255737`, `agent_cot_positioning=0.255875`).
  - Anti-circularity Newey–West HAC (`jsd_no_fv`, `lag=6`): to `log(|fut_move|)` `coef=+0.0165, t=+0.3632, p=0.7165` (null — no volatility information beyond trailing `rvol`); to `best_agent_brier` `coef=-0.0085, t=-1.7773, p=0.0758` (marginal negative slope).
- **Important Caveat:** `2024–2026` was a strong secular gold bull market, and `20d` has only `n_eff = 38` non-overlapping observations. Statistical significance tests across longer rolling windows (`2015–2026`) and `V100` vs CPU benchmarking remain next steps before promoting any champion.

### Experiment 05 — Multi-Decade (`2015–2026`) Smarter Models, Ensembles & Window Sensitivity
- **Date:** `2026-12-30` | **Commit:** `e9b2176` | **Job:** `1927294075032043520` (`pop-exp05-smarter-run-01`, `40m55s`, `JOB_STATE_SUCCEEDED`, `cpu`) | **Run Tag:** `20261230T164550Z`
- **Reports, Checkpoints & Charts:** [gold_exp05_smarter_models_report.md](reports/gold_exp05_smarter_models_report.md), [gold_exp05_20261230T164550Z.json](reports/gold_exp05_20261230T164550Z.json), `reports/figures/exp05_{5d_cum_xp,policy_brier_skill,scenario_fan}_20261230T164550Z.png`, `gs://pop-research-nidal-dev-66b40/models/checkpoints/exp05_20261230T164550Z/xgb_v2_{1d,5d,20d}_2026.ubj`.
- **Feature Store `v2`:** `gs://pop-research-nidal-dev-66b40/datasets/feature_store/v2/daily_mtf_macro_enriched.parquet` (`6,608` rows, `214` cols, `SHA-256: c000ef3367331acfacc2855429e7a05f6591c3aeba1941d0e4e830b7cf8e4afe`). Added unrevised **ALFRED `output_type=4`** initial prints (`CPI=6,608`, `PCE=6,346`, `NFP=6,599`, `UNRATE=6,599` anchored to `realtime_start + 1 BDay`), stationary MTF z-scores, `GLD`/`TIP`/`DXY` spreads, Kaufman ER, higher moments.
- **Data Audit Catch (Logged Honestly):** FRED `release_id=101` returned `3,885` daily target-rate/metadata log dates rather than ~8×/yr FOMC statement days, making `is_fomc_day`/`fomc_within_1d` noisy in `v2`. Replaced in **Exp 06 (`v3`)** with official scheduled `federalreserve.gov` statement URLs excluding unscheduled emergency cuts. Also note `PrequentialHedgeMeta` reset at each Jan 1 year boundary in Exp 05 (fixed to persist continuously across all 12 years in Exp 06).
- **12-Year Out-of-Sample Summary (`2015–2026`, `288/288` PyTorch runs verified updated parameters):**

| Horizon (`n_eff`) | Best Model | Cum XP | Brier Skill | LL Skill | Huber Skill | Pinball Skill | ECE | Boot `p(XP>0)` | Gate |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| **`1d`** (`3,014`) | `rolling_15y__prequential_hedge_meta` | **`+887.14`** | `+0.001104` | `+0.001000` | `-0.002851` | `+0.015633` | `0.0292` | **`0.0047`** | **`PASS`** |
| **`1d`** (`3,014`) | `expanding__prequential_hedge_meta` | `+858.04` | `+0.001635` | `+0.001472` | `-0.002924` | `+0.013780` | `0.0232` | **`0.0073`** | **`PASS`** |
| **`1d`** (`3,014`) | `expanding__val_stacked_ensemble` | `+829.08` | `+0.001599` | `+0.001427` | `-0.003258` | `+0.013825` | `0.0269` | **`0.0073`** | **`PASS`** |
| **`5d`** (`608`) | `exp_decay_5y__prequential_hedge_meta` | `-57.37` | `+0.001014` | `+0.000984` | `-0.014723` | `+0.006994` | `0.0341` | `0.5983` | `REJECT` |
| **`20d`** (`155`) | `rolling_15y__disagreement_gated_ens` | `+157.75` | `+0.013637` | `+0.011579` | `-0.008206` | `+0.015588` | `0.0529` | `0.3165` | `REJECT` |
| **`20d`** (`155`) | `rolling_15y__resmlp_v2_cal` | `+53.69` | `+0.013651` | `+0.009912` | `-0.045580` | `+0.024894` | `0.0458` | `0.4497` | `REJECT` |

- **Key Scientific Breakthroughs & Honest Caveats:**
  1. **First Promotion-Gate Passes (`1d`, `9/36` configs):** Online `prequential_hedge_meta` beat EVERY individual model on **4/4 window policies** on `1d` (`rolling_15y`, `expanding`, `rolling_10y`, `exp_decay_5y`), and **`9`** ensemble/meta configs passed `Brier>0 & Pinball>0 & p_boot<0.05 & ECE<=0.08` over 12 years including bear (`2015`), COVID (`2020`), rate shock (`2022`), and bull (`2024–26`).
  2. **Root-Cause Diagnosis for Exp 06:** Probability (`Brier`/`LL`) and quantile (`Pinball`) skills were **positive across `1d`, `5d`, AND `20d`**, yet **unshrunk point-return forecasts hurt `huber_skill` everywhere (`-0.001` to `-0.312`)** (e.g., `5d` 2015 tied null `brier_3c=0.66696` while losing `-214 XP` on raw `mu_hat`). Exp 06 directly introduces `fit_return_shrinkage_alpha` + `CQR` + `HAR-RV`.
  3. **Probabilistic Skill ≠ Automatic Trading Profit:** `1d` `net_excess_bps_total` varied sharply across policies (`expanding__prequential_hedge_meta` `+4,010.8 bps` vs `rolling_15y__prequential_hedge_meta` `-418.6 bps`). Forecasts should be used for probabilistic risk/regime sizing, not raw high-turnover trading.
  4. **Regime & Feature Evidence:** Edge concentrated in **high volatility** (`1d` `+360.1 XP`, `5d` `+91.7 XP`) and **falling real yields** (`1d` `+525.8 XP`). Top features across horizons validated **`v2` additions**: `alfred_cpi_surp_12m` (`#4` on `20d`), `gold_minus_tip_20d`, `gold_minus_dxy_20d`, `kaufman_er_20d`, `dist_low_60d`, `price_ma200_z`, `h1_body_eff_ma5`.
  5. **Phase E Collective Intelligence (`K_eff` & Consensus Advantage):** Consensus Brier beat **every single disjoint agent** on BOTH `5d` (`n=964`, `K_eff=4.106`, **`0.248383`** vs best `0.248719`) AND `20d` (`n=246`, `K_eff=3.443`, **`0.249282`** vs best `0.254914`). Disagreement (`jsd_no_fv`) remained statistically null for future volatility beyond trailing `rvol` (`5d p=0.7165`, `20d p=0.9893`).

---

### Experiment 06 — `HAR-RV` + `CQR` + Huber Return Shrinkage + `CatBoost` + `PatchTST` + `Soft MoE` + Official FOMC
- **Date:** `2026-12-30` | **Commit:** `221ebab` | **Job:** `6985258669034176512` (`pop-exp06-har-cqr-run-01`, `us-central1`, `32m55s`, `JOB_STATE_SUCCEEDED`, `cpu`) | **Run Tag:** `20261230T173029Z`
- **Reports, Checkpoints & Charts:** [gold_exp06_har_cqr_report.md](reports/gold_exp06_har_cqr_report.md), [gold_exp06_20261230T173029Z.json](reports/gold_exp06_20261230T173029Z.json), `reports/figures/exp06_{1d,5d}_cum_xp_20261230T173029Z.png`, `gs://pop-research-nidal-dev-66b40/models/checkpoints/exp06_20261230T173029Z/xgb_v2_{1d,5d,20d}_2026.ubj`.
- **Feature Store `v3`:** `gs://pop-research-nidal-dev-66b40/datasets/feature_store/v3/daily_mtf_macro_har.parquet` (`6,608` rows, `247` cols, `SHA-256: 98437c3ff11fef3648565cb212d3b3cb118028dd309cc1d8147f30c28b9f2c13`). Official `federalreserve.gov` FOMC statements (`fomc_official_count=162`, `OFFICIAL_VERIFIED`, excluding 8 unscheduled emergency cuts — note ~162 vs ~216 expected suggests some early 2000–2005 links may have been skipped), jump-robust `m5`/`h1` BV/Parkinson/Garman–Klass/VoV, `DFII5`/`T5YIE` slopes, rolling gold-vs-DXY/RY decoupling betas.
- **Pre-Launch Bug Audit (`5dd282ad`):** Caught & fixed **15 bugs** before Run 01 (`HARVolForecaster` zero-fill, `HorizonLedgerV2` NaN guards, `PatchTST` empty-train mismatch, FOMC emergency-cut look-ahead leakage, `DiscountedPrequentialHedge` annual reset, `Dirichlet` `NaN*0`, `MoE` static scalar/quantile heads). Succeeded on first run!
- **12-Year Out-of-Sample Summary (`2015–2026`, `n_features=126`, `48/48` PyTorch runs verified parameter updates per horizon):**

| Horizon (`n_eff`) | Best Model | Cum XP | Brier Skill | LL Skill | Huber Skill | Pinball Skill | PICP80 | PICP50 | ECE | Boot `p` | Gate |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`1d`** (`3,014`) | `rolling_15y__discounted_hedge_meta` | **`+1,794.37`** | `+0.001828` | `+0.001670` | `+0.000199` | `+0.025278` | `0.8059` | `0.5040` | `0.0161` | **`0.0007`** | **`PASS`** |
| **`1d`** (`3,014`) | `rolling_15y__val_stacked_ensemble` | `+1,786.05` | `+0.001714` | `+0.001575` | `+0.000173` | `+0.025583` | `0.8062` | `0.5040` | `0.0219` | **`0.0007`** | **`PASS`** |
| **`1d`** (`3,014`) | `rolling_15y__two_regime_soft_moe` | `+1,783.76` | `+0.001702` | `+0.001564` | `+0.000169` | `+0.025591` | `0.8052` | `0.5036` | `0.0216` | **`0.0007`** | **`PASS`** |
| **`1d`** (`3,014`) | `exp_decay_5y__catboost_cal_cqr` | `+1,550.02` | `+0.002383` | `+0.002193` | `+0.000138` | `+0.019592` | `0.7843` | `0.4824` | `0.0175` | **`0.0007`** | **`PASS`** |
| **`1d`** (`3,014`) | `rolling_15y__patchtst_dir_cqr` | `+991.29` | `+0.000085` | `+0.000065` | `+0.000677` | `+0.016964` | `0.7963` | `0.4983` | `0.0265` | **`0.0047`** | **`PASS`** |
| **`5d`** (`608`) | `rolling_15y__discounted_hedge_meta` | **`+295.44`** | `+0.001176` | `+0.001254` | `+0.000199` | `+0.017856` | `0.8158` | `0.5280` | `0.0418` | **`0.0247`** | **`PASS`** |
| **`5d`** (`608`) | `exp_decay_5y__val_stacked_ensemble` | `+264.07` | `+0.002447` | `+0.002308` | `-0.000457` | `+0.013164` | `0.8043` | `0.5164` | `0.0468` | `0.0440` | `REJECT` |
| **`20d`** (`155`) | `rolling_15y__discounted_hedge_meta` | `+171.33` | `+0.013793` | `+0.011329` | `-0.001549` | `+0.015074` | `0.8000` | `0.5097` | `0.0618` | `0.2538` | `REJECT` |
| **`20d`** (`155`) | `exp_decay_5y__discounted_hedge_meta` | `+143.22` | `+0.013675` | `+0.012061` | `+0.002738` | `+0.005318` | `0.7935` | `0.5548` | `0.0725` | `0.2412` | `REJECT` |
| **`20d`** (`155`) | `exp_decay_5y__patchtst_dir_cqr` | `-23.17` | **`+0.029347`** | **`+0.024684`** | **`+0.014965`** | `-0.063775` | `0.8065` | `0.4968` | `0.0637` | `0.5223` | `REJECT` |

- **Key Scientific Breakthroughs & Referee Check Queued for Exp 08a:**
  1. **First strict `5d` promotion-gate `PASS` (`+295.44 XP`, `p=0.0247`)** and **10/16** `1d` non-null models **`PASS`** (including standalone `PatchTST`, `CatBoost`, `LightGBM`, `Soft MoE`, `Val-Stacked`, and `Discounted Hedge`!).
  2. **More than doubled `1d` XP (`+887 → +1,794`, `MaxDD 381 → 65`)** and flipped `5d` (`-98 → +295`, `MaxDD 377 → 101`), with conformal `PICP_80` hitting `0.78–0.81` and `PICP_50` hitting `0.48–0.53` across horizons!
  3. **Critical Null-Fairness Audit (Queued in Exp 08a):** In Exp 06, `historical_drift_null` retained constant unscaled empirical quantiles while ML models used causal `HAR-RV` vol scaling + `CQR` offsets. **`Exp 08a`** equips the null itself with the exact same causal `HAR-RV + CQR` intervals and decomposes XP into `(xp_bs, xp_ll, xp_huber, xp_pinball)` to isolate pure ML feature skill from `HAR-RV` volatility skill!

### Experiment 07b — Pretrained `amazon/chronos-3-tiny` Daily Zero-Shot Benchmark
- **Date:** `2026-12-30` | **Commit:** `366c9d5` | **Job:** `5310132088274419712` (`us-west1`, `3m18s`, `JOB_STATE_SUCCEEDED`, `cpu`) | **Report:** [exp07b_chronos_daily_20261230T175519Z.json](reports/exp07b_chronos_daily_20261230T175519Z.json)
- **Results (`context_len=128`, zero-shot daily):**

| Horizon | `n_obs` | Cum XP | Brier Skill | LL Skill | Huber Skill | Pinball Skill | ECE | `PICP80` | `net_excess_bps` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`1d`** | `312` | **`-138.60`** | `-0.005759` | `-0.005693` | `-0.015556` | `+0.013934` | `0.0694` | `0.7532` | `+803.92` |
| **`5d`** | `608` | **`-1,588.94`** | `-0.023646` | `-0.021604` | `-0.048528` | `-0.017691` | `0.0843` | `0.8536` | `-2,191.46` |
| **`20d`** | `155` | **`-1,204.54`** | `-0.047364` | `-0.049397` | `-0.117491` | `-0.087786` | `0.1364` | `0.8968` | `-10,791.29` |

- **Conclusion (Negative Result):** Frozen univariate foundation model (`Chronos-3 Tiny`) underperformed our domain-specific multi-feature Exp 06 system by `+1,376` to `+1,933 XP` across all horizons (only positive metric: `1d` `Pinball Skill +0.0139`).

---

## 4. Open Limitations & Risks (For Paper Discussion)

1. **Spot vs Futures Basis:** Kaggle `2004–2026` intraday data is OTC spot `XAUUSD` (`Europe/Athens` broker server time converted to UTC), whereas Databento `GC.v.0` `1h` (`2010–2026`) is exchange-traded COMEX futures (78 rollovers, basis rising from `~$1` ZIRP to `+$14.73/oz` in 2025). Source channels are kept strictly separate.
2. **Macro & News Vintage Fidelity:** FRED series in `v2` use conservative per-series publication lags (`bday+1/2`, `DTWEXBGS` `+7d`, `FEDFUNDS` next-month `+3 bday`) and CFTC `088691` uses `+7d`, not historical ALFRED point-in-time vintages (`CPIAUCSL`, `PCEPI`, `PAYEMS` vintages + FOMC timestamps + GDELT 2.0 GKG BigQuery remain next steps). Legal traps documented: `ProsusAI/finbert` and `FNSPID` are non-commercial (`CC BY-NC`), and FRED ToS restricts commercial ML training.
3. **Sample Size & Bull-Market Regime (`2024–2026`):** `20d` horizon only has `n_eff = 38` non-overlapping observations, and `2024–2026` was a strong gold bull market; longer rolling windows (`2015–2026`) and block-bootstrap significance tests are required before claiming durable edge.
4. **Multiple Testing & Backtest Overfitting:** Evolutionary search and repeated annual hyperparameter updates must be audited with Deflated Sharpe Ratio / White's Reality Check / strict final holdout separation before claiming any discovery.
5. **Local Workstation Hygiene:** Original 45-day `data/` copies remain locally until explicitly removed after confirming GCS hashes (`migrate_to_gcs.ps1 -RemoveLocalAfterVerify`).

---

## 5. GCP Live Quota Limits & Parallel Execution Envelope (`nidal-dev-66b40`)

- **Global `CPUS_ALL_REGIONS = 12`** → max **`3` concurrent `e2-standard-4` Colab Enterprise runtimes globally** (`us-central1`, `us-east1`, `us-west1`).
- **Global `GPUS_ALL_REGIONS = 0`** → no GPUs currently usable despite regional `NVIDIA_V100_GPUS = 1` entries; requires Console quota increase (`https://console.cloud.google.com/iam-admin/quotas?project=nidal-dev-66b40`).
- **Per-region `SSD_TOTAL_GB = 250`** → Colab Enterprise consumes `100 GB` hidden boot SSD per active runtime (max 2 per region).

## 6. Post-Closure Roadmap (Deliberately Paused)

All work remaining after the **30 December 2026** research closure — including validation/multiple-testing controls, `HAR+CQR` null decomposition (`exp08a` draft), feature-group ablations and `2006–2026` extended walk-forward (`exp08b` draft), decision-system research, and infrastructure hardening — is tracked strictly in [FUTURE_WORK_AND_RESEARCH_ROADMAP.md](FUTURE_WORK_AND_RESEARCH_ROADMAP.md).

1. **In-flight job (`pop-exp07a-gdelt-ablation-01`, `6128714097107140608`, `us-east1`):** Allowed to complete naturally; not interrupted.
2. **No new jobs started:** Automatic continuation and launches paused as of 30 December 2026.
3. **Local workstation hygiene:** Legacy local 45-day `data/` folder remains `.gitignore`d and untouched locally (never committed to Git).
