# PREDICTING or Processing — Research Progress Log

> **Purpose:** Living chronological lab notebook for **PREDICTING or Processing**, documenting exact data provenance, costs, experiments (including failed runs and negative results), statistical safeguards, findings, and open questions for research paper preparation.  
> **Guiding Question:** *Is the system genuinely learning to predict changing market behaviour—or merely processing and overfitting patterns from the past?*  
> **Execution Policy:** Strict **Cloud-Only Execution** on GCP Colab Enterprise (`nidal-dev-66b40`, `us-central1`) with canonical storage in Google Cloud Storage (`gs://pop-research-nidal-dev-66b40/`).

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
| Multi-timeframe (`1m`/`5m`/`15m`/`30m`/`1h`/`1d` + Macro) aging training | **Not Started** | Ready to design & launch upon user go-ahead |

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
| **GDELT DOC 2.0** | Global news volume/tone query | Returned `0` rows in initial run (API window/rate limits); left null, never fabricated | `$0.00` |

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

---

## 4. Open Limitations & Risks (For Paper Discussion)

1. **Spot vs Futures Basis:** Kaggle `2004–2026` intraday data is OTC spot `XAUUSD` (tick/broker volume, no contract rollovers), whereas Databento `GC.v.0` `1h` (`2010–2026`) is exchange-traded COMEX futures. Cross-source basis/timestamp reconciliation is required before fusing them.
2. **Macro & News Vintage Fidelity:** FRED series are lagged `+1` trading day, not historical ALFRED point-in-time vintages (minor revision bias possible on revised macro prints). Historical high-impact news calendar timestamps (FOMC/CPI/NFP) and multi-year GDELT/sentiment archives are not yet ingested.
3. **Drift vs Excess Return Target:** Directional binary targets on raw Gold returns confound drift with tactical alpha; future experiments should test **drift-adjusted / excess-return targets** and **probability calibration around trailing climatology**.
4. **Multiple Testing & Backtest Overfitting:** Evolutionary search and repeated annual hyperparameter updates must be audited with Deflated Sharpe Ratio / White's Reality Check / strict final holdout separation before claiming any discovery.
5. **Local Workstation Hygiene:** Original 45-day `data/` copies remain locally until explicitly removed after confirming GCS hashes (`migrate_to_gcs.ps1 -RemoveLocalAfterVerify`).

---

## 5. Planned Next Phase (Not Yet Started)

1. **Cross-Source Data Audit:** Reconcile Kaggle `XAU_1h_data.parquet` vs Databento `gc_v0_1h_2010_2026.parquet` (price basis, timezone offset, missing hours, spike detection).
2. **Multi-Timeframe Causal Feature Store (`2004–2026`):** Align `1m`, `5m`, `15m`, `30m`, `1h`, and `4h` technical indicators (`RSI`, session `VWAP`, `ATR`, realized vol, volume z-score) with `FRED` fear/real-yield, `CFTC COT`, and cross-asset daily context — persisted to GCS.
3. **Drift-Adjusted Aging & Game-Engine v2:** Train small fast learners (`XGBoost`, calibrated `LightGBM`/linear, compact `PyTorch` MLP/TCN) and `DEAP` strategy evolution on **excess return / regime-gated abstention** rather than raw direction, testing whether tactical alpha genuinely survives out-of-sample across 2005–2026.
4. **High-Impact News / Event Layer:** Integrate timestamped macro release calendar (FOMC/CPI/NFP) and multi-year news/sentiment history where verifiable point-in-time timestamps exist.
5. **Collective Intelligence Engine:** Run independent specialized agents (momentum, mean-reversion, macro/real-yield, fear/volatility, COT positioning) and measure whether agent disagreement predicts realized volatility and forecast error.
