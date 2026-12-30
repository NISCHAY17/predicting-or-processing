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
| Multi-timeframe (`1m`/`5m`/`15m`/`30m`/`1h`/`4h`/`1d` + Macro + COT + Calendar) feature store (`v1`) | Complete & Verified | `datasets/feature_store/v1/` (`SHA-256: 3736c8b0...41ab23`, `cot_rows=5,164`, `Europe/Athens→UTC`) |
| Phase A Cross-Source Audit (`XAU_1h` vs `GC.v.0 1h`) | Complete & Verified | Job `6555164904620294144`, `reports/reconciliation_xau_vs_gcv0.md` |
| Audit 3 Cloud Verification Suite (9 checks) | **Passed (100%)** | `reports/audit3_verification.json` (`AUDIT_3_PASSED`) |
| Exp 04 — 20y Walk-Forward (`1d`/`5d`/`20d`), Discovery (DSR+BY-FDR), & Phase E Collective Intelligence | Complete & Executed | Job `2532324537471598592` (`JOB_STATE_SUCCEEDED`), `reports/gold_self_evolving_market_research.md` |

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

---

## 4. Open Limitations & Risks (For Paper Discussion)

1. **Spot vs Futures Basis:** Kaggle `2004–2026` intraday data is OTC spot `XAUUSD` (`Europe/Athens` broker server time converted to UTC), whereas Databento `GC.v.0` `1h` (`2010–2026`) is exchange-traded COMEX futures (78 rollovers, basis rising from `~$1` ZIRP to `+$14.73/oz` in 2025). Source channels are kept strictly separate.
2. **Macro & News Vintage Fidelity:** FRED series in `v2` use conservative per-series publication lags (`bday+1/2`, `DTWEXBGS` `+7d`, `FEDFUNDS` next-month `+3 bday`) and CFTC `088691` uses `+7d`, not historical ALFRED point-in-time vintages (`CPIAUCSL`, `PCEPI`, `PAYEMS` vintages + FOMC timestamps + GDELT 2.0 GKG BigQuery remain next steps). Legal traps documented: `ProsusAI/finbert` and `FNSPID` are non-commercial (`CC BY-NC`), and FRED ToS restricts commercial ML training.
3. **Sample Size & Bull-Market Regime (`2024–2026`):** `20d` horizon only has `n_eff = 38` non-overlapping observations, and `2024–2026` was a strong gold bull market; longer rolling windows (`2015–2026`) and block-bootstrap significance tests are required before claiming durable edge.
4. **Multiple Testing & Backtest Overfitting:** Evolutionary search and repeated annual hyperparameter updates must be audited with Deflated Sharpe Ratio / White's Reality Check / strict final holdout separation before claiming any discovery.
5. **Local Workstation Hygiene:** Original 45-day `data/` copies remain locally until explicitly removed after confirming GCS hashes (`migrate_to_gcs.ps1 -RemoveLocalAfterVerify`).

---

## 5. Planned Next Phase (Not Yet Started)

1. **Multi-Decade Window Sensitivity & Significance:** Run `10y` and `15y` rolling vs expanding walk-forward across `2015–2026` with paired block-bootstrap and Clark–West tests (testing whether rolling GBDT edge persists outside the `2024–2026` bull market).
2. **Phase D Expansion (Macro Vintages & News):** Add ALFRED point-in-time vintage series (`CPIAUCSL`, `PCEPI`, `PAYEMS`), historical FOMC decision timestamps, and GDELT 2.0 GKG BigQuery (`gdelt-bq.gdeltv2.gkg_partitioned`, strictly `_PARTITIONTIME`-filtered). Note licensing traps (`ProsusAI/finbert` and `FNSPID` are non-commercial `CC BY-NC`; FRED ToS restricts commercial ML).
3. **Pretrained & GPU Benchmarks:** Benchmark daily-horizon `Chronos-3 Tiny` / `TTM-R2` / `PatchTST` and compare `NVIDIA_V100_GPUS=1` vs `e2-standard-4` CPU.
4. **Local Workstation Hygiene:** Confirm before removing legacy local 45-day `data/` folder (`cloud/migrate_to_gcs.ps1 -RemoveLocalAfterVerify`).
