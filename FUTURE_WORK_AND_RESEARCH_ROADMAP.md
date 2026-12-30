# Future Work and Research Roadmap

**Project:** PREDICTING / Processing  
**Submission:** LGP AI/ML CL Team 2 — Nischay (Team Lead), Arjun Patil (Team Member), Shashwat (Team Member)  
**Document Status:** Proposed post-closure roadmap — created **30 December 2026**

> **Important Scope Notice:** This roadmap represents the **next research phase after the 30 December 2026 research closure** documented in [PROGRESS.md](PROGRESS.md). It is kept strictly separate from the historical narrative so proposed work is never confused with completed results. **No item marked `Not started` below has been executed**, and no live automated trading execution is part of this plan.

---

## Completed Pre-Closure Foundation (Reference Only)

For clarity against proposed items below, the following baseline assets already exist as of 30 December 2026:

- Cloud-only data warehouse on GCS (`datasets/`), reconciliation report (`XAU_1h` vs `GC.v.0 1h`, `Europe/Athens -> UTC`), and versioned Feature Stores `v1`–`v3` (`v4` build queued inside in-flight `pop-exp07a-gdelt-ablation-01`).
- Completed cloud experiments **Exp 01** (`5m` GC linear baselines), **Exp 02** (`15m`/`60m` adaptive TTM-R2 / Chronos-3 Tiny / LinUCB), **Exp 03** (`2001–2026` aging `5d` + Game Engine v1), **Exp 04** (`2024–2026` 20y walk-forward + DSR/BY-FDR discovery + Phase E collective intelligence), **Exp 05** (`2015–2026` 4-policy smarter models), **Exp 06** (`2015–2026` `HAR-RV` + `CQR` + Huber shrinkage + `CatBoost` + `PatchTST` + `Soft MoE` + continuous `DiscountedPrequentialHedge`), and **Exp 07b** (zero-shot daily `amazon/chronos-3-tiny` benchmark).
- Unexecuted draft scripts committed prior to closure: `learning/exp08a_null_decomp.py` and `learning/exp08b_ablation_21y.py` (awaiting future authorization).

---

## Priority 1 — Validation (Highest Scientific Priority)

| Task | Priority | Status | Reason | Dependencies | Deliverable | Acceptance Criteria |
|---|---|---|---|---|---|---|
| Independent chronological holdout (`2027+` forward shadow window) | High | Not started | Eliminates selection bias from iterating Exp 01–06 on `2015–2026`. | Locked Exp 06 model artifact & feature schema `v3`. | Forward shadow evaluation log & report. | Zero hyperparameter edits during shadow window; metrics logged on matured non-overlapping dates. |
| Paired statistical comparison vs `Chronos-3 Tiny` | High | Not started | Exp 07b (`n=312` on `1d`, `608` on `5d`, `155` on `20d`) compared summary scores, not matched paired tests on identical dates. | Aligned per-date predictions from Exp 06 & Exp 07b on identical `step_te` dates. | Diebold–Mariano / circular block-bootstrap paired report. | Identical evaluation index across all horizons; p-values and effect sizes reported with HAC/block correction. |
| Multiple-testing correction across all model & policy trials | High | Not started | Exp 05–06 evaluated dozens of `(model, policy, horizon)` variants without family-wise adjustment beyond per-model bootstrap `p`. | Full trial matrix of Exp 04–06 OOS loss series. | White's Reality Check / Hansen SPA / Benjamini–Yekutieli table. | Adjusted `q`-values computed over full search space; claims downgraded where `q > 0.05`. |
| Bootstrap confidence intervals for skill scores | High | Not started | Point estimates (e.g., `Brier Skill +0.0018`, `20d +0.0138`) need uncertainty bands, especially for `n_eff=155`. | Per-step matured score series from Exp 06. | 95% moving-block bootstrap CI tables & plots. | Block length tuned to horizon autocorrelation; intervals reported for Brier, LL, Huber, Pinball, and XP. |
| Regime-specific evaluation (crisis, bear, rate shock, bull) | High | Not started | Exp 05 showed edge concentrated in high-vol & falling-real-yield regimes; Exp 06 lacks full per-year & per-regime breakdown against a matched null. | Per-step Exp 06 predictions & causal regime labels. | Year-by-year (`2015–2026`) and regime-stratified scorecard. | Every regime reports `n_obs`, proper scores, ECE, PICP, and drawdown with zero look-ahead regime labeling. |
| Cost and slippage sensitivity sweep | High | Not started | Secondary execution-track `net_excess_bps` varied sharply across policies (`-418` to `+8,960 bps`) using a fixed `1.0 bps` one-way fee. | Per-step active signals & turnover series. | Break-even cost curve (`0.5–10.0 bps` one-way + volatility slippage). | Identifies exact transaction cost threshold where gross excess return reaches zero for each model. |
| Calibration & interval coverage validation | High | Not started | Confirm conformal `PICP80`/`PICP50` hold conditionally across volatility states (not just marginally) and audit reliability curves. | Out-of-sample probability & quantile predictions. | Reliability diagrams, conditional coverage tables, Kupiec/Christoffersen tests. | Marginal `PICP80` within `0.78–0.82` and no severe under-coverage during high-vol terciles. |

---

## Priority 2 — Ablations (Isolate Causal Drivers of Exp 06 Gains)

| Task | Priority | Status | Reason | Dependencies | Deliverable | Acceptance Criteria |
|---|---|---|---|---|---|---|
| `HAR-RV` null control & XP decomposition | High | Not started | In Exp 06, `historical_drift_null` kept constant unscaled empirical quantiles while ML models used causal `HAR-RV` + `CQR`; must isolate pure ML skill from volatility forecasting. | Existing draft `learning/exp08a_null_decomp.py` (unexecuted). | `HAR+CQR` null vs trailing-vol null report with exact `xp_bs + xp_ll + xp_huber + xp_pinball == cum_xp`. | Null equipped with identical causal `HAR-RV` + `CQR`; component sums match total XP to floating-point precision. |
| `CQR` conformal calibration ablation | High | Not started | Verify `CQR` contribution to `Pinball Skill` and `PICP80`/`PICP50`, including asymmetric lower/upper tail offsets for `PatchTST` on `20d`. | Exp 06 base quantile outputs. | Paired with-CQR vs without-CQR ablation table. | Measures exact delta in Pinball loss, `PICP80`, `PICP50`, and interval width per horizon. |
| Huber return-mean shrinkage ablation | High | Not started | Exp 06 flipped `1d` Huber skill positive using `fit_return_shrinkage_alpha`; confirm shrinkage magnitude (`alpha`) stability across folds. | Exp 06 fold validation sets. | `alpha` time-series & raw vs shrunk Huber loss table. | Documents chosen `alpha` distribution and out-of-sample Huber delta vs `alpha=0` and `alpha=1`. |
| `TwoRegimeSoftMoE` gating ablation | Medium | Not started | `Soft MoE` (`+1,783.76 XP`) performed close to `Val-Stacked` (`+1,786.05 XP`) on `1d rolling_15y`; verify whether gating adds statistically meaningful gain. | Validation expert predictions & regime gate inputs. | Paired `Soft MoE` vs static `Val-Stacked` comparison. | Reports gating-weight trajectories and block-bootstrap difference test between MoE and static stacking. |
| `DiscountedPrequentialHedge` hyperparameter sensitivity | Medium | Not started | Exp 06 used fixed `eta=0.35`, `zeta=0.985` continuously across years; verify sensitivity vs Exp 05 annual resets. | Per-step expert loss vectors across `2015–2026`. | Grid sensitivity heatmap (`eta`, `zeta`) & continuous-vs-reset comparison. | Checks performance plateau (no fragile single-point optimum) without tuning on final holdout. |
| Leave-one-feature-group-out ablation (`v3` & `v4`) | High | Not started | Quantifies marginal contribution of COT, FRED real yields/GVZ, ALFRED prints, Kaggle 6.8M-row intraday rollups, cross-assets, FOMC calendar, and GDELT events. | Draft `learning/exp08b_ablation_21y.py` (unexecuted); `pop-exp07a-gdelt-ablation-01` (currently running on `us-east1`). | Feature-group ablation delta table & chart across `1d`/`5d`/`20d`. | Exact dropped column counts verified; delta vs full feature set reported against matched `HAR+CQR` null. |

---

## Priority 3 — Forecasting Research & Generalisation

| Task | Priority | Status | Reason | Dependencies | Deliverable | Acceptance Criteria |
|---|---|---|---|---|---|---|
| Longer-horizon & extended-history generalisation (`2006–2026`) | High | Not started | Exp 06 evaluated `2015–2026` (`20d n_eff=155`), leaving GFC 2008, QE 2009–2011, and 2013 crash outside test metrics. | Feature Store `v3`; draft `learning/exp08b_ablation_21y.py` (unexecuted). | 21-year expanding walk-forward report (`~260` `20d` non-overlapping obs). | Strict causal imputation for pre-2008 missing series (`GVZ`, etc.); year-by-year results recorded. |
| Distribution-shift & structural-break testing | Medium | Not started | Gold-vs-real-yield & basis regimes shifted materially during 2022–2026; models need explicit drift detection. | `beta_au_ry`, `beta_au_dxy`, basis series. | Change-point analysis & rolling skill decay plots. | Quantifies forecast loss change around verified macro breaks (e.g., 2020, 2022). |
| Feature importance stability across decades | Medium | Not started | Rank-correlation check to verify whether top features (`cot_pm`, `gvz_vix_ratio`, `fred_real_yield_10y`, `m5j_log_rv`) stay stable or rotate wildly. | Per-fold feature gain tables from all annual folds. | Rank stability matrix (Spearman / Jaccard top-15 overlap). | Reports persistent vs transient predictors across 2006–2026 sub-periods. |
| Regime-robustness & abstention thresholds | Medium | Not started | Evaluate explicit selective prediction (abstaining when epistemic disagreement or volatility uncertainty exceeds threshold). | Ensemble member probabilities & uncertainty metrics. | Coverage-vs-proper-score risk-coverage curves. | Demonstrates measurable loss reduction per covered bar without cherry-picking thresholds post hoc. |
| Pretrained temporal model fine-tuning (`TTM-R2` / `Chronos-3` / `PatchTST`) | Medium | Blocked (quota) | Zero-shot `Chronos-3 Tiny` underperformed Exp 06 daily; fine-tuning daily `TTM-R2` & multi-horizon `PatchTST` needs GPU quota (`GPUS_ALL_REGIONS = 0`). | GCP quota increase for `GPUS_ALL_REGIONS >= 1` (`NVIDIA_V100` or `L4`). | CPU vs GPU benchmark + fine-tuned multi-horizon comparison. | Checkpoint weights verified changed, wall-clock & dollar cost recorded, scored identically vs Exp 06. |
| Historical news sentiment & FOMC calendar audit | Medium | In progress (partial) | `pop-exp07a-gdelt-ablation-01` tests GDELT 2.0 Events (`2015–2026`); `gkg_partitioned` (`2,332.81 GB`) exceeded free-tier cap; `fomc_official_count=162` vs `~216` expected needs 2000–2005 link audit. | Exp 07a completion; explicit cost approval before any paid BigQuery scan. | Audited FOMC 2000–2026 table + GDELT ablation conclusion. | Missing early FOMC dates verified against Fed archives; paid scan only executed after cost sign-off & license review. |
| Computational efficiency & profiling | Low | Not started | Exp 06 took `32m55s` on `e2-standard-4` CPU (`2 policies × 12 years × 3 horizons`). | Profile logs from cloud execution. | Latency/cost-per-fold breakdown & optimization note. | Identifies runtime bottlenecks (CatBoost vs PatchTST vs I/O) without altering mathematical outputs. |

---

## Priority 4 — Decision-System Research (Research Only — No Live Trading)

> *Note: Per project engineering rules, automated real-money execution is strictly prohibited. All tasks below are offline simulation & decision-theory research only.*

| Task | Priority | Status | Reason | Dependencies | Deliverable | Acceptance Criteria |
|---|---|---|---|---|---|---|
| Separate forecasting layer from decision policy layer | High | Not started | Prevents confusing probabilistic skill (`Brier`/`Pinball`) with noisy thresholded `argmax` returns. | Calibrated forecast store (`probs_3`, `mu`, `P10..P90`). | Clean interface contract & decision-layer module specification. | Forecasting models output distributions only; policy layer consumes frozen forecasts read-only. |
| Entry, exit & holding-period formulation | Medium | Not started | Naive sign-flipping at `1d` creates high turnover (`977–1,495` in Exp 06) and cost drag. | Forecasted distributions + cost model. | Offline simulation comparing hysteresis / deadzone / holding policies. | Turnover reduced materially with full disclosure of negative cases. |
| Risk-adjusted expectancy & drawdown constraints | Medium | Not started | High `Brier Skill` does not guarantee bounded portfolio drawdowns or favorable Sortino/Calmar. | Simulated decision return series. | MaxDD, CVaR-95, turnover, and Sharpe/Sortino sensitivity report. | Evaluated on strictly out-of-sample chronological periods with bootstrap CIs. |
| Coverage vs precision frontier | Medium | Not started | Quantifies trade-off between abstaining (`P(flat)`) and acting on high-confidence tail probabilities. | Calibrated 3-class probabilities. | Precision-coverage & expectancy-coverage plots. | Thresholds selected strictly on purged validation folds and tested untouched on holdout. |
| Execution-cost & roll/session microstructure modelling | Medium | Not started | Daily `GC=F` close neglects bid-ask spread, session liquidity, and futures roll costs. | Existing `GC.FUT` 1m & `GC.v.0` 1h basis/roll audits. | Session- and volatility-scaled cost model spec. | Includes dynamic spread spikes around FOMC/CPI/NFP & roll windows. |
| Trade-outcome calibration | Low | Not started | Verify predicted quantile tails (`P10`/`P90`) correspond accurately to simulated adverse excursion / realized losses. | Simulated decision log + quantile forecasts. | Tail-loss calibration report. | Realized 10th-percentile loss matches predicted `P10` within bootstrap uncertainty. |

---

## Priority 5 — Infrastructure & MLOps Hardening

| Task | Priority | Status | Reason | Dependencies | Deliverable | Acceptance Criteria |
|---|---|---|---|---|---|---|
| Immutable dataset versioning & automated schema checks | Medium | In progress (partial) | Manual `_SUCCESS.json` manifests exist for `v1`–`v3`, but need automated enforcement against accidental overwrites/schema drift. | GCS versioning / manifest validator. | Automated manifest check script & CI schema gate. | Any column drop/dtype change/missing checksum fails validation before training starts. |
| Centralized experiment tracking (MLflow / W&B / SQLite-in-GCS) | Medium | Not started | Early Exp 01 used `experiments/registry.jsonl`; Exp 04–06 wrote standalone JSON reports in `reports/`. | Unified metric schema across Exp 01–06+. | Single queryable experiment registry schema & migration tool. | All historical runs (`01–07b`) indexed with commit hash, dataset SHA-256, runtime, and cost. |
| Formal model registry & promotion state machine | Low | Not started | Model checkpoints (`*.ubj`, `*.pt`) live in GCS folders without formal lifecycle tags (`staging`, `champion`, `archived`). | `champion_challenger.py` + GCS metadata tags. | Versioned model registry manifest with rollback pointers. | Every promotion/rollback records dataset checksum, gate results, and immutable prior artifact URI. |
| One-command cloud reproducibility runner | Medium | Not started | Notebooks currently hardcode project/bucket identifiers and tarball paths. | Parameterized config (`POP_GCP_PROJECT`, `POP_GCS_BUCKET`). | Parameterized launcher & `environment.lock` for cloud runtimes. | Clean-account reproduction documented using only environment variables and public repo code. |
| Automated unit, leakage & CI checks (GitHub Actions) | Medium | Not started | Static lint (`ruff`) & Audit 3 ran manually; automated PR CI prevents regressions. | Public GitHub repo + non-data unit test subset. | `.github/workflows/ci.yml` running lint + synthetic leakage tests. | Passes on clean checkout with zero secrets, zero paid API calls, and zero restricted datasets. |
| Live data-drift & feature-staleness monitoring | Low | Not started | External APIs (FRED, CFTC, Yahoo, GDELT) silently change schemas, lag, or rate-limit (observed in `cot_rows=0` & GDELT `429`). | Canonical ingestion schemas. | Automated staleness, null-rate & schema-hash monitor alerts. | Flags missing rows, constant columns, or schema changes immediately on ingestion. |

---

## Closing Note

This roadmap is intentionally aspirational and unexecuted beyond the items explicitly marked `In progress (partial)`. Completing **Priority 1 (Validation)** and **Priority 2 (`HAR-RV` / `CQR` & feature-group ablations)** is the essential scientific prerequisite before drawing stronger publication claims from Exp 06 or pursuing any downstream decision-system research.
