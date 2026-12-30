# Initial Research Report — COMEX Gold Futures (`GC`) Foundational Pipeline

**Project:** PREDICTING or Processing  
**Dataset:** Databento `GLBX.MDP3` (`ohlcv-1m`, parent `GC.FUT`)  
**Sample Window:** `2026-11-13T05:14:33Z` to `2026-12-28T05:14:33Z` (45 days, query cost `$0.5266`)  
**Forecast Horizon:** 5-minute forward roll-free log return (`target_fwd_ret_5m`) and direction (`target_fwd_up_5m`)  

---

## 1. Symbol Mapping & Data Coverage

- **Dataset Coverage (`GLBX.MDP3`, `ohlcv-1m`):** `2010-06-06T00:00:00Z` to `2026-12-30T05:14:33Z`.
- **Symbology Resolution:** `GC.FUT` (`stype_in="parent"`) resolved `662` instruments (outright contracts and calendar spreads); `GC.v.0` (`stype_in="continuous"`) resolved `1` continuous instrument.
- **Outright Filtering:** Calendar spreads (e.g., `GCG7-GCJ7`) were excluded via regex `^GC[FGHJKMNQUVXZ]\d{1,2}$`, leaving active front-month outrights `GCZ6` and `GCG7`.

---

## 2. Data Quality & Rollover Audit

| Metric | Observed Value | Status |
|---|---:|---|
| Front-month continuous rows | `40,906` | Pass |
| Timestamp span | `2026-11-13T05:15:00Z` – `2026-12-28T05:14:00Z` | Pass |
| Duplicate `(timestamp, symbol)` bars | `0` | Pass |
| Non-monotonic timestamps | `0` | Pass |
| OHLC consistency violations | `0` | Pass |
| Non-positive prices | `0` | Pass |
| Zero-volume bars | `0` | Pass |
| Expected Globex session minutes | `42,780` | — |
| Observed unique minutes | `40,906` | — |
| Missing session minutes | `1,875` (`4.3829%`) | Pass (`<= 5.0%`) |
| Rollovers detected | `1` (`GCZ6` → `GCG7` at `2026-11-25T00:00:00Z`) | Handled |

**Notes on Data Quality:**
- Databento flagged two degraded-quality dates within the window (`2026-11-15` and `2026-11-22`).
- The `4.3829%` missing session minutes reflect both normal low-activity gaps and US holiday schedule reductions (Thanksgiving and Christmas) not yet modeled in the standard Globex calendar.
- At the `GCZ6` → `GCG7` rollover (`2026-11-25T00:00:00Z`), `GCZ6` closed at `3545.4` and `GCG7` at `3575.1` (`+29.70` price gap). `raw_log_return_1m` was masked (`null`) on the exact rollover bar, and `adj_close` was Panama-canal back-adjusted so technical indicators remain continuous without artificial roll-gap spikes.

---

## 3. Chronological Split & Baseline Model Results

After dropping initial rolling-window warmup and tail-horizon nulls (`40,756` usable rows), data was split strictly chronologically with a `15`-bar (`15m`) embargo between partitions:

- **Train (`24,471` rows):** `2026-11-13T06:15:00Z` – `2026-12-09T05:55:00Z`
- **Validation (`8,157` rows):** `2026-12-09T06:11:00Z` – `2026-12-17T04:10:00Z`
- **Test (`8,128` rows):** `2026-12-17T04:26:00Z` – `2026-12-28T05:14:00Z`

All models used the 11 strictly causal baseline features (`ret_1m`, `ret_5m`, `ret_15m`, `ret_60m`, `dist_vwap_bps`, `rsi_14`, `atr_14_bps`, `vol_log1p`, `vol_z_60`, `rvol_15m_bps`, `rvol_60m_bps`). Execution cost was modeled at `1.0 bps` one-way on non-overlapping 5-minute steps.

### Out-of-Sample Test Set (`n = 8,128`, `base_rate_up = 0.4926`)

| Model | Run ID | Brier Score | Brier Skill Score | Log Loss | ROC-AUC | Pearson IC | Spearman IC | Net Mean (bps/trade) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `climatology_null` | `20261230T131533Z_12f6bb6e` | `0.250107` | `-0.000646` | `0.693361` | `0.500000` | — | — | `+0.1254`* |
| `logistic_l2_baseline` | `20261230T131533Z_24075e28` | `0.250039` | `-0.000374` | `0.693226` | `0.506733` | `-0.013726` | `-0.003371` | `-0.2418` |
| `ridge_return_baseline` | `20261230T131533Z_089f9cfc` | `0.250252` | `-0.001227` | `0.693653` | `0.492561` | `-0.027348` | `-0.026496` | `-0.2097` |

*\*`climatology_null` had a constant training `P(up) = 0.479915`, which exceeded the `0.02` symmetric threshold and held a static `-1` position with zero subsequent turnover.*

### Validation vs. Test Generalization

- `logistic_l2_baseline` achieved `ROC-AUC = 0.5169` (Train) and `0.5250` (Val, `Spearman IC = 0.0576`, `BSS = +0.001013`), but degraded to `ROC-AUC = 0.5067` (`Spearman IC = -0.0034`, `BSS = -0.000374`) on Test.
- `ridge_return_baseline` showed `Pearson IC = 0.0510` (Train) and `0.0177` (Val), turning negative (`-0.0273`) on Test.
- Gross edge (`+0.0620 bps/trade` for Logistic on Test) was completely erased by `1.0 bps` one-way transaction costs (`-0.2418 bps/trade` net).

**Key Finding:** Static linear combinations of raw 1-minute technical indicators at a 5-minute horizon do **not** generalize out-of-sample on `GC` and are not viable after transaction costs. This negative result is preserved in `experiments/registry.jsonl`.

---

## 4. Limitations

1. **Short Sample Window (45 days):** Covers only one contract rollover (`GCZ6` → `GCG7`) and a holiday-heavy period (late Nov – late Dec 2026).
2. **Holiday Calendar:** Missing-minute auditing uses standard CME Globex hours (`18:00–17:00 ET`) without US/CME holiday early-close schedules.
3. **Single Horizon (5m) & Linear Models Only:** No regime conditioning (volatility/session state), non-linear interactions, or multi-horizon evaluation yet.
4. **No Macro / News / Cross-Asset Context:** `GC` is heavily driven by USD, real yields, and scheduled macro releases (CPI, FOMC, NFP), which are not yet included.

---

## 5. Next Experiments

1. **Expand Historical Sample & Walk-Forward Validation:** Pull 12–24 months of `GC.FUT` `ohlcv-1m` across multiple roll cycles and market regimes, and evaluate rolling walk-forward folds rather than a single split.
2. **Multi-Horizon & Session-Conditioned Analysis:** Test `15m`, `60m`, and `240m` horizons where signal-to-cost ratio is more favorable, and segment performance by Asian / London / NY COMEX sessions.
3. **Volatility-Normalized & Non-Linear Baselines:** Evaluate XGBoost/LightGBM and volatility-standardized targets (`ret / rvol_60m`) with strict multiple-testing controls before launching autonomous pattern discovery.
