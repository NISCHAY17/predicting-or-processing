# Adaptive Outcome-Driven Learning Report — COMEX Gold Futures (`GC`)

**Run Tag:** `20261230T143437Z`  
**Executed At (UTC):** `2026-12-30T14:37:41.479152+00:00`  
**Dataset URI:** `gs://pop-research-nidal-dev-66b40/datasets/processed/gc_1m_features.parquet` (`SHA-256: ABF68376B12A7B8E9ED9AEC9FEA199FBDAC41CF335663A10F0F3496207F9EAC0`)  
**Status:** `COMPLETED_IN_CLOUD`

## 15m Forecasting Learner

- **Active Champion:** `xgb-v0-20261230T143437Z`
- **TTM-R2 Status:** trained (2048 windows, uri=gs://pop-research-nidal-dev-66b40/models/checkpoints/ttm_r2_15m/init_20261230T143437Z.pt)
- **Chronos-3 Tiny Status:** loaded (amazon/chronos-3-tiny)
- **Batched Update Cycles:** `40`
- **Matured Replay Records (Val):** `12220`

### Untouched Holdout Test Results (Non-Overlapping Horizon Steps)

| Model | n_eff | Brier | Log Loss | Huber | ECE (10-bin) |
|---|---:|---:|---:|---:|---:|
| `climatology_null` | `536` | `0.250141` | `0.693431` | `0.00000059` | `0.0177` |
| `logistic_l2_baseline` | `536` | `0.251888` | `0.696959` | `0.00000059` | `0.0253` |
| `ridge_return_baseline` | `536` | `0.250967` | `0.695087` | `0.00000060` | `0.0160` |
| `xgb_frozen_baseline` | `536` | `0.253036` | `0.699474` | `0.00000060` | `0.0378` |
| `active_champion_adaptive` | `536` | `0.253036` | `0.699474` | `0.00000060` | `0.0378` |
| `ttm_r2_primary` | `535` | `0.260782` | `0.716321` | `0.00000069` | `0.0725` |
| `chronos3_tiny_frozen` | `268` | `0.258262` | `0.719447` | `0.00000069` | `0.0733` |

## 60m Forecasting Learner

- **Active Champion:** `xgb-v0-20261230T143437Z`
- **TTM-R2 Status:** trained (2048 windows, uri=gs://pop-research-nidal-dev-66b40/models/checkpoints/ttm_r2_60m/init_20261230T143437Z.pt)
- **Chronos-3 Tiny Status:** loaded (amazon/chronos-3-tiny)
- **Batched Update Cycles:** `20`
- **Matured Replay Records (Val):** `12175`

### Untouched Holdout Test Results (Non-Overlapping Horizon Steps)

| Model | n_eff | Brier | Log Loss | Huber | ECE (10-bin) |
|---|---:|---:|---:|---:|---:|
| `climatology_null` | `134` | `0.248643` | `0.690430` | `0.00000239` | `0.0059` |
| `logistic_l2_baseline` | `134` | `0.256201` | `0.705659` | `0.00000239` | `0.0781` |
| `ridge_return_baseline` | `134` | `0.252817` | `0.698807` | `0.00000244` | `0.0708` |
| `xgb_frozen_baseline` | `134` | `0.256392` | `0.707072` | `0.00000245` | `0.0846` |
| `active_champion_adaptive` | `134` | `0.256392` | `0.707072` | `0.00000245` | `0.0846` |
| `ttm_r2_primary` | `133` | `0.262378` | `0.719148` | `0.00000294` | `0.1174` |
| `chronos3_tiny_frozen` | `134` | `0.252641` | `0.695490` | `0.00000246` | `0.1034` |

