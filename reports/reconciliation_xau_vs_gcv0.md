# Phase A — Cross-Source Data Audit & Reconciliation (`XAU_1h` vs `GC.v.0 1h`)

**Executed At (UTC):** `2026-12-30T15:30:54.758200+00:00`  
**Kaggle URI:** `gs://pop-research-nidal-dev-66b40/datasets/kaggle_xauusd_2004_2024/XAU_1h_data.parquet` (`SHA-256: 37fd47ed2c21536575a30ee072bd0ead60d4c947b786931319385626a676cc60`)  
**Databento URI:** `gs://pop-research-nidal-dev-66b40/datasets/processed/gc_v0_1h_2010_2026.parquet` (`SHA-256: 3d305e90b849678539d4f8d94fb2cc3594e3d6542f6f92ed673a55f7e5d42f22`)  
**Merge Policy:** `NEVER_BLINDLY_MERGE` (separate `source_id` panels preserved)

## 1. Per-Source Pre-Audit

| Source | Rows | Start | End | Dupes | OHLC Err | Flat % | Zero Vol | `instrument_id` |
|---|---:|---|---|---:|---:|---:|---:|---|
| `kaggle_xau_1h` | `125206` | `2004-06-11 07:00:00` | `2026-01-30 23:00:00` | `0` | `0` | `0.1525%` | `0` | `False` |
| `databento_gc_v0_1h` | `98827` | `2010-06-07 00:00:00+00:00` | `2026-12-27 23:00:00+00:00` | `0` | `0` | `0.0486%` | `0` | `True` |

## 2. Timezone Alignment Sweep (`-12h` → `+12h` applied to Kaggle `XAU_1h`)

- **Best global shift:** `-3h` (Pearson `r = 0.529234`, Spearman `rho = 0.538347`, median `|r_gc - r_xau| = 1.7314 bps`, HoW TVD = `0.029387`)
- **Season checks at best shift:** `{"winter_dec_feb": {"n_bars": 21205, "corr_at_best_k": -8e-05}, "summer_apr_oct": {"n_bars": 51929, "corr_at_best_k": 0.901568}, "dst_mismatch_weeks": {"n_bars": 9155, "corr_at_best_k": 0.140816}}`

### Year-by-Year Optimal Shift (Detects Broker Timezone Changes)

| Year | Best `k` (hours) | Pearson `r` | Basis Median ($/oz) | Basis p05–p95 ($/oz) |
|---|---:|---:|---:|---:|
| `2010` | `-2` | `0.62007` | `1.12` | `-4.083 to 5.375` |
| `2011` | `-3` | `0.65687` | `1.28` | `-3.102 to 5.534` |
| `2012` | `-3` | `0.59611` | `0.97` | `-1.86 to 3.681` |
| `2013` | `-3` | `0.78481` | `-0.47` | `-2.52 to 1.95` |
| `2014` | `-2` | `0.56765` | `0.39` | `-2.31 to 2.23` |
| `2015` | `-3` | `0.56509` | `-0.53` | `-2.278 to 1.698` |
| `2016` | `-3` | `0.52593` | `1.745` | `-2.0 to 5.691` |
| `2017` | `-3` | `0.57726` | `1.42` | `-1.27 to 5.73` |
| `2018` | `-3` | `0.5706` | `2.235` | `-0.96 to 6.94` |
| `2019` | `-3` | `0.75621` | `2.99` | `-1.02 to 10.29` |
| `2020` | `-2` | `0.49353` | `4.55` | `-4.098 to 22.624` |
| `2021` | `-3` | `0.56826` | `0.49` | `-3.413 to 3.62` |
| `2022` | `-3` | `0.58389` | `2.56` | `-2.35 to 15.184` |
| `2023` | `-3` | `0.49918` | `10.19` | `-0.35 to 30.825` |
| `2024` | `-3` | `0.64703` | `12.9` | `-0.66 to 38.46` |
| `2025` | `-3` | `0.47263` | `14.73` | `-1.417 to 54.467` |
| `2026` | `-2` | `0.86166` | `5.37` | `-32.134 to 37.312` |

## 3. Overlap, Basis, Rollovers & Spike Audit

- **Overlap Window:** `2010-06-07 00:00:00` → `2026-01-30 20:00:00`
- **Hours:** union `95028` | both `89576` | `GC` only `3912` | `XAU` only `1540`
- **Non-roll hourly return diff (`|r_gc - r_xau|`):** median `1.6248 bps`, p95 `39.7096 bps`, p99 `76.951 bps`
- **Basis (`GC - XAU`, USD/oz):** median `1.55`, mean `4.279`, std `8.864`, p01 `-5.985`, p99 `41.24`, min `-92.21`, max `305.33`
- **Rollover detection:** `78` events via `exact_instrument_id`
- **Spike classification:** `{"futures_only_or_efp": 40, "confirmed_both": 38, "spot_only_bad_tick": 38, "futures_roll": 3}`

## 4. Documented Source-Selection Policy

1. **Panel 1 (`xauusd_spot`, `2004-06..2026-01`):** Primary long-history multi-timeframe spot channel (`1m..1d`), corrected strictly using the verified year/DST timezone mapping (never spliced with raw `GC` levels).
2. **Panel 2 (`gc_v0_fut`, `2010-06..2026-12`):** Exchange-verified COMEX futures hourly truth with real contract volume and explicit `is_gc_roll_bar` masking.
3. **Panel 3 (`gc_fut_1m`, `2026-11..2026-12`):** Microstructure/execution truth.
4. Cross-source basis (`basis_bps`) is exposed strictly as an optional aligned feature over `2010-06..2026-01` when both sources are present and non-roll.
