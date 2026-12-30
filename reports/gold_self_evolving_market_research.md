# Gold Self-Evolving Market Research Report (`PREDICTING or Processing`)

**Run Tag:** `20261230T162849Z`  
**Executed At (UTC):** `2026-12-30T16:34:59.185909+00:00`  
**Feature Store URI:** `gs://pop-research-nidal-dev-66b40/datasets/feature_store/v1/daily_mtf_macro_fused.parquet` (`SHA-256: 3736c8b05faf449e833fa446f47b231f4e36e03a338297eb0bed67a8bd41ab23`)  
**Compute Device:** `cpu`  
**Status:** `COMPLETED_IN_CLOUD`

## 1. Executive Summary — Expanding vs Rolling 20-Year Window (`1d`, `5d`, `20d`)

### Horizon `1d` (Evaluated OOS Years: `[2024, 2025, 2026]`)

| Policy & Model | n_eff | Cum XP (v2) | Brier Skill vs Null | LogLoss Skill | Huber Skill | Pinball Skill | Win Rate |
|---|---:|---:|---:|---:|---:|---:|---:|
| `expanding__zero_return_null` | `752` | `-313.11` | `-0.006885` | `-0.00668` | `-0.000448` | `0.0` | `0.6755` |
| `expanding__historical_drift_null` | `752` | `0.0` | `0.0` | `0.0` | `0.0` | `0.0` | `0.0` |
| `expanding__linear_multihead` | `752` | `-2777.66` | `-0.047146` | `-0.039554` | `-0.033126` | `-0.018545` | `0.3856` |
| `expanding__xgboost_cal` | `752` | `403.32` | `0.002974` | `0.002647` | `0.002102` | `0.018105` | `0.484` |
| `expanding__lightgbm` | `752` | `-92.96` | `-0.00404` | `-0.004184` | `0.005966` | `0.000503` | `0.492` |
| `expanding__resmlp_cal` | `752` | `-509.84` | `-0.000402` | `-0.000385` | `-0.019855` | `-0.009859` | `0.4229` |
| `expanding__causal_tcn_cal` | `752` | `-797.38` | `0.00117` | `0.001041` | `-0.037792` | `-0.009181` | `0.4588` |
| `rolling_20y__zero_return_null` | `752` | `-307.44` | `-0.007011` | `-0.006795` | `0.000257` | `0.0` | `0.6755` |
| `rolling_20y__historical_drift_null` | `752` | `0.0` | `0.0` | `0.0` | `0.0` | `0.0` | `0.0` |
| `rolling_20y__linear_multihead` | `752` | `-997.75` | `-0.016912` | `-0.014065` | `-0.012551` | `-0.007067` | `0.4189` |
| `rolling_20y__xgboost_cal` | `752` | `437.6` | `0.002496` | `0.002203` | `0.005854` | `0.017767` | `0.5066` |
| `rolling_20y__lightgbm` | `752` | `12.82` | `-0.001967` | `-0.002376` | `0.006648` | `0.000527` | `0.4973` |
| `rolling_20y__resmlp_cal` | `752` | `-618.79` | `-0.00085` | `-0.000766` | `-0.024135` | `-0.008715` | `0.4056` |
| `rolling_20y__causal_tcn_cal` | `752` | `-998.28` | `-0.000297` | `-0.000129` | `-0.043435` | `-0.012864` | `0.4269` |

- **Pattern Discovery (DEAP vs Matched Random Null):** `600` total trials, **`0` survivors** passing both `DSR >= 0.95` and `BY-FDR q <= 0.05`.
- **Neural Weight-Change Verification:** `12/12` runs verified updated parameters.

### Horizon `5d` (Evaluated OOS Years: `[2024, 2025, 2026]`)

| Policy & Model | n_eff | Cum XP (v2) | Brier Skill vs Null | LogLoss Skill | Huber Skill | Pinball Skill | Win Rate |
|---|---:|---:|---:|---:|---:|---:|---:|
| `expanding__zero_return_null` | `151` | `-30.68` | `-0.003406` | `-0.002852` | `-0.001095` | `0.0` | `0.3113` |
| `expanding__historical_drift_null` | `151` | `0.0` | `0.0` | `0.0` | `0.0` | `0.0` | `0.0` |
| `expanding__linear_multihead` | `151` | `-1125.02` | `-0.102213` | `-0.097096` | `-0.052908` | `-0.027736` | `0.404` |
| `expanding__xgboost_cal` | `151` | `188.95` | `0.005949` | `0.005523` | `0.015423` | `0.024768` | `0.4834` |
| `expanding__lightgbm` | `151` | `40.59` | `-0.002846` | `-0.002537` | `0.015101` | `0.006587` | `0.4702` |
| `expanding__resmlp_cal` | `151` | `-80.95` | `0.009271` | `0.008884` | `-0.020359` | `-0.020722` | `0.4768` |
| `expanding__causal_tcn_cal` | `151` | `-681.42` | `-0.002325` | `-0.000978` | `-0.144462` | `-0.049609` | `0.3841` |
| `rolling_20y__zero_return_null` | `151` | `-20.96` | `-0.003046` | `-0.002558` | `0.000877` | `0.0` | `0.3113` |
| `rolling_20y__historical_drift_null` | `151` | `0.0` | `0.0` | `0.0` | `0.0` | `0.0` | `0.0` |
| `rolling_20y__linear_multihead` | `151` | `-304.3` | `-0.043656` | `-0.042758` | `0.006409` | `0.011251` | `0.4636` |
| `rolling_20y__xgboost_cal` | `151` | `274.58` | `0.003233` | `0.002862` | `0.036418` | `0.035282` | `0.4834` |
| `rolling_20y__lightgbm` | `151` | `289.65` | `0.017989` | `0.016313` | `0.029847` | `0.01471` | `0.5166` |
| `rolling_20y__resmlp_cal` | `151` | `52.95` | `0.008634` | `0.007511` | `-0.018805` | `0.013477` | `0.5033` |
| `rolling_20y__causal_tcn_cal` | `151` | `-311.22` | `0.007892` | `0.006793` | `-0.090852` | `-0.019475` | `0.4305` |

- **Pattern Discovery (DEAP vs Matched Random Null):** `600` total trials, **`0` survivors** passing both `DSR >= 0.95` and `BY-FDR q <= 0.05`.
- **Neural Weight-Change Verification:** `12/12` runs verified updated parameters.

### Horizon `20d` (Evaluated OOS Years: `[2024, 2025, 2026]`)

| Policy & Model | n_eff | Cum XP (v2) | Brier Skill vs Null | LogLoss Skill | Huber Skill | Pinball Skill | Win Rate |
|---|---:|---:|---:|---:|---:|---:|---:|
| `expanding__zero_return_null` | `38` | `-7.88` | `-0.002366` | `-0.00189` | `-0.003612` | `0.0` | `0.5263` |
| `expanding__historical_drift_null` | `38` | `0.0` | `0.0` | `0.0` | `0.0` | `0.0` | `0.0` |
| `expanding__linear_multihead` | `38` | `-1272.01` | `-0.291094` | `-0.330394` | `-0.425455` | `-0.257295` | `0.3158` |
| `expanding__xgboost_cal` | `38` | `163.3` | `0.037666` | `0.026808` | `0.087493` | `0.007555` | `0.5789` |
| `expanding__lightgbm` | `38` | `173.41` | `0.02235` | `0.014394` | `0.099853` | `0.024979` | `0.6053` |
| `expanding__resmlp_cal` | `38` | `-501.72` | `-0.038629` | `-0.04173` | `-0.234398` | `-0.160362` | `0.4211` |
| `expanding__causal_tcn_cal` | `38` | `-360.57` | `-0.02105` | `-0.018066` | `-0.230678` | `-0.082392` | `0.4211` |
| `rolling_20y__zero_return_null` | `38` | `10.69` | `0.004372` | `0.003797` | `0.003826` | `0.0` | `0.3947` |
| `rolling_20y__historical_drift_null` | `38` | `0.0` | `0.0` | `0.0` | `0.0` | `0.0` | `0.0` |
| `rolling_20y__linear_multihead` | `38` | `-578.93` | `-0.094534` | `-0.181058` | `-0.205247` | `-0.118243` | `0.4474` |
| `rolling_20y__xgboost_cal` | `38` | `359.92` | `0.057391` | `0.043229` | `0.17297` | `0.070183` | `0.6842` |
| `rolling_20y__lightgbm` | `38` | `292.03` | `0.0563` | `0.043055` | `0.140831` | `0.043661` | `0.6579` |
| `rolling_20y__resmlp_cal` | `38` | `-434.42` | `-0.038328` | `-0.054428` | `-0.237481` | `-0.097928` | `0.4211` |
| `rolling_20y__causal_tcn_cal` | `38` | `-22.66` | `0.030243` | `0.028362` | `-0.144724` | `0.051251` | `0.5789` |

- **Pattern Discovery (DEAP vs Matched Random Null):** `600` total trials, **`0` survivors** passing both `DSR >= 0.95` and `BY-FDR q <= 0.05`.
- **Neural Weight-Change Verification:** `12/12` runs verified updated parameters.

## 2. Phase E — Collective Intelligence & Agent Disagreement (`5d`)

- **Common 5-Agent Non-Overlapping Steps:** `964`
- **Effective Independent Agents (`K_eff`):** `4.106`
- **Strongest Individual Agent:** `agent_fear_vol` (`Brier={'agent_momentum': 0.249231, 'agent_mean_reversion': 0.249699, 'agent_macro_rates': 0.255737, 'agent_fear_vol': 0.248719, 'agent_cot_positioning': 0.255875}`)
- **Consensus Brier:** `0.248383`
- **Newey–West HAC Tests (`jsd_no_fv` anti-circularity):** `{"jsd_no_fv_to_log_fut_abs_move": {"coef": 0.016499, "nw_se": 0.045424, "nw_t": 0.3632, "p_two": 0.716519, "lag": 6}, "jsd_no_fv_to_best_agent_brier": {"coef": -0.008546, "nw_se": 0.004808, "nw_t": -1.7773, "p_two": 0.075838, "lag": 6}}`

## 3. Latest Daily Research Briefing (Not a BUY/SELL Signal)

- **`1d`** (as of `2026-12-28`, ref `$3603.10`): `P(down)=0.2949`, `P(flat)=0.3565`, `P(up)=0.3486` | Scenarios: `P10=$3553.48`, `P25=$3580.51`, `P50=$3611.79`, `P75=$3638.67`, `P90=$3661.45`, `E[P]=$3625.37`.
- **`5d`** (as of `2026-12-16`, ref `$3638.80`): `P(down)=0.2956`, `P(flat)=0.2742`, `P(up)=0.4301` | Scenarios: `P10=$3512.40`, `P25=$3589.42`, `P50=$3658.46`, `P75=$3742.27`, `P90=$3795.47`, `E[P]=$3701.75`.
- **`20d`** (as of `2026-11-17`, ref `$3864.20`): `P(down)=0.2`, `P(flat)=0.2339`, `P(up)=0.5661` | Scenarios: `P10=$3678.29`, `P25=$3813.93`, `P50=$3980.12`, `P75=$4122.16`, `P90=$4186.85`, `E[P]=$4059.37`.
