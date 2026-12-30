# Exp 05 — Multi-Decade (2015–2026) Smarter Models & Window Sensitivity Report

**Run Tag:** `20261230T164550Z`  
**Executed At (UTC):** `2026-12-30T17:25:04.915990+00:00`  
**Feature Store v2 URI:** `gs://pop-research-nidal-dev-66b40/datasets/feature_store/v2/daily_mtf_macro_enriched.parquet` (`SHA-256: c000ef3367331acfacc2855429e7a05f6591c3aeba1941d0e4e830b7cf8e4afe`)  
**Compute Device:** `cpu`  
**Charts:** `gs://pop-research-nidal-dev-66b40/reports/figures/exp05_5d_cum_xp_20261230T164550Z.png`, `gs://pop-research-nidal-dev-66b40/reports/figures/exp05_policy_brier_skill_20261230T164550Z.png`, `gs://pop-research-nidal-dev-66b40/reports/figures/exp05_scenario_fan_20261230T164550Z.png`

## Horizon `1d` (`eval_years=2015..2026`, `n_features=100`, neural updated `96/96`)

| Policy & Model | n_eff | Cum XP | Brier Skill | LogLoss Skill | Huber Skill | Pinball Skill | ECE | Boot p(XP>0) | Gate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `rolling_15y__prequential_hedge_meta` | `3014` | `887.14` | `0.001104` | `0.001` | `-0.002851` | `0.015633` | `0.0292` | `0.0047` | `PASS` |
| `expanding__prequential_hedge_meta` | `3014` | `858.04` | `0.001635` | `0.001472` | `-0.002924` | `0.01378` | `0.0232` | `0.0073` | `PASS` |
| `expanding__val_stacked_ensemble` | `3014` | `829.08` | `0.001599` | `0.001427` | `-0.003258` | `0.013825` | `0.0269` | `0.0073` | `PASS` |
| `expanding__disagreement_gated_ens` | `3014` | `798.61` | `0.001422` | `0.001273` | `-0.003258` | `0.013825` | `0.0242` | `0.0093` | `PASS` |
| `rolling_15y__val_stacked_ensemble` | `3014` | `790.88` | `0.000922` | `0.000822` | `-0.003594` | `0.015699` | `0.0239` | `0.0147` | `PASS` |
| `rolling_15y__disagreement_gated_ens` | `3014` | `776.67` | `0.000835` | `0.000753` | `-0.003594` | `0.015699` | `0.0113` | `0.014` | `PASS` |
| `rolling_10y__prequential_hedge_meta` | `3014` | `718.26` | `0.000162` | `0.000163` | `-0.00137` | `0.014643` | `0.0271` | `0.016` | `PASS` |
| `exp_decay_5y__prequential_hedge_meta` | `3014` | `618.59` | `0.000943` | `0.000859` | `-0.004057` | `0.013126` | `0.0206` | `0.0386` | `PASS` |
| `exp_decay_5y__val_stacked_ensemble` | `3014` | `609.57` | `0.000963` | `0.000868` | `-0.004185` | `0.013177` | `0.0146` | `0.0433` | `PASS` |
| `exp_decay_5y__disagreement_gated_ens` | `3014` | `556.79` | `0.000658` | `0.000597` | `-0.004185` | `0.013177` | `0.0142` | `0.0553` | `REJECT` |
| `rolling_10y__lgbm_v2_cal` | `3014` | `502.5` | `-0.000687` | `-0.000597` | `-0.002219` | `0.014278` | `0.0277` | `0.0986` | `REJECT` |
| `rolling_10y__disagreement_gated_ens` | `3014` | `465.29` | `-0.000485` | `-0.000454` | `-0.003058` | `0.014786` | `0.0235` | `0.0879` | `REJECT` |
| `rolling_10y__val_stacked_ensemble` | `3014` | `372.4` | `-0.001011` | `-0.000959` | `-0.003058` | `0.014786` | `0.0209` | `0.1659` | `REJECT` |
| `rolling_15y__lgbm_v2_cal` | `3014` | `326.39` | `0.001335` | `0.001189` | `-0.006656` | `0.009961` | `0.0304` | `0.2378` | `REJECT` |
| `expanding__lgbm_v2_cal` | `3014` | `268.27` | `0.002193` | `0.001923` | `-0.008489` | `0.008737` | `0.0164` | `0.2845` | `REJECT` |
| `exp_decay_5y__lgbm_v2_cal` | `3014` | `103.46` | `0.001977` | `0.001787` | `-0.010299` | `0.008626` | `0.0288` | `0.4171` | `REJECT` |
| `expanding__historical_drift_null` | `3014` | `0.0` | `0.0` | `0.0` | `0.0` | `0.0` | `0.0263` | `1.0` | `REJECT` |
| `rolling_10y__historical_drift_null` | `3014` | `0.0` | `0.0` | `0.0` | `0.0` | `0.0` | `0.0276` | `1.0` | `REJECT` |
| `rolling_15y__historical_drift_null` | `3014` | `0.0` | `0.0` | `0.0` | `0.0` | `0.0` | `0.0309` | `1.0` | `REJECT` |
| `exp_decay_5y__historical_drift_null` | `3014` | `0.0` | `0.0` | `0.0` | `0.0` | `0.0` | `0.0263` | `1.0` | `REJECT` |
| `rolling_10y__xgb_v2_cal` | `3014` | `-43.81` | `-0.001111` | `-0.000987` | `-0.006855` | `0.010899` | `0.034` | `0.5556` | `REJECT` |
| `exp_decay_5y__xgb_v2_cal` | `3014` | `-126.42` | `0.002133` | `0.001965` | `-0.015452` | `0.009235` | `0.026` | `0.6176` | `REJECT` |
| `expanding__xgb_v2_cal` | `3014` | `-133.04` | `0.00221` | `0.001973` | `-0.016052` | `0.009307` | `0.0203` | `0.6183` | `REJECT` |
| `rolling_15y__xgb_v2_cal` | `3014` | `-248.08` | `0.001644` | `0.001501` | `-0.018108` | `0.010748` | `0.0118` | `0.6895` | `REJECT` |
| `expanding__resmlp_v2_cal` | `3014` | `-398.58` | `-0.001277` | `-0.001241` | `-0.012754` | `0.013214` | `0.0246` | `0.7635` | `REJECT` |
| `rolling_15y__resmlp_v2_cal` | `3014` | `-752.44` | `-0.00186` | `-0.001762` | `-0.016788` | `0.014474` | `0.0287` | `0.8701` | `REJECT` |
| `expanding__elastic_linear_cal` | `3014` | `-1022.08` | `0.000149` | `9.2e-05` | `-0.007559` | `-0.008391` | `0.0256` | `0.9873` | `REJECT` |
| `exp_decay_5y__resmlp_v2_cal` | `3014` | `-1040.75` | `-0.002851` | `-0.002593` | `-0.015059` | `0.010181` | `0.0377` | `0.96` | `REJECT` |
| `exp_decay_5y__elastic_linear_cal` | `3014` | `-1137.77` | `0.000122` | `0.000109` | `-0.009015` | `-0.008567` | `0.0197` | `0.9933` | `REJECT` |
| `rolling_15y__elastic_linear_cal` | `3014` | `-2223.0` | `-0.001027` | `-0.00119` | `-0.017901` | `-0.014456` | `0.0239` | `0.9853` | `REJECT` |
| `rolling_10y__resmlp_v2_cal` | `3014` | `-2500.35` | `-0.005838` | `-0.005723` | `-0.024098` | `0.00608` | `0.035` | `0.9947` | `REJECT` |
| `expanding__causal_tcn_v2_cal` | `3014` | `-2689.98` | `0.001041` | `0.000892` | `-0.034086` | `-0.011558` | `0.0294` | `0.9947` | `REJECT` |
| `rolling_10y__elastic_linear_cal` | `3014` | `-2848.79` | `-0.00359` | `-0.003977` | `-0.016417` | `-0.016853` | `0.0333` | `0.99` | `REJECT` |
| `rolling_15y__causal_tcn_v2_cal` | `3014` | `-3260.81` | `0.000139` | `0.000115` | `-0.043431` | `-0.008873` | `0.0168` | `0.998` | `REJECT` |
| `exp_decay_5y__causal_tcn_v2_cal` | `3014` | `-3692.81` | `-0.000165` | `-0.000164` | `-0.040155` | `-0.017921` | `0.0251` | `0.9993` | `REJECT` |
| `rolling_10y__causal_tcn_v2_cal` | `3014` | `-4152.46` | `-0.000719` | `-0.000663` | `-0.039804` | `-0.024343` | `0.0235` | `1.0` | `REJECT` |

- **Top Features (XGB `exp_decay_5y`):** `ret_1d, gvz_vix_ratio, cot_pm_net_pct_oi, cot_mm_net_pct_oi, ret_60d, rsi_14_chg_5d, fred_gvz, vix_z_60`
- **Regime Breakdown (`exp_decay_5y` Ensemble):** `{"vol_regime": {"high": {"n": 804, "sum_xp": 360.13, "mean_bs_diff": 0.001554}, "low": {"n": 1150, "sum_xp": 201.29, "mean_bs_diff": -6.1e-05}, "mid": {"n": 1060, "sum_xp": 48.15, "mean_bs_diff": 0.000712}}, "ry_regime": {"falling_ry": {"n": 1519, "sum_xp": 525.77, "mean_bs_diff": 0.00123}, "rising_ry": {"n": 1495, "sum_xp": 83.8, "mean_bs_diff": 4.4e-05}}}`

## Horizon `5d` (`eval_years=2015..2026`, `n_features=100`, neural updated `96/96`)

| Policy & Model | n_eff | Cum XP | Brier Skill | LogLoss Skill | Huber Skill | Pinball Skill | ECE | Boot p(XP>0) | Gate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `expanding__historical_drift_null` | `608` | `0.0` | `0.0` | `0.0` | `0.0` | `0.0` | `0.0647` | `1.0` | `REJECT` |
| `rolling_10y__historical_drift_null` | `608` | `0.0` | `0.0` | `0.0` | `0.0` | `0.0` | `0.0625` | `1.0` | `REJECT` |
| `rolling_15y__historical_drift_null` | `608` | `0.0` | `0.0` | `0.0` | `0.0` | `0.0` | `0.0715` | `1.0` | `REJECT` |
| `exp_decay_5y__historical_drift_null` | `608` | `0.0` | `0.0` | `0.0` | `0.0` | `0.0` | `0.0647` | `1.0` | `REJECT` |
| `exp_decay_5y__prequential_hedge_meta` | `608` | `-57.37` | `0.001014` | `0.000984` | `-0.014723` | `0.006994` | `0.0341` | `0.5983` | `REJECT` |
| `expanding__prequential_hedge_meta` | `608` | `-61.64` | `0.000846` | `0.000852` | `-0.013769` | `0.006054` | `0.0535` | `0.5963` | `REJECT` |
| `exp_decay_5y__val_stacked_ensemble` | `608` | `-66.23` | `0.000876` | `0.000884` | `-0.015375` | `0.007253` | `0.0391` | `0.6063` | `REJECT` |
| `expanding__val_stacked_ensemble` | `608` | `-82.46` | `0.000598` | `0.000642` | `-0.014597` | `0.00606` | `0.0482` | `0.6302` | `REJECT` |
| `exp_decay_5y__disagreement_gated_ens` | `608` | `-86.11` | `0.000261` | `0.000337` | `-0.015375` | `0.007253` | `0.045` | `0.6329` | `REJECT` |
| `expanding__disagreement_gated_ens` | `608` | `-90.81` | `0.000354` | `0.000395` | `-0.014597` | `0.00606` | `0.0615` | `0.6476` | `REJECT` |
| `rolling_15y__prequential_hedge_meta` | `608` | `-97.6` | `-0.000221` | `-0.000143` | `-0.017538` | `0.009863` | `0.0745` | `0.6636` | `REJECT` |
| `rolling_15y__disagreement_gated_ens` | `608` | `-110.06` | `0.000152` | `0.000172` | `-0.019214` | `0.009447` | `0.0612` | `0.6716` | `REJECT` |
| `rolling_15y__val_stacked_ensemble` | `608` | `-137.74` | `-0.000732` | `-0.000587` | `-0.019214` | `0.009447` | `0.0739` | `0.7062` | `REJECT` |
| `rolling_10y__prequential_hedge_meta` | `608` | `-137.79` | `-0.002737` | `-0.002488` | `-0.013296` | `0.008578` | `0.0516` | `0.7428` | `REJECT` |
| `rolling_10y__disagreement_gated_ens` | `608` | `-201.06` | `-0.003324` | `-0.003071` | `-0.016672` | `0.00837` | `0.0495` | `0.8081` | `REJECT` |
| `rolling_10y__val_stacked_ensemble` | `608` | `-211.82` | `-0.003676` | `-0.003368` | `-0.016672` | `0.00837` | `0.0637` | `0.8035` | `REJECT` |
| `expanding__resmlp_v2_cal` | `608` | `-247.86` | `-0.00165` | `-0.00142` | `-0.026555` | `0.009335` | `0.0458` | `0.8055` | `REJECT` |
| `expanding__lgbm_v2_cal` | `608` | `-274.89` | `0.000865` | `0.000916` | `-0.020765` | `-0.000605` | `0.0472` | `0.8241` | `REJECT` |
| `exp_decay_5y__resmlp_v2_cal` | `608` | `-287.96` | `-0.002629` | `-0.002184` | `-0.029686` | `0.010314` | `0.0514` | `0.8394` | `REJECT` |
| `expanding__xgb_v2_cal` | `608` | `-364.81` | `0.000428` | `0.000531` | `-0.034841` | `0.005933` | `0.0737` | `0.9001` | `REJECT` |
| `rolling_15y__resmlp_v2_cal` | `608` | `-421.81` | `-0.001038` | `-0.001062` | `-0.041955` | `0.008561` | `0.0371` | `0.9014` | `REJECT` |
| `exp_decay_5y__lgbm_v2_cal` | `608` | `-442.45` | `0.001085` | `0.001019` | `-0.029036` | `-0.004655` | `0.0394` | `0.8941` | `REJECT` |
| `rolling_15y__lgbm_v2_cal` | `608` | `-522.13` | `-0.00262` | `-0.002025` | `-0.027095` | `-0.003122` | `0.0642` | `0.9494` | `REJECT` |
| `rolling_10y__lgbm_v2_cal` | `608` | `-559.1` | `-0.005883` | `-0.005647` | `-0.018644` | `-0.006359` | `0.045` | `0.9507` | `REJECT` |
| `exp_decay_5y__xgb_v2_cal` | `608` | `-612.77` | `0.000706` | `0.000674` | `-0.052943` | `0.004261` | `0.0575` | `0.952` | `REJECT` |
| `rolling_10y__xgb_v2_cal` | `608` | `-646.55` | `-0.006067` | `-0.005773` | `-0.031651` | `-0.001164` | `0.0596` | `0.964` | `REJECT` |
| `rolling_15y__xgb_v2_cal` | `608` | `-771.77` | `-0.003085` | `-0.002505` | `-0.05772` | `0.007252` | `0.0667` | `0.9913` | `REJECT` |
| `rolling_10y__resmlp_v2_cal` | `608` | `-812.42` | `-0.008076` | `-0.00716` | `-0.046005` | `0.001121` | `0.0668` | `0.9953` | `REJECT` |
| `exp_decay_5y__elastic_linear_cal` | `608` | `-872.63` | `0.00329` | `0.003249` | `-0.049821` | `-0.024966` | `0.0519` | `0.9714` | `REJECT` |
| `expanding__elastic_linear_cal` | `608` | `-1075.15` | `0.000971` | `0.001132` | `-0.055406` | `-0.030058` | `0.0575` | `0.9853` | `REJECT` |
| `rolling_15y__elastic_linear_cal` | `608` | `-1265.23` | `0.002122` | `0.001884` | `-0.069672` | `-0.036399` | `0.0622` | `0.9793` | `REJECT` |
| `rolling_10y__elastic_linear_cal` | `608` | `-1434.74` | `-0.00249` | `-0.002648` | `-0.064768` | `-0.033295` | `0.0579` | `0.9987` | `REJECT` |
| `rolling_10y__causal_tcn_v2_cal` | `608` | `-1831.87` | `-0.003482` | `-0.00301` | `-0.075704` | `-0.052368` | `0.0589` | `1.0` | `REJECT` |
| `rolling_15y__causal_tcn_v2_cal` | `608` | `-2114.57` | `-0.001683` | `-0.001682` | `-0.075693` | `-0.069515` | `0.0603` | `0.9973` | `REJECT` |
| `exp_decay_5y__causal_tcn_v2_cal` | `608` | `-2202.08` | `-0.00247` | `-0.001932` | `-0.07094` | `-0.079168` | `0.0717` | `0.9987` | `REJECT` |
| `expanding__causal_tcn_v2_cal` | `608` | `-2461.42` | `-0.001875` | `-0.001444` | `-0.080023` | `-0.090061` | `0.0721` | `1.0` | `REJECT` |

- **Top Features (XGB `exp_decay_5y`):** `fred_real_yield_10y, gvz_vix_ratio, gold_minus_tip_20d, cot_pm_net_pct_oi, dist_low_60d, kaufman_er_20d, cot_mm_net_pct_oi, fred_gvz`
- **Regime Breakdown (`exp_decay_5y` Ensemble):** `{"vol_regime": {"high": {"n": 164, "sum_xp": 91.71, "mean_bs_diff": 0.001382}, "low": {"n": 230, "sum_xp": -143.11, "mean_bs_diff": -0.000989}, "mid": {"n": 214, "sum_xp": -14.82, "mean_bs_diff": 0.001664}}, "ry_regime": {"falling_ry": {"n": 309, "sum_xp": -17.42, "mean_bs_diff": 0.000966}, "rising_ry": {"n": 299, "sum_xp": -48.81, "mean_bs_diff": 0.00019}}}`

## Horizon `20d` (`eval_years=2015..2026`, `n_features=100`, neural updated `96/96`)

| Policy & Model | n_eff | Cum XP | Brier Skill | LogLoss Skill | Huber Skill | Pinball Skill | ECE | Boot p(XP>0) | Gate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `rolling_15y__disagreement_gated_ens` | `155` | `157.75` | `0.013637` | `0.011579` | `-0.008206` | `0.015588` | `0.0529` | `0.3165` | `REJECT` |
| `rolling_15y__val_stacked_ensemble` | `155` | `137.7` | `0.010615` | `0.008816` | `-0.008206` | `0.015588` | `0.0447` | `0.3391` | `REJECT` |
| `rolling_15y__prequential_hedge_meta` | `155` | `96.34` | `0.010897` | `0.009673` | `-0.015556` | `0.013494` | `0.0414` | `0.3591` | `REJECT` |
| `rolling_15y__resmlp_v2_cal` | `155` | `53.69` | `0.013651` | `0.009912` | `-0.04558` | `0.024894` | `0.0458` | `0.4497` | `REJECT` |
| `expanding__historical_drift_null` | `155` | `0.0` | `0.0` | `0.0` | `0.0` | `0.0` | `0.055` | `1.0` | `REJECT` |
| `rolling_10y__historical_drift_null` | `155` | `0.0` | `0.0` | `0.0` | `0.0` | `0.0` | `0.0586` | `1.0` | `REJECT` |
| `rolling_15y__historical_drift_null` | `155` | `0.0` | `0.0` | `0.0` | `0.0` | `0.0` | `0.0877` | `1.0` | `REJECT` |
| `exp_decay_5y__historical_drift_null` | `155` | `0.0` | `0.0` | `0.0` | `0.0` | `0.0` | `0.055` | `1.0` | `REJECT` |
| `rolling_10y__prequential_hedge_meta` | `155` | `-55.0` | `-0.002596` | `-0.00151` | `-0.018586` | `0.002265` | `0.0632` | `0.5956` | `REJECT` |
| `rolling_10y__xgb_v2_cal` | `155` | `-164.42` | `-0.013246` | `-0.011271` | `-0.008604` | `-0.014069` | `0.0749` | `0.6749` | `REJECT` |
| `rolling_10y__val_stacked_ensemble` | `155` | `-174.21` | `-0.008999` | `-0.009061` | `-0.032088` | `-0.002169` | `0.0789` | `0.7202` | `REJECT` |
| `expanding__prequential_hedge_meta` | `155` | `-179.7` | `-0.001107` | `-0.001183` | `-0.046493` | `-0.000836` | `0.0675` | `0.7442` | `REJECT` |
| `exp_decay_5y__disagreement_gated_ens` | `155` | `-180.68` | `0.001814` | `0.002288` | `-0.056126` | `-0.001784` | `0.0887` | `0.7129` | `REJECT` |
| `rolling_10y__disagreement_gated_ens` | `155` | `-185.02` | `-0.01058` | `-0.010573` | `-0.032088` | `-0.002169` | `0.0898` | `0.7395` | `REJECT` |
| `rolling_10y__lgbm_v2_cal` | `155` | `-201.36` | `-0.014366` | `-0.012939` | `0.006113` | `-0.032588` | `0.0861` | `0.6995` | `REJECT` |
| `exp_decay_5y__val_stacked_ensemble` | `155` | `-203.82` | `-0.001037` | `-0.001516` | `-0.056126` | `-0.001784` | `0.0745` | `0.7282` | `REJECT` |
| `exp_decay_5y__prequential_hedge_meta` | `155` | `-214.12` | `-0.000203` | `-0.000154` | `-0.05564` | `-0.004081` | `0.0398` | `0.7648` | `REJECT` |
| `expanding__disagreement_gated_ens` | `155` | `-264.17` | `0.001199` | `0.00106` | `-0.061495` | `-0.010059` | `0.0497` | `0.7935` | `REJECT` |
| `expanding__val_stacked_ensemble` | `155` | `-311.12` | `-0.005036` | `-0.006215` | `-0.061495` | `-0.010059` | `0.0614` | `0.8135` | `REJECT` |
| `expanding__resmlp_v2_cal` | `155` | `-329.01` | `-0.006195` | `-0.008772` | `-0.073154` | `-0.001502` | `0.0782` | `0.8248` | `REJECT` |
| `rolling_15y__lgbm_v2_cal` | `155` | `-338.8` | `0.009037` | `0.009633` | `-0.05967` | `-0.044029` | `0.0584` | `0.8075` | `REJECT` |
| `rolling_15y__elastic_linear_cal` | `155` | `-381.51` | `-0.015192` | `-0.039226` | `-0.036576` | `-0.018857` | `0.0583` | `0.7355` | `REJECT` |
| `exp_decay_5y__resmlp_v2_cal` | `155` | `-391.84` | `-0.010434` | `-0.010565` | `-0.085242` | `-0.001663` | `0.1247` | `0.8807` | `REJECT` |
| `exp_decay_5y__elastic_linear_cal` | `155` | `-423.88` | `-0.012545` | `-0.015558` | `-0.064031` | `-0.023702` | `0.1141` | `0.8175` | `REJECT` |
| `rolling_15y__xgb_v2_cal` | `155` | `-517.76` | `0.004134` | `0.006006` | `-0.129727` | `-0.016891` | `0.1041` | `0.8674` | `REJECT` |
| `rolling_10y__resmlp_v2_cal` | `155` | `-524.3` | `-0.013663` | `-0.015794` | `-0.103896` | `-0.007265` | `0.1594` | `0.9047` | `REJECT` |
| `expanding__elastic_linear_cal` | `155` | `-604.02` | `-0.009708` | `-0.015576` | `-0.092555` | `-0.038548` | `0.078` | `0.8501` | `REJECT` |
| `expanding__lgbm_v2_cal` | `155` | `-624.26` | `-0.006096` | `-0.003854` | `-0.105075` | `-0.045896` | `0.0652` | `0.9267` | `REJECT` |
| `rolling_10y__elastic_linear_cal` | `155` | `-664.14` | `-0.001129` | `-0.00087` | `-0.108965` | `-0.053906` | `0.107` | `0.944` | `REJECT` |
| `expanding__xgb_v2_cal` | `155` | `-687.95` | `-0.007617` | `-0.005053` | `-0.142653` | `-0.026722` | `0.0657` | `0.952` | `REJECT` |
| `exp_decay_5y__xgb_v2_cal` | `155` | `-717.54` | `-0.002771` | `-0.001386` | `-0.146451` | `-0.037063` | `0.0695` | `0.9167` | `REJECT` |
| `exp_decay_5y__lgbm_v2_cal` | `155` | `-781.48` | `-0.000967` | `0.000184` | `-0.130504` | `-0.066908` | `0.0662` | `0.9227` | `REJECT` |
| `rolling_15y__causal_tcn_v2_cal` | `155` | `-1117.33` | `0.001069` | `0.000772` | `-0.193045` | `-0.08126` | `0.0694` | `0.9933` | `REJECT` |
| `rolling_10y__causal_tcn_v2_cal` | `155` | `-1306.03` | `-0.010162` | `-0.010251` | `-0.215662` | `-0.095238` | `0.0863` | `0.9993` | `REJECT` |
| `expanding__causal_tcn_v2_cal` | `155` | `-1595.35` | `-0.011325` | `-0.010813` | `-0.240366` | `-0.124033` | `0.0747` | `0.9973` | `REJECT` |
| `exp_decay_5y__causal_tcn_v2_cal` | `155` | `-1937.47` | `-0.018774` | `-0.016869` | `-0.311699` | `-0.134296` | `0.1138` | `0.9993` | `REJECT` |

- **Top Features (XGB `exp_decay_5y`):** `fred_real_yield_10y, dist_low_60d, atr_14_bps, alfred_cpi_surp_12m, gold_silver_ratio, gvz_vix_ratio, gold_minus_tip_20d, dist_high_60d`
- **Regime Breakdown (`exp_decay_5y` Ensemble):** `{"vol_regime": {"high": {"n": 42, "sum_xp": -72.12, "mean_bs_diff": -0.005726}, "low": {"n": 60, "sum_xp": -269.94, "mean_bs_diff": -0.006535}, "mid": {"n": 53, "sum_xp": 138.23, "mean_bs_diff": 0.009931}}, "ry_regime": {"falling_ry": {"n": 77, "sum_xp": -99.52, "mean_bs_diff": 0.005804}, "rising_ry": {"n": 78, "sum_xp": -104.3, "mean_bs_diff": -0.007091}}}`

## Phase E Collective Intelligence (`5d` & `20d`)

- **`5d` (`n=964`, `K_eff=4.106`):** Consensus Brier `0.248383` vs strongest `agent_fear_vol` (`{'agent_momentum': 0.249231, 'agent_mean_reversion': 0.249699, 'agent_macro_rates': 0.255737, 'agent_fear_vol': 0.248719, 'agent_cot_positioning': 0.255875}`) | NW HAC: `{"jsd_no_fv_to_log_fut_abs_move": {"coef": 0.016499, "nw_se": 0.045424, "nw_t": 0.3632, "p_two": 0.716519, "lag": 6}, "jsd_no_fv_to_best_agent_brier": {"coef": -0.008546, "nw_se": 0.004808, "nw_t": -1.7773, "p_two": 0.075838, "lag": 6}}`
- **`20d` (`n=246`, `K_eff=3.443`):** Consensus Brier `0.249282` vs strongest `agent_mean_reversion` (`{'agent_momentum': 0.255747, 'agent_mean_reversion': 0.254914, 'agent_macro_rates': 0.259961, 'agent_fear_vol': 0.259659, 'agent_cot_positioning': 0.266869}`) | NW HAC: `{"jsd_no_fv_to_log_fut_abs_move": {"coef": 0.001169, "nw_se": 0.087316, "nw_t": 0.0134, "p_two": 0.989325, "lag": 4}, "jsd_no_fv_to_best_agent_brier": {"coef": 0.003547, "nw_se": 0.011738, "nw_t": 0.3022, "p_two": 0.762764, "lag": 4}}`

## Latest Research Briefing (Non-Trading)

- **`1d`** (as of `2026-12-28`, ref `$3603.10`, `weights={'null': 0.1403, 'elastic': 0.1547, 'xgb_v2': 0.1645, 'lgb_v2': 0.1605, 'resmlp_v2': 0.2057, 'tcn_v2': 0.1742}`): `P(down)=0.2917`, `P(flat)=0.3543`, `P(up)=0.354` | `P10=$3557.26`, `P50=$3610.36`, `P90=$3666.13`, `E[P]=$3610.60`.
- **`5d`** (as of `2026-12-16`, ref `$3638.80`, `weights={'null': 0.1202, 'elastic': 0.2466, 'xgb_v2': 0.1388, 'lgb_v2': 0.1323, 'resmlp_v2': 0.2293, 'tcn_v2': 0.1328}`): `P(down)=0.2471`, `P(flat)=0.2776`, `P(up)=0.4753` | `P10=$3554.97`, `P50=$3689.74`, `P90=$3816.38`, `E[P]=$3695.79`.
- **`20d`** (as of `2026-11-17`, ref `$3864.20`, `weights={'null': 0.006, 'elastic': 0.2645, 'xgb_v2': 0.2241, 'lgb_v2': 0.2093, 'resmlp_v2': 0.2944, 'tcn_v2': 0.0017}`): `P(down)=0.1745`, `P(flat)=0.2138`, `P(up)=0.6117` | `P10=$3777.25`, `P50=$4017.79`, `P90=$4268.59`, `E[P]=$4055.30`.
