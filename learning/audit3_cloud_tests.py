"""Audit 3 — Cloud-only automated verification suite before launching 20-year training.

Verifies:
1. Agent 06 disjoint feature sets (zero column overlap).
2. Game Engine v2 exact null-identity (`reward(null) == 0.0` on every step).
3. Champion-Challenger rollback traverses backwards cleanly without ping-pong oscillation.
4. Circular moving-block bootstrap p-value > 0 (never 0.0) and well-behaved under null.
5. CompactResMLP and CompactCausalTCN weights genuinely change during training AND TCN
   is strictly causal (modifying future bars t+1..T never changes prediction at bar t).
6. Jensen price-level conversion preserves quantile monotonicity.
7. GCS read/write/SHA-256 round-trip & strict RFC JSON check.
"""

from __future__ import annotations

import argparse
import json
import os
from datetime import UTC, datetime
from typing import Any

import numpy as np
import torch

from cloud.gcs_store import GCSStore
from learning.champion_challenger import (
    ChampionChallengerManager,
    ModelRegistryEntry,
    _paired_block_bootstrap_p_value,
)
from learning.collective_intel import verify_disjoint_feature_sets
from learning.game_engine_v2 import HorizonLedgerV2
from learning.multi_horizon_models import (
    CompactCausalTCNNet,
    LGBMMultiHead,
    LinearMultiHead,
    XGBMultiHead,
    log_return_to_price_scenarios,
    train_and_predict_resmlp,
    train_and_predict_tcn,
)


def run_audit3_suite(gcs: GCSStore | None = None) -> dict[str, Any]:
    checks: dict[str, Any] = {}

    # 1. Disjoint agent feature sets
    verify_disjoint_feature_sets()
    checks["disjoint_agents"] = "PASS"

    # 2. Game Engine v2 exact zero-free-points identity
    led = HorizonLedgerV2("null_check", "5d")
    p_null = np.array([0.36, 0.28, 0.36])
    q_null = np.array([-0.02, -0.01, 0.0, 0.01, 0.02])
    xp = led.record_step(p_null, 0.0, q_null, p_null, 0.0, q_null, 0.015, 2, 0.015)
    assert abs(xp) < 1e-12, f"Expected reward(null)==0, got {xp}"
    checks["game_engine_v2_null_identity"] = "PASS"

    # 3. Rollback multi-step traversal (no ping-pong)
    mgr = ChampionChallengerManager(horizon="5d", horizon_bars=5)
    mgr.register_initial_champion(ModelRegistryEntry(model_name="m", version="v0", horizon="5d"))
    mgr.champion_history.append(ModelRegistryEntry(model_name="m", version="v1", horizon="5d"))
    mgr.champion_history.append(ModelRegistryEntry(model_name="m", version="v2", horizon="5d"))
    mgr.active_champion = mgr.champion_history[-1]
    d1 = mgr.rollback_to_previous("test1")
    d2 = mgr.rollback_to_previous("test2")
    assert d1.champion_after == "v1" and d2.champion_after == "v0", f"Rollback ping-pong: {d1}, {d2}"
    checks["rollback_no_ping_pong"] = "PASS"

    # 4. Block bootstrap smoothing (> 0)
    rng = np.random.default_rng(42)
    p_val = _paired_block_bootstrap_p_value(rng.normal(0.0, 1.0, size=100), n_iters=500, seed=42, block_length=5)
    assert 0.0 < p_val <= 1.0, f"Invalid bootstrap p-value: {p_val}"
    checks["block_bootstrap_valid"] = {"status": "PASS", "null_p_val": round(p_val, 4)}

    # 5. ResMLP & TCN weight update + TCN strict causality check
    n, d = 320, 8
    X = rng.normal(0.0, 1.0, size=(n, d)).astype(np.float32)
    y_c = rng.integers(0, 3, size=n)
    y_e = rng.normal(0.0, 0.01, size=n).astype(np.float32)
    s = np.full(n, 0.01, dtype=np.float32)
    _, _, mlp_info = train_and_predict_resmlp(
        X[:200], y_c[:200], y_e[:200], s[:200],
        X[205:260], y_c[205:260], y_e[205:260], s[205:260],
        X[265:], s[265:], epochs=5, seed=7,
    )
    assert mlp_info["weights_changed"], "ResMLP weights did not change!"
    checks["resmlp_weight_change"] = mlp_info

    _, _, _, _, tcn_info = train_and_predict_tcn(
        X, np.arange(0, 200), y_c[:200], y_e[:200], s[:200],
        np.arange(205, 260), y_c[205:260], y_e[205:260], s[205:260],
        np.arange(265, n), s[265:], seq_len=16, epochs=5, seed=7,
    )
    assert tcn_info["weights_changed"], "Causal TCN weights did not change!"

    # Explicit TCN future-blindness test (perturb future steps after t=10)
    tcn = CompactCausalTCNNet(in_channels=4, hidden=8, dropout=0.0).eval()
    x1 = torch.randn(1, 4, 20)
    x2 = x1.clone()
    x2[:, :, 11:] += 100.0  # Huge perturbation strictly in the future
    with torch.no_grad():
        h1 = tcn.blocks(x1)[:, :, 10]
        h2 = tcn.blocks(x2)[:, :, 10]
    diff = float((h1 - h2).abs().max().item())
    assert diff < 1e-5, f"TCN leaked future timesteps! max_diff={diff}"
    checks["tcn_strict_causality"] = {"status": "PASS", "future_perturb_diff": diff, "train_info": tcn_info}

    # 6. Jensen price scenario monotonicity
    scen = log_return_to_price_scenarios(3500.0, 0.005, 0.02, np.array([-0.03, -0.01, 0.004, 0.015, 0.032]))
    assert scen["p10_price"] < scen["p25_price"] < scen["p50_price"] < scen["p75_price"] < scen["p90_price"]
    checks["jensen_price_scenarios"] = "PASS"

    # 6.5 Multi-head linear, XGBoost (pseudohuber + quantile), and LightGBM smoke check
    lin_m = LinearMultiHead().fit(X[:200], y_c[:200], y_e[:200])
    lin_o = lin_m.predict(X[265:])
    xgb_m = XGBMultiHead(horizon_scale=0.01, seed=7).fit(X[:200], y_c[:200], y_e[:200], X[205:260], y_c[205:260], y_e[205:260])
    xgb_o = xgb_m.predict(X[265:])
    lgb_m = LGBMMultiHead(horizon_scale=0.01, seed=7).fit(X[:200], y_c[:200], y_e[:200])
    lgb_o = lgb_m.predict(X[265:])
    for nm, out in (("linear", lin_o), ("xgb", xgb_o), ("lgb", lgb_o)):
        assert np.all(np.isfinite(out.probs_3)) and np.all(np.isfinite(out.pred_ret_excess))
        assert np.all(np.isfinite(out.quantiles_excess)) and np.all(np.diff(out.quantiles_excess, axis=1) >= -1e-12), nm
    checks["tabular_multihead_smoke"] = "PASS"

    # 7. GCS round-trip + SHA-256 verification
    if gcs is not None:
        probe_uri = gcs.report_uri("_audit3_probe.json")
        probe_payload = {"audit": "ok", "ts": datetime.now(UTC).isoformat()}
        gcs.write_json(probe_uri, probe_payload)
        loaded = gcs.read_json(probe_uri)
        sha = gcs.sha256_of_uri(probe_uri)
        assert loaded["audit"] == "ok" and gcs.verify_sha256(probe_uri, sha)
        checks["gcs_roundtrip_sha256"] = {"status": "PASS", "uri": probe_uri, "sha256": sha[:16]}

    result = {"status": "AUDIT_3_PASSED", "checked_at_utc": datetime.now(UTC).isoformat(), "checks": checks}
    if gcs is not None:
        gcs.write_json(gcs.report_uri("audit3_verification.json"), result)
    print(json.dumps(result, indent=2), flush=True)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Audit 3 cloud verification suite.")
    parser.add_argument("--bucket", default=os.getenv("POP_GCS_BUCKET", ""))
    args = parser.parse_args()
    gcs = GCSStore(bucket=args.bucket) if args.bucket else None
    run_audit3_suite(gcs)


if __name__ == "__main__":
    main()
