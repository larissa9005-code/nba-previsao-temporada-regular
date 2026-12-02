"""Testes unitarios do Modulo 3 (Walk-Forward, metricas, calibracao e artefato)."""

from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from nba_previsao.modeling.calibration import (
    CalibratedEnsembleModel,
    PlattCalibrator,
    TemperatureCalibrator,
)
from nba_previsao.modeling.evaluation import compute_metrics, expected_calibration_error
from nba_previsao.modeling.splits import build_season_walk_forward_folds


def test_walk_forward_folds_are_strictly_chronological_and_disjoint() -> None:
    rows = []
    for s_idx, season in enumerate(["2022-23", "2023-24", "2024-25", "2025-26"]):
        base_dt = pd.Timestamp(f"{2022 + s_idx}-11-01")
        for g in range(5):
            rows.append(
                {
                    "game_id": f"002{s_idx}{g:04d}",
                    "season": season,
                    "game_date": base_dt + pd.Timedelta(days=g),
                }
            )
    df = pd.DataFrame(rows)
    folds = build_season_walk_forward_folds(df, min_train_seasons=2)

    assert len(folds) == 2
    assert folds[0].val_season == "2024-25"
    assert folds[1].val_season == "2025-26"

    for fold in folds:
        assert len(set(fold.train_idx).intersection(set(fold.val_idx))) == 0
        max_train = df.iloc[fold.train_idx]["game_date"].max()
        min_val = df.iloc[fold.val_idx]["game_date"].min()
        assert max_train < min_val


def test_metrics_match_known_probability_benchmarks() -> None:
    y_true = np.array([1, 0, 1, 0])
    # Chute constante de 50% (jogar moeda): Log-Loss = ln(2) ~= 0.6931, Brier = 0.25
    coin = np.array([0.5, 0.5, 0.5, 0.5])
    m = compute_metrics(y_true, coin)
    assert m.log_loss == pytest.approx(np.log(2.0), abs=1e-4)
    assert m.brier_score == pytest.approx(0.25, abs=1e-4)
    assert m.ece == pytest.approx(0.0, abs=1e-4)


def test_platt_calibrator_fixes_overconfident_probabilities() -> None:
    rng = np.random.default_rng(42)
    # Probabilidades verdadeiras entre 0.25 e 0.75
    true_p = rng.uniform(0.25, 0.75, size=1000)
    y = rng.binomial(1, true_p)

    # Modelo propositalmente superconfiante (estica os logits por 3x)
    logits = np.log(true_p / (1.0 - true_p))
    overconfident_p = 1.0 / (1.0 + np.exp(-3.0 * logits))

    raw_ece = expected_calibration_error(y, overconfident_p)
    cal = PlattCalibrator().fit(overconfident_p[:600], y[:600])
    cal_p = cal.predict_proba(overconfident_p[600:])
    cal_ece = expected_calibration_error(y[600:], cal_p)

    assert cal_ece < raw_ece


def test_temperature_calibrator_fixes_underconfidence_and_preserves_50_percent_cutoff() -> None:
    rng = np.random.default_rng(99)
    true_p = rng.uniform(0.15, 0.85, size=1500)
    y = rng.binomial(1, true_p)

    # Simula shrinkage (regularizacao forte): comprime logits pela metade (subconfiante)
    logits = np.log(true_p / (1.0 - true_p))
    underconfident_p = 1.0 / (1.0 + np.exp(-0.5 * logits))

    cal = TemperatureCalibrator().fit(underconfident_p[:900], y[:900])
    cal_p = cal.predict_proba(underconfident_p[900:])

    # Deve encontrar T < 1.0 (estica as pontas) e derrubar o ECE
    assert cal.temperature < 0.85
    assert expected_calibration_error(y[900:], cal_p) < expected_calibration_error(
        y[900:], underconfident_p[900:]
    )
    # Propriedade garantida: 0% de mudanca no lado de 50% (preserva 100% da acuracia)
    assert np.array_equal(cal_p >= 0.5, underconfident_p[900:] >= 0.5)


def test_calibrated_ensemble_artifact_roundtrip_joblib(tmp_path) -> None:
    rng = np.random.default_rng(7)
    X = pd.DataFrame({"f1": rng.normal(size=100), "f2": rng.normal(size=100)})
    y = (X["f1"] + 0.5 * X["f2"] > 0).astype(int).to_numpy()

    m1 = LogisticRegression().fit(X, y)
    m2 = LogisticRegression(C=0.1).fit(X, y)
    cal = PlattCalibrator().fit(m1.predict_proba(X)[:, 1], y)

    artifact = CalibratedEnsembleModel(
        model_name="test_ensemble",
        feature_names=["f1", "f2"],
        base_models={"m1": m1, "m2": m2},
        weights={"m1": 0.6, "m2": 0.4},
        calibrator=cal,
        calibration_method="platt_temporal",
    )

    out_path = tmp_path / "model.joblib"
    joblib.dump(artifact, out_path)
    loaded: CalibratedEnsembleModel = joblib.load(out_path)

    # Passando colunas em ordem invertida: o wrapper deve reordenar automaticamente
    probs = loaded.predict_proba_home(X[["f2", "f1"]])
    assert probs.shape == (100,)
    assert np.all((probs > 0.0) & (probs < 1.0))
