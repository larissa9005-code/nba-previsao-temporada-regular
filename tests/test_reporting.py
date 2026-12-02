"""Testes unitarios e de integracao sintetica do Modulo 4 (Relatorio Diario)."""

from __future__ import annotations

from datetime import date, datetime

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from nba_previsao.config import Settings
from nba_previsao.features.builder import FEATURE_COLUMNS_V1, build_feature_table_v1
from nba_previsao.modeling.calibration import CalibratedEnsembleModel
from nba_previsao.reporting.explain import _describe_concept, _feature_to_concept
from nba_previsao.reporting.html_report import save_round_html
from nba_previsao.reporting.markdown_report import save_round_markdown
from nba_previsao.reporting.predict import (
    classify_confidence,
    compute_family_consensus,
    predict_round,
)
from nba_previsao.schemas import ModelMetadata
from tests.test_no_leakage import _build_synthetic_league


def test_confidence_and_consensus_helpers() -> None:
    assert classify_confidence(0.75) == "Alta"
    assert classify_confidence(0.25) == "Alta"
    assert classify_confidence(0.62) == "Moderada"
    assert classify_confidence(0.53) == "Baixa"

    assert compute_family_consensus({"LR": 0.7, "RF": 0.6, "XGB": 0.8}) == "Unânime (3/3 Casa)"
    assert compute_family_consensus({"LR": 0.3, "RF": 0.4, "XGB": 0.2}) == "Unânime (3/3 Visitante)"
    assert compute_family_consensus({"LR": 0.6, "RF": 0.4, "XGB": 0.7}) == "Maioria (2/3 Casa)"

    assert _feature_to_concept("diff_close_wins_5") == "clutch"
    assert _feature_to_concept("home_close_wins_10") == "clutch"
    clutch_desc = _describe_concept(
        "clutch",
        pd.Series(
            {
                "home_team_abbr": "BOS",
                "away_team_abbr": "LAL",
                "home_close_wins_5": 2.0,
                "home_close_wins_10": 3.0,
                "away_close_wins_5": 0.0,
                "away_close_wins_10": 1.0,
            }
        ),
    )
    assert "BOS 2/5j (3/10j)" in clutch_desc
    assert "LAL 0/5j (1/10j)" in clutch_desc


def test_end_to_end_predict_explain_and_markdown_report(tmp_path) -> None:
    cfg = Settings(project_root=tmp_path)
    cfg.ensure_directories()

    # 1. Gera Silver e Gold sinteticos
    silver = _build_synthetic_league()
    silver.to_parquet(cfg.processed_dir / "games.parquet", index=False)
    gold = build_feature_table_v1(silver)
    gold.to_parquet(cfg.features_dir / "matchup_features_v1.parquet", index=False)

    # 2. Treina um mini-ensemble (LogReg + RF) e salva em models/active_model/
    comp = gold.loc[gold["is_completed"]].reset_index(drop=True)
    features = list(FEATURE_COLUMNS_V1)
    X_train = comp[features]
    y_train = comp["target_home_win"].to_numpy(dtype=int)

    lr = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(C=0.1, max_iter=500)),
        ]
    ).fit(X_train, y_train)
    rf = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("model", RandomForestClassifier(n_estimators=20, max_depth=4, random_state=42)),
        ]
    ).fit(X_train, y_train)

    artifact = CalibratedEnsembleModel(
        model_name="Ensemble_Teste",
        feature_names=features,
        base_models={"LogReg_Tunado": lr, "RandomForest_Tunado": rf},
        weights={"LogReg_Tunado": 0.5, "RandomForest_Tunado": 0.5},
        calibrator=None,
        calibration_method="regularized_soft_voting",
    )

    active_dir = cfg.models_dir / "active_model"
    active_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, active_dir / "model.joblib")

    meta = ModelMetadata(
        model_name="Ensemble_Teste",
        model_version="v1",
        trained_at=datetime(2026, 11, 30, 15, 0, 0),
        last_training_game_date=date(2026, 11, 29),
        feature_names=features,
        calibration_method="regularized_soft_voting",
        backtest_metrics={"accuracy": 0.684, "log_loss": 0.601, "ece": 0.018},
    )
    (active_dir / "metadata.json").write_text(meta.model_dump_json(indent=2), encoding="utf-8")

    # 3. Preve a rodada futura de 2026-11-30 e salva relatorio HTML (e valida Markdown)
    round_preds = predict_round(target_date_str="2026-11-30", cfg=cfg)
    assert len(round_preds.items) == 1
    assert len(round_preds.items[0].prediction.top_factors) == 4

    html_path = save_round_html(round_preds, cfg=cfg)
    assert html_path.exists()
    html_content = html_path.read_text(encoding="utf-8")
    assert "<!DOCTYPE html>" in html_content
    assert "Previsões NBA — Rodada de 30/11/2026" in html_content
    assert "Boston Celtics" in html_content
    assert "Los Angeles Lakers" in html_content
    assert "Voto por Família" in html_content
    assert "Legenda dos Fatores, Siglas e Injury Report" in html_content
    assert "Day-To-Day / Questionable = 50%" in html_content
    assert "Estabilidade da Sequência (v2.2)" in html_content

    md_path = save_round_markdown(round_preds, cfg=cfg)
    assert md_path.exists()
