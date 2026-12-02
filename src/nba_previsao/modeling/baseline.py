"""Reproducao justa dos baselines (Projeto 2 e Elo Puro) nos mesmos folds temporais."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from nba_previsao.features.builder import BASELINE_P2_FEATURES
from nba_previsao.modeling.splits import WalkForwardFold


def evaluate_elo_baseline(
    df: pd.DataFrame,
    folds: list[WalkForwardFold],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Avalia a probabilidade analitica pura do Elo (`elo_home_win_prob`)."""
    all_y: list[np.ndarray] = []
    all_p: list[np.ndarray] = []
    all_seasons: list[np.ndarray] = []

    for fold in folds:
        val_df = df.iloc[fold.val_idx]
        all_y.append(val_df["target_home_win"].to_numpy(dtype=int))
        all_p.append(val_df["elo_home_win_prob"].to_numpy(dtype=float))
        all_seasons.append(val_df["season"].astype(str).to_numpy())

    return np.concatenate(all_y), np.concatenate(all_p), np.concatenate(all_seasons)


def evaluate_project2_baselines(
    df: pd.DataFrame,
    folds: list[WalkForwardFold],
    random_state: int = 42,
) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Reproduz os modelos do Projeto 2 (4 features) sem data leakage no Walk-Forward."""
    features = list(BASELINE_P2_FEATURES)

    factories = {
        "Baseline_P2_SVM": lambda: Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                (
                    "model",
                    SVC(
                        C=0.05,
                        kernel="rbf",
                        gamma="scale",
                        probability=True,
                        random_state=random_state,
                    ),
                ),
            ]
        ),
        "Baseline_P2_RF": lambda: Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "model",
                    RandomForestClassifier(
                        n_estimators=250,
                        max_depth=6,
                        min_samples_split=20,
                        random_state=random_state,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
    }

    results: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for name, make_model in factories.items():
        all_y: list[np.ndarray] = []
        all_p: list[np.ndarray] = []
        all_seasons: list[np.ndarray] = []

        for fold in folds:
            train_df = df.iloc[fold.train_idx]
            val_df = df.iloc[fold.val_idx]

            model = make_model()
            model.fit(
                train_df[features],
                train_df["target_home_win"].to_numpy(dtype=int),
            )
            probs = model.predict_proba(val_df[features])[:, 1]

            all_y.append(val_df["target_home_win"].to_numpy(dtype=int))
            all_p.append(probs)
            all_seasons.append(val_df["season"].astype(str).to_numpy())

        results[name] = (
            np.concatenate(all_y),
            np.concatenate(all_p),
            np.concatenate(all_seasons),
        )

    return results
