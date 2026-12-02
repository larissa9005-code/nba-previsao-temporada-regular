"""Metricas de classificacao e qualidade probabilistica (Acuracia, Log-Loss, Brier, AUC, ECE)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, roc_auc_score

PROB_EPS: float = 1e-6


@dataclass(frozen=True)
class ClassificationMetrics:
    """Conjunto completo de metricas para comparar modelos de forma honesta."""

    n_games: int
    accuracy: float
    log_loss: float
    brier_score: float
    roc_auc: float
    ece: float  # Expected Calibration Error (quanto menor, mais honestas as probabilidades)

    def to_dict(self) -> dict[str, float]:
        return {
            "n_games": float(self.n_games),
            "accuracy": round(self.accuracy, 5),
            "log_loss": round(self.log_loss, 5),
            "brier_score": round(self.brier_score, 5),
            "roc_auc": round(self.roc_auc, 5),
            "ece": round(self.ece, 5),
        }


def clip_probabilities(probs: np.ndarray) -> np.ndarray:
    """Evita log(0) mantendo probabilidades dentro de [1e-6, 1 - 1e-6]."""
    arr = np.asarray(probs, dtype=float)
    return np.clip(arr, PROB_EPS, 1.0 - PROB_EPS)


def expected_calibration_error(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> float:
    """Calcula o ECE (Erro Esperado de Calibracao).

    Divide as previsoes em `n_bins` faixas de probabilidade e mede a media
    ponderada de |probabilidade_media_prevista - taxa_real_de_vitorias|.
    Um modelo perfeitamente calibrado tem ECE = 0.0.
    """
    y_t = np.asarray(y_true, dtype=float)
    y_p = clip_probabilities(y_prob)
    bins = np.linspace(0.0, 1.0, n_bins + 1)

    ece = 0.0
    total = len(y_t)
    if total == 0:
        return 0.0

    for i in range(n_bins):
        if i == n_bins - 1:
            mask = (y_p >= bins[i]) & (y_p <= bins[i + 1])
        else:
            mask = (y_p >= bins[i]) & (y_p < bins[i + 1])

        count = int(mask.sum())
        if count == 0:
            continue
        avg_conf = float(y_p[mask].mean())
        avg_acc = float(y_t[mask].mean())
        ece += (count / total) * abs(avg_conf - avg_acc)

    return float(ece)


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> ClassificationMetrics:
    """Calcula Acuracia, Log-Loss, Brier Score, ROC-AUC e ECE."""
    y_t = np.asarray(y_true, dtype=int)
    y_p = clip_probabilities(y_prob)
    y_pred = (y_p >= 0.5).astype(int)

    acc = float(accuracy_score(y_t, y_pred))
    ll = float(log_loss(y_t, y_p, labels=[0, 1]))
    brier = float(brier_score_loss(y_t, y_p))
    # ROC-AUC exige as duas classes presentes
    auc = float(roc_auc_score(y_t, y_p)) if len(np.unique(y_t)) == 2 else 0.5
    ece = expected_calibration_error(y_t, y_p, n_bins=10)

    return ClassificationMetrics(
        n_games=len(y_t),
        accuracy=acc,
        log_loss=ll,
        brier_score=brier,
        roc_auc=auc,
        ece=ece,
    )


def compute_calibration_table(
    y_true: np.ndarray,
    y_prob: np.ndarray,
) -> pd.DataFrame:
    """Tabela didatica de calibracao por faixas de probabilidade da Casa."""
    y_t = np.asarray(y_true, dtype=float)
    y_p = clip_probabilities(y_prob)

    edges = [0.0, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 1.01]
    labels = [
        "< 30%",
        "30% – 40%",
        "40% – 50%",
        "50% – 60%",
        "60% – 70%",
        "70% – 80%",
        ">= 80%",
    ]

    rows: list[dict[str, object]] = []
    for idx, label in enumerate(labels):
        mask = (y_p >= edges[idx]) & (y_p < edges[idx + 1])
        count = int(mask.sum())
        if count == 0:
            continue
        mean_pred = float(y_p[mask].mean())
        actual_rate = float(y_t[mask].mean())
        rows.append(
            {
                "Faixa Prob. Casa": label,
                "Jogos": count,
                "Prob. Media Prevista": f"{mean_pred * 100:.1f}%",
                "Taxa Real Casa": f"{actual_rate * 100:.1f}%",
                "Diferenca": f"{(actual_rate - mean_pred) * 100:+.1f} pp",
            }
        )
    return pd.DataFrame(rows)
