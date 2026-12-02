"""Calibracao de probabilidades (Temperature Scaling e Platt Scaling) e wrapper do modelo."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from sklearn.linear_model import LogisticRegression

from nba_previsao.modeling.evaluation import clip_probabilities


def _probs_to_logits(probs: np.ndarray) -> np.ndarray:
    """Converte probabilidade p em log-odds: ln(p / (1 - p))."""
    p = clip_probabilities(probs)
    return np.log(p / (1.0 - p))


def _logits_to_probs(logits: np.ndarray) -> np.ndarray:
    """Converte log-odds de volta para probabilidade via funcao sigmoide."""
    return 1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))


class TemperatureCalibrator:
    """Calibrador por Temperatura (Temperature Scaling — 1 unico parametro T).

    Formula:
        P_cal = sigmoid( logit(p) / T )

    Por que e tao elegante para modelos regularizados:
    - Sem termo de intercepto, o ponto p = 0.50 (logit = 0) permanece EXATAMENTE em 0.50,
      logo NAO altera nenhum palpite de vencedor (preserva 100% da acuracia!).
    - Quando T < 1 (ex.: T = 0.85), corrige a subconfianca (shrinkage) esticando
      suavemente as pontas (< 30% e >= 80%) e reduzindo Log-Loss e ECE.
    """

    def __init__(self, temperature: float = 1.0) -> None:
        self.temperature: float = float(temperature)
        self._is_fitted: bool = False

    def fit(self, raw_probs: np.ndarray, y_true: np.ndarray) -> "TemperatureCalibrator":
        z = _probs_to_logits(raw_probs)
        y = np.asarray(y_true, dtype=float)

        def nll(temp: float) -> float:
            p = clip_probabilities(_logits_to_probs(z / temp))
            return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))

        res = minimize_scalar(nll, bounds=(0.5, 2.5), method="bounded")
        self.temperature = float(res.x)
        self._is_fitted = True
        return self

    def predict_proba(self, raw_probs: np.ndarray) -> np.ndarray:
        if not self._is_fitted:
            raise RuntimeError("TemperatureCalibrator precisa ser ajustado com `.fit()` antes.")
        z = _probs_to_logits(raw_probs)
        return clip_probabilities(_logits_to_probs(z / self.temperature))


class PlattCalibrator:
    """Calibrador Platt Scaling (2 parametros: inclinacao + intercepto em log-odds)."""

    def __init__(self) -> None:
        self._lr = LogisticRegression(C=10.0, max_iter=500)
        self._is_fitted = False

    def fit(self, raw_probs: np.ndarray, y_true: np.ndarray) -> "PlattCalibrator":
        logits = _probs_to_logits(raw_probs).reshape(-1, 1)
        self._lr.fit(logits, np.asarray(y_true, dtype=int))
        self._is_fitted = True
        return self

    def predict_proba(self, raw_probs: np.ndarray) -> np.ndarray:
        if not self._is_fitted:
            raise RuntimeError("PlattCalibrator precisa ser ajustado com `.fit()` antes.")
        logits = _probs_to_logits(raw_probs).reshape(-1, 1)
        return self._lr.predict_proba(logits)[:, 1]


@dataclass
class CalibratedEnsembleModel:
    """Artefato unico salvo em `models/active_model/model.joblib`.

    Combina um ou mais modelos base (de familias diferentes) via media ponderada
    de probabilidades e aplica calibracao (Temperature ou Platt) no final.
    """

    model_name: str
    feature_names: list[str]
    base_models: dict[str, Any]
    weights: dict[str, float]
    calibrator: TemperatureCalibrator | PlattCalibrator | None = None
    calibration_method: str = "none"
    extra_info: dict[str, Any] = field(default_factory=dict)

    def predict_raw_proba_home(self, X: pd.DataFrame) -> np.ndarray:
        """Retorna a probabilidade bruta (antes da calibracao) de vitoria da Casa."""
        X_ordered = X.loc[:, self.feature_names]
        blended = np.zeros(len(X_ordered), dtype=float)
        total_weight = 0.0

        for name, estimator in self.base_models.items():
            w = float(self.weights.get(name, 0.0))
            if w <= 0.0:
                continue
            probs = estimator.predict_proba(X_ordered)[:, 1]
            blended += w * probs
            total_weight += w

        if total_weight <= 0.0:
            raise ValueError("A soma dos pesos do ensemble deve ser positiva.")

        return clip_probabilities(blended / total_weight)

    def predict_proba_home(self, X: pd.DataFrame) -> np.ndarray:
        """Retorna a probabilidade final calibrada de vitoria da Casa."""
        raw = self.predict_raw_proba_home(X)
        if self.calibrator is not None:
            return clip_probabilities(self.calibrator.predict_proba(raw))
        return raw

    def predict_components(self, X: pd.DataFrame) -> dict[str, np.ndarray]:
        """Retorna as probabilidades individuais de cada familia dentro do ensemble."""
        X_ordered = X.loc[:, self.feature_names]
        return {
            name: clip_probabilities(est.predict_proba(X_ordered)[:, 1])
            for name, est in self.base_models.items()
        }
