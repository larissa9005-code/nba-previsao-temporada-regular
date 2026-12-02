"""Divisoes temporais (Walk-Forward) por temporada — zero mistura passado/futuro."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class WalkForwardFold:
    """Um bloco cronologico onde o treino e estritamente anterior a validacao."""

    name: str
    val_season: str
    train_idx: np.ndarray
    val_idx: np.ndarray


def build_season_walk_forward_folds(
    df: pd.DataFrame,
    min_train_seasons: int = 2,
) -> list[WalkForwardFold]:
    """Cria janelas expansivas cronologicas (Expanding-Window Walk-Forward).

    Exemplo com temporadas 2021-22 .. 2026-27 e `min_train_seasons=2`:
    - Fold 1: Treino [2021-22, 2022-23]          -> Validacao [2023-24]
    - Fold 2: Treino [2021-22 .. 2023-24]        -> Validacao [2024-25]
    - Fold 3: Treino [2021-22 .. 2024-25]        -> Validacao [2025-26]
    - Fold 4: Treino [2021-22 .. 2025-26]        -> Validacao [2026-27]
    """
    ordered = df.sort_values(["game_date", "game_id"]).reset_index(drop=True)
    seasons = sorted(ordered["season"].astype(str).unique().tolist())

    if len(seasons) <= min_train_seasons:
        raise ValueError(
            f"Sao necessarias mais de {min_train_seasons} temporadas para Walk-Forward "
            f"(encontradas: {seasons})."
        )

    folds: list[WalkForwardFold] = []
    for i in range(min_train_seasons, len(seasons)):
        train_seasons = set(seasons[:i])
        val_season = seasons[i]

        train_mask = ordered["season"].astype(str).isin(train_seasons)
        val_mask = ordered["season"].astype(str) == val_season

        train_idx = np.flatnonzero(train_mask.to_numpy())
        val_idx = np.flatnonzero(val_mask.to_numpy())

        if len(train_idx) == 0 or len(val_idx) == 0:
            continue

        # Trava de seguranca: garante que a ultima data do treino e anterior a validacao
        max_train_date = pd.to_datetime(ordered.iloc[train_idx]["game_date"]).max()
        min_val_date = pd.to_datetime(ordered.iloc[val_idx]["game_date"]).min()
        if max_train_date >= min_val_date:
            raise ValueError(
                f"Violacao temporal no Fold {val_season}: "
                f"max_train_date ({max_train_date}) >= min_val_date ({min_val_date})."
            )

        folds.append(
            WalkForwardFold(
                name=f"Fold_{i - min_train_seasons + 1}_{val_season}",
                val_season=val_season,
                train_idx=train_idx,
                val_idx=val_idx,
            )
        )

    return folds
