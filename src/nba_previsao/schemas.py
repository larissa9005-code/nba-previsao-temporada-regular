"""Contratos de dados (Schemas) e validadores de integridade do projeto.

Na metodologia SDD, um Contrato de Dados garante que nenhum dado corrompido,
duplicado ou com vazamento de informacao avance para a etapa de modelagem.
"""

from __future__ import annotations

from datetime import date, datetime
from typing import Literal

import pandas as pd
from pydantic import BaseModel, Field, model_validator


class DataContractError(ValueError):
    """Erro levantado quando uma tabela viola o contrato de dados definido na Spec."""


# Colunas obrigatorias da Camada Silver (data/processed/games.parquet)
SILVER_BASE_COLUMNS: tuple[str, ...] = (
    "game_id",
    "season",
    "game_date",
    "home_team_id",
    "home_team_abbr",
    "away_team_id",
    "away_team_abbr",
    "is_completed",
    "home_pts",
    "away_pts",
    "home_win",
)

# Estatisticas numericas do box score coletadas por time na v1
BOX_SCORE_STAT_SUFFIXES: tuple[str, ...] = (
    "pts",
    "fgm",
    "fga",
    "fg3m",
    "fg3a",
    "ftm",
    "fta",
    "oreb",
    "dreb",
    "tov",
    "ast",
)

SILVER_BOX_SCORE_COLUMNS: tuple[str, ...] = tuple(
    f"{side}_{stat}"
    for side in ("home", "away")
    for stat in BOX_SCORE_STAT_SUFFIXES
)

SILVER_REQUIRED_COLUMNS: tuple[str, ...] = tuple(
    dict.fromkeys((*SILVER_BASE_COLUMNS, *SILVER_BOX_SCORE_COLUMNS))
)


def validate_silver_games(df: pd.DataFrame) -> pd.DataFrame:
    """Valida se o DataFrame da Camada Silver cumpre todas as regras do contrato.

    Regras verificadas:
    1. Todas as colunas obrigatorias estao presentes.
    2. Nao ha `game_id` nulo nem duplicado (1 linha = 1 partida).
    3. Mandante nunca e igual ao visitante (`home_team_id != away_team_id`).
    4. Para jogos futuros (`is_completed == False`):
       `home_win`, `home_pts` e `away_pts` DEVEM ser nulos (evita o bug de
       tratar jogo futuro como vitoria do visitante).
    5. Para jogos encerrados (`is_completed == True`):
       `home_pts`, `away_pts` e `home_win` nao podem ser nulos, nao existem
       empates na NBA e `home_win` deve bater exatamente com `home_pts > away_pts`.
    6. Nenhuma estatistica de box score pode ter valor negativo.
    """
    missing_cols = [col for col in SILVER_REQUIRED_COLUMNS if col not in df.columns]
    if missing_cols:
        raise DataContractError(
            f"Colunas obrigatorias ausentes na tabela Silver: {missing_cols}"
        )

    if df.empty:
        return df

    if df["game_id"].isna().any():
        raise DataContractError("Existem registros com `game_id` nulo.")

    duplicated_ids = df.loc[df["game_id"].duplicated(), "game_id"].tolist()
    if duplicated_ids:
        raise DataContractError(
            f"Existem jogos duplicados na tabela Silver (ex.: {duplicated_ids[:5]})."
        )

    same_team = df["home_team_id"] == df["away_team_id"]
    if same_team.any():
        bad_ids = df.loc[same_team, "game_id"].tolist()
        raise DataContractError(
            f"Mandante igual ao visitante nos jogos: {bad_ids[:5]}."
        )

    if df["is_completed"].isna().any():
        raise DataContractError("A coluna `is_completed` nao pode conter valores nulos.")

    completed_mask = df["is_completed"].astype(bool)
    future_mask = ~completed_mask

    # Regra critica anti-vazamento/ruido: jogos futuros precisam ter alvo nulo
    if future_mask.any():
        future_df = df.loc[future_mask]
        if future_df["home_win"].notna().any():
            raise DataContractError(
                "Jogos futuros (`is_completed=False`) devem ter `home_win` nulo (<NA>)."
            )
        if future_df["home_pts"].notna().any() or future_df["away_pts"].notna().any():
            raise DataContractError(
                "Jogos futuros (`is_completed=False`) nao podem ter placar preenchido."
            )

    # Regra para jogos concluidos: placar completo, sem empate e alvo coerente
    if completed_mask.any():
        comp_df = df.loc[completed_mask]
        if (
            comp_df["home_pts"].isna().any()
            or comp_df["away_pts"].isna().any()
            or comp_df["home_win"].isna().any()
        ):
            raise DataContractError(
                "Jogos encerrados (`is_completed=True`) precisam ter `home_pts`, "
                "`away_pts` e `home_win` preenchidos."
            )

        ties = comp_df["home_pts"] == comp_df["away_pts"]
        if ties.any():
            tie_ids = comp_df.loc[ties, "game_id"].tolist()
            raise DataContractError(
                f"Empates detectados em jogos encerrados da NBA (invalido): {tie_ids[:5]}."
            )

        expected_win = (comp_df["home_pts"] > comp_df["away_pts"]).astype("Int8")
        actual_win = comp_df["home_win"].astype("Int8")
        if not (expected_win == actual_win).all():
            raise DataContractError(
                "Inconsistencia encontrada: `home_win` nao corresponde a `home_pts > away_pts`."
            )

    # Estatisticas de box score nao podem ser negativas
    for col in SILVER_BOX_SCORE_COLUMNS:
        series = pd.to_numeric(df[col], errors="coerce")
        if (series < 0).any():
            raise DataContractError(
                f"Valores negativos invalidos encontrados na coluna `{col}`."
            )

    return df


class ModelMetadata(BaseModel):
    """Ficha tecnica salva em `models/active_model/metadata.json`."""

    model_name: str
    model_version: Literal["v1", "v2"] = "v1"
    trained_at: datetime
    last_training_game_date: date
    feature_names: list[str] = Field(min_length=1)
    calibration_method: str
    backtest_metrics: dict[str, float]
    baseline_metrics: dict[str, float] = Field(default_factory=dict)


class FeatureContribution(BaseModel):
    """Representa o peso de um fator explicativo em um jogo especifico."""

    feature_name: str
    display_label: str
    value_summary: str
    impact_on_home_win: float  # Positivo favorece Casa, negativo favorece Visitante


class GamePrediction(BaseModel):
    """Contrato padronizado de saida para a previsao de uma partida."""

    game_id: str
    game_date: date
    home_team: str
    away_team: str
    prob_home_raw: float = Field(ge=0.0, le=1.0)
    prob_home_calibrated: float = Field(ge=0.0, le=1.0)
    prob_away_calibrated: float = Field(ge=0.0, le=1.0)
    predicted_winner: Literal["Casa", "Visitante"]
    confidence_level: Literal["Alta", "Moderada", "Baixa"]
    top_factors: list[FeatureContribution] = Field(default_factory=list)

    @model_validator(mode="after")
    def _check_probabilities_sum_to_one(self) -> "GamePrediction":
        total = self.prob_home_calibrated + self.prob_away_calibrated
        if abs(total - 1.0) > 1e-4:
            raise ValueError(
                f"As probabilidades calibradas devem somar 1.0 (recebido: {total:.6f})."
            )
        return self
