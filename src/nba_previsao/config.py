"""Configuracoes centrais do projeto NBA Previsao.

Centralizar caminhos, temporadas e constantes aqui evita numeros ou rotas
espalhados pelo codigo e garante que todos os modulos falem a mesma lingua.
"""

from __future__ import annotations

from pathlib import Path
from pydantic import BaseModel, Field


def _find_project_root() -> Path:
    """Localiza a raiz do repositorio a partir da posicao deste arquivo."""
    # Este arquivo fica em: <raiz>/src/nba_previsao/config.py
    return Path(__file__).resolve().parents[2]


class Settings(BaseModel):
    """Parametros globais da aplicacao e dos experimentos."""

    project_root: Path = Field(default_factory=_find_project_root)

    # Temporadas regulares coletadas (padrao oficial da NBA: "YYYY-YY")
    seasons: list[str] = Field(
        default_factory=lambda: [
            "2021-22",
            "2022-23",
            "2023-24",
            "2024-25",
            "2025-26",
            "2026-27",
        ]
    )
    current_season: str = "2026-27"

    # Reprodutibilidade: fixa a aleatoriedade nos modelos e divisoes
    random_state: int = 42

    # Limiares de confianca exibidos no relatorio Markdown (distancia de 50%)
    high_confidence_threshold: float = 0.68
    moderate_confidence_threshold: float = 0.58

    # Controle educado de requisicoes para a API da NBA
    api_timeout_seconds: int = 30
    api_pause_seconds: float = 1.2
    api_max_retries: int = 3

    @property
    def data_dir(self) -> Path:
        return self.project_root / "data"

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def processed_dir(self) -> Path:
        return self.data_dir / "processed"

    @property
    def features_dir(self) -> Path:
        return self.data_dir / "features"

    @property
    def models_dir(self) -> Path:
        return self.project_root / "models"

    @property
    def reports_dir(self) -> Path:
        return self.project_root / "relatorios"

    def ensure_directories(self) -> None:
        """Cria automaticamente as pastas de dados, modelos e relatorios."""
        for directory in (
            self.raw_dir,
            self.processed_dir,
            self.features_dir,
            self.models_dir,
            self.reports_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)


# Instancia padrao reutilizada pelos modulos
settings = Settings()
