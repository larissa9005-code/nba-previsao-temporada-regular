"""Coleta do Injury Report diario da NBA em tempo real via API publica da ESPN (v2)."""

from __future__ import annotations

import re
import time
import unicodedata
from datetime import datetime
from typing import Any, Callable

import pandas as pd
import requests
from nba_api.stats.static import teams as nba_teams

from nba_previsao.config import Settings, settings

ESPN_INJURIES_URL = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/injuries"

# Probabilidade esperada de participacao (Valor Esperado) por status oficial
INJURY_PLAY_PROBABILITY: dict[str, float] = {
    "available": 1.00,
    "active": 1.00,
    "probable": 0.85,
    "questionable": 0.50,
    "day-to-day": 0.50,
    "doubtful": 0.20,
    "out": 0.00,
    "suspended": 0.00,
    "suspension": 0.00,
}

# Mapa de nome completo da equipe -> sigla oficial NBA (inclui variacoes comuns da ESPN)
_TEAM_NAME_TO_ABBR: dict[str, str] = {
    t["full_name"].lower(): str(t["abbreviation"]) for t in nba_teams.get_teams()
}
_TEAM_NAME_TO_ABBR.update(
    {
        "la clippers": "LAC",
        "los angeles clippers": "LAC",
        "la lakers": "LAL",
        "los angeles lakers": "LAL",
    }
)

_SUFFIX_RE = re.compile(r"\b(jr|sr|ii|iii|iv|v)\b\.?", flags=re.IGNORECASE)


def normalize_player_name(name: str) -> str:
    """Normaliza nomes para parear nba_api e ESPN sem erros de acento/sufixo.

    Exemplo: `"Nikola Jokić"` -> `"nikola jokic"`, `"Gary Trent Jr."` -> `"gary trent"`.
    """
    text = unicodedata.normalize("NFKD", str(name))
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    text = text.lower().replace("-", " ").replace("'", "").replace(".", "")
    text = _SUFFIX_RE.sub("", text)
    return " ".join(text.split())


def status_to_play_probability(status: str, comment: str = "") -> float:
    """Converte o status textual do Injury Report em probabilidade de jogar [0, 1]."""
    clean = str(status or "").strip().lower()
    if clean in INJURY_PLAY_PROBABILITY:
        # Refina `Day-To-Day` olhando o comentario se mencionar explicitamente status mais forte
        if clean == "day-to-day" and comment:
            c_low = comment.lower()
            if "ruled out" in c_low or "will not play" in c_low or "out for" in c_low:
                return 0.00
            if "doubtful" in c_low:
                return 0.20
            if "probable" in c_low or "expected to play" in c_low:
                return 0.85
        return INJURY_PLAY_PROBABILITY[clean]

    for key, prob in INJURY_PLAY_PROBABILITY.items():
        if key in clean:
            return prob
    return 0.50


def parse_espn_injuries_payload(payload: dict[str, Any]) -> pd.DataFrame:
    """Converte o JSON da ESPN em DataFrame padronizado de lesoes do dia."""
    rows: list[dict[str, Any]] = []
    fetched_at = datetime.now().isoformat(timespec="seconds")

    for team_block in payload.get("injuries", []):
        team_name = str(team_block.get("displayName", "")).strip()
        team_abbr = _TEAM_NAME_TO_ABBR.get(team_name.lower(), "")
        if not team_abbr:
            continue

        for item in team_block.get("injuries", []):
            athlete = item.get("athlete") or {}
            player_name = str(athlete.get("displayName", "")).strip()
            if not player_name:
                continue

            status = str(item.get("status", "")).strip()
            short_comment = str(item.get("shortComment", "") or "").strip()
            play_prob = status_to_play_probability(status, short_comment)

            rows.append(
                {
                    "team_abbr": team_abbr,
                    "team_name": team_name,
                    "player_name": player_name,
                    "player_name_norm": normalize_player_name(player_name),
                    "status": status,
                    "play_prob": float(play_prob),
                    "short_comment": short_comment,
                    "fetched_at": fetched_at,
                }
            )

    cols = [
        "team_abbr",
        "team_name",
        "player_name",
        "player_name_norm",
        "status",
        "play_prob",
        "short_comment",
        "fetched_at",
    ]
    if not rows:
        return pd.DataFrame(columns=cols)

    return (
        pd.DataFrame(rows)
        .drop_duplicates(subset=["team_abbr", "player_name_norm"], keep="first")
        .sort_values(["team_abbr", "play_prob", "player_name"])
        .reset_index(drop=True)
    )


def fetch_current_injuries(
    cfg: Settings = settings,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> pd.DataFrame:
    """Baixa o Injury Report atual da NBA via ESPN com retry educado."""
    last_error: Exception | None = None
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}

    for attempt in range(1, cfg.api_max_retries + 1):
        try:
            resp = requests.get(
                ESPN_INJURIES_URL,
                headers=headers,
                timeout=cfg.api_timeout_seconds,
            )
            resp.raise_for_status()
            return parse_espn_injuries_payload(resp.json())
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            if attempt < cfg.api_max_retries:
                sleep_fn(cfg.api_pause_seconds * (2 ** (attempt - 1)))

    raise RuntimeError(
        f"Falha ao baixar Injury Report da ESPN apos {cfg.api_max_retries} tentativas: {last_error}"
    ) from last_error
