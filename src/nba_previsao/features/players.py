"""Modulo v2: Estatisticas individuais de jogadores, rotacao e impacto de lesoes.

Calcula features estritamente PRE-JOGO sem data leakage:
- Usa o Game Score (John Hollinger) como indice sintetico de impacto individual.
- Reconstroi a rotacao ativa de cada time nos ultimos 15 jogos ANTERIORES da temporada.
- Nos jogos historicos encerrados (`is_completed=True`), usa apenas a presenca/ausencia
  binaria (jogou vs. nao jogou) cruzada com as medias PRE-JOGO dos jogadores — nunca os
  pontos/estatisticas feitos na propria partida.
- Nos jogos futuros (`is_completed=False`), aplica Valor Esperado (Esperanca Matematica)
  cruzando a rotacao ativa com o Injury Report diario (Out=0%, Doubtful=20%,
  Questionable/DTD=50%, Probable=85%, Available=100%).
"""

from __future__ import annotations

from collections import defaultdict, deque

import numpy as np
import pandas as pd

from nba_previsao.ingest.injuries import normalize_player_name

# Features individuais/elenco adicionadas na v2 (18 variaveis enxutas)
PLAYER_FEATURES_V2: tuple[str, ...] = (
    "home_avail_gmsc_top8",
    "away_avail_gmsc_top8",
    "diff_avail_gmsc_top8",
    "home_missing_gmsc",
    "away_missing_gmsc",
    "diff_missing_gmsc",
    "home_missing_impact_pct",
    "away_missing_impact_pct",
    "diff_missing_impact_pct",
    "home_top1_missing",
    "away_top1_missing",
    "diff_top1_missing",
    "home_avail_top3_form_ewm5",
    "away_avail_top3_form_ewm5",
    "diff_avail_top3_form_ewm5",
    "home_avail_vs_opp_gmsc",
    "away_avail_vs_opp_gmsc",
    "diff_avail_vs_opp_gmsc",
)

_ALPHA_15: float = 2.0 / (15.0 + 1.0)
_ALPHA_5: float = 2.0 / (5.0 + 1.0)
_PRIOR_VS_OPP_WEIGHT: float = 3.0  # Empirical Bayes shrinkage para poucos confrontos
_LEAGUE_AVG_GMSC: float = 8.0
_MIN_ROTATION_MINUTES: float = 8.0


def parse_minutes(val: object) -> float:
    """Converte minutos da nba_api (`34`, `34.5` ou `'34:12'`) para float."""
    if val is None or pd.isna(val):
        return 0.0
    if isinstance(val, (int, float, np.number)):
        return max(float(val), 0.0)
    text = str(val).strip()
    if not text:
        return 0.0
    if ":" in text:
        parts = text.split(":", 1)
        try:
            return float(parts[0]) + float(parts[1]) / 60.0
        except ValueError:
            return 0.0
    try:
        return max(float(text), 0.0)
    except ValueError:
        return 0.0


def compute_game_score(df: pd.DataFrame) -> pd.Series:
    """Calcula o Game Score (John Hollinger) de cada atuacao individual.

    Formula classica da NBA:
        GmSc = PTS + 0.4*FGM - 0.7*FGA - 0.4*(FTA - FTM)
               + 0.7*OREB + 0.3*DREB + STL + 0.7*AST
               + 0.7*BLK - 0.4*PF - TOV
    """
    num = lambda col: pd.to_numeric(df[col], errors="coerce").fillna(0.0)
    return (
        num("PTS")
        + 0.4 * num("FGM")
        - 0.7 * num("FGA")
        - 0.4 * (num("FTA") - num("FTM"))
        + 0.7 * num("OREB")
        + 0.3 * num("DREB")
        + num("STL")
        + 0.7 * num("AST")
        + 0.7 * num("BLK")
        - 0.4 * num("PF")
        - num("TOV")
    )


def _build_injury_prob_map(injuries_df: pd.DataFrame | None) -> dict[tuple[str, str], float]:
    """Mapa `(team_abbr, player_name_norm) -> play_prob` a partir do Injury Report."""
    if injuries_df is None or injuries_df.empty:
        return {}
    prob_map: dict[tuple[str, str], float] = {}
    for row in injuries_df.itertuples(index=False):
        abbr = str(getattr(row, "team_abbr", "")).strip().upper()
        pnorm = str(getattr(row, "player_name_norm", "")).strip()
        if not pnorm:
            pnorm = normalize_player_name(getattr(row, "player_name", ""))
        prob = float(getattr(row, "play_prob", 1.0))
        if abbr and pnorm:
            prob_map[(abbr, pnorm)] = float(np.clip(prob, 0.0, 1.0))
    return prob_map


def compute_player_features(
    games_df: pd.DataFrame,
    player_games_df: pd.DataFrame,
    injuries_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Calcula as 18 features de jogadores/desfalques (v2) estritamente pre-jogo."""
    ordered_games = games_df.sort_values(["game_date", "game_id"]).reset_index(drop=True)
    injury_map = _build_injury_prob_map(injuries_df)

    # Pre-indexa atuacoes individuais por (game_id, team_id) para percorrer rapidamente
    game_team_logs: dict[tuple[str, int], list[tuple[int, str, float, float]]] = defaultdict(list)

    if player_games_df is not None and not player_games_df.empty:
        p_df = player_games_df.copy()
        p_df["GAME_ID"] = p_df["GAME_ID"].astype(str)
        p_df["TEAM_ID"] = pd.to_numeric(p_df["TEAM_ID"], errors="coerce")
        p_df["PLAYER_ID"] = pd.to_numeric(p_df["PLAYER_ID"], errors="coerce")
        p_df = p_df.dropna(subset=["TEAM_ID", "PLAYER_ID"]).copy()
        p_df["MIN_NUM"] = p_df["MIN"].map(parse_minutes)
        p_df["GMSC"] = compute_game_score(p_df)
        p_df["P_NORM"] = p_df["PLAYER_NAME"].map(normalize_player_name)

        for r in p_df.loc[p_df["MIN_NUM"] > 0].itertuples(index=False):
            key = (str(r.GAME_ID), int(r.TEAM_ID))
            game_team_logs[key].append(
                (int(r.PLAYER_ID), str(r.P_NORM), float(r.MIN_NUM), float(r.GMSC))
            )

    # Estados historicos estritamente anteriores ao jogo atual
    player_ewm15: dict[int, float] = {}
    player_ewm5: dict[int, float] = {}
    player_min15: dict[int, float] = {}
    player_norm_name: dict[int, str] = {}
    player_vs_opp_sum: dict[tuple[int, int], float] = defaultdict(float)
    player_vs_opp_cnt: dict[tuple[int, int], int] = defaultdict(int)

    # Ultimos 15 jogos concluidos do time na temporada atual: deque de sets de player_ids
    team_recent_rosters: dict[int, deque[set[int]]] = defaultdict(lambda: deque(maxlen=15))
    last_season: str | None = None

    def _summarize_team_pregame(
        team_id: int,
        team_abbr: str,
        opp_id: int,
        game_id: str,
        is_completed: bool,
    ) -> tuple[float, float, float, float, float, float]:
        recent_games = team_recent_rosters[team_id]
        n_recent = len(recent_games)
        if n_recent == 0:
            return (np.nan, np.nan, np.nan, np.nan, np.nan, np.nan)

        # Conta em quantos dos ultimos 15 jogos cada jogador atuou pelo time
        appearances: dict[int, int] = defaultdict(int)
        for roster_set in recent_games:
            for pid in roster_set:
                appearances[pid] += 1

        min_apps = 2 if n_recent >= 4 else 1
        rotation_pids = [
            pid
            for pid, cnt in appearances.items()
            if cnt >= min_apps and player_min15.get(pid, 0.0) >= _MIN_ROTATION_MINUTES
        ]
        if len(rotation_pids) < 3:
            return (np.nan, np.nan, np.nan, np.nan, np.nan, np.nan)

        # Disponibilidade esperada no jogo atual
        if is_completed:
            played_ids = {pid for pid, _, _, _ in game_team_logs.get((game_id, team_id), [])}
            # Se nao houver log individual registrado para esse jogo, evita falsos 100% ausentes
            if not played_ids:
                return (np.nan, np.nan, np.nan, np.nan, np.nan, np.nan)
            get_play_prob = lambda pid: 1.0 if pid in played_ids else 0.0
        else:
            abbr_u = team_abbr.upper()
            get_play_prob = lambda pid: injury_map.get((abbr_u, player_norm_name.get(pid, "")), 1.0)

        # Monta tabela da rotacao com metricas estritamente pre-jogo
        rot_entries: list[tuple[float, float, float, float, float]] = []
        for pid in rotation_pids:
            base_g = max(player_ewm15.get(pid, _LEAGUE_AVG_GMSC), 0.0)
            form5_g = player_ewm5.get(pid, base_g)
            cnt_opp = player_vs_opp_cnt.get((pid, opp_id), 0)
            sum_opp = player_vs_opp_sum.get((pid, opp_id), 0.0)
            vs_opp_g = (sum_opp + _PRIOR_VS_OPP_WEIGHT * base_g) / (cnt_opp + _PRIOR_VS_OPP_WEIGHT)
            p_play = get_play_prob(pid)
            rot_entries.append((base_g, form5_g, vs_opp_g, p_play, p_play * base_g))

        # Ordena por forca base (GmSc 15j) para identificar o craque #1
        rot_by_base = sorted(rot_entries, key=lambda x: x[0], reverse=True)
        total_base_gmsc = sum(x[0] for x in rot_by_base)
        top1_missing = 1.0 - rot_by_base[0][3]

        missing_gmsc = sum((1.0 - x[3]) * x[0] for x in rot_by_base)
        missing_pct = (missing_gmsc / total_base_gmsc) if total_base_gmsc > 0 else 0.0
        missing_pct = float(np.clip(missing_pct, 0.0, 1.0))

        # Top 8 disponiveis (ponderado por p_play)
        rot_by_avail = sorted(rot_entries, key=lambda x: x[4], reverse=True)
        avail_gmsc_top8 = sum(x[4] for x in rot_by_avail[:8])

        # Forma curta (EWMA 5) dos Top 3 disponiveis
        top3_avail = [x for x in rot_by_avail[:3] if x[3] > 0.0]
        if top3_avail:
            w_top3 = [x[3] * max(x[0], 1.0) for x in top3_avail]
            avail_top3_form = float(
                sum(w * x[1] for w, x in zip(w_top3, top3_avail)) / sum(w_top3)
            )
        else:
            avail_top3_form = np.nan

        # Impacto esperado contra esse adversario dos Top 5 disponiveis
        avail_vs_opp = sum(x[3] * x[2] for x in rot_by_avail[:5])

        return (
            float(avail_gmsc_top8),
            float(missing_gmsc),
            float(missing_pct),
            float(top1_missing),
            float(avail_top3_form),
            float(avail_vs_opp),
        )

    records: list[dict[str, float | str]] = []

    for row in ordered_games.itertuples(index=False):
        season = str(row.season)
        # Ao virar a temporada, limpa rotacoes antigas (trocas de elenco) e suaviza GmSc
        if last_season is not None and season != last_season:
            team_recent_rosters.clear()
            for pid in list(player_ewm15.keys()):
                player_ewm15[pid] = 0.75 * player_ewm15[pid] + 0.25 * _LEAGUE_AVG_GMSC
                player_ewm5[pid] = player_ewm15[pid]
        last_season = season

        gid = str(row.game_id)
        h_id = int(row.home_team_id)
        a_id = int(row.away_team_id)
        h_abbr = str(row.home_team_abbr)
        a_abbr = str(row.away_team_abbr)
        is_comp = bool(row.is_completed)

        # Passo A: calcula features ESTRITAMENTE PRE-JOGO
        h_avail8, h_miss, h_miss_pct, h_top1, h_form3, h_vs_opp = _summarize_team_pregame(
            h_id, h_abbr, a_id, gid, is_comp
        )
        a_avail8, a_miss, a_miss_pct, a_top1, a_form3, a_vs_opp = _summarize_team_pregame(
            a_id, a_abbr, h_id, gid, is_comp
        )

        records.append(
            {
                "game_id": gid,
                "home_avail_gmsc_top8": h_avail8,
                "away_avail_gmsc_top8": a_avail8,
                "diff_avail_gmsc_top8": h_avail8 - a_avail8,
                "home_missing_gmsc": h_miss,
                "away_missing_gmsc": a_miss,
                "diff_missing_gmsc": h_miss - a_miss,
                "home_missing_impact_pct": h_miss_pct,
                "away_missing_impact_pct": a_miss_pct,
                "diff_missing_impact_pct": h_miss_pct - a_miss_pct,
                "home_top1_missing": h_top1,
                "away_top1_missing": a_top1,
                "diff_top1_missing": h_top1 - a_top1,
                "home_avail_top3_form_ewm5": h_form3,
                "away_avail_top3_form_ewm5": a_form3,
                "diff_avail_top3_form_ewm5": h_form3 - a_form3,
                "home_avail_vs_opp_gmsc": h_vs_opp,
                "away_avail_vs_opp_gmsc": a_vs_opp,
                "diff_avail_vs_opp_gmsc": h_vs_opp - a_vs_opp,
            }
        )

        # Passo B: atualiza historico SOMENTE para jogos concluidos
        if is_comp:
            for tid, opp_id in ((h_id, a_id), (a_id, h_id)):
                logs = game_team_logs.get((gid, tid), [])
                if not logs:
                    continue
                team_recent_rosters[tid].append({pid for pid, _, _, _ in logs})
                for pid, pnorm, mins, gmsc in logs:
                    player_norm_name[pid] = pnorm
                    if pid not in player_ewm15:
                        player_ewm15[pid] = gmsc
                        player_ewm5[pid] = gmsc
                        player_min15[pid] = mins
                    else:
                        player_ewm15[pid] = (
                            _ALPHA_15 * gmsc + (1.0 - _ALPHA_15) * player_ewm15[pid]
                        )
                        player_ewm5[pid] = (
                            _ALPHA_5 * gmsc + (1.0 - _ALPHA_5) * player_ewm5[pid]
                        )
                        player_min15[pid] = (
                            _ALPHA_15 * mins + (1.0 - _ALPHA_15) * player_min15[pid]
                        )
                    player_vs_opp_sum[(pid, opp_id)] += gmsc
                    player_vs_opp_cnt[(pid, opp_id)] += 1

    return pd.DataFrame(records)
