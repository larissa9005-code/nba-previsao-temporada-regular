"""Prova automatizada de ZERO Data Leakage ("Teste de Adulteracao do Futuro").

Como funciona este teste:
1. Criamos uma liga sintetica com 2 temporadas, varios jogos encerrados e 2 futuros.
2. Calculamos a tabela Gold completa (v1 + baseline P2).
3. Escolhemos uma data de corte `D` no meio da segunda temporada e SABOTAMOS
   todos os placares e box scores dos jogos com `game_date >= D` (ex.: 500 x 10,
   invertendo vencedores e estatisticas).
4. Recalculamos a tabela Gold sobre a base sabotada.
5. Provamos que TODAS as features de TODOS os jogos com `game_date <= D`
   permanecem 100% identicas (tolerancia 0.0). Se qualquer coluna mudar,
   significa que ela espiou o futuro!
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from nba_previsao.features.builder import (
    BASELINE_P2_FEATURES,
    CLUTCH_FEATURES_V22,
    FEATURE_COLUMNS_V1,
    build_feature_table_v1,
)
from nba_previsao.features.rolling import compute_rolling_team_features


def _build_synthetic_league() -> pd.DataFrame:
    rng = np.random.default_rng(123)
    teams = [(1, "BOS"), (2, "LAL"), (3, "DEN"), (4, "OKC")]
    rows: list[dict] = []
    game_num = 1

    # Duas temporadas com 18 jogos encerrados cada + 2 jogos futuros no final
    season_starts = [("2025-26", pd.Timestamp("2025-10-20")), ("2026-27", pd.Timestamp("2026-10-20"))]
    for season, start_dt in season_starts:
        for step in range(18):
            h_idx = step % 4
            a_idx = (step + 1 + (step // 4) % 3) % 4
            if h_idx == a_idx:
                a_idx = (a_idx + 1) % 4
            h_id, h_abbr = teams[h_idx]
            a_id, a_abbr = teams[a_idx]

            # Inclui dias consecutivos (back-to-back) e intervalos normais
            gdate = start_dt + pd.Timedelta(days=step * 2 - (step % 3 == 0))
            h_pts = float(rng.integers(98, 130))
            a_pts = float(rng.integers(95, 128))
            if h_pts == a_pts:
                h_pts += 2.0

            rows.append(
                {
                    "game_id": f"002{game_num:07d}",
                    "season": season,
                    "game_date": gdate,
                    "home_team_id": h_id,
                    "home_team_abbr": h_abbr,
                    "away_team_id": a_id,
                    "away_team_abbr": a_abbr,
                    "is_completed": True,
                    "home_pts": h_pts,
                    "away_pts": a_pts,
                    "home_win": 1 if h_pts > a_pts else 0,
                    "home_fgm": 40.0,
                    "home_fga": 86.0,
                    "home_fg3m": 13.0,
                    "home_fg3a": 35.0,
                    "home_ftm": 15.0,
                    "home_fta": 20.0,
                    "home_oreb": 10.0,
                    "home_dreb": 33.0,
                    "home_tov": 12.0,
                    "home_ast": 25.0,
                    "away_fgm": 38.0,
                    "away_fga": 85.0,
                    "away_fg3m": 11.0,
                    "away_fg3a": 33.0,
                    "away_ftm": 14.0,
                    "away_fta": 19.0,
                    "away_oreb": 9.0,
                    "away_dreb": 31.0,
                    "away_tov": 13.0,
                    "away_ast": 22.0,
                }
            )
            game_num += 1

    # 2 jogos futuros na temporada 2026-27
    for offset, (h_pair, a_pair) in enumerate([((1, "BOS"), (2, "LAL")), ((3, "DEN"), (4, "OKC"))]):
        rows.append(
            {
                "game_id": f"002{game_num:07d}",
                "season": "2026-27",
                "game_date": pd.Timestamp("2026-11-30") + pd.Timedelta(days=offset),
                "home_team_id": h_pair[0],
                "home_team_abbr": h_pair[1],
                "away_team_id": a_pair[0],
                "away_team_abbr": a_pair[1],
                "is_completed": False,
                "home_pts": np.nan,
                "away_pts": np.nan,
                "home_win": pd.NA,
                "home_fgm": np.nan,
                "home_fga": np.nan,
                "home_fg3m": np.nan,
                "home_fg3a": np.nan,
                "home_ftm": np.nan,
                "home_fta": np.nan,
                "home_oreb": np.nan,
                "home_dreb": np.nan,
                "home_tov": np.nan,
                "home_ast": np.nan,
                "away_fgm": np.nan,
                "away_fga": np.nan,
                "away_fg3m": np.nan,
                "away_fg3a": np.nan,
                "away_ftm": np.nan,
                "away_fta": np.nan,
                "away_oreb": np.nan,
                "away_dreb": np.nan,
                "away_tov": np.nan,
                "away_ast": np.nan,
            }
        )
        game_num += 1

    df = pd.DataFrame(rows)
    df["home_win"] = df["home_win"].astype("Int8")
    return df


def test_zero_data_leakage_under_future_tampering() -> None:
    clean_silver = _build_synthetic_league()
    gold_clean = build_feature_table_v1(clean_silver)

    # Data de corte no meio da temporada 2026-27
    cutoff_date = pd.Timestamp("2026-11-05")

    # Sabota TODOS os resultados e box scores de jogos com game_date >= cutoff_date
    sabotaged_silver = clean_silver.copy()
    mask_tamper = (sabotaged_silver["game_date"] >= cutoff_date) & (
        sabotaged_silver["is_completed"]
    )
    assert mask_tamper.sum() >= 5

    # Inverte placares para valores extremos
    sabotaged_silver.loc[mask_tamper, "home_pts"] = 500.0
    sabotaged_silver.loc[mask_tamper, "away_pts"] = 10.0
    sabotaged_silver.loc[mask_tamper, "home_win"] = 1
    sabotaged_silver.loc[mask_tamper, "home_fgm"] = 200.0
    sabotaged_silver.loc[mask_tamper, "away_tov"] = 80.0

    gold_sabotaged = build_feature_table_v1(sabotaged_silver)

    # Compara todas as features para todos os jogos com game_date <= cutoff_date
    feature_cols = list(
        dict.fromkeys((*FEATURE_COLUMNS_V1, *CLUTCH_FEATURES_V22, *BASELINE_P2_FEATURES))
    )
    past_clean = gold_clean.loc[gold_clean["game_date"] <= cutoff_date, feature_cols].reset_index(
        drop=True
    )
    past_sabotaged = gold_sabotaged.loc[
        gold_sabotaged["game_date"] <= cutoff_date, feature_cols
    ].reset_index(drop=True)

    pd.testing.assert_frame_equal(past_clean, past_sabotaged, check_exact=True)


def test_future_games_receive_valid_pregame_features() -> None:
    silver = _build_synthetic_league()
    gold = build_feature_table_v1(silver)

    future = gold.loc[~gold["is_completed"]]
    assert len(future) == 2
    assert future["target_home_win"].isna().all()
    # Features essenciais pre-jogo devem estar preenchidas para os jogos futuros!
    for col in (
        "home_elo_pre",
        "away_elo_pre",
        "diff_elo_pre",
        "home_net_rtg_ewm15",
        "home_rest_days",
        "home_close_wins_5",
        "home_close_wins_10",
        "diff_close_wins_5",
    ):
        assert future[col].notna().all(), f"Coluna `{col}` ficou nula em jogo futuro!"


def test_close_wins_exact_rolling_counts_and_season_reset() -> None:
    """Valida contagem exata de vitorias apertadas (<= 5 pts), janela 5 vs 10, reset e futuro."""
    # Sequencia de margens na temporada 2025-26:
    # g0: +3 (close win = 1)
    # g1: +5 (close win = 1 — limite inclusivo <= 5)
    # g2: +6 (NAO e close win)
    # g3: -2 (derrota -> NAO e close win)
    # g4: +1 (close win = 1)
    # g5: +10 (NAO e close win) -> apos g5, g0 sai da janela de 5 mas fica na de 10!
    # g6: futuro (is_completed=False) -> herda estado apos g5
    # g7: futuro (is_completed=False) -> herda o mesmo estado
    # Temporada 2026-27:
    # g8: +2 (primeiro jogo da nova temporada -> pre-jogo deve resetar para 0.0!)
    # g9: +4 (pre-jogo deve enxergar 1.0)
    records = [
        ("2025-26", "00201", "2025-10-20", True, 1.0, 3.0),
        ("2025-26", "00202", "2025-10-22", True, 1.0, 5.0),
        ("2025-26", "00203", "2025-10-24", True, 1.0, 6.0),
        ("2025-26", "00204", "2025-10-26", True, 0.0, -2.0),
        ("2025-26", "00205", "2025-10-28", True, 1.0, 1.0),
        ("2025-26", "00206", "2025-10-30", True, 1.0, 10.0),
        ("2025-26", "00207", "2025-11-01", False, np.nan, np.nan),
        ("2025-26", "00208", "2025-11-03", False, np.nan, np.nan),
        ("2026-27", "00209", "2026-10-20", True, 1.0, 2.0),
        ("2026-27", "00210", "2026-10-22", True, 1.0, 4.0),
    ]
    rows = []
    for season, gid, dt, comp, win, margin in records:
        rows.append(
            {
                "game_id": gid,
                "season": season,
                "game_date": pd.Timestamp(dt),
                "team_id": 1,
                "is_home": True,
                "is_completed": comp,
                "win": win,
                "pts_margin": margin,
                "net_rtg": margin if pd.notna(margin) else np.nan,
                "off_rtg": 110.0 if comp else np.nan,
                "def_rtg": 105.0 if comp else np.nan,
                "pace": 98.0 if comp else np.nan,
                "efg": 0.54 if comp else np.nan,
                "opp_efg": 0.51 if comp else np.nan,
                "tov_pct": 0.12 if comp else np.nan,
                "opp_tov_pct": 0.13 if comp else np.nan,
                "orb_pct": 0.25 if comp else np.nan,
                "opp_orb_pct": 0.23 if comp else np.nan,
                "ftr": 0.24 if comp else np.nan,
                "opp_ftr": 0.22 if comp else np.nan,
            }
        )

    rolling = compute_rolling_team_features(pd.DataFrame(rows))
    cw5 = rolling["close_wins_5"].tolist()
    cw10 = rolling["close_wins_10"].tolist()

    # g0: 0 | g1: 1 | g2: 2 | g3: 2 | g4: 2 | g5: 3 (g0..g4)
    # g6 (fut): 2 (g1..g5, g0 saiu da janela 5) | g7 (fut): 2
    # g8 (nova temp): 0 | g9: 1
    assert cw5 == [0.0, 1.0, 2.0, 2.0, 2.0, 3.0, 2.0, 2.0, 0.0, 1.0]
    # Na janela de 10, g0 continua contando em g6 e g7 (total = 3), mas reseta em g8!
    assert cw10 == [0.0, 1.0, 2.0, 2.0, 2.0, 3.0, 3.0, 3.0, 0.0, 1.0]
