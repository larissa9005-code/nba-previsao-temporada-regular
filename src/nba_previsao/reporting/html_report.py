"""Gerador de relatorios HTML autonomos (previsoes diarias e avaliacao de modelos).

Os arquivos `.html` gerados sao 100% autocontidos (CSS embutido, sem servidor e
sem dependencias externas) e abrem diretamente no Chrome/Edge com dois cliques.
"""

from __future__ import annotations

import html
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
from nba_api.stats.static import teams as nba_teams

from nba_previsao.config import Settings, settings
from nba_previsao.reporting.predict import RoundPredictions

_TEAM_FULL_NAMES: dict[str, str] = {
    str(t["abbreviation"]): str(t["full_name"]) for t in nba_teams.get_teams()
}


def _esc(text: Any) -> str:
    return html.escape(str(text))


def _team_full(abbr: str) -> str:
    return _TEAM_FULL_NAMES.get(abbr, abbr)


def _confidence_badge(level: str) -> str:
    cls = {
        "Alta": "badge-high",
        "Moderada": "badge-mod",
        "Baixa": "badge-low",
    }.get(level, "badge-low")
    return f'<span class="badge {cls}">{_esc(level)}</span>'


def _consensus_badge(label: str) -> str:
    cls = "badge-unanimous" if label.startswith("Unânime") else "badge-majority"
    return f'<span class="badge {cls}">{_esc(label)}</span>'


def _injury_pills(injuries: list[str]) -> str:
    if not injuries:
        return '<span class="inj-pill inj-clean">Elenco completo</span>'
    pills: list[str] = []
    for item in injuries:
        low = item.lower()
        if "(out)" in low or "suspension" in low:
            cls = "inj-out"
        elif "(doubtful)" in low:
            cls = "inj-doubt"
        else:
            cls = "inj-dtd"
        pills.append(f'<span class="inj-pill {cls}">{_esc(item)}</span>')
    return " ".join(pills)


_SHARED_CSS = """
:root {
  --bg: #f4f6fb;
  --surface: #ffffff;
  --surface-alt: #f8fafc;
  --text: #0f172a;
  --muted: #475569;
  --border: #e2e8f0;
  --home: #1d4ed8;
  --away: #ea580c;
  --green: #059669;
  --green-bg: #d1fae5;
  --amber: #b45309;
  --amber-bg: #fef3c7;
  --red: #b91c1c;
  --red-bg: #fee2e2;
  --slate-bg: #e2e8f0;
  --indigo: #4338ca;
  --indigo-bg: #e0e7ff;
}
* { box-sizing: border-box; }
body {
  margin: 0;
  padding: 28px 18px 56px;
  font-family: "Segoe UI", -apple-system, BlinkMacSystemFont, Roboto, Helvetica, Arial, sans-serif;
  background: var(--bg);
  color: var(--text);
  line-height: 1.55;
}
.container {
  max-width: 1180px;
  margin: 0 auto;
}
.hero {
  background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 65%, #1d4ed8 100%);
  color: #ffffff;
  border-radius: 16px;
  padding: 26px 30px;
  margin-bottom: 24px;
  box-shadow: 0 10px 28px rgba(15, 23, 42, 0.14);
}
.hero h1 {
  margin: 0 0 8px;
  font-size: 1.75rem;
  letter-spacing: -0.02em;
}
.hero-sub {
  margin: 0;
  color: #cbd5e1;
  font-size: 0.95rem;
}
.kpi-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(175px, 1fr));
  gap: 14px;
  margin: 20px 0 26px;
}
.kpi-card {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 12px;
  padding: 14px 18px;
  box-shadow: 0 2px 6px rgba(15, 23, 42, 0.04);
}
.kpi-label {
  font-size: 0.78rem;
  text-transform: uppercase;
  letter-spacing: 0.05em;
  color: var(--muted);
  font-weight: 600;
}
.kpi-value {
  font-size: 1.45rem;
  font-weight: 700;
  margin-top: 4px;
  color: var(--text);
}
.kpi-note {
  font-size: 0.78rem;
  color: var(--muted);
  margin-top: 2px;
}
.section {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 14px;
  padding: 22px 24px;
  margin-bottom: 22px;
  box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
}
.section h2 {
  margin: 0 0 14px;
  font-size: 1.2rem;
  color: var(--text);
  border-bottom: 2px solid var(--bg);
  padding-bottom: 8px;
}
.section h3 {
  margin: 18px 0 10px;
  font-size: 1.02rem;
  color: #1e293b;
}
.table-wrap {
  overflow-x: auto;
  border-radius: 10px;
  border: 1px solid var(--border);
}
table {
  width: 100%;
  border-collapse: collapse;
  font-size: 0.9rem;
  background: var(--surface);
}
thead th {
  background: #f1f5f9;
  color: #334155;
  font-weight: 700;
  text-align: left;
  padding: 11px 14px;
  border-bottom: 2px solid var(--border);
  white-space: nowrap;
}
tbody td {
  padding: 11px 14px;
  border-bottom: 1px solid #eef2f7;
  vertical-align: middle;
}
tbody tr:last-child td { border-bottom: none; }
tbody tr:hover { background: #f8fafc; }
.num { text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }
.ctr { text-align: center; }
.row-champion { background: #eff6ff !important; font-weight: 600; }
.row-champion td:first-child { border-left: 4px solid var(--home); }
.badge {
  display: inline-block;
  padding: 3px 10px;
  border-radius: 999px;
  font-size: 0.78rem;
  font-weight: 700;
  white-space: nowrap;
}
.badge-high { background: var(--green-bg); color: var(--green); }
.badge-mod { background: var(--amber-bg); color: var(--amber); }
.badge-low { background: var(--slate-bg); color: #334155; }
.badge-unanimous { background: var(--indigo-bg); color: var(--indigo); }
.badge-majority { background: #f1f5f9; color: #475569; }
.badge-v2 { background: #dbeafe; color: #1e40af; }
.badge-v22 { background: #ede9fe; color: #5b21b6; }
.badge-v1 { background: #f1f5f9; color: #475569; }
.prob-bar-wrap {
  display: flex;
  height: 12px;
  border-radius: 999px;
  overflow: hidden;
  background: #e2e8f0;
  min-width: 140px;
}
.prob-bar-home { background: linear-gradient(90deg, #1d4ed8, #3b82f6); }
.prob-bar-away { background: linear-gradient(90deg, #fb923c, #ea580c); }
.game-card {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 14px;
  padding: 20px 22px;
  margin-bottom: 18px;
  box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
}
.game-header {
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  align-items: center;
  gap: 10px;
  margin-bottom: 12px;
}
.game-title {
  font-size: 1.12rem;
  font-weight: 700;
  margin: 0;
}
.matchup-bar-box {
  background: var(--surface-alt);
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 12px 16px;
  margin-bottom: 14px;
}
.matchup-labels {
  display: flex;
  justify-content: space-between;
  font-weight: 700;
  font-size: 0.95rem;
  margin-bottom: 6px;
}
.home-color { color: var(--home); }
.away-color { color: var(--away); }
.factor-list {
  list-style: none;
  padding: 0;
  margin: 8px 0 14px;
}
.factor-list li {
  padding: 7px 11px;
  margin-bottom: 6px;
  border-radius: 8px;
  background: var(--surface-alt);
  border-left: 4px solid var(--border);
  font-size: 0.89rem;
}
.factor-list li.fav-home { border-left-color: var(--home); }
.factor-list li.fav-away { border-left-color: var(--away); }
.inj-box {
  background: #fffbeb;
  border: 1px solid #fde68a;
  border-radius: 10px;
  padding: 11px 14px;
  margin-bottom: 14px;
  font-size: 0.87rem;
}
.inj-row { margin: 4px 0; }
.inj-pill {
  display: inline-block;
  padding: 2px 8px;
  border-radius: 6px;
  font-size: 0.78rem;
  font-weight: 600;
  margin: 2px 4px 2px 0;
}
.inj-out { background: var(--red-bg); color: var(--red); }
.inj-doubt { background: #ffedd5; color: #9a3412; }
.inj-dtd { background: var(--amber-bg); color: var(--amber); }
.inj-clean { background: var(--green-bg); color: var(--green); }
.family-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
  gap: 12px;
  margin: 12px 0;
}
.family-card {
  background: var(--surface-alt);
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 13px 15px;
  font-size: 0.88rem;
}
.family-card strong { color: #0f172a; display: block; margin-bottom: 4px; }
.formula-box {
  background: #0f172a;
  color: #f8fafc;
  padding: 14px 18px;
  border-radius: 10px;
  font-family: Consolas, "Courier New", monospace;
  font-size: 0.92rem;
  margin: 12px 0;
  overflow-x: auto;
}
.mini-bar-track {
  width: 110px;
  height: 9px;
  background: #e2e8f0;
  border-radius: 999px;
  overflow: hidden;
  display: inline-block;
  vertical-align: middle;
}
.mini-bar-fill { height: 100%; border-radius: 999px; }
.corr-hi { background: #fee2e2; color: #991b1b; font-weight: 700; }
.corr-lo { background: #d1fae5; color: #065f46; font-weight: 700; }
.guide-box {
  background: #f8fafc;
  border: 1px solid var(--border);
  border-radius: 12px;
  padding: 16px 20px;
  font-size: 0.88rem;
  color: var(--muted);
}
.guide-box ul { margin: 8px 0 0; padding-left: 18px; }
.guide-box li { margin-bottom: 5px; }
.legend-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(260px, 1fr));
  gap: 12px;
  margin: 12px 0 18px;
}
.legend-card {
  background: var(--surface-alt);
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 12px 14px;
  font-size: 0.86rem;
  color: #334155;
}
.legend-card strong {
  display: block;
  color: var(--text);
  margin-bottom: 4px;
  font-size: 0.9rem;
}
.legend-jump {
  display: inline-block;
  margin-top: 8px;
  font-size: 0.84rem;
  color: #dbeafe;
  text-decoration: none;
  border: 1px solid rgba(255, 255, 255, 0.35);
  padding: 4px 11px;
  border-radius: 999px;
}
.legend-jump:hover {
  background: rgba(255, 255, 255, 0.14);
}
html { scroll-behavior: smooth; }
"""


def _wrap_html(title: str, body_html: str) -> str:
    return (
        "<!DOCTYPE html>\n"
        '<html lang="pt-BR">\n'
        "<head>\n"
        '  <meta charset="UTF-8" />\n'
        '  <meta name="viewport" content="width=device-width, initial-scale=1.0" />\n'
        f"  <title>{_esc(title)}</title>\n"
        f"  <style>{_SHARED_CSS}</style>\n"
        "</head>\n"
        "<body>\n"
        f'  <div class="container">{body_html}</div>\n'
        "</body>\n"
        "</html>\n"
    )


def render_round_html(round_preds: RoundPredictions) -> str:
    """Renderiza o relatorio diario completo de previsoes em HTML autonomo."""
    date_br = round_preds.target_date.strftime("%d/%m/%Y")
    meta = round_preds.metadata
    bt = meta.backtest_metrics
    acc_pct = bt.get("accuracy", 0.0) * 100
    ll_val = bt.get("log_loss", 0.0)
    ece_val = bt.get("ece", 0.0)
    generated_at = datetime.now().strftime("%d/%m/%Y %H:%M")

    n_hold_meta = int(round(meta.backtest_metrics.get("n_games", 0)))
    n_hold_note = (
        f"{n_hold_meta:,} jogos fora da amostra".replace(",", ".")
        if n_hold_meta > 0
        else "Holdout temporal fora da amostra"
    )

    parts: list[str] = [
        '<div class="hero">',
        f"  <h1>🏀 Previsões NBA — Rodada de {_esc(date_br)}</h1>",
        f'  <p class="hero-sub">Gerado em {_esc(generated_at)} &bull; Modelo ativo: '
        f"<strong>{_esc(meta.model_name)} ({_esc(meta.model_version)})</strong> &bull; "
        f"Base treinada até {_esc(meta.last_training_game_date.strftime('%d/%m/%Y'))}</p>",
        '  <a class="legend-jump" href="#legenda">📖 Dúvida em algum termo ou sigla? Ir para a Legenda</a>',
        "</div>",
        '<div class="kpi-grid">',
        f'  <div class="kpi-card"><div class="kpi-label">Jogos na Rodada</div><div class="kpi-value">{len(round_preds.items)}</div><div class="kpi-note">Temporada Regular</div></div>',
        f'  <div class="kpi-card"><div class="kpi-label">Acurácia (Holdout)</div><div class="kpi-value">{acc_pct:.2f}%</div><div class="kpi-note">{_esc(n_hold_note)}</div></div>',
        f'  <div class="kpi-card"><div class="kpi-label">Log-Loss (Holdout)</div><div class="kpi-value">{ll_val:.4f}</div><div class="kpi-note">Quanto menor, melhor</div></div>',
        f'  <div class="kpi-card"><div class="kpi-label">Calibração (ECE)</div><div class="kpi-value">{ece_val:.4f}</div><div class="kpi-note">Erro médio de probabilidade</div></div>',
        "</div>",
    ]

    if not round_preds.items:
        parts.append(
            f'<div class="section"><p>Nenhum jogo de Temporada Regular encontrado para <strong>{_esc(date_br)}</strong>.</p></div>'
        )
        return _wrap_html(f"Previsões NBA — {date_br}", "\n".join(parts))

    # 1. Tabela Resumo da Rodada
    table_rows: list[str] = []
    for item in round_preds.items:
        p = item.prediction
        ph = p.prob_home_calibrated * 100
        pa = p.prob_away_calibrated * 100
        fav_abbr = item.home_team_abbr if p.predicted_winner == "Casa" else item.away_team_abbr
        fav_cls = "home-color" if p.predicted_winner == "Casa" else "away-color"
        top_factor = p.top_factors[0].display_label if p.top_factors else "—"
        table_rows.append(
            "<tr>"
            f"<td><strong>{_esc(_team_full(item.home_team_abbr))}</strong> <span style='color:#64748b'>({_esc(item.home_team_abbr)})</span></td>"
            f"<td><strong>{_esc(_team_full(item.away_team_abbr))}</strong> <span style='color:#64748b'>({_esc(item.away_team_abbr)})</span></td>"
            f'<td class="ctr"><strong class="{fav_cls}">{_esc(fav_abbr)}</strong><br><span style="font-size:0.75rem;color:#64748b">{_esc(p.predicted_winner)}</span></td>'
            f'<td class="num"><strong class="home-color">{ph:.1f}%</strong></td>'
            f'<td><div class="prob-bar-wrap"><div class="prob-bar-home" style="width:{ph:.1f}%"></div><div class="prob-bar-away" style="width:{pa:.1f}%"></div></div></td>'
            f'<td class="num"><strong class="away-color">{pa:.1f}%</strong></td>'
            f'<td class="ctr">{_confidence_badge(p.confidence_level)}</td>'
            f"<td>{_consensus_badge(item.consensus_label)}</td>"
            f"<td>{_esc(top_factor)}</td>"
            "</tr>"
        )

    parts.extend(
        [
            '<div class="section">',
            "  <h2>1. Resumo da Rodada (ordenado por nível de confiança)</h2>",
            '  <div class="table-wrap">',
            "    <table>",
            "      <thead><tr>"
            "<th>Mandante (Casa)</th><th>Visitante</th><th class='ctr'>Favorito</th>"
            "<th class='num'>Casa</th><th class='ctr'>Distribuição</th><th class='num'>Vis.</th>"
            "<th class='ctr'>Confiança</th><th>Consenso</th><th>Principal Fator</th>"
            "</tr></thead>",
            f"      <tbody>{''.join(table_rows)}</tbody>",
            "    </table>",
            "  </div>",
            "</div>",
        ]
    )

    # 2. Cards Detalhados por Jogo
    parts.append('<div class="section"><h2>2. Análise Detalhada por Jogo</h2>')
    for idx, item in enumerate(round_preds.items, start=1):
        p = item.prediction
        ph = p.prob_home_calibrated * 100
        pa = p.prob_away_calibrated * 100
        h_full = _team_full(item.home_team_abbr)
        a_full = _team_full(item.away_team_abbr)

        factor_items: list[str] = []
        for f in p.top_factors:
            fav_home = f.impact_on_home_win >= 0
            f_cls = "fav-home" if fav_home else "fav-away"
            arrow = "⬆️" if fav_home else "⬇️"
            side_txt = (
                f"favorece Casa ({item.home_team_abbr})"
                if fav_home
                else f"favorece Visitante ({item.away_team_abbr})"
            )
            factor_items.append(
                f'<li class="{f_cls}">{arrow} <strong>{_esc(f.display_label)}</strong> '
                f'<span style="color:#64748b">({_esc(side_txt)})</span>: {_esc(f.value_summary)}</li>'
            )

        inj_html = ""
        if meta.model_version == "v2":
            inj_html = (
                '<div class="inj-box">'
                "<strong>🏥 Situação do Elenco / Injury Report (ESPN):</strong>"
                f'<div class="inj-row"><strong>{_esc(item.home_team_abbr)} (Casa):</strong> {_injury_pills(item.home_injuries)}</div>'
                f'<div class="inj-row"><strong>{_esc(item.away_team_abbr)} (Visitante):</strong> {_injury_pills(item.away_injuries)}</div>'
                "</div>"
            )

        vote_headers = "".join(f"<th class='ctr'>{_esc(k)}</th>" for k in item.component_probs_home)
        vote_vals = "".join(
            f"<td class='ctr'><strong>{prob * 100:.1f}%</strong></td>"
            for prob in item.component_probs_home.values()
        )

        parts.extend(
            [
                '<div class="game-card">',
                '  <div class="game-header">',
                f'    <h3 class="game-title">{idx}. {_esc(h_full)} ({_esc(item.home_team_abbr)}) × {_esc(a_full)} ({_esc(item.away_team_abbr)})</h3>',
                f"    <div>{_confidence_badge(p.confidence_level)} {_consensus_badge(item.consensus_label)}</div>",
                "  </div>",
                '  <div class="matchup-bar-box">',
                '    <div class="matchup-labels">',
                f'      <span class="home-color">Casa — {_esc(item.home_team_abbr)}: {ph:.1f}%</span>',
                f'      <span class="away-color">{pa:.1f}% : {_esc(item.away_team_abbr)} — Visitante</span>',
                "    </div>",
                f'    <div class="prob-bar-wrap" style="height:16px"><div class="prob-bar-home" style="width:{ph:.1f}%"></div><div class="prob-bar-away" style="width:{pa:.1f}%"></div></div>',
                "  </div>",
                f'  <div style="font-weight:700;font-size:0.9rem;margin-bottom:4px">Por que o modelo chegou nessa probabilidade (Top fatores):</div>',
                f'  <ul class="factor-list">{"".join(factor_items)}</ul>',
                inj_html,
                '  <div class="table-wrap">',
                "    <table>",
                f"      <thead><tr><th>Voto por Família (Prob. Casa)</th>{vote_headers}</tr></thead>",
                f"      <tbody><tr><td style='color:#64748b'>Probabilidade individual</td>{vote_vals}</tr></tbody>",
                "    </table>",
                "  </div>",
                "</div>",
            ]
        )
    parts.append("</div>")

    # 3. Guia didatico e Legenda completa dos fatores, siglas e Injury Report
    parts.extend(
        [
            '<div class="section" id="legenda">',
            "  <h2>3. 📖 Legenda dos Fatores, Siglas e Injury Report</h2>",
            "  <p style='color:var(--muted);font-size:0.88rem;margin-top:0'>"
            "Use este dicionário rápido sempre que quiser lembrar como o modelo chegou à probabilidade de cada partida:</p>",
            '  <div class="guide-box" style="margin-bottom:16px">',
            "    <strong>🧭 Como ler as setas e barras</strong>",
            "    <ul>",
            "      <li><strong>⬆️ Barra azul (favorece Casa):</strong> esse fator empurrou a probabilidade para o time <strong>mandante</strong>.</li>",
            "      <li><strong>⬇️ Barra laranja (favorece Visitante):</strong> esse fator empurrou a probabilidade para o time <strong>visitante</strong>.</li>",
            "      <li><strong>Dica de ouro:</strong> fatores históricos (como <em>Elo</em> e <em>Net Rating</em>) refletem jogos passados; quando um craque se machuca, o bloco de <em>Elenco e Desfalques</em> corrige essa foto no dia do jogo.</li>",
            "    </ul>",
            "  </div>",
            "  <h3>Os 8 Blocos de Fatores do Modelo</h3>",
            '  <div class="legend-grid">',
            '    <div class="legend-card"><strong>🏥 Elenco, Jogadores e Desfalques (v2)</strong>Mede a força dos 8 melhores jogadores disponíveis usando o <strong>Game Score (GmSc)</strong> de John Hollinger (resumo da produção completa por jogo). <em>Impacto ausente (%)</em> mostra quanto da rotação habitual está fora/em dúvida; <em>*(astro #1 fora/dúvida)*</em> avisa que o principal jogador não está 100%.</div>',
            '    <div class="legend-card"><strong>⚖️ Rating Elo (Força Relativa)</strong>Nota dinâmica de força acumulada (média da liga = <code>1500</code>). Sobe ao vencer times fortes e ganha bônus por margem de pontos. A <em>Prob. Elo Casa</em> já soma <strong>+70 pontos de vantagem de mando (HCA)</strong> ao mandante.</div>',
            '    <div class="legend-card"><strong>📈 Eficiência / Net Rating</strong>Saldo de pontos por <strong>100 posses de bola</strong> (ataque menos defesa, eliminando efeito de ritmo). Calculado com média exponencial (<code>EWMA</code>) de <strong>15 jogos</strong> (forma consolidada) e <strong>5 jogos</strong> (fase imediata).</div>',
            '    <div class="legend-card"><strong>🏀 Four Factors (Dean Oliver)</strong>Os 4 pilares do basquete em 15j (em pontos percentuais, Casa − Vis): <strong>eFG%</strong> (aproveitamento ajustado para bolas de 3), <strong>TOV%</strong> (erros/turnovers), <strong>ORB%</strong> (rebotes ofensivos) e <strong>FTr</strong> (idas ao lance livre).</div>',
            '    <div class="legend-card"><strong>😴 Fadiga e Calendário</strong>Dias de descanso desde o último jogo (<code>1d</code> = jogou ontem). <strong>B2B</strong> (<em>back-to-back</em>) = jogos em noites seguidas; <strong>3-em-4 noites</strong> = 3 jogos em 4 dias; <strong>road trip</strong> = sequência de jogos seguidos fora de casa.</div>',
            '    <div class="legend-card"><strong>🏟️ Campanha na Temporada e Mando</strong>Aproveitamento geral (%) na temporada atual somado ao desempenho específico jogando <strong>em casa</strong> (para o mandante) vs. <strong>fora</strong> (para o visitante) nos últimos 10 jogos naquele mando.</div>',
            '    <div class="legend-card"><strong>⚠️ Estabilidade da Sequência (v2.2)</strong>Conta quantas vitórias apertadas (diferença <code>&le; 5</code> pontos) cada time teve nos últimos 5 e 10 jogos. Muitas vitórias no detalhe indicam sorte/<em>clutch luck</em> e acionam <strong>regressão à média</strong> na probabilidade.</div>',
            '    <div class="legend-card"><strong>⚔️ Confronto Direto (H2H)</strong>Histórico recente entre exatamente essas duas equipes (até os últimos 5 encontros): taxa de vitórias do mandante e saldo médio de pontos nos duelos diretos.</div>',
            "  </div>",
            "  <h3>🏥 Como o Injury Report (ESPN) entra na conta</h3>",
            "  <p style='color:var(--muted);font-size:0.87rem;margin:4px 0 10px'>Em vez de adivinhar no chute, o modelo aplica <strong>Valor Esperado</strong> multiplicando a força (Game Score) de cada atleta pela sua probabilidade de entrar em quadra:</p>",
            '  <div style="margin-bottom:16px">'
            '    <span class="inj-pill inj-clean">Elenco completo / Available = 100%</span> '
            '    <span class="inj-pill inj-dtd">Probable = 85% (provável)</span> '
            '    <span class="inj-pill inj-dtd">Day-To-Day / Questionable = 50% (reavaliado até a hora do jogo)</span> '
            '    <span class="inj-pill inj-doubt">Doubtful = 20% (improvável)</span> '
            '    <span class="inj-pill inj-out">Out / Suspended = 0% (vetado)</span>'
            "  </div>",
            '  <div class="guide-box">',
            "    <strong>📘 Níveis de Confiança e Consenso do Ensemble</strong>",
            "    <ul>",
            "      <li><strong>Confiança Alta (&ge; 68%):</strong> favoritismo claro nas variáveis de força, eficiência, fadiga e elenco.</li>",
            "      <li><strong>Confiança Moderada (58% – 67,9%):</strong> vantagem consistente, mas ainda com espaço relevante para surpresa.</li>",
            "      <li><strong>Confiança Baixa (50% – 57,9%):</strong> jogo equilibrado (próximo de moeda); atenção redobrada antes de assumir favoritismo.</li>",
            "      <li><strong>Consenso das Famílias:</strong> mostra quantas das 3 arquiteturas matemáticas distintas (<code>LogReg</code>, <code>RandomForest</code> e <code>SVM_RBF</code>) concordam no mesmo vencedor (<code>Unânime 3/3</code> vs. <code>Maioria 2/3</code>).</li>",
            "      <li><strong>Atualização antes da rodada:</strong> jogadores listados como <code>Day-To-Day</code> ou <code>Questionable</code> costumam ser confirmados perto do início da partida — rodar <code>nba-previsao atualizar</code> + <code>nba-previsao prever --abrir</code> atualiza tudo automaticamente!</li>",
            "    </ul>",
            "  </div>",
            "</div>",
        ]
    )

    return _wrap_html(f"Previsões NBA — {date_br}", "\n".join(parts))


def save_round_html(round_preds: RoundPredictions, cfg: Settings = settings) -> Path:
    """Salva `relatorios/previsoes_YYYY-MM-DD.html` e retorna o caminho."""
    cfg.ensure_directories()
    out_path = cfg.reports_dir / f"previsoes_{round_preds.target_date.isoformat()}.html"
    out_path.write_text(render_round_html(round_preds), encoding="utf-8")
    return out_path


def save_evaluation_html(
    report_path: Path,
    rows: list[Any],
    champion_name: str,
    ensemble_weights: dict[str, float],
    regime_df: pd.DataFrame,
    corr_df: pd.DataFrame,
    calibration_df: pd.DataFrame,
    feature_importance_df: pd.DataFrame,
    n_completed_games: int,
    last_game_date: str,
    version: str = "v2",
) -> Path:
    """Gera o relatorio didatico completo de avaliacao e tuning em HTML autonomo."""
    generated_at = datetime.now().strftime("%d/%m/%Y %H:%M")
    champ = next(r for r in rows if r.name == champion_name)
    p2_ref = min(
        [r for r in rows if r.name.startswith("Baseline_P2_")],
        key=lambda r: r.holdout_metrics.log_loss,
    )
    v1_ref = next((r for r in rows if r.name == "Baseline_v1_Ensemble3Fam"), None)

    hm = champ.holdout_metrics
    gm = champ.global_metrics
    ll_gain_p2 = hm.log_loss - p2_ref.holdout_metrics.log_loss
    acc_gain_p2 = (hm.accuracy - p2_ref.holdout_metrics.accuracy) * 100

    kpi_extra = ""
    if v1_ref is not None:
        ll_gain_v1 = hm.log_loss - v1_ref.holdout_metrics.log_loss
        kpi_extra = (
            f'<div class="kpi-card"><div class="kpi-label">Ganho v1 → v2 (Log-Loss)</div>'
            f'<div class="kpi-value" style="color:var(--green)">{ll_gain_v1:+.4f}</div>'
            f'<div class="kpi-note">v1: {v1_ref.holdout_metrics.log_loss:.4f} → v2: {hm.log_loss:.4f}</div></div>'
        )

    n_global_fmt = f"{gm.n_games:,}".replace(",", ".")
    n_holdout_fmt = f"{hm.n_games:,}".replace(",", ".")

    parts: list[str] = [
        '<div class="hero">',
        f"  <h1>📊 Relatório de Avaliação, Tuning e Ensemble — NBA Previsão ({_esc(version)})</h1>",
        f'  <p class="hero-sub">Gerado em {_esc(generated_at)} &bull; Base: <strong>{n_completed_games} jogos regulares</strong> até {_esc(last_game_date)} &bull; Modelo Ativo: <strong>{_esc(champion_name)}</strong></p>',
        "</div>",
        '<div class="kpi-grid">',
        f'  <div class="kpi-card"><div class="kpi-label">Acurácia Holdout</div><div class="kpi-value">{hm.accuracy * 100:.2f}%</div><div class="kpi-note">{acc_gain_p2:+.2f} pp vs. Projeto 2</div></div>',
        f'  <div class="kpi-card"><div class="kpi-label">Log-Loss Holdout</div><div class="kpi-value">{hm.log_loss:.4f}</div><div class="kpi-note">{ll_gain_p2:+.4f} vs. Projeto 2</div></div>',
        f'  <div class="kpi-card"><div class="kpi-label">ROC-AUC Holdout</div><div class="kpi-value">{hm.roc_auc:.4f}</div><div class="kpi-note">Brier: {hm.brier_score:.4f} | ECE: {hm.ece:.4f}</div></div>',
        f'  <div class="kpi-card"><div class="kpi-label">4 Temporadas ({n_global_fmt}j)</div><div class="kpi-value">{gm.accuracy * 100:.2f}%</div><div class="kpi-note">Log-Loss Global: {gm.log_loss:.4f}</div></div>',
        kpi_extra,
        "</div>",
    ]

    # Secao 1: Explicacao didatica das 5 familias + Ensemble
    # Formula dinamica do Ensemble com pesos exatos + nota de Temperature Scaling
    formula_terms = " + ".join(
        f"{w:.2f} × P({name.replace('_Tunado', '')})".replace(".", ",")
        for name, w in ensemble_weights.items()
    )
    temp_note = ""
    if "Temp" in champion_name:
        t_val = champ.best_params.get("temperature")
        t_txt = f" (T ≈ {t_val:.2f})".replace(".", ",") if t_val else ""
        temp_note = (
            f"<p style='color:var(--muted);font-size:0.9rem'><strong>Calibração por Temperatura (Temperature Scaling{t_txt}):</strong> "
            "aplica <code>P_cal = sigmoid(logit(P_ensemble) / T)</code> com 1 único parâmetro ajustado no passado. "
            "Isso corrige a subconfiança nas pontas (<code>&lt; 30%</code> e <code>&ge; 80%</code>) causada pela regularização forte, "
            "<strong>sem mover o corte de 50%</strong> (preservando 100% dos acertos do Ensemble!).</p>"
        )

    parts.extend(
        [
            '<div class="section">',
            "  <h2>1. Como funciona cada família de modelo e por que elas se complementam</h2>",
            '  <div class="family-grid">',
            '    <div class="family-card"><strong>1. Regressão Logística (Linear / Probabilística)</strong>Soma cada variável padronizada por um peso e aplica a função sigmoide para gerar probabilidades suaves. <em>Ponto forte:</em> calibração natural excelente e líder de estabilidade em 4 temporadas.</div>',
            '    <div class="family-card"><strong>2. SVM com Kernel RBF (Margem / Kernel)</strong>Busca a fronteira de maior margem separando vitórias da Casa e do Visitante em espaço curvo. <em>Ponto forte:</em> menor correlação com árvores e líder de acurácia na v2 (especialmente em visitantes favoritos).</div>',
            '    <div class="family-card"><strong>3. Random Forest (Bagging de Árvores)</strong>Treina centenas de árvores independentes e tira a média dos votos. <em>Ponto forte:</em> altíssimo poder discriminativo (AUC) e melhor calibração isolada na v2.</div>',
            '    <div class="family-card"><strong>4. XGBoost &amp; LightGBM (Gradient Boosting)</strong>Árvores em sequência corrigindo erros residuais. <em>Observação:</em> correlação de ~0,99 entre si e ~0,98 com RF — mantê-los juntos com RF dava peso excessivo para árvores repetidas.</div>',
            '    <div class="family-card"><strong>5. MLP (Rede Neural Tabular)</strong>Camadas de neurônios com regularização L2 (<code>alpha=5.0</code>). Em dados tabulares esportivos de ~6 mil jogos, comporta-se muito próximo da Regressão Logística.</div>',
            "  </div>",
            "  <h3>Como funciona o Ensemble 3 Famílias Puras (sem clones correlacionados)</h3>",
            "  <p>Removemos os modelos redundantes altamente correlacionados e combinamos as <strong>3 famílias verdadeiramente distintas</strong> via média ponderada de probabilidades (<em>Soft Voting</em>):</p>",
            f'  <div class="formula-box">P_ensemble(Casa) = {_esc(formula_terms)}</div>',
            temp_note,
            "</div>",
        ]
    )

    # Secao 2: Comparativo Completo de Modelos
    sorted_rows = sorted(rows, key=lambda r: r.holdout_metrics.log_loss)
    bench_trs: list[str] = []
    for r in sorted_rows:
        r_hm = r.holdout_metrics
        r_gm = r.global_metrics
        is_champ = r.name == champion_name
        tr_cls = ' class="row-champion"' if is_champ else ""
        crown = " 🏆" if is_champ else ""
        bench_trs.append(
            f"<tr{tr_cls}>"
            f"<td>{_esc(r.name)}{crown}</td>"
            f"<td>{_esc(r.family)}</td>"
            f"<td>{_esc(r.stage)}</td>"
            f"<td class='num'>{r_hm.accuracy * 100:.2f}%</td>"
            f"<td class='num'><strong>{r_hm.log_loss:.4f}</strong></td>"
            f"<td class='num'>{r_hm.brier_score:.4f}</td>"
            f"<td class='num'>{r_hm.roc_auc:.4f}</td>"
            f"<td class='num'>{r_hm.ece:.4f}</td>"
            f"<td class='num'>{r_gm.accuracy * 100:.2f}%</td>"
            f"<td class='num'>{r_gm.log_loss:.4f}</td>"
            "</tr>"
        )

    parts.extend(
        [
            '<div class="section">',
            "  <h2>2. Comparativo Completo: Baselines × 5 Famílias (Default vs. Tunado) × Ensemble</h2>",
            f"  <p style='color:var(--muted);font-size:0.88rem'>Ordenado pelo <strong>Log-Loss no Holdout Temporal Intocado (2025-26 + 2026-27 = {n_holdout_fmt} jogos)</strong>, que o tuning nunca viu.</p>",
            '  <div class="table-wrap">',
            "    <table>",
            "      <thead><tr>"
            "<th>Modelo</th><th>Família</th><th>Fase</th>"
            "<th class='num'>Acurácia (Holdout)</th><th class='num'>Log-Loss (Holdout)</th>"
            "<th class='num'>Brier</th><th class='num'>ROC-AUC</th><th class='num'>ECE</th>"
            "<th class='num'>Acurácia (4 Temp.)</th><th class='num'>Log-Loss (4 Temp.)</th>"
            "</tr></thead>",
            f"      <tbody>{''.join(bench_trs)}</tbody>",
            "    </table>",
            "  </div>",
            "</div>",
        ]
    )

    # Secao 3: Pontos fortes por regime + Matriz de Correlacao
    reg_headers = "".join(f"<th>{_esc(c)}</th>" for c in regime_df.columns)
    reg_trs = "".join(
        "<tr>" + "".join(f"<td>{_esc(v)}</td>" for v in row) + "</tr>"
        for row in regime_df.itertuples(index=False)
    )

    corr_headers = "".join(f"<th class='ctr'>{_esc(c)}</th>" for c in corr_df.columns)
    corr_trs_list: list[str] = []
    for row in corr_df.itertuples(index=False):
        cells = [f"<td><strong>{_esc(row[0])}</strong></td>"]
        for val in row[1:]:
            fv = float(val)
            if 0.98 <= fv < 1.0:
                cls = " class='ctr corr-hi'"
            elif fv < 0.955:
                cls = " class='ctr corr-lo'"
            else:
                cls = " class='ctr'"
            cells.append(f"<td{cls}>{fv:.3f}</td>")
        corr_trs_list.append("<tr>" + "".join(cells) + "</tr>")

    parts.extend(
        [
            '<div class="section">',
            "  <h2>3. Pontos Fortes por Regime e Matriz de Correlação (Holdout)</h2>",
            "  <h3>Desempenho em Visitante Favorito vs. Casa Favorita</h3>",
            f'  <div class="table-wrap"><table><thead><tr>{reg_headers}</tr></thead><tbody>{reg_trs}</tbody></table></div>',
            "  <h3>Correlação entre as previsões das famílias</h3>",
            "  <p style='color:var(--muted);font-size:0.86rem'><span class='inj-pill inj-out'>Vermelho (&ge; 0,98)</span> indica modelos quase redundantes; <span class='inj-pill inj-clean'>Verde (&lt; 0,955)</span> indica opiniões mais complementares.</p>",
            f'  <div class="table-wrap"><table><thead><tr>{corr_headers}</tr></thead><tbody>{"".join(corr_trs_list)}</tbody></table></div>',
            "</div>",
        ]
    )

    # Secao 4: Curva de Calibracao com barras visuais
    cal_trs: list[str] = []
    for r in calibration_df.itertuples(index=False):
        faixa, jogos, prev_s, real_s, diff_s = r
        prev_v = float(str(prev_s).replace("%", ""))
        real_v = float(str(real_s).replace("%", ""))
        cal_trs.append(
            "<tr>"
            f"<td><strong>{_esc(faixa)}</strong></td>"
            f"<td class='num'>{int(jogos)}</td>"
            f"<td class='num'>{_esc(prev_s)}</td>"
            f"<td class='num'><strong>{_esc(real_s)}</strong></td>"
            f"<td class='num'>{_esc(diff_s)}</td>"
            f"<td>"
            f'<div style="font-size:0.75rem;color:#475569">Previsto <div class="mini-bar-track"><div class="mini-bar-fill" style="width:{prev_v:.1f}%;background:#94a3b8"></div></div></div>'
            f'<div style="font-size:0.75rem;color:#1d4ed8">Real &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;<div class="mini-bar-track"><div class="mini-bar-fill" style="width:{real_v:.1f}%;background:#1d4ed8"></div></div></div>'
            "</td>"
            "</tr>"
        )

    parts.extend(
        [
            '<div class="section">',
            f"  <h2>4. Curva de Calibração do Modelo Ativo ({_esc(champion_name)} — Holdout)</h2>",
            "  <p style='color:var(--muted);font-size:0.88rem'>Quanto mais próximas as barras de <strong>Previsto</strong> e <strong>Real</strong>, mais confiáveis são as probabilidades do modelo.</p>",
            '  <div class="table-wrap"><table><thead><tr>'
            "<th>Faixa Prob. Casa</th><th class='num'>Jogos</th><th class='num'>Prob. Média Prevista</th>"
            "<th class='num'>Taxa Real Casa</th><th class='num'>Diferença</th><th>Visual (Previsto vs. Real)</th>"
            f"</tr></thead><tbody>{''.join(cal_trs)}</tbody></table></div>",
            "</div>",
        ]
    )

    # Secao 5: Top 15 Variaveis Mais Importantes + Hiperparametros
    max_imp = float(feature_importance_df["Impacto Absoluto"].max()) if not feature_importance_df.empty else 1.0
    imp_trs: list[str] = []
    for r in feature_importance_df.itertuples(index=False):
        var_name = str(r[0])
        has_group = "Grupo" in feature_importance_df.columns
        if has_group:
            group_txt = str(r[1])
            coef_v = float(r[2])
            abs_v = float(r[3])
            dir_txt = str(r[4])
        else:
            group_txt = "Equipe / Calendário (v1)"
            coef_v = float(r[1])
            abs_v = float(r[2])
            dir_txt = str(r[3])

        bar_pct = (abs_v / max_imp) * 100.0 if max_imp > 0 else 0.0
        bar_color = "#1d4ed8" if coef_v >= 0 else "#ea580c"
        if "(v2.2)" in group_txt:
            grp_badge = "badge-v22"
        elif "(v2)" in group_txt:
            grp_badge = "badge-v2"
        else:
            grp_badge = "badge-v1"
        imp_trs.append(
            "<tr>"
            f"<td><code>{_esc(var_name)}</code></td>"
            f'<td><span class="badge {grp_badge}">{_esc(group_txt)}</span></td>'
            f"<td class='num'><strong>{coef_v:+.4f}</strong></td>"
            f"<td><div class='mini-bar-track' style='width:140px'><div class='mini-bar-fill' style='width:{bar_pct:.1f}%;background:{bar_color}'></div></div></td>"
            f"<td>{_esc(dir_txt)}</td>"
            "</tr>"
        )

    hp_items: list[str] = []
    for r in rows:
        if r.stage == "Tunado" and r.best_params:
            clean_p = {k.replace("model__", ""): v for k, v in r.best_params.items()}
            hp_items.append(f"<li><strong>{_esc(r.name)}:</strong> <code>{_esc(clean_p)}</code></li>")

    parts.extend(
        [
            '<div class="section">',
            "  <h2>5. Top 15 Variáveis Mais Importantes (Regressão Logística Padronizada)</h2>",
            '  <div class="table-wrap"><table><thead><tr>'
            "<th>Variável</th><th>Grupo</th><th class='num'>Coeficiente (Z-Score)</th><th>Força Relativa</th><th>Direção</th>"
            f"</tr></thead><tbody>{''.join(imp_trs)}</tbody></table></div>",
            "  <h3>Melhores Hiperparâmetros Encontrados (Tuning Temporal com <code>TimeSeriesSplit</code>)</h3>",
            f"  <ul style='font-size:0.88rem'>{''.join(hp_items)}</ul>",
            "</div>",
        ]
    )

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        _wrap_html(f"Avaliação NBA Previsão ({version})", "\n".join(parts)),
        encoding="utf-8",
    )
    return report_path
