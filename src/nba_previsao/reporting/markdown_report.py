"""Gerador de relatorio diario em Markdown (`relatorios/previsoes_YYYY-MM-DD.md`)."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

from nba_api.stats.static import teams as nba_teams

from nba_previsao.config import Settings, settings
from nba_previsao.reporting.predict import RoundPredictions

# Mapa sigla -> nome completo oficial da franquia (ex.: "HOU" -> "Houston Rockets")
_TEAM_FULL_NAMES: dict[str, str] = {
    str(t["abbreviation"]): str(t["full_name"]) for t in nba_teams.get_teams()
}


def _team_label(abbr: str) -> str:
    full = _TEAM_FULL_NAMES.get(abbr)
    return f"{full} ({abbr})" if full else abbr


def render_round_markdown(round_preds: RoundPredictions) -> str:
    """Renderiza o relatorio diario completo e didatico em formato Markdown."""
    date_br = round_preds.target_date.strftime("%d/%m/%Y")
    meta = round_preds.metadata
    bt = meta.backtest_metrics

    acc_pct = bt.get("accuracy", 0.0) * 100
    ll_val = bt.get("log_loss", 0.0)
    ece_val = bt.get("ece", 0.0)

    lines: list[str] = [
        f"# 🏀 Previsões NBA — Rodada de {date_br}",
        "",
        f"**Gerado em:** {datetime.now().strftime('%d/%m/%Y %H:%M')}  ",
        f"**Modelo ativo:** `{meta.model_name}` (`{meta.model_version}`)  ",
        f"**Base treinada até:** `{meta.last_training_game_date.strftime('%d/%m/%Y')}`  ",
        f"**Desempenho no Holdout Temporal:** Acurácia **{acc_pct:.2f}%** | "
        f"Log-Loss **{ll_val:.4f}** | Erro de Calibração (ECE) **{ece_val:.4f}**",
        "",
        "---",
        "",
    ]

    if not round_preds.items:
        lines.append(f"Nenhum jogo de Temporada Regular encontrado para **{date_br}**.")
        return "\n".join(lines)

    # 1. Tabela Resumo da Rodada
    lines.extend(
        [
            "## 1. Resumo da Rodada (ordenado por nível de confiança)",
            "",
            "| Mandante | Visitante | Favorito | Prob. Casa | Prob. Visitante | Confiança | Consenso das Famílias | Principal Fator |",
            "| :--- | :--- | :---: | :---: | :---: | :---: | :--- | :--- |",
        ]
    )

    for item in round_preds.items:
        p = item.prediction
        fav_abbr = item.home_team_abbr if p.predicted_winner == "Casa" else item.away_team_abbr
        fav_text = f"**{fav_abbr}** ({p.predicted_winner})"
        top_factor = p.top_factors[0].display_label if p.top_factors else "—"
        lines.append(
            f"| {_team_label(item.home_team_abbr)} | {_team_label(item.away_team_abbr)} | "
            f"{fav_text} | **{p.prob_home_calibrated * 100:.1f}%** | "
            f"**{p.prob_away_calibrated * 100:.1f}%** | {p.confidence_level} | "
            f"{item.consensus_label} | {top_factor} |"
        )

    # 2. Detalhamento Jogo a Jogo
    lines.extend(["", "---", "", "## 2. Análise Detalhada por Jogo", ""])

    for idx, item in enumerate(round_preds.items, start=1):
        p = item.prediction
        home_full = _team_label(item.home_team_abbr)
        away_full = _team_label(item.away_team_abbr)
        fav_full = home_full if p.predicted_winner == "Casa" else away_full
        fav_prob = max(p.prob_home_calibrated, p.prob_away_calibrated) * 100

        lines.extend(
            [
                f"### {idx}. {home_full} × {away_full}",
                f"- **Palpite do Ensemble:** **{fav_full}** ({fav_prob:.1f}%) — Confiança **{p.confidence_level}** | Consenso: **{item.consensus_label}**",
                f"- **Probabilidades calibradas:** Casa `{p.prob_home_calibrated * 100:.1f}%` × Visitante `{p.prob_away_calibrated * 100:.1f}%`",
                "",
                "**Por que o modelo chegou nessa probabilidade (Top fatores):**",
            ]
        )

        for f in p.top_factors:
            direction = (
                f"favorável à Casa ({item.home_team_abbr})"
                if f.impact_on_home_win >= 0
                else f"favorável ao Visitante ({item.away_team_abbr})"
            )
            arrow = "⬆️" if f.impact_on_home_win >= 0 else "⬇️"
            lines.append(
                f"- {arrow} **{f.display_label}** *({direction})*: {f.value_summary}"
            )

        # Situacao real do Injury Report (v2)
        if meta.model_version == "v2":
            h_inj = ", ".join(item.home_injuries) if item.home_injuries else "Sem desfalques relevantes listados"
            a_inj = ", ".join(item.away_injuries) if item.away_injuries else "Sem desfalques relevantes listados"
            lines.extend(
                [
                    "",
                    "**Situação do Elenco / Injury Report (ESPN):**",
                    f"- **{item.home_team_abbr} (Casa):** {h_inj}",
                    f"- **{item.away_team_abbr} (Visitante):** {a_inj}",
                ]
            )

        # Voto individual de cada familia no Ensemble
        if item.component_probs_home:
            lines.extend(["", "**Como votou cada família do Ensemble (Prob. Casa):**", ""])
            header = " | ".join(item.component_probs_home.keys())
            sep = " | ".join(":---:" for _ in item.component_probs_home)
            vals = " | ".join(
                f"{prob * 100:.1f}%" for prob in item.component_probs_home.values()
            )
            lines.extend([f"| {header} |", f"| {sep} |", f"| {vals} |", ""])

    # 3. Guia didatico de leitura
    lines.extend(
        [
            "---",
            "",
            "## 3. Guia Rápido de Leitura",
            "- **Confiança Alta (`>= 68%`):** favoritismo claro nas variáveis de força, eficiência e/ou fadiga.",
            "- **Confiança Moderada (`58% – 67,9%`):** vantagem consistente, mas ainda com espaço relevante para surpresa.",
            "- **Confiança Baixa (`50% – 57,9%`):** jogo parelho/equilibrado (próximo de moeda); atenção redobrada antes de concluir qualquer favoritismo.",
            "- **Consenso das Famílias:** mostra quantas das 3 famílias distintas (`LogReg`, `RandomForest` e `SVM_RBF`) apontaram o mesmo vencedor. Jogos **Unânimes** têm menor risco de depender da peculiaridade de um único algoritmo.",
            "- **Nota sobre Lesões (v2):** o modelo considera o impacto histórico dos desfalques e aplica Valor Esperado sobre o *Injury Report* (`Out=0%`, `Doubtful=20%`, `Questionable/Day-To-Day=50%`, `Probable=85%`). Quanto mais perto do horário do jogo você rodar `atualizar` + `prever`, mais exatas estarão as escalações!",
            "",
        ]
    )

    return "\n".join(lines)


def save_round_markdown(
    round_preds: RoundPredictions,
    cfg: Settings = settings,
) -> Path:
    """Salva `relatorios/previsoes_YYYY-MM-DD.md` e retorna o caminho do arquivo."""
    cfg.ensure_directories()
    filename = f"previsoes_{round_preds.target_date.isoformat()}.md"
    out_path = cfg.reports_dir / filename
    content = render_round_markdown(round_preds)
    out_path.write_text(content, encoding="utf-8")
    return out_path
