"""Interface de linha de comando (CLI) do projeto NBA Previsao.

Uso no terminal (CMD / PowerShell):
    python -m nba_previsao --help
    python -m nba_previsao atualizar
    python -m nba_previsao treinar
    python -m nba_previsao prever --data 2026-12-01
"""

from __future__ import annotations

import typer

from nba_previsao import __version__
from nba_previsao.config import settings

app = typer.Typer(
    name="nba-previsao",
    help="Sistema SDD de previsao probabilistica calibrada para jogos da NBA.",
    no_args_is_help=True,
)


@app.command()
def versao() -> None:
    """Exibe a versao atual e as pastas configuradas do projeto."""
    typer.echo(f"nba-previsao v{__version__}")
    typer.echo(f"Raiz do projeto : {settings.project_root}")
    typer.echo(f"Temporada atual : {settings.current_season}")


@app.command()
def atualizar(
    forcar_historico: bool = typer.Option(
        False,
        "--forcar-historico",
        help="Re-baixa todas as temporadas historicas em vez de atualizar apenas a atual.",
    ),
) -> None:
    """Atualiza jogos encerrados e calendario futuro da NBA (Bronze -> Silver)."""
    from nba_previsao.features.builder import run_feature_pipeline, run_feature_pipeline_v2
    from nba_previsao.ingest.pipeline import run_ingest_pipeline

    summary = run_ingest_pipeline(
        cfg=settings,
        force_history=forcar_historico,
        progress_fn=typer.echo,
    )
    typer.echo("Atualizando tabelas de features Gold (v1 + v2 com jogadores/lesoes)...")
    gold_v1_path = run_feature_pipeline(cfg=settings)
    gold_v2_path = run_feature_pipeline_v2(cfg=settings)

    typer.echo("")
    typer.echo("=== RESUMO DA ATUALIZACAO (SILVER + GOLD v1/v2) ===")
    typer.echo(f"Temporadas carregadas : {', '.join(summary.seasons_loaded)}")
    typer.echo(f"Temporada ativa       : {summary.active_season or 'N/A'}")
    typer.echo(
        f"Jogos encerrados      : {summary.completed_games} "
        f"({summary.min_completed_date} ate {summary.max_completed_date})"
    )
    typer.echo(f"Jogos futuros         : {summary.future_games}")
    typer.echo(f"Atuacoes individuais  : {summary.player_records_loaded}")
    typer.echo(f"Lesoes ativas (ESPN)  : {summary.active_injuries_count}")
    if summary.next_game_date:
        typer.echo(
            f"Proxima rodada        : {summary.next_game_date} "
            f"({summary.next_game_count} jogos)"
        )
    typer.echo(f"Silver salvo em       : {summary.silver_path}")
    typer.echo(f"Gold v1 salvo em      : {gold_v1_path}")
    typer.echo(f"Gold v2 salvo em      : {gold_v2_path}")


@app.command()
def treinar(
    versao: str = typer.Option(
        "v2",
        "--versao",
        help="Versao de features para treino: 'v2' (equipe + jogadores/lesoes) ou 'v1'.",
    ),
    abrir: bool = typer.Option(
        False,
        "--abrir",
        help="Abre automaticamente o relatorio HTML de avaliacao no navegador.",
    ),
) -> None:
    """Executa validacao Walk-Forward, tuning temporal e salva o Ensemble 3 Familias."""
    import webbrowser

    from nba_previsao.modeling.train import run_training_pipeline

    summary = run_training_pipeline(cfg=settings, version=versao, progress_fn=typer.echo)
    typer.echo("")
    typer.echo(f"=== RESUMO DO TREINAMENTO ({versao}) ===")
    typer.echo(f"Modelo Campeao         : {summary.champion_name}")
    typer.echo(
        f"Holdout (2025-27)      : Acuracia {summary.champion_metrics_holdout.accuracy * 100:.2f}% | "
        f"Log-Loss {summary.champion_metrics_holdout.log_loss:.4f} | "
        f"Brier {summary.champion_metrics_holdout.brier_score:.4f} | "
        f"ECE {summary.champion_metrics_holdout.ece:.4f}"
    )
    typer.echo(
        f"Baseline P2 (Holdout)  : Acuracia {summary.baseline_p2_metrics_holdout.accuracy * 100:.2f}% | "
        f"Log-Loss {summary.baseline_p2_metrics_holdout.log_loss:.4f}"
    )
    typer.echo(f"Modelo salvo em        : {summary.model_path}")
    typer.echo(f"Relatorio HTML em      : {summary.report_path}")
    if abrir:
        webbrowser.open(summary.report_path.as_uri())


@app.command()
def prever(
    data: str | None = typer.Option(
        None,
        "--data",
        help="Data da rodada no formato YYYY-MM-DD (padrao: hoje ou proxima rodada).",
    ),
    abrir: bool = typer.Option(
        False,
        "--abrir",
        help="Abre automaticamente o relatorio HTML da rodada no navegador.",
    ),
) -> None:
    """Gera o relatorio HTML com as previsoes calibradas, SHAP e lesoes da rodada."""
    import webbrowser

    from nba_previsao.reporting.html_report import save_round_html
    from nba_previsao.reporting.predict import predict_round

    round_preds = predict_round(target_date_str=data, cfg=settings)
    report_path = save_round_html(round_preds, cfg=settings)

    typer.echo("")
    typer.echo(f"=== PREVISOES NBA — {round_preds.target_date.strftime('%d/%m/%Y')} ===")
    if not round_preds.items:
        typer.echo("Nenhum jogo de Temporada Regular encontrado para essa data.")
    else:
        for item in round_preds.items:
            p = item.prediction
            typer.echo(
                f"  {item.home_team_abbr} (Casa) {p.prob_home_calibrated * 100:5.1f}% x "
                f"{p.prob_away_calibrated * 100:5.1f}% {item.away_team_abbr} (Vis) | "
                f"Favorito: {p.predicted_winner:9s} | Conf: {p.confidence_level:8s} | "
                f"{item.consensus_label}"
            )
    typer.echo(f"\nRelatorio HTML salvo em: {report_path}")
    if abrir:
        webbrowser.open(report_path.as_uri())
