# Spec do Módulo 0 — Setup, Configurações e Contratos (`00-setup-e-schemas.md`)

**Ciclo:** 3.0  
**Referência:** [02-arquitetura.md](../02-arquitetura.md)

---

## 1. Objetivo

Estabelecer a fundação reproduzível do projeto Python (`nba_previsao`) em `src/` layout, centralizar configurações globais e implementar os **contratos de dados** que validam todas as tabelas antes de avançarem no pipeline.

## 2. Entregáveis

1. **`pyproject.toml`** — gerencia metadados do pacote, dependências de execução e ferramentas de teste (`pytest`).
2. **`.gitignore`** — evita versionar `.venv/`, caches do Python, arquivos Parquet pesados em `data/` e artefatos binários em `models/`.
3. **`src/nba_previsao/config.py`** — configurações tipadas com `Pydantic` (`Settings`):
   - Caminhos automáticos (`data/raw`, `data/processed`, `data/features`, `models`, `relatorios`);
   - Lista de temporadas históricas (`2021-22` até `2026-27`) e indicação da temporada atual;
   - Semente aleatória global (`RANDOM_STATE = 42`);
   - Faixas de confiança para o relatório Markdown (`>= 0.68` Alta, `>= 0.58` Moderada, `< 0.58` Baixa).
4. **`src/nba_previsao/schemas.py`** — validadores de contrato:
   - `validate_silver_games(df)`: garante que a tabela Silver (`games.parquet`) cumpre 100% das regras de integridade (colunas obrigatórias, sem `game_id` duplicado, mandante diferente do visitante, `home_win` obrigatoriamente nulo quando `is_completed=False`, `home_win` coerente com `home_pts > away_pts` quando `is_completed=True`, e nenhum valor negativo nos contadores de box score).
   - `ModelMetadata`: modelo Pydantic que padroniza o `metadata.json` salvo junto com cada modelo treinado.
   - `GamePrediction`: modelo Pydantic que padroniza a saída de previsão de cada partida (garantindo probabilidades entre `0` e `1` cuja soma seja `1.0`).
5. **`src/nba_previsao/cli.py` e `__main__.py`** — esqueleto funcional do CLI (`python -m nba_previsao --help`) pronto para receber os subcomandos `atualizar`, `treinar` e `prever`.
6. **`tests/test_schemas.py`** — testes unitários provando que dados válidos passam e que violações de contrato (como jogo futuro marcado com `home_win=0` ou `game_id` duplicado) levantam `DataContractError`.

## 3. Critério de Aceite do Ciclo 3.0

- Ambiente `.venv` criado com todas as dependências instaladas e pacote instalado em modo editável (`-e .`).
- `python -m nba_previsao --help` executa sem erros no terminal.
- `pytest` passa 100% dos testes em `tests/test_schemas.py`.
