# 🏀 NBA Previsão — Predição Probabilística Calibrada de Jogos da NBA

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![CI](https://github.com/larissa9005-code/nba-previsao-temporada-regular/actions/workflows/ci.yml/badge.svg)
![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)
![Methodology: SDD](https://img.shields.io/badge/Metodologia-SDD-4338CA)
![Holdout Accuracy](https://img.shields.io/badge/Holdout_Acur%C3%A1cia-69.18%25-059669)
![Log-Loss](https://img.shields.io/badge/Log--Loss-0.5874-1D4ED8)
![Calibration ECE](https://img.shields.io/badge/ECE-0.0178-0284C7)

Sistema modular em Python, desenvolvido do zero sob a metodologia **SDD (*Spec-Driven Development*)**, para prever vencedores e **probabilidades calibradas** de partidas da Temporada Regular da NBA — combinando:

- **Força relativa e eficiência:** Rating Elo dinâmico (com margem de vitória e regressão sazonal), Eficiência por 100 posses (`ORtg`, `DRtg`, `Net Rating`, `Pace`) e os **Four Factors** de Dean Oliver;
- **Contexto físico, logístico e estabilidade da sequência (`v2.2`):** *back-to-back*, dias de descanso, densidade de jogos (3-em-4 noites / últimos 7 dias), *road trips* e contagem pré-jogo de **vitórias apertadas ($\le 5$ pts)** em 5 e 10 jogos para capturar regressão à média em sequências frágeis (*clutch luck*);
- **Jogadores e Lesões em tempo real:** índice **Game Score (John Hollinger)**, reconstrução histórica de desfalques sem *data leakage*, histórico dos jogadores disponíveis contra o adversário (*Empirical Bayes Shrinkage*) e **Valor Esperado** aplicado ao *Injury Report* diário da ESPN;
- **Ensemble calibrado e explicável:** combinação de **3 famílias distintas** (`50% LogReg + 25% RandomForest + 25% SVM_RBF`) com **Temperature Scaling**, explicabilidade por partida (**TreeSHAP + Linear**) e geração de **relatórios visuais autônomos em HTML** que abrem direto no navegador.

---

## 📊 Resultados (Validação Cronológica *Walk-Forward* — Zero *Data Leakage*)

Todos os experimentos foram avaliados em ordem estritamente cronológica (**4 temporadas completas/parciais = 4.001 jogos fora da amostra** até `01/12/2026`), reservando **`2025-26` + `2026-27` (1.541 jogos)** como **Holdout Temporal Intocado** que nunca foi visto durante o *tuning* de hiperparâmetros:

| Versão | Variáveis | Acurácia (Holdout) | Log-Loss (Holdout) | Brier Score | ROC-AUC | ECE *(Calibração)* | 4 Temporadas *(4.001 jogos)* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline Histórico (Projeto 2)** | 4 features | 64,11% | 0,6324 | 0,2209 | 0,6901 | 0,0251 | `63,66%` / LL `0,6388` |
| **Baseline Elo Puro** | Analítico | 67,62% | 0,6062 | 0,2091 | 0,7304 | 0,0383 | `66,48%` / LL `0,6109` |
| **v1 (`Ensemble_3Fam_Puro`)** | 54 features (equipe + Elo + fadiga) | 68,07% | 0,6034 | 0,2079 | 0,7305 | 0,0256 | `66,93%` / LL `0,6063` |
| **v2.2 (`Ensemble_3Fam_Puro`)** | 78 features (+6 sequência frágil +18 jogadores) | 69,18% | 0,5890 | 0,2017 | 0,7486 | 0,0236 | `68,26%` / LL `0,5946` |
| **v2.2 (`Ensemble_3Fam_Temp`) 🏆** | **78 features + `50/25/25` + Temp. Scaling** | **69,18%** | **0,5874** | **0,2013** | **0,7485** | **0,0178** | **`68,26%` / LL `0,5940`** |

*(No teste A/B controlado entre `v2.1` [72 features] e `v2.2` [78 features], o Bootstrap pareado de 5.000 reamostragens apontou **95,2% de probabilidade** de redução real de Log-Loss, cortando em ~40% o viés de superconfiança sobre favoritos com sequências frágeis — e `diff_close_wins_10` entrou direto no Top 12 de variáveis mais importantes do modelo.)*

### Qualidade da Calibração no Holdout (1.541 jogos)
Se o modelo prevê `~20%` ou `~85%`, a taxa real de vitórias acompanha de perto:

| Faixa Prob. Casa | Jogos | Prob. Média Prevista | Taxa Real Casa | Diferença |
| :--- | :---: | :---: | :---: | :---: |
| `< 30%` | 242 | 20,4% | 19,4% | `-1,0 pp` |
| `30% – 40%` | 146 | 35,4% | 30,8% | `-4,5 pp` |
| `40% – 50%` | 200 | 45,1% | 45,0% | `-0,1 pp` |
| `50% – 60%` | 211 | 55,3% | 55,9% | `+0,6 pp` |
| `60% – 70%` | 265 | 64,8% | 63,0% | `-1,8 pp` |
| `70% – 80%` | 267 | 75,0% | 72,3% | `-2,7 pp` |
| `>= 80%` | 210 | 84,7% | 86,7% | `+2,0 pp` |

---

## 🚀 Como Instalar e Usar (Passo a Passo)

> **Pré-requisitos:** Python **3.11, 3.12 ou 3.13** instalado e conexão com a internet (100% baseado em fontes públicas gratuitas — não precisa de chave de API!).

### 1. Clonar o repositório e criar o ambiente virtual

**No Windows (PowerShell / CMD):**
```powershell
git clone https://github.com/larissa9005-code/nba-previsao-temporada-regular.git
cd nba-previsao-temporada-regular

python -m venv .venv
.venv\Scripts\activate
pip install -e ".[dev]"
```

**No Linux / macOS:**
```bash
git clone https://github.com/larissa9005-code/nba-previsao-temporada-regular.git
cd nba-previsao-temporada-regular

python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

*(Dica: se você usa [`uv`](https://docs.astral.sh/uv/), basta rodar `uv venv .venv --python 3.13` e `uv pip install --python .venv -e ".[dev]"` — instala tudo em segundos!)*

### 2. Executar o pipeline completo (primeira vez)

Com o ambiente virtual ativado, você pode usar o comando `nba-previsao` (ou `python -m nba_previsao`):

```bash
# 1. Coleta os dados históricos (2021-22 até a temporada atual), box scores de jogadores,
#    Injury Report da ESPN e gera as tabelas Silver e Gold (~1 a 2 min na primeira vez)
nba-previsao atualizar

# 2. Roda o Walk-Forward Backtest, tuning temporal, salva o modelo ativo em models/
#    e abre o relatório didático completo (relatorios/avaliacao_v2.html) no navegador
nba-previsao treinar --abrir

# 3. Gera o painel HTML com as previsões da rodada de hoje (com SHAP + lesões) e abre no navegador
nba-previsao prever --abrir
```

### 3. Uso no dia a dia (leva apenas alguns segundos!)

Temporadas encerradas ficam em cache local (`data/raw/`). No dia a dia — mesmo se você ficar dias ou semanas sem rodar — bastam **2 comandos** para atualizar todos os jogos acumulados e gerar as previsões do dia:

```bash
nba-previsao atualizar
nba-previsao prever --abrir
```

**Opções úteis do CLI:**
- `nba-previsao prever --data 2026-12-05 --abrir` → prevê uma data específica da agenda;
- `nba-previsao atualizar --forcar-historico` → re-baixa todas as temporadas históricas do zero;
- `nba-previsao treinar --versao v1 --abrir` → compara ou treina usando apenas as 54 features de equipe;
- `nba-previsao --help` → lista todos os comandos e argumentos.

---

## 🏗️ Arquitetura do Projeto

O projeto segue o padrão de camadas **Medallion (Bronze → Silver → Gold)** combinado com um pipeline de ML modular e testável:

```mermaid
flowchart LR
    A["nba_api (Jogos + Jogadores)<br/>ESPN API (Injury Report)"] --> B["Camada Bronze<br/>data/raw/*.parquet<br/>(Cache incremental)"]
    B --> C["Camada Silver<br/>data/processed/<br/>(1 linha = 1 jogo regular)"]
    C --> D["Camada Gold<br/>data/features/<br/>(78 features pré-jogo)"]
    D --> E["Treino Walk-Forward<br/>50% LogReg + 25% RF + 25% SVM<br/>+ Temperature Scaling"]
    E --> F["models/active_model/<br/>+ avaliacao_v2.html"]
    D --> G["Inferência Diária<br/>TreeSHAP + Injury Report"]
    F --> G
    G --> H["relatorios/<br/>previsoes_YYYY-MM-DD.html"]
```

### Estrutura de pastas

```text
nba-previsao/
├── docs/                          # Especificações SDD e guias didáticos de estudo
│   ├── 00-constituicao.md         # Princípios permanentes do projeto
│   ├── 01-spec-produto.md         # Escopo v1/v2 e guia de Probabilidade e Estatística
│   ├── 02-arquitetura.md          # Arquitetura Medallion, contratos e famílias de modelos
│   └── modules/                   # Specs detalhadas de cada módulo (00 a 07)
├── src/nba_previsao/
│   ├── cli.py                     # Interface de linha de comando (Typer)
│   ├── config.py                  # Configurações centrais (Pydantic)
│   ├── schemas.py                 # Contratos de dados e validações de integridade
│   ├── ingest/                    # Coleta incremental: jogos, agenda, jogadores e lesões
│   ├── features/                  # Elo, Four Factors, EWMA, fadiga, sequência frágil, H2H e Game Score
│   ├── modeling/                  # Walk-Forward, baselines, tuning, Temperature Scaling
│   └── reporting/                 # Inferência, explicabilidade (TreeSHAP) e relatórios HTML
├── tests/                         # 32 testes automatizados (incluindo prova anti-leakage)
├── .github/workflows/ci.yml       # Integração contínua (pytest em Python 3.12 e 3.13)
├── pyproject.toml
├── LICENSE
└── README.md
```

---

## 🧠 Como Garantimos Zero *Data Leakage*

Um dos erros mais comuns em modelos esportivos é deixar informações do futuro vazarem para o treino. Este projeto usa **4 travas estruturais**:

1. **Isolamento cirúrgico da Temporada Regular:** filtra pelo prefixo oficial `002...` do `GAME_ID` da NBA (excluindo pré-temporada, Play-In, Playoffs e final da Copa NBA) e trata corretamente jogos em quadra neutra (Paris, Cidade do México, Las Vegas).
2. **Deslocamento temporal explícito (`shift(1) → ffill()`):** todas as médias móveis/EWMA e históricos de jogadores enxergam exclusivamente jogos concluídos **anteriores** à data da partida.
3. **Pré-processamento encapsulado:** `SimpleImputer` e `StandardScaler` rodam dentro de `sklearn.pipeline.Pipeline`, ajustados apenas no passado de cada fold cronológico.
4. **Testes automatizados de "Adulteração do Futuro":** `tests/test_no_leakage.py` e `tests/test_players_v2.py` sabotam propositalmente todos os placares e box scores a partir de uma data de corte $D$ (colocando placares absurdos como `500 × 10` e `999` pontos individuais) e provam que **0,000000** muda nas features de todos os jogos até a data $D$.

---

## 🧪 Rodar os Testes Automatizados

```bash
python -m pytest
```

A suíte executa **32 testes** cobrindo contratos de dados, pareamento de quadra neutra, conservação de pontos do Rating Elo, cálculo manual dos Four Factors, fadiga/calendário, vitórias apertadas (`<= 5` pts), Game Score, reconstrução de desfalques, calibração por Temperatura, geração de relatórios HTML e provas de zero *data leakage*.

---

## 📚 Documentação Didática (SDD)

Toda a documentação foi escrita em português didático para servir também como material de estudo em **Probabilidade, Estatística e Engenharia de Machine Learning**:

- [Constituição do Projeto (SDD)](docs/00-constituicao.md)
- [Especificação do Produto & Guia Estatístico](docs/01-spec-produto.md)
- [Arquitetura, Contratos de Dados & Famílias de Modelos](docs/02-arquitetura.md)
- [Módulo 0 — Setup e Contratos](docs/modules/00-setup-e-schemas.md)
- [Módulo 1 — Ingestão Incremental](docs/modules/01-ingestao.md)
- [Módulo 2 — Engenharia de Variáveis (Elo, Four Factors, Fadiga, H2H)](docs/modules/02-features.md)
- [Módulo 3 — Modelagem, Tuning Temporal e Temperature Scaling](docs/modules/03-modelagem.md)
- [Módulo 4 — Explicabilidade (TreeSHAP) e Relatórios HTML](docs/modules/04-relatorio-diario.md)
- [Módulo 5 — Jogadores (Game Score), Rotação e Injury Report (v2)](docs/modules/05-jogadores-e-lesoes.md)
- [Estudo de Ablação v3 — SoS e Qualidade do Banco (Decisão por Parcimônia)](docs/modules/06-v3-sos-e-banco.md)
- [Módulo 7 — Sequência Frágil e Regressão à Média no *Clutch* (v2.2)](docs/modules/07-sequencia-fragil.md)

---

## ⚠️ Aviso

Este projeto tem caráter **estritamente educacional e experimental** para estudo de estatística, probabilidade e Machine Learning aplicado a esportes. Não constitui recomendação financeira ou de apostas.

---

## 📄 Licença

Distribuído sob a licença **MIT**. Veja o arquivo [LICENSE](LICENSE) para mais detalhes.
