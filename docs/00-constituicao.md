# Constituição do Projeto — NBA Previsão (SDD)

> **O que é este documento?**  
> Na metodologia **SDD (*Spec-Driven Development* — Desenvolvimento Orientado a Especificações)**, antes de escrever qualquer linha de código, definimos as **regras permanentes** do projeto. Esta Constituição funciona como o "contrato" que toda especificação técnica, módulo de código e experimento de Machine Learning precisa respeitar.

---

## 1. Propósito do Projeto

Construir um sistema em Python, modular e automatizado, para prever resultados e **probabilidades calibradas** de jogos da temporada regular da NBA, servindo simultaneamente a dois objetivos:

1. **Performance Preditiva:** evoluir consistentemente a partir do baseline do Projeto 2 (**62,7% de acurácia** em jogos de temporada regular), enriquecendo os dados com métricas avançadas de equipe, calendário/fadiga e estatísticas/lesões de jogadores.
2. **Laboratório de Estudo:** servir como material vivo de aprendizado em **Probabilidade, Estatística, Engenharia de Dados e Machine Learning**, com explicações claras do "porquê" de cada decisão técnica.

---

## 2. Princípios Inegociáveis

### Princípio 1 — Especificação antes do Código (SDD)
- Nenhuma funcionalidade nova é implementada sem antes existir uma especificação clara em `docs/` descrevendo: **o que faz**, **quais entradas recebe**, **quais saídas gera** e **como provaremos que funciona** (critérios de aceite e testes).
- Se durante a implementação descobrirmos algo novo (ex.: uma limitação da API da NBA), atualizamos primeiro a especificação e depois o código.

### Princípio 2 — Zero Vazamento de Dados (*Data Leakage*)
- **O que é *data leakage*?** É quando o modelo usa, sem querer, uma informação do **futuro** para prever o **passado** ou o **presente**. Isso gera uma acurácia "falsa" nos testes que despenca na vida real.
- **Regra de ouro:** para prever um jogo que acontece na data $D$, **nenhuma variável** pode usar placares, estatísticas, médias, imputações ou escalas calculadas com dados de jogos na data $D$ ou posteriores ($t \ge D$).
- Toda validação de modelo será **estritamente cronológica** (*Walk-Forward* / *TimeSeriesSplit*), nunca embaralhando passado e futuro.

### Princípio 3 — Honestidade Probabilística (Calibração > "Chute Seguro")
- Não queremos apenas um rótulo "Casa" ou "Visitante": queremos **probabilidades confiáveis**.
- Se o modelo disser que o mandante tem **70% de chance de vencer**, então, ao longo de muitos jogos com essa mesma previsão, o mandante deve vencer perto de **70% das vezes**.
- Por isso, avaliaremos sempre **Log-Loss** e **Brier Score** junto com a **Acurácia**.

### Princípio 4 — Evolução Incremental e Comparável
- Cada nova versão (ou novo grupo de variáveis) será comparada sobre o **mesmo conjunto de validação cronológica** contra o baseline anterior.
- Uma feature só permanece no modelo final se trouxer ganho real (melhora de métrica ou de estabilidade) — nunca por "achismo".

### Princípio 5 — Didática Obrigatória
- Todo conceito estatístico, métrica de basquete ou técnica de IA introduzida no projeto deve estar explicada em linguagem acessível na documentação (`docs/`) e comentada de forma clara no código onde houver lógica matemática relevante.

### Princípio 6 — Reprodutibilidade e Simplicidade Operacional
- O projeto deve rodar localmente no Windows via linha de comando (CMD / PowerShell), com dependências fixadas e sementes aleatórias controladas (`random_state`), permitindo reproduzir qualquer experimento.
- A rotina diária do usuário deve ser simples: **um comando no terminal** para atualizar os dados e gerar o relatório da rodada em **Markdown (`.md`)**.

---

## 3. Fluxo de Trabalho (Etapa por Etapa)

```text
Etapa 1: Constituição + Spec do Produto      (O QUÊ vamos construir e POR QUÊ)
    ↓
Etapa 2: Arquitetura + Contratos de Dados    (COMO os módulos e tabelas conversam)
    ↓
Etapa 3: Specs de Módulo + Implementação v1  (Coleta → Features de Time/Elo/Fadiga → Treino → CLI/Markdown)
    ↓
Etapa 4: Avaliação v1 vs. Baseline (62,7%)   (Análise estatística dos ganhos e erros)
    ↓
Etapa 5: Spec + Implementação v2             (Jogadores + Rotação + Lesões/Injury Report)
    ↓
Etapa 6: Avaliação v2 vs. v1 + Calibração    (Comparação final e relatório explicável)
```
