# Spec da Hipótese v3 — Força do Adversário (SoS) e Qualidade do Banco (`06-v3-sos-e-banco.md`)

**Etapa:** 6 (Experimento controlado v2.1 → v3)  
**Referência:** [00-constituicao.md](../00-constituicao.md) e [05-jogadores-e-lesoes.md](05-jogadores-e-lesoes.md)

---

## 1. Pergunta Científica (Princípio 4 — Evolução Comprovada)

A **v2.1 (`Ensemble_3Fam_Temp`: `50/25/25 + Temperature Scaling`)** atingiu **69,20% de acurácia**, **Log-Loss `0,5861`**, **ROC-AUC `0,7493`** e **ECE `0,0168`** no Holdout de 1.526 jogos (`68,21% / 0,5942` em 4 temporadas).

Queremos testar **sem achismo** se dois novos blocos de variáveis trazem ganho estatístico adicional real:

### Bloco A — Net Rating Ajustado pela Força do Adversário (*Strength of Schedule — SoS*)
- **Ideia:** fazer `+10` de Net Rating contra times de playoffs (Elo alto) vale muito mais do que fazer `+10` contra times no fundo da tabela (Elo baixo).
- **Fórmula pré-jogo por partida concluída** (na NBA, `25` pontos de Elo $\approx 1{,}0$ ponto de Net Rating por 100 posses):
  $$\text{opp\_strength\_pts} = \frac{\text{opp\_elo\_pre} - 1500}{25}$$
  $$\text{adj\_net\_rtg}_{\text{jogo}} = \text{net\_rtg}_{\text{jogo}} + \text{opp\_strength\_pts}$$
- **Variáveis geradas (7 colunas, sempre `shift(1) -> ffill()`):**
  - `home_sos_ewm15`, `away_sos_ewm15`, `diff_sos_ewm15` (Elo médio dos adversários recentes)
  - `home_adj_net_rtg_ewm15`, `away_adj_net_rtg_ewm15`, `diff_adj_net_rtg_ewm15`
  - `diff_adj_net_rtg_season` (Net Rating ajustado acumulado na temporada)

### Bloco B — Qualidade do Banco e Desfalque Líquido (*Value Over Replacement — VORP*)
- **Ideia:** na v2, perder um jogador de `GmSc = 18` somava `+18` em `missing_gmsc` independentemente de quem entrava no lugar. Na prática, perder um titular quando o **banco é forte** dói muito menos do que quando o banco é fraco!
- **Fórmula pré-jogo sobre a rotação ativa do time:**
  1. **Força do Banco Disponível (`avail_bench_gmsc`):** soma esperada (`play_prob × base_gmsc`) dos jogadores disponíveis da **6ª à 10ª posição** da rotação.
  2. **Nível do Substituto (`replacement_gmsc`):** `GmSc` médio dos melhores reservas disponíveis (posições 6 a 8; piso `4,0` quando o elenco está muito desfalcado).
  3. **Impacto Líquido de Desfalque (`net_missing_vorp`):**
     $$\text{net\_missing\_vorp} = \sum_{j \in \text{rot}} (1 - p_{\text{jogar}, j}) \cdot \max(\text{base\_gmsc}_j - \text{replacement\_gmsc},\; 0)$$
- **Variáveis geradas (6 colunas):**
  - `home_avail_bench_gmsc`, `away_avail_bench_gmsc`, `diff_avail_bench_gmsc`
  - `home_net_missing_vorp`, `away_net_missing_vorp`, `diff_net_missing_vorp`

---

## 2. Protocolo de Decisão (Estudo de Ablação)

Testaremos **4 cenários** na mesma régua cronológica (*Walk-Forward* em 4 temporadas = 3.986 jogos e Holdout = 1.526 jogos):
1. **Controle (`v2.1`):** 72 features atuais
2. **Ablação A (`v2.1 + SoS`):** 79 features
3. **Ablação B (`v2.1 + Banco/VORP`):** 78 features
4. **Completa (`v3 = v2.1 + SoS + Banco/VORP`):** 85 features

**Regra de promoção (Constituição):** só incorporamos ao modelo oficial o(s) bloco(s) que **comprovadamente melhorarem** Log-Loss / Acurácia / ECE fora da amostra!

---

## 3. Resultado Registrado do Experimento (Decisão Final)

| Cenário | Holdout Acc (1.526j) | Holdout Log-Loss | Holdout AUC | Holdout ECE | 4 Temp. LL / Acc | Bootstrap Prob. Melhor |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Controle `v2.1` (72f)** | **69,20%** | 0,5861 | 0,7493 | **0,0168** | 0,5942 / 68,21% | *(referência)* |
| `v2.1 + SoS` (79f) | 69,13% | 0,5853 | 0,7507 | 0,0214 | 0,5938 / 68,21% | 84,3% |
| `v2.1 + Banco/VORP` (78f) | 69,13% | 0,5853 | 0,7508 | 0,0174 | 0,5935 / 68,24% | 94,7% |
| `v3 Completa` (85f) | 69,13% | 0,5850 | 0,7515 | 0,0213 | 0,5933 / 68,06% | 95,4% |

**Decisão (Princípio da Parcimônia / Navalha de Occam):**  
Mantivemos a **`v2.1` (72 features)** como versão oficial de produção. Embora `Banco/VORP` e `SoS` tenham reduzido levemente o Log-Loss (`-0,0008` a `-0,0009`) e elevado o AUC para `0,751`, o ganho prático sobre o modelo atual foi marginal frente ao aumento de complexidade — evidenciando que o Elo dinâmico e as 18 features de jogadores da v2 já capturam quase todo o sinal disponível em dados públicos pré-jogo.
