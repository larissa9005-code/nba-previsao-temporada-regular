# Como Contribuir (Metodologia SDD)

Obrigado pelo interesse em contribuir com o **NBA Previsão**! Este projeto segue a metodologia **SDD (*Spec-Driven Development*)** e os princípios definidos em [docs/00-constituicao.md](docs/00-constituicao.md).

## Regras para qualquer contribuição

1. **Especificação antes do código:** antes de adicionar novas variáveis, fontes de dados ou modelos, documente a proposta em `docs/modules/` explicando o *porquê*, as fórmulas/contratos e como validar o ganho.
2. **Zero *data leakage*:** toda nova feature precisa passar pelos testes de adulteração do futuro em `tests/test_no_leakage.py` e `tests/test_players_v2.py`.
3. **Evidência quantitativa:** novas variáveis só entram no modelo padrão se comprovarem melhoria mensurável na validação cronológica (*Walk-Forward*) em Log-Loss, Brier Score, ECE ou Acurácia.
4. **Testes passando:** antes de abrir um Pull Request, garanta que toda a suíte passe localmente:

```bash
pytest
```
