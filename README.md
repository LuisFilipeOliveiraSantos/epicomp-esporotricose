# Esporotricose felina no Recife — Autômato Celular × EDO

Projeto final da disciplina **Epidemiologia Computacional** (BSI-UFRPE, 2026.2).

## Pergunta de pesquisa

**Castrar ou tratar?** Qual intervenção reduz mais os casos humanos de esporotricose
(zoonose transmitida do gato para o humano): castração, tratamento dos gatos doentes
ou ambos? E o modelo espacial (autômato celular) responde diferente do modelo
contínuo (EDO)?

## Estrutura

```
src/          código dos modelos (parâmetros, EDO, autômato celular, análises)
notebooks/    experimentos que importam src/ e geram as figuras
figures/      figuras em PNG usadas no artigo
paper/        artigo em LaTeX
tests/        testes automáticos dos modelos
```

## Como rodar

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pytest                      # testes
jupyter notebook notebooks/ # experimentos
```
