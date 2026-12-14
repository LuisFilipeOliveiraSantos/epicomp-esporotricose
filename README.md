# Esporotricose felina no Recife — Autômato Celular × EDO

Projeto final da disciplina **Epidemiologia Computacional** (BSI-UFRPE, 2026.2).

## Pergunta de pesquisa

**Castrar ou tratar?** Qual intervenção reduz mais os casos humanos de esporotricose
(zoonose transmitida do gato para o humano): castração, tratamento dos gatos doentes
ou ambos? E o modelo espacial (autômato celular) responde diferente do modelo
contínuo (EDO)?

## Principais resultados

| cenário (10 anos, a partir do equilíbrio endêmico) | redução de casos humanos — EDO | redução — CA |
|---|---|---|
| castração 50% | 47% | 21% |
| tratamento 50% | 84% | 77% |
| castração 25% + tratamento 25% | 73% | 50% |
| castração 50% + tratamento 50% | 92% | 85% |

- **Tratar rende mais que castrar** com a mesma cobertura, nos dois modelos, e a
  conclusão se mantém na análise de sensibilidade e com β calibrado pelos dados de PE.
- **A EDO superestima o efeito da castração**: no autômato os casos são agregados e
  reduzir o raio de circulação dos machos não desliga a transmissão local.
- **Castração focal** (em anel ao redor dos casos detectados) supera a aleatória com
  o mesmo orçamento, sobretudo quando a doença está chegando a um bairro.
- R0 = 1,91; cobertura crítica de castração c* = 0,79; de tratamento τ* = 0,74
  (validadas numericamente).

## Estrutura

```
src/
  params.py        parâmetros e fonte de cada valor (ou marcação de hipótese)
  ode_model.py     sistema EDO, Euler, RK4, solve_ivp, R0, c*, tau*
  ca_model.py      autômato celular: grade, regras, castração aleatória/focal
  analysis.py      IC, calibração CA↔EDO, cenários, heatmaps, box-counting
  graficos.py      estilo comum das figuras
notebooks/
  01_game_of_life_mod.ipynb      Jogo da Vida com infecção (raio 1 × raio 2)
  02_koch.ipynb                  curva de Koch: perímetro, área e dimensão
  03_ode_e_R0.ipynb              EDO, erro numérico, validação de R0
  04_ca.ipynb                    autômato celular, calibração, estrutura espacial
  05_cenarios_e_comparacao.ipynb castrar × tratar, heatmap, focal × aleatória
figures/           figuras PNG usadas no artigo
resultados/        valores calibrados reaproveitados entre notebooks
paper/             artigo em LaTeX (main.tex + referencias.bib)
tests/             testes automáticos (pytest)
```

## Como reproduzir

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pytest                      # testes dos modelos
jupyter notebook notebooks/ # rodar na ordem 03 → 04 → 05 (01 e 02 são independentes)
```

O notebook 04 grava `resultados/calibracao_ca.json`, usado pelo 05. As simulações
estocásticas usam sementes fixas; o notebook 05 leva cerca de 10 minutos.

## Artigo

`paper/main.tex` compila com pdfLaTeX + BibTeX. Localmente, rode dentro de `paper/`
(as figuras são lidas de `../figures/`). No Overleaf, coloque na raiz do projeto
`main.tex`, `referencias.bib` e a pasta `figures/` com os PNGs (o `\graphicspath`
também procura em `figures/`).
