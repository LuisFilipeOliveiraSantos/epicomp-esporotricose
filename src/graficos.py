"""
Estilo comum das figuras do artigo (matplotlib).

- Paleta categórica em ordem fixa (cada série/cenário mantém sua cor em
  todas as figuras) e estilos de linha diferentes para leitura em P&B.
- Sequencial (heatmaps): um só matiz, do claro ao escuro.
"""

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

PASTA_FIGURAS = Path(__file__).resolve().parent.parent / "figures"

# ordem fixa: azul, laranja, verde-água, amarelo, magenta, verde, violeta, vermelho
CORES = ["#257de0", "#f47230", "#00b894", "#f2a600",
         "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
ESTILOS_LINHA = ["-", "--", "-.", ":", (0, (5, 1)), (0, (3, 1, 1, 1))]

TEXTO = "#191919"
TEXTO_2 = "#666666"
GRADE = "#e4e4e4"

# cores fixas por entidade (a cor segue a entidade, não a posição)
COR = {
    "S": CORES[0], "I": CORES[1], "R": CORES[2],
    "euler": CORES[1], "rk4": CORES[0], "solve_ivp": CORES[2],
    "EDO": CORES[0], "CA": CORES[1],
    "nada": TEXTO_2, "castração": CORES[0], "tratamento": CORES[1], "ambos": CORES[2],
    "aleatória": CORES[0], "focal": CORES[1],
}

RAMPA_AZUL = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced",
              "#2370cd", "#1757ac", "#0e3d7e"]
CMAP_SEQ = LinearSegmentedColormap.from_list("azul_seq", RAMPA_AZUL)


def aplicar_estilo():
    """Configura o matplotlib para figuras de artigo (coluna ~ 8,5 cm)."""
    mpl.rcParams.update({
        "figure.dpi": 110,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "font.size": 9,
        "axes.titlesize": 9.5,
        "axes.labelsize": 9,
        "legend.fontsize": 8,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "axes.edgecolor": TEXTO_2,
        "axes.labelcolor": TEXTO,
        "text.color": TEXTO,
        "xtick.color": TEXTO_2,
        "ytick.color": TEXTO_2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRADE,
        "grid.linewidth": 0.6,
        "axes.axisbelow": True,
        "lines.linewidth": 1.6,
        "legend.frameon": False,
        "axes.prop_cycle": mpl.cycler(color=CORES),
    })


def salvar(fig, nome: str):
    """Salva a figura em figures/<nome>.png."""
    PASTA_FIGURAS.mkdir(exist_ok=True)
    caminho = PASTA_FIGURAS / f"{nome}.png"
    fig.savefig(caminho)
    return caminho
