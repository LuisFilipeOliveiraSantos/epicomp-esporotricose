"""
Análises: estatística das rodadas do CA, calibração CA <-> EDO e dimensão
fractal (box-counting) da mancha de gatos infectados.
"""

import copy

import numpy as np
from scipy import stats

from .params import Parametros
from . import ca_model as ca
from . import ode_model as om


# --------------------------------------------------------------- estatística

def media_ic(amostras: np.ndarray, nivel: float = 0.95, eixo: int = 0):
    """Média e intervalo de confiança t de Student ao longo de `eixo`."""
    amostras = np.asarray(amostras, dtype=float)
    n = amostras.shape[eixo]
    media = amostras.mean(axis=eixo)
    ep = amostras.std(axis=eixo, ddof=1) / np.sqrt(n)
    meia = stats.t.ppf(0.5 + nivel / 2, n - 1) * ep
    return media, media - meia, media + meia


# ------------------------------------------------------ calibração do CA

def prevalencia_ca(p: Parametros, p_contato: float, seeds=(0, 1, 2),
                   anos: int = 25, anos_media: int = 5) -> float:
    """Prevalência felina média nos últimos `anos_media` de uma rodada longa do CA."""
    prevs = []
    for sd in seeds:
        s, _ = ca.AutomatoCelular(p.com(t_max=anos * 52), seed=sd, p_contato=p_contato).rodar()
        N = s["S"] + s["I"] + s["R"]
        ult = slice(-anos_media * 52, None)
        prevs.append(np.mean(s["I"][ult] / N[ult]))
    return float(np.mean(prevs))


def calibrar_p_contato(p: Parametros, alvo: float, lo: float = 0.004, hi: float = 0.015,
                       iteracoes: int = 10, **kw) -> float:
    """
    Bisseção em p_contato para que a prevalência endêmica do CA seja igual a
    `alvo` (ex.: a prevalência endêmica da EDO). A prevalência do CA cresce com
    p_contato, então a bisseção converge.
    """
    for _ in range(iteracoes):
        meio = 0.5 * (lo + hi)
        if prevalencia_ca(p, meio, **kw) < alvo:
            lo = meio
        else:
            hi = meio
    return 0.5 * (lo + hi)


def aquecer_ca(p: Parametros, p_contato: float, seed: int, anos: int = 25,
               inicio: str = "aleatorio") -> ca.AutomatoCelular:
    """CA rodado sem intervenção até (perto do) equilíbrio endêmico."""
    m = ca.AutomatoCelular(p.com(c=0.0, tau=0.0), seed=seed, p_contato=p_contato, inicio=inicio)
    m.rodar(anos * 52)
    return m


def continuar(m: ca.AutomatoCelular, p_novo: Parametros, semanas: int,
              estrategia: str = "cobertura", orcamento: int = 0):
    """Copia um CA aquecido, aplica a intervenção e roda `semanas`. Não altera `m`."""
    m2 = copy.deepcopy(m)
    m2.iniciar_intervencao(p_novo, estrategia, orcamento)
    serie, _ = m2.rodar(semanas)
    return serie, m2


# ---------------------------------------------------------- box-counting

def box_counting(mascara: np.ndarray, tamanhos=None):
    """
    Dimensão fractal por contagem de caixas: cobre a grade com caixas de lado s
    e conta N(s) caixas com pelo menos uma célula marcada. D é a inclinação de
    log N(s) contra log(1/s).

    Retorna (D, tamanhos, contagens).
    """
    mascara = np.asarray(mascara, dtype=bool)
    L = mascara.shape[0]
    if tamanhos is None:
        tamanhos = [s for s in (1, 2, 4, 5, 10, 20, 25, 50) if L % s == 0 and s < L]
    contagens = []
    for s in tamanhos:
        blocos = mascara.reshape(L // s, s, L // s, s).any(axis=(1, 3))
        contagens.append(int(blocos.sum()))
    tamanhos = np.asarray(tamanhos, dtype=float)
    contagens = np.asarray(contagens, dtype=float)
    ok = contagens > 0
    D = np.polyfit(np.log(1 / tamanhos[ok]), np.log(contagens[ok]), 1)[0]
    return float(D), tamanhos, contagens


def indice_agregacao(grade: np.ndarray) -> float:
    """
    Agregação espacial dos gatos infectados: número médio de vizinhos I (Moore)
    de cada gato I, dividido pelo esperado se os infectados estivessem
    distribuídos ao acaso entre os gatos existentes.
    = 1: sem estrutura; > 1: casos agregados.
    """
    inf = grade == ca.I
    ocup = grade != ca.VAZIO
    n_i, n_o = int(inf.sum()), int(ocup.sum())
    if n_i < 2:
        return float("nan")
    viz_inf = ca._conv(inf, ca.K_MOORE)[inf].mean()
    viz_ocup = ca._conv(ocup, ca.K_MOORE)[inf].mean()
    esperado = viz_ocup * (n_i - 1) / (n_o - 1)
    return float(viz_inf / esperado)
