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


# ------------------------------------------------------------- cenários

CENARIOS = {
    "nada": dict(c=0.0, tau=0.0),
    "castração": dict(c=0.5, tau=0.0),
    "tratamento": dict(c=0.0, tau=0.5),
    "ambos (25%+25%)": dict(c=0.25, tau=0.25),
    "ambos (50%+50%)": dict(c=0.5, tau=0.5),
}


def casos_humanos_edo(p: Parametros, c: float, tau: float, anos: int = 10, y0=None) -> float:
    """Casos humanos em `anos` de intervenção, partindo do equilíbrio endêmico."""
    y0 = om.estado_endemico(p) if y0 is None else y0
    pp = p.com(c=c, tau=tau, t_max=anos * 52.0)
    _, Y = om.resolver_scipy(pp, t_eval=[pp.t_max], y0=y0)
    return float(Y[-1, om.CH])


def cenarios_edo(p: Parametros, cenarios=CENARIOS, anos: int = 10) -> dict:
    """{cenário: {"casos": casos humanos, "I_medio": gatos infectados médios}}."""
    y0 = om.estado_endemico(p)
    out = {}
    for nome, cfg in cenarios.items():
        pp = p.com(t_max=anos * 52.0, **cfg)
        _, Y = om.resolver_scipy(pp, y0=y0)
        out[nome] = {"casos": float(Y[-1, om.CH]), "I_medio": float(Y[:, om.IC].mean())}
    return out


def ca_aquecidos(p: Parametros, p_contato: float, n_rodadas: int, seed0: int = 1000,
                 anos: int = 25, inicio: str = "aleatorio"):
    """Lista de CAs aquecidos (um por semente), reutilizados por todos os cenários."""
    return [aquecer_ca(p, p_contato, seed=seed0 + r, anos=anos, inicio=inicio)
            for r in range(n_rodadas)]


def cenarios_ca(p: Parametros, aquecidos, cenarios=CENARIOS, anos: int = 10) -> dict:
    """
    Casos humanos em `anos` de intervenção para cada cenário e cada rodada.
    Todos os cenários partem das MESMAS grades aquecidas e das mesmas sementes
    (números aleatórios comuns), o que reduz a variância das diferenças.
    Retorna {cenário: {"casos": casos humanos, "I_medio": gatos infectados
    médios no período}}, cada um um array (n_rodadas,).
    """
    out = {}
    for nome, cfg in cenarios.items():
        series = [continuar(m, p.com(**cfg), anos * 52)[0] for m in aquecidos]
        out[nome] = {"casos": np.array([s["Ch"][-1] for s in series], dtype=float),
                     "I_medio": np.array([s["I"].mean() for s in series], dtype=float)}
    return out


def heatmap_edo(p: Parametros, cs, taus, anos: int = 10) -> np.ndarray:
    """Matriz [i_tau, j_c] de casos humanos (EDO) em `anos` de intervenção."""
    y0 = om.estado_endemico(p)
    return np.array([[casos_humanos_edo(p, c, t, anos, y0) for c in cs] for t in taus])


def heatmap_ca(p: Parametros, aquecidos, cs, taus, anos: int = 10) -> np.ndarray:
    """Matriz [i_tau, j_c] de casos humanos médios (CA) em `anos` de intervenção."""
    H = np.empty((len(taus), len(cs)))
    for i, t in enumerate(taus):
        for j, c in enumerate(cs):
            H[i, j] = np.mean([continuar(m, p.com(c=c, tau=t), anos * 52)[0]["Ch"][-1]
                               for m in aquecidos])
    return H


def focal_vs_aleatoria(p: Parametros, aquecidos, orcamentos, anos: int = 10) -> dict:
    """
    Casos humanos e gatos infectados finais para castração aleatória e focal com o
    mesmo orçamento semanal. Retorna {estratégia: {"casos": (n_orc, n_rod),
    "I_final": (n_orc, n_rod), "castracoes": (n_orc, n_rod)}}.
    """
    out = {}
    for est in ("aleatoria", "focal"):
        casos, i_fin, cast = [], [], []
        for B in orcamentos:
            linha_c, linha_i, linha_k = [], [], []
            for m in aquecidos:
                serie, m2 = continuar(m, p, anos * 52, estrategia=est, orcamento=B)
                linha_c.append(serie["Ch"][-1])
                linha_i.append(serie["I"][-1])
                linha_k.append(m2.castracoes)
            casos.append(linha_c); i_fin.append(linha_i); cast.append(linha_k)
        out[est] = {"casos": np.array(casos, float), "I_final": np.array(i_fin, float),
                    "castracoes": np.array(cast, float)}
    return out


# -------------------------------------------------- calibração com dados

def beta_por_crescimento(p: Parametros, casos_ano1: float, casos_ano2: float) -> dict:
    """
    Estima beta a partir do crescimento anual das notificações humanas, supondo
    fase inicial (Sc ~ Nc) e casos humanos proporcionais aos gatos infectados:
        r = ln(casos2/casos1)/52 (por semana);  beta = r + gamma0 + mu + alpha.
    """
    r = np.log(casos_ano2 / casos_ano1) / 52.0
    beta = r + p.gamma0 + p.mu + p.alpha
    pp = p.com(beta=beta)
    return {"r_semanal": r, "r_anual": r * 52, "beta": beta, "R0": om.R0(pp),
            "c_crit": om.cobertura_critica_castracao(pp),
            "tau_crit": om.cobertura_critica_tratamento(pp),
            "tempo_duplicacao_anos": np.log(2) / (r * 52)}
