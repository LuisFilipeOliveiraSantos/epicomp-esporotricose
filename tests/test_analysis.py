"""Testes das funções de análise."""
import numpy as np

from src import analysis as an


def test_box_counting_dimensoes_conhecidas():
    cheio = np.ones((100, 100), dtype=bool)
    linha = np.zeros((100, 100), dtype=bool)
    linha[50, :] = True
    assert abs(an.box_counting(cheio)[0] - 2) < 1e-9
    assert abs(an.box_counting(linha)[0] - 1) < 1e-9


def test_media_ic_contem_a_media():
    rng = np.random.default_rng(0)
    m, lo, hi = an.media_ic(rng.normal(5, 1, size=(30, 4)))
    assert np.all(lo < m) and np.all(m < hi)


def test_indice_agregacao():
    from src import ca_model as ca
    rng = np.random.default_rng(1)
    g = np.full((100, 100), ca.S, dtype=np.int8)
    g.flat[rng.choice(10000, 1000, replace=False)] = ca.I
    assert abs(an.indice_agregacao(g) - 1) < 0.15   # ao acaso
    g2 = np.full((100, 100), ca.S, dtype=np.int8)
    g2[:10, :] = ca.I                                # bloco compacto
    assert an.indice_agregacao(g2) > 5


def test_cenarios_edo_ordem_esperada():
    from src.params import BASE
    res = {k: v["casos"] for k, v in an.cenarios_edo(BASE).items()}
    assert res["nada"] > res["castração"] > res["ambos (50%+50%)"]
    assert res["nada"] > res["tratamento"]


def test_beta_por_crescimento_recupera_r():
    from src.params import BASE
    from src import ode_model as om
    est = an.beta_por_crescimento(BASE, 100, 100 * np.e)   # r = 1/ano
    assert abs(est["r_anual"] - 1) < 1e-12
    assert abs(om.R0(BASE.com(beta=est["beta"])) - est["R0"]) < 1e-12
