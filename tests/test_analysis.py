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
