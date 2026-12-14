"""Testes do autômato celular."""
import numpy as np

from src.params import BASE
from src import ca_model as ca


def test_mesma_semente_mesmo_resultado():
    a, _ = ca.AutomatoCelular(BASE, seed=7).rodar(60)
    b, _ = ca.AutomatoCelular(BASE, seed=7).rodar(60)
    assert all(np.array_equal(a[k], b[k]) for k in a)


def test_ocupacao_estavel_sem_doenca():
    p = BASE.com(Ic0=0)
    s, _ = ca.AutomatoCelular(p, seed=1).rodar(300)
    N = s["S"] + s["I"] + s["R"]
    assert abs(N[-100:].mean() / p.K - p.ocupacao) < 0.02
    assert s["I"].max() == 0 and s["Ch"][-1] == 0


def test_sem_transmissao_infeccao_some():
    s, _ = ca.AutomatoCelular(BASE, seed=1, p_contato=0.0).rodar(300)
    assert s["I"][-1] == 0


def test_contagem_de_contatos():
    """Gato I macho inteiro alcança o anel 2; fêmea I só a vizinhança de Moore."""
    m = ca.AutomatoCelular(BASE.com(Ic0=0), seed=0)
    m.gato[:] = ca.VAZIO
    m.macho[:] = False
    m.gato[5, 5] = ca.I          # fêmea infectada
    m.gato[20, 20] = ca.I
    m.macho[20, 20] = True       # macho inteiro infectado
    k = m.contatos_infectados()
    assert k[5, 6] == 1 and k[5, 7] == 0          # fêmea: só raio 1
    assert k[20, 21] == 1 and k[20, 22] == 1      # macho: raio 2
    m.castrado[20, 20] = True                     # castrado volta a raio 1
    k = m.contatos_infectados()
    assert k[20, 22] == 0
    m.macho[5, 7] = True                          # suscetível macho inteiro alcança a fêmea
    m.gato[5, 7] = ca.S
    assert m.contatos_infectados()[5, 7] == 1


def test_castracao_por_cobertura():
    p = BASE.com(c=0.5)
    m = ca.AutomatoCelular(p, seed=2)
    m.rodar(50)
    frac = np.count_nonzero(m.castrado & (m.gato != ca.VAZIO)) / m.n_gatos()
    assert abs(frac - 0.5) < 0.01


def test_focal_castra_perto_dos_casos():
    p = BASE.com(Ic0=30, p_deteccao=1.0)
    m = ca.AutomatoCelular(p, seed=3, estrategia="focal", orcamento=20)
    m.passo()
    perto = ca._conv(m.detectado, np.ones((7, 7), dtype=np.int32)) > 0
    castrados = m.castrado & (m.gato != ca.VAZIO)
    assert castrados.sum() == 20
    assert (castrados & perto).sum() == 20
