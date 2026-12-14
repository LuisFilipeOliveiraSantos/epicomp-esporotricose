"""Testes do modelo EDO: conservação, R0 e coberturas críticas."""
import numpy as np

from src.params import BASE
from src import ode_model as om


def test_humanos_conservados():
    t, Y = om.resolver_scipy(BASE)
    Nh = Y[:, om.SH] + Y[:, om.IH] + Y[:, om.RH]
    assert np.allclose(Nh, BASE.Nh0, rtol=1e-6)


def test_populacao_gatos_sem_doenca_estavel():
    p = BASE.com(Ic0=0.0)
    t, Y = om.resolver_scipy(p)
    Nc = Y[:, om.SC] + Y[:, om.IC] + Y[:, om.RC]
    assert np.allclose(Nc, p.Nc0, rtol=1e-6)


def test_R0_maior_que_um_gera_epidemia():
    assert om.R0(BASE) > 1
    t, Y = om.resolver_scipy(BASE)
    assert Y[:, om.IC].max() > 10 * BASE.Ic0


def test_castracao_critica_elimina():
    p = BASE.com(c=min(1.0, om.cobertura_critica_castracao(BASE) + 0.05))
    assert om.R0(p, com_intervencao=True) < 1
    t, Y = om.resolver_scipy(p)
    assert Y[-1, om.IC] < BASE.Ic0


def test_tratamento_critico_leva_R_a_um():
    tau = om.cobertura_critica_tratamento(BASE)
    assert np.isclose(om.R0(BASE.com(tau=tau), com_intervencao=True), 1.0)


def test_rk4_concorda_com_scipy():
    t, Y = om.integrar(BASE, 0.5, "rk4")
    _, Yr = om.resolver_scipy(BASE, t_eval=t, rtol=1e-10, atol=1e-10)
    assert np.max(np.abs(Y[:, om.IC] - Yr[:, om.IC])) < 1e-3


def test_ordens_de_convergencia():
    p = BASE.com(t_max=104.0)
    passos = np.array([4.0, 2.0, 1.0, 0.5])
    erros, _ = om.erro_numerico(p, passos)
    assert abs(om.ordem_convergencia(passos, erros["euler"]) - 1) < 0.3
    assert abs(om.ordem_convergencia(passos, erros["rk4"]) - 4) < 0.6
