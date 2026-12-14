"""
Modelo EDO da esporotricose: SIR felino com demografia + SIR humano
alimentado só pelos gatos (sem transmissão humano -> humano).

Gatos (B(Nc) = b*Nc ou b_vaga*(K - Nc), ver Parametros.natalidade):
    dSc/dt = B(Nc) - beta_eff*Sc*Ic/Nc - mu*Sc
    dIc/dt = beta_eff*Sc*Ic/Nc - (gamma + mu + alpha)*Ic
    dRc/dt = gamma*Ic - mu*Rc
Humanos:
    dSh/dt = -beta_h*Sh*Ic/Nc
    dIh/dt =  beta_h*Sh*Ic/Nc - gamma_h*Ih
    dRh/dt =  gamma_h*Ih
Acumulado de casos humanos (para contar o total de casos de cada cenário):
    dCh/dt =  beta_h*Sh*Ic/Nc

Castração com cobertura c:  beta_eff = beta*(1 - kappa*c)
Tratamento com cobertura tau: gamma = gamma0 + tau/T_trat
"""

import numpy as np
from scipy.integrate import solve_ivp

from .params import Parametros

# índices do vetor de estado
SC, IC, RC, SH, IH, RH, CH = range(7)
NOMES = ["Sc", "Ic", "Rc", "Sh", "Ih", "Rh", "Ch"]


def estado_inicial(p: Parametros) -> np.ndarray:
    """Vetor de estado inicial: gatos quase todos suscetíveis, humanos todos S."""
    return np.array([p.Nc0 - p.Ic0, p.Ic0, 0.0, p.Nh0, 0.0, 0.0, 0.0])


def nascimentos(Nc: float, p: Parametros) -> float:
    """Entrada de filhotes suscetíveis (ver Parametros.natalidade)."""
    if p.natalidade == "per_capita":
        return p.b * Nc
    if p.natalidade == "vagas":
        return p.b_vaga * (p.K - Nc)
    raise ValueError(f"natalidade desconhecida: {p.natalidade}")


def derivadas(t: float, y: np.ndarray, p: Parametros) -> np.ndarray:
    """Lado direito do sistema de EDOs (assinatura f(t, y) do solve_ivp)."""
    Sc, Ic, Rc, Sh, Ih, Rh, Ch = y
    Nc = Sc + Ic + Rc
    beta_eff = p.beta_eff
    gamma = p.gamma

    inf_gatos = beta_eff * Sc * Ic / Nc   # novas infecções felinas
    inf_hum = p.beta_h * Sh * Ic / Nc     # novas infecções humanas

    return np.array([
        nascimentos(Nc, p) - inf_gatos - p.mu * Sc,
        inf_gatos - (gamma + p.mu + p.alpha) * Ic,
        gamma * Ic - p.mu * Rc,
        -inf_hum,
        inf_hum - p.gamma_h * Ih,
        p.gamma_h * Ih,
        inf_hum,
    ])


def resolver_scipy(p: Parametros, t_eval=None, metodo="RK45", rtol=1e-8, atol=1e-8):
    """Resolve o sistema com scipy.integrate.solve_ivp. Retorna (t, Y) com Y[i, k]."""
    if t_eval is None:
        t_eval = np.arange(0.0, p.t_max + 1.0, 1.0)
    sol = solve_ivp(derivadas, (0.0, p.t_max), estado_inicial(p), method=metodo,
                    t_eval=t_eval, args=(p,), rtol=rtol, atol=atol)
    if not sol.success:
        raise RuntimeError(sol.message)
    return sol.t, sol.y.T


# --------------------------------------------------------------- R0 e c*

def R0(p: Parametros, com_intervencao: bool = False) -> float:
    """
    Número básico de reprodução entre gatos.

    Sem intervenção: R0 = beta / (gamma0 + mu + alpha).
    Com intervenção (número de reprodução de controle, Rc):
        R = beta*(1 - kappa*c) / (gamma0 + tau/T_trat + mu + alpha).
    """
    if com_intervencao:
        return p.beta_eff / (p.gamma + p.mu + p.alpha)
    return p.beta / (p.gamma0 + p.mu + p.alpha)


def cobertura_critica_castracao(p: Parametros) -> float:
    """
    Cobertura de castração que leva R abaixo de 1 (sem tratamento):
        beta*(1 - kappa*c)/(gamma0+mu+alpha) = 1  =>  c* = (1 - 1/R0)/kappa.
    Valor > 1 significa que só castração não basta para eliminar a doença.
    """
    r0 = R0(p)
    if r0 <= 1.0:
        return 0.0
    return (1.0 - 1.0 / r0) / p.kappa


def cobertura_critica_tratamento(p: Parametros) -> float:
    """
    Cobertura de tratamento que leva R abaixo de 1 (com a castração c de p):
        beta_eff = gamma0 + tau/T_trat + mu + alpha
        =>  tau* = T_trat*(beta_eff - gamma0 - mu - alpha).
    """
    return max(0.0, p.T_trat * (p.beta_eff - p.gamma0 - p.mu - p.alpha))


def prevalencia_endemica(p: Parametros) -> float:
    """
    Prevalência felina no equilíbrio endêmico, Ic*/Nc*, obtida integrando por
    200 anos (com natalidade "vagas" o sistema converge para o equilíbrio;
    com "per_capita" a razão Ic/Nc converge mesmo com Nc caindo).
    """
    t, Y = resolver_scipy(p.com(t_max=200 * 52.0), t_eval=[200 * 52.0])
    Sc, Ic, Rc = Y[-1, :3]
    return Ic / (Sc + Ic + Rc)
