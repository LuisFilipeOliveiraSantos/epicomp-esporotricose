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


def resolver_scipy(p: Parametros, t_eval=None, metodo="RK45", rtol=1e-8, atol=1e-8, y0=None):
    """
    Resolve o sistema com scipy.integrate.solve_ivp. Retorna (t, Y) com Y[i, k].
    y0: estado inicial (padrão: estado_inicial(p)).
    """
    if t_eval is None:
        t_eval = np.arange(0.0, p.t_max + 1.0, 1.0)
    y0 = estado_inicial(p) if y0 is None else np.asarray(y0, dtype=float)
    sol = solve_ivp(derivadas, (0.0, p.t_max), y0, method=metodo,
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


# ---------------------------------------------- integradores próprios

def passo_euler(f, t, y, h, p):
    """Um passo do método de Euler explícito (ordem 1)."""
    return y + h * f(t, y, p)


def passo_rk4(f, t, y, h, p):
    """Um passo do Runge-Kutta clássico de 4ª ordem."""
    k1 = f(t, y, p)
    k2 = f(t + h / 2, y + h / 2 * k1, p)
    k3 = f(t + h / 2, y + h / 2 * k2, p)
    k4 = f(t + h, y + h * k3, p)
    return y + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)


def integrar(p: Parametros, h: float, metodo: str = "rk4"):
    """
    Integra o sistema com passo fixo h (em semanas) por Euler ou RK4.
    Retorna (t, Y) com Y[i, k] = variável k no tempo t[i].
    """
    passo = {"euler": passo_euler, "rk4": passo_rk4}[metodo]
    n = int(round(p.t_max / h))
    t = np.linspace(0.0, n * h, n + 1)
    Y = np.empty((n + 1, 7))
    Y[0] = estado_inicial(p)
    for i in range(n):
        Y[i + 1] = passo(derivadas, t[i], Y[i], h, p)
    return t, Y


def erro_numerico(p: Parametros, passos, var: int = IC):
    """
    Erro máximo (norma infinito, nos tempos inteiros) de Euler, RK4 e
    solve_ivp(RK45, tolerância padrão) contra uma solução de referência
    (solve_ivp DOP853 com rtol=1e-12). Os passos h devem ser inteiros
    (h >= 1) ou divisores de 1 semana (h = 1/2, 1/4, ...).

    Retorna dict {método: array de erros por passo h} e o tempo de cada método.
    """
    import time

    t_ref = np.arange(0.0, p.t_max + 1.0, 1.0)
    _, Y_ref = resolver_scipy(p, t_eval=t_ref, metodo="DOP853", rtol=1e-12, atol=1e-10)
    ref = Y_ref[:, var]

    erros = {"euler": [], "rk4": []}
    tempos = {"euler": [], "rk4": []}
    for h in passos:
        for m in ("euler", "rk4"):
            t0 = time.perf_counter()
            t, Y = integrar(p, h, m)
            tempos[m].append(time.perf_counter() - t0)
            # compara só nos tempos comuns às duas malhas (sem interpolar, para
            # não misturar erro de interpolação com erro do método)
            if h >= 1:
                passo_ref = int(round(h))
                erro = np.abs(Y[:, var] - ref[::passo_ref][: len(t)])
            else:
                passo_num = int(round(1 / h))
                erro = np.abs(Y[::passo_num, var] - ref)
            erros[m].append(np.max(erro))

    t0 = time.perf_counter()
    _, Y_s = resolver_scipy(p, t_eval=t_ref, rtol=1e-3, atol=1e-6)
    tempos["solve_ivp"] = time.perf_counter() - t0
    erros["solve_ivp"] = np.max(np.abs(Y_s[:, var] - ref))

    return {k: np.asarray(v) for k, v in erros.items()}, tempos


def ordem_convergencia(passos, erros) -> float:
    """Inclinação do ajuste log(erro) x log(h): ~1 para Euler, ~4 para RK4."""
    return float(np.polyfit(np.log(passos), np.log(erros), 1)[0])


def estado_endemico(p: Parametros, anos: float = 200.0) -> np.ndarray:
    """
    Estado de equilíbrio endêmico (sem intervenção), obtido integrando por
    `anos`. Os humanos são reiniciados todos suscetíveis e o acumulado Ch zerado,
    para medir só os casos do período de intervenção que vem depois.
    """
    _, Y = resolver_scipy(p.com(c=0.0, tau=0.0, t_max=anos * 52.0),
                          t_eval=[anos * 52.0], rtol=1e-10, atol=1e-10)
    y = Y[-1].copy()
    y[SH], y[IH], y[RH], y[CH] = p.Nh0, 0.0, 0.0, 0.0
    return y
