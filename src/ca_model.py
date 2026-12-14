"""
Autômato celular (CA) da esporotricose felina no espaço urbano.

Grade lado x lado; cada célula é um domicílio com (no máximo) um gato e um humano.

Estados do gato: VAZIO, S, I, R. Atributos: macho (bool), castrado (bool).
Raio de circulação: 2 para macho inteiro, 1 para os demais (fêmeas e castrados).
Dois gatos têm contato se a distância de Chebyshev entre eles é <= max(r1, r2).

Regras a cada passo (1 semana), aplicadas de forma síncrona sobre o estado t:
  1. S -> I com prob. 1 - (1 - p)^k, k = gatos I ao alcance.
  2. Morte natural de qualquer gato com prob. mu (célula fica vazia).
  3. I -> morte pela doença com prob. alpha; I -> R com prob. gamma
     (gamma = gamma0 + tau/T_trat: o tratamento aumenta a recuperação).
  4. Célula vazia -> filhote S, não castrado, com prob. b_vaga.
  5. Humano S -> I com prob. p_h se há gato I na sua célula ou na vizinhança
     de Moore; humano I -> R com prob. gamma_h.
Depois das regras, o programa de castração age (ver `estrategia`).
"""

import numpy as np
from scipy.ndimage import convolve

from .params import Parametros, p_contato_equivalente

VAZIO, S, I, R = 0, 1, 2, 3
H_S, H_I, H_R = 0, 1, 2

# vizinhança de Moore (raio 1) sem o centro: 8 células
K_MOORE = np.ones((3, 3), dtype=np.int32)
K_MOORE[1, 1] = 0
# vizinhança de Moore com o centro (para o humano: gato na própria célula conta)
K_MOORE_C = np.ones((3, 3), dtype=np.int32)
# anel de distância exatamente 2: 16 células
K_ANEL2 = np.ones((5, 5), dtype=np.int32)
K_ANEL2[1:4, 1:4] = 0


def _conv(mascara: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Soma de vizinhos (bordas fechadas: fora da grade não há gatos)."""
    return convolve(mascara.astype(np.int32), kernel, mode="constant", cval=0)


class AutomatoCelular:
    """
    Parâmetros principais
    ---------------------
    p          : Parametros (usa beta, mu, alpha, gamma0, tau, T_trat, c, ...).
    seed       : semente do gerador aleatório.
    p_contato  : prob. de transmissão por contato; padrão = equivalente de campo
                 médio ao beta da EDO (params.p_contato_equivalente).
    estrategia : "cobertura" -> mantém a fração castrada em p.c (como na EDO);
                 "aleatoria" -> castra `orcamento` gatos inteiros por semana ao acaso;
                 "focal"     -> castra `orcamento` gatos por semana, primeiro os
                                que estão a até p.raio_focal de um caso detectado;
                                o que sobrar do orçamento vai para gatos ao acaso.
    inicio     : "aleatorio" (infectados iniciais espalhados) ou "centro"
                 (foco único no meio da grade).
    """

    def __init__(self, p: Parametros, seed: int = 0, p_contato: float | None = None,
                 estrategia: str = "cobertura", orcamento: int = 0, inicio: str = "aleatorio"):
        self.p = p
        self.rng = np.random.default_rng(seed)
        self.p_contato = p_contato_equivalente(p) if p_contato is None else p_contato
        self.estrategia = estrategia
        self.orcamento = int(orcamento)
        self.t = 0
        n = p.lado
        rng = self.rng

        # gatos
        ocupada = rng.random((n, n)) < p.ocupacao
        self.gato = np.where(ocupada, S, VAZIO).astype(np.int8)
        self.macho = rng.random((n, n)) < p.frac_machos
        self.castrado = np.zeros((n, n), dtype=bool)
        self.detectado = np.zeros((n, n), dtype=bool)

        # infectados iniciais
        n_inf = int(p.Ic0)
        if inicio == "centro":
            c0 = n // 2
            bloco = self.gato[c0 - 3:c0 + 4, c0 - 3:c0 + 4]
            bloco[bloco == VAZIO] = S
            idx = np.argwhere(self.gato == S)
            dist = np.abs(idx - c0).max(axis=1)
            escolhidos = idx[np.argsort(dist, kind="stable")[:n_inf]]
        else:
            idx = np.argwhere(self.gato == S)
            escolhidos = idx[rng.choice(len(idx), n_inf, replace=False)]
        self.gato[escolhidos[:, 0], escolhidos[:, 1]] = I

        # castração inicial (estratégia de cobertura)
        if estrategia == "cobertura" and p.c > 0:
            self._castrar_ao_acaso(int(round(p.c * self.n_gatos())))

        # humanos
        self.humano = np.full((n, n), H_S, dtype=np.int8)
        self.casos_humanos = 0
        self.castracoes = 0

    # ------------------------------------------------------------ utilidades
    def n_gatos(self) -> int:
        return int(np.count_nonzero(self.gato != VAZIO))

    def raio(self) -> np.ndarray:
        """Raio de circulação de cada célula (2 = macho inteiro)."""
        return np.where(self.macho & ~self.castrado, 2, 1)

    def contatos_infectados(self) -> np.ndarray:
        """k = número de gatos I ao alcance de cada célula."""
        inf = self.gato == I
        inf_raio2 = inf & self.macho & ~self.castrado
        k = _conv(inf, K_MOORE)
        anel_todos = _conv(inf, K_ANEL2)       # I no anel 2: contam se EU tenho raio 2
        anel_raio2 = _conv(inf_raio2, K_ANEL2)  # ...ou se o I tem raio 2
        return k + np.where(self.raio() == 2, anel_todos, anel_raio2)

    def _castrar_ao_acaso(self, quantidade: int, candidatos: np.ndarray | None = None) -> int:
        """Castra até `quantidade` gatos inteiros escolhidos ao acaso em `candidatos`."""
        if quantidade <= 0:
            return 0
        elegiveis = (self.gato != VAZIO) & ~self.castrado
        if candidatos is not None:
            elegiveis &= candidatos
        idx = np.flatnonzero(elegiveis)
        if len(idx) == 0:
            return 0
        escolhidos = self.rng.choice(idx, min(quantidade, len(idx)), replace=False)
        self.castrado.flat[escolhidos] = True
        return len(escolhidos)

    # ------------------------------------------------------------ dinâmica
    def passo(self):
        p, rng = self.p, self.rng
        g = self.gato
        u = rng.random(g.shape)

        # 1. infecção S -> I (usa o estado no início do passo)
        k = self.contatos_infectados()
        prob_inf = 1.0 - (1.0 - self.p_contato) ** k
        nova_inf = (g == S) & (u < prob_inf)

        # 2-3. mortes e recuperação (sorteio único u2 com faixas disjuntas)
        u2 = rng.random(g.shape)
        ocupada = g != VAZIO
        morte_nat = ocupada & (u2 < p.mu)
        eh_inf = g == I
        morte_doenca = eh_inf & ~morte_nat & (u2 < p.mu + p.alpha)
        recupera = eh_inf & ~morte_nat & ~morte_doenca & (u2 < p.mu + p.alpha + p.gamma)

        # 4. nascimentos em células vazias
        nasce = (g == VAZIO) & (rng.random(g.shape) < p.b_vaga)

        # 5. humanos (usa o estado dos gatos no início do passo)
        gato_inf_perto = _conv(eh_inf, K_MOORE_C) > 0
        h = self.humano
        uh = rng.random(h.shape)
        h_inf = (h == H_S) & gato_inf_perto & (uh < p.p_h)
        h_rec = (h == H_I) & (uh < p.gamma_h)

        # aplica tudo de uma vez (atualização síncrona)
        novo = g.copy()
        novo[nova_inf & ~morte_nat] = I
        novo[recupera] = R
        morre = morte_nat | morte_doenca
        novo[morre] = VAZIO
        novo[nasce] = S
        self.castrado[morre] = False
        self.detectado[morre | recupera] = False
        self.macho[nasce] = rng.random(np.count_nonzero(nasce)) < p.frac_machos
        self.castrado[nasce] = False
        self.gato = novo

        h[h_inf] = H_I
        h[h_rec] = H_R
        self.casos_humanos += int(np.count_nonzero(h_inf))

        # vigilância: casos detectados (usados na castração focal)
        inf_agora = self.gato == I
        self.detectado |= inf_agora & (rng.random(g.shape) < p.p_deteccao)
        self.detectado &= inf_agora

        # programa de castração
        self.castracoes += self._programa_castracao()
        self.t += 1

    def _programa_castracao(self) -> int:
        if self.estrategia == "cobertura":
            if self.p.c <= 0:
                return 0
            alvo = int(round(self.p.c * self.n_gatos()))
            atual = int(np.count_nonzero(self.castrado & (self.gato != VAZIO)))
            return self._castrar_ao_acaso(alvo - atual)
        if self.estrategia == "aleatoria":
            return self._castrar_ao_acaso(self.orcamento)
        if self.estrategia == "focal":
            r = self.p.raio_focal
            kernel = np.ones((2 * r + 1, 2 * r + 1), dtype=np.int32)
            anel = _conv(self.detectado, kernel) > 0
            feitas = self._castrar_ao_acaso(self.orcamento, candidatos=anel)
            return feitas + self._castrar_ao_acaso(self.orcamento - feitas)
        if self.estrategia == "nenhuma":
            return 0
        raise ValueError(f"estratégia desconhecida: {self.estrategia}")

    def iniciar_intervencao(self, p_novo: Parametros, estrategia: str = "cobertura",
                            orcamento: int = 0):
        """
        Troca os parâmetros e o programa de castração no meio da simulação
        (ex.: depois de aquecer até o equilíbrio endêmico). Zera os contadores
        de casos humanos e de castrações para medir só o período da intervenção.
        """
        self.p = p_novo
        self.estrategia = estrategia
        self.orcamento = int(orcamento)
        self.casos_humanos = 0
        self.castracoes = 0
        if estrategia == "cobertura":
            self.castracoes += self._programa_castracao()

    # ------------------------------------------------------------ execução
    def contagens(self) -> dict:
        g = self.gato
        return {
            "S": int(np.count_nonzero(g == S)),
            "I": int(np.count_nonzero(g == I)),
            "R": int(np.count_nonzero(g == R)),
            "Ih": int(np.count_nonzero(self.humano == H_I)),
            "Ch": self.casos_humanos,
            "castrados": int(np.count_nonzero(self.castrado & (g != VAZIO))),
        }

    def rodar(self, semanas: int | None = None, instantaneos=()):
        """
        Roda o CA por `semanas` (padrão: p.t_max). Retorna (serie, fotos):
        serie = dict de arrays por semana (S, I, R, Ih, Ch, castrados);
        fotos = {semana: cópia da grade de gatos} nas semanas pedidas.
        """
        semanas = int(self.p.t_max) if semanas is None else int(semanas)
        serie = {k: np.empty(semanas + 1, dtype=np.int64) for k in self.contagens()}
        fotos = {}
        for semana in range(semanas + 1):
            if semana > 0:
                self.passo()
            for k, v in self.contagens().items():
                serie[k][semana] = v
            if semana in instantaneos:
                fotos[semana] = self.gato.copy()
        return serie, fotos


def rodar_varias(p: Parametros, n_rodadas: int = 30, seed0: int = 0, **kw):
    """Roda o CA `n_rodadas` vezes (sementes seed0, seed0+1, ...). Retorna dict de matrizes."""
    resultados = None
    for r in range(n_rodadas):
        serie, _ = AutomatoCelular(p, seed=seed0 + r, **kw).rodar()
        if resultados is None:
            resultados = {k: np.empty((n_rodadas, len(v))) for k, v in serie.items()}
        for k, v in serie.items():
            resultados[k][r] = v
    return resultados
