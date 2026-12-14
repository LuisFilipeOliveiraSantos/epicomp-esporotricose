"""
Parâmetros dos modelos de esporotricose felina (gato -> humano).

Unidade de tempo: SEMANAS.

Cada parâmetro tem a fonte ao lado. Quando não há dado direto na literatura,
o valor é marcado como HIPÓTESE; nesses casos a varredura de parâmetros
(notebook 05) mostra o efeito da incerteza.

Referências citadas (ver paper/referencias.bib):
  [Schubach2004]  Schubach TMP et al. Evaluation of an epidemic of sporotrichosis
                  in cats: 347 cases (1998-2001). JAVMA 224(10), 2004.
  [Pereira2010]   Pereira SA et al. Response to azolic antifungal agents for
                  treating feline sporotrichosis. Vet Rec 166, 2010.
  [Gremiao2017]   Gremião IDF et al. Zoonotic epidemic of sporotrichosis: cat to
                  human transmission. PLoS Pathog 13(1), 2017.
  [Gremiao2021]   Gremião IDF et al. Guideline for the management of feline
                  sporotrichosis caused by Sporothrix brasiliensis and literature
                  revision. Braz J Microbiol 52, 2021.
  [Orofino2017]   Orofino-Costa R et al. Sporotrichosis: an update on epidemiology,
                  etiopathogenesis, laboratory and clinical therapeutics.
                  An Bras Dermatol 92(5), 2017.
  [Hart1973]      Hart BL, Barrett RE. Effects of castration on fighting, roaming,
                  and urine spraying in adult male cats. JAVMA 163(3), 1973.
"""

from dataclasses import dataclass, replace

SEMANAS_POR_ANO = 52.0


@dataclass
class Parametros:
    # ------------------------------------------------------------------ gatos
    # Mortalidade natural: expectativa de vida de ~3 anos para gato
    # semidomiciliado (acesso livre à rua). HIPÓTESE apoiada no consenso de que
    # gatos de rua vivem bem menos que os domiciliados (2-5 anos).
    mu: float = 1.0 / (3.0 * SEMANAS_POR_ANO)

    # Natalidade per capita: igual a mu -> população de gatos estável sem doença.
    # HIPÓTESE de modelagem (população em equilíbrio demográfico).
    b: float = 1.0 / (3.0 * SEMANAS_POR_ANO)

    # Forma dos nascimentos na EDO:
    #   "per_capita": b*Nc (forma clássica). Com b = mu a população cai sempre
    #                 que há óbitos pela doença: dNc/dt = -alpha*Ic.
    #   "vagas":      b_vaga*(K - Nc), K = capacidade (células da grade). É a
    #                 regra do autômato celular (filhote nasce em célula vazia)
    #                 e dá um equilíbrio endêmico bem definido.
    natalidade: str = "vagas"

    # Taxa de transmissão gato-gato (por semana). Escolhida para R0 ~ 1,9.
    # HIPÓTESE; o notebook 05 estima beta a partir do crescimento das
    # notificações em PE e a varredura cobre a incerteza.
    beta: float = 0.06

    # Remissão espontânea sem tratamento: rara [Schubach2004, Gremiao2021].
    # Valor numérico é HIPÓTESE (~4 anos em média para remissão espontânea).
    gamma0: float = 0.005

    # Mortalidade pela doença (inclui eutanásia) em gatos não tratados.
    # A doença sem tratamento progride com frequência para forma disseminada
    # e óbito [Schubach2004]. Valor: sobrevida média de ~1 ano doente. HIPÓTESE.
    alpha: float = 0.02

    # Duração do tratamento com itraconazol até a cura clínica: em geral vários
    # meses, frequentemente 4-9 meses [Pereira2010, Gremiao2021].
    # Usamos 26 semanas (~6 meses).
    T_trat: float = 26.0

    # Cobertura de tratamento tau em [0, 1]: fração dos gatos doentes que recebe
    # tratamento. Taxa de recuperação efetiva: gamma = gamma0 + tau / T_trat.
    tau: float = 0.0

    # Cobertura de castração c em [0, 1].
    c: float = 0.0

    # Eficácia da castração em reduzir a transmissão (brigas, arranhaduras e
    # circulação). A castração reduz brigas e deslocamentos na maioria dos
    # machos [Hart1973]. kappa = 0,6 também é a redução de contatos do autômato
    # celular quando todos os machos passam de raio 2 para raio 1 (ver
    # contatos_medios_ca). HIPÓTESE.
    kappa: float = 0.6

    # ---------------------------------------------------------------- humanos
    # Transmissão gato -> humano (por semana, multiplicada pela prevalência
    # felina Ic/Nc). HIPÓTESE, ajustada para ~10 casos/ano por 10 mil
    # habitantes em fase endêmica; só a comparação entre cenários importa.
    beta_h: float = 0.0001

    # Recuperação humana: tratamento com itraconazol por 3-6 meses
    # [Orofino2017]. Usamos ~4 meses = 16 semanas.
    gamma_h: float = 1.0 / 16.0

    # ------------------------------------------------- condições iniciais
    Nc0: float = 7000.0     # gatos (= ocupação de 70% da grade 100x100 do CA)
    Ic0: float = 10.0       # gatos infectados no início
    Nh0: float = 10000.0    # humanos (1 por célula da grade do CA)

    # ------------------------------------------------------ horizonte
    t_max: float = 10 * SEMANAS_POR_ANO  # 10 anos

    # ------------------------------------------- específicos do autômato
    lado: int = 100                 # grade lado x lado
    ocupacao: float = 0.7           # fração inicial de células com gato
    frac_machos: float = 0.5        # razão sexual
    # Probabilidade de detecção semanal de um gato doente (usada na castração
    # focal: o programa só "vê" casos notificados). HIPÓTESE.
    p_deteccao: float = 0.1
    # Raio do anel de castração ao redor de um caso detectado. HIPÓTESE.
    raio_focal: int = 3

    # ------------------------------------------------------------- derivados
    @property
    def gamma(self) -> float:
        """Taxa de recuperação dos gatos com cobertura de tratamento tau."""
        return self.gamma0 + self.tau / self.T_trat

    @property
    def K(self) -> float:
        """Capacidade de suporte: número de domicílios (células da grade)."""
        return float(self.lado * self.lado)

    @property
    def b_vaga(self) -> float:
        """
        Probabilidade semanal de um domicílio vazio receber um filhote, escolhida
        para que a ocupação de equilíbrio sem doença seja `ocupacao`:
            b_vaga*(K - N) = mu*N  =>  b_vaga = mu*ocupacao/(1 - ocupacao).
        """
        return self.mu * self.ocupacao / (1.0 - self.ocupacao)

    @property
    def p_h(self) -> float:
        """
        Probabilidade semanal de o humano do CA se infectar quando há gato
        infectado na sua célula ou na vizinhança de Moore (9 células).
        Equivalente de campo médio ao beta_h da EDO: com prevalência felina
        baixa, P(algum I nas 9 células) ~ 9*ocupacao*prevalencia, então
        p_h * 9*ocupacao*prev = beta_h*prev  =>  p_h = beta_h/(9*ocupacao).
        """
        return self.beta_h / (9.0 * self.ocupacao)

    @property
    def beta_eff(self) -> float:
        """Transmissão efetiva com cobertura de castração c."""
        return self.beta * (1.0 - self.kappa * self.c)

    def com(self, **kw) -> "Parametros":
        """Cópia com alguns parâmetros alterados: p.com(c=0.5, tau=0.3)."""
        return replace(self, **kw)


def contatos_medios_ca(ocupacao: float, frac_machos_inteiros: float) -> float:
    """
    Número médio de gatos ao alcance de um gato no autômato celular.

    Dois gatos têm contato se a distância de Chebyshev entre eles é <= max(r1, r2),
    com r = 2 para macho inteiro e r = 1 para os demais. Vizinhança de raio 1
    tem 8 células; o anel de distância 2 tem mais 16.
    """
    m = frac_machos_inteiros
    p_par_raio2 = 1.0 - (1.0 - m) ** 2
    return ocupacao * (8.0 + 16.0 * p_par_raio2)


def p_contato_equivalente(p: Parametros) -> float:
    """
    Probabilidade de transmissão por contato no CA equivalente ao beta da EDO
    (aproximação de campo médio): beta ~ p_contato * contatos médios, sem castração.
    """
    k = contatos_medios_ca(p.ocupacao, p.frac_machos)
    return p.beta / k


BASE = Parametros()
