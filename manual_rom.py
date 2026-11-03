"""
Página "Manual" da interface: o que acontece em cada etapa, as formulações matemáticas, o glossário
de todos os parâmetros (os mesmos textos das dicas "?", de rom_ajuda.py) e as referências.
"""

import pandas as pd
import streamlit as st

from rom_ajuda import AJUDA, TERMOS_LOG

REFERENCIAS = [
    ("LHS", "McKay, M. D.; Beckman, R. J.; Conover, W. J. (1979). A comparison of three methods for selecting values "
            "of input variables in the analysis of output from a computer code. *Technometrics*, 21(2), 239–245."),
    ("Monte Carlo", "Metropolis, N.; Ulam, S. (1949). The Monte Carlo method. *Journal of the American Statistical "
                    "Association*, 44(247), 335–341."),
    ("Autoencoder", "Hinton, G. E.; Salakhutdinov, R. R. (2006). Reducing the dimensionality of data with neural "
                    "networks. *Science*, 313(5786), 504–507."),
    ("Aprendizado profundo", "Goodfellow, I.; Bengio, Y.; Courville, A. (2016). *Deep Learning*. MIT Press."),
    ("ROM de reservatório (redes)", "Jin, Z. L.; Liu, Y.; Durlofsky, L. J. (2020). Deep-learning-based surrogate model "
                                    "for reservoir simulation with time-varying well controls. *Journal of Petroleum "
                                    "Science and Engineering*, 192, 107273."),
    ("POD (snapshots)", "Sirovich, L. (1987). Turbulence and the dynamics of coherent structures. Part I: coherent "
                        "structures. *Quarterly of Applied Mathematics*, 45(3), 561–571."),
    ("POD", "Holmes, P.; Lumley, J. L.; Berkooz, G. (1996). *Turbulence, Coherent Structures, Dynamical Systems and "
            "Symmetry*. Cambridge University Press."),
    ("POD em reservatórios", "Cardoso, M. A.; Durlofsky, L. J.; Sarma, P. (2009). Development and application of "
                             "reduced-order modeling procedures for subsurface flow simulation. *International "
                             "Journal for Numerical Methods in Engineering*, 77(9), 1322–1350."),
    ("PINN", "Raissi, M.; Perdikaris, P.; Karniadakis, G. E. (2019). Physics-informed neural networks: a deep learning "
             "framework for solving forward and inverse problems involving nonlinear partial differential equations. "
             "*Journal of Computational Physics*, 378, 686–707."),
    ("Física + ML", "Karniadakis, G. E. et al. (2021). Physics-informed machine learning. *Nature Reviews Physics*, "
                    "3, 422–440."),
    ("Escoamento em meios porosos", "Aziz, K.; Settari, A. (1979). *Petroleum Reservoir Simulation*. Applied Science "
                                    "Publishers."),
    ("Escoamento em meios porosos", "Bear, J. (1972). *Dynamics of Fluids in Porous Media*. American Elsevier."),
    ("Kozeny–Carman", "Carman, P. C. (1937). Fluid flow through granular beds. *Transactions of the Institution of "
                      "Chemical Engineers*, 15, 150–166."),
    ("Histerese (gás aprisionado)", "Land, C. S. (1968). Calculation of imbibition relative permeability for two- and "
                                    "three-phase flow from rock properties. *SPE Journal*, 8(2), 149–156."),
    ("Simulador", "Computer Modelling Group. *GEM — Compositional & Unconventional Reservoir Simulator: User Guide*. "
                  "CMG Ltd. (use a versão instalada; palavras-chave *OUTSRF, *TRANSF, *MOD, *INCLUDE)."),
    ("Sobol", "Sobol', I. M. (2001). Global sensitivity indices for nonlinear mathematical models and their Monte "
              "Carlo estimates. *Mathematics and Computers in Simulation*, 55(1–3), 271–280."),
    ("Estimador S1", "Saltelli, A. et al. (2010). Variance based sensitivity analysis of model output. Design and "
                     "estimator for the total sensitivity index. *Computer Physics Communications*, 181(2), 259–270."),
    ("Estimador ST", "Jansen, M. J. W. (1999). Analysis of variance designs for model output. *Computer Physics "
                     "Communications*, 117(1–2), 35–43."),
    ("Sensibilidade global", "Saltelli, A. et al. (2008). *Global Sensitivity Analysis: The Primer*. Wiley."),
    ("Critério IPCC", "IPCC (2005). *Special Report on Carbon Dioxide Capture and Storage*. Metz, B. et al. (eds.). "
                      "Cambridge University Press (cap. 5: retenção > 99% em 100 anos)."),
    ("Risco em CCS (NRAP)", "Pawar, R. J. et al. (2016). The National Risk Assessment Partnership's integrated "
                            "assessment model for carbon storage: a tool to support decision making amidst "
                            "uncertainty. *International Journal of Greenhouse Gas Control*, 52, 175–189."),
    ("Percentis P10/P90", "Society of Petroleum Engineers (2018). *Petroleum Resources Management System (PRMS)*."),
    ("Adam", "Kingma, D. P.; Ba, J. (2015). Adam: a method for stochastic optimization. *ICLR*."),
    ("AdamW", "Loshchilov, I.; Hutter, F. (2019). Decoupled weight decay regularization. *ICLR*."),
    ("Taxa em cosseno", "Loshchilov, I.; Hutter, F. (2017). SGDR: stochastic gradient descent with warm restarts. *ICLR*."),
    ("Recorte do gradiente", "Pascanu, R.; Mikolov, T.; Bengio, Y. (2013). On the difficulty of training recurrent "
                             "neural networks. *ICML*."),
    ("Parada antecipada", "Prechelt, L. (1998). Early stopping — but when? In: *Neural Networks: Tricks of the Trade*, "
                          "Springer, LNCS 1524, 55–69."),
    ("GroupNorm", "Wu, Y.; He, K. (2018). Group normalization. *ECCV*."),
    ("GELU", "Hendrycks, D.; Gimpel, K. (2016). Gaussian error linear units (GELUs). arXiv:1606.08415."),
]


def _visao_geral():
    st.markdown(r"""
### O que é este programa

Um **modelo de ordem reduzida (ROM)** substitui o simulador CMG GEM por um modelo que responde em
milissegundos. Assim dá para avaliar milhares de cenários incertos (Monte Carlo) e quantificar o risco do
armazenamento de CO₂: quanto fica retido, com que probabilidade a pluma atinge uma falha, quais incertezas
mais importam.

### Fluxo

| Página | O que faz | Entrada | Saída |
|---|---|---|---|
| 1 · DoE | Escolhe os cenários a simular (Hipercubo Latino) | deck `.dat` + `*INCLUDE` | plano `.xlsx` + um `.dat` por cenário |
| 2 · .sr3 | Recebe os resultados do CMG (ou gera sintéticos) | `.sr3` de cada cenário | — |
| 3 · Treino | Aprende o ROM com dados + física | `.sr3`, plano, deck | `.pt` (o ROM) |
| 4 · Monte Carlo | Avalia milhares de cenários no ROM | `.pt` | `.xlsx` de risco + mapas `.npz` |

**Exemplo:** 6 incertezas → 72 simulações no CMG (horas ou dias) → treino do ROM (10 min a horas) →
2000 cenários no Monte Carlo (minutos).

### Convenções

- **Blocos ativos**: os blocos com `ICSTPS > 0` no `.sr3` (os que o CMG simula). No UNISIM-IV são 72.708 de 533.403.
- **Unidades normalizadas**: o ROM trabalha com cada propriedade dividida por uma escala (1 para saturações;
  o percentil 99 de |valor| para a pressão), para que todas tenham ordem de grandeza 1.
- **Regime**: instantes com dados do CMG são `calibrado_dados`; depois do fim deles, `extrapolado_fisica`.
""")


def _etapa_doe():
    st.markdown(r"""
### Objetivo
Escolher **poucos** cenários que cubram bem o espaço das incertezas, porque cada um custa uma simulação no CMG.

### Hipercubo Latino (LHS)
Cada incerteza é dividida em $N$ faixas de igual probabilidade, e cada faixa recebe exatamente uma amostra.
Para a amostra $i$ e a incerteza $j$:

$$
u_{ij} = \frac{\pi_j(i) - U_{ij}}{N}, \qquad x_{ij} = F_j^{-1}(u_{ij})
$$

em que $\pi_j$ é uma permutação aleatória de $1..N$, $U_{ij}\sim\mathcal{U}(0,1)$ e $F_j^{-1}$ é a inversa da
distribuição acumulada da incerteza $j$ (McKay et al., 1979). Comparado ao sorteio puramente aleatório, o LHS
cobre cada eixo de forma uniforme com o mesmo número de amostras.

**Distribuições disponíveis:**

| Distribuição | Parâmetros | Transformação |
|---|---|---|
| uniform | low, high | $x = a + u(b-a)$ |
| loguniform | low > 0, high | $x = 10^{\log_{10}a + u(\log_{10}b - \log_{10}a)}$ |
| normal | mean, std (low/high opcionais) | $x = \mu + \sigma\,\Phi^{-1}(u)$, truncada |
| triangular | low, mode, high | inversa da triangular |
| discrete | values | valor da faixa de $u$ |

**Exemplo:** `TRANSF_Fault_41` loguniform entre $10^{-4}$ e $1$: metade das amostras abaixo de $10^{-2}$ (uma
falha quase selante é tão provável quanto uma aberta). Com uniform, 99% delas ficariam acima de $10^{-2}$.

### Tamanho do DoE
$$
N_{treino} = d \times f, \qquad N_{val} = \max\left(5,\ \lceil f_{val}\,N_{treino}\rceil\right)
$$
com $d$ incertezas e $f$ = 5, 10 ou 15 (complexidade). Os cenários de **validação cega** vêm de um LHS
independente e nunca entram no treino: medem o erro real do ROM.

### O que muda em cada `.dat`
- **transf**: troca o multiplicador da falha na palavra `TRANSF`;
- **mult_array**: acrescenta `*MOD` multiplicando POR ou PERMI/J/K em todos os blocos;
- **taxa_injecao**: escala as metas `STG`/`STW` (`*OPERATE`, `*TARGET`, `*ALTER`) dos injetores;
- sempre: `*OUTSRF *GRID` com os mapas pedidos e `*WSRF *GRID *TIME` (um mapa por cartão de tempo);
- opcional: cartões `*DATE` extras para estender o horizonte.
""")


def _etapa_sr3():
    st.markdown(r"""
### O arquivo `.sr3`
É o resultado do CMG em formato HDF5. O programa lê:

- `General/MasterTimeTable`: índice, dias e data de cada passo de tempo;
- `SpatialProperties/<passo>/GRID`: `ICSTPS` (blocos ativos), `BLOCKSIZE` (dx, dy, dz) e `BLOCKDEPTH`;
- `SpatialProperties/<passo>/<PROP>`: os mapas (só blocos ativos, na ordem natural do CMG: I mais rápido);
- `TimeSeries/{WELLS, GROUPS, SECTORS, LAYERS}`: as séries (por exemplo `GASCOMMOL(1)` = mols de CO₂ na fase gás).

### Sintéticos
Arquivos com a mesma estrutura, gerados a partir do plano: pluma de CO₂ ao redor das perfurações dos
injetores, retenção nas falhas conforme o `TRANSF` sorteado, sobrepressão e inventários com balanço de massa
fechado. Servem para **testar** treino, Monte Carlo e gráficos; não são simulação.
""")


def _etapa_treino():
    st.markdown(r"""
### Arquitetura
Um mapa 3D $\mathbf{x}$ (canais × blocos) é comprimido em um vetor curto $\mathbf{z}$. Um **Surrogate** aprende
$\mathbf{z}$ a partir das incertezas e do tempo, e um **decodificador** reconstrói o mapa:

$$
\hat{\mathbf{z}}(t) = f_\theta\!\left(\hat{\mathbf{p}},\ \hat t,\ \frac{\ln(1+\hat t\,r)}{\ln(1+r)}\right),
\qquad \hat{\mathbf{x}}(t) = D(\hat{\mathbf{z}}(t))
$$

com $\hat{\mathbf p}$ as incertezas em $[0,1]$ (em $\log_{10}$ as loguniformes), $\hat t = t/T_{total}$ e
$r = T_{total}/T_{dados}$. O termo logarítmico mantém o período com dados ocupando boa parte da escala de entrada
quando a física vai muito além dele.

#### Autoencoder 3D (não linear)
Codificador: convoluções 3D com passo 2 + GroupNorm (Wu & He, 2018) + GELU (Hendrycks & Gimpel, 2016), e uma
camada linear até $\mathbf z$. Decodificador: o caminho inverso com convoluções transpostas (Hinton &
Salakhutdinov, 2006; Jin et al., 2020). A saída respeita limites físicos por construção:

$$
S_w + S_o + S_g = 1 \;(\text{softmax})
$$
$$
k_r,\ x_{CO_2} \in [0,1]\;(\text{sigmoide}),\qquad P > 0\;(\text{softplus})
$$

#### POD (linear)
Para cada canal, com os $n_s$ snapshots de treino em uma matriz $X$ ($n_s \times n_a$, blocos ativos):

$$
\tilde X = X - \mathbf 1\bar{\mathbf x}^T,\qquad \tilde X\tilde X^T = V\Lambda V^T,\qquad
\Phi = \tilde X^T V \Lambda^{-1/2}
$$

(método dos snapshots: a decomposição é de uma matriz $n_s \times n_s$, muito menor que $n_a \times n_a$;
Sirovich, 1987). Mantêm-se os $r$ primeiros modos com $\sum_{i\le r}\lambda_i / \sum_i\lambda_i \ge \eta$
(energia retida). Coeficientes e reconstrução:

$$
\mathbf a = \Phi^T(\mathbf x - \bar{\mathbf x}),\qquad \hat{\mathbf x} = \bar{\mathbf x} + \Phi\,\mathbf a,
\qquad \mathbf z = \mathbf a/\sqrt{n_a}.
$$

Como $\Phi$ é ortonormal, $\lVert\hat{\mathbf z}-\mathbf z\rVert^2$ é exatamente o erro quadrático médio do
campo por bloco: o treino nem precisa reconstruir o 3D. Mais rápido, mas linear: frentes abruptas pedem mais
modos (Cardoso et al., 2009).

### Perda total

$$
\mathcal L = w_r\mathcal L_{recon} + w_s\mathcal L_{surrogate} + w_i\mathcal L_{inv} + w_z\mathcal L_{lat}
+ w_{pinn}(e)\,\mathcal L_{pinn}
$$

| Termo | Fórmula | O que mede |
|---|---|---|
| $\mathcal L_{recon}$ | $\frac{1}{N_aBC}\sum_{ativos}(D(E(\mathbf x))-\mathbf x)^2$ | reconstrução do autoencoder |
| $\mathcal L_{surrogate}$ | $\frac{1}{N_aBC}\sum_{ativos}(D(\hat{\mathbf z})-\mathbf x)^2$ | o mapa do caminho usado no Monte Carlo |
| $\mathcal L_{inv}$ | $\text{MSE}(\hat{\mathbf s}_{enc},\mathbf s) + \text{MSE}(\hat{\mathbf s}_{sur},\mathbf s)$ | séries de CO₂ (normalizadas) |
| $\mathcal L_{lat}$ | $\text{MSE}(\hat{\mathbf z}, E(\mathbf x))$ | consistência dos dois caminhos |
| $\mathcal L_{pinn}$ | ver abaixo | física |

O peso da física sobe em rampa depois de $a$ épocas de aquecimento:
$w_{pinn}(e) = 0$ se $e < a$, senão $w\cdot\min\!\left(1, \frac{e-a+1}{a}\right)$.

### Física (PINN)
Em vez de só ajustar dados, o modelo é penalizado quando viola equações (Raissi et al., 2019; Karniadakis et al., 2021).

**Massa de CO₂ por bloco** (Aziz & Settari, 1979; Bear, 1972), com $p \in \{g, o, w\}$:

$$
\frac{\partial}{\partial t}\Big[\phi\sum_p \rho_p S_p x_p\Big] + \nabla\cdot\Big(\sum_p \rho_p x_p \mathbf u_p\Big) = 0,
\qquad \mathbf u_p = -\frac{k\,k_{rp}}{\mu_p}\left(\nabla P - \rho_p g \nabla D\right)
$$

$\partial/\partial t$ por diferença central em $t \pm 30$ dias, $\nabla$ por diferenças centrais com o
$dx, dy, dz$ real de cada bloco; blocos com poço ficam de fora (os poços são fonte). O resíduo é relativo:
$\sum R^2 / \sum\left[(\partial m/\partial t)^2 + (\nabla\cdot F)^2\right]$. Só tem sentido com $\rho_p$,
$k_{rp}$, $\mu_p$ e $x_p$ na saída (opção *PDE de campo* automática).

**Outros termos de campo** (quando os canais existem):
porosidade $\phi = \phi_0 - \Delta\phi$; Kozeny–Carman
$k = k_0\left(\frac{\phi}{\phi_0}\right)^3\left(\frac{1-\phi_0}{1-\phi}\right)^2$ (Carman, 1937);
histerese $S_{gr}^{hys} \le S_g$ (Land, 1968).

**Física das séries** (barata, em todo passo):

- balanço global: $\big[M_{ret}(t)-M_{ret}(0)\big] - \big[M_{inj}(t) - M_{prod}(t)\big] = 0$;
- acumulados não decrescentes: penalidade $\text{ReLU}(-\,dM/dt)^2$ para injetado e produzido;
- operação depois dos dados: taxa $\frac{M(t+\Delta t)-M(t-\Delta t)}{2\Delta t}$ igual à do fim dos dados
  (*manter*) ou zero (*fechados*).

### Pontos de colocação
A cada lote, $N_{col}$ cenários de incertezas e instantes são sorteados, parte deles depois do fim dos
`.sr3`. Neles não há dado do CMG: só a física acima entra na perda. É o que restringe o ROM além do horizonte
simulado e entre os cenários do DoE.

**Exemplo** (sintético, dados até 2030, avaliação em 2045): erro do CO₂ injetado de 10% com colocação contra 32%
sem; desbalanço de massa de 2% contra 624%.

### Otimização e escolha do modelo
- AdamW (Loshchilov & Hutter, 2019), taxa em cosseno $\eta_e = \frac{\eta_0}{2}\left(1+\cos\frac{\pi e}{E}\right)$
  (Loshchilov & Hutter, 2017), gradiente recortado em norma 5 (Pascanu et al., 2013).
- A cada época, a perda na **validação cega** escolhe o melhor checkpoint (só depois que a física atinge o
  peso total) e aciona a **parada antecipada** após $N$ épocas sem melhora (Prechelt, 1998).
- Métrica final por canal: $\text{RMSE}_c = s_c\sqrt{\frac{1}{N_s N_a}\sum(\hat x - x)^2}$, em unidades físicas.

### Desempenho
- **PDE de campo automática**: sem os canais de fluido ela não aprende e custa 2 decodificações extras por amostra
  (o passo fica ~4,8× mais lento na malha do UNISIM).
- **Cache**: os blocos ativos lidos ficam na memória (float16 escalado por canal).
- **GPU/Colab**: a convolução 3D fica de 20 a 50× mais rápida.
- **Salvamento automático**: estado completo a cada época; uma interrupção perde no máximo uma época.
""")
    st.markdown("#### Como ler uma linha do log do treino")
    st.code("Época 009/30 | treino=0.03048 | validação=0.00840 | 42 s | recon=0.0005 surrogate_campo=0.0003 "
            "inventario=0.0004 latente=0.0395 pinn=0.0002 | PINN[col_balanco_massa=0.00021 col_acumulado_crescente=0]",
            language=None)
    st.table(pd.DataFrame(TERMOS_LOG, columns=["Trecho", "Significado"]), hide_index=True)
    st.markdown(r"""
**Observações:**
- Os termos depois de `| 42 s |` são do **último lote** da época, não médias; por isso oscilam de uma época
  para outra.
- `treino` é maior que `validação` porque é a média da época inteira (os primeiros lotes, piores, entram
  na conta), inclui a física e usa lotes de 2 snapshots (ruidosos). A validação é medida no fim da época,
  sem a física.
- A perda do último lote nesse exemplo é
  $1(0{,}0005) + 1(0{,}0003) + 1(0{,}0004) + 0{,}1(0{,}0395) + w_{pinn}(0{,}0002) \approx 0{,}0052$.
""")


def _etapa_mc():
    st.markdown(r"""
### Amostragem
$N$ cenários por LHS nas mesmas distribuições do DoE (semente própria), avaliados no ROM em cada instante
$t_k$ (passo em anos, até o horizonte da física).

### Percentis
Em cada instante, $P_{q}$ é o percentil $q$ das $N$ realizações: **P10** = valor abaixo do qual estão 10% das
realizações, **P50** = mediana, **P90** = 90% abaixo. *Atenção:* na convenção de reservas (SPE-PRMS) "P90" é o
valor *excedido* com 90% de probabilidade, ou seja, o P10 daqui.

### Retenção (critério do IPCC)
$$
R(t) = \frac{M_{ret}(t)}{M_{ret}(0) + M_{inj}(t) - M_{prod}(t)}, \qquad
P\big(R(t) \ge R_{meta}\big) = \frac{1}{N}\sum_{n=1}^{N} \mathbb 1\big[R_n(t) \ge R_{meta}\big]
$$
O IPCC (2005) considera provável uma retenção acima de 99% em 100 anos em reservatórios bem escolhidos e geridos.

### Probabilidade de excedência
$$
P_{exc}(t) = \frac{1}{N}\sum_{n=1}^{N}\mathbb 1\big[y_n(t) > y_{lim}\big]
$$
com $y$ uma série (critério *serie*) ou, no critério *pluma*, $y_n(t) = \max_{b\,\in\,\text{zona}} S_{g,b}$
(algum bloco da zona acima do limiar). Erro de estimativa: $\sqrt{P(1-P)/N}$; com $N = 500$ e $P = 0{,}1$, $\pm 1{,}3\%$.

**Exemplo (ilustrativo):** "Pluma (Sg > 0,05) junto às falhas" com $P_{exc}(2058) = 35\%$: em 35% dos cenários o gás chega a
algum bloco de falha até 2058.

### Importância das incertezas (Sobol)
A variância da saída $Y$ é decomposta entre as incertezas (Sobol', 2001):

$$
S_i = \frac{\mathrm{Var}\big[\mathbb E(Y\mid X_i)\big]}{\mathrm{Var}(Y)}, \qquad
S_{T_i} = \frac{\mathbb E\big[\mathrm{Var}(Y\mid X_{\sim i})\big]}{\mathrm{Var}(Y)}
$$

$S_i$ = efeito só de $X_i$; $S_{T_i}$ = efeito total, incluindo interações. Estimadores com duas matrizes
$A$, $B$ ($N \times d$) e $A_B^{(i)}$ ($A$ com a coluna $i$ de $B$):

$$
S_i \approx \frac{\frac1N\sum_j f(B)_j\big[f(A_B^{(i)})_j - f(A)_j\big]}{\mathrm{Var}(Y)}\ \text{(Saltelli et al., 2010)},
\qquad
S_{T_i} \approx \frac{\frac{1}{2N}\sum_j \big[f(A)_j - f(A_B^{(i)})_j\big]^2}{\mathrm{Var}(Y)}\ \text{(Jansen, 1999)}
$$

Custo: $N(d+2)$ avaliações por instante. **Exemplo (ilustrativo):** $S_T = 0{,}6$ para `TRANSF_Fault_41` na retenção: 60% da
variância da retenção vem dessa falha (sozinha ou interagindo); vale mais caracterizá-la do que as outras.

### Mapas 3D de risco
Para a data escolhida, cada bloco acumula um histograma (100 classes) dos valores das realizações; os
percentis P10/P50/P90 por bloco saem da CDF empírica, sem guardar todos os mapas na memória. O mapa
$P(S_g > \text{limiar})$ é a fração das realizações em que o bloco está na pluma.

### Desempenho
O caro é decodificar mapas 3D: os critérios de pluma (instantes × realizações) e os mapas de percentis. Cada mapa
é decodificado uma vez e serve a todos os critérios de pluma; com o POD só os blocos das zonas são calculados.
A página 4 mostra a estimativa de tempo antes de rodar.
""")


def _glossario():
    st.markdown("Todos os parâmetros da interface. O texto curto é o mesmo do **?** ao lado de cada campo.")
    busca = st.text_input("Buscar parâmetro", placeholder="ex.: épocas, colocação, Sobol...",
                          help="Filtra pelo nome, pela chave do config ou pelo texto.")
    termo = busca.strip().lower()
    for chave, item in AJUDA.items():
        texto = " ".join([chave, item["rotulo"], item["dica"], item.get("detalhe", ""), item.get("exemplo", "")]).lower()
        if termo and termo not in texto:
            continue
        with st.expander(f"**{item['rotulo']}** · `{chave}`"):
            st.markdown(item["dica"])
            if item.get("detalhe"):
                st.markdown(f"**Por que variar:** {item['detalhe']}")
            if item.get("exemplo"):
                st.markdown(f"**Exemplo:** {item['exemplo']}")


def _referencias():
    st.markdown("Fontes dos métodos usados no programa, para consulta e citação.")
    for tema, ref in REFERENCIAS:
        st.markdown(f"- **{tema}.** {ref}")


def pagina_manual():
    st.title("📘 Manual", help="Explicação de cada etapa, das fórmulas e de todos os parâmetros, com referências.")
    abas = st.tabs(["Visão geral", "1 · DoE", "2 · .sr3", "3 · Treino do ROM", "4 · Monte Carlo",
                    "Glossário de parâmetros", "Referências"])
    for aba, conteudo in zip(abas, [_visao_geral, _etapa_doe, _etapa_sr3, _etapa_treino, _etapa_mc,
                                    _glossario, _referencias]):
        with aba:
            conteudo()
