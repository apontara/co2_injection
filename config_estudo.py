"""
CONFIGURAÇÃO DO ESTUDO (ÚNICO ARQUIVO QUE O USUÁRIO PRECISA EDITAR)

As três etapas leem este arquivo, garantindo que o DoE, o treinamento e o Monte Carlo
usem exatamente as mesmas incertezas, saídas e critérios:

  etapa1_planejamento_doe.py  -> lê o deck .dat base, amostra o LHS e GERA os decks de cada cenário
  etapa2_treinamento_rom.py   -> lê os .sr3 rodados no CMG e treina Autoencoder 3D + Surrogate + PINN
  etapa3_monte_carlo_risco.py -> Monte Carlo no ROM: P10/P50/P90, excedência, importância e IPCC
"""

import os

# ------------------------------------------------------------------------------
# ARQUIVOS E PASTAS
# ------------------------------------------------------------------------------
PASTA_CMG = r"C:\Users\Andre\Downloads\cmg"

# Deck de ENTRADA do CMG (.dat) com os *INCLUDE na mesma pasta ou em subpastas.
# O .out NÃO serve: ele ecoa os includes truncados e é gerado só depois da simulação.
DECK_BASE = os.path.join(
    PASTA_CMG, "UNISIM_IV_2022_base_case_PP321_Full2500_12_alternando.dat")

# Pasta onde a etapa 1 cria um subdiretório por cenário (SIM_0001/SIM_0001.dat ...).
# Rode cada .dat no CMG dentro da própria pasta: o .sr3 sai ao lado do .dat.
PASTA_DOE = os.path.join(PASTA_CMG, "doe_rom")
ARQUIVO_PLANO_DOE = os.path.join(PASTA_DOE, "plano_simulacoes_lhs_doe.xlsx")
ARQUIVO_ROM = os.path.join(PASTA_DOE, "rom_unisim_calibrado.pt")
PASTA_RESULTADOS = os.path.join(PASTA_DOE, "resultados_monte_carlo")

SEMENTE = 42

# ------------------------------------------------------------------------------
# PLANEJAMENTO DO DoE (ETAPA 1)
# ------------------------------------------------------------------------------
# "minimo" (5 x d), "padrao" (10 x d) ou "alta_nao_linearidade" (15 x d) simulações de treino
COMPLEXIDADE_DOE = "padrao"
FRACAO_VALIDACAO = 0.20

# Propriedades de malha que os decks gerados passam a gravar no .sr3 (*OUTSRF *GRID).
# Formato de componente: "Y_CO2" vira *OUTSRF *GRID Y 'CO2'.
# Para a PINN completa acrescente: "DENG", "DENO", "DENW", "KRG", "KRO", "KRW",
# "VISG", "VISO", "VISW", "Y_CO2", "X_CO2", "W_CO2".
PROPRIEDADES_MALHA = ["PRES", "SG", "SO", "SW"]

# Frequência de gravação dos mapas: "*TIME" grava em todo cartão TIME/DATE.
FREQUENCIA_SAIDA_MALHA = "*TIME"

# Horizonte temporal: por padrão é o do próprio deck (último DATE/TIME antes do *STOP).
# Para estender (ex.: monitoramento pós-injeção), informe uma data "AAAA-MM-DD":
# a etapa 1 acrescenta cartões DATE a cada PASSO_EXTENSAO_ANOS antes do *STOP.
ESTENDER_HORIZONTE_ATE = None          # ex.: "2100-01-01"
PASSO_EXTENSAO_ANOS = 1

# ------------------------------------------------------------------------------
# INCERTEZAS (LHS) E COMO CADA UMA É APLICADA NO DECK
# ------------------------------------------------------------------------------
# dist: uniform | loguniform | normal | triangular | discrete
# aplicar:
#   {"tipo": "transf", "falha": "<nome no TRANSF>"}           -> troca o multiplicador da falha
#   {"tipo": "mult_array", "arrays": ["POR"]}                  -> *MOD multiplicativo após o *INCLUDE
#   {"tipo": "taxa_injecao", "controles": ["STG"]}             -> escala OPERATE/TARGET/ALTER dos injetores
CONFIG_INCERTEZAS = {
    "TRANSF_Fault_41": {"dist": "loguniform", "low": 1e-8, "high": 1e-4,
                        "aplicar": {"tipo": "transf", "falha": "Fault 41"}},
    "TRANSF_Fault_51": {"dist": "loguniform", "low": 1e-2, "high": 1.0,
                        "aplicar": {"tipo": "transf", "falha": "Fault 51"}},
    "TRANSF_Fault_61": {"dist": "loguniform", "low": 1e-4, "high": 1e-1,
                        "aplicar": {"tipo": "transf", "falha": "Fault 61"}},
    "Mult_Taxa_Injecao_CO2": {"dist": "triangular", "low": 0.70, "mode": 1.00, "high": 1.30,
                              "aplicar": {"tipo": "taxa_injecao", "controles": ["STG"]}},
    "Mult_Porosidade": {"dist": "normal", "mean": 1.0, "std": 0.08, "low": 0.80, "high": 1.20,
                        "aplicar": {"tipo": "mult_array", "arrays": ["POR"]}},
    "Mult_Permeabilidade": {"dist": "loguniform", "low": 0.50, "high": 2.50,
                            "aplicar": {"tipo": "mult_array", "arrays": ["PERMI", "PERMJ", "PERMK"]}},
}

# ------------------------------------------------------------------------------
# SÉRIES ESCALARES (lidas de TimeSeries no .sr3 e previstas pela cabeça de inventário)
# ------------------------------------------------------------------------------
# nome -> (grupo TimeSeries, origem, variável). "(CO2)" é resolvido pelo ComponentTable.
# No UNISIM-IV o GEM já grava, por setor, os mols de CO2 em cada fase. Se o seu deck
# gravar as métricas GHG (GHGSOL, GHGMNR, GHGSCRIT...), acrescente-as aqui.
SERIES_ESCALARES = {
    "CO2_gas_mol": ("SECTORS", "FIELD", "GASCOMMOL(CO2)"),
    "CO2_oleo_mol": ("SECTORS", "FIELD", "OILCOMMOL(CO2)"),
    "CO2_aquoso_mol": ("SECTORS", "FIELD", "AQUCOMMOL(CO2)"),
    "CO2_injetado_mol": ("GROUPS", "FIELD-INJ", "GASCMOLSC(CO2)"),
    "CO2_produzido_mol": ("GROUPS", "FIELD-PRO", "WTGCMOLSC(CO2)"),
}

# ------------------------------------------------------------------------------
# TREINAMENTO (ETAPA 2)
# ------------------------------------------------------------------------------
EPOCAS = 30
TAMANHO_LOTE = 2
TAXA_APRENDIZADO = 1e-3
LATENT_DIM = None                 # None = dimensionamento automático
PESOS_PERDA = {
    "recon": 1.0,                 # reconstrução do Autoencoder
    "surrogate_campo": 1.0,       # campo 3D decodificado a partir do Surrogate
    "inventario": 1.0,            # séries escalares
    "latente": 0.1,               # consistência z_surrogate x z_encoder
    "pinn": 0.01,                 # física (após o aquecimento)
}
# PINN desligada nas primeiras épocas e ligada em rampa
EPOCAS_AQUECIMENTO_PINN = 5

# Arquitetura do ROM:
#   "autoencoder" -> convolução 3D não linear (melhor reconstrução; treino caro, ideal com GPU)
#   "pod"         -> base linear de modos (SVD) só nos blocos ativos; treina em minutos na CPU
ARQUITETURA_ROM = "autoencoder"
POD_ENERGIA = 0.999               # (pod) fração da variância de cada canal mantida na base
POD_MAX_MODOS = 64                # (pod) limite de modos por canal
EPOCAS_POD = 400                  # (pod) épocas são rápidas: o treino é o de um MLP
TAMANHO_LOTE_POD = 32
PACIENCIA_PARADA_POD = 60

# Desempenho
DISPOSITIVO = "auto"              # "auto" (GPU CUDA se houver) | "cuda" | "cpu"
# PDE de massa de CO2 nos campos 3D: custa 2 decodificações extras por amostra.
#   "auto" -> só liga se DEN*, KR*, VIS* e X/Y/W_CO2 estiverem em PROPRIEDADES_MALHA
#             (sem eles ela usa valores típicos e não aprende); True/False força
PDE_CAMPO = "auto"
PDE_CAMPO_A_CADA = 1              # com a PDE ligada, aplica a cada N passos (N > 1 acelera)
CACHE_SNAPSHOTS_GB = 3.0          # memória para guardar os snapshots lidos dos .sr3 (0 = sem cache)
PACIENCIA_PARADA = 8              # épocas sem melhora na validação até parar (None = nunca)
MAX_SNAPSHOTS_VALIDACAO_EPOCA = 120  # validação parcial a cada época (None = todos)
# Salvamento automático: o treino (por época) e o Monte Carlo (por seção) continuam de onde pararam
# depois de uma interrupção. Rode a etapa com --do-zero para descartar o que foi salvo.
SALVAMENTO_AUTOMATICO = True

# ------------------------------------------------------------------------------
# FÍSICA ALÉM DO HORIZONTE DOS DADOS (PINN EM PONTOS DE COLOCAÇÃO)
# ------------------------------------------------------------------------------
# A cada lote, cenários sorteados no espaço de incertezas e instantes sorteados no tempo
# recebem SÓ a perda física (sem dados do CMG). Com HORIZONTE_FISICA_ATE depois do fim
# das simulações, a física passa a ser imposta também no período sem dados, e a etapa 3
# estende o Monte Carlo até essa data (marcando esse trecho como "extrapolado_fisica").
HORIZONTE_FISICA_ATE = None       # ex.: "2100-01-01"; None = apenas o horizonte dos .sr3
N_COLOCACAO_POR_LOTE = 2          # cenários sorteados por lote com perda só física
FRACAO_COLOCACAO_ALEM = 0.7       # fração desses instantes depois do horizonte dos dados
# Balanço global: retido(t) - retido(0) = injetado(t) - produzido(t). Vale quando "retido"
# (CRITERIO_IPCC) cobre todo o reservatório (setor FIELD); desligue para setores parciais.
BALANCO_MASSA_FECHADO = True
# Operação dos poços depois do horizonte dos dados (o que a física deve supor):
#   "manter" -> taxas de injeção/produção continuam as do fim dos dados
#   "zero"   -> poços fechados (pós-injeção)
#   None     -> não impõe (só balanço de massa e acumulados não decrescentes)
OPERACAO_POS_HORIZONTE = "manter"
PESO_FISICA_COLOCACAO = 1.0       # multiplica PESOS_PERDA["pinn"] nos pontos de colocação

# ------------------------------------------------------------------------------
# MONTE CARLO E RISCO (ETAPA 3)
# ------------------------------------------------------------------------------
N_REALIZACOES_MC = 2000
PASSO_TEMPO_MC_ANOS = 1.0
DATA_MAPAS_3D = None              # None = fim do horizonte; ou "AAAA-MM-DD"
LIMIAR_SG_PLUMA = 0.05
# subconjunto usado nos critérios espaciais (decodifica 3D)
N_REALIZACOES_PLUMA = 500
# Realizações usadas nos mapas 3D de percentis (None = as N_REALIZACOES_MC). Cada uma decodifica um mapa 3D.
N_REALIZACOES_MAPAS = None
# custo = N_BASE_SOBOL x (d + 2) avaliações do ROM
N_BASE_SOBOL = 2048

# Critério do IPCC: retenção >= 99% do CO2 na região de armazenamento.
#   retenção(t) = retido(t) / [retido(t0) + injetado(t) - produzido(t)]
# Com o setor FIELD o modelo é fechado e a retenção tende a 1. Para medir perda real,
# defina no deck um *SECTOR só com a formação de armazenamento e use-o em "retido".
CRITERIO_IPCC = {
    "retido": ["CO2_gas_mol", "CO2_oleo_mol", "CO2_aquoso_mol"],
    "injetado": "CO2_injetado_mol",
    "produzido": "CO2_produzido_mol",   # None se não houver produção
    "meta_retencao": 0.99,
}

# Probabilidade de excedência ano a ano: fração das realizações acima (ou abaixo) do limiar.
#   tipo "serie": qualquer nome de SERIES_ESCALARES ou "fracao_perdida_ipcc"
#   tipo "pluma": P(existe bloco com propriedade > limiar dentro da zona)
#       zona: {"camadas_k": [k_ini, k_fim]} (1-based) ou "falhas" (blocos listados nos TRANSF)
CRITERIOS_EXCEDENCIA = [
    {"nome": "Perda de CO2 > 1% (IPCC)", "tipo": "serie",
     "serie": "fracao_perdida_ipcc", "limiar": 0.01, "sentido": ">"},
    {"nome": "CO2 livre (gas) > 1e11 mol", "tipo": "serie",
     "serie": "CO2_gas_mol", "limiar": 1e11, "sentido": ">"},
    {"nome": "Pluma (Sg > 0.05) no topo (k 1-10)", "tipo": "pluma",
     "propriedade": "SG", "limiar": 0.05, "zona": {"camadas_k": [1, 10]}},
    {"nome": "Pluma (Sg > 0.05) junto às falhas", "tipo": "pluma",
     "propriedade": "SG", "limiar": 0.05, "zona": "falhas"},
]
