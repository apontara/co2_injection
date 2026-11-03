"""
Textos de ajuda da interface: a dica curta de cada campo (o "?" ao lado dele) e a explicação longa
do manual. Uma fonte só, para a dica e o manual nunca se contradizerem.

AJUDA[chave] = {"rotulo", "dica", "detalhe", "exemplo"}
  dica     -> aparece no "?" do campo
  detalhe  -> o que faz e por que variar (manual)
  exemplo  -> caso concreto (manual e dica)
"""

AJUDA = {
    # ------------------------------------------------------------------ estudo
    "PASTA_ESTUDO": {
        "rotulo": "Pasta de trabalho do estudo",
        "dica": "Pasta onde ficam o config da interface, o plano do DoE, os decks gerados, os .sr3, o ROM e os "
                "resultados. Trocar de pasta troca de estudo.",
        "detalhe": "Cada estudo é uma pasta. A interface grava nela config_estudo_gui.py (todos os parâmetros), "
                   "estado_gui.json (o que já foi feito), logs/ (um log por execução) e os resultados. Os .sr3 "
                   "sintéticos ficam na pasta irmã '<pasta>_sintetico', para nunca se misturarem com os do CMG.",
        "exemplo": "C:\\estudos\\unisim_co2 e C:\\estudos\\unisim_co2_sintetico.",
    },
    # ------------------------------------------------------------------ etapa 1
    "DECK_BASE": {
        "rotulo": "Deck de entrada (.dat)",
        "dica": "O arquivo de ENTRADA do CMG GEM (não o .out). Dele saem a malha, as falhas, os poços, as "
                "perfurações e o cronograma (horizonte de tempo).",
        "detalhe": "O deck é lido com todos os *INCLUDE resolvidos. As incertezas são aplicadas sobre ele para "
                   "gerar um .dat por cenário, sem alterar o original. O .out não serve: ele ecoa os includes "
                   "truncados e só existe depois da simulação.",
        "exemplo": "UNISIM_IV_2022_base_case.dat, com POR_095.inc, PERMI_095.inc, Fault_41.inc... na mesma pasta.",
    },
    "TABELA_INCERTEZAS": {
        "rotulo": "Tabela de incertezas",
        "dica": "Cada linha é um parâmetro incerto do modelo: o que ele altera no deck (Tipo/Alvo) e a "
                "distribuição de probabilidade dos valores que o DoE e o Monte Carlo vão sortear.",
        "detalhe": "Tipo 'transf' troca o multiplicador de transmissibilidade de uma falha (palavra TRANSF); "
                   "'mult_array' multiplica arrays inteiros (POR, PERMI/J/K) via *MOD; 'taxa_injecao' escala as "
                   "metas dos injetores (STG, STW). Varie só o que de fato é incerto e importa: cada incerteza "
                   "a mais aumenta o número de simulações do DoE (complexidade × incertezas).",
        "exemplo": "TRANSF_Fault_41 loguniform entre 1e-4 e 1 (falha quase selante a totalmente aberta).",
    },
    "DISTRIBUICAO": {
        "rotulo": "Distribuição",
        "dica": "uniform (low, high) · loguniform (low > 0, high; ideal para grandezas que variam em ordens de "
                "grandeza) · normal (mean, std) · triangular (low, mode, high) · discrete (values).",
        "detalhe": "A amostragem LHS gera valores uniformes em [0,1] estratificados e os transforma pela inversa "
                   "da distribuição escolhida (método da transformada inversa). loguniform sorteia uniforme em "
                   "log10: cada década tem a mesma probabilidade.",
        "exemplo": "Permeabilidade com fator entre 0,5 e 2: uniform. Transmissibilidade de falha entre 1e-6 e 1: "
                   "loguniform (senão 99,9% das amostras cairiam acima de 1e-3).",
    },
    "COMPLEXIDADE_DOE": {
        "rotulo": "Complexidade do DoE",
        "dica": "Simulações de treino por incerteza: mínimo = 5, padrão = 10, alta não linearidade = 15.",
        "detalhe": "O número de cenários de treino é d × fator (d = nº de incertezas). Respostas muito não "
                   "lineares (pluma que muda de caminho conforme a falha abre) pedem mais pontos para o ROM "
                   "aprender. Mais pontos = mais tempo de CMG, mas ROM mais confiável.",
        "exemplo": "6 incertezas no padrão: 60 simulações de treino + 12 de validação cega = 72 no CMG.",
    },
    "FRACAO_VALIDACAO": {
        "rotulo": "Fração de validação cega",
        "dica": "Fração extra de simulações que o ROM nunca vê no treino; servem para medir o erro real dele.",
        "detalhe": "Esses cenários vêm de um segundo LHS independente e só são usados para avaliar o modelo "
                   "(escolha do melhor checkpoint, parada antecipada e métricas finais). Sem eles, o erro "
                   "reportado seria otimista.",
        "exemplo": "0,2 com 60 de treino = 12 de validação (mínimo 5).",
    },
    "SEMENTE": {
        "rotulo": "Semente aleatória",
        "dica": "Número que fixa os sorteios (LHS, ordem dos lotes, colocação). Mesma semente = mesmos resultados.",
        "detalhe": "Útil para reproduzir um estudo. Mudar a semente com o resto igual é uma forma simples de "
                   "verificar se as conclusões dependem do acaso da amostragem.",
        "exemplo": "42 (padrão).",
    },
    "PROPRIEDADES_MALHA": {
        "rotulo": "Mapas de malha (*OUTSRF *GRID)",
        "dica": "Propriedades que o CMG grava em cada bloco e que o ROM aprende a prever. PRES e as saturações "
                "são o mínimo; DEN*, KR*, VIS* e X/Y/W_CO2 completam a PINN, mas aumentam os .sr3.",
        "detalhe": "Cada propriedade vira um canal do ROM. A PDE de massa de CO₂ nos campos só é útil com "
                   "densidades, permeabilidades relativas, viscosidades e frações molares de CO₂; sem elas a "
                   "PINN usa valores típicos e o termo é desligado no modo automático.",
        "exemplo": "PRES, SG, SO, SW (mínimo) ou + DENG, DENO, DENW, KRG, KRO, KRW, VISG, VISO, VISW, Y_CO2, X_CO2, W_CO2.",
    },
    "ESTENDER_HORIZONTE_ATE": {
        "rotulo": "Estender o horizonte das simulações",
        "dica": "Acrescenta cartões *DATE ao cronograma para o CMG simular além do fim original do deck.",
        "detalhe": "Dados do CMG em um horizonte maior reduzem a extrapolação do ROM. É a alternativa (cara, mas "
                   "mais confiável) a impor só a física além dos dados.",
        "exemplo": "Deck termina em 2058; estender até 2100 com passo de 1 ano.",
    },
    "PASSO_EXTENSAO_ANOS": {
        "rotulo": "Passo dos DATE extras (anos)",
        "dica": "Intervalo entre os cartões *DATE acrescentados (e, portanto, entre os mapas gravados).",
        "detalhe": "Passos menores dão mais snapshots ao ROM, mas .sr3 maiores.",
        "exemplo": "1 ano.",
    },
    # ------------------------------------------------------------------ etapa 2 (.sr3)
    "FONTE_SR3": {
        "rotulo": "Origem dos .sr3",
        "dica": "CMG = resultados reais das simulações. Sintéticos = arquivos que imitam o formato do CMG para "
                "testar treino e Monte Carlo sem o simulador (não são física).",
        "detalhe": "Os sintéticos respondem às incertezas de forma plausível (pluma ao redor dos injetores, "
                   "retenção nas falhas, balanço de massa fechado), mas servem só para testar o fluxo.",
        "exemplo": "Use sintéticos para ensaiar a interface; troque para CMG quando os .sr3 reais estiverem prontos.",
    },
    "MOLDE_SR3": {
        "rotulo": "Molde de geometria",
        "dica": "Um .sr3 real do mesmo deck: os sintéticos copiam dele a máscara de blocos ativos e a geometria.",
        "detalhe": "Sem molde, a malha é regular e todos os blocos com POR > 0 ficam ativos.",
        "exemplo": "UNISIM_IV_2022_base_case.sr3.",
    },
    "PASSOS_SINTETICOS": {
        "rotulo": "Passos de tempo com mapas",
        "dica": "Quantos instantes com mapas 3D cada .sr3 sintético terá.",
        "detalhe": "Mais passos = mais snapshots de treino e arquivos maiores.",
        "exemplo": "25.",
    },
    "APENAS_SINTETICOS": {
        "rotulo": "Gerar só N cenários de treino",
        "dica": "Para um teste rápido: gera só os N primeiros cenários de treino (0 = todos).",
        "detalhe": "",
        "exemplo": "5.",
    },
    "SOBRESCREVER_SINTETICOS": {
        "rotulo": "Regravar sintéticos existentes",
        "dica": "Sem marcar, os .sr3 sintéticos que já existem são mantidos (a geração continua de onde parou). "
                ".sr3 vindos do CMG nunca são sobrescritos.",
        "detalhe": "",
        "exemplo": "",
    },
    # ------------------------------------------------------------------ etapa 3 (treino)
    "ARQUITETURA_ROM": {
        "rotulo": "Arquitetura do ROM",
        "dica": "Autoencoder 3D: compressão não linear por convoluções (melhor para frentes abruptas; treino "
                "pesado, ideal com GPU). POD: base linear de modos por SVD só nos blocos ativos (treina em minutos "
                "na CPU).",
        "detalhe": "Os dois comprimem os mapas 3D em um vetor latente z e usam o mesmo Surrogate (MLP) para "
                   "prever z a partir das incertezas e do tempo. O POD precisa de mais modos quanto mais "
                   "abrupta a frente de saturação; o autoencoder representa frentes com poucos números, mas "
                   "custa muito mais para treinar.",
        "exemplo": "Estudo sintético do UNISIM (60 + 12 cenários): POD em ~9 min com erro < 1%; autoencoder "
                   "~8 min por época na CPU.",
    },
    "LOCAL_TREINO": {
        "rotulo": "Onde treinar",
        "dica": "Este computador, ou Google Colab: a interface gera um pacote .zip e um notebook para treinar "
                "na GPU gratuita do Colab, e depois você carrega o .pt de volta.",
        "detalhe": "Na GPU a convolução 3D do autoencoder fica de 20 a 50× mais rápida. O POD não precisa de GPU.",
        "exemplo": "",
    },
    "DISPOSITIVO": {
        "rotulo": "Dispositivo",
        "dica": "automático = GPU CUDA se houver; senão CPU.",
        "detalhe": "Só GPUs NVIDIA com o PyTorch CUDA instalado contam como GPU.",
        "exemplo": "",
    },
    "EPOCAS": {
        "rotulo": "Épocas",
        "dica": "Quantas vezes o treino percorre todos os snapshots de treino. Com a parada antecipada, o "
                "treino pode terminar antes.",
        "detalhe": "Poucas épocas: o modelo não converge (erro alto). Muitas: tempo perdido ou sobreajuste — a "
                   "parada antecipada e o melhor checkpoint protegem contra isso.",
        "exemplo": "30 épocas × 1500 snapshots com lote 2 = 22.500 passos de otimização.",
    },
    "TAMANHO_LOTE": {
        "rotulo": "Tamanho do lote",
        "dica": "Snapshots usados em cada passo de otimização. Lotes maiores usam mais memória.",
        "detalhe": "Na malha do UNISIM (533 mil blocos) cada snapshot 3D é grande; 1 ou 2 cabem na memória da "
                   "CPU. Lotes maiores dão gradientes menos ruidosos.",
        "exemplo": "2 (padrão do autoencoder); 32 no POD.",
    },
    "TAXA_APRENDIZADO": {
        "rotulo": "Taxa de aprendizado",
        "dica": "Tamanho do passo do otimizador AdamW. Alta demais: a perda oscila ou diverge; baixa demais: "
                "converge devagar.",
        "detalhe": "A taxa decai ao longo das épocas por um cosseno (CosineAnnealingLR), de lr até ~0.",
        "exemplo": "1e-3 (padrão). Se aparecer NaN, tente 3e-4.",
    },
    "LATENT_DIM": {
        "rotulo": "Dimensão latente",
        "dica": "Tamanho do vetor z que resume um mapa 3D. Automática = deduzida da malha, dos canais e do nº de "
                "incertezas (16 a 128).",
        "detalhe": "z pequeno comprime mais e generaliza melhor; z grande reconstrói detalhes, mas o Surrogate "
                   "tem mais a aprender.",
        "exemplo": "48 no UNISIM com 4 canais e 6 incertezas.",
    },
    "EPOCAS_POD": {
        "rotulo": "Épocas (POD)",
        "dica": "No POD cada época leva de frações de segundo a poucos segundos; centenas são normais.",
        "detalhe": "O POD só treina o MLP dos coeficientes; a base de modos é calculada uma vez.",
        "exemplo": "400.",
    },
    "TAMANHO_LOTE_POD": {
        "rotulo": "Tamanho do lote (POD)",
        "dica": "Snapshots por passo no POD (são só coeficientes, então lotes grandes cabem).",
        "detalhe": "",
        "exemplo": "32.",
    },
    "POD_ENERGIA": {
        "rotulo": "Energia retida por canal",
        "dica": "Fração da variância dos snapshots que a base de modos mantém. Mais energia = mais modos = mais "
                "detalhe e mais coeficientes a aprender.",
        "detalhe": "Os modos são ordenados pela energia (autovalor). Escolhe-se o menor r com "
                   "Σλ₁..λᵣ / Σλ ≥ energia.",
        "exemplo": "0,999 → 6 modos por saturação no estudo sintético do UNISIM.",
    },
    "POD_MAX_MODOS": {
        "rotulo": "Máx. de modos por canal",
        "dica": "Limite de modos por propriedade, mesmo que a energia pedida exija mais.",
        "detalhe": "",
        "exemplo": "64.",
    },
    "PDE_CAMPO": {
        "rotulo": "PDE de massa nos campos 3D",
        "dica": "automática: só liga se DEN*, KR*, VIS* e X/Y/W_CO2 estiverem nos mapas. Sem eles a PDE usa "
                "valores típicos, não aprende e deixa o passo ~4× mais lento. A física das séries continua.",
        "detalhe": "A PDE é a conservação de massa de CO₂ bloco a bloco (acúmulo + divergência do fluxo de "
                   "Darcy = 0). Precisa decodificar o campo em t ± Δt, por isso é cara.",
        "exemplo": "",
    },
    "PDE_CAMPO_A_CADA": {
        "rotulo": "Aplicar a PDE a cada N passos",
        "dica": "Com a PDE ligada, aplica-a só em 1 de cada N passos (N > 1 acelera).",
        "detalhe": "",
        "exemplo": "4 → o custo da PDE cai para 1/4.",
    },
    "CACHE_SNAPSHOTS_GB": {
        "rotulo": "Cache de snapshots (GB)",
        "dica": "Memória para guardar os blocos ativos lidos dos .sr3 (≈ 2 bytes por bloco e propriedade); a "
                "partir da 2ª época eles não são relidos.",
        "detalhe": "Ajuda quando os .sr3 estão em disco lento ou rede. O POD já guarda tudo na memória.",
        "exemplo": "1800 snapshots × 4 propriedades × 72.708 blocos ≈ 1 GB.",
    },
    "PACIENCIA_PARADA": {
        "rotulo": "Parar após N épocas sem melhora",
        "dica": "Parada antecipada: encerra o treino se a perda de validação não melhorar por N épocas "
                "seguidas (0 = nunca).",
        "detalhe": "Evita gastar tempo depois que o modelo parou de aprender. O melhor checkpoint é o que é salvo.",
        "exemplo": "8 (autoencoder); 60 (POD, cujas épocas são curtas).",
    },
    "MAX_SNAPSHOTS_VALIDACAO_EPOCA": {
        "rotulo": "Snapshots de validação por época",
        "dica": "Validação rápida a cada época em até N snapshots espaçados (0 = todos). A completa roda no final.",
        "detalhe": "",
        "exemplo": "120.",
    },
    "PESOS_PERDA": {
        "rotulo": "Pesos das perdas",
        "dica": "Peso de cada termo na perda total: perda = Σ peso × termo.",
        "detalhe": "recon: autoencoder reconstruindo o mapa; surrogate_campo: mapa previsto pelo Surrogate "
                   "(o caminho do Monte Carlo); inventario: séries de CO₂; latente: z do Surrogate igual ao z do "
                   "encoder; pinn: física. Aumente o peso do que estiver com erro alto.",
        "exemplo": "pinn 0,01 → a física pesa pouco perto dos dados, mas é a única restrição além do horizonte.",
    },
    "EPOCAS_AQUECIMENTO_PINN": {
        "rotulo": "Épocas de aquecimento da PINN",
        "dica": "Épocas iniciais só com dados; depois a física entra em rampa até o peso total.",
        "detalhe": "Impor física em um modelo que ainda não sabe nada dos dados atrapalha a convergência. Com "
                   "aquecimento a, o peso é 0 até a época a e atinge o total na época 2a.",
        "exemplo": "5: física a partir da época 6, peso total a partir da época 10.",
    },
    "HORIZONTE_FISICA_ATE": {
        "rotulo": "Impor a física até",
        "dica": "Data até a qual a física é imposta em pontos de colocação, inclusive depois do fim dos .sr3. O "
                "Monte Carlo passa a ir até essa data, com o trecho marcado como extrapolado.",
        "detalhe": "Além dos dados não há resposta do CMG: só balanço de massa, acumulados não decrescentes e "
                   "a regra de operação dos poços restringem o modelo.",
        "exemplo": "Dados até 2058, física até 2100.",
    },
    "OPERACAO_POS_HORIZONTE": {
        "rotulo": "Poços depois dos dados",
        "dica": "O que a física supõe depois do fim dos dados: manter as taxas, poços fechados (pós-injeção) ou "
                "não impor nada.",
        "detalhe": "É uma hipótese de operação: escolha a que corresponde ao cenário que você quer avaliar.",
        "exemplo": "Monitoramento pós-injeção: 'fechados'.",
    },
    "N_COLOCACAO_POR_LOTE": {
        "rotulo": "Cenários de colocação por lote",
        "dica": "Pontos (cenário sorteado, instante sorteado) por passo que recebem só perdas físicas, sem dados "
                "do CMG.",
        "detalhe": "Mais pontos restringem melhor o modelo onde não há dados (além do horizonte e entre os "
                   "cenários do DoE), ao custo de mais tempo por passo.",
        "exemplo": "2.",
    },
    "FRACAO_COLOCACAO_ALEM": {
        "rotulo": "Fração deles além dos dados",
        "dica": "Fração dos pontos de colocação sorteados depois do fim dos .sr3; o resto cai dentro do período "
                "simulado.",
        "detalhe": "",
        "exemplo": "0,7.",
    },
    "BALANCO_MASSA_FECHADO": {
        "rotulo": "Balanço de massa fechado",
        "dica": "Impõe retido(t) − retido(0) = injetado(t) − produzido(t). Vale quando 'Retido' cobre todo o "
                "reservatório (setor FIELD); desligue para setores parciais.",
        "detalhe": "",
        "exemplo": "",
    },
    "PESO_FISICA_COLOCACAO": {
        "rotulo": "Peso da física na colocação",
        "dica": "Multiplica o peso da PINN nos pontos de colocação.",
        "detalhe": "",
        "exemplo": "1.",
    },
    "SERIES_ESCALARES": {
        "rotulo": "Séries escalares",
        "dica": "Inventários de CO₂ lidos de TimeSeries no .sr3: Grupo (SECTORS, GROUPS, WELLS...), Origem "
                "(FIELD, FIELD-INJ...) e Variável (ex.: GASCOMMOL(CO2)).",
        "detalhe": "O ROM aprende essas séries com uma cabeça própria. O critério do IPCC e o balanço de massa "
                   "usam elas. Veja os nomes disponíveis na página 2 (Inspecionar um .sr3).",
        "exemplo": "CO2_gas_mol = (SECTORS, FIELD, GASCOMMOL(CO2)).",
    },
    "SALVAMENTO_AUTOMATICO": {
        "rotulo": "Salvamento automático",
        "dica": "Grava o andamento durante a execução. Se o computador desligar ou reiniciar, a próxima "
                "execução continua de onde parou em vez de recomeçar.",
        "detalhe": "Treino: estado completo (pesos, otimizador, histórico, melhor modelo) a cada época, no "
                   "máximo uma vez por minuto, em <ROM>_autosave.pt. Monte Carlo: cada seção concluída e, a "
                   "cada minuto, os critérios de pluma, em autosave_etapa3.pkl. O arquivo é apagado quando a "
                   "etapa termina. Só é retomado com os mesmos dados e parâmetros.",
        "exemplo": "Queda de energia na época 12 de 30: ao rodar de novo, o treino segue da época 13.",
    },
    # ------------------------------------------------------------------ etapa 4 (Monte Carlo)
    "N_REALIZACOES_MC": {
        "rotulo": "Realizações do Monte Carlo",
        "dica": "Cenários sorteados (LHS) e avaliados no ROM para as séries, o IPCC e a excedência das séries.",
        "detalhe": "O erro de uma probabilidade estimada é ≈ √(p(1−p)/N): com N = 2000 e p = 10%, ±0,7%. "
                   "Séries são baratas: 10.000 realizações levam segundos.",
        "exemplo": "2000.",
    },
    "PASSO_TEMPO_MC_ANOS": {
        "rotulo": "Passo de tempo (anos)",
        "dica": "Intervalo entre os instantes avaliados (curvas P10/P50/P90, excedência ano a ano).",
        "detalhe": "Também define quantas vezes os critérios de pluma decodificam mapas 3D: passo maior = Monte "
                   "Carlo mais rápido.",
        "exemplo": "1 ano: 41 instantes de 2018 a 2058.",
    },
    "N_BASE_SOBOL": {
        "rotulo": "Amostras base do Sobol",
        "dica": "N do estimador de Saltelli/Jansen; custo = N × (d + 2) avaliações do ROM por instante.",
        "detalhe": "Índices de Sobol estimados com N pequeno oscilam; 1024 a 4096 costumam bastar.",
        "exemplo": "2048 com 6 incertezas = 16.384 avaliações por instante (só o MLP: segundos).",
    },
    "DATA_MAPAS_3D": {
        "rotulo": "Data dos mapas 3D",
        "dica": "Instante em que os mapas de percentis (P10/P50/P90 por bloco) e da probabilidade da pluma são "
                "calculados.",
        "detalhe": "",
        "exemplo": "Fim do horizonte (padrão).",
    },
    "LIMIAR_SG_PLUMA": {
        "rotulo": "Limiar de Sg da pluma",
        "dica": "Saturação de gás acima da qual um bloco conta como 'dentro da pluma' no mapa de probabilidade.",
        "detalhe": "",
        "exemplo": "0,05.",
    },
    "N_REALIZACOES_PLUMA": {
        "rotulo": "Realizações nos critérios de pluma",
        "dica": "Cenários usados nos critérios de excedência espaciais (pluma em zona). Cada um decodifica um "
                "mapa 3D por instante: é a parte cara do Monte Carlo.",
        "detalhe": "Custo ∝ realizações × instantes. Com o autoencoder na CPU, reduzir para 200 ou usar passo "
                   "de tempo maior acelera bastante.",
        "exemplo": "500.",
    },
    "N_REALIZACOES_MAPAS": {
        "rotulo": "Realizações nos mapas 3D",
        "dica": "Cenários usados nos mapas de percentis por bloco (0 = as mesmas do Monte Carlo).",
        "detalhe": "Cada realização decodifica um mapa 3D. Percentis P10/P90 por bloco já ficam estáveis com "
                   "500 a 1000.",
        "exemplo": "1000.",
    },
    "CRITERIO_IPCC": {
        "rotulo": "Critério do IPCC",
        "dica": "Retenção = retido(t) / [retido(0) + injetado(t) − produzido(t)]; meta: ≥ 99% (IPCC, 2005).",
        "detalhe": "Retido é a soma das séries escolhidas (fases gás, óleo e água). Com o setor FIELD o modelo é "
                   "fechado e a retenção tende a 100%; para medir perda real, use um setor só da formação de "
                   "armazenamento.",
        "exemplo": "",
    },
    "META_RETENCAO": {
        "rotulo": "Meta de retenção",
        "dica": "Fração mínima de CO₂ que deve continuar retida (IPCC: 99% em 100 anos).",
        "detalhe": "",
        "exemplo": "0,99.",
    },
    "CRITERIOS_EXCEDENCIA": {
        "rotulo": "Critérios de excedência",
        "dica": "Eventos indesejados: P(evento) em cada instante = fração das realizações em que ele ocorre. Tipo "
                "serie: uma série acima/abaixo do limiar. Tipo pluma: algum bloco da zona acima do limiar.",
        "detalhe": "Zona = 'falhas' (blocos das falhas) ou 'k:1-10' (camadas K de 1 a 10).",
        "exemplo": "Pluma (Sg > 0,05) junto às falhas: risco de migração pela falha.",
    },
    # ------------------------------------------------------------------ visualizador
    "VIS_PROPRIEDADE": {"rotulo": "Propriedade por bloco", "dica": "Grandeza usada para colorir os blocos.",
                        "detalhe": "", "exemplo": ""},
    "VIS_CORES": {"rotulo": "Cores", "dica": "Escala de cores do gráfico.", "detalhe": "", "exemplo": ""},
    "VIS_EXAGERO": {"rotulo": "Exagero vertical",
                    "dica": "Multiplica a profundidade para enxergar camadas finas (reservatórios são muito mais "
                            "largos que espessos).", "detalhe": "", "exemplo": "5×."},
    "VIS_MAX_BLOCOS": {"rotulo": "Máx. de blocos no 3D",
                       "dica": "Limite de blocos desenhados (amostra aleatória acima disso) para o gráfico 3D "
                               "continuar fluido.", "detalhe": "", "exemplo": ""},
    "VIS_CAMADAS": {"rotulo": "Camadas K exibidas", "dica": "Mostra só as camadas K nesse intervalo.",
                    "detalhe": "", "exemplo": ""},
    "VIS_FAIXA": {"rotulo": "Faixa de valores", "dica": "Mostra só os blocos com valor nesse intervalo.",
                  "detalhe": "", "exemplo": "Sg entre 0,05 e 1: só a pluma."},
    "VIS_CORTE": {"rotulo": "Corte", "dica": "K = mapa em planta (uma camada); J e I = seções verticais.",
                  "detalhe": "", "exemplo": ""},
    "VIS_FONTE": {"rotulo": "O que visualizar",
                  "dica": "Geologia do deck, mapas de um .sr3, previsão do ROM para incertezas que você escolhe, "
                          "ou mapas de risco do Monte Carlo.", "detalhe": "", "exemplo": ""},
    "ROM_DATA": {"rotulo": "Data",
                 "dica": "Instante da previsão do ROM. Depois do fim dos dados a previsão é restringida só pela "
                         "física (extrapolação).", "detalhe": "", "exemplo": ""},
}


def dica(chave):
    """Texto do '?' de um campo: a dica e, se houver, um exemplo."""
    item = AJUDA[chave]
    return item["dica"] + (f"\n\nExemplo: {item['exemplo']}" if item.get("exemplo") else "")


# Termos do log do treino (manual e dica do painel de execução)
TERMOS_LOG = [
    ("Época 009/30", "Época atual / total. Uma época = uma passada por todos os snapshots de treino."),
    ("treino=0.03048", "Média, ao longo da época, da perda total ponderada de cada lote de treino "
                       "(Σ peso × termo, incluindo a física). Unidades normalizadas."),
    ("validação=0.00840", "Perda nos cenários de validação cega (nunca vistos no treino), sem o termo físico, "
                          "com os pesos do fim da época. É ela que escolhe o melhor checkpoint e aciona a "
                          "parada antecipada."),
    ("42 s", "Duração da época (treino + validação)."),
    ("recon=0.0005", "Erro quadrático médio da reconstrução do autoencoder (mapa → z → mapa), nos blocos "
                     "ativos, em unidades de escala do canal: √0,0005 ≈ 2,2% da escala."),
    ("surrogate_campo=0.0003", "Mesmo erro, mas do mapa previsto pelo Surrogate (incertezas, t → z → mapa): é o "
                               "caminho usado no Monte Carlo. √0,0003 ≈ 1,7% da escala."),
    ("inventario=0.0004", "Erro quadrático das séries de CO₂ (divididas pela escala de cada série), somando o "
                          "previsto a partir do encoder e a partir do Surrogate."),
    ("latente=0.0395", "Diferença quadrática entre o z do Surrogate e o z do encoder (peso 0,1 por padrão)."),
    ("pinn=0.0002", "Perda física total do lote (nos pontos de dados + colocação), antes do peso da PINN."),
    ("col_balanco_massa=0.00021", "Resíduo quadrático relativo do balanço global nos pontos de colocação: "
                                  "[retido(t)−retido(0) − (injetado − produzido)]² / escala²; √0,00021 ≈ 1,4%."),
    ("col_acumulado_crescente=0", "Penalidade quando injetado ou produzido acumulado diminui no tempo; 0 = "
                                  "nenhuma violação."),
    ("col_operacao_pos_horizonte", "Só aparece com pontos além dos dados: taxa prevista vs a regra de operação "
                                   "(manter as taxas ou poços fechados)."),
    ("massa_co2, porosidade, kozeny_carman, histerese", "Só aparecem quando os canais necessários estão nos "
                                                        "mapas (PDE de massa, POROS, PERM, SGRHYS)."),
]
