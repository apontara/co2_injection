"""
ETAPA 1 - PLANEJAMENTO DO DoE (Hipercubo Latino) E GERAÇÃO DOS DECKS DO CMG

Entrada : o deck de ENTRADA base (.dat) e seus *INCLUDE (config_estudo.DECK_BASE).
Saída   : - plano_simulacoes_lhs_doe.xlsx (cenários de TREINO e VALIDACAO_CEGA)
          - um deck pronto por cenário: PASTA_DOE/SIM_0001/SIM_0001.dat, ...
            já com as incertezas aplicadas, as saídas de malha exigidas pelo ROM
            (*OUTSRF *GRID) e, se configurado, o horizonte temporal estendido.

Depois desta etapa o usuário roda todos os .dat no CMG (cada um na própria pasta)
e segue para a etapa 2, que lê os .sr3 gerados.
"""

from rom_utils import (carregar_config, concluir_etapa, configurar_console, iniciar_etapa, progresso,
                       tratar_erro_etapa)

configurar_console()
iniciar_etapa("ETAPA 1.0", "Importação de bibliotecas e leitura da configuração")
try:
    import os

    import numpy as np
    import pandas as pd

    from rom_amostragem import CustomLHSSampler
    from rom_cmg_io import CMGDeck

    cfg = carregar_config()
    concluir_etapa("ETAPA 1.0")
except Exception as e:
    tratar_erro_etapa("ETAPA 1.0 (Importação/Configuração)", e,
                      "Instale os pacotes com: pip install torch h5py numpy scipy pandas openpyxl")


def exportar_plano_excel(caminho_excel, linhas_cenarios, config_incertezas, deck):
    df_cenarios = pd.DataFrame(linhas_cenarios)

    linhas_meta = []
    for nome_var, spec in config_incertezas.items():
        linhas_meta.append({
            "Variavel_Incerta": nome_var,
            "Distribuicao": spec.get("dist", ""),
            "Minimo (low)": spec.get("low", "-"),
            "Maximo (high)": spec.get("high", "-"),
            "Media / Moda": spec.get("mode", spec.get("mean", "-")),
            "Desvio_Padrao (std)": spec.get("std", "-"),
            "Valores_Discretos": str(spec.get("values", "-")),
            "Aplicacao_no_Deck": str(spec.get("aplicar", "-")),
        })

    df_deck = pd.DataFrame([
        {"Item": "Deck base", "Valor": deck.caminho},
        {"Item": "Malha (Ni x Nj x Nk)", "Valor": f"{deck.ni} x {deck.nj} x {deck.nk}"},
        {"Item": "Data inicial", "Valor": f"{deck.data_inicial:%Y-%m-%d}" if deck.data_inicial else "-"},
        {"Item": "Horizonte do deck (dias)", "Valor": deck.horizonte_dias},
        {"Item": "Horizonte estendido até", "Valor": cfg.ESTENDER_HORIZONTE_ATE or "não"},
        {"Item": "Propriedades *OUTSRF *GRID", "Valor": " ".join(cfg.PROPRIEDADES_MALHA)},
    ])

    os.makedirs(os.path.dirname(os.path.abspath(caminho_excel)), exist_ok=True)
    with pd.ExcelWriter(caminho_excel, engine="openpyxl") as writer:
        df_cenarios.to_excel(writer, sheet_name="Cenarios_LHS_CMG", index=False)
        df_metadados = pd.DataFrame(linhas_meta)
        df_metadados.to_excel(writer, sheet_name="Metadados_Incertezas", index=False)
        df_deck.to_excel(writer, sheet_name="Deck_Base", index=False)
    print(f" -> [Excel DoE] Planilha gerada em: {caminho_excel}", flush=True)
    return df_cenarios


if __name__ == "__main__":
    # --------------------------------------------------------------------------
    # 1.1 LEITURA DO DECK BASE
    # --------------------------------------------------------------------------
    iniciar_etapa("ETAPA 1.1", "Leitura do deck .dat base e validação das incertezas")
    try:
        deck = CMGDeck(cfg.DECK_BASE)
        deck.validar_incertezas(cfg.CONFIG_INCERTEZAS)
        concluir_etapa("ETAPA 1.1", f"Horizonte de {deck.horizonte_dias:g} dias lido do cronograma do deck.")
    except Exception as e:
        tratar_erro_etapa("ETAPA 1.1 (Leitura do Deck Base)", e,
                          "Confira DECK_BASE em config_estudo.py (precisa ser o .dat de entrada) "
                          "e se as chaves 'aplicar' das incertezas existem no deck.")

    # --------------------------------------------------------------------------
    # 1.2 DIMENSIONAMENTO E AMOSTRAGEM LHS (TREINO E VALIDAÇÃO INDEPENDENTES)
    # --------------------------------------------------------------------------
    iniciar_etapa("ETAPA 1.2", "Dimensionamento e amostragem do Hipercubo Latino")
    try:
        sampler = CustomLHSSampler(cfg.CONFIG_INCERTEZAS, seed=cfg.SEMENTE)
        n_treino, n_val, n_total = sampler.calcular_numero_simulacoes_calibracao(
            cfg.COMPLEXIDADE_DOE, cfg.FRACAO_VALIDACAO)
        # Dois hipercubos independentes: cada conjunto cobre sozinho todo o espaço de incertezas.
        _, cenarios_treino = sampler.amostrar_lhs(n_treino, seed=cfg.SEMENTE)
        _, cenarios_val = sampler.amostrar_lhs(n_val, seed=cfg.SEMENTE + 1)
        concluir_etapa("ETAPA 1.2", f"{n_treino} cenários de treino + {n_val} de validação cega.")
    except Exception as e:
        tratar_erro_etapa("ETAPA 1.2 (Amostragem LHS)", e, "Verifique os parâmetros em CONFIG_INCERTEZAS.")

    # --------------------------------------------------------------------------
    # 1.3 GERAÇÃO DOS DECKS .dat DE CADA CENÁRIO E DA PLANILHA DO PLANO
    # --------------------------------------------------------------------------
    iniciar_etapa("ETAPA 1.3", "Geração dos decks .dat por cenário e do plano em Excel")
    try:
        linhas = []
        todos = [("TREINO", c) for c in cenarios_treino] + [("VALIDACAO_CEGA", c) for c in cenarios_val]
        for idx, (conjunto, cenario) in enumerate(todos):
            id_sim = f"SIM_{idx + 1:04d}"
            pasta_sim = os.path.join(cfg.PASTA_DOE, id_sim)
            caminho_dat = deck.gerar_cenario(
                id_sim, cenario, cfg.CONFIG_INCERTEZAS, pasta_sim,
                cfg.PROPRIEDADES_MALHA, cfg.FREQUENCIA_SAIDA_MALHA,
                cfg.ESTENDER_HORIZONTE_ATE, cfg.PASSO_EXTENSAO_ANOS)
            registro = {"ID_Simulacao": id_sim, "Conjunto_DoE": conjunto,
                        "Ordem_no_Conjunto": idx + 1 if conjunto == "TREINO" else idx - n_treino + 1}
            registro.update(cenario)
            registro["Arquivo_DAT"] = os.path.relpath(caminho_dat, cfg.PASTA_DOE)
            registro["Arquivo_SR3_Esperado"] = os.path.relpath(
                os.path.splitext(caminho_dat)[0] + ".sr3", cfg.PASTA_DOE)
            linhas.append(registro)
            print(f" -> {id_sim} ({conjunto:<14}) -> {registro['Arquivo_DAT']}", flush=True)
            progresso(0.1 + 0.85 * (idx + 1) / len(todos), f"{id_sim} gerado")

        exportar_plano_excel(cfg.ARQUIVO_PLANO_DOE, linhas, cfg.CONFIG_INCERTEZAS, deck)
        concluir_etapa("ETAPA 1.3", f"{len(linhas)} decks gerados em '{cfg.PASTA_DOE}'.")
    except Exception as e:
        tratar_erro_etapa("ETAPA 1.3 (Geração dos Decks)", e,
                          "Verifique permissão de escrita em PASTA_DOE e se o Excel não está aberto.")

    print("\n" + "=" * 78, flush=True)
    print(" PRÓXIMO PASSO: rode no CMG GEM cada SIM_XXXX.dat dentro da própria pasta.", flush=True)
    print(" Teste antes UM cenário: confira no .out se o *MOD e as taxas escalonadas", flush=True)
    print(" foram aceitos e se o .sr3 contém os mapas de malha. Depois rode a etapa 2.", flush=True)
    print("=" * 78, flush=True)
