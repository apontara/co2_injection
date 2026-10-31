"""
ETAPA 2 - TREINAMENTO HÍBRIDO DO ROM (AUTOENCODER 3D + SURROGATE LATENTE + PINN)

Entrada : - plano_simulacoes_lhs_doe.xlsx (etapa 1): valores EXATOS das incertezas de cada cenário
          - os .sr3 rodados no CMG para cada cenário (SIM_XXXX/SIM_XXXX.sr3)
          - o deck base (.dat) para os arrays estáticos (POR, PERM, falhas)
Saída   : rom_unisim_calibrado.pt (pesos, escalas, horizonte, máscara e métricas de validação cega)
"""

from rom_utils import (aviso, carregar_config, concluir_etapa, configurar_console, iniciar_etapa,
                       tratar_erro_etapa)

configurar_console()
iniciar_etapa("ETAPA 2.0", "Importação de bibliotecas e leitura da configuração")
try:
    import os
    import time

    import numpy as np
    import pandas as pd
    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader

    from rom_amostragem import NormalizadorEntradas
    from rom_cmg_io import CMGDeck, LeitorSR3, data_cmg_para_datetime, localizar_sr3
    from rom_modelo import (CMG_GEM_3D_PINN_Loss, ConstrutorEstaticos, DatasetSimulacoesCMG,
                            UniversalCMG3DAutoencoder, UniversalLatentSurrogate, estimar_escalas,
                            salvar_rom)

    cfg = carregar_config()
    concluir_etapa("ETAPA 2.0", f"PyTorch {torch.__version__}")
except Exception as e:
    tratar_erro_etapa("ETAPA 2.0 (Importação/Configuração)", e,
                      "Instale os pacotes com: pip install torch h5py numpy scipy pandas openpyxl")


def mse_mascarado(pred, alvo, mask):
    m = mask.unsqueeze(1) if mask.dim() == 4 else mask.view(1, 1, *mask.shape)
    return torch.sum(((pred - alvo) * m) ** 2) / (torch.sum(m) * pred.shape[0] * pred.shape[1] + 1e-6)


def peso_pinn(epoca):
    base, aquec = cfg.PESOS_PERDA["pinn"], cfg.EPOCAS_AQUECIMENTO_PINN
    if epoca < aquec:
        return 0.0
    return base * min(1.0, (epoca - aquec + 1) / max(aquec, 1))


def passo_lote(lote, treinar, epoca):
    dyn_n, params_fis, params_n, t_n, series_n = [x.to(device) for x in lote]
    static_n, por0, perm = construtor(params_fis)

    recon_n, z_enc, series_ae = model_ae(dyn_n, static_n, mascara)
    z_sur = surrogate(params_n, t_n)
    campo_sur = model_ae.decode(z_sur, mascara)
    series_sur = model_ae.special_head(z_sur)

    perdas = {
        "recon": mse_mascarado(recon_n, dyn_n, mascara),
        "surrogate_campo": mse_mascarado(campo_sur, dyn_n, mascara),
        "inventario": F.mse_loss(series_ae, series_n) + F.mse_loss(series_sur, series_n),
        "latente": F.mse_loss(z_sur, z_enc.detach()),
    }
    partes_pinn = {}
    w_pinn = peso_pinn(epoca) if treinar else 0.0
    if w_pinn > 0 and pinn.tem_pde:
        delta = 0.01  # 1% do horizonte para a derivada temporal por bloco
        campo_mais = model_ae.decode(surrogate(params_n, t_n + delta), mascara)
        campo_menos = model_ae.decode(surrogate(params_n, t_n - delta), mascara)
        dt_seg = 2 * delta * horizonte_dias * 86400.0
        perda_pinn, partes_pinn = pinn(model_ae.para_fisico(campo_sur), model_ae.para_fisico(campo_mais),
                                       model_ae.para_fisico(campo_menos), dt_seg, por0, perm)
        perdas["pinn"] = perda_pinn

    total = sum(cfg.PESOS_PERDA[k] * v for k, v in perdas.items() if k != "pinn")
    if "pinn" in perdas:
        total = total + w_pinn * perdas["pinn"]
    if not torch.isfinite(total):
        raise ValueError("A perda total divergiu para NaN/Inf.")
    if treinar:
        otimizador.zero_grad()
        total.backward()
        torch.nn.utils.clip_grad_norm_(list(model_ae.parameters()) + list(surrogate.parameters()), 5.0)
        otimizador.step()
    return float(total.detach()), {k: float(v.detach()) for k, v in perdas.items()}, partes_pinn


@torch.no_grad()
def avaliar_validacao(dataset):
    """Erro do caminho de PREVISÃO (Surrogate -> Decoder), que é o usado no Monte Carlo."""
    model_ae.eval()
    surrogate.eval()
    soma_q = np.zeros(len(cfg.PROPRIEDADES_MALHA))
    soma_series_rel = np.zeros(len(nomes_series))
    total_perda, n = 0.0, 0
    m = mascara.unsqueeze(0).unsqueeze(0)
    n_ativos = float(mascara.sum())
    tempo_rom = 0.0
    for lote in DataLoader(dataset, batch_size=cfg.TAMANHO_LOTE, shuffle=False):
        perda, _, _ = passo_lote(lote, treinar=False, epoca=0)
        total_perda += perda * lote[0].shape[0]
        dyn_n, _, params_n, t_n, series_n = [x.to(device) for x in lote]
        t0 = time.perf_counter()
        z = surrogate(params_n, t_n)
        campo = model_ae.para_fisico(model_ae.decode(z, mascara))
        series = model_ae.series_para_fisico(model_ae.special_head(z))
        tempo_rom += time.perf_counter() - t0
        real = model_ae.para_fisico(dyn_n)
        soma_q += (((campo - real) * m) ** 2).sum(dim=(0, 2, 3, 4)).cpu().numpy() / n_ativos
        series_real = model_ae.series_para_fisico(series_n)
        rel = (series - series_real).abs() / model_ae.escalas_series.view(1, -1)
        soma_series_rel += rel.sum(dim=0).cpu().numpy()
        n += lote[0].shape[0]
    model_ae.train()
    surrogate.train()
    return {"perda": total_perda / n,
            "rmse_canais": np.sqrt(soma_q / n),
            "erro_rel_series": soma_series_rel / n,
            "tempo_rom_por_passo_s": tempo_rom / n}


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n[AMBIENTE] Dispositivo de processamento selecionado: {device}", flush=True)

    # --------------------------------------------------------------------------
    # 2.1 PLANO DO DoE E LOCALIZAÇÃO DOS .sr3
    # --------------------------------------------------------------------------
    iniciar_etapa("ETAPA 2.1", "Leitura do plano do DoE e localização dos resultados do CMG")
    try:
        plano = pd.read_excel(cfg.ARQUIVO_PLANO_DOE, sheet_name="Cenarios_LHS_CMG")
        nomes_inc = list(cfg.CONFIG_INCERTEZAS)
        faltando = [n for n in nomes_inc if n not in plano.columns]
        if faltando:
            raise KeyError(f"O plano não tem as colunas {faltando}. Gere-o de novo com a etapa 1 "
                           "usando a mesma CONFIG_INCERTEZAS.")
        conjuntos = {"TREINO": [], "VALIDACAO_CEGA": []}
        sem_resultado = []
        for _, linha in plano.iterrows():
            sr3 = localizar_sr3(cfg.PASTA_DOE, linha["ID_Simulacao"])
            if sr3 is None:
                sem_resultado.append(linha["ID_Simulacao"])
                continue
            conjuntos[linha["Conjunto_DoE"]].append({
                "id": linha["ID_Simulacao"], "sr3": sr3,
                "params_fis": linha[nomes_inc].to_numpy(dtype=np.float32)})
        if sem_resultado:
            aviso(f"{len(sem_resultado)} cenário(s) sem .sr3 (ignorados): {sem_resultado}")
        if not conjuntos["TREINO"]:
            raise FileNotFoundError(f"Nenhum .sr3 de TREINO encontrado em '{cfg.PASTA_DOE}'.")
        if not conjuntos["VALIDACAO_CEGA"]:
            aviso("Nenhum .sr3 de VALIDACAO_CEGA: as métricas serão calculadas no próprio treino.")
        concluir_etapa("ETAPA 2.1", f"{len(conjuntos['TREINO'])} de treino e "
                                    f"{len(conjuntos['VALIDACAO_CEGA'])} de validação cega.")
    except Exception as e:
        tratar_erro_etapa("ETAPA 2.1 (Plano do DoE)", e,
                          "Rode a etapa 1, simule os decks no CMG e confira ARQUIVO_PLANO_DOE/PASTA_DOE.")

    # --------------------------------------------------------------------------
    # 2.2 GEOLOGIA BASE, GEOMETRIA, MÁSCARA E HORIZONTE TEMPORAL
    # --------------------------------------------------------------------------
    iniciar_etapa("ETAPA 2.2", "Arrays estáticos do deck, geometria e máscara do .sr3")
    try:
        deck = CMGDeck(cfg.DECK_BASE, verbose=False)
        ni, nj, nk = deck.ni, deck.nj, deck.nk
        arrays_base = deck.carregar_arrays_estaticos()
        leitor_ref = LeitorSR3(conjuntos["TREINO"][0]["sr3"], ni, nj, nk)
        mascara_np = leitor_ref.mascara_3d().astype(np.float32)
        geometria = leitor_ref.geometria()
        data_inicial = data_cmg_para_datetime(leitor_ref.data_master[min(leitor_ref.data_master)])
        print(f" -> Blocos ativos (ICSTPS do .sr3): {leitor_ref.n_ativos} de {ni * nj * nk}", flush=True)
        concluir_etapa("ETAPA 2.2", f"Data inicial da simulação: {data_inicial:%d/%m/%Y}")
    except Exception as e:
        tratar_erro_etapa("ETAPA 2.2 (Geologia, Geometria e Máscara)", e,
                          "O deck base precisa ter a mesma malha dos cenários simulados.")

    # --------------------------------------------------------------------------
    # 2.3 DATASETS (CARREGAMENTO SOB DEMANDA) E ESCALAS DE NORMALIZAÇÃO
    # --------------------------------------------------------------------------
    iniciar_etapa("ETAPA 2.3", "Indexação dos .sr3 e cálculo das escalas de normalização")
    try:
        normalizador = NormalizadorEntradas(cfg.CONFIG_INCERTEZAS)
        nomes_series = list(cfg.SERIES_ESCALARES)
        ds_treino = DatasetSimulacoesCMG(conjuntos["TREINO"], cfg.PROPRIEDADES_MALHA, cfg.SERIES_ESCALARES,
                                         ni, nj, nk, normalizador)
        horizonte_dias = ds_treino.horizonte_dias
        ds_val = (DatasetSimulacoesCMG(conjuntos["VALIDACAO_CEGA"], cfg.PROPRIEDADES_MALHA, cfg.SERIES_ESCALARES,
                                       ni, nj, nk, normalizador, horizonte_dias)
                  if conjuntos["VALIDACAO_CEGA"] else ds_treino)
        escalas, escalas_series = estimar_escalas(ds_treino, mascara_np, semente=cfg.SEMENTE)
        ds_treino.definir_escalas(escalas, escalas_series)
        ds_val.definir_escalas(escalas, escalas_series)
        print(" -> Escalas dos canais: " + ", ".join(
            f"{p}={s:.4g}" for p, s in zip(cfg.PROPRIEDADES_MALHA, escalas)), flush=True)
        print(" -> Escalas das séries: " + ", ".join(
            f"{n}={s:.4g}" for n, s in zip(nomes_series, escalas_series)), flush=True)
        print(f" -> Horizonte temporal dos .sr3: {horizonte_dias:g} dias", flush=True)
        loader = DataLoader(ds_treino, batch_size=cfg.TAMANHO_LOTE, shuffle=True)
        concluir_etapa("ETAPA 2.3", f"{len(ds_treino)} snapshots de treino e {len(ds_val)} de validação.")
    except Exception as e:
        tratar_erro_etapa("ETAPA 2.3 (Dataset)", e,
                          "Confira se os .sr3 vieram dos decks da etapa 1 (com *OUTSRF *GRID) e se as "
                          "SERIES_ESCALARES existem em TimeSeries (use ler_sr3.py para listar).")

    # --------------------------------------------------------------------------
    # 2.4 MODELOS AUTO-CONFIGURÁVEIS
    # --------------------------------------------------------------------------
    iniciar_etapa("ETAPA 2.4", "Auto-configuração do Autoencoder 3D, Surrogate e PINN")
    try:
        mascara = torch.as_tensor(mascara_np, device=device)
        construtor = ConstrutorEstaticos(arrays_base, geometria["profundidade"], mascara_np,
                                         cfg.CONFIG_INCERTEZAS).to(device)
        model_ae = UniversalCMG3DAutoencoder(
            ni, nj, nk, cfg.PROPRIEDADES_MALHA, ConstrutorEstaticos.N_CANAIS, len(nomes_series),
            n_incertezas=len(nomes_inc), n_ativos=leitor_ref.n_ativos, latent_dim=cfg.LATENT_DIM).to(device)
        model_ae.escalas.copy_(torch.as_tensor(escalas))
        model_ae.escalas_series.copy_(torch.as_tensor(escalas_series))
        surrogate = UniversalLatentSurrogate(len(nomes_inc), model_ae.latent_dim).to(device)
        pinn = CMG_GEM_3D_PINN_Loss(cfg.PROPRIEDADES_MALHA, geometria, mascara_np).to(device)
        otimizador = torch.optim.AdamW(list(model_ae.parameters()) + list(surrogate.parameters()),
                                       lr=cfg.TAXA_APRENDIZADO, weight_decay=1e-4)
        agendador = torch.optim.lr_scheduler.CosineAnnealingLR(otimizador, T_max=max(cfg.EPOCAS, 1))
        concluir_etapa("ETAPA 2.4")
    except Exception as e:
        tratar_erro_etapa("ETAPA 2.4 (Instanciação das Redes)", e,
                          "Em caso de falta de memória, reduza TAMANHO_LOTE ou fixe LATENT_DIM menor.")

    # --------------------------------------------------------------------------
    # 2.5 TREINAMENTO COM VALIDAÇÃO CEGA E MELHOR CHECKPOINT
    # --------------------------------------------------------------------------
    iniciar_etapa("ETAPA 2.5", "Treinamento híbrido (dados CMG + PINN) com validação cega")
    try:
        melhor, melhor_estado, historico = float("inf"), None, []
        for epoca in range(cfg.EPOCAS):
            model_ae.train()
            surrogate.train()
            soma, n_lotes, partes_ult, pinn_ult = 0.0, 0, {}, {}
            for lote in loader:
                perda, partes_ult, p_pinn = passo_lote(lote, treinar=True, epoca=epoca)
                pinn_ult = p_pinn or pinn_ult
                soma += perda
                n_lotes += 1
            agendador.step()
            val = avaliar_validacao(ds_val)
            historico.append({"epoca": epoca + 1, "perda_treino": soma / n_lotes, "perda_val": val["perda"],
                              "peso_pinn": peso_pinn(epoca)})
            print(f" -> Época {epoca + 1:03d}/{cfg.EPOCAS} | treino={soma / n_lotes:.5f} | "
                  f"validação={val['perda']:.5f} | " +
                  " ".join(f"{k}={v:.4f}" for k, v in partes_ult.items()) +
                  (" | PINN[" + " ".join(f"{k}={v:.3g}" for k, v in pinn_ult.items()) + "]" if pinn_ult else ""),
                  flush=True)
            if val["perda"] < melhor:
                melhor = val["perda"]
                melhor_estado = ({k: v.clone() for k, v in model_ae.state_dict().items()},
                                 {k: v.clone() for k, v in surrogate.state_dict().items()})
        model_ae.load_state_dict(melhor_estado[0])
        surrogate.load_state_dict(melhor_estado[1])
        concluir_etapa("ETAPA 2.5", f"Melhor perda de validação: {melhor:.5f}")
    except Exception as e:
        tratar_erro_etapa("ETAPA 2.5 (Treinamento)", e,
                          "Reduza TAMANHO_LOTE ou TAXA_APRENDIZADO; verifique NaN nos .sr3.")

    # --------------------------------------------------------------------------
    # 2.6 RELATÓRIO DE VALIDAÇÃO CEGA E SALVAMENTO DO ROM
    # --------------------------------------------------------------------------
    iniciar_etapa("ETAPA 2.6", "Métricas de validação cega e salvamento do ROM")
    try:
        val = avaliar_validacao(ds_val)
        print(" -> RMSE dos campos (unidades físicas, caminho Surrogate -> Decoder):", flush=True)
        for p, r, s in zip(cfg.PROPRIEDADES_MALHA, val["rmse_canais"], escalas):
            print(f"      {p:<10} RMSE = {r:.5g}   ({100 * r / s:.2f}% da escala {s:.4g})", flush=True)
        print(" -> Erro absoluto médio das séries escalares (% da escala da série):", flush=True)
        for n, e_rel, s in zip(nomes_series, val["erro_rel_series"], escalas_series):
            print(f"      {n:<22} {100 * e_rel:.2f}%   (escala {s:.4g})", flush=True)
        print(f" -> Tempo de inferência do ROM: {1e3 * val['tempo_rom_por_passo_s']:.2f} ms por mapa 3D", flush=True)

        falhas = arrays_base["falhas"]
        mascara_falhas = np.zeros((ni, nj, nk), dtype=bool)
        for info in falhas.values():
            c = info["celulas"]
            if len(c):
                mascara_falhas[c[:, 0], c[:, 1], c[:, 2]] = True

        os.makedirs(os.path.dirname(os.path.abspath(cfg.ARQUIVO_ROM)), exist_ok=True)
        salvar_rom(cfg.ARQUIVO_ROM, model_ae, surrogate, {
            "config_incertezas": cfg.CONFIG_INCERTEZAS,
            "grid_props": list(cfg.PROPRIEDADES_MALHA),
            "series_nomes": nomes_series,
            "series_config": cfg.SERIES_ESCALARES,
            "dimensoes": (ni, nj, nk),
            "data_inicial": data_inicial.isoformat(),
            "horizonte_dias": horizonte_dias,
            "mascara_ativa": torch.as_tensor(mascara_np > 0),
            "mascara_falhas": torch.as_tensor(mascara_falhas & (mascara_np > 0)),
            "metricas_validacao": {"rmse_canais": val["rmse_canais"].tolist(),
                                   "erro_rel_series": val["erro_rel_series"].tolist(),
                                   "tempo_rom_por_passo_s": val["tempo_rom_por_passo_s"]},
            "historico": historico,
            "ids_treino": [r["id"] for r in conjuntos["TREINO"]],
            "ids_validacao": [r["id"] for r in conjuntos["VALIDACAO_CEGA"]],
        })
        concluir_etapa("ETAPA 2.6")
    except Exception as e:
        tratar_erro_etapa("ETAPA 2.6 (Validação e Salvamento)", e,
                          "Verifique permissão de escrita em ARQUIVO_ROM.")
