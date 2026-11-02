"""
ETAPA 3 - AVALIAÇÃO ESTOCÁSTICA E QUANTIFICAÇÃO DE RISCO NO ROM (MONTE CARLO)

Entrada : rom_unisim_calibrado.pt (etapa 2). O horizonte temporal, as incertezas e as
          escalas vêm do próprio .pt, então o Monte Carlo usa o mesmo horizonte das simulações.
Saída   : PASTA_RESULTADOS/
          - resultados_risco_rom.xlsx
              Series_P10_P50_P90   curvas de cada série escalar no tempo
              IPCC                 retenção de CO2 (P10/P50/P90) e P(retenção >= meta)
              Excedencia           probabilidade de excedência ano a ano de cada critério
              Importancia_Final    medida de importância (Sobol S1 e ST) no fim do horizonte
              Importancia_Tempo    índice total ST de cada incerteza ao longo do tempo
          - mapas_risco_<data>.npz  mapas 3D P10/P50/P90 por canal e P(Sg > limiar)
"""

from rom_utils import (aviso, carregar_config, concluir_etapa, configurar_console, iniciar_etapa,
                       tratar_erro_etapa)

configurar_console()
iniciar_etapa("ETAPA 3.0", "Importação de bibliotecas, configuração e carregamento do ROM")
try:
    import os
    from datetime import datetime, timedelta

    import numpy as np
    import pandas as pd
    import torch

    from rom_amostragem import CustomLHSSampler, NormalizadorEntradas
    from rom_cmg_io import somar_anos
    from rom_modelo import carregar_rom

    cfg = carregar_config()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_ae, surrogate, pacote = carregar_rom(cfg.ARQUIVO_ROM, device)
    concluir_etapa("ETAPA 3.0", f"ROM carregado de '{cfg.ARQUIVO_ROM}' em {device}.")
except Exception as e:
    tratar_erro_etapa("ETAPA 3.0 (Carregamento do ROM)", e,
                      "Rode a etapa 2 antes e confira ARQUIVO_ROM em config_estudo.py.")


# ------------------------------------------------------------------------------
# Avaliação vetorizada do ROM
# ------------------------------------------------------------------------------
@torch.no_grad()
def avaliar_series(params_norm, t_norm, lote=8192):
    """Séries escalares físicas (N, T, S) para N cenários em T instantes (só Surrogate + cabeça)."""
    N, T = params_norm.shape[0], t_norm.shape[0]
    p = params_norm.repeat_interleave(T, dim=0)
    t = t_norm.repeat(N).view(-1, 1)
    saida = []
    for ini in range(0, p.shape[0], lote):
        z = surrogate(p[ini:ini + lote].to(device), t[ini:ini + lote].to(device))
        saida.append(model_ae.series_para_fisico(model_ae.special_head(z)).cpu())
    return torch.cat(saida).view(N, T, -1).numpy().astype(np.float64)


@torch.no_grad()
def decodificar(params_norm_lote, t_norm_valor):
    t = torch.full((params_norm_lote.shape[0], 1), float(t_norm_valor), device=device)
    z = surrogate(params_norm_lote.to(device), t)
    return model_ae.para_fisico(model_ae.decode(z, mascara))


def retencao_ipcc(series):
    """retenção(t) = retido(t) / [retido(t0) + injetado(t) - produzido(t)] para cada cenário."""
    crit = cfg.CRITERIO_IPCC
    idx = {n: i for i, n in enumerate(nomes_series)}
    retido = sum(series[..., idx[n]] for n in crit["retido"])
    esperado = retido[:, :1] + series[..., idx[crit["injetado"]]]
    if crit.get("produzido"):
        esperado = esperado - series[..., idx[crit["produzido"]]]
    return retido / np.where(np.abs(esperado) > 1e-12, esperado, np.nan)


def percentis(dados):
    return {"P10": np.nanpercentile(dados, 10, axis=0), "P50": np.nanpercentile(dados, 50, axis=0),
            "P90": np.nanpercentile(dados, 90, axis=0), "Media": np.nanmean(dados, axis=0),
            "Desvio_Padrao": np.nanstd(dados, axis=0)}


def indices_sobol(f_a, f_b, f_ab):
    """
    Medida de importância baseada em variância (fração da variância explicada por cada incerteza).
    S1 (efeito principal, Saltelli 2010) e ST (efeito total, Jansen 1999).
    f_a, f_b: (N, ...); f_ab: (d, N, ...)
    """
    var = np.nanvar(np.concatenate([f_a, f_b], axis=0), axis=0)
    var = np.where(var > 0, var, np.nan)
    s1 = np.nanmean(f_b[None] * (f_ab - f_a[None]), axis=1) / var
    st = 0.5 * np.nanmean((f_a[None] - f_ab) ** 2, axis=1) / var
    return s1, st


if __name__ == "__main__":
    nomes_series = pacote["series_nomes"]
    config_inc = pacote["config_incertezas"]
    nomes_inc = list(config_inc)
    ni, nj, nk = pacote["dimensoes"]
    mascara = pacote["mascara_ativa"].to(device).float()
    mascara_falhas = pacote["mascara_falhas"].to(device)
    grid_props = [p.upper() for p in pacote["grid_props"]]
    normalizador = NormalizadorEntradas(config_inc)
    sampler = CustomLHSSampler(config_inc, seed=cfg.SEMENTE)
    os.makedirs(cfg.PASTA_RESULTADOS, exist_ok=True)

    # --------------------------------------------------------------------------
    # 3.1 EIXO TEMPORAL A PARTIR DO HORIZONTE DAS SIMULAÇÕES
    # --------------------------------------------------------------------------
    iniciar_etapa("ETAPA 3.1", "Eixo temporal do Monte Carlo (horizonte lido das simulações CMG)")
    try:
        horizonte_dados = float(pacote.get("horizonte_dados_dias", pacote["horizonte_dias"]))
        horizonte = float(pacote.get("horizonte_fisica_dias", horizonte_dados))
        horizonte_norm = float(pacote.get("horizonte_normalizacao_dias", horizonte_dados))
        data0 = datetime.fromisoformat(pacote["data_inicial"])
        data_fim = data0 + timedelta(days=horizonte)
        data_fim_dados = data0 + timedelta(days=horizonte_dados)
        datas, k = [data0], 1
        while True:
            d = somar_anos(data0, k * cfg.PASSO_TEMPO_MC_ANOS)
            if d >= data_fim:
                break
            datas.append(d)
            k += 1
        datas.append(data_fim)
        if data_fim_dados < data_fim and data_fim_dados not in datas:
            datas = sorted(datas + [data_fim_dados])
        dias = np.array([(d - data0).total_seconds() / 86400.0 for d in datas])
        t_norm = torch.as_tensor(dias / horizonte_norm, dtype=torch.float32)
        rotulos = [f"{d:%Y-%m-%d}" for d in datas]
        regimes = ["calibrado_dados" if x <= horizonte_dados + 1e-6 else "extrapolado_fisica" for x in dias]
        if horizonte > horizonte_dados:
            aviso(f"De {data_fim_dados:%Y-%m-%d} a {data_fim:%Y-%m-%d} não há dados do CMG: o ROM ali é "
                  f"restringido só pela física (operação '{pacote.get('operacao_pos_horizonte')}'). "
                  "Esses instantes saem marcados como 'extrapolado_fisica'.")
        concluir_etapa("ETAPA 3.1", f"{len(datas)} instantes de {rotulos[0]} a {rotulos[-1]} ({horizonte:g} dias).")
    except Exception as e:
        tratar_erro_etapa("ETAPA 3.1 (Eixo Temporal)", e)

    # --------------------------------------------------------------------------
    # 3.2 MONTE CARLO DAS SÉRIES ESCALARES E CRITÉRIO DO IPCC
    # --------------------------------------------------------------------------
    iniciar_etapa("ETAPA 3.2", f"Monte Carlo com {cfg.N_REALIZACOES_MC} realizações LHS: séries e IPCC")
    try:
        matriz_mc, _ = sampler.amostrar_lhs(cfg.N_REALIZACOES_MC, seed=cfg.SEMENTE + 100)
        params_mc = normalizador.normalizar(matriz_mc)
        series_mc = avaliar_series(params_mc, t_norm)                  # (N, T, S)

        linhas_series = []
        for s, nome in enumerate(nomes_series):
            est = percentis(series_mc[..., s])
            for t, rot in enumerate(rotulos):
                linhas_series.append({"Serie": nome, "Data": rot, "Dias": dias[t], "Regime": regimes[t],
                                      **{k: float(v[t]) for k, v in est.items()}})

        df_ipcc = pd.DataFrame()
        fracao_perdida = None
        crit = cfg.CRITERIO_IPCC
        usados = crit["retido"] + [crit["injetado"]] + ([crit["produzido"]] if crit.get("produzido") else [])
        if all(n in nomes_series for n in usados):
            retencao = retencao_ipcc(series_mc)                         # (N, T)
            fracao_perdida = 1.0 - retencao
            est = percentis(retencao)
            df_ipcc = pd.DataFrame({
                "Data": rotulos, "Dias": dias, "Regime": regimes,
                "Retencao_P10": est["P10"], "Retencao_P50": est["P50"], "Retencao_P90": est["P90"],
                "Retencao_Media": est["Media"],
                "Prob_Atende_Meta": np.nanmean(retencao >= crit["meta_retencao"], axis=0),
                "Fracao_Perdida_Media": np.nanmean(fracao_perdida, axis=0),
            })
            final = df_ipcc.iloc[-1]
            print(f" -> IPCC no fim do horizonte ({rotulos[-1]}): retenção P50 = {final['Retencao_P50']:.4%}, "
                  f"P(retenção >= {crit['meta_retencao']:.0%}) = {final['Prob_Atende_Meta']:.1%}", flush=True)
        else:
            aviso(f"CRITERIO_IPCC usa séries que não foram treinadas ({usados}); IPCC não calculado.")
        concluir_etapa("ETAPA 3.2")
    except Exception as e:
        tratar_erro_etapa("ETAPA 3.2 (Monte Carlo das Séries)", e)

    # --------------------------------------------------------------------------
    # 3.3 PROBABILIDADE DE EXCEDÊNCIA ANO A ANO
    # --------------------------------------------------------------------------
    iniciar_etapa("ETAPA 3.3", "Probabilidade de excedência por instante (fração de realizações acima do limiar)")
    try:
        linhas_exc = []
        for crit_exc in cfg.CRITERIOS_EXCEDENCIA:
            nome = crit_exc["nome"]
            if crit_exc["tipo"] == "serie":
                if crit_exc["serie"] == "fracao_perdida_ipcc":
                    valores = fracao_perdida
                elif crit_exc["serie"] in nomes_series:
                    valores = series_mc[..., nomes_series.index(crit_exc["serie"])]
                else:
                    valores = None
                if valores is None:
                    aviso(f"Critério '{nome}': série '{crit_exc['serie']}' indisponível.")
                    continue
                acima = valores > crit_exc["limiar"] if crit_exc.get("sentido", ">") == ">" else valores < crit_exc["limiar"]
                prob = np.mean(acima, axis=0)
                n_usado = valores.shape[0]
            elif crit_exc["tipo"] == "pluma":
                prop = crit_exc["propriedade"].upper()
                if prop not in grid_props:
                    aviso(f"Critério '{nome}': propriedade {prop} não está no ROM.")
                    continue
                zona = crit_exc["zona"]
                if zona == "falhas":
                    mascara_zona = mascara_falhas.clone()
                else:
                    k1, k2 = zona["camadas_k"]
                    mascara_zona = torch.zeros((ni, nj, nk), dtype=torch.bool, device=device)
                    mascara_zona[:, :, k1 - 1:k2] = True
                mascara_zona &= mascara > 0
                if not bool(mascara_zona.any()):
                    aviso(f"Critério '{nome}': zona sem blocos ativos.")
                    continue
                c = grid_props.index(prop)
                n_usado = min(cfg.N_REALIZACOES_PLUMA, params_mc.shape[0])
                prob = np.zeros(len(dias))
                for t, tn in enumerate(t_norm):
                    atingiu = 0
                    for ini in range(0, n_usado, 16):
                        campo = decodificar(params_mc[ini:min(ini + 16, n_usado)], tn)[:, c]
                        atingiu += int(((campo > crit_exc["limiar"]) & mascara_zona).flatten(1).any(dim=1).sum())
                    prob[t] = atingiu / n_usado
            else:
                aviso(f"Critério '{nome}': tipo desconhecido '{crit_exc['tipo']}'.")
                continue
            for t, rot in enumerate(rotulos):
                linhas_exc.append({"Criterio": nome, "Data": rot, "Dias": dias[t], "Regime": regimes[t],
                                   "Probabilidade_Excedencia": float(prob[t]), "N_Realizacoes": n_usado})
            print(f" -> {nome:<45} P(fim) = {prob[-1]:.2%} | máx = {np.max(prob):.2%}", flush=True)
        concluir_etapa("ETAPA 3.3", f"{len(cfg.CRITERIOS_EXCEDENCIA)} critério(s) avaliado(s).")
    except Exception as e:
        tratar_erro_etapa("ETAPA 3.3 (Probabilidade de Excedência)", e,
                          "Reduza N_REALIZACOES_PLUMA se faltar memória/tempo nos critérios espaciais.")

    # --------------------------------------------------------------------------
    # 3.4 MEDIDA DE IMPORTÂNCIA (SOBOL) DAS INCERTEZAS
    # --------------------------------------------------------------------------
    iniciar_etapa("ETAPA 3.4", f"Medida de importância por variância (Sobol, N={cfg.N_BASE_SOBOL})")
    try:
        d = len(nomes_inc)
        a_fis, _ = sampler.amostrar_lhs(cfg.N_BASE_SOBOL, seed=cfg.SEMENTE + 200)
        b_fis, _ = sampler.amostrar_lhs(cfg.N_BASE_SOBOL, seed=cfg.SEMENTE + 300)
        a_n, b_n = normalizador.normalizar(a_fis), normalizador.normalizar(b_fis)
        ab_n = a_n.unsqueeze(0).repeat(d, 1, 1)
        for i in range(d):
            ab_n[i, :, i] = b_n[:, i]
        f_a, f_b = avaliar_series(a_n, t_norm), avaliar_series(b_n, t_norm)
        f_ab = avaliar_series(ab_n.reshape(-1, d), t_norm).reshape(d, cfg.N_BASE_SOBOL, len(dias), -1)
        saidas = list(nomes_series)
        if fracao_perdida is not None:
            f_a = np.concatenate([f_a, retencao_ipcc(f_a)[..., None]], axis=-1)
            f_b = np.concatenate([f_b, retencao_ipcc(f_b)[..., None]], axis=-1)
            f_ab = np.concatenate([f_ab, np.stack([retencao_ipcc(x) for x in f_ab])[..., None]], axis=-1)
            saidas.append("retencao_ipcc")
        s1, st = indices_sobol(f_a, f_b, f_ab)                          # (d, T, saídas)

        linhas_imp, linhas_imp_t = [], []
        for o, saida in enumerate(saidas):
            ordem = np.argsort(-np.nan_to_num(st[:, -1, o]))
            for rank, i in enumerate(ordem, start=1):
                linhas_imp.append({"Saida": saida, "Incerteza": nomes_inc[i], "Ranking": rank,
                                   "S1_efeito_principal": float(s1[i, -1, o]),
                                   "ST_efeito_total": float(st[i, -1, o])})
            for i in range(d):
                for t, rot in enumerate(rotulos):
                    linhas_imp_t.append({"Saida": saida, "Incerteza": nomes_inc[i], "Data": rot,
                                         "Regime": regimes[t],
                                         "ST_efeito_total": float(st[i, t, o])})
            print(f" -> {saida:<22} mais importante no fim: {nomes_inc[ordem[0]]} "
                  f"(ST={st[ordem[0], -1, o]:.3f})", flush=True)
        concluir_etapa("ETAPA 3.4", f"{cfg.N_BASE_SOBOL * (d + 2)} avaliações do ROM por instante.")
    except Exception as e:
        tratar_erro_etapa("ETAPA 3.4 (Medida de Importância)", e, "Reduza N_BASE_SOBOL se faltar memória.")

    # --------------------------------------------------------------------------
    # 3.5 MAPAS 3D (PERCENTIS REAIS POR BLOCO) E PROBABILIDADE DA PLUMA
    # --------------------------------------------------------------------------
    iniciar_etapa("ETAPA 3.5", "Mapas 3D de percentis e probabilidade da pluma")
    try:
        if cfg.DATA_MAPAS_3D:
            data_alvo = datetime.strptime(cfg.DATA_MAPAS_3D, "%Y-%m-%d")
            dias_alvo = min(max((data_alvo - data0).total_seconds() / 86400.0, 0.0), horizonte)
        else:
            data_alvo, dias_alvo = data_fim, horizonte
        t_alvo = dias_alvo / horizonte_norm
        if dias_alvo > horizonte_dados:
            aviso(f"Mapas 3D em {data_alvo:%Y-%m-%d}: instante sem dados do CMG (extrapolado pela física).")
        ativos = mascara.reshape(-1) > 0
        n_at, n_bins, n_mc = int(ativos.sum()), 100, params_mc.shape[0]
        idx_sg = grid_props.index("SG") if "SG" in grid_props else None

        # Histograma por bloco: percentis empíricos sem guardar todos os cenários na memória
        limites, contagens = None, None
        cont_pluma = torch.zeros(n_at, device=device)
        for ini in range(0, n_mc, 16):
            campos = decodificar(params_mc[ini:ini + 16], t_alvo).flatten(2)[:, :, ativos]   # (b, C, n_at)
            if limites is None:
                lo = campos.amin(dim=(0, 2))
                hi = campos.amax(dim=(0, 2))
                folga = 0.25 * (hi - lo) + 1e-6
                limites = (torch.clamp(lo - folga, min=0.0), hi + folga)
                contagens = torch.zeros(len(grid_props), n_at * n_bins, device=device)
            for c in range(len(grid_props)):
                lo_c, hi_c = limites[0][c], limites[1][c]
                bins = ((campos[:, c] - lo_c) / (hi_c - lo_c) * n_bins).long().clamp(0, n_bins - 1)
                lin = (torch.arange(n_at, device=device) * n_bins + bins).flatten()
                contagens[c].index_add_(0, lin, torch.ones_like(lin, dtype=torch.float32))
            if idx_sg is not None:
                cont_pluma += (campos[:, idx_sg] > cfg.LIMIAR_SG_PLUMA).float().sum(dim=0)

        def mapa_3d(valores_ativos):
            cheio = torch.zeros(ni * nj * nk, device=device)
            cheio[ativos] = valores_ativos
            return cheio.view(ni, nj, nk).cpu().numpy()

        mapas = {}
        for c, prop in enumerate(grid_props):
            cdf = torch.cumsum(contagens[c].view(n_at, n_bins), dim=1) / n_mc
            largura = (limites[1][c] - limites[0][c]) / n_bins
            for q in (10, 50, 90):
                b = torch.searchsorted(cdf, torch.full((n_at, 1), q / 100.0, device=device)).clamp(max=n_bins - 1)
                mapas[f"{prop}_P{q}"] = mapa_3d(limites[0][c] + (b.view(-1).float() + 0.5) * largura)
        if idx_sg is not None:
            mapas[f"Prob_SG_maior_{cfg.LIMIAR_SG_PLUMA}"] = mapa_3d(cont_pluma / n_mc)
        mapas["mascara_ativa"] = pacote["mascara_ativa"].numpy()
        caminho_npz = os.path.join(cfg.PASTA_RESULTADOS, f"mapas_risco_{data_alvo:%Y-%m-%d}.npz")
        np.savez_compressed(caminho_npz, **mapas)
        concluir_etapa("ETAPA 3.5", f"{len(mapas)} mapas 3D ({ni}x{nj}x{nk}) salvos em '{caminho_npz}'.")
    except Exception as e:
        tratar_erro_etapa("ETAPA 3.5 (Mapas 3D)", e, "Reduza N_REALIZACOES_MC se faltar memória.")

    # --------------------------------------------------------------------------
    # 3.6 EXPORTAÇÃO
    # --------------------------------------------------------------------------
    iniciar_etapa("ETAPA 3.6", "Exportação dos resultados para Excel")
    try:
        caminho_xlsx = os.path.join(cfg.PASTA_RESULTADOS, "resultados_risco_rom.xlsx")
        with pd.ExcelWriter(caminho_xlsx, engine="openpyxl") as w:
            pd.DataFrame(linhas_series).to_excel(w, sheet_name="Series_P10_P50_P90", index=False)
            if not df_ipcc.empty:
                df_ipcc.to_excel(w, sheet_name="IPCC", index=False)
            pd.DataFrame(linhas_exc).to_excel(w, sheet_name="Excedencia", index=False)
            pd.DataFrame(linhas_imp).to_excel(w, sheet_name="Importancia_Final", index=False)
            pd.DataFrame(linhas_imp_t).to_excel(w, sheet_name="Importancia_Tempo", index=False)
            pd.DataFrame([{"Incerteza": n, **{k: str(v) for k, v in s.items()}}
                          for n, s in config_inc.items()]).to_excel(w, sheet_name="Incertezas", index=False)
        concluir_etapa("ETAPA 3.6", f"Resultados em '{caminho_xlsx}'.")
    except Exception as e:
        tratar_erro_etapa("ETAPA 3.6 (Exportação)", e, "Feche o Excel se o arquivo estiver aberto.")
