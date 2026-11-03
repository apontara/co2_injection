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

Desempenho: as séries e o Sobol só usam o Surrogate (MLP) e são rápidos. O caro é decodificar
mapas 3D (critérios de pluma e mapas de percentis): cada mapa é decodificado uma vez e serve a
todos os critérios de pluma daquele instante; com o ROM POD só os blocos das zonas são calculados.

Salvamento automático (SALVAMENTO_AUTOMATICO): cada seção concluída, e a cada minuto o andamento
dos critérios de pluma, vão para PASTA_RESULTADOS/autosave_etapa3.pkl. Se a execução cair, a
próxima continua de onde parou (com o mesmo ROM e os mesmos parâmetros). `--do-zero` descarta.
"""

from rom_utils import (aviso, carregar_config, concluir_etapa, configurar_console, iniciar_etapa, progresso,
                       salvar_atomico, tratar_erro_etapa)

configurar_console()
iniciar_etapa("ETAPA 3.0", "Importação de bibliotecas, configuração e carregamento do ROM")
try:
    import hashlib
    import os
    import pickle
    import sys
    import time
    from datetime import datetime, timedelta

    import numpy as np
    import pandas as pd
    import torch

    from rom_amostragem import CustomLHSSampler, NormalizadorEntradas
    from rom_cmg_io import somar_anos
    from rom_modelo import ROMPOD, carregar_rom

    cfg = carregar_config()
    pedido = str(getattr(cfg, "DISPOSITIVO", "auto")).lower()
    device = torch.device("cuda" if torch.cuda.is_available() and pedido != "cpu" else "cpu")
    model_ae, surrogate, pacote = carregar_rom(cfg.ARQUIVO_ROM, device)
    POD = isinstance(model_ae, ROMPOD)
    LOTE_MAPAS = 512 if POD else (64 if device.type == "cuda" else 32)
    N_MAPAS = int(getattr(cfg, "N_REALIZACOES_MAPAS", None) or cfg.N_REALIZACOES_MC)
    SALVAMENTO_AUTOMATICO = bool(getattr(cfg, "SALVAMENTO_AUTOMATICO", True))
    ARQUIVO_AUTOSAVE = os.path.join(cfg.PASTA_RESULTADOS, "autosave_etapa3.pkl")
    concluir_etapa("ETAPA 3.0", f"ROM ({'POD' if POD else 'Autoencoder'}) carregado de '{cfg.ARQUIVO_ROM}' "
                                f"em {device}.")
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
def decodificar_ativos(params_norm_lote, t_norm_valor, linhas=None):
    """
    Campos físicos (b, C, n) nos blocos ativos, na ordem de `ativos_flat`; `linhas` restringe a um
    subconjunto deles. O POD calcula só esses blocos; o autoencoder decodifica a malha toda.
    """
    t = torch.full((params_norm_lote.shape[0], 1), float(t_norm_valor), device=device)
    z = surrogate(params_norm_lote.to(device), t)
    if POD:
        x = model_ae.decode_ativos(z, ordem_pod if linhas is None else ordem_pod[linhas])
    else:
        x = model_ae.decode(z, mascara).flatten(2)[:, :, ativos_flat]
        x = x if linhas is None else x[:, :, linhas]
    return x * model_ae.escalas.view(1, -1, 1)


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


# ------------------------------------------------------------------------------
# Salvamento automático
# ------------------------------------------------------------------------------
def assinatura_execucao():
    """O que precisa ser igual para continuar uma execução: o ROM e os parâmetros do Monte Carlo."""
    st = os.stat(cfg.ARQUIVO_ROM)
    params = {k: getattr(cfg, k, None) for k in (
        "N_REALIZACOES_MC", "PASSO_TEMPO_MC_ANOS", "SEMENTE", "N_REALIZACOES_PLUMA", "N_REALIZACOES_MAPAS",
        "N_BASE_SOBOL", "CRITERIOS_EXCEDENCIA", "CRITERIO_IPCC", "DATA_MAPAS_3D", "LIMIAR_SG_PLUMA")}
    texto = repr((os.path.abspath(cfg.ARQUIVO_ROM), st.st_size, int(st.st_mtime), sorted(params.items())))
    return hashlib.sha1(texto.encode()).hexdigest()


def carregar_autosave():
    if "--do-zero" in sys.argv and os.path.isfile(ARQUIVO_AUTOSAVE):
        os.remove(ARQUIVO_AUTOSAVE)
        print(" -> Salvamento automático anterior descartado (--do-zero).", flush=True)
    if not SALVAMENTO_AUTOMATICO or not os.path.isfile(ARQUIVO_AUTOSAVE):
        return {}
    try:
        with open(ARQUIVO_AUTOSAVE, "rb") as f:
            salvo = pickle.load(f)
    except Exception as e:
        aviso(f"Salvamento automático ilegível ({e}); recomeçando do zero.")
        return {}
    if salvo.get("assinatura") != assinatura:
        aviso("O salvamento automático é de outro ROM ou de outros parâmetros; recomeçando do zero.")
        return {}
    print(f" -> Retomando a execução salva em {salvo['salvo_em'][:16].replace('T', ' ')} "
          f"(seções já concluídas: {sorted(salvo['secoes']) or 'nenhuma'}).", flush=True)
    return salvo["secoes"]


def salvar_secao(nome, dados):
    secoes[nome] = dados
    if not SALVAMENTO_AUTOMATICO:
        return
    pacote_salvo = {"assinatura": assinatura, "salvo_em": datetime.now().isoformat(), "secoes": secoes}

    def gravar(caminho):
        with open(caminho, "wb") as f:
            pickle.dump(pacote_salvo, f)
    salvar_atomico(gravar, ARQUIVO_AUTOSAVE)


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
    ativos_flat = torch.nonzero(mascara.reshape(-1) > 0).view(-1)          # blocos ativos (ordem i, j, k)
    ordem_pod = torch.argsort(model_ae.indices) if POD else None          # linhas do POD nessa mesma ordem
    assinatura = assinatura_execucao()
    secoes = carregar_autosave()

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

        # Peso de cada seção na barra de progresso: proporcional aos mapas 3D que ela decodifica
        n_pluma_crit = sum(1 for c in cfg.CRITERIOS_EXCEDENCIA if c.get("tipo") == "pluma")
        custo_pluma = len(dias) * min(cfg.N_REALIZACOES_PLUMA, cfg.N_REALIZACOES_MC) if n_pluma_crit else 0
        custo_mapas = min(N_MAPAS, cfg.N_REALIZACOES_MC)
        fator = 0.1 if POD else 1.0
        trabalho = {"3.2": 1.0, "3.3": 1.0 + fator * custo_pluma / 50.0, "3.4": 2.0,
                    "3.5": 1.0 + fator * custo_mapas / 50.0, "3.6": 0.5}
        total_trabalho = sum(trabalho.values())

        def avancar(secao, fracao_secao, texto):
            antes = sum(v for k, v in trabalho.items() if k < secao)
            progresso((antes + trabalho[secao] * fracao_secao) / total_trabalho, texto)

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
        avancar("3.2", 1.0, "séries e IPCC")
        concluir_etapa("ETAPA 3.2")
    except Exception as e:
        tratar_erro_etapa("ETAPA 3.2 (Monte Carlo das Séries)", e)

    # --------------------------------------------------------------------------
    # 3.3 PROBABILIDADE DE EXCEDÊNCIA ANO A ANO
    # --------------------------------------------------------------------------
    iniciar_etapa("ETAPA 3.3", "Probabilidade de excedência por instante (fração de realizações acima do limiar)")
    try:
        linhas_exc, plumas = [], []

        def registrar(nome, prob, n_usado):
            for t, rot in enumerate(rotulos):
                linhas_exc.append({"Criterio": nome, "Data": rot, "Dias": dias[t], "Regime": regimes[t],
                                   "Probabilidade_Excedencia": float(prob[t]), "N_Realizacoes": n_usado})
            print(f" -> {nome:<45} P(fim) = {prob[-1]:.2%} | máx = {np.max(prob):.2%}", flush=True)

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
                registrar(nome, np.mean(acima, axis=0), valores.shape[0])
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
                # zona como posições na lista de blocos ativos
                linhas_zona = torch.nonzero(mascara_zona.reshape(-1)[ativos_flat]).view(-1)
                plumas.append({"nome": nome, "canal": grid_props.index(prop), "linhas": linhas_zona,
                               "limiar": crit_exc["limiar"], "sentido": crit_exc.get("sentido", ">")})
            else:
                aviso(f"Critério '{nome}': tipo desconhecido '{crit_exc['tipo']}'.")

        if plumas:
            # Cada mapa é decodificado uma vez por instante e serve a todos os critérios de pluma;
            # só os blocos das zonas (união) são guardados (e, no POD, calculados).
            uniao = torch.unique(torch.cat([p["linhas"] for p in plumas]))
            posicao = torch.full((len(ativos_flat),), -1, dtype=torch.long, device=device)
            posicao[uniao] = torch.arange(len(uniao), device=device)
            for p in plumas:
                p["na_uniao"] = posicao[p["linhas"]]
            n_usado = min(cfg.N_REALIZACOES_PLUMA, params_mc.shape[0])
            parcial = secoes.get("3.3_parcial", {"t": 0, "atingiu": np.zeros((len(plumas), len(dias)))})
            if parcial["t"]:
                print(f" -> Critérios de pluma: retomando no instante {parcial['t'] + 1} de {len(dias)}.", flush=True)
            ultimo_salvamento = time.time()
            for t in range(parcial["t"], len(dias)):
                for ini in range(0, n_usado, LOTE_MAPAS):
                    campos = decodificar_ativos(params_mc[ini:min(ini + LOTE_MAPAS, n_usado)], t_norm[t], uniao)
                    for j, p in enumerate(plumas):
                        v = campos[:, p["canal"]][:, p["na_uniao"]]
                        fora = v > p["limiar"] if p["sentido"] == ">" else v < p["limiar"]
                        parcial["atingiu"][j, t] += int(fora.any(dim=1).sum())
                    avancar("3.3", (t + min(ini + LOTE_MAPAS, n_usado) / n_usado) / len(dias),
                            f"critérios de pluma: instante {t + 1} de {len(dias)}")
                parcial["t"] = t + 1
                if time.time() - ultimo_salvamento >= 60:
                    salvar_secao("3.3_parcial", parcial)
                    ultimo_salvamento = time.time()
            for j, p in enumerate(plumas):
                registrar(p["nome"], parcial["atingiu"][j] / n_usado, n_usado)
        salvar_secao("3.3_parcial", parcial if plumas else {"t": len(dias)})
        avancar("3.3", 1.0, "excedência")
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
        avancar("3.4", 1.0, "importância (Sobol)")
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
        caminho_npz = os.path.join(cfg.PASTA_RESULTADOS, f"mapas_risco_{data_alvo:%Y-%m-%d}.npz")
        if secoes.get("3.5") == caminho_npz and os.path.isfile(caminho_npz):
            print(f" -> Mapas já calculados nesta execução: {caminho_npz}", flush=True)
        else:
            if dias_alvo > horizonte_dados:
                aviso(f"Mapas 3D em {data_alvo:%Y-%m-%d}: instante sem dados do CMG (extrapolado pela física).")
            n_at, n_bins = len(ativos_flat), 100
            n_mc = min(N_MAPAS, params_mc.shape[0])
            if n_mc < params_mc.shape[0]:
                print(f" -> Mapas com {n_mc} das {params_mc.shape[0]} realizações (N_REALIZACOES_MAPAS).", flush=True)
            idx_sg = grid_props.index("SG") if "SG" in grid_props else None

            # Histograma por bloco: percentis empíricos sem guardar todos os cenários na memória
            limites, contagens = None, None
            cont_pluma = torch.zeros(n_at, device=device)
            base_bloco = torch.arange(n_at, device=device) * n_bins
            for ini in range(0, n_mc, LOTE_MAPAS):
                campos = decodificar_ativos(params_mc[ini:min(ini + LOTE_MAPAS, n_mc)], t_alvo)   # (b, C, n_at)
                if limites is None:
                    lo = campos.amin(dim=(0, 2))
                    hi = campos.amax(dim=(0, 2))
                    folga = 0.25 * (hi - lo) + 1e-6
                    limites = (torch.clamp(lo - folga, min=0.0), hi + folga)
                    contagens = torch.zeros(len(grid_props), n_at * n_bins, device=device)
                for c in range(len(grid_props)):
                    lo_c, hi_c = limites[0][c], limites[1][c]
                    bins = ((campos[:, c] - lo_c) / (hi_c - lo_c) * n_bins).long().clamp(0, n_bins - 1)
                    contagens[c] += torch.bincount((base_bloco + bins).flatten(), minlength=n_at * n_bins).float()
                if idx_sg is not None:
                    cont_pluma += (campos[:, idx_sg] > cfg.LIMIAR_SG_PLUMA).float().sum(dim=0)
                avancar("3.5", min(ini + LOTE_MAPAS, n_mc) / n_mc, "mapas 3D de risco")

            def mapa_3d(valores_ativos):
                cheio = torch.zeros(ni * nj * nk, device=device)
                cheio[ativos_flat] = valores_ativos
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
            np.savez_compressed(caminho_npz, **mapas)
            salvar_secao("3.5", caminho_npz)
        concluir_etapa("ETAPA 3.5", f"Mapas 3D ({ni}x{nj}x{nk}) em '{caminho_npz}'.")
    except Exception as e:
        tratar_erro_etapa("ETAPA 3.5 (Mapas 3D)", e, "Reduza N_REALIZACOES_MAPAS se faltar memória.")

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
        if os.path.isfile(ARQUIVO_AUTOSAVE):
            os.remove(ARQUIVO_AUTOSAVE)
        progresso(1.0, "resultados exportados")
        concluir_etapa("ETAPA 3.6", f"Resultados em '{caminho_xlsx}'.")
    except Exception as e:
        tratar_erro_etapa("ETAPA 3.6 (Exportação)", e, "Feche o Excel se o arquivo estiver aberto.")
