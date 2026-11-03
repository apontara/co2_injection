"""
ETAPA 2 - TREINAMENTO HÍBRIDO DO ROM (AUTOENCODER 3D OU POD + SURROGATE LATENTE + PINN)

Entrada : - plano_simulacoes_lhs_doe.xlsx (etapa 1): valores EXATOS das incertezas de cada cenário
          - os .sr3 rodados no CMG para cada cenário (SIM_XXXX/SIM_XXXX.sr3)
          - o deck base (.dat) para os arrays estáticos (POR, PERM, falhas) e as perfurações
Saída   : rom_unisim_calibrado.pt (pesos, escalas, horizontes, máscara e métricas de validação cega)

Arquiteturas (ARQUITETURA_ROM):
  - "autoencoder": convolução 3D não linear; o treino é caro (melhor com GPU, ver DISPOSITIVO);
  - "pod": base linear de modos (SVD) só nos blocos ativos; os coeficientes de cada snapshot
    são calculados uma vez e o treino vira o de um MLP, em minutos na CPU.

A física é imposta em dois lugares:
  - nos snapshots do CMG (junto com os dados);
  - em pontos de colocação: cenários e instantes sorteados, inclusive depois do fim das
    simulações (HORIZONTE_FISICA_ATE), onde só a física restringe o modelo.

Salvamento automático (SALVAMENTO_AUTOMATICO): ao fim de cada época (no máximo uma vez por minuto)
o estado completo do treino vai para <ARQUIVO_ROM>_autosave.pt. Se o treino for interrompido
(queda de energia, reinício do Windows...), a próxima execução continua de onde parou, desde que
os dados e a arquitetura sejam os mesmos. Use `--do-zero` para descartar o salvamento.
"""

from rom_utils import (aviso, carregar_config, concluir_etapa, configurar_console, iniciar_etapa, progresso,
                       salvar_atomico, tratar_erro_etapa)

configurar_console()
iniciar_etapa("ETAPA 2.0", "Importação de bibliotecas e leitura da configuração")
try:
    import os
    import sys
    import time
    from datetime import datetime

    import numpy as np
    import pandas as pd
    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, Subset

    from rom_amostragem import CustomLHSSampler, NormalizadorEntradas
    from rom_cmg_io import CMGDeck, LeitorSR3, data_cmg_para_datetime, localizar_sr3
    from rom_modelo import (CMG_GEM_3D_PINN_Loss, ConstrutorEstaticos, DatasetSimulacoesCMG, ROMPOD,
                            UniversalCMG3DAutoencoder, UniversalLatentSurrogate, ajustar_pod, estimar_escalas,
                            indices_ativos_3d, salvar_rom)

    cfg = carregar_config()
    # Opções novas com padrão, para configurações antigas continuarem funcionando
    HORIZONTE_FISICA_ATE = getattr(cfg, "HORIZONTE_FISICA_ATE", None)
    N_COLOCACAO = getattr(cfg, "N_COLOCACAO_POR_LOTE", 2)
    FRACAO_ALEM = getattr(cfg, "FRACAO_COLOCACAO_ALEM", 0.7)
    BALANCO_FECHADO = getattr(cfg, "BALANCO_MASSA_FECHADO", True)
    OPERACAO_POS = getattr(cfg, "OPERACAO_POS_HORIZONTE", "manter")
    PESO_COLOCACAO = getattr(cfg, "PESO_FISICA_COLOCACAO", 1.0)
    DELTA_T_PINN_DIAS = 30.0  # passo da diferença central no tempo (dm/dt e taxas)

    ARQUITETURA = str(getattr(cfg, "ARQUITETURA_ROM", "autoencoder")).lower()
    if ARQUITETURA not in ("autoencoder", "pod"):
        raise ValueError(f"ARQUITETURA_ROM = '{ARQUITETURA}'; use 'autoencoder' ou 'pod'.")
    DISPOSITIVO = str(getattr(cfg, "DISPOSITIVO", "auto")).lower()
    PDE_CAMPO = getattr(cfg, "PDE_CAMPO", "auto")
    PDE_A_CADA = max(1, int(getattr(cfg, "PDE_CAMPO_A_CADA", 1) or 1))
    CACHE_GB = float(getattr(cfg, "CACHE_SNAPSHOTS_GB", 3.0) or 0.0)
    MAX_VAL_EPOCA = getattr(cfg, "MAX_SNAPSHOTS_VALIDACAO_EPOCA", 120)
    if ARQUITETURA == "pod":
        N_EPOCAS = int(getattr(cfg, "EPOCAS_POD", 400))
        LOTE = int(getattr(cfg, "TAMANHO_LOTE_POD", 32))
        PACIENCIA = getattr(cfg, "PACIENCIA_PARADA_POD", 60)
    else:
        N_EPOCAS, LOTE = int(cfg.EPOCAS), int(cfg.TAMANHO_LOTE)
        PACIENCIA = getattr(cfg, "PACIENCIA_PARADA", 8)
    POD_ENERGIA = float(getattr(cfg, "POD_ENERGIA", 0.999))
    POD_MAX_MODOS = int(getattr(cfg, "POD_MAX_MODOS", 64))
    SALVAMENTO_AUTOMATICO = bool(getattr(cfg, "SALVAMENTO_AUTOMATICO", True))
    ARQUIVO_AUTOSAVE = os.path.splitext(cfg.ARQUIVO_ROM)[0] + "_autosave.pt"
    concluir_etapa("ETAPA 2.0", f"PyTorch {torch.__version__} | arquitetura: {ARQUITETURA}")
except Exception as e:
    tratar_erro_etapa("ETAPA 2.0 (Importação/Configuração)", e,
                      "Instale os pacotes com: pip install torch h5py numpy scipy pandas openpyxl")


def escolher_dispositivo():
    """DISPOSITIVO: 'auto' (GPU CUDA se houver), 'cuda' ou 'cpu'."""
    tem_gpu = torch.cuda.is_available()
    if DISPOSITIVO in ("cuda", "gpu") and not tem_gpu:
        aviso("DISPOSITIVO = 'cuda', mas este PyTorch não encontrou GPU CUDA "
              f"(versão {torch.__version__}). O treino segue na CPU.")
    if DISPOSITIVO == "cpu" or not tem_gpu:
        return torch.device("cpu"), f"cpu ({torch.get_num_threads()} threads)"
    torch.backends.cudnn.benchmark = True
    return torch.device("cuda"), f"cuda ({torch.cuda.get_device_name(0)})"


def mse_mascarado(pred, alvo, mask):
    m = mask.unsqueeze(1) if mask.dim() == 4 else mask.view(1, 1, *mask.shape)
    return torch.sum(((pred - alvo) * m) ** 2) / (torch.sum(m) * pred.shape[0] * pred.shape[1] + 1e-6)


def peso_pinn(epoca):
    base, aquec = cfg.PESOS_PERDA["pinn"], cfg.EPOCAS_AQUECIMENTO_PINN
    if epoca < aquec:
        return 0.0
    return base * min(1.0, (epoca - aquec + 1) / max(aquec, 1))


def epoca_fisica_plena():
    """Primeira época com a PINN no peso total (antes dela o modelo ainda não 'viu' toda a física)."""
    if cfg.PESOS_PERDA.get("pinn", 0) <= 0 or cfg.EPOCAS_AQUECIMENTO_PINN <= 0:
        return 0
    return 2 * cfg.EPOCAS_AQUECIMENTO_PINN - 1


# ------------------------------------------------------------------------------
# Perdas físicas
# ------------------------------------------------------------------------------
def instantes_vizinhos(t_n):
    """t ± Δt (Δt = DELTA_T_PINN_DIAS) e o intervalo em dias de cada amostra."""
    delta = DELTA_T_PINN_DIAS / horizonte_norm_dias
    t_mais = t_n + delta
    t_menos = torch.clamp(t_n - delta, min=0.0)
    dt_dias = (t_mais - t_menos).view(-1) * horizonte_norm_dias
    return t_mais, t_menos, dt_dias


def perda_fisica_campos(params_n, t_n, por0, perm, campo_t_n):
    """Resíduos da PINN nos campos 3D decodificados do Surrogate."""
    if pinn.tem_pde:
        t_mais, t_menos, dt_dias = instantes_vizinhos(t_n)
        campo_mais = model_ae.decode(surrogate(params_n, t_mais), mascara)
        campo_menos = model_ae.decode(surrogate(params_n, t_menos), mascara)
    else:
        campo_mais = campo_menos = campo_t_n
        dt_dias = torch.ones(t_n.shape[0], device=t_n.device)
    return pinn(model_ae.para_fisico(campo_t_n), model_ae.para_fisico(campo_mais),
                model_ae.para_fisico(campo_menos), dt_dias * 86400.0, por0, perm)


def series_fisicas(params_n, t_n):
    return model_ae.series_para_fisico(model_ae.special_head(surrogate(params_n, t_n)))


def perda_fisica_series(params_n, t_n):
    """
    Física das séries escalares (sem dados):
      balanço global   retido(t) - retido(0) = injetado(t) - produzido(t)
      acumulados       injetado e produzido não decrescem no tempo
      operação         depois do horizonte dos dados, taxa = a do fim dos dados ("manter") ou 0 ("zero")
    """
    zero = t_n.sum() * 0.0
    if papeis is None:
        return zero, {}
    inj, prod, ret = papeis["injetado"], papeis["produzido"], papeis["retido"]
    acumulados = [inj] + ([prod] if prod is not None else [])
    esc = model_ae.escalas_series
    s_t, s_0 = series_fisicas(params_n, t_n), series_fisicas(params_n, torch.zeros_like(t_n))
    t_mais, t_menos, dt_dias = instantes_vizinhos(t_n)
    s_p, s_m = series_fisicas(params_n, t_mais), series_fisicas(params_n, t_menos)
    partes = {}

    if BALANCO_FECHADO:
        res = (s_t[:, ret].sum(1) - s_0[:, ret].sum(1)) - (s_t[:, inj] - s_0[:, inj])
        if prod is not None:
            res = res + (s_t[:, prod] - s_0[:, prod])
        partes["balanco_massa"] = torch.mean((res / esc[inj]) ** 2)

    variacao = (s_p - s_m)[:, acumulados] / esc[acumulados]
    partes["acumulado_crescente"] = torch.mean(F.relu(-variacao) ** 2)

    alem = t_n.view(-1) > t_dados_norm + 1e-6
    if OPERACAO_POS in ("manter", "zero") and bool(alem.any()):
        taxa = (s_p - s_m)[:, acumulados] / dt_dias.view(-1, 1)
        escala_taxa = esc[acumulados] / horizonte_dados_dias
        if OPERACAO_POS == "zero":
            alvo = torch.zeros_like(taxa)
        else:
            t_fim = torch.full_like(t_n, t_dados_norm)
            fm, fmn, dt_fim = instantes_vizinhos(t_fim)
            alvo = ((series_fisicas(params_n, fm) - series_fisicas(params_n, fmn))[:, acumulados]
                    / dt_fim.view(-1, 1)).detach()
        partes["operacao_pos_horizonte"] = torch.mean((((taxa - alvo) / escala_taxa)[alem]) ** 2)

    return sum(partes.values()), partes


def perda_colocacao(com_campo):
    """Cenários e instantes sorteados (dentro e além do horizonte dos dados) só com perda física."""
    zero = torch.zeros((), device=device)
    if N_COLOCACAO <= 0:
        return zero, {}
    u = rng.random((N_COLOCACAO, len(nomes_inc)))
    params_fis = torch.as_tensor(sampler.transformar_uniformes(u), dtype=torch.float32, device=device)
    params_n = normalizador.normalizar(params_fis)
    if t_dados_norm < 1.0:
        alem = rng.random(N_COLOCACAO) < FRACAO_ALEM
        t = np.where(alem, rng.uniform(t_dados_norm, 1.0, N_COLOCACAO), rng.uniform(0.0, t_dados_norm, N_COLOCACAO))
    else:
        t = rng.uniform(0.0, 1.0, N_COLOCACAO)
    t_n = torch.as_tensor(t, dtype=torch.float32, device=device).view(-1, 1)
    perda_c, partes_c = zero, {}
    if com_campo:
        _, por0, perm = construtor(params_fis)
        campo = model_ae.decode(surrogate(params_n, t_n), mascara)
        perda_c, partes_c = perda_fisica_campos(params_n, t_n, por0, perm, campo)
    perda_s, partes_s = perda_fisica_series(params_n, t_n)
    partes = {f"col_{k}": float(v) for k, v in partes_c.items()}
    partes.update({f"col_{k}": float(v.detach()) for k, v in partes_s.items()})
    return perda_c + perda_s, partes


def perda_pinn(params_fis, params_n, t_n, campo=None, por0=None, perm=None):
    """
    Física nos instantes dos dados (campos 3D) + pontos de colocação.
    Os termos de campo só entram se a PINN tiver algum (ver PDE_CAMPO) e a cada PDE_CAMPO_A_CADA
    passos; a física das séries (barata) entra em todo passo.
    """
    global contador_fisica
    contador_fisica += 1
    com_campo = pinn.tem_termos_campo and contador_fisica % PDE_A_CADA == 0
    perda, partes = torch.zeros((), device=device), {}
    if com_campo:
        if campo is None:  # POD: decodifica só 2 cenários do lote, não o lote inteiro
            params_fis, params_n, t_n = params_fis[:2], params_n[:2], t_n[:2]
            campo = model_ae.decode(surrogate(params_n, t_n), mascara)
        if por0 is None:
            _, por0, perm = construtor(params_fis)
        perda, partes = perda_fisica_campos(params_n, t_n, por0, perm, campo)
    perda_col, partes_col = perda_colocacao(com_campo)
    return perda + PESO_COLOCACAO * perda_col, {**partes, **partes_col}


# ------------------------------------------------------------------------------
# Passo de treino / avaliação
# ------------------------------------------------------------------------------
def concluir_passo(perdas, w_pinn, treinar):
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
    return float(total.detach()), {k: float(v.detach()) for k, v in perdas.items()}


def passo_lote(lote, treinar, epoca):
    """Autoencoder: reconstrução, Surrogate -> Decoder, inventários e PINN."""
    dyn_n, params_fis, params_n, t_n, series_n = [x.to(device, non_blocking=True) for x in lote]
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
    if w_pinn > 0:
        perdas["pinn"], partes_pinn = perda_pinn(params_fis, params_n, t_n, campo_sur, por0, perm)
    total, partes = concluir_passo(perdas, w_pinn, treinar)
    return total, partes, partes_pinn


def passo_pod(d, treinar, epoca):
    """
    POD: os coeficientes z de cada snapshot já são conhecidos (projeção na base), então o erro
    do campo nos blocos ativos é soma((z_sur - z)^2) / n_canais, sem decodificar o 3D.
    """
    z_sur = surrogate(d["params_n"], d["t"])
    perdas = {
        "surrogate_campo": torch.sum((z_sur - d["z"]) ** 2) / (z_sur.shape[0] * len(cfg.PROPRIEDADES_MALHA)),
        "inventario": (F.mse_loss(model_ae.special_head(d["z"]), d["series"])
                       + F.mse_loss(model_ae.special_head(z_sur), d["series"])),
    }
    partes_pinn = {}
    w_pinn = peso_pinn(epoca) if treinar else 0.0
    if w_pinn > 0:
        perdas["pinn"], partes_pinn = perda_pinn(d["params_fis"], d["params_n"], d["t"])
    total, partes = concluir_passo(perdas, w_pinn, treinar)
    return total, partes, partes_pinn


def lotes_de_treino():
    if ARQUITETURA == "pod":
        ordem = torch.randperm(dados_treino["z"].shape[0], device=device)
        for i in range(0, len(ordem), LOTE):
            ix = ordem[i:i + LOTE]
            yield {k: v[ix] for k, v in dados_treino.items()}
    else:
        yield from loader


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
    for lote in DataLoader(dataset, batch_size=LOTE, shuffle=False):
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


@torch.no_grad()
def avaliar_pod(d):
    """Mesmas métricas de avaliar_validacao, calculadas pelos coeficientes (exatas, sem decodificar)."""
    model_ae.eval()
    surrogate.eval()
    n = d["z"].shape[0]
    z_sur = torch.cat([surrogate(d["params_n"][i:i + 4096], d["t"][i:i + 4096]) for i in range(0, n, 4096)])
    dz2 = (z_sur - d["z"]) ** 2
    s_sur = model_ae.special_head(z_sur)
    inventario = F.mse_loss(model_ae.special_head(d["z"]), d["series"]) + F.mse_loss(s_sur, d["series"])
    perda = (cfg.PESOS_PERDA["surrogate_campo"] * dz2.sum() / (n * len(cfg.PROPRIEDADES_MALHA))
             + cfg.PESOS_PERDA["inventario"] * inventario)
    # erro quadrático por snapshot e canal (soma nos blocos) = n_ativos |dz_c|^2 + parte fora da base
    eq = torch.stack([dz2[:, s].sum(dim=1) for s in model_ae._fatias], dim=1) * model_ae.n_ativos + d["trunc"]
    rmse = torch.sqrt(eq.sum(dim=0) / model_ae.n_ativos / n) * model_ae.escalas
    t0 = time.perf_counter()
    model_ae.para_fisico(model_ae.decode(surrogate(d["params_n"][:1], d["t"][:1]), mascara))
    tempo = time.perf_counter() - t0
    model_ae.train()
    surrogate.train()
    return {"perda": float(perda),
            "rmse_canais": rmse.cpu().numpy(),
            "erro_rel_series": (s_sur - d["series"]).abs().mean(dim=0).cpu().numpy(),
            "tempo_rom_por_passo_s": tempo}


def validar(final=False):
    if ARQUITETURA == "pod":
        return avaliar_pod(dados_val)
    return avaliar_validacao(ds_val if final else ds_val_epoca)


@torch.no_grad()
def dados_pod(ds, x=None):
    """Coeficientes do POD, metadados e parte fora da base (truncamento) de cada snapshot, no dispositivo."""
    x = ds.matriz_ativos() if x is None else x
    z, trunc = [], []
    for i in range(0, len(x), 256):
        bloco = torch.as_tensor(x[i:i + 256], device=device)
        zb = model_ae.encode_ativos(bloco)
        energia_total = ((bloco - model_ae.media) ** 2).sum(dim=2)
        energia_base = torch.stack([(zb[:, s] ** 2).sum(dim=1) for s in model_ae._fatias], dim=1) * model_ae.n_ativos
        z.append(zb)
        trunc.append(torch.clamp(energia_total - energia_base, min=0.0))
    p_fis, p_n, t, s = (torch.stack(c).to(device) for c in zip(*(ds.metadados(i) for i in range(len(ds)))))
    return {"params_fis": p_fis, "params_n": p_n, "t": t, "series": s, "z": torch.cat(z), "trunc": torch.cat(trunc)}


def na_cpu(obj):
    """Cópia na CPU de tensores soltos, dicts e tuplas (para salvar e reabrir em outra máquina)."""
    if torch.is_tensor(obj):
        return obj.detach().cpu()
    if isinstance(obj, dict):
        return {k: na_cpu(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(na_cpu(v) for v in obj)
    return obj


def carregar_autosave(assinatura):
    """Estado salvo de um treino interrompido, se existir e for deste mesmo estudo; senão None."""
    if "--do-zero" in sys.argv and os.path.isfile(ARQUIVO_AUTOSAVE):
        os.remove(ARQUIVO_AUTOSAVE)
        print(" -> Salvamento automático anterior descartado (--do-zero).", flush=True)
    if not SALVAMENTO_AUTOMATICO or not os.path.isfile(ARQUIVO_AUTOSAVE):
        return None
    try:
        salvo = torch.load(ARQUIVO_AUTOSAVE, map_location="cpu", weights_only=False)
    except Exception as e:
        aviso(f"Salvamento automático ilegível ({e}); o treino começa do zero.")
        return None
    diferentes = [k for k in assinatura if salvo.get("assinatura", {}).get(k) != assinatura[k]]
    if diferentes:
        aviso(f"O salvamento automático é de outra configuração (mudou: {diferentes}); o treino começa do zero.")
        return None
    print(f" -> Retomando o treino salvo em {salvo['salvo_em'][:16].replace('T', ' ')}: "
          f"época {salvo['epoca'] + 1} de {N_EPOCAS}.", flush=True)
    return salvo


def salvar_autosave(assinatura, proxima_epoca, estado_treino):
    pacote = {"assinatura": assinatura, "epoca": proxima_epoca, "salvo_em": datetime.now().isoformat(),
              "ae_args": model_ae.args, "ae_estado": na_cpu(model_ae.state_dict()),
              "sur_estado": na_cpu(surrogate.state_dict()), "otimizador": na_cpu(otimizador.state_dict()),
              "agendador": agendador.state_dict(), "rng": rng.bit_generator.state,
              "torch_rng": torch.get_rng_state(), "contador_fisica": contador_fisica,
              **na_cpu(estado_treino)}
    if ARQUITETURA == "pod":
        pacote.update(dados_treino=na_cpu(dados_treino), energias_pod=energias_pod,
                      dados_val=None if dados_val is dados_treino else na_cpu(dados_val))
    salvar_atomico(lambda c: torch.save(pacote, c), ARQUIVO_AUTOSAVE)


def subconjunto_validacao(ds, maximo):
    """Validação a cada época em até `maximo` snapshots espaçados; a completa fica para o final."""
    if not maximo or len(ds) <= int(maximo):
        return ds
    return Subset(ds, np.linspace(0, len(ds) - 1, int(maximo)).round().astype(int).tolist())


if __name__ == "__main__":
    device, descricao_dispositivo = escolher_dispositivo()
    print(f"\n[AMBIENTE] Dispositivo de processamento selecionado: {descricao_dispositivo}", flush=True)
    rng = np.random.default_rng(cfg.SEMENTE)
    contador_fisica = 0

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
    # 2.2 GEOLOGIA BASE, GEOMETRIA, MÁSCARA E POÇOS
    # --------------------------------------------------------------------------
    iniciar_etapa("ETAPA 2.2", "Arrays estáticos do deck, geometria, máscara do .sr3 e poços")
    try:
        deck = CMGDeck(cfg.DECK_BASE, verbose=False)
        ni, nj, nk = deck.ni, deck.nj, deck.nk
        arrays_base = deck.carregar_arrays_estaticos()
        leitor_ref = LeitorSR3(conjuntos["TREINO"][0]["sr3"], ni, nj, nk)
        mascara_np = leitor_ref.mascara_3d().astype(np.float32)
        geometria = leitor_ref.geometria()
        mascara_pocos = deck.mascara_pocos(dilatar=1)
        data_inicial = data_cmg_para_datetime(leitor_ref.data_master[min(leitor_ref.data_master)])
        print(f" -> Blocos ativos (ICSTPS do .sr3): {leitor_ref.n_ativos} de {ni * nj * nk}", flush=True)
        print(f" -> Blocos com poço excluídos da PDE: {int((mascara_pocos & (mascara_np > 0)).sum())}", flush=True)
        concluir_etapa("ETAPA 2.2", f"Data inicial da simulação: {data_inicial:%d/%m/%Y}")
    except Exception as e:
        tratar_erro_etapa("ETAPA 2.2 (Geologia, Geometria e Máscara)", e,
                          "O deck base precisa ter a mesma malha dos cenários simulados.")

    # --------------------------------------------------------------------------
    # 2.3 DATASETS, HORIZONTES E ESCALAS DE NORMALIZAÇÃO
    # --------------------------------------------------------------------------
    iniciar_etapa("ETAPA 2.3", "Indexação dos .sr3, horizontes temporais e escalas de normalização")
    try:
        normalizador = NormalizadorEntradas(cfg.CONFIG_INCERTEZAS)
        sampler = CustomLHSSampler(cfg.CONFIG_INCERTEZAS, seed=cfg.SEMENTE)
        nomes_series = list(cfg.SERIES_ESCALARES)
        # O POD guarda todos os snapshots numa matriz própria; o cache só serve ao autoencoder
        cache_gb = CACHE_GB if ARQUITETURA == "autoencoder" else 0.0
        n_tr, n_va = len(conjuntos["TREINO"]), len(conjuntos["VALIDACAO_CEGA"])
        ds_treino = DatasetSimulacoesCMG(conjuntos["TREINO"], cfg.PROPRIEDADES_MALHA, cfg.SERIES_ESCALARES,
                                         ni, nj, nk, normalizador, cache_gb=cache_gb * n_tr / (n_tr + n_va))
        horizonte_dados_dias = ds_treino.horizonte_dados_dias
        horizonte_fisica_dias = horizonte_dados_dias
        if HORIZONTE_FISICA_ATE:
            data_fis = datetime.strptime(HORIZONTE_FISICA_ATE, "%Y-%m-%d")
            horizonte_fisica_dias = max(horizonte_dados_dias, (data_fis - data_inicial).total_seconds() / 86400.0)
        horizonte_norm_dias = horizonte_fisica_dias
        t_dados_norm = horizonte_dados_dias / horizonte_norm_dias
        ds_treino.horizonte_dias = horizonte_norm_dias
        ds_val = (DatasetSimulacoesCMG(conjuntos["VALIDACAO_CEGA"], cfg.PROPRIEDADES_MALHA, cfg.SERIES_ESCALARES,
                                       ni, nj, nk, normalizador, horizonte_norm_dias,
                                       cache_gb=cache_gb * n_va / (n_tr + n_va))
                  if conjuntos["VALIDACAO_CEGA"] else ds_treino)
        escalas, escalas_series = estimar_escalas(ds_treino, mascara_np, semente=cfg.SEMENTE)
        ds_treino.definir_escalas(escalas, escalas_series)
        ds_val.definir_escalas(escalas, escalas_series)
        ds_val_epoca = subconjunto_validacao(ds_val, MAX_VAL_EPOCA)

        crit = cfg.CRITERIO_IPCC
        usados = crit["retido"] + [crit["injetado"]] + ([crit["produzido"]] if crit.get("produzido") else [])
        papeis = None
        if all(n in nomes_series for n in usados):
            papeis = {"retido": [nomes_series.index(n) for n in crit["retido"]],
                      "injetado": nomes_series.index(crit["injetado"]),
                      "produzido": nomes_series.index(crit["produzido"]) if crit.get("produzido") else None}
        else:
            aviso("CRITERIO_IPCC usa séries fora de SERIES_ESCALARES: sem física nas séries escalares.")

        print(" -> Escalas dos canais: " + ", ".join(
            f"{p}={s:.4g}" for p, s in zip(cfg.PROPRIEDADES_MALHA, escalas)), flush=True)
        print(" -> Escalas das séries: " + ", ".join(
            f"{n}={s:.4g}" for n, s in zip(nomes_series, escalas_series)), flush=True)
        print(f" -> Horizonte dos dados (.sr3): {horizonte_dados_dias:g} dias", flush=True)
        if horizonte_fisica_dias > horizonte_dados_dias:
            print(f" -> Horizonte da física (colocação): {horizonte_fisica_dias:g} dias "
                  f"(até {HORIZONTE_FISICA_ATE}, operação depois dos dados: {OPERACAO_POS})", flush=True)
        if cache_gb > 0:
            total = len(ds_treino) + (len(ds_val) if ds_val is not ds_treino else 0)
            cabem = int(cache_gb * 1024 ** 3 // (2 * len(cfg.PROPRIEDADES_MALHA) * leitor_ref.n_ativos))
            print(f" -> Cache em memória: até {cache_gb:g} GB (cabem {min(cabem, total)} de {total} snapshots); "
                  "a partir da 2ª época eles não são relidos do .sr3.", flush=True)
        if ds_val_epoca is not ds_val and ARQUITETURA == "autoencoder":  # o POD valida tudo (é barato)
            print(f" -> Validação a cada época em {len(ds_val_epoca)} de {len(ds_val)} snapshots "
                  "(a completa roda no final).", flush=True)
        loader = DataLoader(ds_treino, batch_size=LOTE, shuffle=True, pin_memory=device.type == "cuda")
        assinatura = {"arquitetura": ARQUITETURA, "grid_props": list(cfg.PROPRIEDADES_MALHA),
                      "series": nomes_series, "incertezas": nomes_inc,
                      "ids_treino": [r["id"] for r in conjuntos["TREINO"]],
                      "ids_validacao": [r["id"] for r in conjuntos["VALIDACAO_CEGA"]],
                      "horizonte_norm_dias": round(horizonte_norm_dias, 3),
                      "modelo": (POD_ENERGIA, POD_MAX_MODOS) if ARQUITETURA == "pod" else cfg.LATENT_DIM}
        salvo = carregar_autosave(assinatura)
        progresso(0.03, "dados indexados")
        concluir_etapa("ETAPA 2.3", f"{len(ds_treino)} snapshots de treino e {len(ds_val)} de validação.")
    except Exception as e:
        tratar_erro_etapa("ETAPA 2.3 (Dataset)", e,
                          "Confira se os .sr3 vieram dos decks da etapa 1 (com *OUTSRF *GRID) e se as "
                          "SERIES_ESCALARES existem em TimeSeries (use ler_sr3.py para listar).")

    # --------------------------------------------------------------------------
    # 2.4 MODELOS AUTO-CONFIGURÁVEIS
    # --------------------------------------------------------------------------
    iniciar_etapa("ETAPA 2.4", f"Auto-configuração do {'POD' if ARQUITETURA == 'pod' else 'Autoencoder 3D'}, "
                               "Surrogate e PINN")
    try:
        mascara = torch.as_tensor(mascara_np, device=device)
        construtor = ConstrutorEstaticos(arrays_base, geometria["profundidade"], mascara_np,
                                         cfg.CONFIG_INCERTEZAS).to(device)
        energias_pod = None
        if ARQUITETURA == "pod" and salvo is not None:
            # A base e os coeficientes já estão no salvamento: não é preciso reler os .sr3 nem refazer a SVD
            model_ae = ROMPOD(**salvo["ae_args"]).to(device)
            energias_pod = salvo["energias_pod"]
            dados_treino = {k: v.to(device) for k, v in salvo["dados_treino"].items()}
            dados_val = (dados_treino if salvo["dados_val"] is None
                         else {k: v.to(device) for k, v in salvo["dados_val"].items()})
        elif ARQUITETURA == "pod":
            t0 = time.perf_counter()
            print(f" -> Lendo os blocos ativos dos {len(ds_treino)} snapshots de treino...", flush=True)
            x_treino = ds_treino.matriz_ativos(
                ao_progredir=lambda f: progresso(0.03 + 0.06 * f, "lendo os snapshots de treino"))
            print(f"    leitura em {time.perf_counter() - t0:.0f} s; SVD (método dos snapshots)...", flush=True)
            media, modos, energias_pod = ajustar_pod(x_treino, POD_ENERGIA, POD_MAX_MODOS, device)
            model_ae = ROMPOD(ni, nj, nk, cfg.PROPRIEDADES_MALHA, len(nomes_series), leitor_ref.n_ativos,
                              [m.shape[1] for m in modos]).to(device)
            model_ae.definir_base(indices_ativos_3d(leitor_ref.ativo, ni, nj, nk), media, modos)
            print(" -> Energia retida por canal: " + ", ".join(
                f"{p}={100 * e:.3f}%" for p, e in zip(cfg.PROPRIEDADES_MALHA, energias_pod)), flush=True)
            dados_treino = dados_pod(ds_treino, x_treino)
            del x_treino
            dados_val = dados_pod(ds_val) if ds_val is not ds_treino else dados_treino
            print(f"    base e coeficientes prontos em {time.perf_counter() - t0:.0f} s.", flush=True)
        else:
            model_ae = UniversalCMG3DAutoencoder(
                ni, nj, nk, cfg.PROPRIEDADES_MALHA, ConstrutorEstaticos.N_CANAIS, len(nomes_series),
                n_incertezas=len(nomes_inc), n_ativos=leitor_ref.n_ativos, latent_dim=cfg.LATENT_DIM).to(device)
        model_ae.escalas.copy_(torch.as_tensor(escalas))
        model_ae.escalas_series.copy_(torch.as_tensor(escalas_series))
        surrogate = UniversalLatentSurrogate(len(nomes_inc), model_ae.latent_dim,
                                             razao_horizonte=horizonte_norm_dias / horizonte_dados_dias).to(device)
        pinn = CMG_GEM_3D_PINN_Loss(cfg.PROPRIEDADES_MALHA, geometria, mascara_np, mascara_pocos,
                                    usar_pde=PDE_CAMPO).to(device)
        otimizador = torch.optim.AdamW(list(model_ae.parameters()) + list(surrogate.parameters()),
                                       lr=cfg.TAXA_APRENDIZADO, weight_decay=1e-4)
        agendador = torch.optim.lr_scheduler.CosineAnnealingLR(otimizador, T_max=max(N_EPOCAS, 1))
        if salvo is not None:
            model_ae.load_state_dict(salvo["ae_estado"])
            surrogate.load_state_dict(salvo["sur_estado"])
            otimizador.load_state_dict(salvo["otimizador"])
            agendador.load_state_dict(salvo["agendador"])
            agendador.T_max = max(N_EPOCAS, 1)       # o número de épocas pode ter mudado desde o salvamento
            rng.bit_generator.state = salvo["rng"]
            torch.set_rng_state(salvo["torch_rng"])
            contador_fisica = salvo["contador_fisica"]
        concluir_etapa("ETAPA 2.4")
    except Exception as e:
        tratar_erro_etapa("ETAPA 2.4 (Instanciação das Redes)", e,
                          "Em caso de falta de memória, reduza TAMANHO_LOTE, fixe LATENT_DIM menor ou, no POD, "
                          "reduza POD_MAX_MODOS.")

    # --------------------------------------------------------------------------
    # 2.5 TREINAMENTO COM VALIDAÇÃO CEGA, MELHOR CHECKPOINT E PARADA ANTECIPADA
    # --------------------------------------------------------------------------
    iniciar_etapa("ETAPA 2.5", "Treinamento híbrido (dados CMG + PINN + colocação) com validação cega")
    try:
        # O melhor checkpoint só é escolhido com a física no peso total: um modelo das épocas de
        # aquecimento ajusta bem os dados, mas nunca aprendeu a física além do horizonte.
        inicio_selecao = min(epoca_fisica_plena(), N_EPOCAS - 1)
        if inicio_selecao > 0:
            print(f" -> Melhor checkpoint escolhido a partir da época {inicio_selecao + 1} "
                  "(física no peso total).", flush=True)
        if PACIENCIA:
            print(f" -> Parada antecipada: {PACIENCIA} épocas sem melhora na validação.", flush=True)
        melhor, melhor_epoca, melhor_estado, historico, sem_melhora = float("inf"), 0, None, [], 0
        epoca_inicial = 0
        if salvo is not None:
            epoca_inicial = salvo["epoca"]
            melhor, melhor_epoca, melhor_estado = salvo["melhor"], salvo["melhor_epoca"], salvo["melhor_estado"]
            historico, sem_melhora = salvo["historico"], salvo["sem_melhora"]
            del salvo
        if SALVAMENTO_AUTOMATICO:
            print(f" -> Salvamento automático a cada época em: {ARQUIVO_AUTOSAVE}", flush=True)
        # progresso: preparação até 'inicio_prog' (a leitura do POD pesa), épocas até 98%, salvamento no fim
        inicio_prog = 0.10 if ARQUITETURA == "pod" else 0.03
        lotes_por_epoca = (-(-dados_treino["z"].shape[0] // LOTE)) if ARQUITETURA == "pod" else len(loader)
        inicio_treino, ultimo_salvamento = time.perf_counter(), 0.0
        for epoca in range(epoca_inicial, N_EPOCAS):
            t0 = time.perf_counter()
            model_ae.train()
            surrogate.train()
            soma, n_lotes, partes_ult, pinn_ult = 0.0, 0, {}, {}
            for lote in lotes_de_treino():
                perda, partes_ult, p_pinn = (passo_pod if ARQUITETURA == "pod" else passo_lote)(lote, True, epoca)
                pinn_ult = p_pinn or pinn_ult
                soma += perda
                n_lotes += 1
                progresso(inicio_prog + (0.98 - inicio_prog) * (epoca + n_lotes / lotes_por_epoca) / N_EPOCAS,
                          f"época {epoca + 1} de {N_EPOCAS}, lote {n_lotes} de {lotes_por_epoca}")
            agendador.step()
            val = validar()
            duracao = time.perf_counter() - t0
            historico.append({"epoca": epoca + 1, "perda_treino": soma / n_lotes, "perda_val": val["perda"],
                              "peso_pinn": peso_pinn(epoca), "duracao_s": duracao,
                              **{f"pinn_{k}": v for k, v in pinn_ult.items()}})
            print(f" -> Época {epoca + 1:03d}/{N_EPOCAS} | treino={soma / n_lotes:.5f} | "
                  f"validação={val['perda']:.5f} | {duracao:.0f} s | " +
                  " ".join(f"{k}={v:.4f}" for k, v in partes_ult.items()) +
                  (" | PINN[" + " ".join(f"{k}={v:.3g}" for k, v in pinn_ult.items()) + "]" if pinn_ult else ""),
                  flush=True)
            parar = False
            if epoca >= inicio_selecao:
                if val["perda"] < melhor:
                    melhor, melhor_epoca, sem_melhora = val["perda"], epoca + 1, 0
                    melhor_estado = ({k: v.clone() for k, v in model_ae.state_dict().items()},
                                     {k: v.clone() for k, v in surrogate.state_dict().items()})
                else:
                    sem_melhora += 1
                    parar = bool(PACIENCIA) and sem_melhora >= int(PACIENCIA)
            if parar:
                print(f" -> Parada antecipada na época {epoca + 1}: {sem_melhora} épocas sem melhora "
                      f"(melhor: época {melhor_epoca}).", flush=True)
                break
            if SALVAMENTO_AUTOMATICO and (time.perf_counter() - ultimo_salvamento >= 60 or epoca + 1 == N_EPOCAS):
                salvar_autosave(assinatura, epoca + 1, {
                    "melhor": melhor, "melhor_epoca": melhor_epoca, "melhor_estado": melhor_estado,
                    "historico": historico, "sem_melhora": sem_melhora})
                ultimo_salvamento = time.perf_counter()
        if melhor_estado is not None:
            model_ae.load_state_dict(melhor_estado[0])
            surrogate.load_state_dict(melhor_estado[1])
        concluir_etapa("ETAPA 2.5", f"Melhor perda de validação: {melhor:.5f} (época {melhor_epoca}) | "
                                    f"tempo total {(time.perf_counter() - inicio_treino) / 60:.1f} min")
    except Exception as e:
        tratar_erro_etapa("ETAPA 2.5 (Treinamento)", e,
                          "Reduza TAMANHO_LOTE, N_COLOCACAO_POR_LOTE ou TAXA_APRENDIZADO; verifique NaN nos .sr3.")

    # --------------------------------------------------------------------------
    # 2.6 RELATÓRIO DE VALIDAÇÃO CEGA E SALVAMENTO DO ROM
    # --------------------------------------------------------------------------
    iniciar_etapa("ETAPA 2.6", "Métricas de validação cega e salvamento do ROM")
    try:
        val = validar(final=True)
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
            "arquitetura": ARQUITETURA,
            "pod_energia_por_canal": energias_pod,
            "dispositivo_treino": descricao_dispositivo,
            "config_incertezas": cfg.CONFIG_INCERTEZAS,
            "grid_props": list(cfg.PROPRIEDADES_MALHA),
            "series_nomes": nomes_series,
            "series_config": cfg.SERIES_ESCALARES,
            "dimensoes": (ni, nj, nk),
            "data_inicial": data_inicial.isoformat(),
            "horizonte_dias": horizonte_dados_dias,
            "horizonte_dados_dias": horizonte_dados_dias,
            "horizonte_fisica_dias": horizonte_fisica_dias,
            "horizonte_normalizacao_dias": horizonte_norm_dias,
            "operacao_pos_horizonte": OPERACAO_POS,
            "mascara_ativa": torch.as_tensor(mascara_np > 0),
            "mascara_falhas": torch.as_tensor(mascara_falhas & (mascara_np > 0)),
            "mascara_pocos": torch.as_tensor(mascara_pocos & (mascara_np > 0)),
            "geometria": {k: torch.as_tensor(np.ascontiguousarray(v, dtype=np.float32))
                          for k, v in geometria.items()},
            "metricas_validacao": {"rmse_canais": np.asarray(val["rmse_canais"]).tolist(),
                                   "erro_rel_series": np.asarray(val["erro_rel_series"]).tolist(),
                                   "tempo_rom_por_passo_s": val["tempo_rom_por_passo_s"]},
            "historico": historico,
            "melhor_epoca": melhor_epoca,
            "ids_treino": [r["id"] for r in conjuntos["TREINO"]],
            "ids_validacao": [r["id"] for r in conjuntos["VALIDACAO_CEGA"]],
        })
        if os.path.isfile(ARQUIVO_AUTOSAVE):
            os.remove(ARQUIVO_AUTOSAVE)   # treino concluído: o .pt final substitui o salvamento automático
        progresso(1.0, "ROM salvo")
        concluir_etapa("ETAPA 2.6")
    except Exception as e:
        tratar_erro_etapa("ETAPA 2.6 (Validação e Salvamento)", e,
                          "Verifique permissão de escrita em ARQUIVO_ROM.")
