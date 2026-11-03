"""
GERADOR DE .sr3 SINTÉTICOS ("PADRÃO") PARA TESTAR AS ETAPAS 2 E 3 SEM RODAR O CMG

Para cada cenário do plano da etapa 1, escreve um .sr3 (HDF5) com a mesma estrutura que o
leitor do ROM usa num .sr3 real do CMG GEM:
  General/ComponentTable, General/MasterTimeTable
  SpatialProperties/000000/GRID/{ICSTPS, BLOCKSIZE, BLOCKDEPTH}
  SpatialProperties/<passo>/<PROPRIEDADE>   (valores dos blocos ativos)
  TimeSeries/<SECTORS|GROUPS|...>/{Data, Variables, Origins, Timesteps}

Os campos seguem um modelo físico simplificado que responde às incertezas do cenário:
pluma de gás em torno das perfurações dos injetores (raio cresce com o CO2 livre, com a
permeabilidade e sobe por empuxo), retenção menor de gás nos blocos de falha com TRANSF baixo,
sobrepressão de injeção e inventários de CO2 com balanço de massa fechado
(retido(t) - retido(0) = injetado(t) - produzido(t)).
NÃO é uma simulação: serve só para exercitar o pipeline.

Os arquivos vão para uma pasta SEPARADA (padrão: PASTA_DOE + "_sintetico") junto com uma cópia
do plano e um config_teste_sintetico.py. Rode as etapas 2 e 3 apontando para esse config:
    $env:ROM_CONFIG = "<pasta>\\config_teste_sintetico.py"

Uso:
    python gerar_sr3_sinteticos.py
    python gerar_sr3_sinteticos.py --modelo-sr3 "C:\\...\\UNISIM_IV_2022_base_case.sr3"
    python gerar_sr3_sinteticos.py --max-passos 15 --apenas 10
"""

import argparse
import os
import re
import sys
from datetime import timedelta

import h5py
import numpy as np
import pandas as pd

from rom_cmg_io import CMGDeck
from rom_utils import aviso, carregar_config, configurar_console, progresso

MARCA = "SINTETICO_ROM"
COMPONENTES_PADRAO = ["CO2", "N2 toCH4", "C2HtoNC5", "C6ttoC19", "C29toC63", "WATER"]


def argumentos():
    p = argparse.ArgumentParser(description="Gera .sr3 sintéticos para testar o ROM sem o CMG.")
    p.add_argument("--modelo-sr3", help=".sr3 real usado como molde (máscara ativa, geometria, componentes)")
    p.add_argument("--saida", help="pasta de saída (padrão: PASTA_DOE + '_sintetico')")
    p.add_argument("--max-passos", type=int, default=25, help="máximo de passos de tempo com mapas 3D")
    p.add_argument("--apenas", type=int, default=None, help="gera só os N primeiros cenários de treino "
                                                            "(e ~20%% disso de validação)")
    p.add_argument("--sobrescrever", action="store_true", help="regrava .sr3 sintéticos já existentes")
    return p.parse_args()


def ler_molde(caminho, n_total):
    with h5py.File(caminho, "r") as f:
        sp = f["SpatialProperties"]
        grid = None
        for k in sorted(sp):
            if k.isdigit() and "GRID" in sp[k]:
                grid = sp[k]["GRID"]
                break
        if grid is None:
            raise KeyError(f"'{caminho}' não tem SpatialProperties/<passo>/GRID.")
        icstps = grid["ICSTPS"][:].astype(np.int64)
        if icstps.size != n_total:
            raise ValueError(f"O molde tem {icstps.size} blocos; o deck tem {n_total}.")
        molde = {"icstps": icstps,
                 "blocksize": grid["BLOCKSIZE"][:].astype(np.float64).reshape(n_total, 3),
                 "blockdepth": grid["BLOCKDEPTH"][:].astype(np.float64),
                 "componentes": [c["Name"].decode("latin-1").strip() for c in f["General/ComponentTable"][:]]}
    return molde


def molde_do_deck(arrays, n_total, nk):
    por = arrays["POR"].reshape(-1, order="F")
    ativo = por > 0
    icstps = np.zeros(n_total, dtype=np.int64)
    icstps[ativo] = np.arange(1, ativo.sum() + 1)
    k = np.repeat(np.arange(nk), n_total // nk)
    return {"icstps": icstps,
            "blocksize": np.column_stack([np.full(n_total, 100.0), np.full(n_total, 100.0), np.full(n_total, 5.0)]),
            "blockdepth": 2000.0 + 5.0 * k + 2.5,
            "componentes": COMPONENTES_PADRAO}


def nome_variavel_sr3(variavel, componentes):
    """'GASCOMMOL(CO2)' -> 'GASCOMMOL(1)' conforme o ComponentTable."""
    m = re.fullmatch(r"(.+)\(([^)]+)\)", variavel)
    if m and not m.group(2).isdigit():
        comps = [c.upper() for c in componentes]
        return f"{m.group(1)}({comps.index(m.group(2).upper()) + 1})"
    return variavel


def nome_propriedade_sr3(prop, componentes):
    m = re.fullmatch(r"([XYZW])_(.+)", prop.upper())
    if m:
        comps = [c.upper() for c in componentes]
        if m.group(2) in comps:
            return f"{m.group(1)}({comps.index(m.group(2)) + 1})"
    return prop.upper()


def main():
    configurar_console()
    args = argumentos()
    cfg = carregar_config()
    saida = os.path.abspath(args.saida or (cfg.PASTA_DOE.rstrip("\\/") + "_sintetico"))

    deck = CMGDeck(cfg.DECK_BASE, verbose=False)
    ni, nj, nk, n_total = deck.ni, deck.nj, deck.nk, deck.n_total
    arrays = deck.carregar_arrays_estaticos()
    molde = ler_molde(args.modelo_sr3, n_total) if args.modelo_sr3 else molde_do_deck(arrays, n_total, nk)
    comps = molde["componentes"]
    if "CO2" not in [c.upper() for c in comps]:
        raise ValueError(f"O ComponentTable do molde não tem CO2: {comps}")
    ativo = molde["icstps"] > 0
    ordem_packed = molde["icstps"][ativo] - 1
    n_ativos = int(ativo.sum())

    # ------------------------------------------------------------------ plano
    abas = pd.read_excel(cfg.ARQUIVO_PLANO_DOE, sheet_name=None)
    plano = abas["Cenarios_LHS_CMG"]
    if args.apenas:
        treino = plano[plano["Conjunto_DoE"] == "TREINO"].head(args.apenas)
        val = plano[plano["Conjunto_DoE"] == "VALIDACAO_CEGA"].head(max(1, args.apenas // 5))
        plano = pd.concat([treino, val])
    abas["Cenarios_LHS_CMG"] = plano

    # ------------------------------------------------------------------ tempo (cronograma do deck)
    dias = set(deck.tempos_cartoes_dias) | {0.0}
    if cfg.ESTENDER_HORIZONTE_ATE:
        dias |= {(d - deck.data_inicial).total_seconds() / 86400.0
                 for d in deck.datas_extensao(cfg.ESTENDER_HORIZONTE_ATE, cfg.PASSO_EXTENSAO_ANOS)}
    dias = np.array(sorted(dias))
    sel = np.unique(np.round(np.linspace(0, len(dias) - 1, min(args.max_passos, len(dias)))).astype(int))
    dias = dias[sel]
    horizonte = float(dias[-1])
    data0 = deck.data_inicial
    tabela_tempo = np.zeros(len(dias), dtype=[("Index", "<u4"), ("Offset in days", "<f8"), ("Date", "<f8")])
    for i, d in enumerate(dias):
        dt = data0 + timedelta(days=float(d)) if data0 else None
        frac = (dt - dt.replace(hour=0, minute=0, second=0, microsecond=0)).total_seconds() / 86400.0 if dt else 0
        tabela_tempo[i] = (i, d, float(dt.strftime("%Y%m%d")) + frac if dt else 19700101.0 + d)

    props = [p.upper() for p in cfg.PROPRIEDADES_MALHA]
    tamanho_mb = (n_ativos * len(props) * 4 * len(dias) + n_total * (3 * 8 + 8 + 4)) / 1e6  # mapas + geometria
    print(f" -> {len(plano)} cenários | {len(dias)} passos com mapas ({dias[0]:g} a {horizonte:g} dias) | "
          f"{n_ativos} blocos ativos | ~{tamanho_mb:.0f} MB por .sr3 (~{tamanho_mb * len(plano) / 1e3:.1f} GB no total)",
          flush=True)

    # ------------------------------------------------------------------ geometria e poços
    nat = lambda a3: np.asarray(a3).reshape(-1, order="F")
    tres_d = lambda v: np.asarray(v).reshape((ni, nj, nk), order="F")
    dx, dy = tres_d(molde["blocksize"][:, 0]), tres_d(molde["blocksize"][:, 1])
    xc = nat(np.cumsum(dx, axis=0) - dx / 2)
    yc = nat(np.cumsum(dy, axis=1) - dy / 2)
    zc = molde["blockdepth"]
    extensao = max(np.ptp(xc[ativo]), np.ptp(yc[ativo]), 1.0)

    pocos = [p for p in deck.injetores if p in deck.perforacoes] or list(deck.perforacoes)
    distancia = np.full(n_total, np.inf)
    for poco in pocos:
        cel = np.array(deck.perforacoes[poco])
        idx = cel[:, 0] + ni * (cel[:, 1] + nj * cel[:, 2])
        idx = idx[ativo[idx]] if ativo[idx].any() else idx
        x0, y0 = xc[idx].mean(), yc[idx].mean()
        zmin, zmax = zc[idx].min(), zc[idx].max()
        dh = np.hypot(xc - x0, yc - y0)
        acima = np.clip(zmin - zc, 0, None)        # gás sobe com facilidade
        abaixo = np.clip(zc - zmax, 0, None)       # e desce com dificuldade
        distancia = np.minimum(distancia, np.sqrt(dh ** 2 + (5.0 * acima) ** 2 + (40.0 * abaixo) ** 2))
    if not pocos:
        aviso("O deck não tem perfurações (PERF): a pluma sintética nasce no centro da malha.")
        distancia = np.sqrt((xc - xc[ativo].mean()) ** 2 + (yc - yc[ativo].mean()) ** 2)

    id_falha = np.zeros(n_total, dtype=np.int64)
    nomes_falhas = list(arrays["falhas"])
    for f, nome in enumerate(nomes_falhas):
        c = arrays["falhas"][nome]["celulas"]
        if len(c):
            id_falha[c[:, 0] + ni * (c[:, 1] + nj * c[:, 2])] = f + 1
    profundidade_kpa = 1030.0 * 9.80665 * zc / 1000.0 + 101.325
    por_base = nat(arrays["POR"])

    # ------------------------------------------------------------------ papéis das séries
    crit = cfg.CRITERIO_IPCC
    papel = {crit["injetado"]: "injetado"}
    if crit.get("produzido"):
        papel[crit["produzido"]] = "produzido"
    for n, fase in zip(crit["retido"], ["gas", "oleo", "aquoso"]):
        papel[n] = fase

    # ------------------------------------------------------------------ escrita
    os.makedirs(saida, exist_ok=True)
    avisados = set()
    n_feitos = 0
    for _, linha in plano.iterrows():
        sid = linha["ID_Simulacao"]
        destino = os.path.join(saida, sid, f"{sid}.sr3")
        if os.path.exists(destino):
            with h5py.File(destino, "r") as f:
                sintetico = f.attrs.get("Simulator Name", b"") in (MARCA, MARCA.encode())
            if not sintetico:
                aviso(f"{destino} veio do CMG: não será sobrescrito.")
                continue
            if not args.sobrescrever:
                print(f" -> {sid}: já existe (use --sobrescrever para regravar)", flush=True)
                n_feitos += 1
                continue
        os.makedirs(os.path.dirname(destino), exist_ok=True)

        taxa, m_por, m_perm, mult_falha = 1.0, 1.0, 1.0, {n: arrays["falhas"][n]["multiplicador"] for n in nomes_falhas}
        for nome, spec in cfg.CONFIG_INCERTEZAS.items():
            v, ap = float(linha[nome]), spec.get("aplicar", {})
            if ap.get("tipo") == "taxa_injecao":
                taxa *= v
            elif ap.get("tipo") == "mult_array" and "POR" in ap["arrays"]:
                m_por *= v
            elif ap.get("tipo") == "mult_array" and any(a.startswith("PERM") for a in ap["arrays"]):
                m_perm *= v
            elif ap.get("tipo") == "transf" and ap.get("falha") in mult_falha:
                mult_falha[ap["falha"]] = v
        fator_falha = np.ones(n_total)
        for f, nome in enumerate(nomes_falhas):
            ret = np.clip(0.3 + 0.7 * (np.log10(max(mult_falha[nome], 1e-12)) + 8.0) / 8.0, 0.05, 1.0)
            fator_falha[id_falha == f + 1] = ret

        # Inventários com balanço de massa fechado
        q = 5.0e7 * taxa                                       # mol de CO2 injetados por dia
        injetado = q * dias
        produzido = 0.25 * injetado
        liquido = injetado - produzido
        frac_aq = np.clip(0.3 * (1 - np.exp(-dias / 3650.0)) * m_por, 0, 0.5)
        frac_oleo = 0.4
        retido0 = {"gas": 0.0, "oleo": 3.6e12, "aquoso": 0.0}
        fases = {"gas": retido0["gas"] + (1 - frac_aq - frac_oleo) * liquido,
                 "oleo": retido0["oleo"] + frac_oleo * liquido,
                 "aquoso": retido0["aquoso"] + frac_aq * liquido}
        series = {"injetado": injetado, "produzido": produzido, **fases}
        gas_ref = 0.6 * 0.75 * 5.0e7 * horizonte

        # Grava em .parcial e renomeia: um .sr3 interrompido no meio nunca passa por pronto
        with h5py.File(destino + ".parcial", "w") as f:
            f.attrs["Simulator Name"] = MARCA
            f.attrs["Title 1"] = f"Cenario sintetico {sid}"
            f["General/ComponentTable"] = np.array([(c.encode(),) for c in comps], dtype=[("Name", "S20")])
            f["General/MasterTimeTable"] = tabela_tempo
            g = f.create_group("SpatialProperties/000000/GRID")
            g["ICSTPS"] = molde["icstps"].astype(np.int32)
            g["BLOCKSIZE"] = molde["blocksize"].reshape(-1)
            g["BLOCKDEPTH"] = molde["blockdepth"]

            for i, d in enumerate(dias):
                raio = 0.35 * extensao * (max(fases["gas"][i], 0.0) / gas_ref) ** (1 / 3) * m_perm ** 0.25 / m_por ** (1 / 3)
                sg = 0.7 * np.exp(-(distancia / max(raio, 1.0)) ** 2) * fator_falha
                so = 0.8 * (1.0 - sg)
                sw = 1.0 - sg - so
                dp = 8000.0 * taxa / m_perm * np.exp(-distancia / (0.5 * extensao)) * (1 - np.exp(-d / 180.0))
                pres = profundidade_kpa + dp
                campos = {"PRES": pres, "SG": sg, "SO": so, "SW": sw,
                          "DENG": 600.0 + 0.002 * dp, "DENO": np.full(n_total, 750.0), "DENW": np.full(n_total, 1030.0),
                          "KRG": sg ** 2, "KRO": so ** 2, "KRW": sw ** 2,
                          "VISG": np.full(n_total, 0.05), "VISO": np.full(n_total, 1.0), "VISW": np.full(n_total, 0.6),
                          "Y_CO2": np.full(n_total, 0.8), "X_CO2": 0.15 * sg / 0.7, "W_CO2": 0.02 * sg / 0.7,
                          "POROS": por_base * m_por, "PH": 7.0 - 2.0 * sg, "DPORMNR": np.zeros(n_total)}
                grupo = f.require_group(f"SpatialProperties/{i:06d}")
                for prop in props:
                    valores = campos.get(prop)
                    if valores is None:
                        if prop not in avisados:
                            aviso(f"Propriedade '{prop}' sem modelo sintético: gravada como zero.")
                            avisados.add(prop)
                        valores = np.zeros(n_total)
                    packed = np.empty(n_ativos, dtype=np.float32)
                    packed[ordem_packed] = valores[ativo]
                    grupo[nome_propriedade_sr3(prop, comps)] = packed

            por_grupo = {}
            for nome, (grupo_ts, origem, variavel) in cfg.SERIES_ESCALARES.items():
                valores = series.get(papel.get(nome))
                if valores is None:
                    if nome not in avisados:
                        aviso(f"Série '{nome}' sem papel no CRITERIO_IPCC: gravada como zero.")
                        avisados.add(nome)
                    valores = np.zeros(len(dias))
                por_grupo.setdefault(grupo_ts, []).append((origem, nome_variavel_sr3(variavel, comps), valores))
            for grupo_ts, itens in por_grupo.items():
                origens = list(dict.fromkeys(o for o, _, _ in itens))
                variaveis = list(dict.fromkeys(v for _, v, _ in itens))
                dados = np.zeros((len(dias), len(variaveis), len(origens)))
                for o, v, val in itens:
                    dados[:, variaveis.index(v), origens.index(o)] = val
                base = f"TimeSeries/{grupo_ts}"
                f[f"{base}/Data"] = dados
                f[f"{base}/Variables"] = np.array([v.encode() for v in variaveis])
                f[f"{base}/Origins"] = np.array([o.encode() for o in origens])
                f[f"{base}/Timesteps"] = np.arange(len(dias), dtype=np.uint32)
        os.replace(destino + ".parcial", destino)
        print(f" -> {sid} ({linha['Conjunto_DoE']}): {destino}", flush=True)
        n_feitos += 1
        progresso(n_feitos / len(plano), f"{sid} gravado")

    # ------------------------------------------------------------------ plano e config do teste
    plano_saida = os.path.join(saida, "plano_simulacoes_lhs_doe.xlsx")
    with pd.ExcelWriter(plano_saida, engine="openpyxl") as w:
        for nome_aba, df in abas.items():
            df.to_excel(w, sheet_name=nome_aba, index=False)
    caminho_cfg = os.path.join(saida, "config_teste_sintetico.py")
    with open(caminho_cfg, "w", encoding="utf-8") as f:
        f.write(f'''"""Configuração gerada por gerar_sr3_sinteticos.py: mesmo estudo, resultados sintéticos."""
import os
import runpy
import sys

sys.path.insert(0, r"{os.path.dirname(os.path.abspath(__file__))}")
# Herda tudo do config usado para gerar os .sr3 e troca só as pastas
globals().update({{k: v for k, v in runpy.run_path(r"{os.path.abspath(cfg.__file__)}").items() if k.isupper()}})

PASTA_DOE = r"{saida}"
ARQUIVO_PLANO_DOE = os.path.join(PASTA_DOE, "plano_simulacoes_lhs_doe.xlsx")
ARQUIVO_ROM = os.path.join(PASTA_DOE, "rom_sintetico.pt")
PASTA_RESULTADOS = os.path.join(PASTA_DOE, "resultados_monte_carlo")
''')
    print("\n" + "=" * 78)
    print(f" .sr3 sintéticos prontos em: {saida}")
    print(" Para testar as etapas 2 e 3 com eles (PowerShell):")
    print(f'   $env:ROM_CONFIG = "{caminho_cfg}"')
    print("   .venv\\Scripts\\python.exe etapa2_treinamento_rom.py")
    print("   .venv\\Scripts\\python.exe etapa3_monte_carlo_risco.py")
    print('   Remove-Item Env:ROM_CONFIG   # volta ao estudo real')
    print("=" * 78)


if __name__ == "__main__":
    main()
