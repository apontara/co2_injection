"""
EMPACOTA UM ESTUDO PARA TREINAR O ROM (ETAPA 2) NO GOOGLE COLAB COM GPU

Gera, em <PASTA_DOE>/colab (ou --saida):
  pacote_rom_colab.zip
    projeto/         módulos usados pela etapa 2
    deck/            o .dat e todos os *INCLUDE (mesma estrutura de pastas)
    doe/             o plano do DoE e os .sr3 ENXUTOS: só GRID, TimeSeries e as propriedades de
                     PROPRIEDADES_MALHA (o resto dos mapas não é usado no treino)
    config_colab.py  a configuração do estudo com os caminhos trocados pelos do pacote
  treinar_rom_colab.ipynb   notebook que descompacta, treina na GPU e devolve o .pt

Uso:  python preparar_colab.py [--saida pasta] [--completo]
      --completo copia os .sr3 inteiros, sem enxugar.
O .pt treinado no Colab abre normalmente na etapa 3 e na interface (os pesos são salvos na CPU).
"""

import argparse
import os
import pprint
import shutil
import tempfile
import zipfile

import h5py
import pandas as pd

from rom_cmg_io import CMGDeck, LeitorSR3, localizar_sr3
from rom_utils import aviso, carregar_config, concluir_etapa, configurar_console, iniciar_etapa, tratar_erro_etapa

configurar_console()
PASTA_PROJETO = os.path.dirname(os.path.abspath(__file__))
MODULOS = ["rom_utils.py", "rom_cmg_io.py", "rom_amostragem.py", "rom_modelo.py", "etapa2_treinamento_rom.py"]
NOTEBOOK = os.path.join(PASTA_PROJETO, "colab", "treinar_rom_colab.ipynb")
CAMINHOS = ("PASTA_CMG", "DECK_BASE", "PASTA_DOE", "ARQUIVO_PLANO_DOE", "ARQUIVO_ROM", "PASTA_RESULTADOS")


def sr3_enxuto(origem, destino, propriedades, ni, nj, nk):
    """Copia o .sr3 mantendo tudo menos os mapas de SpatialProperties que o treino não usa."""
    leitor = LeitorSR3(origem, ni, nj, nk)
    manter = {leitor.resolver_propriedade(p) for p in propriedades} - {None}
    with h5py.File(origem, "r") as f, h5py.File(destino, "w") as g:
        g.attrs.update(dict(f.attrs))
        for nome in f:
            if nome != "SpatialProperties":
                f.copy(f[nome], g, name=nome)
        sp_f, sp_g = f["SpatialProperties"], g.create_group("SpatialProperties")
        sp_g.attrs.update(dict(sp_f.attrs))
        for passo, grupo in sp_f.items():
            if not isinstance(grupo, h5py.Group):
                sp_f.copy(grupo, sp_g, name=passo)
                continue
            novo = sp_g.create_group(passo)
            novo.attrs.update(dict(grupo.attrs))
            for nome, obj in grupo.items():
                if obj.name == leitor.caminho_grid or nome.upper() in manter:
                    grupo.copy(obj, novo, name=nome)


def escrever_config_colab(caminho, valores, deck_rel, plano_nome, rom_nome):
    linhas = ["# Configuração para treinar no Google Colab, gerada por preparar_colab.py.",
              "# É a configuração do estudo com os caminhos trocados pelos do pacote.",
              "import os", "", "BASE = os.path.dirname(os.path.abspath(__file__))", ""]
    for chave, valor in valores.items():
        if chave not in CAMINHOS:
            linhas.append(f"{chave} = {pprint.pformat(valor, width=110, sort_dicts=False)}")
    juntar = lambda *partes: "os.path.join(BASE, " + ", ".join(repr(p) for p in partes) + ")"
    linhas += ["", "# Caminhos dentro do pacote",
               f"PASTA_CMG = {juntar('deck')}",
               f"DECK_BASE = {juntar('deck', *deck_rel.split('/'))}",
               f"PASTA_DOE = {juntar('doe')}",
               f"ARQUIVO_PLANO_DOE = {juntar('doe', plano_nome)}",
               f"ARQUIVO_ROM = {juntar(rom_nome)}",
               f"PASTA_RESULTADOS = {juntar('resultados')}",
               'DISPOSITIVO = "auto"']
    with open(caminho, "w", encoding="utf-8") as f:
        f.write("\n".join(linhas) + "\n")


def relativo(caminho, base):
    rel = os.path.relpath(caminho, base)
    return os.path.basename(caminho) if rel.startswith("..") else rel.replace(os.sep, "/")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--saida", help="pasta de saída (padrão: <PASTA_DOE>/colab)")
    ap.add_argument("--completo", action="store_true", help="copia os .sr3 inteiros")
    args = ap.parse_args()

    iniciar_etapa("COLAB 1", "Leitura do estudo, do deck e dos .sr3 do DoE")
    try:
        cfg = carregar_config()
        valores = {k: getattr(cfg, k) for k in dir(cfg) if k.isupper() and not k.startswith("_")}
        deck = CMGDeck(cfg.DECK_BASE, verbose=False)
        deck.carregar_arrays_estaticos()  # garante que os includes dos arrays e das falhas foram resolvidos
        includes = sorted({i["caminho"] for i in deck._cache_includes.values() if i.get("caminho")})
        plano = pd.read_excel(cfg.ARQUIVO_PLANO_DOE, sheet_name="Cenarios_LHS_CMG")
        sr3s = [(i, localizar_sr3(cfg.PASTA_DOE, i)) for i in plano["ID_Simulacao"]]
        faltando = [i for i, s in sr3s if s is None]
        sr3s = [(i, s) for i, s in sr3s if s is not None]
        if not sr3s:
            raise FileNotFoundError(f"Nenhum .sr3 do plano encontrado em '{cfg.PASTA_DOE}'.")
        if faltando:
            aviso(f"{len(faltando)} cenário(s) sem .sr3 ficam fora do pacote: {faltando}")
        if deck.ausentes:
            aviso(f"*INCLUDE não encontrados (ficam fora do pacote): {deck.ausentes}")
        saida = os.path.abspath(args.saida or os.path.join(cfg.PASTA_DOE, "colab"))
        os.makedirs(saida, exist_ok=True)
        concluir_etapa("COLAB 1", f"{len(sr3s)} .sr3, deck com {len(includes)} include(s).")
    except Exception as e:
        tratar_erro_etapa("COLAB 1 (Leitura do estudo)", e, "Confira DECK_BASE, ARQUIVO_PLANO_DOE e PASTA_DOE.")

    iniciar_etapa("COLAB 2", "Montagem do pacote .zip")
    try:
        arquivo_zip = os.path.join(saida, "pacote_rom_colab.zip")
        temporaria = tempfile.mkdtemp(prefix="rom_colab_")
        deck_rel = relativo(deck.caminho, deck.base_dir)
        with zipfile.ZipFile(arquivo_zip, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as z:
            for m in MODULOS:
                z.write(os.path.join(PASTA_PROJETO, m), f"projeto/{m}")
            z.write(deck.caminho, f"deck/{deck_rel}")
            for inc in includes:
                z.write(inc, f"deck/{relativo(inc, deck.base_dir)}")
            plano_nome = os.path.basename(cfg.ARQUIVO_PLANO_DOE)
            z.write(cfg.ARQUIVO_PLANO_DOE, f"doe/{plano_nome}")
            config_tmp = os.path.join(temporaria, "config_colab.py")
            escrever_config_colab(config_tmp, valores, deck_rel, plano_nome, os.path.basename(cfg.ARQUIVO_ROM))
            z.write(config_tmp, "config_colab.py")
            for n, (id_sim, sr3) in enumerate(sr3s, 1):
                origem = sr3
                if not args.completo:
                    origem = os.path.join(temporaria, f"{id_sim}.sr3")
                    sr3_enxuto(sr3, origem, cfg.PROPRIEDADES_MALHA, deck.ni, deck.nj, deck.nk)
                z.write(origem, f"doe/{id_sim}/{id_sim}.sr3")
                print(f" -> {id_sim} ({n}/{len(sr3s)}, {os.path.getsize(sr3) / 1e6:.0f} MB -> "
                      f"{os.path.getsize(origem) / 1e6:.0f} MB)", flush=True)
                if origem != sr3:
                    os.remove(origem)
        shutil.rmtree(temporaria, ignore_errors=True)
        if os.path.isfile(NOTEBOOK):
            shutil.copy(NOTEBOOK, os.path.join(saida, os.path.basename(NOTEBOOK)))
        concluir_etapa("COLAB 2")
        print(f"\nPacote para o Colab pronto em: {arquivo_zip} ({os.path.getsize(arquivo_zip) / 1e9:.2f} GB)", flush=True)
        print(" 1. Envie o .zip para a pasta raiz do seu Google Drive.", flush=True)
        print(f" 2. Abra {os.path.join(saida, os.path.basename(NOTEBOOK))} no Colab "
              "(Arquivo > Fazer upload de notebook) e escolha um ambiente com GPU.", flush=True)
        print(" 3. Rode as células; no fim, carregue o .pt baixado na página 3 da interface.", flush=True)
    except Exception as e:
        tratar_erro_etapa("COLAB 2 (Pacote)", e, "Verifique o espaço em disco e a permissão de escrita na pasta de saída.")
