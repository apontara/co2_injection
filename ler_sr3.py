"""
Leitor de arquivos SR3 (saída dos simuladores CMG: IMEX, GEM, STARS).

O SR3 é um arquivo HDF5. Este script percorre o arquivo e imprime na tela
todas as variáveis disponíveis, organizadas por seção:

  - Cabeçalho (simulador, versão, título)
  - General          -> componentes, tempos, unidades, tabelas auxiliares
  - TimeSeries       -> séries temporais (WELLS, GROUPS, SECTORS, LAYERS...)
  - SpatialProperties-> propriedades de malha (PRES, SO, SW, POR, PERMI...)
  - Tables           -> tabelas de entrada (permeabilidade relativa etc.)

Uso:
    python ler_sr3.py arquivo.sr3
    python ler_sr3.py arquivo.sr3 --arvore          # também mostra a árvore HDF5 completa
    python ler_sr3.py arquivo.sr3 --max-origens 0   # lista todos os poços/grupos/camadas

Dependências:
    pip install h5py numpy
"""

import argparse
import re
import sys
from collections import defaultdict
from datetime import datetime, timedelta

import h5py
import numpy as np

ARQUIVO_PADRAO = r"C:\Users\Andre\Downloads\cmg\UNISIM_IV_2022_base_case.sr3"


# ---------------------------------------------------------------------------
# Utilidades
# ---------------------------------------------------------------------------
def txt(valor):
    """Converte bytes/np.bytes_ do HDF5 em str."""
    if isinstance(valor, (bytes, np.bytes_)):
        return valor.decode("latin-1").strip()
    return str(valor).strip()


def titulo(texto, char="="):
    print()
    print(char * 100)
    print(texto)
    print(char * 100)


def data_cmg(valor):
    """Converte a data do CMG (YYYYMMDD.fração_do_dia) para datetime."""
    dia = int(valor)
    base = datetime.strptime(str(dia), "%Y%m%d")
    return base + timedelta(days=float(valor) - dia)


def resumir_lista(itens, maximo):
    if maximo and len(itens) > maximo:
        return ", ".join(itens[:maximo]) + f", ... (+{len(itens) - maximo})"
    return ", ".join(itens)


# ---------------------------------------------------------------------------
# Metadados: nomes longos e unidades
# ---------------------------------------------------------------------------
class Metadados:
    def __init__(self, f):
        self.componentes = []
        if "General/ComponentTable" in f:
            self.componentes = [txt(r["Name"]) for r in f["General/ComponentTable"][:]]

        # Índice de dimensionalidade -> unidade de saída
        self.unidades = {}
        if "General/UnitsTable" in f:
            for r in f["General/UnitsTable"][:]:
                self.unidades[int(r["Index"])] = txt(r["Output Unit"])

        # Palavra-chave -> (nome curto, nome longo, dimensionalidade)
        self.nomes = {}
        if "General/NameRecordTable" in f:
            for r in f["General/NameRecordTable"][:]:
                chave = txt(r["Keyword"])
                if chave:
                    self.nomes[chave] = (
                        txt(r["Name"]),
                        txt(r["Long Name"]),
                        txt(r["Dimensionality"]),
                    )

        # Tabela mestre de tempos: índice -> (dias, data)
        self.tempos = {}
        if "General/MasterTimeTable" in f:
            for r in f["General/MasterTimeTable"][:]:
                self.tempos[int(r["Index"])] = (float(r["Offset in days"]), float(r["Date"]))

    def unidade(self, dimensionalidade):
        """'11|-13|' -> 'm3/day'. Expoentes negativos vão para o denominador."""
        if not dimensionalidade:
            return "-"
        num, den = [], []
        for parte in filter(None, dimensionalidade.split("|")):
            idx = int(parte)
            nome = self.unidades.get(abs(idx), f"?{abs(idx)}")
            (den if idx < 0 else num).append(nome)
        texto = "*".join(num) if num else "1"
        if den:
            texto += "/" + "/".join(den)
        return texto

    def descrever(self, variavel):
        """Retorna (nome longo, unidade) de uma variável, tratando sufixos de componente '(n)'."""
        chave, comp = variavel, None
        m = re.fullmatch(r"(.+)\((\d+)\)", variavel)
        if m and variavel not in self.nomes:
            chave = m.group(1) + "$C"
            idx = int(m.group(2)) - 1
            comp = self.componentes[idx] if 0 <= idx < len(self.componentes) else m.group(2)

        if chave not in self.nomes:
            return "(sem descrição no NameRecordTable)", "?"

        _, longo, dim = self.nomes[chave]
        if comp is not None:
            longo = longo.replace("$C", f" [{comp}]")
        return longo, self.unidade(dim)

    def intervalo(self, indices):
        """Texto com o período coberto por uma lista de índices de tempo."""
        validos = [int(i) for i in indices if int(i) in self.tempos]
        if not validos:
            return ""
        d0, t0 = self.tempos[min(validos)]
        d1, t1 = self.tempos[max(validos)]
        return (f"{data_cmg(t0):%d/%m/%Y} ({d0:g} d)  ->  "
                f"{data_cmg(t1):%d/%m/%Y} ({d1:g} d)")


# ---------------------------------------------------------------------------
# Seções
# ---------------------------------------------------------------------------
def mostrar_cabecalho(f, caminho):
    titulo(f"ARQUIVO SR3: {caminho}")
    for k, v in f.attrs.items():
        print(f"  {k:<20}: {txt(v)}")


def mostrar_general(f, meta):
    titulo("GENERAL - informações gerais")
    if "General" not in f:
        print("  (seção ausente)")
        return

    print(f"  Componentes ({len(meta.componentes)}): {', '.join(meta.componentes)}")
    if meta.tempos:
        print(f"  Tempos na MasterTimeTable: {len(meta.tempos)}  |  {meta.intervalo(meta.tempos)}")

    print("\n  Unidades de saída:")
    for r in f["General/UnitsTable"][:] if "General/UnitsTable" in f else []:
        print(f"    {int(r['Index']):>3}  {txt(r['Dimensionality']):<30} {txt(r['Output Unit'])}")

    print("\n  Tabelas em /General:")
    for nome, obj in f["General"].items():
        if isinstance(obj, h5py.Dataset):
            campos = ", ".join(obj.dtype.names) if obj.dtype.names else str(obj.dtype)
            print(f"    {nome:<22} {obj.shape[0]:>7} linhas  [{campos}]")


def mostrar_timeseries(f, meta, max_origens):
    titulo("TIMESERIES - séries temporais")
    if "TimeSeries" not in f:
        print("  (seção ausente)")
        return

    for grupo_nome, grupo in f["TimeSeries"].items():
        if "Variables" not in grupo or "Data" not in grupo:
            continue

        variaveis = [txt(v) for v in grupo["Variables"][:]]
        origens = [txt(o) for o in grupo["Origins"][:]] if "Origins" in grupo else []
        passos = grupo["Timesteps"][:] if "Timesteps" in grupo else []
        dados = grupo["Data"]  # forma: (tempo, variável, origem)

        titulo(f"TimeSeries/{grupo_nome}", "-")
        print(f"  Data shape (tempos, variáveis, origens): {dados.shape}")
        print(f"  Passos de tempo: {len(passos)}  |  {meta.intervalo(passos)}")
        print(f"  Origens ({len(origens)}): {resumir_lista(origens, max_origens)}")
        print(f"  Variáveis ({len(variaveis)}):\n")

        valores = dados[()]
        print(f"    {'#':>3}  {'Variável':<14} {'Unidade':<16} {'Mín':>13} {'Máx':>13}  Descrição")
        print(f"    {'-' * 3}  {'-' * 14} {'-' * 16} {'-' * 13} {'-' * 13}  {'-' * 40}")
        for i, var in enumerate(variaveis):
            longo, uni = meta.descrever(var)
            serie = valores[:, i, :]
            serie = serie[np.isfinite(serie)]
            vmin = f"{serie.min():13.5g}" if serie.size else f"{'-':>13}"
            vmax = f"{serie.max():13.5g}" if serie.size else f"{'-':>13}"
            print(f"    {i:>3}  {var:<14} {uni:<16} {vmin} {vmax}  {longo}")

        outros = [n for n in grupo if n not in ("Data", "Variables", "Origins", "Timesteps")]
        if outros:
            print(f"\n  Outros datasets: {', '.join(outros)}")


def mostrar_spatial(f, meta, max_origens):
    titulo("SPATIALPROPERTIES - propriedades de malha")
    if "SpatialProperties" not in f:
        print("  (seção ausente)")
        return

    # palavra-chave -> lista de (passo de tempo, tamanho)
    ocorrencias = defaultdict(list)
    passos = []
    for nome, obj in f["SpatialProperties"].items():
        if not isinstance(obj, h5py.Group) or not nome.isdigit():
            continue
        passos.append(int(nome))

        def coletar(caminho, item, passo=int(nome)):
            if isinstance(item, h5py.Dataset):
                ocorrencias[caminho].append((passo, item.shape[0] if item.shape else 1))

        obj.visititems(coletar)

    print(f"  Passos de tempo com propriedades ({len(passos)}): "
          f"{resumir_lista([str(p) for p in sorted(passos)], max_origens)}")
    print(f"  {meta.intervalo(passos)}")

    estat = {}
    if "SpatialProperties/Statistics" in f:
        for r in f["SpatialProperties/Statistics"][:]:
            estat[txt(r["Keyword"])] = (float(r["Min"]), float(r["Max"]))

    print(f"\n  Propriedades ({len(ocorrencias)}):\n")
    print(f"    {'Propriedade':<22} {'Unidade':<10} {'Nº tempos':>9} {'Tamanho':>10} "
          f"{'Mín':>12} {'Máx':>12}  Descrição")
    print(f"    {'-' * 22} {'-' * 10} {'-' * 9} {'-' * 10} {'-' * 12} {'-' * 12}  {'-' * 40}")
    for caminho in sorted(ocorrencias):
        chave = caminho.split("/")[-1]
        longo, uni = meta.descrever(chave)
        lista = ocorrencias[caminho]
        tam = max(t for _, t in lista)
        vmin, vmax = estat.get(chave, (None, None))
        smin = f"{vmin:12.5g}" if vmin is not None else f"{'-':>12}"
        smax = f"{vmax:12.5g}" if vmax is not None else f"{'-':>12}"
        print(f"    {caminho:<22} {uni:<10} {len(lista):>9} {tam:>10} {smin} {smax}  {longo}")


def mostrar_tables(f):
    titulo("TABLES - tabelas de entrada")
    if "Tables" not in f:
        print("  (seção ausente)")
        return

    def visitar(caminho, obj):
        if isinstance(obj, h5py.Dataset):
            campos = ", ".join(obj.dtype.names) if obj.dtype.names else str(obj.dtype)
            print(f"    {caminho:<32} {obj.shape[0]:>5} linhas  [{campos}]")

    f["Tables"].visititems(visitar)


def mostrar_arvore(f):
    titulo("ÁRVORE HDF5 COMPLETA")

    def visitar(caminho, obj):
        nivel = caminho.count("/")
        nome = caminho.split("/")[-1]
        if isinstance(obj, h5py.Group):
            print(f"  {'    ' * nivel}{nome}/")
        else:
            tipo = "tabela" if obj.dtype.names else str(obj.dtype)
            print(f"  {'    ' * nivel}{nome}  shape={obj.shape}  tipo={tipo}")

    f.visititems(visitar)


# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Lista as variáveis de um arquivo SR3 do CMG.")
    parser.add_argument("arquivo", nargs="?", default=ARQUIVO_PADRAO, help="caminho do .sr3")
    parser.add_argument("--arvore", action="store_true", help="imprime também a árvore HDF5 completa")
    parser.add_argument("--max-origens", type=int, default=40,
                        help="máximo de poços/grupos/camadas listados (0 = todos)")
    args = parser.parse_args()

    # Evita erro de acentuação no console do Windows
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    with h5py.File(args.arquivo, "r") as f:
        meta = Metadados(f)
        mostrar_cabecalho(f, args.arquivo)
        mostrar_general(f, meta)
        mostrar_timeseries(f, meta, args.max_origens)
        mostrar_spatial(f, meta, args.max_origens)
        mostrar_tables(f)
        if args.arvore:
            mostrar_arvore(f)


if __name__ == "__main__":
    main()
