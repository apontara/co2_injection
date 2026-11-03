"""
Entrada/saída do CMG para o ROM:

  CMGDeck    -> lê o deck de ENTRADA (.dat) e seus *INCLUDE: malha, falhas (TRANSF), poços,
                cronograma (DATE/TIME/STOP = horizonte temporal) e arrays estáticos;
                gera os decks .dat de cada cenário do DoE (gerar_cenario).
  LeitorSR3  -> lê o .sr3 (HDF5) de uma simulação: mapas de malha por passo de tempo,
                geometria (BLOCKSIZE/BLOCKDEPTH), máscara de blocos ativos (ICSTPS)
                e séries escalares de TimeSeries.
"""

import os
import re
from datetime import datetime, timedelta

import h5py
import numpy as np

from rom_utils import aviso

# ------------------------------------------------------------------------------
# Utilidades de texto do CMG
# ------------------------------------------------------------------------------
RE_TOKEN = re.compile(r"'[^']*'|\"[^\"]*\"|\S+")
RE_NUMERO = re.compile(r"(?<![\w.'\"])([-+]?(?:\d+\.?\d*|\.\d+)(?:[eEdD][-+]?\d+)?)(?![\w.'\"])")
RE_ASPAS = re.compile(r"'[^']*'|\"[^\"]*\"")

ARRAYS_POR_PALAVRA = {
    "POR": "POR", "PERMI": "PERMI", "PERMX": "PERMI", "PERMJ": "PERMJ", "PERMY": "PERMJ",
    "PERMK": "PERMK", "PERMZ": "PERMK", "CORNERS": "CORNERS", "ZCORN": "CORNERS", "COORD": "CORNERS",
}
CATEGORIAS_SEM_EXPANSAO = {"POR", "PERMI", "PERMJ", "PERMK", "CORNERS", "FAULT"}
LIMITE_EXPANSAO_BYTES = 3_000_000


def _codigo(linha):
    """Parte da linha antes do comentário '**'."""
    return linha.split("**", 1)[0]


def _tokens(linha):
    return RE_TOKEN.findall(_codigo(linha))


def _kw(token):
    return token.lstrip("*").upper()


def _sem_aspas(token):
    return token.strip("'\"")


def _eh_nome(token):
    return token[:1] in ("'", '"')


def _eh_numero(token):
    try:
        float(token.replace("d", "e").replace("D", "E"))
        return True
    except ValueError:
        return False


def _formatar(valor):
    return f"{valor:.10g}"


def _faixa(token):
    """'12' -> [12]; '3:7' -> [3..7]; outro -> None (índices 1-based do CMG)."""
    a, sep, b = token.partition(":")
    if a.isdigit() and (not sep or b.isdigit()):
        return list(range(int(a), int(b or a) + 1))
    return None


def _substituir_numeros(codigo, funcao, maximo=None):
    """Aplica `funcao` aos números fora de aspas (no máximo `maximo` números)."""
    partes, pos, feitos = [], 0, 0
    for m in RE_ASPAS.finditer(codigo):
        trecho = codigo[pos:m.start()]
        if maximo is None or feitos < maximo:
            trecho, n = _subst_trecho(trecho, funcao, None if maximo is None else maximo - feitos)
            feitos += n
        partes.extend([trecho, m.group(0)])
        pos = m.end()
    trecho = codigo[pos:]
    if maximo is None or feitos < maximo:
        trecho, n = _subst_trecho(trecho, funcao, None if maximo is None else maximo - feitos)
        feitos += n
    partes.append(trecho)
    return "".join(partes), feitos


def _subst_trecho(trecho, funcao, maximo):
    contador = [0]

    def troca(m):
        if maximo is not None and contador[0] >= maximo:
            return m.group(0)
        contador[0] += 1
        return _formatar(funcao(float(m.group(1).replace("d", "e").replace("D", "E"))))

    return RE_NUMERO.sub(troca, trecho), contador[0]


def _trocar_codigo(linha, novo_codigo):
    """Substitui a parte de código de uma linha preservando comentário e quebra de linha."""
    fim = "\n" if linha.endswith("\n") else ""
    corpo = linha[:-1] if fim else linha
    novo_codigo = novo_codigo.rstrip("\r\n")
    if "**" in corpo:
        return novo_codigo + "**" + corpo.split("**", 1)[1] + fim
    return novo_codigo + fim


def data_cmg_para_datetime(valor):
    """Data do .sr3 no formato AAAAMMDD.fração_do_dia -> datetime."""
    dia = int(valor)
    return datetime.strptime(str(dia), "%Y%m%d") + timedelta(days=float(valor) - dia)


def somar_anos(data, anos):
    """Soma anos (fracionários) a uma data preservando dia/mês quando possível."""
    inteiros = int(np.floor(anos))
    try:
        base = data.replace(year=data.year + inteiros)
    except ValueError:  # 29/02
        base = data.replace(year=data.year + inteiros, day=28)
    return base + timedelta(days=(anos - inteiros) * 365.25)


def ler_array_cmg(caminho, tamanho_esperado=None):
    """Lê um array do CMG expandindo a notação Fortran N*VALOR (ex.: 62*776189.19)."""
    valores = []
    with open(caminho, "r", encoding="latin-1") as f:
        for linha in f:
            for tok in _codigo(linha).split():
                if "*" in tok:
                    rep, _, val = tok.partition("*")
                    if rep.isdigit() and val:
                        try:
                            valores.extend([float(val)] * int(rep))
                        except ValueError:
                            pass
                    continue
                try:
                    valores.append(float(tok))
                except ValueError:
                    continue
    arr = np.asarray(valores, dtype=np.float32)
    if arr.size == 0:
        raise ValueError(f"Nenhum valor numérico encontrado em '{caminho}'.")
    if tamanho_esperado is not None:
        if arr.size < tamanho_esperado:
            raise ValueError(
                f"'{os.path.basename(caminho)}' tem {arr.size} valores, mas a malha exige {tamanho_esperado}.")
        arr = arr[:tamanho_esperado]
    return arr


# ==============================================================================
# DECK DE ENTRADA (.dat)
# ==============================================================================

class CMGDeck:
    """Deck de entrada do CMG (.dat) com todos os *INCLUDE resolvidos."""

    def __init__(self, caminho_dat, pastas_extras=None, verbose=True):
        if not os.path.isfile(caminho_dat):
            raise FileNotFoundError(f"Deck do CMG não encontrado: {caminho_dat}")
        if os.path.splitext(caminho_dat)[1].lower() == ".out":
            raise ValueError(
                "Forneça o deck de ENTRADA (.dat), não o .out. O .out só existe depois da simulação "
                "e ecoa os *INCLUDE truncados ('. . .'), então não serve para gerar os cenários do DoE.")

        self.verbose = verbose
        self.caminho = os.path.abspath(caminho_dat)
        self.base_dir = os.path.dirname(self.caminho)
        self.pastas_busca = [self.base_dir] + [os.path.abspath(p) for p in (pastas_extras or [])]
        with open(self.caminho, "r", encoding="latin-1") as f:
            self.linhas = f.readlines()

        self.ni = self.nj = self.nk = None
        self.falhas = {}             # nome -> {"multiplicador", "linha", "include"}
        self.includes = []           # includes do deck principal
        self._cache_includes = {}
        self.injetores, self.produtores = [], []
        self.perforacoes = {}        # poço -> [(i, j, k)] 0-based
        self.props_outsrf = []
        self.data_inicial = None
        self.tempos_cartoes_dias = []
        self.tem_stop = False
        self.ausentes = []

        self._analisar()
        if verbose:
            self.imprimir_resumo()

    # ------------------------------------------------------------------ includes
    def localizar_arquivo(self, nome):
        nome = _sem_aspas(nome).replace("/", os.sep).replace("\\", os.sep)
        direto = nome if os.path.isabs(nome) else os.path.join(self.base_dir, nome)
        if os.path.isfile(direto):
            return os.path.abspath(direto)
        alvo = os.path.basename(nome).lower()
        for raiz in self.pastas_busca:
            for pasta, _, arquivos in os.walk(raiz):
                for arq in arquivos:
                    if arq.lower() == alvo:
                        return os.path.abspath(os.path.join(pasta, arq))
        return None

    def _categoria_por_conteudo(self, caminho):
        with open(caminho, "r", encoding="latin-1") as f:
            for _ in range(200):
                linha = f.readline()
                if not linha:
                    break
                for tok in _tokens(linha):
                    if _eh_numero(tok) or _eh_nome(tok):
                        continue
                    return ARRAYS_POR_PALAVRA.get(_kw(tok), "OUTRO")
        return "OUTRO"

    def info_include(self, nome):
        chave = _sem_aspas(nome)
        if chave in self._cache_includes:
            return self._cache_includes[chave]
        caminho = self.localizar_arquivo(chave)
        if caminho is None:
            info = {"nome": chave, "caminho": None, "categoria": "AUSENTE", "expandir": False}
            if chave not in self.ausentes:
                self.ausentes.append(chave)
        else:
            if chave in self._includes_de_falha or "FAULT" in chave.upper():
                categoria = "FAULT"
            else:
                categoria = self._categoria_por_conteudo(caminho)
            expandir = categoria not in CATEGORIAS_SEM_EXPANSAO and os.path.getsize(caminho) < LIMITE_EXPANSAO_BYTES
            info = {"nome": chave, "caminho": caminho, "categoria": categoria, "expandir": expandir}
        self._cache_includes[chave] = info
        return info

    def linhas_expandidas(self, linhas=None, caminho=None, profundidade=0):
        """Percorre o deck com os includes de controle (poços, cronograma...) inseridos no lugar."""
        if linhas is None:
            linhas, caminho = self.linhas, self.caminho
        for idx, linha in enumerate(linhas):
            yield caminho, idx, linha
            tk = _tokens(linha)
            if len(tk) > 1 and _kw(tk[0]) == "INCLUDE":
                info = self.info_include(tk[1])
                if info["expandir"] and profundidade < 5:
                    with open(info["caminho"], "r", encoding="latin-1") as f:
                        yield from self.linhas_expandidas(f.readlines(), info["caminho"], profundidade + 1)

    # ------------------------------------------------------------------ análise
    def _analisar(self):
        # TRANSF 'nome' valor  seguido de *INCLUDE 'arquivo'
        self._includes_de_falha = set()
        falha_pendente = None
        for idx, linha in enumerate(self.linhas):
            tk = _tokens(linha)
            if not tk:
                continue
            k = _kw(tk[0])
            if k == "TRANSF" and len(tk) >= 3 and _eh_nome(tk[1]) and _eh_numero(tk[2]):
                falha_pendente = _sem_aspas(tk[1])
                self.falhas[falha_pendente] = {"multiplicador": float(tk[2]), "linha": idx, "include": None}
            elif k == "INCLUDE" and len(tk) > 1 and falha_pendente:
                self.falhas[falha_pendente]["include"] = _sem_aspas(tk[1])
                self._includes_de_falha.add(_sem_aspas(tk[1]))
                falha_pendente = None
            elif k == "GRID" and len(tk) >= 5 and self.ni is None:
                self.ni, self.nj, self.nk = int(tk[2]), int(tk[3]), int(tk[4])
            elif k not in ("TRANSF", "INCLUDE"):
                falha_pendente = None

        if self.ni is None:
            raise ValueError(f"Palavra-chave GRID (CORNER/CART/VARI) não encontrada em '{self.caminho}'.")
        self.n_total = self.ni * self.nj * self.nk

        for idx, linha in enumerate(self.linhas):
            tk = _tokens(linha)
            if len(tk) > 1 and _kw(tk[0]) == "INCLUDE":
                info = dict(self.info_include(tk[1]))
                info["linha"] = idx
                self.includes.append(info)

        apos_run = False
        poco_perf = None
        for _, _, linha in self.linhas_expandidas():
            tk = _tokens(linha)
            if not tk:
                continue
            k = _kw(tk[0])
            if poco_perf is not None:
                faixas = [_faixa(t) for t in tk[:3]] if len(tk) >= 3 else [None]
                if all(f is not None for f in faixas):
                    celulas = self.perforacoes.setdefault(poco_perf, [])
                    celulas += [(i - 1, j - 1, kk - 1) for i in faixas[0] for j in faixas[1] for kk in faixas[2]]
                    continue
                poco_perf = None
            if k == "PERF":
                nomes = [_sem_aspas(t) for t in tk[1:] if _eh_nome(t)]
                poco_perf = nomes[0] if nomes else None
            elif k == "OUTSRF" and len(tk) > 2 and _kw(tk[1]) == "GRID":
                self.props_outsrf = [_kw(t) for t in tk[2:] if _kw(t) != "NONE"]
            elif k in ("INJECTOR", "PRODUCER"):
                lista = self.injetores if k == "INJECTOR" else self.produtores
                for t in tk[1:]:
                    if _eh_nome(t) and _sem_aspas(t) not in lista:
                        lista.append(_sem_aspas(t))
            elif k == "RUN":
                apos_run = True
            elif apos_run and k == "STOP":
                self.tem_stop = True
                break
            elif apos_run and k == "DATE" and len(tk) >= 4:
                ano, mes, dia = int(float(tk[1])), int(float(tk[2])), float(tk[3])
                data = datetime(ano, mes, 1) + timedelta(days=dia - 1.0)
                if self.data_inicial is None:
                    self.data_inicial = data
                self.tempos_cartoes_dias.append((data - self.data_inicial).total_seconds() / 86400.0)
            elif apos_run and k == "TIME" and len(tk) >= 2 and _eh_numero(tk[1]):
                self.tempos_cartoes_dias.append(float(tk[1]))

        if not self.tempos_cartoes_dias:
            raise ValueError("Nenhum cartão DATE/TIME encontrado após *RUN: não há como definir o horizonte.")
        self.horizonte_dias = float(max(self.tempos_cartoes_dias))

    def mascara_pocos(self, pocos=None, dilatar=1):
        """Blocos perfurados (e vizinhos até `dilatar` blocos) dos poços indicados (padrão: todos)."""
        m = np.zeros((self.ni, self.nj, self.nk), dtype=bool)
        for poco, celulas in self.perforacoes.items():
            if pocos is not None and poco not in pocos:
                continue
            for i, j, k in celulas:
                if 0 <= i < self.ni and 0 <= j < self.nj and 0 <= k < self.nk:
                    m[max(i - dilatar, 0):i + dilatar + 1, max(j - dilatar, 0):j + dilatar + 1,
                      max(k - dilatar, 0):k + dilatar + 1] = True
        return m

    def datas_extensao(self, estender_ate, passo_anos=1.0):
        """Datas que a etapa 1 acrescenta ao cronograma ao estender o horizonte."""
        return self._datas_extensao(estender_ate, passo_anos)

    @property
    def data_final(self):
        if self.data_inicial is None:
            return None
        return self.data_inicial + timedelta(days=self.horizonte_dias)

    def include_da_categoria(self, categoria):
        for inc in self.includes:
            if inc["categoria"] == categoria:
                return inc
        return None

    def imprimir_resumo(self):
        print("\n" + "=" * 78, flush=True)
        print(f" DECK CMG: {os.path.basename(self.caminho)}", flush=True)
        print("=" * 78, flush=True)
        print(f" -> Malha (Ni x Nj x Nk)   : {self.ni} x {self.nj} x {self.nk} ({self.n_total} blocos)", flush=True)
        print(f" -> Falhas (TRANSF)        : " +
              ", ".join(f"{n}={v['multiplicador']:.3g}" for n, v in self.falhas.items()), flush=True)
        print(f" -> Injetores ({len(self.injetores):>2})          : {', '.join(self.injetores)}", flush=True)
        print(f" -> Produtores ({len(self.produtores):>2})         : {', '.join(self.produtores)}", flush=True)
        print(f" -> Perfurações (PERF)     : {sum(len(c) for c in self.perforacoes.values())} blocos "
              f"em {len(self.perforacoes)} poços", flush=True)
        print(f" -> *OUTSRF *GRID atual    : {self.props_outsrf or 'NONE'}", flush=True)
        if self.data_inicial:
            print(f" -> Horizonte              : {self.data_inicial:%d/%m/%Y} -> {self.data_final:%d/%m/%Y} "
                  f"({self.horizonte_dias:g} dias, {len(self.tempos_cartoes_dias)} cartões DATE/TIME)", flush=True)
        else:
            print(f" -> Horizonte              : {self.horizonte_dias:g} dias", flush=True)
        print("-" * 78, flush=True)
        for inc in self.includes:
            estado = "OK  " if inc["caminho"] else "ERRO"
            print(f" [{estado}] {inc['nome']:<32} categoria={inc['categoria']}", flush=True)
        print("=" * 78, flush=True)
        if self.ausentes:
            aviso(f"Includes não encontrados: {self.ausentes}. O CMG também precisará deles para rodar os cenários.")

    # ------------------------------------------------------------------ arrays estáticos
    def carregar_arrays_estaticos(self):
        """POR, PERMI/J/K (3D, ordem natural do CMG: I mais rápido) e células de cada falha."""
        forma = (self.ni, self.nj, self.nk)

        def ler(categoria, obrigatorio=True):
            inc = self.include_da_categoria(categoria)
            if inc is None or inc["caminho"] is None:
                if obrigatorio:
                    raise FileNotFoundError(f"Nenhum *INCLUDE com o array {categoria} foi encontrado no deck.")
                return None
            print(f" -> Lendo array estático {categoria}: {inc['nome']}", flush=True)
            return np.ascontiguousarray(ler_array_cmg(inc["caminho"], self.n_total).reshape(forma, order="F"))

        por = ler("POR")
        permi = ler("PERMI")
        permj = ler("PERMJ", obrigatorio=False)
        permk = ler("PERMK", obrigatorio=False)
        if permj is None:
            aviso("PERMJ não veio de *INCLUDE: usando PERMI (equivalente a PERMJ EQUALSI).")
            permj = permi.copy()
        if permk is None:
            aviso("PERMK não veio de *INCLUDE: usando 0.1 x PERMI.")
            permk = permi * 0.1

        padrao_celula = re.compile(r"(\d+)\s+(\d+)\s+(\d+)\s+(?:I|J|K)DIR[+-]", re.IGNORECASE)
        falhas = {}
        for nome, info in self.falhas.items():
            celulas = []
            caminho = self.localizar_arquivo(info["include"]) if info["include"] else None
            if caminho:
                with open(caminho, "r", encoding="latin-1") as f:
                    for m in padrao_celula.finditer(f.read()):
                        i, j, k = int(m.group(1)) - 1, int(m.group(2)) - 1, int(m.group(3)) - 1
                        if 0 <= i < self.ni and 0 <= j < self.nj and 0 <= k < self.nk:
                            celulas.append((i, j, k))
            falhas[nome] = {"multiplicador": info["multiplicador"],
                            "celulas": np.asarray(celulas, dtype=np.int64).reshape(-1, 3)}
        return {"POR": por, "PERMI": permi, "PERMJ": permj, "PERMK": permk, "falhas": falhas}

    # ------------------------------------------------------------------ geração de cenários
    def validar_incertezas(self, config_incertezas):
        """Confere se cada incerteza aponta para algo que existe no deck."""
        problemas = []
        for nome, spec in config_incertezas.items():
            aplicar = spec.get("aplicar")
            if not aplicar:
                problemas.append(f"'{nome}' não tem a chave 'aplicar' (não há como escrevê-la no deck).")
                continue
            tipo = aplicar.get("tipo")
            if tipo == "transf" and aplicar.get("falha") not in self.falhas:
                problemas.append(f"'{nome}': falha '{aplicar.get('falha')}' não existe. TRANSF do deck: {list(self.falhas)}")
            elif tipo == "mult_array":
                for arr in aplicar.get("arrays", []):
                    if self.include_da_categoria(arr) is None:
                        problemas.append(f"'{nome}': nenhum *INCLUDE com o array {arr}.")
            elif tipo == "taxa_injecao" and not self.injetores:
                problemas.append(f"'{nome}': o deck não tem poços INJECTOR.")
            elif tipo not in ("transf", "mult_array", "taxa_injecao"):
                problemas.append(f"'{nome}': tipo de aplicação desconhecido '{tipo}'.")
        if problemas:
            raise ValueError("Incertezas incompatíveis com o deck:\n    - " + "\n    - ".join(problemas))

    def _caminho_include_para(self, caminho_original, pasta_destino):
        try:
            return os.path.relpath(caminho_original, pasta_destino)
        except ValueError:  # drives diferentes no Windows
            return caminho_original

    def _reescrever_includes(self, linhas, pasta_destino, substituicoes):
        """Ajusta o caminho de cada *INCLUDE para a pasta do cenário."""
        saida = []
        for linha in linhas:
            tk = _tokens(linha)
            if len(tk) > 1 and _kw(tk[0]) == "INCLUDE":
                nome = _sem_aspas(tk[1])
                if nome in substituicoes:
                    novo = substituicoes[nome]
                else:
                    original = self.localizar_arquivo(nome)
                    novo = self._caminho_include_para(original, pasta_destino) if original else nome
                codigo = _codigo(linha)
                linha = _trocar_codigo(linha, codigo.replace(tk[1], f"'{novo}'", 1))
            saida.append(linha)
        return saida

    def gerar_cenario(self, id_sim, cenario, config_incertezas, pasta_destino,
                      propriedades_malha, frequencia_saida="*TIME",
                      estender_ate=None, passo_anos=1.0):
        """Escreve <pasta_destino>/<id_sim>.dat com as incertezas do cenário aplicadas."""
        os.makedirs(pasta_destino, exist_ok=True)
        mult_falha, mult_arrays, fator_taxa, controles = {}, {}, None, set()
        for nome, valor in cenario.items():
            aplicar = config_incertezas[nome]["aplicar"]
            if aplicar["tipo"] == "transf":
                mult_falha[aplicar["falha"]] = (nome, float(valor))
            elif aplicar["tipo"] == "mult_array":
                for arr in aplicar["arrays"]:
                    mult_arrays[arr] = (nome, float(valor))
            elif aplicar["tipo"] == "taxa_injecao":
                fator_taxa = (nome, float(valor))
                controles |= {c.upper() for c in aplicar.get("controles", ["STG", "STW"])}

        # 1) Includes de controle que contêm taxas de injetores: cópia escalonada na pasta do cenário
        substituicoes = {}
        if fator_taxa:
            for inc in self.includes:
                if not inc["expandir"]:
                    continue
                with open(inc["caminho"], "r", encoding="latin-1") as f:
                    linhas_inc = f.readlines()
                novas, n = _escalonar_taxas(linhas_inc, set(self.injetores), fator_taxa[1], controles)
                if n:
                    novo_nome = f"{os.path.splitext(os.path.basename(inc['nome']))[0]}_{id_sim}.inc"
                    novas = self._reescrever_includes(novas, pasta_destino, {})
                    with open(os.path.join(pasta_destino, novo_nome), "w", encoding="latin-1") as f:
                        f.writelines(novas)
                    substituicoes[inc["nome"]] = novo_nome

        # 2) Deck principal
        linhas = list(self.linhas)
        if fator_taxa:
            linhas, _ = _escalonar_taxas(linhas, set(self.injetores), fator_taxa[1], controles)

        saida = [
            f"** {'=' * 76}\n",
            f"** [ROM] Cenário {id_sim} gerado automaticamente a partir de {os.path.basename(self.caminho)}\n",
        ]
        saida += [f"** [ROM]   {n} = {_formatar(float(v))}\n" for n, v in cenario.items()]
        saida.append(f"** {'=' * 76}\n")

        bloco_saida = [
            "** [ROM] Saídas de malha exigidas pelo modelo de ordem reduzida\n",
            "*OUTSRF *GRID " + " ".join(_prop_para_outsrf(p) for p in propriedades_malha) + "\n",
            f"*WSRF *GRID {frequencia_saida}\n",
        ]
        datas_extra = self._datas_extensao(estender_ate, passo_anos)
        inseriu_saida = inseriu_stop = False

        for idx, linha in enumerate(linhas):
            tk = _tokens(linha)
            k = _kw(tk[0]) if tk else ""
            if k in ("OUTSRF", "WSRF") and len(tk) > 1 and _kw(tk[1]) == "GRID":
                saida.append("** [ROM] substituído: " + linha.lstrip())
                continue
            if k == "GRID" and not inseriu_saida:
                saida += bloco_saida
                inseriu_saida = True
            if k == "TRANSF" and len(tk) >= 3 and _sem_aspas(tk[1]) in mult_falha:
                nome_inc, valor = mult_falha[_sem_aspas(tk[1])]
                codigo, _ = _substituir_numeros(_codigo(linha), lambda _v: valor, maximo=1)
                saida.append(_trocar_codigo(linha, codigo))
                saida[-1] = saida[-1].rstrip("\n") + f"  ** [ROM] {nome_inc}\n"
                continue
            if k == "STOP" and datas_extra and not inseriu_stop:
                saida += self._linhas_datas(datas_extra)
                inseriu_stop = True
            saida += self._reescrever_includes([linha], pasta_destino, substituicoes)
            if k == "INCLUDE" and len(tk) > 1:
                cat = self.info_include(tk[1])["categoria"]
                if cat in mult_arrays:
                    nome_inc, valor = mult_arrays[cat]
                    saida += [f"** [ROM] {nome_inc}: multiplica {cat} em toda a malha\n",
                              "*MOD\n", f" 1:{self.ni} 1:{self.nj} 1:{self.nk} * {_formatar(valor)}\n"]

        if datas_extra and not inseriu_stop:
            saida += self._linhas_datas(datas_extra) + ["*STOP\n"]

        caminho_saida = os.path.join(pasta_destino, f"{id_sim}.dat")
        with open(caminho_saida, "w", encoding="latin-1") as f:
            f.writelines(saida)
        return caminho_saida

    def _datas_extensao(self, estender_ate, passo_anos):
        if not estender_ate:
            return []
        if self.data_inicial is None:
            raise ValueError("ESTENDER_HORIZONTE_ATE exige que o deck use DATE após *RUN.")
        limite = datetime.strptime(str(estender_ate), "%Y-%m-%d")
        datas, n = [], 1
        while True:
            d = somar_anos(self.data_final, n * passo_anos)
            if d > limite:
                break
            datas.append(d)
            n += 1
        if not datas or datas[-1] < limite:
            datas.append(limite)
        return datas

    @staticmethod
    def _linhas_datas(datas):
        linhas = ["** [ROM] Extensão do horizonte temporal (controles dos poços mantidos)\n"]
        for d in datas:
            dia = d.day + (d.hour * 3600 + d.minute * 60 + d.second) / 86400.0
            linhas.append(f"*DATE {d.year} {d.month} {_formatar(dia)}\n")
        return linhas


def _prop_para_outsrf(prop):
    m = re.fullmatch(r"([XYZW])_(.+)", prop, re.IGNORECASE)
    return f"{m.group(1).upper()} '{m.group(2)}'" if m else prop.upper()


def _escalonar_taxas(linhas, injetores, fator, controles):
    """
    Multiplica por `fator` as metas de taxa dos injetores:
      OPERATE MAX <ctrl> valor  (do poço definido no último WELL/INJECTOR)
      *TARGET <ctrl> 'poços' valores
      *ALTER 'poços' valores    (quando a restrição primária do poço está em `controles`)
    """
    saida, n_mudancas = [], 0
    poco_atual, primaria = None, {}
    bloco = None  # {"tipo", "ctrl", "linhas": [...], "nomes": [...]}

    def fechar(bloco):
        nonlocal n_mudancas
        nomes = bloco["nomes"]
        escalar = bool(nomes) and all(n in injetores for n in nomes)
        if bloco["tipo"] == "TARGET":
            escalar = escalar and bloco["ctrl"] in controles
        else:
            escalar = escalar and all(primaria.get(n) in controles for n in nomes)
        if not escalar:
            return bloco["linhas"]
        novas = []
        for i, linha in enumerate(bloco["linhas"]):
            codigo = _codigo(linha)
            if i == 0:  # não mexe em palavras-chave da primeira linha
                cab = re.match(r"\s*\*?(?:TARGET|ALTER)\s+(?:\*?[A-Za-z]+\s+)?", codigo, re.IGNORECASE)
                ini = cab.end() if cab else 0
                resto, n = _substituir_numeros(codigo[ini:], lambda v: v * fator)
                codigo = codigo[:ini] + resto
            else:
                codigo, n = _substituir_numeros(codigo, lambda v: v * fator)
            n_mudancas += n
            novas.append(_trocar_codigo(linha, codigo))
        return novas

    for linha in linhas:
        tk = _tokens(linha)
        if bloco is not None:
            if tk and not (_eh_nome(tk[0]) or _eh_numero(tk[0])):
                saida += fechar(bloco)
                bloco = None
            else:
                bloco["linhas"].append(linha)
                bloco["nomes"] += [_sem_aspas(t) for t in tk if _eh_nome(t)]
                continue
        if not tk:
            saida.append(linha)
            continue
        k = _kw(tk[0])
        if k in ("WELL", "INJECTOR", "PRODUCER"):
            nomes = [_sem_aspas(t) for t in tk[1:] if _eh_nome(t)]
            if nomes:
                poco_atual = nomes[0]
            saida.append(linha)
        elif k == "OPERATE" and len(tk) >= 4 and poco_atual in injetores:
            ctrl = _kw(tk[2])
            primaria.setdefault(poco_atual, ctrl)
            if ctrl in controles and _kw(tk[1]) == "MAX":
                codigo, n = _substituir_numeros(_codigo(linha), lambda v: v * fator, maximo=1)
                n_mudancas += n
                saida.append(_trocar_codigo(linha, codigo))
            else:
                saida.append(linha)
        elif k in ("TARGET", "ALTER"):
            ctrl = _kw(tk[1]) if k == "TARGET" and len(tk) > 1 else None
            bloco = {"tipo": k, "ctrl": ctrl, "linhas": [linha],
                     "nomes": [_sem_aspas(t) for t in tk[1:] if _eh_nome(t)]}
        else:
            saida.append(linha)
    if bloco is not None:
        saida += fechar(bloco)
    return saida, n_mudancas


# ==============================================================================
# RESULTADOS (.sr3 / HDF5)
# ==============================================================================

class LeitorSR3:
    """Leitor de um .sr3 do CMG. Abre o arquivo a cada leitura (seguro para DataLoader)."""

    def __init__(self, caminho, ni, nj, nk):
        if not os.path.isfile(caminho):
            raise FileNotFoundError(f"Arquivo .sr3 não encontrado: {caminho}")
        self.caminho = caminho
        self.ni, self.nj, self.nk = ni, nj, nk
        self.n_total = ni * nj * nk

        with h5py.File(caminho, "r") as f:
            self.componentes = ([c["Name"].decode("latin-1").strip() for c in f["General/ComponentTable"][:]]
                                if "General/ComponentTable" in f else [])
            mt = f["General/MasterTimeTable"][:]
            self.dias_master = {int(r["Index"]): float(r["Offset in days"]) for r in mt}
            self.data_master = {int(r["Index"]): float(r["Date"]) for r in mt}

            sp = f["SpatialProperties"]
            passos = sorted(int(k) for k in sp if k.isdigit())
            grid = None
            self.passos_por_prop = {}
            for p in passos:
                grupo = sp[f"{p:06d}"] if f"{p:06d}" in sp else sp[str(p)]
                for nome, obj in grupo.items():
                    if nome == "GRID" and isinstance(obj, h5py.Group):
                        grid = grid or obj.name
                    elif isinstance(obj, h5py.Dataset):
                        self.passos_por_prop.setdefault(nome.upper(), {})[p] = obj.name
            if grid is None:
                raise KeyError(f"'{os.path.basename(caminho)}' não tem SpatialProperties/<passo>/GRID.")
            self.caminho_grid = grid
            icstps = f[grid]["ICSTPS"][:]
        if icstps.size != self.n_total:
            raise ValueError(f"ICSTPS tem {icstps.size} blocos, mas a malha do deck tem {self.n_total}.")
        self.icstps = icstps.astype(np.int64)
        self.ativo = self.icstps > 0
        self.n_ativos = int(self.ativo.sum())

    def mascara_3d(self):
        return self.para_3d(self.ativo)

    def para_3d(self, valores):
        return np.ascontiguousarray(np.asarray(valores).reshape((self.ni, self.nj, self.nk), order="F"))

    def geometria(self):
        """dx, dy, dz (m) e profundidade (m) de cada bloco em 3D."""
        with h5py.File(self.caminho, "r") as f:
            g = f[self.caminho_grid]
            tam = g["BLOCKSIZE"][:].astype(np.float32).reshape(self.n_total, 3)
            prof = g["BLOCKDEPTH"][:].astype(np.float32)
        return {"dx": self.para_3d(tam[:, 0]), "dy": self.para_3d(tam[:, 1]),
                "dz": self.para_3d(tam[:, 2]), "profundidade": self.para_3d(prof)}

    def resolver_propriedade(self, nome):
        """Encontra o nome do dataset de uma propriedade (ex.: Y_CO2 -> Y(1) ou Y(CO2))."""
        nome_up = nome.upper()
        if nome_up in self.passos_por_prop:
            return nome_up
        m = re.fullmatch(r"([XYZW])_(.+)", nome_up)
        if m:
            letra, comp = m.groups()
            candidatos = [f"{letra}({comp})"]
            comps_up = [c.upper() for c in self.componentes]
            if comp in comps_up:
                candidatos.append(f"{letra}({comps_up.index(comp) + 1})")
            for c in candidatos:
                if c in self.passos_por_prop:
                    return c
        return None

    def passos_com(self, propriedades):
        """Passos de tempo (índices da MasterTimeTable) em que TODAS as propriedades existem."""
        conjuntos = []
        for p in propriedades:
            real = self.resolver_propriedade(p)
            if real is None:
                return []
            conjuntos.append(set(self.passos_por_prop[real]))
        return sorted(set.intersection(*conjuntos)) if conjuntos else []

    def ler_malha_ativos(self, propriedades, passo):
        """Array (n_props, n_ativos): só os blocos ativos, em ordem natural."""
        saida = np.empty((len(propriedades), self.n_ativos), dtype=np.float32)
        with h5py.File(self.caminho, "r") as f:
            for c, prop in enumerate(propriedades):
                ds = f[self.passos_por_prop[self.resolver_propriedade(prop)][passo]]
                valores = np.asarray(ds[:], dtype=np.float32).reshape(-1)
                if valores.size == self.n_ativos:
                    saida[c] = valores[self.icstps[self.ativo] - 1]
                elif valores.size == self.n_total:
                    saida[c] = valores[self.ativo]
                else:
                    raise ValueError(
                        f"'{prop}' no passo {passo} tem {valores.size} valores; esperado {self.n_ativos} "
                        f"(ativos) ou {self.n_total} (malha completa).")
        return saida

    def ler_malha(self, propriedades, passo):
        """Array (n_props, n_total) em ordem natural, zero nos blocos inativos."""
        saida = np.zeros((len(propriedades), self.n_total), dtype=np.float32)
        saida[:, self.ativo] = self.ler_malha_ativos(propriedades, passo)
        return saida

    def serie(self, grupo, origem, variavel):
        """(dias, valores) de uma série de TimeSeries; '(CO2)' vira o índice do componente."""
        m = re.fullmatch(r"(.+)\(([^)]+)\)", variavel)
        if m and not m.group(2).isdigit():
            comps = [c.upper() for c in self.componentes]
            if m.group(2).upper() not in comps:
                raise KeyError(f"Componente '{m.group(2)}' não existe. Componentes: {self.componentes}")
            variavel = f"{m.group(1)}({comps.index(m.group(2).upper()) + 1})"
        with h5py.File(self.caminho, "r") as f:
            base = f"TimeSeries/{grupo}"
            if base not in f:
                raise KeyError(f"Grupo '{base}' não existe no .sr3.")
            variaveis = [v.decode("latin-1").strip() for v in f[f"{base}/Variables"][:]]
            origens = [o.decode("latin-1").strip() for o in f[f"{base}/Origins"][:]]
            if variavel not in variaveis:
                raise KeyError(f"Variável '{variavel}' não existe em {base}.")
            if origem not in origens:
                raise KeyError(f"Origem '{origem}' não existe em {base}. Disponíveis: {origens[:20]}")
            valores = f[f"{base}/Data"][:, variaveis.index(variavel), origens.index(origem)]
            passos = f[f"{base}/Timesteps"][:]
        dias = np.array([self.dias_master[int(p)] for p in passos], dtype=np.float64)
        return dias, np.asarray(valores, dtype=np.float64)


def localizar_sr3(pasta_doe, id_sim):
    """Procura <id_sim>.sr3 na pasta do cenário ou em qualquer subpasta do DoE."""
    direto = os.path.join(pasta_doe, id_sim, f"{id_sim}.sr3")
    if os.path.isfile(direto):
        return direto
    alvo = f"{id_sim}.sr3".lower()
    for pasta, _, arquivos in os.walk(pasta_doe):
        for arq in arquivos:
            if arq.lower() == alvo:
                return os.path.join(pasta, arq)
    return None
