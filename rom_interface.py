"""
Lógica da interface gráfica do ROM (sem Streamlit, para poder ser testada isoladamente):

  Estudo                 -> pasta de trabalho com o config gerado pela interface e o estado
  ler_config/escrever_config
  sugerir_incertezas     -> candidatas a incerteza lidas do deck .dat (falhas, POR, PERM, taxas)
  tabela_para_incertezas -> valida a tabela editada e monta CONFIG_INCERTEZAS
  checar_arquivos        -> lista tudo que o usuário precisa fornecer em cada etapa
  Execucao               -> roda uma etapa (o mesmo script do terminal) em segundo plano com log
  geometria_* / campos_* -> dados por bloco para a reconstrução 3D do reservatório
"""

import glob
import json
import os
import pprint
import re
import runpy
import subprocess
import sys
import tempfile
from datetime import datetime

import numpy as np
import pandas as pd

PASTA_PROJETO = os.path.dirname(os.path.abspath(__file__))
PYTHON = sys.executable
CONFIG_PADRAO = os.path.join(PASTA_PROJETO, "config_estudo.py")

SCRIPTS = {
    "etapa1": ("etapa1_planejamento_doe.py", "[SUCESSO - ETAPA 1.3]"),
    "sinteticos": ("gerar_sr3_sinteticos.py", ".sr3 sintéticos prontos em"),
    "etapa2": ("etapa2_treinamento_rom.py", "[SUCESSO - ETAPA 2.6]"),
    "etapa3": ("etapa3_monte_carlo_risco.py", "[SUCESSO - ETAPA 3.6]"),
    "colab": ("preparar_colab.py", "Pacote para o Colab pronto em"),
}
# Uma etapa por vez na máquina, mesmo com várias abas/sessões da interface abertas
ARQUIVO_TRAVA = os.path.join(tempfile.gettempdir(), "rom_co2_execucao_ativa.json")
DISTRIBUICOES = ["uniform", "loguniform", "normal", "triangular", "discrete"]
TIPOS_APLICACAO = ["transf", "mult_array", "taxa_injecao"]
COLUNAS_INCERTEZA = ["Usar", "Nome", "Tipo", "Alvo", "Distribuicao", "low", "high", "mode", "mean", "std", "values"]


# ==============================================================================
# CONFIGURAÇÃO
# ==============================================================================

def ler_config(caminho):
    """Executa um config .py e devolve só as constantes (nomes em maiúsculas)."""
    return {k: v for k, v in runpy.run_path(caminho).items() if k.isupper()}


def escrever_config(caminho, valores):
    linhas = ["# Configuração gerada pela interface gráfica do ROM (interface_rom.py).",
              "# Pode ser editada à mão ou usada direto nas etapas:",
              f'#     $env:ROM_CONFIG = "{caminho}"', ""]
    for chave, valor in valores.items():
        linhas.append(f"{chave} = {pprint.pformat(valor, width=110, sort_dicts=False)}")
    os.makedirs(os.path.dirname(caminho), exist_ok=True)
    with open(caminho, "w", encoding="utf-8") as f:
        f.write("\n".join(linhas) + "\n")


class Estudo:
    """Uma pasta de trabalho: config da interface, estado, logs, DoE e resultados."""
    NOME_CONFIG = "config_estudo_gui.py"
    NOME_ESTADO = "estado_gui.json"
    NOME_CONFIG_SINTETICO = "config_sintetico_gui.py"

    def __init__(self, pasta):
        self.pasta = os.path.abspath(pasta)
        self.arquivo_config = os.path.join(self.pasta, self.NOME_CONFIG)
        self.arquivo_estado = os.path.join(self.pasta, self.NOME_ESTADO)
        os.makedirs(self.pasta, exist_ok=True)
        if os.path.isfile(self.arquivo_config):
            self.cfg = ler_config(self.arquivo_config)
        else:
            self.cfg = ler_config(CONFIG_PADRAO)
            self.cfg.update({
                "PASTA_DOE": self.pasta,
                "ARQUIVO_PLANO_DOE": os.path.join(self.pasta, "plano_simulacoes_lhs_doe.xlsx"),
                "ARQUIVO_ROM": os.path.join(self.pasta, "rom_calibrado.pt"),
                "PASTA_RESULTADOS": os.path.join(self.pasta, "resultados_monte_carlo"),
            })
            self.salvar()
        self.estado = {"fonte_sr3": "cmg", "logs": {}}
        if os.path.isfile(self.arquivo_estado):
            with open(self.arquivo_estado, encoding="utf-8") as f:
                self.estado.update(json.load(f))

    def salvar(self):
        escrever_config(self.arquivo_config, self.cfg)

    def salvar_estado(self):
        with open(self.arquivo_estado, "w", encoding="utf-8") as f:
            json.dump(self.estado, f, indent=2, ensure_ascii=False)

    @property
    def pasta_sintetica(self):
        return self.pasta.rstrip("\\/") + "_sintetico"

    @property
    def config_sintetico(self):
        return os.path.join(self.pasta_sintetica, "config_teste_sintetico.py")

    def config_ativo(self):
        """
        Config usado nas etapas 2 e 3: o do estudo ou, com .sr3 sintéticos, um config da interface que
        herda o do estudo e só troca as pastas. Não se usa o config_teste_sintetico.py do gerador:
        ele herda o config com que os sintéticos foram gerados (às vezes o config_estudo.py do
        projeto), e o que se muda na interface (épocas, realizações...) seria ignorado.
        """
        plano = os.path.join(self.pasta_sintetica, "plano_simulacoes_lhs_doe.xlsx")
        if self.estado.get("fonte_sr3") != "sintetico" or not os.path.isfile(plano):
            return self.arquivo_config
        caminho = os.path.join(self.pasta, self.NOME_CONFIG_SINTETICO)
        texto = ("# Gerado pela interface: o config do estudo com as pastas dos .sr3 sintéticos.\n"
                 "import os\nimport runpy\n\n"
                 f"globals().update({{k: v for k, v in runpy.run_path(r\"{self.arquivo_config}\").items() "
                 "if k.isupper()})\n"
                 f"PASTA_DOE = r\"{self.pasta_sintetica}\"\n"
                 "ARQUIVO_PLANO_DOE = os.path.join(PASTA_DOE, \"plano_simulacoes_lhs_doe.xlsx\")\n"
                 "ARQUIVO_ROM = os.path.join(PASTA_DOE, \"rom_sintetico.pt\")\n"
                 "PASTA_RESULTADOS = os.path.join(PASTA_DOE, \"resultados_monte_carlo\")\n")
        atual = None
        if os.path.isfile(caminho):
            with open(caminho, encoding="utf-8") as f:
                atual = f.read()
        if atual != texto:
            with open(caminho, "w", encoding="utf-8") as f:
                f.write(texto)
        return caminho

    def cfg_ativo(self):
        return ler_config(self.config_ativo())


# ==============================================================================
# INCERTEZAS A PARTIR DO DECK
# ==============================================================================

def _alvo_de(aplicar):
    tipo = aplicar.get("tipo")
    if tipo == "transf":
        return aplicar.get("falha", "")
    if tipo == "mult_array":
        return ", ".join(aplicar.get("arrays", []))
    if tipo == "taxa_injecao":
        return ", ".join(aplicar.get("controles", []))
    return ""


def _linha(usar, nome, tipo, alvo, spec):
    return {"Usar": usar, "Nome": nome, "Tipo": tipo, "Alvo": alvo, "Distribuicao": spec.get("dist", "uniform"),
            "low": spec.get("low"), "high": spec.get("high"), "mode": spec.get("mode"), "mean": spec.get("mean"),
            "std": spec.get("std"), "values": ", ".join(str(v) for v in spec.get("values", [])) or None}


def sugerir_incertezas(deck, config_incertezas):
    """
    Candidatas a incerteza encontradas no deck. As que já estão no config entram marcadas
    e com os valores do config; as demais entram desmarcadas com faixas sugeridas.
    """
    existentes = {}
    for nome, spec in (config_incertezas or {}).items():
        ap = spec.get("aplicar", {})
        existentes[(ap.get("tipo"), _alvo_de(ap).replace(" ", "").upper())] = (nome, spec)
    linhas, usados = [], set()

    def adicionar(nome, tipo, alvo, spec_padrao):
        chave = (tipo, alvo.replace(" ", "").upper())
        if chave in existentes:
            nome_cfg, spec = existentes[chave]
            linhas.append(_linha(True, nome_cfg, tipo, alvo, spec))
            usados.add(chave)
        else:
            linhas.append(_linha(False, nome, tipo, alvo, spec_padrao))

    for falha, info in deck.falhas.items():
        v = max(float(info["multiplicador"]), 1e-12)
        high = min(v * 100.0, 1.0) if v <= 1.0 else v * 10.0
        low = max(min(v / 100.0, high / 100.0), 1e-12)
        adicionar(f"TRANSF_{falha.replace(' ', '_')}", "transf", falha,
                  {"dist": "loguniform", "low": float(f"{low:.3g}"), "high": float(f"{high:.3g}")})
    if deck.include_da_categoria("POR"):
        adicionar("Mult_Porosidade", "mult_array", "POR",
                  {"dist": "normal", "mean": 1.0, "std": 0.08, "low": 0.8, "high": 1.2})
    perms = [a for a in ("PERMI", "PERMJ", "PERMK") if deck.include_da_categoria(a)]
    if perms:
        adicionar("Mult_Permeabilidade", "mult_array", ", ".join(perms),
                  {"dist": "loguniform", "low": 0.5, "high": 2.5})
    if deck.injetores:
        adicionar("Mult_Taxa_Injecao_CO2", "taxa_injecao", "STG",
                  {"dist": "triangular", "low": 0.7, "mode": 1.0, "high": 1.3})
    for chave, (nome, spec) in existentes.items():
        if chave not in usados:
            linhas.append(_linha(True, nome, chave[0], _alvo_de(spec.get("aplicar", {})), spec))
    return pd.DataFrame(linhas, columns=COLUNAS_INCERTEZA)


def _num(valor):
    if valor is None or (isinstance(valor, float) and np.isnan(valor)) or valor == "":
        return None
    return float(valor)


def tabela_para_incertezas(df):
    """Valida a tabela editada e devolve (CONFIG_INCERTEZAS, lista de erros)."""
    config, erros = {}, []
    for _, r in df.iterrows():
        if not bool(r.get("Usar")):
            continue
        nome = str(r.get("Nome") or "").strip()
        if not nome or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", nome):
            erros.append(f"Nome inválido: '{nome}' (use letras, números e _).")
            continue
        if nome in config:
            erros.append(f"Nome repetido: '{nome}'.")
            continue
        dist, tipo, alvo = r.get("Distribuicao"), r.get("Tipo"), str(r.get("Alvo") or "").strip()
        low, high, mode, mean, std = (_num(r.get(c)) for c in ("low", "high", "mode", "mean", "std"))
        spec = {"dist": dist}
        if dist in ("uniform", "loguniform"):
            if low is None or high is None or low >= high:
                erros.append(f"'{nome}': {dist} exige low < high.")
                continue
            if dist == "loguniform" and low <= 0:
                erros.append(f"'{nome}': loguniform exige low > 0.")
                continue
            spec.update(low=low, high=high)
        elif dist == "normal":
            if mean is None or std is None or std <= 0:
                erros.append(f"'{nome}': normal exige mean e std > 0.")
                continue
            spec.update(mean=mean, std=std)
            if low is not None:
                spec["low"] = low
            if high is not None:
                spec["high"] = high
        elif dist == "triangular":
            if None in (low, mode, high) or not low <= mode <= high or low == high:
                erros.append(f"'{nome}': triangular exige low <= mode <= high.")
                continue
            spec.update(low=low, mode=mode, high=high)
        elif dist == "discrete":
            try:
                valores = [float(v) for v in str(r.get("values") or "").replace(";", ",").split(",") if v.strip()]
            except ValueError:
                valores = []
            if len(valores) < 2:
                erros.append(f"'{nome}': discrete exige ao menos 2 valores em 'values' (ex.: 1, 2, 5).")
                continue
            spec["values"] = valores
        else:
            erros.append(f"'{nome}': distribuição desconhecida '{dist}'.")
            continue
        if tipo == "transf":
            spec["aplicar"] = {"tipo": "transf", "falha": alvo}
        elif tipo == "mult_array":
            spec["aplicar"] = {"tipo": "mult_array", "arrays": [a.strip().upper() for a in alvo.split(",") if a.strip()]}
        elif tipo == "taxa_injecao":
            spec["aplicar"] = {"tipo": "taxa_injecao",
                               "controles": [a.strip().upper() for a in alvo.split(",") if a.strip()] or ["STG"]}
        else:
            erros.append(f"'{nome}': tipo desconhecido '{tipo}'.")
            continue
        config[nome] = spec
    if not config and not erros:
        erros.append("Marque ao menos uma incerteza na coluna 'Usar'.")
    return config, erros


# ==============================================================================
# ARQUIVOS NECESSÁRIOS
# ==============================================================================

def ids_do_plano(cfg):
    try:
        plano = pd.read_excel(cfg["ARQUIVO_PLANO_DOE"], sheet_name="Cenarios_LHS_CMG")
        return plano
    except Exception:
        return None


def status_sr3(cfg):
    """DataFrame com o .sr3 esperado de cada cenário do plano e se ele existe."""
    plano = ids_do_plano(cfg)
    if plano is None:
        return None
    # Uma varredura só da pasta (a mesma regra de localizar_sr3: primeiro <ID>/<ID>.sr3, depois qualquer subpasta)
    achados = {}
    if os.path.isdir(cfg["PASTA_DOE"]):
        for raiz, _, arquivos in os.walk(cfg["PASTA_DOE"]):
            for arq in arquivos:
                if arq.lower().endswith(".sr3"):
                    achados.setdefault(arq[:-4].upper(), os.path.join(raiz, arq))
    linhas = []
    for _, r in plano.iterrows():
        sid = r["ID_Simulacao"]
        direto = os.path.join(cfg["PASTA_DOE"], sid, f"{sid}.sr3")
        caminho = direto if os.path.isfile(direto) else achados.get(str(sid).upper())
        linhas.append({"ID_Simulacao": r["ID_Simulacao"], "Conjunto": r["Conjunto_DoE"],
                       "Encontrado": caminho is not None,
                       "Arquivo": caminho or os.path.join(cfg["PASTA_DOE"], r["ID_Simulacao"], f"{r['ID_Simulacao']}.sr3")})
    return pd.DataFrame(linhas)


def checar_arquivos(cfg, cfg_ativo, deck=None, erro_deck=None):
    """Lista do que o usuário precisa fornecer, por etapa: (Etapa, Arquivo, Situação, Detalhe)."""
    itens = []

    def item(etapa, nome, situacao, detalhe=""):
        itens.append({"Etapa": etapa, "Arquivo": nome, "Situação": situacao, "Detalhe": detalhe})

    dat = cfg.get("DECK_BASE", "")
    if os.path.isfile(dat) and dat.lower().endswith(".dat"):
        item("1 · DoE", os.path.basename(dat), "✅ ok", "Deck de entrada do CMG")
    else:
        item("1 · DoE", dat or "(não definido)", "❌ falta", "Informe o deck de ENTRADA .dat (o .out não serve)")
    if erro_deck:
        item("1 · DoE", "Leitura do deck", "❌ erro", erro_deck)
    if deck is not None:
        for inc in deck.includes:
            if inc["caminho"]:
                item("1 · DoE", inc["nome"], "✅ ok", f"*INCLUDE ({inc['categoria']})")
            else:
                item("1 · DoE", inc["nome"], "❌ falta",
                     "*INCLUDE do deck: coloque na pasta do .dat (ou subpasta). O CMG também precisa dele.")
        for cat in ("POR", "PERMI"):
            if deck.include_da_categoria(cat) is None:
                item("2 · Treino", f"Array {cat}", "❌ falta", f"O ROM lê {cat} de um *INCLUDE do deck")

    plano = cfg_ativo.get("ARQUIVO_PLANO_DOE", "")
    if os.path.isfile(plano):
        item("2 · Treino", os.path.basename(plano), "✅ ok", "Plano do DoE (gerado na etapa 1)")
    else:
        item("2 · Treino", "plano_simulacoes_lhs_doe.xlsx", "⏳ gerar", "Gerado ao executar a etapa 1")
    st_sr3 = status_sr3(cfg_ativo)
    if st_sr3 is not None and len(st_sr3):
        n_ok, n = int(st_sr3["Encontrado"].sum()), len(st_sr3)
        faltam = st_sr3.loc[~st_sr3["Encontrado"], "ID_Simulacao"].tolist()
        situacao = "✅ ok" if n_ok == n else ("⚠️ parcial" if n_ok else "❌ falta")
        item("2 · Treino", f".sr3 dos cenários ({n_ok}/{n})", situacao,
             "Rode cada SIM_XXXX.dat no CMG ou gere .sr3 sintéticos" +
             (f". Faltam: {', '.join(faltam[:8])}{'...' if len(faltam) > 8 else ''}" if faltam else ""))
    rom = cfg_ativo.get("ARQUIVO_ROM", "")
    item("3 · Monte Carlo", os.path.basename(rom) or "ROM .pt",
         "✅ ok" if os.path.isfile(rom) else "⏳ gerar", "Modelo treinado (gerado na etapa 2)")
    res = os.path.join(cfg_ativo.get("PASTA_RESULTADOS", ""), "resultados_risco_rom.xlsx")
    item("3 · Monte Carlo", "resultados_risco_rom.xlsx",
         "✅ ok" if os.path.isfile(res) else "⏳ gerar", "Resultados de risco (gerados na etapa 3)")
    return pd.DataFrame(itens)


def sr3_candidatos_molde(pasta):
    """.sr3 existentes na pasta do deck (servem de molde de geometria para os sintéticos)."""
    return sorted(glob.glob(os.path.join(pasta, "*.sr3"))) if pasta and os.path.isdir(pasta) else []


# ==============================================================================
# EXECUÇÃO DAS ETAPAS EM SEGUNDO PLANO
# ==============================================================================

class Execucao:
    """Roda um script do pipeline com ROM_CONFIG apontando para o config do estudo."""

    def __init__(self, chave, config, pasta_logs, argumentos=()):
        script, self.marcador_fim = SCRIPTS[chave]
        self.chave = chave
        os.makedirs(pasta_logs, exist_ok=True)
        self.log = os.path.join(pasta_logs, f"{chave}_{datetime.now():%Y%m%d_%H%M%S}.log")
        env = dict(os.environ, ROM_CONFIG=config, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
        flags = 0
        if os.name == "nt":
            flags = subprocess.CREATE_NEW_PROCESS_GROUP | getattr(subprocess, "CREATE_NO_WINDOW", 0)
        self._arquivo = open(self.log, "w", encoding="utf-8")
        self.processo = subprocess.Popen([PYTHON, os.path.join(PASTA_PROJETO, script), *argumentos],
                                         cwd=PASTA_PROJETO, env=env, stdout=self._arquivo,
                                         stderr=subprocess.STDOUT, creationflags=flags)
        self.inicio = datetime.now()
        try:
            with open(ARQUIVO_TRAVA, "w", encoding="utf-8") as f:
                json.dump({"chave": chave, "pid": self.processo.pid, "log": self.log,
                           "inicio": self.inicio.isoformat()}, f)
        except OSError:
            pass

    def ativa(self):
        return self.processo.poll() is None

    def parar(self):
        if self.ativa():
            encerrar_processo(self.processo.pid)


class ExecucaoExterna:
    """Etapa iniciada por outra aba ou sessão da interface (lida do arquivo de trava)."""

    def __init__(self, registro):
        self.chave, self.pid, self.log = registro["chave"], int(registro["pid"]), registro["log"]
        self.inicio = datetime.fromisoformat(registro["inicio"])

    def ativa(self):
        return processo_vivo(self.pid)

    def parar(self):
        encerrar_processo(self.pid)


def processo_vivo(pid):
    """True se o processo existe, ainda roda e é um Python (evita PID reaproveitado pelo Windows)."""
    if not pid:
        return False
    if os.name != "nt":
        try:
            os.kill(int(pid), 0)
            return True
        except OSError:
            return False
    import ctypes
    k32 = ctypes.windll.kernel32
    h = k32.OpenProcess(0x1000, False, int(pid))  # PROCESS_QUERY_LIMITED_INFORMATION
    if not h:
        return False
    try:
        codigo = ctypes.c_ulong()
        if not k32.GetExitCodeProcess(h, ctypes.byref(codigo)) or codigo.value != 259:  # STILL_ACTIVE
            return False
        nome = ctypes.create_unicode_buffer(1024)
        tamanho = ctypes.c_ulong(1024)
        if k32.QueryFullProcessImageNameW(h, 0, nome, ctypes.byref(tamanho)):
            return "python" in os.path.basename(nome.value).lower()
        return True
    finally:
        k32.CloseHandle(h)


def encerrar_processo(pid):
    """Encerra o processo e os filhos: no Windows, o python.exe do venv é um lançador que abre outro."""
    if os.name == "nt":
        subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], capture_output=True,
                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    else:
        try:
            os.kill(int(pid), 15)
        except OSError:
            pass


def execucao_registrada():
    """A etapa em execução nesta máquina (de qualquer aba da interface), ou None."""
    try:
        with open(ARQUIVO_TRAVA, encoding="utf-8") as f:
            registro = json.load(f)
        if processo_vivo(registro.get("pid")):
            return ExecucaoExterna(registro)
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return None


def ler_log(caminho, max_linhas=400):
    if not caminho or not os.path.isfile(caminho):
        return ""
    with open(caminho, encoding="utf-8", errors="replace") as f:
        linhas = f.readlines()
    return "".join(linhas[-max_linhas:])


def sem_linhas_de_progresso(texto):
    """O log sem as linhas '[PROGRESSO]' (elas viram a barra, não precisam aparecer no texto)."""
    return "".join(l for l in texto.splitlines(keepends=True) if not l.startswith("[PROGRESSO]"))


def tempo_restante(fracao, decorrido_s):
    """Estimativa do tempo que falta, pela taxa média até agora; None no começo (estimativa instável)."""
    if fracao < 0.02 or decorrido_s < 20 or fracao >= 1.0:
        return None
    return decorrido_s * (1.0 - fracao) / fracao


def info_autosave_treino(cfg):
    """(época salva, total, data) do salvamento automático do treino, ou None."""
    caminho = os.path.splitext(cfg.get("ARQUIVO_ROM", ""))[0] + "_autosave.pt"
    if not os.path.isfile(caminho):
        return None
    try:
        import torch
        salvo = torch.load(caminho, map_location="cpu", weights_only=False)
        return {"caminho": caminho, "epoca": int(salvo["epoca"]), "salvo_em": salvo["salvo_em"],
                "arquitetura": salvo["assinatura"]["arquitetura"]}
    except Exception:
        return None


def info_autosave_mc(cfg):
    """Seções já salvas do Monte Carlo interrompido, ou None."""
    caminho = os.path.join(cfg.get("PASTA_RESULTADOS", ""), "autosave_etapa3.pkl")
    if not os.path.isfile(caminho):
        return None
    try:
        import pickle
        with open(caminho, "rb") as f:
            salvo = pickle.load(f)
        return {"caminho": caminho, "secoes": sorted(salvo["secoes"]), "salvo_em": salvo["salvo_em"]}
    except Exception:
        return None


def situacao_log(texto, chave, ativa):
    """'executando' | 'concluida' | 'erro' | 'interrompida'."""
    if ativa:
        return "executando"
    if "ERRO CRÍTICO" in texto or "Traceback (most recent call last)" in texto:
        return "erro"
    if SCRIPTS[chave][1] in texto:
        return "concluida"
    return "interrompida"


def progresso_log(texto, chave):
    """Fração concluída (0 a 1) e um rótulo: a última linha '[PROGRESSO] x% | texto' dos scripts."""
    linhas = re.findall(r"\[PROGRESSO\] ([\d.]+)% \| ([^\n]*)", texto)
    if linhas:
        pct, rotulo = linhas[-1]
        return float(pct) / 100.0, rotulo.strip()
    if chave == "etapa2":
        epocas = re.findall(r"Época (\d+)/(\d+)", texto)
        if epocas:
            a, b = map(int, epocas[-1])
            return a / b, f"Época {a} de {b}"
        return 0.02, "Preparando dados"
    if chave == "etapa3":
        n = len(set(re.findall(r"\[SUCESSO - ETAPA 3\.(\d)\]", texto)))
        return n / 7, f"{n} de 7 seções"
    if chave == "colab":
        feitos = re.findall(r"\((\d+)/(\d+),", texto)
        if feitos:
            a, b = map(int, feitos[-1])
            return 0.05 + 0.95 * a / b, f"{a} de {b} .sr3 no pacote"
        return 0.03, "Lendo o estudo"
    if chave == "etapa1":
        sims = re.findall(r"-> (SIM_\d+)", texto)
        return (0.5 + 0.5 * min(len(sims) / 100, 1)) if sims else 0.1, f"{len(sims)} decks gerados"
    sims = re.findall(r"-> (SIM_\d+) \(", texto)
    return min(len(sims) / 100, 0.99) if sims else 0.05, f"{len(sims)} .sr3 gerados"


# ==============================================================================
# DADOS PARA A RECONSTRUÇÃO 3D
# ==============================================================================

def centros_das_celulas(dx, dy, profundidade):
    """Coordenadas aproximadas do centro de cada bloco (m) a partir de dx, dy e da profundidade."""
    xc = np.cumsum(dx, axis=0) - dx / 2
    yc = np.cumsum(dy, axis=1) - dy / 2
    return {"x": xc.astype(np.float32), "y": yc.astype(np.float32), "z": np.asarray(profundidade, np.float32)}


def geometria_de_sr3(caminho, ni, nj, nk):
    from rom_cmg_io import LeitorSR3
    leitor = LeitorSR3(caminho, ni, nj, nk)
    g = leitor.geometria()
    geo = centros_das_celulas(g["dx"], g["dy"], g["profundidade"])
    geo["ativo"] = leitor.mascara_3d()
    geo["fonte"] = f"geometria de {os.path.basename(caminho)}"
    return geo


def geometria_do_pacote(pacote):
    ni, nj, nk = pacote["dimensoes"]
    ativo = pacote["mascara_ativa"].numpy()
    if "geometria" in pacote:
        g = {k: v.numpy() for k, v in pacote["geometria"].items()}
        geo = centros_das_celulas(g["dx"], g["dy"], g["profundidade"])
        geo["fonte"] = "geometria salva no ROM (.pt)"
    else:
        geo = geometria_uniforme(ni, nj, nk)
    geo["ativo"] = ativo
    return geo


def geometria_uniforme(ni, nj, nk, ativo=None):
    i, j, k = np.meshgrid(np.arange(ni), np.arange(nj), np.arange(nk), indexing="ij")
    return {"x": (i * 100.0 + 50).astype(np.float32), "y": (j * 100.0 + 50).astype(np.float32),
            "z": (k * 5.0 + 2.5).astype(np.float32),
            "ativo": np.ones((ni, nj, nk), bool) if ativo is None else ativo,
            "fonte": "malha regular aproximada (sem .sr3 de referência)"}


def campos_estaticos(deck, arrays):
    """Propriedades estáticas por bloco: POR, PERM, log10 PERM, TRANSF das falhas e poços."""
    campos = {"POR": arrays["POR"], "PERMI (mD)": arrays["PERMI"], "PERMJ (mD)": arrays["PERMJ"],
              "PERMK (mD)": arrays["PERMK"],
              "log10 PERMI": np.log10(np.clip(arrays["PERMI"], 1e-6, None))}
    falha = np.full(arrays["POR"].shape, np.nan, dtype=np.float32)
    for info in arrays["falhas"].values():
        c = info["celulas"]
        if len(c):
            falha[c[:, 0], c[:, 1], c[:, 2]] = np.log10(max(info["multiplicador"], 1e-12))
    campos["log10 TRANSF (falhas)"] = falha
    pocos = np.full(arrays["POR"].shape, np.nan, dtype=np.float32)
    for n, (poco, celulas) in enumerate(sorted(deck.perforacoes.items())):
        for i, j, k in celulas:
            if 0 <= i < deck.ni and 0 <= j < deck.nj and 0 <= k < deck.nk:
                pocos[i, j, k] = 1.0 if poco in deck.injetores else 0.0
    campos["Poços (1 = injetor, 0 = outro)"] = pocos
    return campos


def ler_campos_sr3(caminho, ni, nj, nk, propriedades, passo):
    from rom_cmg_io import LeitorSR3
    from rom_modelo import natural_para_3d
    leitor = LeitorSR3(caminho, ni, nj, nk)
    dados = natural_para_3d(leitor.ler_malha(propriedades, passo), ni, nj, nk)
    return {p: dados[c] for c, p in enumerate(propriedades)}


def resumo_sr3(caminho, ni, nj, nk):
    """Propriedades de malha, passos (dias, data) e séries disponíveis num .sr3."""
    import h5py
    from rom_cmg_io import LeitorSR3, data_cmg_para_datetime
    leitor = LeitorSR3(caminho, ni, nj, nk)
    props = {p: sorted(passos) for p, passos in leitor.passos_por_prop.items()}
    series = {}
    with h5py.File(caminho, "r") as f:
        for grupo in f.get("TimeSeries", {}):
            base = f"TimeSeries/{grupo}"
            if "Variables" in f[base] and "Origins" in f[base]:
                series[grupo] = ([v.decode("latin-1").strip() for v in f[f"{base}/Variables"][:]],
                                 [o.decode("latin-1").strip() for o in f[f"{base}/Origins"][:]])
    datas = {p: data_cmg_para_datetime(v) for p, v in leitor.data_master.items()}
    return leitor, props, series, datas
