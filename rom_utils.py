"""
Funções auxiliares compartilhadas pelas três etapas do ROM:
diagnóstico por etapa (com captura de exceções) e carregamento da configuração do estudo.
"""

import importlib.util
import os
import sys
import traceback


# ==============================================================================
# FUNÇÕES AUXILIARES DE DIAGNÓSTICO E CAPTURA DE EXCEÇÕES POR ETAPA
# ==============================================================================

def iniciar_etapa(nome_etapa, descricao=""):
    print("\n" + "#" * 80, flush=True)
    print(f" >>> [INICIANDO {nome_etapa}] {descricao}", flush=True)
    print("#" * 80, flush=True)


def concluir_etapa(nome_etapa, detalhe=""):
    print(f" [SUCESSO - {nome_etapa}] Etapa concluída! {detalhe}", flush=True)


def tratar_erro_etapa(nome_etapa, erro, dica_resolucao=""):
    print("\n" + "!" * 80, flush=True)
    print(
        f" [ERRO CRÍTICO NA {nome_etapa}] O algoritmo não conseguiu avançar nesta seção!", flush=True)
    print("-" * 80, flush=True)
    print(f" -> Tipo da Exceção : {type(erro).__name__}", flush=True)
    print(f" -> Mensagem de Erro: {erro}", flush=True)
    if dica_resolucao:
        print(f" -> Como Resolver   : {dica_resolucao}", flush=True)
    print("-" * 80, flush=True)
    print(" -> Rastreamento Técnico Detalhado (Traceback):", flush=True)
    traceback.print_exc(file=sys.stdout)
    print("!" * 80 + "\n", flush=True)
    sys.exit(1)


def aviso(mensagem):
    print(f"    [AVISO] {mensagem}", flush=True)


# ==============================================================================
# CONFIGURAÇÃO DO ESTUDO
# ==============================================================================

def carregar_config():
    """
    Carrega o arquivo de configuração do estudo.
    Por padrão usa `config_estudo.py` (mesma pasta). Para rodar outro estudo sem editar
    o padrão, aponte a variável de ambiente ROM_CONFIG para outro arquivo .py.
    """
    caminho = os.environ.get("ROM_CONFIG")
    if not caminho:
        caminho = os.path.join(os.path.dirname(os.path.abspath(__file__)), "config_estudo.py")
    if not os.path.isfile(caminho):
        raise FileNotFoundError(f"Arquivo de configuração não encontrado: {caminho}")
    spec = importlib.util.spec_from_file_location("config_estudo_ativo", caminho)
    modulo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(modulo)
    print(f" -> Configuração do estudo carregada de: {caminho}", flush=True)
    return modulo


def configurar_console():
    """Evita erros de acentuação no console do Windows."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
