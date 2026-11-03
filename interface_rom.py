"""
INTERFACE GRÁFICA DO ROM (Streamlit)

Abrir:  duplo clique em iniciar_interface.bat
   ou:  .venv\\Scripts\\python.exe -m streamlit run interface_rom.py

Cada etapa roda o MESMO script do terminal (etapa1/2/3, gerar_sr3_sinteticos) em segundo plano,
com o config gerado pela interface (config_estudo_gui.py na pasta do estudo).

Campos: cada widget ligado ao config tem uma chave de sessão "cfg::<NOME>" e salva no config assim
que muda (on_change). Os blocos de parâmetros são fragmentos: mexer neles não redesenha os gráficos.
"""

import os
import re
from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd
import streamlit as st

import manual_rom
import rom_graficos as gr
import rom_interface as ri
from rom_ajuda import AJUDA, TERMOS_LOG, dica

st.set_page_config(page_title="ROM CO2 · CMG GEM", page_icon="🛢️", layout="wide")

PROPRIEDADES_CONHECIDAS = ["PRES", "SG", "SO", "SW", "DENG", "DENO", "DENW", "KRG", "KRO", "KRW",
                           "VISG", "VISO", "VISW", "Y_CO2", "X_CO2", "W_CO2", "POROS", "PH", "DPORMNR"]
# Roda do mouse rola a página, não dá zoom no gráfico (no 3D o zoom tomava a tela e travava a rolagem)
CONFIG_PLOTLY = {"scrollZoom": False, "displaylogo": False}


def grafico(fig, onde=None, **kw):
    (onde or st).plotly_chart(fig, width="stretch", config=CONFIG_PLOTLY, **kw)


# ==============================================================================
# CACHES
# ==============================================================================

def _mtime(caminho):
    return os.path.getmtime(caminho) if caminho and os.path.exists(caminho) else 0.0


@st.cache_resource(show_spinner="Lendo o deck .dat e os *INCLUDE...")
def carregar_deck(caminho, _mtime):
    from rom_cmg_io import CMGDeck
    return CMGDeck(caminho, verbose=False)


@st.cache_resource(show_spinner="Lendo POR, PERM e falhas do deck (só na primeira vez)...")
def carregar_arrays(caminho, _mtime):
    return carregar_deck(caminho, _mtime).carregar_arrays_estaticos()


@st.cache_resource(show_spinner="Carregando o ROM treinado...", max_entries=4)
def carregar_pacote(caminho, _mtime):
    from rom_modelo import carregar_rom
    return carregar_rom(caminho)


@st.cache_data(show_spinner=False, max_entries=32)
def ler_excel(caminho, aba, _mtime):
    return pd.read_excel(caminho, sheet_name=aba)


@st.cache_resource(show_spinner="Montando a geometria da malha...", max_entries=8)
def geometria_sr3(caminho, ni, nj, nk, _mtime):
    return ri.geometria_de_sr3(caminho, ni, nj, nk)


@st.cache_resource(show_spinner=False, max_entries=16)
def resumo_sr3(caminho, ni, nj, nk, _mtime):
    return ri.resumo_sr3(caminho, ni, nj, nk)


@st.cache_data(show_spinner="Lendo mapas do .sr3...", max_entries=16)
def campos_sr3(caminho, ni, nj, nk, propriedades, passo, _mtime):
    return ri.ler_campos_sr3(caminho, ni, nj, nk, list(propriedades), passo)


@st.cache_data(show_spinner=False, ttl=5, max_entries=8)
def status_sr3(cfg_items):
    """Situação dos .sr3 (cache curto: a varredura da pasta rodava a cada clique)."""
    return ri.status_sr3(dict(cfg_items))


def situacao_sr3(cfg):
    chaves = ("PASTA_DOE", "ARQUIVO_PLANO_DOE")
    plano = cfg.get("ARQUIVO_PLANO_DOE", "")
    return status_sr3(tuple((k, cfg.get(k)) for k in chaves) + (("_mtime", _mtime(plano)),))


@st.cache_data(show_spinner=False, max_entries=4)
def autosave_treino(caminho_rom, _mtime):
    return ri.info_autosave_treino({"ARQUIVO_ROM": caminho_rom})


@st.cache_data(show_spinner=False, max_entries=4)
def autosave_mc(pasta, _mtime):
    return ri.info_autosave_mc({"PASTA_RESULTADOS": pasta})


@st.cache_resource(show_spinner=False)
def info_gpu():
    import torch
    return torch.cuda.get_device_name(0) if torch.cuda.is_available() else None


# ==============================================================================
# ESTUDO E CAMPOS LIGADOS AO CONFIG
# ==============================================================================

def estudo():
    return st.session_state["estudo"]


def deck_atual():
    """(deck, erro) do DECK_BASE do estudo."""
    caminho = estudo().cfg.get("DECK_BASE", "")
    if not caminho or not os.path.isfile(caminho):
        return None, "Arquivo .dat não encontrado."
    try:
        return carregar_deck(caminho, _mtime(caminho)), None
    except Exception as e:
        return None, f"{type(e).__name__}: {e}"


def salvar_se_mudou(novos):
    est = estudo()
    mudou = {k: v for k, v in novos.items() if est.cfg.get(k) != v}
    if mudou:
        est.cfg.update(mudou)
        est.salvar()
        st.toast("Salvo: " + ", ".join(mudou), icon="💾")


def _ajuda(chave, texto=None):
    return texto if texto is not None else (dica(chave) if chave in AJUDA else None)


def _ao_mudar(nome, para_config):
    valor = st.session_state[f"cfg::{nome}"]
    salvar_se_mudou({nome: para_config(valor) if para_config else valor})


def campo(widget, rotulo, nome, padrao, onde=None, para_widget=None, para_config=None, ajuda=None, **kw):
    """
    Widget ligado a uma chave do config: começa com o valor salvo e grava no config assim que muda.
    A chave de sessão é fixa (cfg::NOME); o valor não é passado de novo a cada execução, então o
    widget nunca 'volta' ao padrão nem perde o que foi digitado.
    """
    chave = f"cfg::{nome}"
    if chave not in st.session_state:
        cfg = estudo().cfg
        valor = cfg[nome] if nome in cfg else padrao
        st.session_state[chave] = para_widget(valor) if para_widget else valor
    return getattr(onde or st, widget)(rotulo, key=chave, on_change=_ao_mudar, args=(nome, para_config),
                                       help=_ajuda(nome, ajuda), **kw)


def campo_opcional(nome, rotulo_toggle, widget, rotulo_valor, padrao, onde_toggle=None, onde_valor=None,
                   para_widget=lambda v: v, para_config=lambda v: v, vazio_quando_ligado=False, ajuda=None, **kw):
    """Campo que pode ficar vazio (None no config): um toggle e, se for o caso, o valor."""
    kt, kv = f"cfg::{nome}::toggle", f"cfg::{nome}::valor"
    atual = estudo().cfg.get(nome)
    if kt not in st.session_state:
        st.session_state[kt] = (atual is None) if vazio_quando_ligado else (atual is not None)
    if kv not in st.session_state:
        st.session_state[kv] = para_widget(atual) if atual is not None else padrao

    def salvar():
        tem_valor = st.session_state[kt] != vazio_quando_ligado
        salvar_se_mudou({nome: para_config(st.session_state.get(kv, padrao)) if tem_valor else None})

    (onde_toggle or st).toggle(rotulo_toggle, key=kt, on_change=salvar, help=_ajuda(nome, ajuda))
    if st.session_state[kt] != vazio_quando_ligado:
        getattr(onde_valor or st, widget)(rotulo_valor, key=kv, on_change=salvar, help=_ajuda(nome, ajuda), **kw)


def campo_de_dict(widget, rotulo, nome, subchave, padrao, onde=None, ajuda=None, para_widget=None, **kw):
    """Widget ligado a uma entrada de um dict do config (PESOS_PERDA, CRITERIO_IPCC)."""
    chave = f"cfg::{nome}::{subchave}"
    if chave not in st.session_state:
        valor = dict(estudo().cfg.get(nome, {})).get(subchave, padrao)
        st.session_state[chave] = para_widget(valor) if para_widget else valor

    def salvar():
        novo = dict(estudo().cfg.get(nome, {}))
        novo[subchave] = st.session_state[chave]
        salvar_se_mudou({nome: novo})

    return getattr(onde or st, widget)(rotulo, key=chave, on_change=salvar, help=ajuda, **kw)


def limpar_campos():
    """Ao trocar de estudo, os campos voltam a ler o config do novo estudo."""
    for k in [k for k in st.session_state if k.startswith("cfg::")]:
        del st.session_state[k]


# ==============================================================================
# EXECUÇÕES EM SEGUNDO PLANO
# ==============================================================================

def iniciar_execucao(chave, config, argumentos=()):
    execs = st.session_state.setdefault("execucoes", {})
    if executando_algo():
        st.error("Já existe uma etapa em execução nesta máquina (talvez em outra aba). Aguarde terminar ou "
                 "pare-a antes de iniciar outra: duas ao mesmo tempo dividem a CPU e ficam ambas lentas.")
        return
    ex = ri.Execucao(chave, config, os.path.join(estudo().pasta, "logs"), argumentos)
    execs[chave] = ex
    estudo().estado["logs"][chave] = ex.log
    estudo().salvar_estado()
    st.rerun()


def _duracao(segundos):
    segundos = int(segundos)
    h, resto = divmod(segundos, 3600)
    m, s = divmod(resto, 60)
    return f"{h}h{m:02d}min" if h else (f"{m}min{s:02d}s" if m else f"{s}s")


@st.fragment(run_every=2.0)
def _painel_ativo(chave):
    ex = st.session_state["execucoes"][chave]
    texto = ri.ler_log(ex.log, 3000)
    if not ex.ativa():
        st.rerun()  # terminou: recarrega a página inteira para mostrar os resultados
    frac, rotulo = ri.progresso_log(texto, chave)
    frac = min(max(frac, 0.0), 1.0)
    decorrido = (datetime.now() - ex.inicio).total_seconds()
    restante = ri.tempo_restante(frac, decorrido)
    st.progress(frac, text=f"⏳ **{100 * frac:.1f}%** — {rotulo} — decorrido {_duracao(decorrido)}"
                           + (f" — faltam ~{_duracao(restante)}" if restante else " — estimando o tempo restante..."))
    log = ri.sem_linhas_de_progresso(texto)
    st.code("".join(log.splitlines(keepends=True)[-40:]) or "(iniciando...)", language=None, height=320)
    if st.button("⏹ Parar execução", key=f"parar_{chave}",
                 help="Encerra a etapa (e o processo filho). Com o salvamento automático ligado, dá para "
                      "continuar depois de onde parou."):
        ex.parar()


def painel_execucao(chave):
    execs = st.session_state.setdefault("execucoes", {})
    ex = execs.get(chave)
    if ex is None or not ex.ativa():
        externa = ri.execucao_registrada()   # iniciada em outra aba ou antes de recarregar a página
        if externa is not None and externa.chave == chave:
            execs[chave] = ex = externa
    if ex is not None and ex.ativa():
        _painel_ativo(chave)
        return
    caminho_log = ex.log if ex else estudo().estado.get("logs", {}).get(chave)
    if not caminho_log or not os.path.isfile(caminho_log):
        return
    texto = ri.sem_linhas_de_progresso(ri.ler_log(caminho_log, 4000))
    situacao = ri.situacao_log(texto, chave, False)
    rotulos = {"concluida": ("✅ Última execução concluída", st.success),
               "erro": ("❌ A última execução terminou com erro (veja o log)", st.error),
               "interrompida": ("⚠️ A última execução foi interrompida", st.warning)}
    msg, func = rotulos[situacao]
    func(f"{msg} — log: `{caminho_log}`")
    with st.expander("Ver log completo", expanded=situacao == "erro"):
        erro = re.search(r"\[ERRO CRÍTICO.*?(?:-> Como Resolver[^\n]*)", texto, re.S)
        if erro:
            st.error(erro.group(0))
        st.code(texto[-20000:], language=None, height=400)


def executando_algo():
    if any(e.ativa() for e in st.session_state.get("execucoes", {}).values()):
        return True
    return ri.execucao_registrada() is not None


def botoes_execucao(chave, config, info_salvo, rotulo, ajuda_botao, pode=True, descrever_salvo=None):
    """Botão de rodar; com um salvamento automático pendente, 'continuar' ou 'recomeçar do zero'."""
    ocupado = executando_algo()
    if info_salvo and not ocupado:
        st.info(descrever_salvo(info_salvo), icon="💾")
        b1, b2 = st.columns(2)
        if b1.button("▶ Continuar de onde parou", type="primary", disabled=not pode, key=f"cont_{chave}",
                     help="Retoma a partir do último salvamento automático (mesmos dados e parâmetros).",
                     width="stretch"):
            iniciar_execucao(chave, config)
        if b2.button("↺ Descartar o salvamento e começar do zero", disabled=not pode, key=f"zero_{chave}",
                     help="Apaga o salvamento automático e roda a etapa inteira de novo.", width="stretch"):
            iniciar_execucao(chave, config, ["--do-zero"])
    elif st.button(rotulo, type="primary", disabled=not pode or ocupado, key=f"rodar_{chave}", help=ajuda_botao):
        iniciar_execucao(chave, config)


# ==============================================================================
# VISUALIZADOR 3D (componente reutilizado em várias telas)
# ==============================================================================

def visualizador(geo, campos, chave, titulo=None, propriedade_inicial=None):
    if not campos:
        st.info("Nenhuma propriedade disponível para exibir.")
        return
    if titulo:
        st.markdown(f"##### {titulo}")
    nomes = list(campos)
    c1, c2, c3, c4 = st.columns([2, 1, 1, 1])
    prop = c1.selectbox("Propriedade por bloco", nomes, help=dica("VIS_PROPRIEDADE"),
                        index=nomes.index(propriedade_inicial) if propriedade_inicial in nomes else 0, key=f"{chave}_prop")
    escala = c2.selectbox("Cores", gr.ESCALAS, key=f"{chave}_escala", help=dica("VIS_CORES"))
    exagero = c3.slider("Exagero vertical", 1.0, 50.0, 5.0, 1.0, key=f"{chave}_exagero", help=dica("VIS_EXAGERO"))
    max_pontos = c4.select_slider("Máx. de blocos no 3D", [5_000, 20_000, 40_000, 60_000, 100_000, 200_000],
                                  value=60_000, key=f"{chave}_max", help=dica("VIS_MAX_BLOCOS"))
    valores = np.asarray(campos[prop], dtype=np.float32)
    ativo = geo["ativo"] & np.isfinite(valores)
    if not ativo.any():
        st.warning(f"'{prop}' não tem valores nos blocos ativos.")
        return
    vmin, vmax = float(np.nanmin(valores[ativo])), float(np.nanmax(valores[ativo]))
    nk = valores.shape[2]
    c5, c6 = st.columns(2)
    k_faixa = c5.slider("Camadas K exibidas", 1, nk, (1, nk), key=f"{chave}_k", help=dica("VIS_CAMADAS"))
    if vmax > vmin:
        faixa = c6.slider(f"Mostrar blocos com {prop} entre", vmin, vmax, (vmin, vmax), key=f"{chave}_faixa_{prop}",
                          help=dica("VIS_FAIXA"))
    else:
        faixa = (vmin, vmax)
        c6.caption(f"{prop} é constante ({vmin:.4g}) em todos os blocos ativos.")
    selecao = gr.selecionar_blocos(geo, valores, k_faixa, faixa[0], faixa[1])
    cores = gr.faixa_padrao(valores, selecao) if selecao.any() else (vmin, vmax)

    m1, m2, m3, m4, m5 = st.columns(5)
    sel_vals = valores[selecao]
    m1.metric("Blocos ativos", f"{int(ativo.sum()):,}".replace(",", "."), help="Blocos com ICSTPS > 0 (ativos no CMG).")
    m2.metric("Blocos selecionados", f"{int(selecao.sum()):,}".replace(",", "."),
              help="Blocos que passam nos filtros de camada e de valor.")
    m3.metric("Mínimo", f"{sel_vals.min():.4g}" if sel_vals.size else "-", help="Menor valor entre os selecionados.")
    m4.metric("Média", f"{sel_vals.mean():.4g}" if sel_vals.size else "-", help="Média simples (não ponderada por volume).")
    m5.metric("Máximo", f"{sel_vals.max():.4g}" if sel_vals.size else "-", help="Maior valor entre os selecionados.")

    aba3d, abacorte, abahist, abatab = st.tabs(["🧊 Reservatório 3D", "✂️ Cortes I / J / K", "📊 Histograma", "🔢 Blocos"])
    with aba3d:
        fig, n_mostrados, n_sel = gr.figura_3d(geo, valores, prop, cores, selecao, max_pontos, exagero, escala)
        if n_sel > n_mostrados:
            st.caption(f"Exibindo {n_mostrados:,} de {n_sel:,} blocos (amostra aleatória). Aumente o limite ou "
                       "filtre por camada/valor para ver todos.".replace(",", "."))
        # O 3D do Plotly segura a roda do mouse mesmo sem zoom: a coluna da direita fica livre para rolar a página
        c3d, clivre = st.columns([5, 1])
        grafico(fig, onde=c3d, key=f"{chave}_fig3d")
        clivre.caption("🖱️ Para rolar a página, use a roda do mouse fora do gráfico (por exemplo, aqui).\n\n"
                       "Gire o 3D arrastando; zoom pelos botões que aparecem no canto do gráfico.")
        st.caption(f"Coordenadas: {geo.get('fonte', '')}. Passe o mouse sobre um bloco para ver I, J, K e o valor.")
    with abacorte:
        ni, nj, _ = valores.shape
        e1, e2 = st.columns([1, 3])
        eixo = e1.radio("Corte", ["K", "J", "I"], horizontal=True, key=f"{chave}_eixo", help=dica("VIS_CORTE"))
        n_eixo = {"K": nk, "J": nj, "I": ni}[eixo]
        indice = e2.slider(f"Índice {eixo}", 1, n_eixo, max(1, n_eixo // 2), key=f"{chave}_idx_{eixo}",
                           help=f"Posição do corte ao longo de {eixo} (1 a {n_eixo}).")
        grafico(gr.figura_corte(valores, geo["ativo"], eixo, indice, prop, cores, escala), key=f"{chave}_figcorte")
    with abahist:
        grafico(gr.figura_histograma(valores, selecao, prop), key=f"{chave}_hist")
    with abatab:
        idx = np.flatnonzero(selecao)
        i, j, k = np.unravel_index(idx, valores.shape)
        tabela = pd.DataFrame({"I": i + 1, "J": j + 1, "K": k + 1,
                               "X (m)": geo["x"].ravel()[idx], "Y (m)": geo["y"].ravel()[idx],
                               "Profundidade (m)": geo["z"].ravel()[idx]})
        for nome, arr in campos.items():
            tabela[nome] = np.asarray(arr).ravel()[idx]
        st.dataframe(tabela.head(2000), width="stretch", hide_index=True, height=300)
        st.download_button("⬇️ Baixar todos os blocos selecionados (CSV)", tabela.to_csv(index=False).encode("utf-8"),
                           file_name=f"blocos_{prop}.csv", mime="text/csv", key=f"{chave}_csv",
                           help="Todos os blocos selecionados (a tabela acima mostra só os 2000 primeiros).")


def geometria_para(cfg_at, deck):
    """Geometria real de um .sr3 do estudo (ou da pasta do deck); senão malha regular."""
    candidatos = []
    st_sr3 = situacao_sr3(cfg_at)
    if st_sr3 is not None:
        candidatos += st_sr3.loc[st_sr3["Encontrado"], "Arquivo"].tolist()[:1]
    candidatos += ri.sr3_candidatos_molde(os.path.dirname(cfg_at.get("DECK_BASE", "")))
    for c in candidatos:
        try:
            return geometria_sr3(c, deck.ni, deck.nj, deck.nk, _mtime(c))
        except Exception:
            continue
    arrays = carregar_arrays(deck.caminho, _mtime(deck.caminho))
    return ri.geometria_uniforme(deck.ni, deck.nj, deck.nk, arrays["POR"] > 0)


# ==============================================================================
# PÁGINAS
# ==============================================================================

def pagina_inicio():
    st.title("🛢️ Modelo de Ordem Reduzida para armazenamento de CO₂ (CMG GEM)")
    st.markdown(
        "Esta interface conduz as etapas do ROM híbrido (Autoencoder 3D ou POD + Surrogate + PINN) e mostra "
        "todos os resultados na tela. Siga as páginas do menu à esquerda, em ordem. Passe o mouse no **?** de "
        "cada campo para ver o que ele faz; o **📘 Manual** explica cada termo, as fórmulas e as referências.")
    c = st.columns(4)
    c[0].info("**1 · Planejamento (DoE)**\n\nEscolha o deck `.dat`, marque e ajuste as incertezas e gere "
              "o plano do Hipercubo Latino e um `.dat` por cenário.")
    c[1].info("**2 · Resultados (.sr3)**\n\nRode os decks no CMG e envie os `.sr3`, ou gere `.sr3` sintéticos "
              "para testar sem o simulador.")
    c[2].info("**3 · Treinamento**\n\nTreine o ROM com os dados e a física (inclusive além do horizonte "
              "simulado) e veja a validação cega.")
    c[3].info("**4 · Monte Carlo e risco**\n\nP10/P50/P90, IPCC, probabilidade de excedência, importância das "
              "incertezas e mapas 3D de risco.")
    st.markdown("O **🧊 Visualizador 3D** reconstrói o reservatório bloco a bloco a partir do deck, de qualquer "
                "`.sr3`, da previsão do ROM ou dos mapas do Monte Carlo.")

    st.subheader("📋 Arquivos que você precisa fornecer",
                 help="✅ pronto · ❌ você precisa fornecer · ⚠️ parcial · ⏳ será gerado por uma etapa da interface")
    deck, erro = deck_atual()
    tabela = ri.checar_arquivos(estudo().cfg, estudo().cfg_ativo(), deck, erro)
    st.dataframe(tabela, width="stretch", hide_index=True,
                 column_config={"Detalhe": st.column_config.TextColumn(width="large")})
    st.caption("✅ pronto · ❌ você precisa fornecer · ⚠️ parcial · ⏳ será gerado por uma etapa da interface")
    with st.expander("O que cada arquivo é"):
        st.markdown("""
- **Deck `.dat`** — arquivo de *entrada* do CMG GEM (não o `.out`). A interface lê dele a malha, as falhas
  (`TRANSF`), os poços, as perfurações (`PERF`) e o cronograma (`DATE`/`TIME`/`STOP` = horizonte temporal).
- **`*INCLUDE`** — todos os arquivos que o deck inclui (POR, PERMI/J/K, CORNERS, falhas, poços, cronograma...).
  Precisam estar na pasta do `.dat` ou em subpastas.
- **`plano_simulacoes_lhs_doe.xlsx`** — gerado na etapa 1: os valores de cada incerteza em cada cenário.
- **`.sr3` de cada cenário** — resultados do CMG para cada `SIM_XXXX.dat` (com os mapas de malha que a etapa 1
  pede via `*OUTSRF *GRID`). Podem ser substituídos por `.sr3` sintéticos para teste.
- **`.pt`** — o modelo reduzido treinado (etapa 2). **`resultados_risco_rom.xlsx` / `.npz`** — etapa 3.
""")


def pagina_doe():
    est = estudo()
    st.title("1 · Planejamento do DoE (Hipercubo Latino)",
             help="Design of Experiments: escolhe os cenários que o CMG vai simular para o ROM aprender.")
    st.info("**Você fornece:** o deck de entrada `.dat` e todos os seus `*INCLUDE`. "
            "**A interface gera:** o plano em Excel e um `.dat` pronto para o CMG por cenário.")

    st.subheader("Deck de entrada (.dat)", help=dica("DECK_BASE"))
    modo = st.radio("Como fornecer o deck", ["Caminho no computador", "Enviar arquivos (.dat + .inc)"],
                    horizontal=True, key="doe_modo",
                    help="Informe o caminho se o deck já está nesta máquina; envie os arquivos se estiver em outro lugar.")
    if modo == "Caminho no computador":
        caminho = st.text_input("Caminho completo do .dat", est.cfg.get("DECK_BASE", ""), key="doe_caminho",
                                help=dica("DECK_BASE"))
        if caminho != est.cfg.get("DECK_BASE"):
            if caminho.lower().endswith(".out"):
                st.error("Esse é o .out (saída). Informe o .dat de ENTRADA.")
            elif os.path.isfile(caminho):
                salvar_se_mudou({"DECK_BASE": caminho})
                st.session_state.pop("tabela_inc_base", None)
            else:
                st.error("Arquivo não encontrado.")
    else:
        arquivos = st.file_uploader("Selecione o .dat e TODOS os arquivos .inc do deck", accept_multiple_files=True,
                                    type=["dat", "inc", "txt"], key="doe_upload",
                                    help="Os arquivos são copiados para a subpasta deck_enviado do estudo.")
        if arquivos and st.button("📥 Usar os arquivos enviados", help="Grava os arquivos e passa a usar este deck."):
            pasta = os.path.join(est.pasta, "deck_enviado")
            os.makedirs(pasta, exist_ok=True)
            dats = []
            for a in arquivos:
                with open(os.path.join(pasta, a.name), "wb") as f:
                    f.write(a.getbuffer())
                if a.name.lower().endswith(".dat"):
                    dats.append(os.path.join(pasta, a.name))
            if len(dats) != 1:
                st.error("Envie exatamente um arquivo .dat junto com os .inc.")
            else:
                salvar_se_mudou({"DECK_BASE": dats[0]})
                st.session_state.pop("tabela_inc_base", None)
                st.rerun()

    deck, erro = deck_atual()
    if deck is None:
        st.warning(f"Não foi possível ler o deck: {erro}")
        return
    m = st.columns(5)
    m[0].metric("Malha", f"{deck.ni} × {deck.nj} × {deck.nk}", help="Blocos em I × J × K (palavra GRID do deck).")
    m[1].metric("Falhas (TRANSF)", len(deck.falhas), help="Falhas com multiplicador de transmissibilidade no deck.")
    m[2].metric("Injetores", len(deck.injetores), help="Poços declarados como injetores (*INJECTOR).")
    m[3].metric("Poços com PERF", len(deck.perforacoes), help="Poços com perfurações lidas (*PERF).")
    m[4].metric("Horizonte do deck", f"{deck.horizonte_dias / 365.25:.1f} anos",
                help="Do primeiro DATE ao último DATE/TIME antes de *STOP.")
    if deck.data_inicial:
        st.caption(f"Cronograma: {deck.data_inicial:%d/%m/%Y} → {deck.data_final:%d/%m/%Y} "
                   f"({len(deck.tempos_cartoes_dias)} cartões DATE/TIME).")
    faltando = [i["nome"] for i in deck.includes if not i["caminho"]]
    if faltando:
        st.error("Includes não encontrados (coloque-os na pasta do .dat): " + ", ".join(faltando))
    with st.expander(f"Ver os {len(deck.includes)} *INCLUDE do deck"):
        st.dataframe(pd.DataFrame([{"Arquivo": i["nome"], "Categoria": i["categoria"],
                                    "Situação": "✅" if i["caminho"] else "❌ falta", "Caminho": i["caminho"]}
                                   for i in deck.includes]), width="stretch", hide_index=True)

    # ------------------------------------------------------------------ incertezas
    st.subheader("Incertezas", help=dica("TABELA_INCERTEZAS"))
    st.markdown("Marque **Usar** nas incertezas que entram no estudo e ajuste a distribuição. "
                "A tabela já traz o que foi encontrado no deck: cada falha do `TRANSF`, multiplicadores de "
                "POR/PERM e a taxa de injeção. Você pode acrescentar linhas.")
    if "tabela_inc_base" not in st.session_state:
        st.session_state["tabela_inc_base"] = ri.sugerir_incertezas(deck, est.cfg.get("CONFIG_INCERTEZAS"))
    if st.button("↺ Restaurar sugestões do deck", help="Descarta as edições e volta às incertezas encontradas no deck."):
        st.session_state["tabela_inc_base"] = ri.sugerir_incertezas(deck, {})
        st.session_state.pop("tabela_inc", None)
        st.rerun()
    tabela = st.data_editor(
        st.session_state["tabela_inc_base"], key="tabela_inc", num_rows="dynamic", hide_index=True,
        width="stretch",
        column_config={
            "Usar": st.column_config.CheckboxColumn(default=True, help="Inclui esta incerteza no estudo."),
            "Nome": st.column_config.TextColumn(help="Nome da incerteza (vira coluna no plano e entrada do ROM)."),
            "Tipo": st.column_config.SelectboxColumn(options=ri.TIPOS_APLICACAO, required=True,
                                                     help="transf = multiplicador de falha; mult_array = *MOD; "
                                                          "taxa_injecao = escala as metas dos injetores"),
            "Alvo": st.column_config.TextColumn(help="Nome da falha no TRANSF, arrays (POR / PERMI, PERMJ, PERMK) "
                                                     "ou controles dos injetores (STG, STW)"),
            "Distribuicao": st.column_config.SelectboxColumn(options=ri.DISTRIBUICOES, required=True,
                                                             help=dica("DISTRIBUICAO")),
            "low": st.column_config.NumberColumn(format="%.4g", help="Limite inferior (uniform, loguniform, triangular)."),
            "high": st.column_config.NumberColumn(format="%.4g", help="Limite superior (uniform, loguniform, triangular)."),
            "mode": st.column_config.NumberColumn(format="%.4g", help="Valor mais provável (triangular)."),
            "mean": st.column_config.NumberColumn(format="%.4g", help="Média (normal)."),
            "std": st.column_config.NumberColumn(format="%.4g", help="Desvio padrão (normal)."),
            "values": st.column_config.TextColumn(help="Só para discrete: valores separados por vírgula"),
        })
    with st.expander("O que cada distribuição precisa"):
        st.markdown("- **uniform / loguniform**: low, high (loguniform exige low > 0; boa para TRANSF)\n"
                    "- **normal**: mean, std (low/high opcionais cortam a cauda)\n"
                    "- **triangular**: low, mode, high\n- **discrete**: values (ex.: `12, 45, 95`)")
    config_inc, erros = ri.tabela_para_incertezas(tabela)
    if not erros:
        try:
            deck.validar_incertezas(config_inc)
        except ValueError as e:
            erros = str(e).split("\n    - ")[1:] or [str(e)]
    if erros:
        st.error("Corrija a tabela de incertezas:\n- " + "\n- ".join(erros))
    else:
        salvar_se_mudou({"CONFIG_INCERTEZAS": config_inc})
        with st.expander("👁️ Pré-visualizar as distribuições escolhidas"):
            from rom_amostragem import CustomLHSSampler
            _, amostras = CustomLHSSampler(config_inc, seed=0).amostrar_lhs(2000)
            df_am = pd.DataFrame(amostras)
            cols = st.columns(min(3, len(config_inc)))
            for n, nome in enumerate(config_inc):
                log = config_inc[nome]["dist"] == "loguniform"
                fig = gr.px.histogram(df_am, x=nome, nbins=40, log_x=log)
                grafico(gr._layout(fig, 240), onde=cols[n % len(cols)], key=f"prev_{nome}")

    _opcoes_doe(deck)

    # ------------------------------------------------------------------ execução
    st.subheader("Gerar")
    props_ok = bool(est.cfg.get("PROPRIEDADES_MALHA"))
    pode = not erros and props_ok and not faltando
    if st.button("▶ Gerar plano do DoE e os decks .dat", type="primary", disabled=not pode or executando_algo(),
                 help="Roda a etapa 1: sorteia os cenários (LHS) e grava um .dat por cenário na pasta do estudo."):
        iniciar_execucao("etapa1", est.arquivo_config)
    painel_execucao("etapa1")

    # ------------------------------------------------------------------ resultados
    plano_path = est.cfg.get("ARQUIVO_PLANO_DOE", "")
    if os.path.isfile(plano_path):
        st.subheader("Plano gerado", help="Os valores de cada incerteza em cada cenário (plano_simulacoes_lhs_doe.xlsx).")
        plano = ler_excel(plano_path, "Cenarios_LHS_CMG", _mtime(plano_path))
        nomes = [n for n in est.cfg["CONFIG_INCERTEZAS"] if n in plano.columns]
        t1, t2, t3 = st.tabs(["📈 Dispersão das amostras", "📊 Histogramas", "📄 Tabela"])
        with t1:
            if len(nomes) >= 2:
                # Incertezas loguniformes (ex.: TRANSF) em log10 para a amostragem aparecer uniforme
                vis, eixos = plano.copy(), []
                for n in nomes:
                    if est.cfg["CONFIG_INCERTEZAS"].get(n, {}).get("dist") == "loguniform":
                        vis[f"log10 {n}"] = np.log10(vis[n])
                        eixos.append(f"log10 {n}")
                    else:
                        eixos.append(n)
                grafico(gr.figura_doe_matriz(vis, eixos))
            else:
                st.info("A matriz de dispersão precisa de 2 ou mais incertezas.")
        with t2:
            nome = st.selectbox("Incerteza", nomes, help="Histograma dos valores sorteados desta incerteza.") if nomes else None
            if nome:
                log = est.cfg["CONFIG_INCERTEZAS"].get(nome, {}).get("dist") == "loguniform"
                grafico(gr.figura_doe_histograma(plano, nome, log))
        with t3:
            st.dataframe(plano, width="stretch", hide_index=True, height=300)
            with open(plano_path, "rb") as f:
                st.download_button("⬇️ Baixar o plano (Excel)", f.read(), file_name=os.path.basename(plano_path),
                                   help="Planilha com os cenários, os metadados das incertezas e o deck base.")
        st.info(f"**Próximo passo:** rode no CMG GEM cada `SIM_XXXX.dat` dentro da própria pasta em `{est.pasta}` "
                "(teste antes um cenário) ou gere `.sr3` sintéticos na página 2.")


@st.fragment
def _opcoes_doe(deck):
    est = estudo()
    st.subheader("Opções do planejamento")
    a, b, c = st.columns(3)
    complexidade = campo("selectbox", "Complexidade do DoE", "COMPLEXIDADE_DOE", "padrao", onde=a,
                         options=["minimo", "padrao", "alta_nao_linearidade"])
    campo("slider", "Fração de validação cega", "FRACAO_VALIDACAO", 0.2, onde=b, para_widget=float,
          min_value=0.1, max_value=0.4, step=0.05)
    campo("number_input", "Semente aleatória", "SEMENTE", 42, onde=c, para_widget=int, min_value=0, max_value=10_000)
    fator = {"minimo": 5, "padrao": 10, "alta_nao_linearidade": 15}[complexidade]
    d = max(len(est.cfg.get("CONFIG_INCERTEZAS", {})), 1)
    n_treino = d * fator
    n_val = max(5, int(np.ceil(float(est.cfg.get("FRACAO_VALIDACAO", 0.2)) * n_treino)))
    st.success(f"**{n_treino + n_val} simulações no CMG**: {n_treino} de treino + {n_val} de validação cega "
               f"({d} incertezas × {fator}).")

    atuais = [p for p in est.cfg.get("PROPRIEDADES_MALHA", []) if p not in PROPRIEDADES_CONHECIDAS]
    props = campo("multiselect", "Mapas de malha que o CMG deve gravar (*OUTSRF *GRID) e o ROM vai aprender",
                  "PROPRIEDADES_MALHA", ["PRES", "SG", "SO", "SW"], options=PROPRIEDADES_CONHECIDAS + atuais)
    if not props:
        st.error("Escolha ao menos uma propriedade de malha.")
    e1, e2, e3 = st.columns(3)
    campo_opcional("ESTENDER_HORIZONTE_ATE", "Estender o horizonte das simulações", "date_input", "Até",
                   date(2100, 1, 1), onde_toggle=e1, onde_valor=e2,
                   para_widget=lambda v: datetime.strptime(v, "%Y-%m-%d").date(), para_config=lambda v: v.isoformat(),
                   min_value=deck.data_final.date() if deck.data_final else None, max_value=date(2500, 1, 1))
    if est.cfg.get("ESTENDER_HORIZONTE_ATE"):
        campo("number_input", "Passo dos DATE extras (anos)", "PASSO_EXTENSAO_ANOS", 1.0, onde=e3, para_widget=float,
              min_value=0.25, max_value=10.0, step=0.25)


def pagina_sr3():
    est = estudo()
    st.title("2 · Resultados de alta fidelidade (.sr3)",
             help="Os arquivos de resultado do CMG GEM (HDF5) com os mapas de malha e as séries de cada cenário.")
    if not os.path.isfile(est.cfg.get("ARQUIVO_PLANO_DOE", "")):
        st.warning("Gere primeiro o plano do DoE na página 1.")
        return
    fonte = st.radio("De onde vêm os .sr3 usados no treino?",
                     ["cmg", "sintetico"], index=0 if est.estado.get("fonte_sr3") != "sintetico" else 1, horizontal=True,
                     format_func=lambda v: {"cmg": "🏭 Do CMG (eu rodo os decks e envio os .sr3)",
                                            "sintetico": "🧪 Sintéticos (testar a interface sem o CMG)"}[v],
                     help=dica("FONTE_SR3"))
    if fonte != est.estado.get("fonte_sr3"):
        est.estado["fonte_sr3"] = fonte
        est.salvar_estado()
        st.rerun()

    if fonte == "cmg":
        st.info("**Você fornece:** o `.sr3` de cada cenário. Rode cada `SIM_XXXX.dat` no CMG dentro da própria pasta "
                f"(`{est.pasta}\\SIM_XXXX\\`) — o `.sr3` já sai no lugar certo — ou envie os arquivos aqui.")
        envios = st.file_uploader("Enviar .sr3 (o nome precisa conter o ID, ex.: SIM_0007.sr3)", type=["sr3"],
                                  accept_multiple_files=True,
                                  help="Cada arquivo vai para a pasta SIM_XXXX do cenário correspondente.")
        if envios and st.button("📥 Guardar os .sr3 enviados", help="Copia os .sr3 enviados para as pastas dos cenários."):
            sem_id = []
            for a in envios:
                m = re.search(r"SIM_\d{4}", a.name, re.I)
                if not m:
                    sem_id.append(a.name)
                    continue
                sid = m.group(0).upper()
                os.makedirs(os.path.join(est.pasta, sid), exist_ok=True)
                with open(os.path.join(est.pasta, sid, f"{sid}.sr3"), "wb") as f:
                    f.write(a.getbuffer())
            if sem_id:
                st.error("Sem ID SIM_XXXX no nome (ignorados): " + ", ".join(sem_id))
            st.rerun()
    else:
        st.info("Os `.sr3` sintéticos imitam a estrutura do CMG e respondem às incertezas de cada cenário, mas **não "
                "são simulação**: servem para testar treino, Monte Carlo e gráficos. Eles ficam em "
                f"`{est.pasta_sintetica}`, separados dos resultados reais.")
        moldes = ri.sr3_candidatos_molde(os.path.dirname(est.cfg.get("DECK_BASE", "")))
        a, b, c = st.columns(3)
        molde = a.selectbox("Molde de geometria (.sr3 real do mesmo deck)", ["(nenhum: malha regular)"] + moldes,
                            index=1 if moldes else 0, format_func=lambda p: os.path.basename(p) if os.sep in p else p,
                            help=dica("MOLDE_SR3"))
        passos = b.slider("Passos de tempo com mapas", 5, 80, 25, help=dica("PASSOS_SINTETICOS"))
        apenas = c.number_input("Gerar só N cenários de treino (0 = todos)", 0, 1000, 0, help=dica("APENAS_SINTETICOS"))
        sobrescrever = st.checkbox("Regravar sintéticos já existentes", help=dica("SOBRESCREVER_SINTETICOS"))
        args = ["--max-passos", str(passos)]
        if molde in moldes:
            args += ["--modelo-sr3", molde]
        if apenas:
            args += ["--apenas", str(apenas)]
        if sobrescrever:
            args.append("--sobrescrever")
        if st.button("▶ Gerar .sr3 sintéticos", type="primary", disabled=executando_algo(),
                     help="Gera um .sr3 sintético por cenário do plano. Os que já existem são mantidos, então uma "
                          "geração interrompida continua de onde parou."):
            iniciar_execucao("sinteticos", est.arquivo_config, args)
        painel_execucao("sinteticos")

    cfg_at = est.cfg_ativo() if fonte == "sintetico" else est.cfg
    tabela = situacao_sr3(cfg_at)
    if tabela is None:
        return
    n_ok = int(tabela["Encontrado"].sum())
    st.subheader(f"Situação dos .sr3: {n_ok} de {len(tabela)} encontrados",
                 help="Procura <ID>.sr3 na pasta do cenário ou em qualquer subpasta do estudo.")
    st.progress(n_ok / max(len(tabela), 1))
    st.dataframe(tabela.assign(Encontrado=tabela["Encontrado"].map({True: "✅", False: "❌ falta"})),
                 width="stretch", hide_index=True, height=240)

    encontrados = tabela.loc[tabela["Encontrado"]]
    if encontrados.empty:
        return
    st.subheader("🔍 Inspecionar um .sr3", help="Mostra as séries temporais e os mapas 3D gravados em um .sr3.")
    deck, _ = deck_atual()
    if deck is None:
        return
    sid = st.selectbox("Cenário", encontrados["ID_Simulacao"].tolist(), help="Cenário cujo .sr3 será inspecionado.")
    caminho = encontrados.loc[encontrados["ID_Simulacao"] == sid, "Arquivo"].iloc[0]
    try:
        leitor, props, series, datas = resumo_sr3(caminho, deck.ni, deck.nj, deck.nk, _mtime(caminho))
    except Exception as e:
        st.error(f"Não foi possível ler {caminho}: {e}")
        return
    st.caption(f"Mapas de malha: {', '.join(f'{p} ({len(v)} passos)' for p, v in props.items()) or 'nenhum'} · "
               f"{leitor.n_ativos:,} blocos ativos".replace(",", "."))
    if not props:
        st.error("Este .sr3 não tem mapas de malha: o deck não pediu *OUTSRF *GRID. Use os decks gerados na etapa 1.")
    ab1, ab2 = st.tabs(["📈 Séries temporais", "🧊 Mapa 3D"])
    with ab1:
        if series:
            g1, g2, g3 = st.columns(3)
            grupo = g1.selectbox("Grupo", list(series), help="Grupo de TimeSeries: WELLS, GROUPS, SECTORS, LAYERS...")
            variaveis, origens = series[grupo]
            origem = g2.selectbox("Origem", origens, help="Poço, grupo ou setor (ex.: FIELD).")
            escolhidas = g3.multiselect("Variáveis", variaveis, default=variaveis[:1],
                                        help="Variáveis gravadas pelo CMG para esta origem.")
            if escolhidas:
                curvas, dias = {}, None
                for v in escolhidas:
                    dias, val = leitor.serie(grupo, origem, v)
                    curvas[v] = val
                d0 = datas[min(datas)]
                grafico(gr.figura_series_sr3([d0 + timedelta(days=float(x)) for x in dias], curvas,
                                             f"{grupo} · {origem}"))
    with ab2:
        if props:
            prop0 = list(props)[0]
            passo = st.select_slider("Instante", props[prop0], value=props[prop0][-1],
                                     format_func=lambda p: f"{datas[p]:%d/%m/%Y}", help="Instante com mapas gravados.")
            disponiveis = tuple(p for p in props if passo in props[p] and p != "GRID")
            geo = geometria_sr3(caminho, deck.ni, deck.nj, deck.nk, _mtime(caminho))
            campos = campos_sr3(caminho, deck.ni, deck.nj, deck.nk, disponiveis, passo, _mtime(caminho))
            visualizador(geo, campos, f"sr3_{sid}", f"{sid} em {datas[passo]:%d/%m/%Y}")


def painel_colab(est, cfg_at, n_ok, rom):
    pasta = os.path.join(cfg_at.get("PASTA_DOE", est.pasta), "colab")
    arquivo_zip = os.path.join(pasta, "pacote_rom_colab.zip")
    st.markdown("**Treinar no Google Colab**\n"
                "1. Gere o pacote: código, deck, plano do DoE e os `.sr3` só com as propriedades usadas no treino.\n"
                "2. Envie `pacote_rom_colab.zip` para a pasta raiz do seu Google Drive.\n"
                "3. No Colab: *Arquivo → Fazer upload de notebook* → `treinar_rom_colab.ipynb` (na mesma pasta do "
                "pacote); *Ambiente de execução → Alterar o tipo de ambiente de execução → GPU*; execute as células. "
                "O salvamento automático vai para o seu Drive: se o Colab desconectar, rode as células de novo e "
                "o treino continua de onde parou.\n"
                "4. Carregue abaixo o `.pt` que o notebook baixar e siga para o Monte Carlo.")
    if st.button("📦 Gerar pacote para o Colab", type="primary", disabled=n_ok == 0 or executando_algo(),
                 help="Monta o .zip com tudo o que a etapa 2 precisa, com os .sr3 enxutos."):
        iniciar_execucao("colab", est.config_ativo())
    painel_execucao("colab")
    if os.path.isfile(arquivo_zip):
        st.caption(f"Pacote: `{arquivo_zip}` ({os.path.getsize(arquivo_zip) / 1e9:.2f} GB, gerado em "
                   f"{datetime.fromtimestamp(_mtime(arquivo_zip)):%d/%m/%Y %H:%M}); o notebook está na mesma pasta.")
    enviado = st.file_uploader("ROM treinado no Colab (.pt)", type=["pt"],
                               help="O arquivo .pt baixado no fim do notebook.")
    if enviado is not None and st.button("Usar este ROM", help=f"Grava o .pt em {rom}."):
        dados = enviado.getvalue()
        try:
            import io

            import torch
            pacote = torch.load(io.BytesIO(dados), map_location="cpu", weights_only=False)
            if not isinstance(pacote, dict) or "ae_args" not in pacote or "sur_estado" not in pacote:
                raise ValueError("o arquivo não é um ROM salvo pela etapa 2")
        except Exception as e:
            st.error(f"Não foi possível abrir o .pt: {e}")
            return
        os.makedirs(os.path.dirname(os.path.abspath(rom)), exist_ok=True)
        with open(rom, "wb") as arq:
            arq.write(dados)
        st.success(f"ROM salvo em `{rom}`.")
        st.rerun()


@st.fragment
def _parametros_treino():
    """Parâmetros da etapa 2. Fragmento: mexer neles não redesenha os gráficos do modelo treinado."""
    c = estudo().cfg
    arq = campo("radio", "Arquitetura do ROM", "ARQUITETURA_ROM", "autoencoder", horizontal=True,
                options=["autoencoder", "pod"],
                format_func={"autoencoder": "Autoencoder 3D — não linear; treino pesado, ideal com GPU",
                             "pod": "POD — base linear nos blocos ativos; treina em minutos na CPU"}.get)
    if estudo().estado.get("local_treino", "local") == "local":
        g1, g2 = st.columns([1, 3])
        campo("selectbox", "Dispositivo", "DISPOSITIVO", "auto", onde=g1, options=["auto", "cuda", "cpu"],
              format_func={"auto": "automático", "cuda": "GPU (CUDA)", "cpu": "CPU"}.get)
        gpu = info_gpu()
        if gpu:
            g2.success(f"GPU disponível: **{gpu}**")
        else:
            g2.info("Nenhuma GPU CUDA neste computador (ou o PyTorch instalado é só CPU): o treino roda na CPU. "
                    + ("Para o autoencoder, o Colab costuma ser de 20 a 50× mais rápido." if arq == "autoencoder"
                       else ""))

    st.subheader("Parâmetros do treinamento", help="Passe o mouse no ? de cada campo; o Manual detalha cada um.")
    a, b, d, e, f = st.columns(5)
    if arq == "autoencoder":
        campo("number_input", "Épocas", "EPOCAS", 30, onde=a, para_widget=int, min_value=1, max_value=5000)
        campo("number_input", "Tamanho do lote", "TAMANHO_LOTE", 2, onde=b, para_widget=int, min_value=1, max_value=64)
        campo_opcional("LATENT_DIM", "Dimensão latente automática", "number_input", "Dimensão latente", 48,
                       onde_toggle=e, onde_valor=f, para_widget=int, para_config=int, vazio_quando_ligado=True,
                       min_value=4, max_value=512)
    else:
        campo("number_input", "Épocas", "EPOCAS_POD", 400, onde=a, para_widget=int, min_value=1, max_value=100_000)
        campo("number_input", "Tamanho do lote", "TAMANHO_LOTE_POD", 32, onde=b, para_widget=int, min_value=1,
              max_value=4096)
        campo("number_input", "Energia retida por canal", "POD_ENERGIA", 0.999, onde=e, para_widget=float,
              min_value=0.9, max_value=0.999999, format="%.6f")
        campo("number_input", "Máx. de modos por canal", "POD_MAX_MODOS", 64, onde=f, para_widget=int,
              min_value=1, max_value=1024)
    campo("number_input", "Taxa de aprendizado", "TAXA_APRENDIZADO", 1e-3, onde=d, para_widget=float,
          min_value=1e-5, max_value=1e-1, format="%.5f")

    with st.expander("Desempenho: física de campo, cache e parada antecipada"):
        h1, h2, h3 = st.columns(3)
        pde = campo("selectbox", "PDE de massa nos campos 3D", "PDE_CAMPO", "auto", onde=h1,
                    options=["auto", True, False],
                    format_func={"auto": "automática", True: "sempre ligada", False: "desligada"}.get)
        campo("number_input", "Aplicar a PDE a cada N passos", "PDE_CAMPO_A_CADA", 1, onde=h2, para_widget=int,
              min_value=1, max_value=100, disabled=pde is False)
        campo("number_input", "Cache de snapshots na memória (GB)", "CACHE_SNAPSHOTS_GB", 3.0, onde=h3,
              para_widget=float, min_value=0.0, max_value=64.0, step=0.5, disabled=arq == "pod")
        i1, i2, i3 = st.columns(3)
        nome_pac = "PACIENCIA_PARADA_POD" if arq == "pod" else "PACIENCIA_PARADA"
        campo("number_input", "Parar após N épocas sem melhora (0 = nunca)", nome_pac, 60 if arq == "pod" else 8,
              onde=i1, para_widget=lambda v: int(v or 0), para_config=lambda v: int(v) or None,
              min_value=0, max_value=100_000, ajuda=dica("PACIENCIA_PARADA"))
        campo("number_input", "Snapshots de validação por época (0 = todos)", "MAX_SNAPSHOTS_VALIDACAO_EPOCA", 120,
              onde=i2, para_widget=lambda v: int(v or 0), para_config=lambda v: int(v) or None,
              min_value=0, max_value=100_000, disabled=arq == "pod")
        i3.caption("O melhor checkpoint só é escolhido depois que a física entra com peso total, para não "
                   "ficar com um modelo das épocas de aquecimento, que nunca viu a física além dos dados.")
    with st.expander("Pesos das perdas"):
        st.caption(dica("PESOS_PERDA"))
        pesos = dict(c.get("PESOS_PERDA", {}))
        cols = st.columns(len(pesos))
        descricoes = {"recon": "Reconstrução do autoencoder (mapa → z → mapa).",
                      "surrogate_campo": "Mapa previsto pelo Surrogate (o caminho do Monte Carlo).",
                      "inventario": "Séries escalares de CO₂.",
                      "latente": "z do Surrogate igual ao z do encoder.",
                      "pinn": "Física (depois do aquecimento)."}
        for n, k in enumerate(pesos):
            campo_de_dict("number_input", k, "PESOS_PERDA", k, float(pesos[k]), onde=cols[n], para_widget=float,
                          ajuda=descricoes.get(k), min_value=0.0, max_value=100.0, format="%.4f")
        campo("number_input", "Épocas sem física no início (aquecimento da PINN)", "EPOCAS_AQUECIMENTO_PINN", 5,
              para_widget=int, min_value=0, max_value=1000)

    st.subheader("Física além do horizonte simulado", help=dica("HORIZONTE_FISICA_ATE"))
    st.caption("Pontos de colocação: cenários e instantes sorteados recebem só perdas físicas (PDE de massa de CO₂, "
               "balanço de massa global, acumulados crescentes e operação dos poços), inclusive depois do fim das "
               "simulações. O Monte Carlo passa a ir até essa data, com o trecho marcado como extrapolado.")
    f1, f2, f3 = st.columns(3)
    campo_opcional("HORIZONTE_FISICA_ATE", "Impor a física até uma data além dos dados", "date_input", "Física até",
                   date(2100, 1, 1), onde_toggle=f1, onde_valor=f2,
                   para_widget=lambda v: datetime.strptime(v, "%Y-%m-%d").date(), para_config=lambda v: v.isoformat(),
                   max_value=date(2500, 1, 1))
    campo("selectbox", "Poços depois dos dados", "OPERACAO_POS_HORIZONTE", "manter", onde=f3,
          options=["manter", "zero", None],
          format_func=lambda v: {"manter": "manter as taxas", "zero": "fechados (pós-injeção)", None: "não impor"}[v])
    g1, g2, g3, g4 = st.columns(4)
    campo("number_input", "Cenários de colocação por lote", "N_COLOCACAO_POR_LOTE", 2, onde=g1, para_widget=int,
          min_value=0, max_value=32)
    campo("slider", "Fração deles além dos dados", "FRACAO_COLOCACAO_ALEM", 0.7, onde=g2, para_widget=float,
          min_value=0.0, max_value=1.0, step=0.05)
    campo("number_input", "Peso da física na colocação", "PESO_FISICA_COLOCACAO", 1.0, onde=g3, para_widget=float,
          min_value=0.0, max_value=100.0, step=0.1)
    campo("checkbox", "Balanço de massa fechado (setor FIELD)", "BALANCO_MASSA_FECHADO", True, onde=g4,
          para_widget=bool)

    with st.expander("Séries escalares (inventários de CO₂ lidos de TimeSeries no .sr3)"):
        st.caption(dica("SERIES_ESCALARES"))
        base = pd.DataFrame([{"Nome": n, "Grupo": g, "Origem": o, "Variável": v}
                             for n, (g, o, v) in c.get("SERIES_ESCALARES", {}).items()])
        series_df = st.data_editor(
            base, num_rows="dynamic", hide_index=True, width="stretch", key="ed_series",
            column_config={"Nome": st.column_config.TextColumn(help="Nome da série no ROM e nos resultados."),
                           "Grupo": st.column_config.TextColumn(help="SECTORS, GROUPS, WELLS ou LAYERS."),
                           "Origem": st.column_config.TextColumn(help="Ex.: FIELD, FIELD-INJ, FIELD-PRO."),
                           "Variável": st.column_config.TextColumn(help="Ex.: GASCOMMOL(CO2); '(CO2)' é resolvido "
                                                                        "pelo ComponentTable.")})
        series_cfg = {str(r["Nome"]): (str(r["Grupo"]), str(r["Origem"]), str(r["Variável"]))
                      for _, r in series_df.dropna().iterrows() if str(r["Nome"]).strip()}
        salvar_se_mudou({"SERIES_ESCALARES": series_cfg})


def pagina_treino():
    est = estudo()
    st.title("3 · Treinamento do ROM (dados + física)",
             help="Etapa 2 do pipeline: aprende um modelo reduzido que reproduz o CMG em milissegundos.")
    cfg_at = est.cfg_ativo()
    tabela = situacao_sr3(cfg_at)
    n_ok = 0 if tabela is None else int((tabela["Encontrado"] & (tabela["Conjunto"] == "TREINO")).sum())
    origem = "sintéticos" if est.config_ativo() != est.arquivo_config else "do CMG"
    if n_ok == 0:
        st.warning("Nenhum .sr3 de treino encontrado. Forneça-os na página 2.")
    else:
        st.info(f"**Dados de treino:** {n_ok} cenários com .sr3 ({origem}). O deck `.dat` também é lido (POR, PERM, "
                "falhas, perfurações).")

    st.subheader("Arquitetura e local do treino", help=dica("ARQUITETURA_ROM"))
    locais = {"local": "Este computador", "colab": "Google Colab (GPU gratuita)"}
    local = st.radio("Onde treinar", list(locais), format_func=locais.get, horizontal=True, help=dica("LOCAL_TREINO"),
                     index=list(locais).index(est.estado.get("local_treino", "local")))
    if local != est.estado.get("local_treino", "local"):
        est.estado["local_treino"] = local
        est.salvar_estado()
        st.rerun()
    _parametros_treino()

    st.subheader("Executar", help="Roda a etapa 2 em segundo plano; a barra mostra o andamento e o tempo restante.")
    rom = cfg_at.get("ARQUIVO_ROM", "")
    if local == "local":
        campo("toggle", "Salvamento automático (continuar depois de uma interrupção)", "SALVAMENTO_AUTOMATICO", True)
        caminho_salvo = os.path.splitext(rom)[0] + "_autosave.pt"
        salvo = autosave_treino(rom, _mtime(caminho_salvo)) if os.path.isfile(caminho_salvo) else None

        def descrever(s):
            nome_epocas = "EPOCAS_POD" if s["arquitetura"] == "pod" else "EPOCAS"
            total = int(est.cfg.get(nome_epocas, 400 if s["arquitetura"] == "pod" else 30))
            outra = s["arquitetura"] != est.cfg.get("ARQUITETURA_ROM", "autoencoder")
            return (f"**Há um treino interrompido salvo** em {s['salvo_em'][:16].replace('T', ' ')} "
                    f"({s['arquitetura']}): {s['epoca']} de {total} épocas concluídas."
                    + (" Ele é de outra arquitetura: continuar vai recomeçar do zero." if outra else ""))

        botoes_execucao("etapa2", est.config_ativo(), salvo, "▶ Treinar o ROM",
                        "Roda a etapa 2 com os parâmetros acima.", pode=n_ok > 0, descrever_salvo=descrever)
        painel_execucao("etapa2")
        with st.expander("Como ler cada linha do log do treino"):
            st.table(pd.DataFrame(TERMOS_LOG, columns=["Trecho do log", "Significado"]), hide_index=True)
    else:
        painel_colab(est, cfg_at, n_ok, rom)

    if not os.path.isfile(rom):
        return
    _, _, pacote = carregar_pacote(rom, _mtime(rom))
    st.subheader("Modelo treinado", help="Métricas do .pt salvo; as de validação usam cenários que o treino nunca viu.")
    tipo = "POD" if pacote.get("arquitetura") == "pod" else "Autoencoder 3D"
    extra = ""
    if pacote.get("pod_energia_por_canal"):
        extra = " | energia retida: " + ", ".join(f"{p} {100 * e:.2f}%" for p, e in
                                                   zip(pacote["grid_props"], pacote["pod_energia_por_canal"]))
    st.caption(f"Arquitetura: **{tipo}** | treinado em: {pacote.get('dispositivo_treino', '?')} | "
               f"melhor época: {pacote.get('melhor_epoca', '?')}{extra}")
    m = st.columns(5)
    m[0].metric("Dimensão latente", pacote["ae_args"]["latent_dim"], help=dica("LATENT_DIM"))
    m[1].metric("Cenários de treino", len(pacote.get("ids_treino", [])), help="Cenários do DoE usados no ajuste.")
    m[2].metric("Validação cega", len(pacote.get("ids_validacao", [])), help=dica("FRACAO_VALIDACAO"))
    hd, hf = pacote.get("horizonte_dados_dias", pacote["horizonte_dias"]), pacote.get("horizonte_fisica_dias", pacote["horizonte_dias"])
    m[3].metric("Horizonte dos dados", f"{hd / 365.25:.1f} anos", help="Até o último mapa dos .sr3.")
    m[4].metric("Horizonte da física", f"{hf / 365.25:.1f} anos", help=dica("HORIZONTE_FISICA_ATE"))
    mt = pacote.get("metricas_validacao", {})
    t1, t2 = st.tabs(["📉 Convergência", "🎯 Validação cega"])
    with t1:
        grafico(gr.figura_historico(pacote["historico"]))
        fig = gr.figura_perdas_fisicas(pacote["historico"])
        if fig is not None:
            grafico(fig)
    with t2:
        escalas = pacote["ae_estado"]["escalas"].numpy()
        props = pacote["grid_props"]
        rmse_pct = 100 * np.asarray(mt.get("rmse_canais", [0] * len(props))) / escalas
        c1, c2 = st.columns(2)
        grafico(gr.figura_metricas(props, rmse_pct, "Campos 3D: RMSE (% da escala)"), onde=c1)
        grafico(gr.figura_metricas(pacote["series_nomes"], 100 * np.asarray(mt.get("erro_rel_series", [])),
                                   "Séries: erro médio (% da escala)"), onde=c2)
        st.caption(f"Inferência: {1e3 * mt.get('tempo_rom_por_passo_s', 0):.1f} ms por mapa 3D.")


@st.fragment
def _parametros_mc(pacote):
    """Parâmetros da etapa 3. Fragmento: mexer neles não redesenha os resultados."""
    c = estudo().cfg
    series = pacote["series_nomes"]
    data0 = datetime.fromisoformat(pacote["data_inicial"]).date()
    data_fim = data0 + timedelta(days=float(pacote.get("horizonte_fisica_dias", pacote["horizonte_dias"])))

    st.subheader("Parâmetros", help="Passe o mouse no ? de cada campo; o Manual detalha cada um.")
    a, b, d = st.columns(3)
    campo("number_input", "Realizações do Monte Carlo", "N_REALIZACOES_MC", 2000, onde=a, para_widget=int,
          min_value=100, max_value=100_000, step=100)
    campo("number_input", "Passo de tempo (anos)", "PASSO_TEMPO_MC_ANOS", 1.0, onde=b, para_widget=float,
          min_value=0.25, max_value=10.0, step=0.25)
    campo("number_input", "Amostras base do Sobol", "N_BASE_SOBOL", 2048, onde=d, para_widget=int,
          min_value=64, max_value=50_000, step=64)
    e1, e2, e3, e4 = st.columns(4)
    campo("date_input", "Data dos mapas 3D", "DATA_MAPAS_3D", None, onde=e1,
          para_widget=lambda v: min(max(datetime.strptime(v, "%Y-%m-%d").date(), data0), data_fim) if v else data_fim,
          para_config=lambda v: None if v == data_fim else v.isoformat(), min_value=data0, max_value=data_fim)
    campo("number_input", "Limiar de Sg da pluma", "LIMIAR_SG_PLUMA", 0.05, onde=e2, para_widget=float,
          min_value=0.0, max_value=1.0, step=0.01)
    campo("number_input", "Realizações nos critérios de pluma", "N_REALIZACOES_PLUMA", 500, onde=e3,
          para_widget=int, min_value=10, max_value=100_000, step=10)
    campo("number_input", "Realizações nos mapas 3D (0 = todas)", "N_REALIZACOES_MAPAS", 0, onde=e4,
          para_widget=lambda v: int(v or 0), para_config=lambda v: int(v) or None, min_value=0, max_value=100_000,
          step=100)

    # Estimativa de tempo: o caro é decodificar mapas 3D (critérios de pluma e mapas de percentis)
    anos = (data_fim - data0).days / 365.25
    n_inst = int(anos / float(c.get("PASSO_TEMPO_MC_ANOS", 1.0))) + 2
    n_mc = int(c.get("N_REALIZACOES_MC", 2000))
    n_pluma = min(int(c.get("N_REALIZACOES_PLUMA", 500)), n_mc) if any(
        x.get("tipo") == "pluma" for x in c.get("CRITERIOS_EXCEDENCIA", [])) else 0
    n_mapas = min(int(c.get("N_REALIZACOES_MAPAS") or n_mc), n_mc)
    t_mapa = float(pacote.get("metricas_validacao", {}).get("tempo_rom_por_passo_s", 0.04) or 0.04)
    if pacote.get("arquitetura") == "pod":
        t_mapa *= 0.2   # o Monte Carlo do POD calcula só os blocos que usa
    decodificacoes = n_inst * n_pluma + n_mapas
    st.caption(f"Estimativa: ~{_duracao(decodificacoes * t_mapa + 20)} — {decodificacoes:,} mapas 3D decodificados "
               f"({n_inst} instantes × {n_pluma} realizações nos critérios de pluma + {n_mapas} nos mapas), "
               f"~{1e3 * t_mapa:.0f} ms cada. Para acelerar: menos realizações de pluma, passo de tempo maior ou "
               "menos realizações nos mapas.".replace(",", "."))

    with st.expander("Critério do IPCC", expanded=False):
        st.caption(dica("CRITERIO_IPCC"))
        crit = dict(c.get("CRITERIO_IPCC", {}))
        i1, i2, i3, i4 = st.columns(4)
        opc_prod = [None] + series
        campo_de_dict("multiselect", "Retido (soma)", "CRITERIO_IPCC", "retido", [], onde=i1, options=series,
                      para_widget=lambda v: [s for s in (v or []) if s in series],
                      ajuda="Séries cuja soma é o CO₂ retido no reservatório (fases gás, óleo e água).")
        campo_de_dict("selectbox", "Injetado acumulado", "CRITERIO_IPCC", "injetado", series[0], onde=i2,
                      options=series, para_widget=lambda v: v if v in series else series[0],
                      ajuda="Série do CO₂ injetado acumulado.")
        campo_de_dict("selectbox", "Produzido acumulado", "CRITERIO_IPCC", "produzido", None, onde=i3,
                      options=opc_prod, para_widget=lambda v: v if v in opc_prod else None,
                      format_func=lambda v: v or "(sem produção)", ajuda="Série do CO₂ produzido acumulado (se houver).")
        campo_de_dict("number_input", "Meta de retenção", "CRITERIO_IPCC", "meta_retencao", 0.99, onde=i4,
                      para_widget=float, ajuda=dica("META_RETENCAO"), min_value=0.5, max_value=1.0, step=0.005,
                      format="%.3f")
    with st.expander("Critérios de excedência", expanded=False):
        st.caption(dica("CRITERIOS_EXCEDENCIA"))
        linhas = []
        for cr in c.get("CRITERIOS_EXCEDENCIA", []):
            zona = cr.get("zona")
            linhas.append({"Nome": cr["nome"], "Tipo": cr["tipo"], "Variável": cr.get("serie", cr.get("propriedade")),
                           "Limiar": cr["limiar"], "Sentido": cr.get("sentido", ">"),
                           "Zona": "falhas" if zona == "falhas" else
                           (f"k:{zona['camadas_k'][0]}-{zona['camadas_k'][1]}" if isinstance(zona, dict) else "")})
        exc_df = st.data_editor(
            pd.DataFrame(linhas, columns=["Nome", "Tipo", "Variável", "Limiar", "Sentido", "Zona"]),
            num_rows="dynamic", hide_index=True, width="stretch", key="ed_exc",
            column_config={"Nome": st.column_config.TextColumn(help="Nome do evento indesejado."),
                           "Tipo": st.column_config.SelectboxColumn(options=["serie", "pluma"],
                                                                    help="serie: série escalar; pluma: blocos de uma zona."),
                           "Variável": st.column_config.TextColumn(help="Série (ou fracao_perdida_ipcc) ou propriedade "
                                                                        "de malha (ex.: SG)."),
                           "Sentido": st.column_config.SelectboxColumn(options=[">", "<"],
                                                                       help="Evento = valor acima (>) ou abaixo (<) do limiar."),
                           "Limiar": st.column_config.NumberColumn(format="%.4g", help="Valor que define o evento."),
                           "Zona": st.column_config.TextColumn(help="Só pluma: 'falhas' ou 'k:1-10' (camadas K).")})
        criterios = []
        for _, r in exc_df.dropna(subset=["Nome", "Tipo", "Variável", "Limiar"]).iterrows():
            cr = {"nome": str(r["Nome"]), "tipo": r["Tipo"], "limiar": float(r["Limiar"]), "sentido": r["Sentido"] or ">"}
            if r["Tipo"] == "serie":
                cr["serie"] = str(r["Variável"])
            else:
                cr["propriedade"] = str(r["Variável"]).upper()
                zona = str(r["Zona"] or "").strip()
                m = re.fullmatch(r"k:(\d+)-(\d+)", zona)
                cr["zona"] = {"camadas_k": [int(m.group(1)), int(m.group(2))]} if m else "falhas"
            criterios.append(cr)
        salvar_se_mudou({"CRITERIOS_EXCEDENCIA": criterios})


def pagina_monte_carlo():
    est = estudo()
    st.title("4 · Monte Carlo e quantificação de risco",
             help="Etapa 3 do pipeline: milhares de cenários avaliados no ROM para quantificar o risco.")
    cfg_at = est.cfg_ativo()
    rom = cfg_at.get("ARQUIVO_ROM", "")
    if not os.path.isfile(rom):
        st.warning("Treine o ROM na página 3 antes do Monte Carlo.")
        return
    _, _, pacote = carregar_pacote(rom, _mtime(rom))
    _parametros_mc(pacote)

    st.subheader("Executar", help="Roda a etapa 3 em segundo plano; a barra mostra o andamento e o tempo restante.")
    campo("toggle", "Salvamento automático (continuar depois de uma interrupção)", "SALVAMENTO_AUTOMATICO", True)
    pasta_res = cfg_at.get("PASTA_RESULTADOS", "")
    caminho_salvo = os.path.join(pasta_res, "autosave_etapa3.pkl")
    salvo = autosave_mc(pasta_res, _mtime(caminho_salvo)) if os.path.isfile(caminho_salvo) else None
    nomes_secoes = {"3.3_parcial": "excedência", "3.5": "mapas 3D"}
    botoes_execucao("etapa3", est.config_ativo(), salvo, "▶ Rodar Monte Carlo", "Roda a etapa 3 com os parâmetros acima.",
                    descrever_salvo=lambda s: f"**Há um Monte Carlo interrompido salvo** em "
                                              f"{s['salvo_em'][:16].replace('T', ' ')} (partes já feitas: "
                                              f"{', '.join(nomes_secoes.get(x, x) for x in s['secoes']) or 'nenhuma'}). "
                                              "Ele só é retomado com o mesmo ROM e os mesmos parâmetros.")
    painel_execucao("etapa3")

    xlsx = os.path.join(pasta_res, "resultados_risco_rom.xlsx")
    if not os.path.isfile(xlsx):
        return
    crit = cfg_at.get("CRITERIO_IPCC", {})
    st.subheader("Resultados", help="Lidos de resultados_risco_rom.xlsx e dos mapas .npz da pasta de resultados.")
    mt = _mtime(xlsx)
    abas = pd.ExcelFile(xlsx).sheet_names
    t_series, t_ipcc, t_exc, t_imp, t_mapas = st.tabs(["📈 Séries P10/P50/P90", "🌍 IPCC", "⚠️ Excedência",
                                                       "🏆 Importância (Sobol)", "🧊 Mapas 3D de risco"])
    with t_series:
        df = ler_excel(xlsx, "Series_P10_P50_P90", mt)
        serie = st.selectbox("Série", df["Serie"].unique().tolist(),
                             help="P10/P50/P90 = percentis 10/50/90 das realizações em cada instante.")
        grafico(gr.figura_leque(df[df["Serie"] == serie], serie, "mol"))
        with st.expander("Ver a tabela"):
            st.dataframe(df[df["Serie"] == serie], width="stretch", hide_index=True, height=300)
    with t_ipcc:
        if "IPCC" in abas:
            df = ler_excel(xlsx, "IPCC", mt)
            grafico(gr.figura_ipcc(df, float(crit.get("meta_retencao", 0.99))))
            fim = df.iloc[-1]
            k1, k2, k3 = st.columns(3)
            k1.metric("Retenção P50 no fim", f"{fim['Retencao_P50']:.3%}", help="Mediana da retenção no último instante.")
            k2.metric("P(atende a meta) no fim", f"{fim['Prob_Atende_Meta']:.1%}",
                      help="Fração das realizações com retenção ≥ meta no último instante.")
            k3.metric("Fração perdida média", f"{fim['Fracao_Perdida_Media']:.3%}", help="Média de 1 − retenção.")
            st.caption("Com o setor FIELD o modelo é fechado e a retenção tende a 100%. Para medir perda real, defina "
                       "no deck um *SECTOR só com a formação de armazenamento e use-o em 'Retido'.")
        else:
            st.info("IPCC não calculado: confira o critério (as séries precisam estar no ROM).")
    with t_exc:
        df = ler_excel(xlsx, "Excedencia", mt)
        if len(df):
            grafico(gr.figura_excedencia(df))
        else:
            st.info("Nenhum critério de excedência avaliado.")
    with t_imp:
        df = ler_excel(xlsx, "Importancia_Final", mt)
        saida = st.selectbox("Saída", df["Saida"].unique().tolist(),
                             help="Grandeza cuja variância é decomposta entre as incertezas.")
        grafico(gr.figura_sobol(df, saida))
        dft = ler_excel(xlsx, "Importancia_Tempo", mt)
        grafico(gr.figura_sobol_tempo(dft, saida))
        st.caption("ST = fração da variância da saída explicada pela incerteza incluindo interações; "
                   "S1 = só o efeito direto.")
    with t_mapas:
        mapas_risco(pacote, pasta_res, "mc")
    with open(xlsx, "rb") as f:
        st.download_button("⬇️ Baixar todos os resultados (Excel)", f.read(), file_name="resultados_risco_rom.xlsx",
                           help="Todas as abas: séries, IPCC, excedência, importância e incertezas.")


def mapas_risco(pacote, pasta_res, chave):
    arquivos = sorted(f for f in os.listdir(pasta_res) if f.endswith(".npz")) if os.path.isdir(pasta_res) else []
    if not arquivos:
        st.info("Nenhum mapa de risco (.npz) gerado ainda.")
        return
    arq = st.selectbox("Arquivo de mapas", arquivos, key=f"{chave}_npz",
                       help="Um arquivo por data: P10/P50/P90 de cada propriedade por bloco e P(Sg > limiar).")
    dados = np.load(os.path.join(pasta_res, arq))
    campos = {k: dados[k] for k in dados.files if k != "mascara_ativa"}
    geo = ri.geometria_do_pacote(pacote)
    inicial = next((k for k in campos if k.startswith("Prob_")), None)
    visualizador(geo, campos, f"{chave}_mapa", f"Mapas de risco — {arq}", inicial)


def pagina_visualizador():
    est = estudo()
    st.title("🧊 Visualizador 3D do reservatório",
             help="Cada ponto é o centro de um bloco ativo, colorido pela grandeza escolhida.")
    st.caption("Reconstrução leve do modelo: cada ponto é o centro de um bloco ativo, colorido pela grandeza escolhida.")
    deck, erro = deck_atual()
    cfg_at = est.cfg_ativo()
    rom = cfg_at.get("ARQUIVO_ROM", "")
    opcoes = ["Geologia do deck (estático)", "Resultado de um .sr3", "Previsão do ROM (e se...?)", "Mapas do Monte Carlo"]
    fonte = st.radio("O que visualizar", opcoes, horizontal=True, help=dica("VIS_FONTE"))

    if fonte == opcoes[0]:
        if deck is None:
            st.warning(f"Informe um deck .dat válido na página 1 ({erro}).")
            return
        arrays = carregar_arrays(deck.caminho, _mtime(deck.caminho))
        geo = geometria_para(cfg_at, deck)
        visualizador(geo, ri.campos_estaticos(deck, arrays), "estatico", f"Geologia de {os.path.basename(deck.caminho)}")

    elif fonte == opcoes[1]:
        if deck is None:
            st.warning("Informe o deck .dat na página 1 (para conhecer a malha).")
            return
        candidatos = []
        tabela = situacao_sr3(cfg_at)
        if tabela is not None:
            candidatos += tabela.loc[tabela["Encontrado"], "Arquivo"].tolist()
        candidatos += ri.sr3_candidatos_molde(os.path.dirname(deck.caminho))
        outro = st.text_input("...ou o caminho de outro .sr3", help="Qualquer .sr3 da mesma malha do deck.")
        if outro and os.path.isfile(outro):
            candidatos.insert(0, outro)
        if not candidatos:
            st.info("Nenhum .sr3 encontrado.")
            return
        caminho = st.selectbox(".sr3", candidatos, format_func=os.path.basename, help="Arquivo a visualizar.")
        try:
            leitor, props, _, datas = resumo_sr3(caminho, deck.ni, deck.nj, deck.nk, _mtime(caminho))
        except Exception as e:
            st.error(f"Não foi possível ler: {e}")
            return
        if not props:
            st.error("Este .sr3 não tem mapas de malha (*OUTSRF *GRID). Mostrando só a malha ativa.")
            geo = geometria_sr3(caminho, deck.ni, deck.nj, deck.nk, _mtime(caminho))
            visualizador(geo, {"Profundidade (m)": geo["z"]}, "sr3_vazio")
            return
        prop0 = list(props)[0]
        passo = st.select_slider("Instante", props[prop0], value=props[prop0][-1],
                                 format_func=lambda p: f"{datas[p]:%d/%m/%Y}", help="Instante com mapas gravados.")
        disponiveis = tuple(p for p in props if passo in props[p])
        geo = geometria_sr3(caminho, deck.ni, deck.nj, deck.nk, _mtime(caminho))
        campos = campos_sr3(caminho, deck.ni, deck.nj, deck.nk, disponiveis, passo, _mtime(caminho))
        visualizador(geo, campos, "sr3", f"{os.path.basename(caminho)} em {datas[passo]:%d/%m/%Y}")

    elif fonte == opcoes[2]:
        if not os.path.isfile(rom):
            st.warning("Treine o ROM na página 3.")
            return
        previsao_rom(rom)

    else:
        if not os.path.isfile(rom):
            st.warning("Treine o ROM e rode o Monte Carlo.")
            return
        _, _, pacote = carregar_pacote(rom, _mtime(rom))
        mapas_risco(pacote, cfg_at.get("PASTA_RESULTADOS", ""), "vis")


def previsao_rom(rom):
    """Escolha as incertezas e a data: o ROM reconstrói o reservatório em milissegundos."""
    import torch
    from rom_amostragem import NormalizadorEntradas
    model_ae, surrogate, pacote = carregar_pacote(rom, _mtime(rom))
    cfg_inc = pacote["config_incertezas"]
    st.markdown("Mova os controles: o ROM recalcula **todos os blocos** do reservatório na hora.")
    valores = []
    cols = st.columns(3)
    for n, (nome, spec) in enumerate(cfg_inc.items()):
        col = cols[n % 3]
        dist = spec["dist"]
        ajuda = f"Valor da incerteza {nome} ({dist}) neste cenário."
        if dist == "loguniform":
            lo, hi = np.log10(spec["low"]), np.log10(spec["high"])
            x = col.slider(f"{nome} (log10)", float(lo), float(hi), float((lo + hi) / 2), key=f"rom_{nome}", help=ajuda)
            col.caption(f"{nome} = {10 ** x:.4g}")
            valores.append(10 ** x)
        elif dist == "discrete":
            valores.append(col.select_slider(nome, spec["values"], key=f"rom_{nome}", help=ajuda))
        else:
            lo = spec.get("low", spec.get("mean", 0) - 3 * spec.get("std", 1))
            hi = spec.get("high", spec.get("mean", 0) + 3 * spec.get("std", 1))
            padrao = spec.get("mode", spec.get("mean", (lo + hi) / 2))
            valores.append(col.slider(nome, float(lo), float(hi), float(padrao), key=f"rom_{nome}", help=ajuda))
    data0 = datetime.fromisoformat(pacote["data_inicial"]).date()
    hd = float(pacote.get("horizonte_dados_dias", pacote["horizonte_dias"]))
    hf = float(pacote.get("horizonte_fisica_dias", hd))
    hn = float(pacote.get("horizonte_normalizacao_dias", hd))
    quando = st.slider("Data", data0, data0 + timedelta(days=hf), data0 + timedelta(days=hd), format="DD/MM/YYYY",
                       help=dica("ROM_DATA"))
    dias = (quando - data0).days
    if dias > hd:
        st.warning("Data depois do fim das simulações: previsão restringida só pela física (extrapolação).")

    params = NormalizadorEntradas(cfg_inc).normalizar(torch.tensor([valores], dtype=torch.float32))
    with torch.no_grad():
        z = surrogate(params, torch.tensor([[dias / hn]], dtype=torch.float32))
        campos_t = model_ae.para_fisico(model_ae.decode(z, pacote["mascara_ativa"].float()))[0].numpy()
        tempos = np.linspace(0, hf, 120)
        zs = surrogate(params.expand(len(tempos), -1), torch.tensor(tempos / hn, dtype=torch.float32).view(-1, 1))
        series = model_ae.series_para_fisico(model_ae.special_head(zs)).numpy()
    campos = {p: campos_t[c] for c, p in enumerate(pacote["grid_props"])}
    geo = ri.geometria_do_pacote(pacote)
    visualizador(geo, campos, "rom", f"Previsão do ROM em {quando:%d/%m/%Y}")
    with st.expander("📈 Séries escalares deste cenário"):
        datas = [data0 + timedelta(days=float(t)) for t in tempos]
        fig = gr.figura_series_sr3(datas, {n: series[:, s] for s, n in enumerate(pacote["series_nomes"])})
        fig.add_vline(x=quando, line_dash="dot")
        if hf > hd:
            fig.add_vrect(x0=data0 + timedelta(days=hd), x1=data0 + timedelta(days=hf), fillcolor=gr.COR_EXTRAPOLADO,
                          line_width=0)
        grafico(fig)


# ==============================================================================
# BARRA LATERAL E NAVEGAÇÃO
# ==============================================================================

def barra_lateral():
    padrao = ri.ler_config(ri.CONFIG_PADRAO).get("PASTA_DOE", os.path.join(ri.PASTA_PROJETO, "estudo_rom"))
    st.sidebar.markdown("### 📁 Estudo")
    pasta = st.sidebar.text_input("Pasta de trabalho do estudo", st.session_state.get("pasta_estudo", padrao),
                                  help=dica("PASTA_ESTUDO"))
    if pasta != st.session_state.get("pasta_estudo") or "estudo" not in st.session_state:
        try:
            st.session_state["estudo"] = ri.Estudo(pasta)
            st.session_state["pasta_estudo"] = pasta
            st.session_state.pop("tabela_inc_base", None)
            limpar_campos()
        except Exception as e:
            st.sidebar.error(f"Não foi possível abrir/criar a pasta: {e}")
            st.stop()
    est = estudo()
    st.sidebar.caption(f"Config: `{est.config_ativo()}`")
    cfg_at = est.cfg_ativo()
    tabela = situacao_sr3(cfg_at)
    itens = [
        ("Plano do DoE", os.path.isfile(est.cfg.get("ARQUIVO_PLANO_DOE", ""))),
        (f".sr3 ({'sintéticos' if est.config_ativo() != est.arquivo_config else 'CMG'})",
         tabela is not None and bool(tabela["Encontrado"].any())),
        ("ROM treinado", os.path.isfile(cfg_at.get("ARQUIVO_ROM", ""))),
        ("Monte Carlo", os.path.isfile(os.path.join(cfg_at.get("PASTA_RESULTADOS", ""), "resultados_risco_rom.xlsx"))),
    ]
    st.sidebar.markdown("\n".join(f"- {'✅' if ok else '⬜'} {nome}" for nome, ok in itens))
    ativa = next((k for k, e in st.session_state.get("execucoes", {}).items() if e.ativa()), None)
    if ativa is None:
        externa = ri.execucao_registrada()
        ativa = externa and f"{externa.chave} (iniciada em outra aba)"
    if ativa:
        st.sidebar.warning(f"⏳ Executando: {ativa}")


def pagina_manual():
    manual_rom.pagina_manual()


def main():
    barra_lateral()
    paginas = st.navigation({
        "Início": [st.Page(pagina_inicio, title="Arquivos e visão geral", icon="🏠", default=True)],
        "Etapas": [st.Page(pagina_doe, title="1 · Planejamento (DoE)", icon="🎲", url_path="doe"),
                   st.Page(pagina_sr3, title="2 · Resultados (.sr3)", icon="🏭", url_path="sr3"),
                   st.Page(pagina_treino, title="3 · Treinamento", icon="🧠", url_path="treino"),
                   st.Page(pagina_monte_carlo, title="4 · Monte Carlo e risco", icon="📊", url_path="risco")],
        "Visualização": [st.Page(pagina_visualizador, title="Visualizador 3D", icon="🧊", url_path="visualizador")],
        "Ajuda": [st.Page(pagina_manual, title="Manual", icon="📘", url_path="manual")],
    })
    paginas.run()


if __name__ == "__main__":
    main()
