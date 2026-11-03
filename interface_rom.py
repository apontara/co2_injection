"""
INTERFACE GRÁFICA DO ROM (Streamlit)

Abrir:  duplo clique em iniciar_interface.bat
   ou:  .venv\\Scripts\\python.exe -m streamlit run interface_rom.py

Cada etapa roda o MESMO script do terminal (etapa1/2/3, gerar_sr3_sinteticos) em segundo plano,
com o config gerado pela interface (config_estudo_gui.py na pasta do estudo).
"""

import os
import re
from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd
import streamlit as st

import rom_graficos as gr
import rom_interface as ri

st.set_page_config(page_title="ROM CO2 · CMG GEM", page_icon="🛢️", layout="wide")

PROPRIEDADES_CONHECIDAS = ["PRES", "SG", "SO", "SW", "DENG", "DENO", "DENW", "KRG", "KRO", "KRW",
                           "VISG", "VISO", "VISW", "Y_CO2", "X_CO2", "W_CO2", "POROS", "PH", "DPORMNR"]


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


@st.cache_resource(show_spinner="Carregando o ROM treinado...")
def carregar_pacote(caminho, _mtime):
    from rom_modelo import carregar_rom
    return carregar_rom(caminho)


@st.cache_data(show_spinner=False)
def ler_excel(caminho, aba, _mtime):
    return pd.read_excel(caminho, sheet_name=aba)


@st.cache_resource(show_spinner="Montando a geometria da malha...")
def geometria_sr3(caminho, ni, nj, nk, _mtime):
    return ri.geometria_de_sr3(caminho, ni, nj, nk)


@st.cache_resource(show_spinner=False)
def resumo_sr3(caminho, ni, nj, nk, _mtime):
    return ri.resumo_sr3(caminho, ni, nj, nk)


@st.cache_data(show_spinner="Lendo mapas do .sr3...")
def campos_sr3(caminho, ni, nj, nk, propriedades, passo, _mtime):
    return ri.ler_campos_sr3(caminho, ni, nj, nk, list(propriedades), passo)


# ==============================================================================
# ESTUDO, DECK E EXECUÇÕES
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
        st.toast("Configuração salva: " + ", ".join(mudou), icon="💾")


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


@st.fragment(run_every=2.0)
def _painel_ativo(chave):
    ex = st.session_state["execucoes"][chave]
    texto = ri.ler_log(ex.log)
    if not ex.ativa():
        st.rerun()  # terminou: recarrega a página inteira para mostrar os resultados
    frac, rotulo = ri.progresso_log(texto, chave)
    decorrido = datetime.now() - ex.inicio
    st.progress(min(max(frac, 0.0), 1.0), text=f"⏳ Executando — {rotulo} — {str(decorrido).split('.')[0]}")
    st.code("".join(texto.splitlines(keepends=True)[-40:]) or "(iniciando...)", language=None, height=320)
    if st.button("⏹ Parar execução", key=f"parar_{chave}"):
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
    texto = ri.ler_log(caminho_log, 2000)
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
    prop = c1.selectbox("Propriedade por bloco", nomes,
                        index=nomes.index(propriedade_inicial) if propriedade_inicial in nomes else 0, key=f"{chave}_prop")
    escala = c2.selectbox("Cores", gr.ESCALAS, key=f"{chave}_escala")
    exagero = c3.slider("Exagero vertical", 1.0, 50.0, 5.0, 1.0, key=f"{chave}_exagero")
    max_pontos = c4.select_slider("Máx. de blocos no 3D", [5_000, 20_000, 40_000, 60_000, 100_000, 200_000],
                                  value=60_000, key=f"{chave}_max")
    valores = np.asarray(campos[prop], dtype=np.float32)
    ativo = geo["ativo"] & np.isfinite(valores)
    if not ativo.any():
        st.warning(f"'{prop}' não tem valores nos blocos ativos.")
        return
    vmin, vmax = float(np.nanmin(valores[ativo])), float(np.nanmax(valores[ativo]))
    nk = valores.shape[2]
    c5, c6 = st.columns(2)
    k_faixa = c5.slider("Camadas K exibidas", 1, nk, (1, nk), key=f"{chave}_k")
    if vmax > vmin:
        faixa = c6.slider(f"Mostrar blocos com {prop} entre", vmin, vmax, (vmin, vmax), key=f"{chave}_faixa_{prop}")
    else:
        faixa = (vmin, vmax)
        c6.caption(f"{prop} é constante ({vmin:.4g}) em todos os blocos ativos.")
    selecao = gr.selecionar_blocos(geo, valores, k_faixa, faixa[0], faixa[1])
    cores = gr.faixa_padrao(valores, selecao) if selecao.any() else (vmin, vmax)

    m1, m2, m3, m4, m5 = st.columns(5)
    sel_vals = valores[selecao]
    m1.metric("Blocos ativos", f"{int(ativo.sum()):,}".replace(",", "."))
    m2.metric("Blocos selecionados", f"{int(selecao.sum()):,}".replace(",", "."))
    m3.metric("Mínimo", f"{sel_vals.min():.4g}" if sel_vals.size else "-")
    m4.metric("Média", f"{sel_vals.mean():.4g}" if sel_vals.size else "-")
    m5.metric("Máximo", f"{sel_vals.max():.4g}" if sel_vals.size else "-")

    aba3d, abacorte, abahist, abatab = st.tabs(["🧊 Reservatório 3D", "✂️ Cortes I / J / K", "📊 Histograma", "🔢 Blocos"])
    with aba3d:
        fig, n_mostrados, n_sel = gr.figura_3d(geo, valores, prop, cores, selecao, max_pontos, exagero, escala)
        if n_sel > n_mostrados:
            st.caption(f"Exibindo {n_mostrados:,} de {n_sel:,} blocos (amostra aleatória). Aumente o limite ou "
                       "filtre por camada/valor para ver todos.".replace(",", "."))
        st.plotly_chart(fig, width="stretch", key=f"{chave}_fig3d")
        st.caption(f"Coordenadas: {geo.get('fonte', '')}. Passe o mouse sobre um bloco para ver I, J, K e o valor.")
    with abacorte:
        ni, nj, _ = valores.shape
        e1, e2 = st.columns([1, 3])
        eixo = e1.radio("Corte", ["K", "J", "I"], horizontal=True, key=f"{chave}_eixo",
                        help="K = mapa em planta; J e I = seções verticais")
        n_eixo = {"K": nk, "J": nj, "I": ni}[eixo]
        indice = e2.slider(f"Índice {eixo}", 1, n_eixo, max(1, n_eixo // 2), key=f"{chave}_idx_{eixo}")
        st.plotly_chart(gr.figura_corte(valores, geo["ativo"], eixo, indice, prop, cores, escala),
                        width="stretch", key=f"{chave}_figcorte")
    with abahist:
        st.plotly_chart(gr.figura_histograma(valores, selecao, prop), width="stretch", key=f"{chave}_hist")
    with abatab:
        idx = np.flatnonzero(selecao)
        i, j, k = np.unravel_index(idx, valores.shape)
        tabela = pd.DataFrame({"I": i + 1, "J": j + 1, "K": k + 1,
                               "X (m)": geo["x"].ravel()[idx], "Y (m)": geo["y"].ravel()[idx],
                               "Profundidade (m)": geo["z"].ravel()[idx]})
        for nome, arr in campos.items():
            tabela[nome] = np.asarray(arr).ravel()[idx]
        st.dataframe(tabela.head(2000), width="stretch", hide_index=True)
        st.download_button("⬇️ Baixar todos os blocos selecionados (CSV)", tabela.to_csv(index=False).encode("utf-8"),
                           file_name=f"blocos_{prop}.csv", mime="text/csv", key=f"{chave}_csv")


def geometria_para(cfg_at, deck):
    """Geometria real de um .sr3 do estudo (ou da pasta do deck); senão malha regular."""
    candidatos = []
    st_sr3 = ri.status_sr3(cfg_at)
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
        "Esta interface conduz as **três etapas** do ROM híbrido (Autoencoder 3D + Surrogate + PINN) "
        "e mostra todos os resultados na tela. Siga as páginas do menu à esquerda, em ordem:")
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

    st.subheader("📋 Arquivos que você precisa fornecer")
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
    st.title("1 · Planejamento do DoE (Hipercubo Latino)")
    st.info("**Você fornece:** o deck de entrada `.dat` e todos os seus `*INCLUDE`. "
            "**A interface gera:** o plano em Excel e um `.dat` pronto para o CMG por cenário.")

    st.subheader("Deck de entrada (.dat)")
    modo = st.radio("Como fornecer o deck", ["Caminho no computador", "Enviar arquivos (.dat + .inc)"],
                    horizontal=True, key="doe_modo")
    if modo == "Caminho no computador":
        caminho = st.text_input("Caminho completo do .dat", est.cfg.get("DECK_BASE", ""), key="doe_caminho")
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
                                    type=["dat", "inc", "txt"], key="doe_upload")
        if arquivos and st.button("📥 Usar os arquivos enviados"):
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
    m[0].metric("Malha", f"{deck.ni} × {deck.nj} × {deck.nk}")
    m[1].metric("Falhas (TRANSF)", len(deck.falhas))
    m[2].metric("Injetores", len(deck.injetores))
    m[3].metric("Poços com PERF", len(deck.perforacoes))
    m[4].metric("Horizonte do deck", f"{deck.horizonte_dias / 365.25:.1f} anos")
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
    st.subheader("Incertezas")
    st.markdown("Marque **Usar** nas incertezas que entram no estudo e ajuste a distribuição. "
                "A tabela já traz o que foi encontrado no deck: cada falha do `TRANSF`, multiplicadores de "
                "POR/PERM e a taxa de injeção. Você pode acrescentar linhas.")
    if "tabela_inc_base" not in st.session_state:
        st.session_state["tabela_inc_base"] = ri.sugerir_incertezas(deck, est.cfg.get("CONFIG_INCERTEZAS"))
    if st.button("↺ Restaurar sugestões do deck"):
        st.session_state["tabela_inc_base"] = ri.sugerir_incertezas(deck, {})
        st.session_state.pop("tabela_inc", None)
        st.rerun()
    tabela = st.data_editor(
        st.session_state["tabela_inc_base"], key="tabela_inc", num_rows="dynamic", hide_index=True,
        width="stretch",
        column_config={
            "Usar": st.column_config.CheckboxColumn(default=True),
            "Tipo": st.column_config.SelectboxColumn(options=ri.TIPOS_APLICACAO, required=True,
                                                     help="transf = multiplicador de falha; mult_array = *MOD; "
                                                          "taxa_injecao = escala as metas dos injetores"),
            "Alvo": st.column_config.TextColumn(help="Nome da falha no TRANSF, arrays (POR / PERMI, PERMJ, PERMK) "
                                                     "ou controles dos injetores (STG, STW)"),
            "Distribuicao": st.column_config.SelectboxColumn(options=ri.DISTRIBUICOES, required=True),
            "low": st.column_config.NumberColumn(format="%.4g"), "high": st.column_config.NumberColumn(format="%.4g"),
            "mode": st.column_config.NumberColumn(format="%.4g"), "mean": st.column_config.NumberColumn(format="%.4g"),
            "std": st.column_config.NumberColumn(format="%.4g"),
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
                cols[n % len(cols)].plotly_chart(gr._layout(fig, 240), width="stretch", key=f"prev_{nome}")

    # ------------------------------------------------------------------ opções do DoE
    st.subheader("Opções do planejamento")
    a, b, c = st.columns(3)
    complexidade = a.selectbox("Complexidade do DoE", ["minimo", "padrao", "alta_nao_linearidade"],
                               index=["minimo", "padrao", "alta_nao_linearidade"].index(est.cfg.get("COMPLEXIDADE_DOE", "padrao")),
                               help="Simulações de treino por incerteza: 5, 10 ou 15")
    frac_val = b.slider("Fração de validação cega", 0.1, 0.4, float(est.cfg.get("FRACAO_VALIDACAO", 0.2)), 0.05)
    semente = c.number_input("Semente aleatória", 0, 10_000, int(est.cfg.get("SEMENTE", 42)))
    fator = {"minimo": 5, "padrao": 10, "alta_nao_linearidade": 15}[complexidade]
    d = max(len(config_inc), 1)
    n_treino = d * fator
    n_val = max(5, int(np.ceil(frac_val * n_treino)))
    st.success(f"**{n_treino + n_val} simulações no CMG**: {n_treino} de treino + {n_val} de validação cega "
               f"({d} incertezas × {fator}).")

    atuais = [p for p in est.cfg.get("PROPRIEDADES_MALHA", []) if p not in PROPRIEDADES_CONHECIDAS]
    props = st.multiselect("Mapas de malha que o CMG deve gravar (*OUTSRF *GRID) e o ROM vai aprender",
                           PROPRIEDADES_CONHECIDAS + atuais, default=est.cfg.get("PROPRIEDADES_MALHA", ["PRES", "SG", "SO", "SW"]),
                           help="DEN*, KR*, VIS* e Y/X/W_CO2 deixam a PINN mais completa (arquivos .sr3 maiores).")
    e1, e2, e3 = st.columns(3)
    estender = e1.toggle("Estender o horizonte das simulações", value=bool(est.cfg.get("ESTENDER_HORIZONTE_ATE")))
    ate = est.cfg.get("ESTENDER_HORIZONTE_ATE")
    if estender:
        padrao = datetime.strptime(ate, "%Y-%m-%d").date() if ate else date(2100, 1, 1)
        ate = e2.date_input("Até", padrao, min_value=deck.data_final.date() if deck.data_final else None,
                            max_value=date(2500, 1, 1)).isoformat()
        passo = e3.number_input("Passo dos DATE extras (anos)", 0.25, 10.0, float(est.cfg.get("PASSO_EXTENSAO_ANOS", 1)), 0.25)
    else:
        ate, passo = None, est.cfg.get("PASSO_EXTENSAO_ANOS", 1)
    if props:
        salvar_se_mudou({"COMPLEXIDADE_DOE": complexidade, "FRACAO_VALIDACAO": float(frac_val), "SEMENTE": int(semente),
                         "PROPRIEDADES_MALHA": props, "ESTENDER_HORIZONTE_ATE": ate, "PASSO_EXTENSAO_ANOS": passo})
    else:
        st.error("Escolha ao menos uma propriedade de malha.")

    # ------------------------------------------------------------------ execução
    st.subheader("Gerar")
    pode = not erros and bool(props) and not faltando and not executando_algo()
    if st.button("▶ Gerar plano do DoE e os decks .dat", type="primary", disabled=not pode):
        iniciar_execucao("etapa1", est.arquivo_config)
    painel_execucao("etapa1")

    # ------------------------------------------------------------------ resultados
    plano_path = est.cfg.get("ARQUIVO_PLANO_DOE", "")
    if os.path.isfile(plano_path):
        st.subheader("Plano gerado")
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
                st.plotly_chart(gr.figura_doe_matriz(vis, eixos), width="stretch")
            else:
                st.info("A matriz de dispersão precisa de 2 ou mais incertezas.")
        with t2:
            nome = st.selectbox("Incerteza", nomes) if nomes else None
            if nome:
                log = est.cfg["CONFIG_INCERTEZAS"].get(nome, {}).get("dist") == "loguniform"
                st.plotly_chart(gr.figura_doe_histograma(plano, nome, log), width="stretch")
        with t3:
            st.dataframe(plano, width="stretch", hide_index=True)
            with open(plano_path, "rb") as f:
                st.download_button("⬇️ Baixar o plano (Excel)", f.read(), file_name=os.path.basename(plano_path))
        st.info(f"**Próximo passo:** rode no CMG GEM cada `SIM_XXXX.dat` dentro da própria pasta em `{est.pasta}` "
                "(teste antes um cenário) ou gere `.sr3` sintéticos na página 2.")


def pagina_sr3():
    est = estudo()
    st.title("2 · Resultados de alta fidelidade (.sr3)")
    if not os.path.isfile(est.cfg.get("ARQUIVO_PLANO_DOE", "")):
        st.warning("Gere primeiro o plano do DoE na página 1.")
        return
    fonte = st.radio("De onde vêm os .sr3 usados no treino?",
                     ["cmg", "sintetico"], index=0 if est.estado.get("fonte_sr3") != "sintetico" else 1, horizontal=True,
                     format_func=lambda v: {"cmg": "🏭 Do CMG (eu rodo os decks e envio os .sr3)",
                                            "sintetico": "🧪 Sintéticos (testar a interface sem o CMG)"}[v])
    if fonte != est.estado.get("fonte_sr3"):
        est.estado["fonte_sr3"] = fonte
        est.salvar_estado()
        st.rerun()

    if fonte == "cmg":
        st.info("**Você fornece:** o `.sr3` de cada cenário. Rode cada `SIM_XXXX.dat` no CMG dentro da própria pasta "
                f"(`{est.pasta}\\SIM_XXXX\\`) — o `.sr3` já sai no lugar certo — ou envie os arquivos aqui.")
        envios = st.file_uploader("Enviar .sr3 (o nome precisa conter o ID, ex.: SIM_0007.sr3)", type=["sr3"],
                                  accept_multiple_files=True)
        if envios and st.button("📥 Guardar os .sr3 enviados"):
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
        deck, _ = deck_atual()
        moldes = ri.sr3_candidatos_molde(os.path.dirname(est.cfg.get("DECK_BASE", "")))
        a, b, c = st.columns(3)
        molde = a.selectbox("Molde de geometria (.sr3 real do mesmo deck)", ["(nenhum: malha regular)"] + moldes,
                            index=1 if moldes else 0, format_func=lambda p: os.path.basename(p) if os.sep in p else p,
                            help="Usa a máscara de blocos ativos e a geometria reais.")
        passos = b.slider("Passos de tempo com mapas", 5, 80, 25)
        apenas = c.number_input("Gerar só N cenários de treino (0 = todos)", 0, 1000, 0)
        sobrescrever = st.checkbox("Regravar sintéticos já existentes")
        args = ["--max-passos", str(passos)]
        if molde in moldes:
            args += ["--modelo-sr3", molde]
        if apenas:
            args += ["--apenas", str(apenas)]
        if sobrescrever:
            args.append("--sobrescrever")
        if st.button("▶ Gerar .sr3 sintéticos", type="primary", disabled=executando_algo()):
            iniciar_execucao("sinteticos", est.arquivo_config, args)
        painel_execucao("sinteticos")

    cfg_at = est.cfg_ativo() if fonte == "sintetico" else est.cfg
    tabela = ri.status_sr3(cfg_at)
    if tabela is None:
        return
    n_ok = int(tabela["Encontrado"].sum())
    st.subheader(f"Situação dos .sr3: {n_ok} de {len(tabela)} encontrados")
    st.progress(n_ok / max(len(tabela), 1))
    st.dataframe(tabela.assign(Encontrado=tabela["Encontrado"].map({True: "✅", False: "❌ falta"})),
                 width="stretch", hide_index=True, height=240)

    encontrados = tabela.loc[tabela["Encontrado"]]
    if encontrados.empty:
        return
    st.subheader("🔍 Inspecionar um .sr3")
    deck, _ = deck_atual()
    if deck is None:
        return
    sid = st.selectbox("Cenário", encontrados["ID_Simulacao"].tolist())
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
            grupo = g1.selectbox("Grupo", list(series))
            variaveis, origens = series[grupo]
            origem = g2.selectbox("Origem", origens)
            escolhidas = g3.multiselect("Variáveis", variaveis, default=variaveis[:1])
            if escolhidas:
                curvas, dias = {}, None
                for v in escolhidas:
                    dias, val = leitor.serie(grupo, origem, v)
                    curvas[v] = val
                d0 = datas[min(datas)]
                st.plotly_chart(gr.figura_series_sr3([d0 + timedelta(days=float(x)) for x in dias], curvas,
                                                     f"{grupo} · {origem}"), width="stretch")
    with ab2:
        if props:
            prop0 = list(props)[0]
            passo = st.select_slider("Instante", props[prop0], value=props[prop0][-1],
                                     format_func=lambda p: f"{datas[p]:%d/%m/%Y}")
            disponiveis = tuple(p for p in props if passo in props[p] and p != "GRID")
            geo = geometria_sr3(caminho, deck.ni, deck.nj, deck.nk, _mtime(caminho))
            campos = campos_sr3(caminho, deck.ni, deck.nj, deck.nk, disponiveis, passo, _mtime(caminho))
            visualizador(geo, campos, f"sr3_{sid}", f"{sid} em {datas[passo]:%d/%m/%Y}")


@st.cache_resource(show_spinner=False)
def info_gpu():
    import torch
    return torch.cuda.get_device_name(0) if torch.cuda.is_available() else None


def painel_colab(est, cfg_at, n_ok, rom):
    pasta = os.path.join(cfg_at.get("PASTA_DOE", est.pasta), "colab")
    arquivo_zip = os.path.join(pasta, "pacote_rom_colab.zip")
    st.markdown("**Treinar no Google Colab**\n"
                "1. Gere o pacote: código, deck, plano do DoE e os `.sr3` só com as propriedades usadas no treino.\n"
                "2. Envie `pacote_rom_colab.zip` para a pasta raiz do seu Google Drive.\n"
                "3. No Colab: *Arquivo → Fazer upload de notebook* → `treinar_rom_colab.ipynb` (na mesma pasta do "
                "pacote); *Ambiente de execução → Alterar o tipo de ambiente de execução → GPU*; execute as células.\n"
                "4. Carregue abaixo o `.pt` que o notebook baixar e siga para o Monte Carlo.")
    if st.button("📦 Gerar pacote para o Colab", type="primary", disabled=n_ok == 0 or executando_algo()):
        iniciar_execucao("colab", est.config_ativo())
    painel_execucao("colab")
    if os.path.isfile(arquivo_zip):
        st.caption(f"Pacote: `{arquivo_zip}` ({os.path.getsize(arquivo_zip) / 1e9:.2f} GB, gerado em "
                   f"{datetime.fromtimestamp(_mtime(arquivo_zip)):%d/%m/%Y %H:%M}); o notebook está na mesma pasta.")
    enviado = st.file_uploader("ROM treinado no Colab (.pt)", type=["pt"])
    if enviado is not None and st.button("Usar este ROM"):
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


def pagina_treino():
    est = estudo()
    st.title("3 · Treinamento do ROM (dados + física)")
    cfg_at = est.cfg_ativo()
    tabela = ri.status_sr3(cfg_at)
    n_ok = 0 if tabela is None else int((tabela["Encontrado"] & (tabela["Conjunto"] == "TREINO")).sum())
    origem = "sintéticos" if est.config_ativo() != est.arquivo_config else "do CMG"
    if n_ok == 0:
        st.warning("Nenhum .sr3 de treino encontrado. Forneça-os na página 2.")
    else:
        st.info(f"**Dados de treino:** {n_ok} cenários com .sr3 ({origem}). O deck `.dat` também é lido (POR, PERM, "
                "falhas, perfurações).")

    c = est.cfg
    st.subheader("Arquitetura e local do treino")
    arquiteturas = {"autoencoder": "Autoencoder 3D — não linear; treino pesado, ideal com GPU",
                    "pod": "POD — base linear nos blocos ativos; treina em minutos na CPU"}
    arq = st.radio("Arquitetura do ROM", list(arquiteturas), format_func=arquiteturas.get, horizontal=True,
                   index=list(arquiteturas).index(c.get("ARQUITETURA_ROM", "autoencoder")),
                   help="O POD comprime cada propriedade com SVD (modos lineares) e aprende só os coeficientes; "
                        "perde a reconstrução não linear do autoencoder (frentes de saturação muito abruptas "
                        "precisam de mais modos). Os dois produzem o mesmo tipo de .pt para o Monte Carlo.")
    locais = {"local": "Este computador", "colab": "Google Colab (GPU gratuita)"}
    local = st.radio("Onde treinar", list(locais), format_func=locais.get, horizontal=True,
                     index=list(locais).index(est.estado.get("local_treino", "local")))
    if local != est.estado.get("local_treino", "local"):
        est.estado["local_treino"] = local
        est.salvar_estado()
    gpu = info_gpu()
    dispositivo = c.get("DISPOSITIVO", "auto")
    if local == "local":
        g1, g2 = st.columns([1, 3])
        opcoes_disp = ["auto", "cuda", "cpu"]
        dispositivo = g1.selectbox("Dispositivo", opcoes_disp, index=opcoes_disp.index(dispositivo),
                                   format_func={"auto": "automático", "cuda": "GPU (CUDA)", "cpu": "CPU"}.get)
        if gpu:
            g2.success(f"GPU disponível: **{gpu}**")
        else:
            g2.info("Nenhuma GPU CUDA neste computador (ou o PyTorch instalado é só CPU): o treino roda na CPU. "
                    + ("Para o autoencoder, o Colab costuma ser de 20 a 50× mais rápido." if arq == "autoencoder"
                       else ""))

    st.subheader("Parâmetros do treinamento")
    a, b, d, e, f = st.columns(5)
    if arq == "autoencoder":
        epocas = a.number_input("Épocas", 1, 5000, int(c.get("EPOCAS", 30)))
        lote = b.number_input("Tamanho do lote", 1, 64, int(c.get("TAMANHO_LOTE", 2)),
                              help="Reduza para 1 se faltar memória (malhas grandes)")
        auto_lat = e.toggle("Dimensão latente automática", value=c.get("LATENT_DIM") is None)
        latent = None if auto_lat else e.number_input("Dimensão latente", 4, 512, int(c.get("LATENT_DIM") or 48))
        epocas_pod, lote_pod = int(c.get("EPOCAS_POD", 400)), int(c.get("TAMANHO_LOTE_POD", 32))
        energia, max_modos = float(c.get("POD_ENERGIA", 0.999)), int(c.get("POD_MAX_MODOS", 64))
    else:
        epocas_pod = a.number_input("Épocas", 1, 100_000, int(c.get("EPOCAS_POD", 400)),
                                    help="No POD cada época leva de frações de segundo a poucos segundos.")
        lote_pod = b.number_input("Tamanho do lote", 1, 4096, int(c.get("TAMANHO_LOTE_POD", 32)))
        energia = e.number_input("Energia retida por canal", 0.9, 0.999999, float(c.get("POD_ENERGIA", 0.999)),
                                 format="%.6f", help="Fração da variância dos snapshots que a base de modos mantém")
        max_modos = f.number_input("Máx. de modos por canal", 1, 1024, int(c.get("POD_MAX_MODOS", 64)))
        epocas, lote, latent = int(c.get("EPOCAS", 30)), int(c.get("TAMANHO_LOTE", 2)), c.get("LATENT_DIM")
    lr = d.number_input("Taxa de aprendizado", 1e-5, 1e-1, float(c.get("TAXA_APRENDIZADO", 1e-3)), format="%.5f")

    with st.expander("Desempenho: física de campo, cache e parada antecipada"):
        h1, h2, h3 = st.columns(3)
        opcoes_pde = ["auto", True, False]
        pde = h1.selectbox("PDE de massa nos campos 3D", opcoes_pde, index=opcoes_pde.index(c.get("PDE_CAMPO", "auto")),
                           format_func={"auto": "automática", True: "sempre ligada", False: "desligada"}.get,
                           help="Automática: só liga se DEN*, KR*, VIS* e X/Y/W_CO2 estiverem nas propriedades de "
                                "malha. Sem eles, ela usa valores típicos, não aprende e deixa o passo ~4× mais lento. "
                                "A física das séries (balanço de massa, operação) continua sempre.")
        pde_cada = h2.number_input("Aplicar a PDE a cada N passos", 1, 100, int(c.get("PDE_CAMPO_A_CADA", 1)),
                                   disabled=pde is False)
        cache = h3.number_input("Cache de snapshots na memória (GB)", 0.0, 64.0, float(c.get("CACHE_SNAPSHOTS_GB", 3.0)),
                                0.5, disabled=arq == "pod",
                                help="Guarda os blocos ativos lidos dos .sr3 (≈2 bytes por bloco e propriedade); "
                                     "a partir da 2ª época o .sr3 não é relido. O POD já guarda tudo na memória.")
        i1, i2, i3 = st.columns(3)
        chave_pac = "PACIENCIA_PARADA_POD" if arq == "pod" else "PACIENCIA_PARADA"
        pac_atual = c.get(chave_pac, 60 if arq == "pod" else 8)
        paciencia = i1.number_input("Parar após N épocas sem melhora (0 = nunca)", 0, 100_000, int(pac_atual or 0))
        max_val = i2.number_input("Snapshots de validação por época (0 = todos)", 0, 100_000,
                                  int(c.get("MAX_SNAPSHOTS_VALIDACAO_EPOCA", 120) or 0), disabled=arq == "pod",
                                  help="A validação completa sempre roda no final.")
        i3.caption("O melhor checkpoint só é escolhido depois que a física entra com peso total, para não "
                   "ficar com um modelo das épocas de aquecimento, que nunca viu a física além dos dados.")
    with st.expander("Pesos das perdas"):
        pesos = dict(c.get("PESOS_PERDA", {}))
        cols = st.columns(len(pesos))
        for n, k in enumerate(list(pesos)):
            pesos[k] = cols[n].number_input(k, 0.0, 100.0, float(pesos[k]), format="%.4f", key=f"peso_{k}")
        aquec = st.number_input("Épocas sem física no início (aquecimento da PINN)", 0, 1000,
                                int(c.get("EPOCAS_AQUECIMENTO_PINN", 5)))

    st.subheader("Física além do horizonte simulado")
    st.caption("Pontos de colocação: cenários e instantes sorteados recebem só perdas físicas (PDE de massa de CO₂, "
               "balanço de massa global, acumulados crescentes e operação dos poços), inclusive depois do fim das "
               "simulações. O Monte Carlo passa a ir até essa data, com o trecho marcado como extrapolado.")
    f1, f2, f3 = st.columns(3)
    fis_on = f1.toggle("Impor a física até uma data além dos dados", value=bool(c.get("HORIZONTE_FISICA_ATE")))
    fis_ate = None
    if fis_on:
        atual = c.get("HORIZONTE_FISICA_ATE")
        fis_ate = f2.date_input("Física até", datetime.strptime(atual, "%Y-%m-%d").date() if atual else date(2100, 1, 1),
                                max_value=date(2500, 1, 1)).isoformat()
    operacoes = ["manter", "zero", None]
    operacao = f3.selectbox("Poços depois dos dados", operacoes, index=operacoes.index(c.get("OPERACAO_POS_HORIZONTE", "manter")),
                            format_func=lambda v: {"manter": "manter as taxas", "zero": "fechados (pós-injeção)",
                                                   None: "não impor"}[v])
    g1, g2, g3 = st.columns(3)
    n_col = g1.number_input("Cenários de colocação por lote", 0, 32, int(c.get("N_COLOCACAO_POR_LOTE", 2)))
    frac_alem = g2.slider("Fração deles além dos dados", 0.0, 1.0, float(c.get("FRACAO_COLOCACAO_ALEM", 0.7)), 0.05)
    balanco = g3.checkbox("Balanço de massa fechado (setor FIELD)", value=bool(c.get("BALANCO_MASSA_FECHADO", True)))

    with st.expander("Séries escalares (inventários de CO₂ lidos de TimeSeries no .sr3)"):
        base = pd.DataFrame([{"Nome": n, "Grupo": g, "Origem": o, "Variável": v}
                             for n, (g, o, v) in c.get("SERIES_ESCALARES", {}).items()])
        series_df = st.data_editor(base, num_rows="dynamic", hide_index=True, width="stretch", key="ed_series")
        st.caption("Use a página 2 (Inspecionar um .sr3) para ver os grupos, origens e variáveis disponíveis. "
                   "'(CO2)' no nome da variável é resolvido pelo ComponentTable.")
    series_cfg = {str(r["Nome"]): (str(r["Grupo"]), str(r["Origem"]), str(r["Variável"]))
                  for _, r in series_df.dropna().iterrows() if str(r["Nome"]).strip()}
    salvar_se_mudou({"EPOCAS": int(epocas), "TAMANHO_LOTE": int(lote), "TAXA_APRENDIZADO": float(lr), "LATENT_DIM": latent,
                     "PESOS_PERDA": pesos, "EPOCAS_AQUECIMENTO_PINN": int(aquec), "HORIZONTE_FISICA_ATE": fis_ate,
                     "OPERACAO_POS_HORIZONTE": operacao, "N_COLOCACAO_POR_LOTE": int(n_col),
                     "FRACAO_COLOCACAO_ALEM": float(frac_alem), "BALANCO_MASSA_FECHADO": bool(balanco),
                     "SERIES_ESCALARES": series_cfg, "ARQUITETURA_ROM": arq, "DISPOSITIVO": dispositivo,
                     "EPOCAS_POD": int(epocas_pod), "TAMANHO_LOTE_POD": int(lote_pod), "POD_ENERGIA": float(energia),
                     "POD_MAX_MODOS": int(max_modos), "PDE_CAMPO": pde, "PDE_CAMPO_A_CADA": int(pde_cada),
                     "CACHE_SNAPSHOTS_GB": float(cache), chave_pac: int(paciencia) or None,
                     "MAX_SNAPSHOTS_VALIDACAO_EPOCA": int(max_val) or None})

    rom = cfg_at.get("ARQUIVO_ROM", "")
    if local == "local":
        if st.button("▶ Treinar o ROM", type="primary", disabled=n_ok == 0 or executando_algo()):
            iniciar_execucao("etapa2", est.config_ativo())
        painel_execucao("etapa2")
    else:
        painel_colab(est, cfg_at, n_ok, rom)

    if not os.path.isfile(rom):
        return
    _, _, pacote = carregar_pacote(rom, _mtime(rom))
    st.subheader("Modelo treinado")
    tipo = "POD" if pacote.get("arquitetura") == "pod" else "Autoencoder 3D"
    extra = ""
    if pacote.get("pod_energia_por_canal"):
        extra = " | energia retida: " + ", ".join(f"{p} {100 * e:.2f}%" for p, e in
                                                   zip(pacote["grid_props"], pacote["pod_energia_por_canal"]))
    st.caption(f"Arquitetura: **{tipo}** | treinado em: {pacote.get('dispositivo_treino', '?')} | "
               f"melhor época: {pacote.get('melhor_epoca', '?')}{extra}")
    m = st.columns(5)
    m[0].metric("Dimensão latente", pacote["ae_args"]["latent_dim"])
    m[1].metric("Cenários de treino", len(pacote.get("ids_treino", [])))
    m[2].metric("Validação cega", len(pacote.get("ids_validacao", [])))
    hd, hf = pacote.get("horizonte_dados_dias", pacote["horizonte_dias"]), pacote.get("horizonte_fisica_dias", pacote["horizonte_dias"])
    m[3].metric("Horizonte dos dados", f"{hd / 365.25:.1f} anos")
    m[4].metric("Horizonte da física", f"{hf / 365.25:.1f} anos")
    mt = pacote.get("metricas_validacao", {})
    t1, t2 = st.tabs(["📉 Convergência", "🎯 Validação cega"])
    with t1:
        st.plotly_chart(gr.figura_historico(pacote["historico"]), width="stretch")
        fig = gr.figura_perdas_fisicas(pacote["historico"])
        if fig is not None:
            st.plotly_chart(fig, width="stretch")
    with t2:
        escalas = pacote["ae_estado"]["escalas"].numpy()
        props = pacote["grid_props"]
        rmse_pct = 100 * np.asarray(mt.get("rmse_canais", [0] * len(props))) / escalas
        c1, c2 = st.columns(2)
        c1.plotly_chart(gr.figura_metricas(props, rmse_pct, "Campos 3D: RMSE (% da escala)"), width="stretch")
        c2.plotly_chart(gr.figura_metricas(pacote["series_nomes"], 100 * np.asarray(mt.get("erro_rel_series", [])),
                                           "Séries: erro médio (% da escala)"), width="stretch")
        st.caption(f"Inferência: {1e3 * mt.get('tempo_rom_por_passo_s', 0):.1f} ms por mapa 3D.")


def pagina_monte_carlo():
    est = estudo()
    st.title("4 · Monte Carlo e quantificação de risco")
    cfg_at = est.cfg_ativo()
    rom = cfg_at.get("ARQUIVO_ROM", "")
    if not os.path.isfile(rom):
        st.warning("Treine o ROM na página 3 antes do Monte Carlo.")
        return
    _, _, pacote = carregar_pacote(rom, _mtime(rom))
    series = pacote["series_nomes"]
    c = est.cfg
    data0 = datetime.fromisoformat(pacote["data_inicial"]).date()
    data_fim = data0 + timedelta(days=float(pacote.get("horizonte_fisica_dias", pacote["horizonte_dias"])))

    st.subheader("Parâmetros")
    a, b, d = st.columns(3)
    n_mc = a.number_input("Realizações do Monte Carlo", 100, 100_000, int(c.get("N_REALIZACOES_MC", 2000)), 100)
    passo = b.number_input("Passo de tempo (anos)", 0.25, 10.0, float(c.get("PASSO_TEMPO_MC_ANOS", 1.0)), 0.25)
    n_sobol = d.number_input("Amostras base do Sobol", 64, 50_000, int(c.get("N_BASE_SOBOL", 2048)), 64)
    e1, e2, e3 = st.columns(3)
    data_mapas = e1.date_input("Data dos mapas 3D", datetime.strptime(c["DATA_MAPAS_3D"], "%Y-%m-%d").date()
                               if c.get("DATA_MAPAS_3D") else data_fim, min_value=data0, max_value=data_fim)
    limiar_sg = e2.number_input("Limiar de Sg da pluma", 0.0, 1.0, float(c.get("LIMIAR_SG_PLUMA", 0.05)), 0.01)
    n_pluma = e3.number_input("Realizações nos critérios de pluma", 10, 100_000, int(c.get("N_REALIZACOES_PLUMA", 500)), 10)

    with st.expander("Critério do IPCC", expanded=False):
        crit = dict(c.get("CRITERIO_IPCC", {}))
        i1, i2, i3, i4 = st.columns(4)
        crit["retido"] = i1.multiselect("Retido (soma)", series, default=[s for s in crit.get("retido", []) if s in series])
        crit["injetado"] = i2.selectbox("Injetado acumulado", series,
                                        index=series.index(crit["injetado"]) if crit.get("injetado") in series else 0)
        opc_prod = [None] + series
        crit["produzido"] = i3.selectbox("Produzido acumulado", opc_prod, format_func=lambda v: v or "(sem produção)",
                                         index=opc_prod.index(crit.get("produzido")) if crit.get("produzido") in opc_prod else 0)
        crit["meta_retencao"] = i4.number_input("Meta de retenção", 0.5, 1.0, float(crit.get("meta_retencao", 0.99)), 0.005,
                                                format="%.3f")
    with st.expander("Critérios de excedência", expanded=False):
        linhas = []
        for cr in c.get("CRITERIOS_EXCEDENCIA", []):
            zona = cr.get("zona")
            linhas.append({"Nome": cr["nome"], "Tipo": cr["tipo"], "Variável": cr.get("serie", cr.get("propriedade")),
                           "Limiar": cr["limiar"], "Sentido": cr.get("sentido", ">"),
                           "Zona": "falhas" if zona == "falhas" else
                           (f"k:{zona['camadas_k'][0]}-{zona['camadas_k'][1]}" if isinstance(zona, dict) else "")})
        exc_df = st.data_editor(pd.DataFrame(linhas, columns=["Nome", "Tipo", "Variável", "Limiar", "Sentido", "Zona"]),
                                num_rows="dynamic", hide_index=True, width="stretch", key="ed_exc",
                                column_config={"Tipo": st.column_config.SelectboxColumn(options=["serie", "pluma"]),
                                               "Sentido": st.column_config.SelectboxColumn(options=[">", "<"]),
                                               "Limiar": st.column_config.NumberColumn(format="%.4g")})
        st.caption("Tipo **serie**: Variável = uma série escalar ou `fracao_perdida_ipcc`. Tipo **pluma**: Variável = "
                   "propriedade de malha (ex.: SG) e Zona = `falhas` ou `k:1-10` (camadas).")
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
    salvar_se_mudou({"N_REALIZACOES_MC": int(n_mc), "PASSO_TEMPO_MC_ANOS": float(passo), "N_BASE_SOBOL": int(n_sobol),
                     "DATA_MAPAS_3D": None if data_mapas == data_fim else data_mapas.isoformat(),
                     "LIMIAR_SG_PLUMA": float(limiar_sg), "N_REALIZACOES_PLUMA": int(n_pluma),
                     "CRITERIO_IPCC": crit, "CRITERIOS_EXCEDENCIA": criterios})

    if st.button("▶ Rodar Monte Carlo", type="primary", disabled=executando_algo()):
        iniciar_execucao("etapa3", est.config_ativo())
    painel_execucao("etapa3")

    pasta_res = cfg_at.get("PASTA_RESULTADOS", "")
    xlsx = os.path.join(pasta_res, "resultados_risco_rom.xlsx")
    if not os.path.isfile(xlsx):
        return
    st.subheader("Resultados")
    mt = _mtime(xlsx)
    abas = pd.ExcelFile(xlsx).sheet_names
    t_series, t_ipcc, t_exc, t_imp, t_mapas = st.tabs(["📈 Séries P10/P50/P90", "🌍 IPCC", "⚠️ Excedência",
                                                       "🏆 Importância (Sobol)", "🧊 Mapas 3D de risco"])
    with t_series:
        df = ler_excel(xlsx, "Series_P10_P50_P90", mt)
        serie = st.selectbox("Série", df["Serie"].unique().tolist())
        st.plotly_chart(gr.figura_leque(df[df["Serie"] == serie], serie, "mol"), width="stretch")
        st.dataframe(df[df["Serie"] == serie], width="stretch", hide_index=True)
    with t_ipcc:
        if "IPCC" in abas:
            df = ler_excel(xlsx, "IPCC", mt)
            st.plotly_chart(gr.figura_ipcc(df, float(crit["meta_retencao"])), width="stretch")
            fim = df.iloc[-1]
            k1, k2, k3 = st.columns(3)
            k1.metric("Retenção P50 no fim", f"{fim['Retencao_P50']:.3%}")
            k2.metric("P(atende a meta) no fim", f"{fim['Prob_Atende_Meta']:.1%}")
            k3.metric("Fração perdida média", f"{fim['Fracao_Perdida_Media']:.3%}")
            st.caption("Com o setor FIELD o modelo é fechado e a retenção tende a 100%. Para medir perda real, defina "
                       "no deck um *SECTOR só com a formação de armazenamento e use-o em 'Retido'.")
        else:
            st.info("IPCC não calculado: confira o critério (as séries precisam estar no ROM).")
    with t_exc:
        df = ler_excel(xlsx, "Excedencia", mt)
        if len(df):
            st.plotly_chart(gr.figura_excedencia(df), width="stretch")
        else:
            st.info("Nenhum critério de excedência avaliado.")
    with t_imp:
        df = ler_excel(xlsx, "Importancia_Final", mt)
        saida = st.selectbox("Saída", df["Saida"].unique().tolist())
        st.plotly_chart(gr.figura_sobol(df, saida), width="stretch")
        dft = ler_excel(xlsx, "Importancia_Tempo", mt)
        st.plotly_chart(gr.figura_sobol_tempo(dft, saida), width="stretch")
        st.caption("ST = fração da variância da saída explicada pela incerteza incluindo interações; "
                   "S1 = só o efeito direto.")
    with t_mapas:
        mapas_risco(pacote, pasta_res, "mc")
    with open(xlsx, "rb") as f:
        st.download_button("⬇️ Baixar todos os resultados (Excel)", f.read(), file_name="resultados_risco_rom.xlsx")


def mapas_risco(pacote, pasta_res, chave):
    arquivos = sorted(f for f in os.listdir(pasta_res) if f.endswith(".npz")) if os.path.isdir(pasta_res) else []
    if not arquivos:
        st.info("Nenhum mapa de risco (.npz) gerado ainda.")
        return
    arq = st.selectbox("Arquivo de mapas", arquivos, key=f"{chave}_npz")
    dados = np.load(os.path.join(pasta_res, arq))
    campos = {k: dados[k] for k in dados.files if k != "mascara_ativa"}
    geo = ri.geometria_do_pacote(pacote)
    inicial = next((k for k in campos if k.startswith("Prob_")), None)
    visualizador(geo, campos, f"{chave}_mapa", f"Mapas de risco — {arq}", inicial)


def pagina_visualizador():
    est = estudo()
    st.title("🧊 Visualizador 3D do reservatório")
    st.caption("Reconstrução leve do modelo: cada ponto é o centro de um bloco ativo, colorido pela grandeza escolhida.")
    deck, erro = deck_atual()
    cfg_at = est.cfg_ativo()
    rom = cfg_at.get("ARQUIVO_ROM", "")
    opcoes = ["Geologia do deck (estático)", "Resultado de um .sr3", "Previsão do ROM (e se...?)", "Mapas do Monte Carlo"]
    fonte = st.radio("O que visualizar", opcoes, horizontal=True)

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
        tabela = ri.status_sr3(cfg_at)
        if tabela is not None:
            candidatos += tabela.loc[tabela["Encontrado"], "Arquivo"].tolist()
        candidatos += ri.sr3_candidatos_molde(os.path.dirname(deck.caminho))
        outro = st.text_input("...ou o caminho de outro .sr3")
        if outro and os.path.isfile(outro):
            candidatos.insert(0, outro)
        if not candidatos:
            st.info("Nenhum .sr3 encontrado.")
            return
        caminho = st.selectbox(".sr3", candidatos, format_func=os.path.basename)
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
                                 format_func=lambda p: f"{datas[p]:%d/%m/%Y}")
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
        if dist == "loguniform":
            lo, hi = np.log10(spec["low"]), np.log10(spec["high"])
            x = col.slider(f"{nome} (log10)", float(lo), float(hi), float((lo + hi) / 2), key=f"rom_{nome}")
            col.caption(f"{nome} = {10 ** x:.4g}")
            valores.append(10 ** x)
        elif dist == "discrete":
            valores.append(col.select_slider(nome, spec["values"], key=f"rom_{nome}"))
        else:
            lo = spec.get("low", spec.get("mean", 0) - 3 * spec.get("std", 1))
            hi = spec.get("high", spec.get("mean", 0) + 3 * spec.get("std", 1))
            padrao = spec.get("mode", spec.get("mean", (lo + hi) / 2))
            valores.append(col.slider(nome, float(lo), float(hi), float(padrao), key=f"rom_{nome}"))
    data0 = datetime.fromisoformat(pacote["data_inicial"]).date()
    hd = float(pacote.get("horizonte_dados_dias", pacote["horizonte_dias"]))
    hf = float(pacote.get("horizonte_fisica_dias", hd))
    hn = float(pacote.get("horizonte_normalizacao_dias", hd))
    quando = st.slider("Data", data0, data0 + timedelta(days=hf), data0 + timedelta(days=hd), format="DD/MM/YYYY")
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
        st.plotly_chart(fig, width="stretch")


# ==============================================================================
# BARRA LATERAL E NAVEGAÇÃO
# ==============================================================================

def barra_lateral():
    padrao = ri.ler_config(ri.CONFIG_PADRAO).get("PASTA_DOE", os.path.join(ri.PASTA_PROJETO, "estudo_rom"))
    st.sidebar.markdown("### 📁 Estudo")
    pasta = st.sidebar.text_input("Pasta de trabalho do estudo", st.session_state.get("pasta_estudo", padrao),
                                  help="Guarda o config da interface, o plano, os decks, os .sr3, o ROM e os resultados.")
    if pasta != st.session_state.get("pasta_estudo") or "estudo" not in st.session_state:
        try:
            st.session_state["estudo"] = ri.Estudo(pasta)
            st.session_state["pasta_estudo"] = pasta
            st.session_state.pop("tabela_inc_base", None)
        except Exception as e:
            st.sidebar.error(f"Não foi possível abrir/criar a pasta: {e}")
            st.stop()
    est = estudo()
    st.sidebar.caption(f"Config: `{est.config_ativo()}`")
    cfg_at = est.cfg_ativo()
    tabela = ri.status_sr3(cfg_at)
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


def main():
    barra_lateral()
    paginas = st.navigation({
        "Início": [st.Page(pagina_inicio, title="Arquivos e visão geral", icon="🏠", default=True)],
        "Etapas": [st.Page(pagina_doe, title="1 · Planejamento (DoE)", icon="🎲", url_path="doe"),
                   st.Page(pagina_sr3, title="2 · Resultados (.sr3)", icon="🏭", url_path="sr3"),
                   st.Page(pagina_treino, title="3 · Treinamento", icon="🧠", url_path="treino"),
                   st.Page(pagina_monte_carlo, title="4 · Monte Carlo e risco", icon="📊", url_path="risco")],
        "Visualização": [st.Page(pagina_visualizador, title="Visualizador 3D", icon="🧊", url_path="visualizador")],
    })
    paginas.run()


if __name__ == "__main__":
    main()
