"""
Figuras (Plotly) da interface gráfica do ROM: reservatório 3D por bloco, cortes, DoE,
histórico de treino, curvas de risco P10/P50/P90, IPCC, excedência e importância (Sobol).
"""

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

COR_FAIXA = "rgba(31, 119, 180, 0.20)"
COR_P50 = "#1f77b4"
COR_EXTRAPOLADO = "rgba(128, 128, 128, 0.15)"
ESCALAS = ["Viridis", "Turbo", "Plasma", "Cividis", "RdBu_r", "Blues", "YlOrRd"]


def _layout(fig, altura=420, titulo=None):
    fig.update_layout(height=altura, margin=dict(l=10, r=10, t=40 if titulo else 10, b=10),
                      title=dict(text=titulo) if titulo else None, legend=dict(orientation="h", y=-0.15))
    return fig


def _marcar_extrapolado(fig, df, coluna_data="Data"):
    if "Regime" not in df.columns:
        return
    extra = df[df["Regime"] == "extrapolado_fisica"]
    calib = df[df["Regime"] != "extrapolado_fisica"]
    if len(extra) and len(calib):
        fig.add_vrect(x0=calib[coluna_data].max(), x1=extra[coluna_data].max(), fillcolor=COR_EXTRAPOLADO,
                      line_width=0, annotation_text="sem dados: extrapolado pela física",
                      annotation_position="top left")


# ------------------------------------------------------------------------------
# Reservatório 3D
# ------------------------------------------------------------------------------
def faixa_padrao(valores, ativo):
    v = valores[ativo & np.isfinite(valores)]
    if v.size == 0:
        return 0.0, 1.0
    lo, hi = np.percentile(v, [1, 99])
    if hi <= lo:
        lo, hi = float(v.min()), float(v.max()) + 1e-9
    return float(lo), float(hi)


def selecionar_blocos(geo, valores, k_faixa=None, minimo=None, maximo=None):
    sel = geo["ativo"] & np.isfinite(valores)
    if k_faixa is not None:
        camadas = np.zeros(valores.shape[2], bool)
        camadas[k_faixa[0] - 1:k_faixa[1]] = True
        sel &= camadas[None, None, :]
    if minimo is not None:
        sel &= valores >= minimo
    if maximo is not None:
        sel &= valores <= maximo
    return sel


def figura_3d(geo, valores, nome, faixa_cor, selecao, max_pontos=60000, exagero=5.0, escala="Viridis",
              tamanho=None, semente=0):
    """Nuvem de blocos (centros) colorida pela propriedade; z cresce para baixo (profundidade)."""
    idx = np.flatnonzero(selecao)
    n_sel = idx.size
    if n_sel > max_pontos:
        idx = np.sort(np.random.default_rng(semente).choice(idx, max_pontos, replace=False))
    i, j, k = np.unravel_index(idx, valores.shape)
    x, y, z = geo["x"].ravel()[idx], geo["y"].ravel()[idx], geo["z"].ravel()[idx]
    v = valores.ravel()[idx]
    if tamanho is None:
        tamanho = float(np.clip(9 - np.log10(max(idx.size, 10)) * 1.4, 1.5, 6))
    fig = go.Figure(go.Scatter3d(
        x=x, y=y, z=z, mode="markers",
        marker=dict(size=tamanho, color=v, colorscale=escala, cmin=faixa_cor[0], cmax=faixa_cor[1],
                    colorbar=dict(title=dict(text=nome), thickness=14), opacity=0.95),
        customdata=np.column_stack([i + 1, j + 1, k + 1, v]),
        hovertemplate="I=%{customdata[0]:.0f}  J=%{customdata[1]:.0f}  K=%{customdata[2]:.0f}<br>"
                      + nome + " = %{customdata[3]:.5g}<extra></extra>"))
    if idx.size:
        rx, ry, rz = np.ptp(x) or 1.0, np.ptp(y) or 1.0, (np.ptp(z) or 1.0) * exagero
        m = max(rx, ry, rz)
        fig.update_layout(scene=dict(
            xaxis_title="X (m)", yaxis_title="Y (m)", zaxis_title="Profundidade (m)",
            zaxis=dict(autorange="reversed"), aspectmode="manual",
            aspectratio=dict(x=rx / m, y=ry / m, z=max(rz / m, 0.05))))
    # Altura menor que a tela: sempre sobra área fora do gráfico para rolar a página
    fig.update_layout(height=540, margin=dict(l=0, r=0, t=10, b=0))
    return fig, idx.size, n_sel


def figura_corte(valores, ativo, eixo, indice, nome, faixa_cor, escala="Viridis"):
    """Corte 2D: eixo 'K' (mapa em planta), 'J' ou 'I' (seções verticais, K para baixo)."""
    v = np.where(ativo, valores, np.nan)
    if eixo == "K":
        m, rx, ry = v[:, :, indice - 1].T, "I", "J"
    elif eixo == "J":
        m, rx, ry = v[:, indice - 1, :].T, "I", "K"
    else:
        m, rx, ry = v[indice - 1, :, :].T, "J", "K"
    fig = px.imshow(m, x=np.arange(1, m.shape[1] + 1), y=np.arange(1, m.shape[0] + 1), origin="upper",
                    color_continuous_scale=escala, zmin=faixa_cor[0], zmax=faixa_cor[1], aspect="auto",
                    labels=dict(x=rx, y=ry, color=nome))
    fig.update_traces(hovertemplate=f"{rx}=%{{x}}  {ry}=%{{y}}<br>{nome} = %{{z:.5g}}<extra></extra>")
    return _layout(fig, 520, f"Corte {eixo} = {indice}")


def figura_histograma(valores, selecao, nome):
    v = valores[selecao]
    fig = px.histogram(x=v, nbins=60, labels={"x": nome})
    fig.update_layout(yaxis_title="Número de blocos", bargap=0.02)
    return _layout(fig, 360)


# ------------------------------------------------------------------------------
# DoE
# ------------------------------------------------------------------------------
def figura_doe_matriz(plano, nomes):
    fig = px.scatter_matrix(plano, dimensions=nomes, color="Conjunto_DoE", hover_name="ID_Simulacao",
                            color_discrete_map={"TREINO": "#1f77b4", "VALIDACAO_CEGA": "#d62728"})
    fig.update_traces(diagonal_visible=False, marker=dict(size=5, opacity=0.8))
    altura = min(250 + 140 * len(nomes), 1100)
    return _layout(fig, altura)


def figura_doe_histograma(plano, nome, log=False):
    fig = px.histogram(plano, x=nome, color="Conjunto_DoE", nbins=20, barmode="overlay", log_x=log,
                       color_discrete_map={"TREINO": "#1f77b4", "VALIDACAO_CEGA": "#d62728"})
    return _layout(fig, 320)


# ------------------------------------------------------------------------------
# .sr3 e treinamento
# ------------------------------------------------------------------------------
def figura_series_sr3(datas, curvas, titulo=None):
    fig = go.Figure()
    for nome, valores in curvas.items():
        fig.add_trace(go.Scatter(x=datas, y=valores, mode="lines", name=nome))
    return _layout(fig, 400, titulo)


def figura_historico(historico):
    df = pd.DataFrame(historico)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df["epoca"], y=df["perda_treino"], mode="lines+markers", name="treino"))
    fig.add_trace(go.Scatter(x=df["epoca"], y=df["perda_val"], mode="lines+markers", name="validação cega"))
    fig.update_layout(xaxis_title="Época", yaxis_title="Perda", yaxis_type="log")
    return _layout(fig, 360, "Convergência do treinamento")


def figura_perdas_fisicas(historico):
    df = pd.DataFrame(historico)
    cols = [c for c in df.columns if c.startswith("pinn_")]
    if not cols:
        return None
    fig = go.Figure()
    for c in cols:
        if df[c].abs().sum() > 0:
            fig.add_trace(go.Scatter(x=df["epoca"], y=df[c], mode="lines+markers",
                                     name=c.replace("pinn_", "").replace("col_", "colocação: ")))
    fig.update_layout(xaxis_title="Época", yaxis_title="Resíduo", yaxis_type="log")
    return _layout(fig, 360, "Perdas físicas (PINN)")


def figura_metricas(nomes, erros_pct, titulo):
    fig = px.bar(x=nomes, y=erros_pct, labels={"x": "", "y": "Erro (% da escala)"}, text=np.round(erros_pct, 2))
    return _layout(fig, 320, titulo)


# ------------------------------------------------------------------------------
# Monte Carlo e risco
# ------------------------------------------------------------------------------
def figura_leque(df, titulo, unidade=""):
    """Faixa P10-P90, P50 e média ao longo do tempo."""
    df = df.copy()
    df["Data"] = pd.to_datetime(df["Data"])
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df["Data"], y=df["P90"], mode="lines", line=dict(width=0), name="P90",
                             showlegend=False))
    fig.add_trace(go.Scatter(x=df["Data"], y=df["P10"], mode="lines", line=dict(width=0), fill="tonexty",
                             fillcolor=COR_FAIXA, name="P10 – P90"))
    fig.add_trace(go.Scatter(x=df["Data"], y=df["P50"], mode="lines+markers", line=dict(color=COR_P50, width=3),
                             name="P50"))
    if "Media" in df:
        fig.add_trace(go.Scatter(x=df["Data"], y=df["Media"], mode="lines", line=dict(dash="dash", color="#555"),
                                 name="Média"))
    _marcar_extrapolado(fig, df)
    fig.update_layout(yaxis_title=unidade)
    return _layout(fig, 430, titulo)


def figura_ipcc(df, meta):
    df = df.copy()
    df["Data"] = pd.to_datetime(df["Data"])
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Scatter(x=df["Data"], y=df["Retencao_P90"], line=dict(width=0), showlegend=False))
    fig.add_trace(go.Scatter(x=df["Data"], y=df["Retencao_P10"], line=dict(width=0), fill="tonexty",
                             fillcolor=COR_FAIXA, name="Retenção P10 – P90"))
    fig.add_trace(go.Scatter(x=df["Data"], y=df["Retencao_P50"], line=dict(color=COR_P50, width=3),
                             name="Retenção P50"))
    fig.add_trace(go.Scatter(x=df["Data"], y=df["Prob_Atende_Meta"], line=dict(color="#2ca02c", dash="dot"),
                             name=f"P(retenção ≥ {meta:.0%})"), secondary_y=True)
    fig.add_hline(y=meta, line_dash="dash", line_color="#d62728", annotation_text=f"meta IPCC {meta:.0%}")
    _marcar_extrapolado(fig, df)
    fig.update_yaxes(title_text="Retenção de CO2", tickformat=".1%", secondary_y=False)
    fig.update_yaxes(title_text="Probabilidade", tickformat=".0%", range=[0, 1.05], secondary_y=True)
    return _layout(fig, 450, "Critério do IPCC")


def figura_excedencia(df):
    df = df.copy()
    df["Data"] = pd.to_datetime(df["Data"])
    fig = px.line(df, x="Data", y="Probabilidade_Excedencia", color="Criterio", markers=True)
    _marcar_extrapolado(fig, df.drop_duplicates("Data"))
    fig.update_layout(yaxis_tickformat=".0%", yaxis_range=[-0.02, 1.05], yaxis_title="Probabilidade de excedência")
    return _layout(fig, 450, "Probabilidade de excedência por instante")


def figura_sobol(df, saida):
    d = df[df["Saida"] == saida].sort_values("ST_efeito_total")
    fig = go.Figure()
    fig.add_trace(go.Bar(y=d["Incerteza"], x=d["ST_efeito_total"], orientation="h", name="ST (efeito total)"))
    fig.add_trace(go.Bar(y=d["Incerteza"], x=d["S1_efeito_principal"], orientation="h", name="S1 (efeito principal)"))
    fig.update_layout(barmode="group", xaxis_title="Fração da variância explicada")
    return _layout(fig, 120 + 45 * len(d), f"Importância das incertezas — {saida} (fim do horizonte)")


def figura_sobol_tempo(df, saida):
    d = df[df["Saida"] == saida].pivot_table(index="Incerteza", columns="Data", values="ST_efeito_total")
    fig = px.imshow(d, aspect="auto", color_continuous_scale="YlOrRd", zmin=0, zmax=max(1.0, float(np.nanmax(d.values))),
                    labels=dict(color="ST"))
    return _layout(fig, 140 + 40 * len(d), f"Efeito total (ST) ao longo do tempo — {saida}")
