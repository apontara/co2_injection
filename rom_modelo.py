"""
Modelo de Ordem Reduzida (ROM) híbrido com restrições físicas:

  UniversalCMG3DAutoencoder  -> comprime os mapas 3D em z e reconstrói (com limites físicos)
  ROMPOD                     -> alternativa linear e rápida: modos de POD (SVD) só nos blocos ativos
  UniversalLatentSurrogate   -> (incertezas normalizadas, t normalizado) -> z(t)
  CMG_GEM_3D_PINN_Loss       -> resíduos físicos (porosidade, Kozeny-Carman, histerese, massa de CO2)
  ConstrutorEstaticos        -> canais estáticos de cada cenário (POR/PERM/falhas com os multiplicadores)
  DatasetSimulacoesCMG       -> carregamento sob demanda dos .sr3 (um passo de tempo por item),
                                com cache opcional em memória dos blocos ativos

Convenção: o Autoencoder trabalha em unidades NORMALIZADAS (campo / escala do canal);
`para_fisico` converte de volta. As escalas ficam salvas no .pt junto com os pesos.
"""

import math
import re

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset

from rom_cmg_io import LeitorSR3

SATURACOES = ("SW", "SO", "SG")
FRACOES_0_1 = {"KRG", "KRW", "KRO", "SGHYS", "SGRHYS", "SGDTHY"}
ESCALAS_FIXAS = {"PH": 14.0, "POROS": 0.45, "DPORMNR": 0.05}


def escala_fixa(prop):
    """Escala física de canais limitados; None para canais que precisam de escala dos dados."""
    p = prop.upper()
    if p in SATURACOES or p in FRACOES_0_1 or re.match(r"^[XYZW]_", p):
        return 1.0
    return ESCALAS_FIXAS.get(p)


def natural_para_3d(arr, ni, nj, nk):
    """(C, ni*nj*nk) em ordem natural do CMG (I mais rápido) -> (C, ni, nj, nk)."""
    c = arr.shape[0]
    return np.ascontiguousarray(arr.reshape(c, nk, nj, ni).transpose(0, 3, 2, 1))


# ==============================================================================
# AUTOENCODER 3D
# ==============================================================================

class UniversalCMG3DAutoencoder(nn.Module):
    """
    Autoencoder 3D auto-adaptativo: a profundidade convolucional, os filtros e a dimensão
    latente são deduzidos da malha, dos canais e do número de incertezas.
    """

    def __init__(self, ni, nj, nk, grid_props, static_channels, num_special,
                 n_incertezas=1, n_ativos=None, latent_dim=None):
        super().__init__()
        self.args = dict(ni=ni, nj=nj, nk=nk, grid_props=list(grid_props), static_channels=static_channels,
                         num_special=num_special, n_incertezas=n_incertezas, n_ativos=n_ativos,
                         latent_dim=latent_dim)
        self.ni, self.nj, self.nk = ni, nj, nk
        self.grid_props = [p.upper() for p in grid_props]
        self.dyn_channels = len(self.grid_props)
        self.static_channels = static_channels
        self.num_special = max(1, num_special)

        n_ativos_est = n_ativos if n_ativos else ni * nj * nk
        if latent_dim is None:
            fator = math.log2(max(n_ativos_est, 16)) * math.sqrt(self.dyn_channels + max(1, n_incertezas))
            self.latent_dim = int(np.clip(8 * round(fator / 8.0), 16, 128))
        else:
            self.latent_dim = int(latent_dim)
        self.args["latent_dim"] = self.latent_dim

        menor_dim = min(ni, nj, nk)
        self.n_downsamples = int(np.clip(math.floor(math.log2(max(menor_dim, 8) / 4.0)), 2, 4))
        fator_div = 2 ** self.n_downsamples
        self.pad_i = (fator_div - ni % fator_div) % fator_div
        self.pad_j = (fator_div - nj % fator_div) % fator_div
        self.pad_k = (fator_div - nk % fator_div) % fator_div
        bi, bj, bk = (ni + self.pad_i) // fator_div, (nj + self.pad_j) // fator_div, (nk + self.pad_k) // fator_div

        in_total = self.dyn_channels + self.static_channels
        c_base = max(16, int(8 * math.ceil(in_total / 8.0)))
        canais = [in_total]
        for i in range(self.n_downsamples):
            canais.append(max(16, min(128, int(8 * round((c_base * (1.5 ** i)) / 8.0)))))
        self.bottleneck_shape = (canais[-1], bi, bj, bk)
        flat_dim = canais[-1] * bi * bj * bk

        enc = []
        for i in range(self.n_downsamples):
            enc += [nn.Conv3d(canais[i], canais[i + 1], kernel_size=3, stride=2, padding=1),
                    nn.GroupNorm(math.gcd(canais[i + 1], 8), canais[i + 1]), nn.GELU()]
        self.encoder_conv = nn.Sequential(*enc)
        self.encoder_fc = nn.Sequential(nn.Flatten(), nn.Linear(flat_dim, self.latent_dim))

        self.decoder_fc = nn.Sequential(nn.Linear(self.latent_dim, flat_dim), nn.GELU())
        dec, rev = [], list(reversed(canais[1:]))
        for i in range(self.n_downsamples):
            ultima = i == self.n_downsamples - 1
            c_out = self.dyn_channels if ultima else rev[i + 1]
            dec.append(nn.ConvTranspose3d(rev[i], c_out, kernel_size=3, stride=2, padding=1, output_padding=1))
            if not ultima:
                dec += [nn.GroupNorm(math.gcd(c_out, 8), c_out), nn.GELU()]
        self.decoder_conv = nn.Sequential(*dec)

        spec_hidden = max(16, int(2 ** math.ceil(math.log2(max(self.latent_dim, self.num_special * 2)))))
        self.special_head = nn.Sequential(nn.Linear(self.latent_dim, spec_hidden), nn.GELU(),
                                          nn.Linear(spec_hidden, self.num_special))

        # Escalas físicas (ajustadas pelos dados na etapa 2 e salvas no state_dict)
        self.register_buffer("escalas", torch.ones(self.dyn_channels))
        self.register_buffer("escalas_series", torch.ones(self.num_special))

        print(f" -> [Autoencoder Auto-Config] Malha={ni}x{nj}x{nk} | Canais=(Dyn:{self.dyn_channels} + "
              f"Stat:{self.static_channels}) | Downsamples={self.n_downsamples} {canais[1:]} | "
              f"Latent_Dim={self.latent_dim} | Séries={self.num_special}", flush=True)

    def aplicar_limites_fisicos(self, raw, active_mask):
        """Restrições termodinâmicas no espaço normalizado (saturações somam 1, frações em [0,1]...)."""
        saidas = [None] * self.dyn_channels
        sat = [i for i, p in enumerate(self.grid_props) if p in SATURACOES]
        if len(sat) == 3:
            s = torch.softmax(raw[:, sat], dim=1)                 # Sw + So + Sg = 1
            for n, i in enumerate(sat):
                saidas[i] = s[:, n:n + 1]
        elif len(sat) == 2:
            nomes = [self.grid_props[i] for i in sat]
            livre = sat[nomes.index("SG")] if "SG" in nomes else sat[0]
            outro = sat[1] if livre == sat[0] else sat[0]
            saidas[livre] = torch.sigmoid(raw[:, livre:livre + 1])
            saidas[outro] = 1.0 - saidas[livre]                   # Sw = 1 - Sg
        for i, p in enumerate(self.grid_props):
            if saidas[i] is not None:
                continue
            r = raw[:, i:i + 1]
            if p == "DPORMNR":
                saidas[i] = torch.tanh(r)
            elif escala_fixa(p) is not None:
                saidas[i] = torch.sigmoid(r)                      # saturação, kr, fração, pH, POROS
            else:
                saidas[i] = F.softplus(r)                          # pressão, densidade, viscosidade > 0
        mask = active_mask.unsqueeze(1) if active_mask.dim() == 4 else active_mask.view(1, 1, *active_mask.shape)
        return torch.cat(saidas, dim=1) * mask

    def encode(self, dyn_norm, static_norm):
        x = torch.cat([dyn_norm, static_norm], dim=1)
        x = F.pad(x, (0, self.pad_k, 0, self.pad_j, 0, self.pad_i), mode="replicate")
        return self.encoder_fc(self.encoder_conv(x))

    def decode(self, z, active_mask):
        h = self.decoder_fc(z).view(-1, *self.bottleneck_shape)
        raw = self.decoder_conv(h)[:, :, :self.ni, :self.nj, :self.nk]
        return self.aplicar_limites_fisicos(raw, active_mask)

    def forward(self, dyn_norm, static_norm, active_mask):
        z = self.encode(dyn_norm, static_norm)
        return self.decode(z, active_mask), z, self.special_head(z)

    def para_fisico(self, campos_norm):
        return campos_norm * self.escalas.view(1, -1, 1, 1, 1)

    def series_para_fisico(self, series_norm):
        return series_norm * self.escalas_series.view(1, -1)


# ==============================================================================
# ROM LINEAR POR POD (ALTERNATIVA RÁPIDA AO AUTOENCODER)
# ==============================================================================

def indices_ativos_3d(ativo_natural, ni, nj, nk):
    """Posição no 3D achatado (i, j, k) de cada bloco ativo, na ordem natural do CMG (I mais rápido)."""
    nat = np.flatnonzero(np.asarray(ativo_natural).reshape(-1))
    i, j, k = nat % ni, (nat // ni) % nj, nat // (ni * nj)
    return (i * nj + j) * nk + k


def ajustar_pod(snapshots, energia=0.999, max_modos=64, device="cpu"):
    """
    POD de cada canal pelo método dos snapshots: autovetores da matriz de Gram (n_snap x n_snap),
    bem mais barata que a SVD direta quando há muito mais blocos que snapshots.
    snapshots: (n_snap, C, n_ativos) normalizados. Devolve média (C, n_ativos), lista de modos
    (n_ativos, r_c) e a energia retida por canal.
    """
    medias, modos, energias = [], [], []
    for c in range(snapshots.shape[1]):
        x = torch.as_tensor(np.ascontiguousarray(snapshots[:, c]), device=device)
        media = x.mean(dim=0)
        x = x - media
        gram = (x @ x.T).double()
        autoval, autovet = torch.linalg.eigh(gram)
        autoval, autovet = autoval.flip(0).clamp(min=0.0), autovet.flip(1)
        total = float(autoval.sum())
        if total <= 0:                                   # canal constante: um modo nulo
            modos.append(torch.zeros(x.shape[1], 1, device=device))
            medias.append(media)
            energias.append(1.0)
            continue
        acumulada = torch.cumsum(autoval, 0) / total
        r = int(torch.searchsorted(acumulada, torch.tensor(energia, dtype=acumulada.dtype, device=device))) + 1
        r = max(1, min(r, int(max_modos), int((autoval > 1e-12 * autoval[0]).sum())))
        fi = (x.T @ autovet[:, :r].float()) / torch.sqrt(autoval[:r]).float()
        modos.append(fi)
        medias.append(media)
        energias.append(float(acumulada[r - 1]))
    return torch.stack(medias), modos, energias


class ROMPOD(nn.Module):
    """
    ROM linear por POD: cada canal = média + modos (só nos blocos ativos) x coeficientes.
    Tem a mesma interface do autoencoder (encode, decode, special_head, para_fisico...),
    então o Surrogate, a PINN, o Monte Carlo e a interface funcionam igual.
    z = coeficientes / sqrt(n_ativos), de modo que soma((z_prev - z)^2) / n_canais é o erro
    quadrático médio do campo nos blocos ativos (fora a parte que a base truncada não representa).
    """

    def __init__(self, ni, nj, nk, grid_props, num_special, n_ativos, modos_por_canal, latent_dim=None):
        super().__init__()
        self.args = dict(ni=ni, nj=nj, nk=nk, grid_props=list(grid_props), num_special=num_special,
                         n_ativos=int(n_ativos), modos_por_canal=[int(m) for m in modos_por_canal])
        self.ni, self.nj, self.nk = ni, nj, nk
        self.grid_props = [p.upper() for p in grid_props]
        self.dyn_channels = len(self.grid_props)
        self.num_special = max(1, num_special)
        self.n_ativos = int(n_ativos)
        self.latent_dim = int(sum(modos_por_canal))
        self.args["latent_dim"] = self.latent_dim
        inicio = np.cumsum([0] + list(modos_por_canal))
        self._fatias = [slice(int(a), int(b)) for a, b in zip(inicio[:-1], inicio[1:])]
        self._raiz_n = math.sqrt(self.n_ativos)

        self.register_buffer("indices", torch.zeros(self.n_ativos, dtype=torch.long))
        self.register_buffer("media", torch.zeros(self.dyn_channels, self.n_ativos))
        self.register_buffer("modos", torch.zeros(self.n_ativos, self.latent_dim))
        self.register_buffer("escalas", torch.ones(self.dyn_channels))
        self.register_buffer("escalas_series", torch.ones(self.num_special))

        spec_hidden = max(16, int(2 ** math.ceil(math.log2(max(self.latent_dim, self.num_special * 2)))))
        self.special_head = nn.Sequential(nn.Linear(self.latent_dim, spec_hidden), nn.GELU(),
                                          nn.Linear(spec_hidden, self.num_special))
        print(f" -> [POD] Malha={ni}x{nj}x{nk} | Blocos ativos={self.n_ativos} | Modos por canal="
              f"{dict(zip(self.grid_props, self.args['modos_por_canal']))} | Latent_Dim={self.latent_dim}", flush=True)

    def definir_base(self, indices, media, modos):
        self.indices.copy_(torch.as_tensor(indices, dtype=torch.long))
        self.media.copy_(media)
        self.modos.copy_(torch.cat(list(modos), dim=1))

    def encode_ativos(self, x_ativos):
        """(B, C, n_ativos) normalizado -> z."""
        x = x_ativos - self.media
        return torch.cat([x[:, c] @ self.modos[:, s] for c, s in enumerate(self._fatias)], dim=1) / self._raiz_n

    def encode(self, dyn_norm, static_norm=None):
        return self.encode_ativos(dyn_norm.flatten(2)[:, :, self.indices])

    def decode_ativos(self, z, linhas=None):
        """(B, C, n) só nos blocos ativos (ordem natural); `linhas` restringe a um subconjunto deles."""
        z = z * self._raiz_n
        media = self.media if linhas is None else self.media[:, linhas]
        modos = self.modos if linhas is None else self.modos[linhas]
        x = torch.stack([media[c] + z[:, s] @ modos[:, s].T for c, s in enumerate(self._fatias)], dim=1)
        return self._limites(x)

    def decode(self, z, active_mask=None):
        x = self.decode_ativos(z)
        saida = x.new_zeros(z.shape[0], self.dyn_channels, self.ni * self.nj * self.nk)
        saida[:, :, self.indices] = x
        return saida.view(-1, self.dyn_channels, self.ni, self.nj, self.nk)

    def _limites(self, x):
        """Mesmos limites físicos do autoencoder, mas por recorte (a base é linear)."""
        saidas = [None] * self.dyn_channels
        sat = [i for i, p in enumerate(self.grid_props) if p in SATURACOES]
        if len(sat) == 3:
            s = torch.clamp(x[:, sat], min=0.0)
            s = s / torch.clamp(s.sum(dim=1, keepdim=True), min=1e-6)    # Sw + So + Sg = 1
            for n, i in enumerate(sat):
                saidas[i] = s[:, n]
        elif len(sat) == 2:
            nomes = [self.grid_props[i] for i in sat]
            livre = sat[nomes.index("SG")] if "SG" in nomes else sat[0]
            outro = sat[1] if livre == sat[0] else sat[0]
            saidas[livre] = torch.clamp(x[:, livre], 0.0, 1.0)
            saidas[outro] = 1.0 - saidas[livre]
        for i, p in enumerate(self.grid_props):
            if saidas[i] is not None:
                continue
            if p == "DPORMNR":
                saidas[i] = torch.clamp(x[:, i], -1.0, 1.0)
            elif escala_fixa(p) is not None:
                saidas[i] = torch.clamp(x[:, i], 0.0, 1.0)
            else:
                saidas[i] = F.relu(x[:, i])
        return torch.stack(saidas, dim=1)

    def forward(self, dyn_norm, static_norm, active_mask):
        z = self.encode(dyn_norm, static_norm)
        return self.decode(z, active_mask), z, self.special_head(z)

    def para_fisico(self, campos_norm):
        return campos_norm * self.escalas.view(1, -1, *([1] * (campos_norm.dim() - 2)))

    def series_para_fisico(self, series_norm):
        return series_norm * self.escalas_series.view(1, -1)


# ==============================================================================
# SURROGATE LATENTE
# ==============================================================================

class UniversalLatentSurrogate(nn.Module):
    """
    MLP (incertezas normalizadas em [0,1], t) -> z(t).
    t = dias / horizonte_total (dados + física). Além de t, a rede recebe
    log(1 + t*r)/log(1 + r), com r = horizonte_total / horizonte_dados: quando a física vai
    muito além dos dados, o trecho com dados continua ocupando boa parte da escala de entrada.
    """

    def __init__(self, n_incertezas, latent_dim, razao_horizonte=1.0):
        super().__init__()
        self.args = dict(n_incertezas=int(n_incertezas), latent_dim=int(latent_dim),
                         razao_horizonte=float(razao_horizonte))
        self.n_incertezas, self.latent_dim = int(n_incertezas), int(latent_dim)
        self.razao_horizonte = max(float(razao_horizonte), 1.0)
        in_dim = self.n_incertezas + 2
        hidden = max(64, int(2 ** math.ceil(math.log2(max(in_dim, self.latent_dim) * 2))))
        n_hidden = int(np.clip(round(math.log2(max(self.latent_dim / max(in_dim, 1), 2))) + 1, 2, 4))
        camadas = [nn.Linear(in_dim, hidden), nn.GELU()]
        for _ in range(n_hidden - 1):
            camadas += [nn.Linear(hidden, hidden), nn.GELU()]
        camadas.append(nn.Linear(hidden, self.latent_dim))
        self.net = nn.Sequential(*camadas)
        print(f" -> [Surrogate Auto-Config] In_Dim={in_dim} ({self.n_incertezas} incertezas + t + log t) | "
              f"Hidden={n_hidden}x{hidden} | Out_Latent_Dim={self.latent_dim} | "
              f"Horizonte total/dados={self.razao_horizonte:.3g}", flush=True)

    def forward(self, params_norm, t_norm):
        B = t_norm.shape[0]
        if params_norm.dim() == 1:
            params_norm = params_norm.unsqueeze(0)
        if params_norm.shape[0] == 1 and B > 1:
            params_norm = params_norm.expand(B, -1)
        r = self.razao_horizonte
        t_log = torch.log1p(torch.clamp(t_norm, min=0.0) * r) / math.log1p(r)
        return self.net(torch.cat([params_norm, t_norm, t_log], dim=1))


# ==============================================================================
# CANAIS ESTÁTICOS DE CADA CENÁRIO
# ==============================================================================

class ConstrutorEstaticos(nn.Module):
    """
    Monta, na GPU/CPU, os canais estáticos de cada cenário a partir da geologia base e das
    incertezas: [POR, log10 PERMI, log10 PERMJ, log10 PERMK, profundidade, log10 TRANSF].
    Devolve também POR e PERM físicos do cenário para a PINN.
    """
    N_CANAIS = 6

    def __init__(self, arrays_base, profundidade, mascara, config_incertezas):
        super().__init__()
        t = lambda a: torch.as_tensor(np.asarray(a, dtype=np.float32))
        self.register_buffer("mask", t(mascara))
        self.register_buffer("por", t(arrays_base["POR"]))
        self.register_buffer("permi", t(arrays_base["PERMI"]))
        self.register_buffer("permj", t(arrays_base["PERMJ"]))
        self.register_buffer("permk", t(arrays_base["PERMK"]))

        nomes_falhas = list(arrays_base["falhas"])
        fault_id = np.zeros(mascara.shape, dtype=np.int64)
        for f, nome in enumerate(nomes_falhas):
            cel = arrays_base["falhas"][nome]["celulas"]
            if len(cel):
                fault_id[cel[:, 0], cel[:, 1], cel[:, 2]] = f + 1
        self.register_buffer("fault_id", torch.as_tensor(fault_id))
        self.register_buffer("fault_base", t([arrays_base["falhas"][n]["multiplicador"] for n in nomes_falhas]))

        nomes_inc = list(config_incertezas)
        self.idx_arrays, self.idx_falhas = [], []
        for j, nome in enumerate(nomes_inc):
            ap = config_incertezas[nome].get("aplicar", {})
            if ap.get("tipo") == "mult_array":
                for arr in ap["arrays"]:
                    self.idx_arrays.append((j, arr.upper()))
            elif ap.get("tipo") == "transf" and ap.get("falha") in nomes_falhas:
                self.idx_falhas.append((j, nomes_falhas.index(ap["falha"])))

        m = self.mask > 0
        prof = t(profundidade)
        self.register_buffer("prof_norm", (prof - prof[m].mean()) / (prof[m].std() + 1e-6) * self.mask)

        # Estatísticas de normalização dos canais na geologia base (multiplicadores = 1)
        with torch.no_grad():
            base = self._empilhar(torch.ones(1, len(nomes_inc)), aplicar_mult=False)[0][0]
            medias = torch.stack([base[c][m].mean() for c in range(self.N_CANAIS)])
            desvios = torch.stack([base[c][m].std() + 1e-6 for c in range(self.N_CANAIS)])
        self.register_buffer("media_canais", medias.view(1, -1, 1, 1, 1))
        self.register_buffer("desvio_canais", desvios.view(1, -1, 1, 1, 1))

    def _empilhar(self, params_fis, aplicar_mult=True):
        B = params_fis.shape[0]
        mult = {a: torch.ones(B, 1, 1, 1, device=self.por.device) for a in ("POR", "PERMI", "PERMJ", "PERMK")}
        fmult = self.fault_base.view(1, -1).expand(B, -1).clone()
        if aplicar_mult:
            for j, arr in self.idx_arrays:
                if arr in mult:
                    mult[arr] = params_fis[:, j].view(B, 1, 1, 1)
            for j, f in self.idx_falhas:
                fmult[:, f] = params_fis[:, j]
        por = self.por.unsqueeze(0) * mult["POR"]
        perm = torch.stack([self.permi.unsqueeze(0) * mult["PERMI"], self.permj.unsqueeze(0) * mult["PERMJ"],
                            self.permk.unsqueeze(0) * mult["PERMK"]], dim=1)
        fcompleto = torch.cat([torch.ones(B, 1, device=fmult.device), fmult], dim=1)
        mapa_falha = fcompleto[:, self.fault_id.view(-1)].view(B, *self.fault_id.shape)
        estatico = torch.stack([
            por,
            torch.log10(torch.clamp(perm[:, 0], min=1e-6)),
            torch.log10(torch.clamp(perm[:, 1], min=1e-6)),
            torch.log10(torch.clamp(perm[:, 2], min=1e-6)),
            self.prof_norm.unsqueeze(0).expand(B, -1, -1, -1),
            torch.log10(torch.clamp(mapa_falha, min=1e-10)),
        ], dim=1)
        return estatico, por, perm

    def forward(self, params_fis):
        estatico, por, perm = self._empilhar(params_fis)
        estatico = (estatico - self.media_canais) / self.desvio_canais * self.mask
        return estatico, por, perm


# ==============================================================================
# PERDA FÍSICA (PINN) - EQUAÇÕES DO CMG GEM NOS BLOCOS ATIVOS
# ==============================================================================

class CMG_GEM_3D_PINN_Loss(nn.Module):
    """
    Resíduos físicos com a geometria real da malha (dx, dy, dz e profundidade do .sr3):
      1. Porosidade:        phi = phi0 - DPORMNR                         (se POROS na saída)
      2. Kozeny-Carman:     k = k0 (phi/phi0)^3 ((1-phi0)/(1-phi))^2       (se PERM e POROS)
      3. Histerese:         Sgr_hys <= Sg                                (se SGRHYS)
      4. Massa de CO2:      d/dt[phi sum(rho_p S_p x_p)] + div(sum rho_p x_p u_p) = 0
                            u_p = -k kr_p/mu_p (grad P - rho_p g grad D)  (Darcy 3D, trifásico)
    O termo 4 usa dm/dt por bloco (diferença central no tempo do Surrogate) e é normalizado
    pela soma das magnitudes de seus termos (resíduo relativo, adimensional).
    Canais ausentes usam valores típicos (DEN*, VIS*, KR* = S^2, frações de CO2).
    Os poços não entram como fonte: os blocos perfurados (e vizinhos) ficam fora do termo 4.
    """
    PADROES = {
        "G": {"rho": 600.0, "mu": 0.05, "x": 0.5},
        "O": {"rho": 750.0, "mu": 1.0, "x": 0.05},
        "W": {"rho": 1020.0, "mu": 0.8, "x": 0.01},
    }
    CANAIS_FASE = {
        "G": ("SG", "DENG", "KRG", "VISG", "Y_CO2"),
        "O": ("SO", "DENO", "KRO", "VISO", "X_CO2"),
        "W": ("SW", "DENW", "KRW", "VISW", "W_CO2"),
    }

    def __init__(self, grid_props, geometria, mascara, mascara_pocos=None, usar_pde="auto"):
        super().__init__()
        self.grid_props = [p.upper() for p in grid_props]
        t = lambda a: torch.as_tensor(np.ascontiguousarray(a, dtype=np.float32)).view(1, 1, *np.shape(a))
        self.register_buffer("mask", t(mascara))
        sem_pocos = np.asarray(mascara, dtype=np.float32)
        if mascara_pocos is not None:
            sem_pocos = sem_pocos * (~np.asarray(mascara_pocos, dtype=bool))
        self.register_buffer("mask_pde", t(sem_pocos))
        for nome in ("dx", "dy", "dz"):
            self.register_buffer(nome, torch.clamp(t(geometria[nome]), min=1e-3))
        self.register_buffer("prof", t(geometria["profundidade"]))
        possivel = "PRES" in self.grid_props and any(s in self.grid_props for s in SATURACOES)
        faltando = [c for fase in self.CANAIS_FASE.values() for c in fase[1:] if c not in self.grid_props]
        # "auto": a PDE de massa só entra com densidades, kr, viscosidades e frações de CO2 na saída.
        # Sem eles, ela usa valores típicos, não aprende nada e custa 2 decodificações extras por amostra.
        self.tem_pde = possivel and (not faltando if usar_pde == "auto" else bool(usar_pde))
        if possivel and not self.tem_pde:
            motivo = f"faltam {faltando} na saída" if usar_pde == "auto" else "PDE_CAMPO = False"
            print(f"    [PINN] PDE de massa de CO2 nos campos desligada ({motivo}).", flush=True)
        elif self.tem_pde and faltando:
            print(f"    [PINN] Canais ausentes (usando valores típicos): {faltando}", flush=True)
        # Algum termo físico depende dos campos 3D? Senão, nem é preciso decodificá-los.
        self.tem_termos_campo = (self.tem_pde or "POROS" in self.grid_props
                                 or {"SGRHYS", "SG"} <= set(self.grid_props))

    def _canal(self, campos, nome):
        if nome in self.grid_props:
            i = self.grid_props.index(nome)
            return campos[:, i:i + 1]
        return None

    @staticmethod
    def _vizinho(f, desloc, dim):
        n = f.shape[dim]
        idx = torch.clamp(torch.arange(n, device=f.device) + desloc, 0, n - 1)
        return torch.index_select(f, dim, idx)

    def _derivada(self, f, dim):
        """Diferença central não periódica; vizinho inativo ou fora da malha = sem fluxo."""
        h = {2: self.dx, 3: self.dy, 4: self.dz}[dim]
        f_p, f_m = self._vizinho(f, 1, dim), self._vizinho(f, -1, dim)
        m_p, m_m = self._vizinho(self.mask, 1, dim), self._vizinho(self.mask, -1, dim)
        f_p = torch.where(m_p > 0, f_p, f)
        f_m = torch.where(m_m > 0, f_m, f)
        dist = 0.5 * self._vizinho(h, -1, dim) + h + 0.5 * self._vizinho(h, 1, dim)
        return (f_p - f_m) / dist

    def _saturacoes(self, campos):
        s = {k: self._canal(campos, k) for k in SATURACOES}
        zero = torch.zeros_like(campos[:, :1])
        if s["SG"] is None:
            s["SG"] = zero
        if s["SW"] is None:
            s["SW"] = torch.clamp(1.0 - s["SG"] - (s["SO"] if s["SO"] is not None else 0.0), min=0.0)
        if s["SO"] is None:
            s["SO"] = torch.clamp(1.0 - s["SG"] - s["SW"], min=0.0)
        return s

    def _massa_e_fluxo(self, campos, por0, perm, com_fluxo):
        sat = self._saturacoes(campos)
        poros = self._canal(campos, "POROS")
        if poros is None:
            poros = por0.unsqueeze(1)
            dpor = self._canal(campos, "DPORMNR")
            if dpor is not None:
                poros = poros - dpor
        massa = 0.0
        fluxo = [0.0, 0.0, 0.0]
        if com_fluxo:
            pres = self._canal(campos, "PRES") * 1e3                         # kPa -> Pa
            grad_p = [self._derivada(pres, d) for d in (2, 3, 4)]
            grad_d = [self._derivada(self.prof, d) for d in (2, 3, 4)]
            k = [perm[:, i:i + 1] * 9.869e-16 for i in range(3)]             # mD -> m2
        for fase, (c_s, c_rho, c_kr, c_mu, c_x) in self.CANAIS_FASE.items():
            pad = self.PADROES[fase]
            s = sat[c_s]
            rho = self._canal(campos, c_rho)
            rho = rho if rho is not None else torch.full_like(s, pad["rho"])
            x = self._canal(campos, c_x)
            x = x if x is not None else torch.full_like(s, pad["x"])
            massa = massa + rho * s * x
            if com_fluxo:
                kr = self._canal(campos, c_kr)
                kr = kr if kr is not None else s ** 2
                mu = self._canal(campos, c_mu)
                mu = (mu if mu is not None else torch.full_like(s, pad["mu"])) * 1e-3   # cP -> Pa.s
                mob = kr / (mu + 1e-9)
                for d in range(3):
                    u = -k[d] * mob * (grad_p[d] - rho * 9.80665 * grad_d[d])
                    fluxo[d] = fluxo[d] + rho * x * u
        return poros * massa * self.mask, fluxo

    def forward(self, campos_t, campos_mais, campos_menos, dt_segundos, por0, perm):
        m = self.mask
        n = torch.sum(m) * campos_t.shape[0] + 1e-6
        zero = campos_t.sum() * 0.0
        partes = {"porosidade": zero, "kozeny_carman": zero, "histerese": zero, "massa_co2": zero}

        phi0 = por0.unsqueeze(1)
        poros = self._canal(campos_t, "POROS")
        dpor = self._canal(campos_t, "DPORMNR")
        if poros is not None:
            alvo = phi0 - (dpor if dpor is not None else 0.0)
            partes["porosidade"] = torch.sum(((poros - alvo) * m) ** 2) / n
        perm_c = self._canal(campos_t, "PERM")
        if perm_c is not None and poros is not None:
            phi0c = torch.clamp(phi0, 1e-3, 0.45)
            k0 = perm[:, :1]
            k_kc = k0 * (poros / phi0c) ** 3 * ((1.0 - phi0c) / (1.0 - poros + 1e-4)) ** 2
            partes["kozeny_carman"] = torch.sum((((perm_c - k_kc) / (k0 + 1e-6)) * m) ** 2) / n
        sgr, sg = self._canal(campos_t, "SGRHYS"), self._canal(campos_t, "SG")
        if sgr is not None and sg is not None:
            partes["histerese"] = torch.sum((F.relu(sgr - sg) * m) ** 2) / n

        if self.tem_pde:
            massa_t, fluxo = self._massa_e_fluxo(campos_t, por0, perm, com_fluxo=True)
            massa_p, _ = self._massa_e_fluxo(campos_mais, por0, perm, com_fluxo=False)
            massa_m, _ = self._massa_e_fluxo(campos_menos, por0, perm, com_fluxo=False)
            if torch.is_tensor(dt_segundos):
                dt_segundos = dt_segundos.view(-1, 1, 1, 1, 1)
            m_pde = self.mask_pde
            dmdt = (massa_p - massa_m) / dt_segundos * m_pde
            div = sum(self._derivada(fluxo[d], d + 2) for d in range(3)) * m_pde
            residuo = dmdt + div
            escala = torch.sum(dmdt ** 2 + div ** 2) + 1e-30
            partes["massa_co2"] = torch.sum(residuo ** 2) / escala

        total = sum(partes.values())
        return total, {k: float(v.detach()) for k, v in partes.items()}


# ==============================================================================
# DATASET COM CARREGAMENTO SOB DEMANDA
# ==============================================================================

class DatasetSimulacoesCMG(Dataset):
    """
    Cada item = (simulação, passo de tempo com mapas de malha). Só o passo sorteado é lido do disco.
    Com cache_gb > 0, os blocos ativos de cada snapshot lido ficam na memória (float16 escalado por
    canal, ~2 bytes por bloco ativo e canal), e as épocas seguintes não releem o .sr3.
    registros: [{"id", "sr3", "params_fis"(np.array d)}]
    series_config: {nome: (grupo, origem, variavel)}
    """

    def __init__(self, registros, grid_props, series_config, ni, nj, nk, normalizador, horizonte_dias=None,
                 cache_gb=0.0):
        if not registros:
            raise ValueError("Lista de simulações vazia.")
        self.registros = registros
        self.grid_props = list(grid_props)
        self.series_nomes = list(series_config)
        self.ni, self.nj, self.nk = ni, nj, nk
        self.normalizador = normalizador
        self.escalas = None
        self.escalas_series = None
        self.leitores, self.series, self.indice = [], [], []
        self.limite_cache = int(max(float(cache_gb or 0.0), 0.0) * 1024 ** 3)
        self._cache, self.bytes_cache = {}, 0

        for r_idx, reg in enumerate(registros):
            leitor = LeitorSR3(reg["sr3"], ni, nj, nk)
            passos = leitor.passos_com(self.grid_props)
            if not passos:
                disponiveis = sorted(leitor.passos_por_prop) or "nenhuma"
                raise ValueError(
                    f"'{reg['sr3']}' não tem mapas de malha de {self.grid_props} em SpatialProperties "
                    f"(propriedades gravadas: {disponiveis}). Rode os decks gerados pela etapa 1, que "
                    f"incluem *OUTSRF *GRID {' '.join(self.grid_props)} e *WSRF *GRID *TIME.")
            series = {}
            for nome, (grupo, origem, var) in series_config.items():
                series[nome] = leitor.serie(grupo, origem, var)
            self.leitores.append(leitor)
            self.series.append(series)
            for p in passos:
                self.indice.append((r_idx, p))

        # horizonte_dados_dias: último mapa simulado; horizonte_dias: normaliza t (pode incluir física além)
        self.horizonte_dados_dias = float(max(self.leitores[r].dias_master[p] for r, p in self.indice))
        self.horizonte_dias = float(horizonte_dias or self.horizonte_dados_dias)

    def definir_escalas(self, escalas, escalas_series):
        self.escalas = np.asarray(escalas, dtype=np.float32)
        self.escalas_series = np.asarray(escalas_series, dtype=np.float32)

    def ler_ativos(self, idx):
        """(C, n_ativos) em unidades físicas, do cache em memória quando possível."""
        if idx in self._cache:
            valores, escala = self._cache[idx]
            return valores.astype(np.float32) * escala
        r_idx, passo = self.indice[idx]
        dados = self.leitores[r_idx].ler_malha_ativos(self.grid_props, passo)
        if self.bytes_cache + 2 * dados.size <= self.limite_cache:
            # float16 dividido pelo máximo do canal: PRES em kPa passaria do limite do float16 (65504)
            escala = np.abs(dados).max(axis=1, keepdims=True)
            escala[escala == 0] = 1.0
            self._cache[idx] = ((dados / escala).astype(np.float16), escala.astype(np.float32))
            self.bytes_cache += 2 * dados.size
        return dados

    def ler_bruto(self, idx):
        leitor = self.leitores[self.indice[idx][0]]
        completo = np.zeros((len(self.grid_props), leitor.n_total), dtype=np.float32)
        completo[:, leitor.ativo] = self.ler_ativos(idx)
        return natural_para_3d(completo, self.ni, self.nj, self.nk)

    def matriz_ativos(self, normalizar=True, ao_progredir=None):
        """(n_snapshots, C, n_ativos) de todos os itens (POD). Todos os .sr3 precisam da mesma máscara."""
        n_ativos = self.leitores[0].n_ativos
        x = np.empty((len(self), len(self.grid_props), n_ativos), dtype=np.float32)
        for i in range(len(self)):
            if ao_progredir is not None:
                ao_progredir(i / len(self))
            dados = self.ler_ativos(i)
            if dados.shape[1] != n_ativos:
                raise ValueError(f"'{self.registros[self.indice[i][0]]['sr3']}' tem {dados.shape[1]} blocos "
                                 f"ativos; o primeiro .sr3 tem {n_ativos}. O POD exige a mesma máscara em todos.")
            x[i] = dados
        if normalizar and self.escalas is not None:
            x /= self.escalas[None, :, None]
        return x

    def valores_series(self, r_idx, dias):
        return np.array([np.interp(dias, *self.series[r_idx][n]) for n in self.series_nomes], dtype=np.float32)

    def metadados(self, idx):
        """(params_fis, params_norm, t_norm, séries normalizadas) de um item, sem ler os mapas."""
        r_idx, passo = self.indice[idx]
        dias = self.leitores[r_idx].dias_master[passo]
        series = self.valores_series(r_idx, dias)
        if self.escalas_series is not None:
            series = series / self.escalas_series
        params_fis = torch.as_tensor(self.registros[r_idx]["params_fis"], dtype=torch.float32)
        return (params_fis,
                self.normalizador.normalizar(params_fis),
                torch.tensor([dias / self.horizonte_dias], dtype=torch.float32),
                torch.from_numpy(series))

    def __len__(self):
        return len(self.indice)

    def __getitem__(self, idx):
        dyn = self.ler_bruto(idx)
        if self.escalas is not None:
            dyn = dyn / self.escalas[:, None, None, None]
        return (torch.from_numpy(dyn), *self.metadados(idx))


def estimar_escalas(dataset, mascara_3d, n_amostras=40, semente=0):
    """Escala por canal (percentil 99 de |valor| nos blocos ativos) e por série (máximo |valor|)."""
    rng = np.random.default_rng(semente)
    idxs = rng.choice(len(dataset), size=min(n_amostras, len(dataset)), replace=False)
    ativos = mascara_3d.astype(bool)
    amostras = [[] for _ in dataset.grid_props]
    for i in idxs:
        bruto = dataset.ler_bruto(int(i))
        for c in range(len(dataset.grid_props)):
            amostras[c].append(np.abs(bruto[c][ativos]))
    escalas = []
    for c, prop in enumerate(dataset.grid_props):
        fixa = escala_fixa(prop)
        if fixa is not None:
            escalas.append(fixa)
        else:
            escalas.append(max(float(np.percentile(np.concatenate(amostras[c]), 99)), 1e-6))
    escalas_series = []
    for nome in dataset.series_nomes:
        maximo = max(float(np.max(np.abs(s[nome][1]))) for s in dataset.series)
        escalas_series.append(max(maximo, 1.0))
    return np.array(escalas, dtype=np.float32), np.array(escalas_series, dtype=np.float32)


# ==============================================================================
# PERSISTÊNCIA
# ==============================================================================

def salvar_rom(caminho, model_ae, surrogate, metadados):
    na_cpu = lambda estado: {k: v.detach().cpu() for k, v in estado.items()}   # treinado na GPU abre na CPU
    pacote = {"ae_args": model_ae.args, "ae_estado": na_cpu(model_ae.state_dict()),
              "sur_args": surrogate.args, "sur_estado": na_cpu(surrogate.state_dict())}
    pacote.update(metadados)
    torch.save(pacote, caminho)
    tipo = "POD" if isinstance(model_ae, ROMPOD) else "Autoencoder"
    print(f"\n[SUCESSO] Modelo Reduzido ({tipo} + Surrogate) salvo em: {caminho}", flush=True)


def carregar_rom(caminho, device="cpu"):
    pacote = torch.load(caminho, map_location=device, weights_only=False)
    classe = ROMPOD if pacote.get("arquitetura") == "pod" else UniversalCMG3DAutoencoder
    model_ae = classe(**pacote["ae_args"]).to(device)
    model_ae.load_state_dict(pacote["ae_estado"])
    surrogate = UniversalLatentSurrogate(**pacote["sur_args"]).to(device)
    surrogate.load_state_dict(pacote["sur_estado"])
    model_ae.eval()
    surrogate.eval()
    return model_ae, surrogate, pacote
