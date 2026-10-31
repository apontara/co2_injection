"""
Amostragem por Hipercubo Latino (LHS) das incertezas e normalização das entradas do ROM.
"""

import numpy as np
import torch
from scipy.stats import norm, qmc, triang


class CustomLHSSampler:
    def __init__(self, dicionario_incertezas, seed=42):
        if not dicionario_incertezas or not isinstance(dicionario_incertezas, dict):
            raise ValueError("O dicionário CONFIG_INCERTEZAS está vazio ou em formato inválido.")
        self.config = dicionario_incertezas
        self.nomes_variaveis = list(dicionario_incertezas.keys())
        self.n_dim = len(self.nomes_variaveis)
        self.seed = seed

    def calcular_numero_simulacoes_calibracao(self, complexidade="padrao", fracao_validacao=0.20):
        fatores = {"minimo": 5, "padrao": 10, "alta_nao_linearidade": 15}
        fator = fatores.get(complexidade, 10)

        n_treino = self.n_dim * fator
        n_validacao = max(5, int(np.ceil(fracao_validacao * n_treino)))
        n_total = n_treino + n_validacao

        print("\n" + "=" * 78, flush=True)
        print(" DIMENSIONAMENTO DO HIPERCUBO LATINO (DoE PARA CALIBRAÇÃO DO ROM)", flush=True)
        print("=" * 78, flush=True)
        print(f" -> Variáveis Incertas Ativas (d = {self.n_dim}) : {self.nomes_variaveis}", flush=True)
        print(f" -> Simulações CMG para Treino         : {n_treino}", flush=True)
        print(f" -> Simulações CMG para Validação Cega : {n_validacao}", flush=True)
        print(f" -> TOTAL RECOMENDADO NO CMG           : {n_total} simulações", flush=True)
        print("=" * 78 + "\n", flush=True)
        return n_treino, n_validacao, n_total

    def transformar_uniformes(self, u_matrix):
        """Converte uma matriz U(0,1) (n, d) nos valores físicos de cada distribuição."""
        matriz_final = np.zeros_like(u_matrix, dtype=np.float64)
        for j, nome in enumerate(self.nomes_variaveis):
            spec = self.config[nome]
            u = u_matrix[:, j]
            dist = spec["dist"].lower()

            if dist == "uniform":
                matriz_final[:, j] = spec["low"] + u * (spec["high"] - spec["low"])
            elif dist == "loguniform":
                if spec["low"] <= 0 or spec["high"] <= 0:
                    raise ValueError(f"Variável '{nome}': distribuição 'loguniform' exige limites > 0.")
                log_min, log_max = np.log10(spec["low"]), np.log10(spec["high"])
                matriz_final[:, j] = 10.0 ** (log_min + u * (log_max - log_min))
            elif dist == "normal":
                vals = norm.ppf(np.clip(u, 1e-6, 1.0 - 1e-6), loc=spec["mean"], scale=spec["std"])
                matriz_final[:, j] = np.clip(vals, spec.get("low", -np.inf), spec.get("high", np.inf))
            elif dist == "triangular":
                low, mode, high = spec["low"], spec["mode"], spec["high"]
                c = (mode - low) / (high - low)
                matriz_final[:, j] = triang.ppf(u, c, loc=low, scale=(high - low))
            elif dist == "discrete":
                opcoes = np.array(spec["values"], dtype=np.float64)
                idx = np.clip(np.floor(u * len(opcoes)).astype(int), 0, len(opcoes) - 1)
                matriz_final[:, j] = opcoes[idx]
            else:
                raise ValueError(f"Distribuição '{dist}' inválida na variável '{nome}'.")
        return matriz_final

    def amostrar_lhs(self, n_amostras, seed=None):
        sampler = qmc.LatinHypercube(d=self.n_dim, seed=self.seed if seed is None else seed)
        matriz_final = self.transformar_uniformes(sampler.random(n=n_amostras))
        lista_cenarios = [
            {self.nomes_variaveis[j]: float(matriz_final[i, j]) for j in range(self.n_dim)}
            for i in range(n_amostras)
        ]
        return torch.from_numpy(matriz_final.astype(np.float32)), lista_cenarios


class NormalizadorEntradas:
    """
    Leva cada incerteza para [0, 1] antes de entrar no Surrogate.
    loguniform é normalizada em log10 (TRANSF de 1e-8 a 1e-4 vira 0..1 de forma uniforme);
    as demais usam os limites low/high (normal sem limites usa média ± 3 desvios).
    """

    def __init__(self, config_incertezas):
        self.nomes = list(config_incertezas)
        lo, hi, usa_log = [], [], []
        for nome in self.nomes:
            spec = config_incertezas[nome]
            dist = spec["dist"].lower()
            if dist == "loguniform":
                a, b, lg = np.log10(spec["low"]), np.log10(spec["high"]), True
            elif dist == "normal":
                a = spec.get("low", spec["mean"] - 3 * spec["std"])
                b = spec.get("high", spec["mean"] + 3 * spec["std"])
                lg = False
            elif dist == "discrete":
                a, b, lg = min(spec["values"]), max(spec["values"]), False
            else:
                a, b, lg = spec["low"], spec["high"], False
            if b <= a:
                b = a + 1.0
            lo.append(a)
            hi.append(b)
            usa_log.append(lg)
        self.lo = torch.tensor(lo, dtype=torch.float32)
        self.hi = torch.tensor(hi, dtype=torch.float32)
        self.usa_log = torch.tensor(usa_log, dtype=torch.bool)

    def normalizar(self, valores_fisicos):
        x = torch.as_tensor(valores_fisicos, dtype=torch.float32)
        lo, hi, lg = self.lo.to(x.device), self.hi.to(x.device), self.usa_log.to(x.device)
        x = torch.where(lg, torch.log10(torch.clamp(x, min=1e-30)), x)
        return (x - lo) / (hi - lo)
