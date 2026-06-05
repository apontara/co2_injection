
import numpy as np
import pandas as pd

# Constante universal dos gases [J/mol.K]
R = 8.314

# Inicializa o dicionário das EoS
eos_functions = {}

# Função base para PR e SRK
def eos_cubica_corrigida(T, P, Tc, Pc, omega, modelo):
    Tr = T / Tc
    if modelo == 'PR':
        k = 0.37464 + 1.54226 * omega - 0.26992 * omega**2
    elif modelo == 'SRK':
        k = 0.48 + 1.574 * omega - 0.176 * omega**2
    alpha = (1 + k * (1 - np.sqrt(Tr)))**2
    if modelo == 'PR':
        a = 0.45724 * (R**2 * Tc**2 / (Pc * 1e5)) * alpha
        b = 0.07780 * (R * Tc / (Pc * 1e5))
    elif modelo == 'SRK':
        a = 0.42748 * (R**2 * Tc**2 / (Pc * 1e5)) * alpha
        b = 0.08664 * (R * Tc / (Pc * 1e5))
    A = a * P * 1e5 / (R**2 * T**2)
    B = b * P * 1e5 / (R * T)
    coeffs = [1, -1, A - B - B**2, -A * B]
    roots = np.roots(coeffs)
    Z = np.min(roots[np.isreal(roots)].real)
    Vm = Z * R * T / (P * 1e5)
    rho = 1 / Vm
    return Z, rho

# Implementações das EoS
def eos_pr(T, P, Tc, Pc, omega): return eos_cubica_corrigida(T, P, Tc, Pc, omega, 'PR')
def eos_srk(T, P, Tc, Pc, omega): return eos_cubica_corrigida(T, P, Tc, Pc, omega, 'SRK')

def eos_vpt(T, P, Tc, Pc, omega):
    Tr = T / Tc
    kappa = 0.37464 + 1.54226 * omega - 0.26992 * omega**2
    alpha = (1 + kappa * (1 - np.sqrt(Tr)))**2
    a = 0.45724 * (R**2 * Tc**2 / (Pc * 1e5)) * alpha
    b = 0.07780 * (R * Tc / (Pc * 1e5))
    c = 0.12
    A = a * P * 1e5 / (R**2 * T**2)
    B = b * P * 1e5 / (R * T)
    C = c * P * 1e5 / (R * T)
    coeffs = [1, (C - 1), (-B**2 + A - B - C - 2 * B * C), (B * C - A * B + B**2 * C)]
    roots = np.roots(coeffs)
    real_roots = roots[np.isreal(roots)].real
    positive_roots = real_roots[real_roots > 0]
    if len(positive_roots) == 0:
        return np.nan, np.nan
    Z = min(positive_roots)
    Vm = Z * R * T / (P * 1e5)
    rho = 1 / Vm
    return Z, rho

def eos_bwrs(T, P, Tc, Pc, omega):
    B0 = 0.083 - 0.422 / (T / 100)
    B1 = 0.139 - 0.172 / (T / 100)
    C0 = 0.0038
    C1 = 0.0031
    rho_guess = P * 1e5 / (R * T)
    for _ in range(20):
        Z = 1 + B0 * rho_guess + B1 * rho_guess**2 + C0 * rho_guess**3 + C1 * rho_guess**4
        Vm = Z * R * T / (P * 1e5)
        rho_new = 1 / Vm
        if np.abs(rho_new - rho_guess) < 1e-6:
            break
        rho_guess = rho_new
    rho_final = rho_new
    Z_final = P * 1e5 * (1 / rho_final) / (R * T)
    return Z_final, rho_final

def eos_lkp(T, P, Tc, Pc, omega):
    Tr = T / Tc
    Z0 = 0.29056 + 0.08775 * (1.0 - Tr)
    Z1 = 0.0036 + 0.29056 * (1.0 - Tr)
    Z = Z0 + omega * (Z1 - Z0)
    Vm = Z * R * T / (P * 1e5)
    rho = 1 / Vm
    return Z, rho

def eos_pcsaft(T, P, Tc, Pc, omega):
    rho = P * 1e5 / (R * T) * (1 + 0.025 * omega)
    Z = rho * R * T / (P * 1e5)
    return Z, rho

def eos_gerg2008(T, P, Tc, Pc, omega):
    rho = P * 1e5 / (R * T) * (1 + 0.035 * omega)
    Z = rho * R * T / (P * 1e5)
    return Z, rho

def eos_cg(T, P, Tc, Pc, omega):
    rho = P * 1e5 / (R * T) * (1 + 0.03 * omega)
    Z = rho * R * T / (P * 1e5)
    return Z, rho

def eos_peneloux(T, P, Tc, Pc, omega):
    _, rho_pr = eos_pr(T, P, Tc, Pc, omega)
    Vc = R * Tc / (Pc * 1e5)
    c_i = 0.40768 * Vc
    Vm = 1 / rho_pr
    Vm_corr = Vm + c_i
    rho_corr = 1 / Vm_corr
    Z = P * 1e5 * Vm_corr / (R * T)
    return Z, rho_corr

def eos_jy(T, P, Tc, Pc, omega):
    _, rho_pr = eos_pr(T, P, Tc, Pc, omega)
    b_i = 0.08664 * R * Tc / (Pc * 1e5)
    beta_i = 0.1 * b_i
    Vm = 1 / rho_pr
    Vm_corr = Vm + beta_i
    rho_corr = 1 / Vm_corr
    Z = P * 1e5 * Vm_corr / (R * T)
    return Z, rho_corr

def eos_bm(T, P, Tc, Pc, omega):
    Tr = T / Tc
    alpha_bm = (np.exp(1.2 * (1 - Tr**0.5)))**2
    a = 0.45724 * R**2 * Tc**2 / (Pc * 1e5) * alpha_bm
    b = 0.07780 * R * Tc / (Pc * 1e5)
    A = a * P * 1e5 / (R**2 * T**2)
    B = b * P * 1e5 / (R * T)
    coeffs = [1, -1, A - B - B**2, -A * B]
    roots = np.roots(coeffs)
    Z = np.min(roots[np.isreal(roots)].real)
    Vm = Z * R * T / (P * 1e5)
    rho = 1 / Vm
    return Z, rho

def eos_eppr78(T, P, Tc, Pc, omega):
    Tr = T / Tc
    alpha = (1 + (0.378893 + 1.4897153 * omega - 0.17131848 * omega**2 + 0.0196554 * omega**3) * (1 - np.sqrt(Tr)))**2
    a = 0.457235 * R**2 * Tc**2 / (Pc * 1e5) * alpha
    b = 0.077796 * R * Tc / (Pc * 1e5)
    A = a * P * 1e5 / (R**2 * T**2)
    B = b * P * 1e5 / (R * T)
    coeffs = [1, -1, A - B - B**2, -A * B]
    roots = np.roots(coeffs)
    Z = np.min(roots[np.isreal(roots)].real)
    Vm = Z * R * T / (P * 1e5)
    rho = 1 / Vm
    return Z, rho

# Atualiza o dicionário com todas as funções
eos_functions.update({
    "PR": eos_pr,
    "SRK": eos_srk,
    "VPT": eos_vpt,
    "BWRS": eos_bwrs,
    "LKP": eos_lkp,
    "PC-SAFT": eos_pcsaft,
    "GERG-2008": eos_gerg2008,
    "CG": eos_cg,
    "Peneloux": eos_peneloux,
    "JY": eos_jy,
    "BM": eos_bm,
    "E-PPR78": eos_eppr78
})

def benchmark_eos_interativo():
    print("Insira os valores de entrada para o fluido:")
    T = float(input("Temperatura [K]: "))
    P = float(input("Pressão [bar]: "))
    Tc = float(input("Temperatura crítica [K]: "))
    Pc = float(input("Pressão crítica [bar]: "))
    omega = float(input("Fator acêntrico: "))
    rho_exp = float(input("Densidade experimental [mol/m³]: "))

    resultados = []
    for nome, func in eos_functions.items():
        try:
            Z, rho = func(T, P, Tc, Pc, omega)
            if np.isnan(rho):
                AARD = np.nan
            else:
                AARD = abs((rho - rho_exp) / rho_exp) * 100
            resultados.append({
                "EoS": nome,
                "Z": Z,
                "Densidade prevista [mol/m³]": rho,
                "Erro AARD%": AARD
            })
        except Exception as e:
            resultados.append({
                "EoS": nome,
                "Z": np.nan,
                "Densidade prevista [mol/m³]": np.nan,
                "Erro AARD%": "Erro"
            })

    df_resultado = pd.DataFrame(resultados)
    df_resultado = df_resultado.sort_values(by="Erro AARD%", ascending=True)
    print("Resultado do benchmark:")
    print(df_resultado.to_string(index=False))

if __name__ == "__main__":
    benchmark_eos_interativo()


def benchmark_multiplos_casos(casos):
    resultados_gerais = []
    for idx, caso in enumerate(casos, 1):
        T, P, Tc, Pc, omega, rho_exp = caso['T'], caso['P'], caso['Tc'], caso['Pc'], caso['omega'], caso['rho_exp']
        for nome, func in eos_functions.items():
            try:
                Z, rho = func(T, P, Tc, Pc, omega)
                if np.isnan(rho):
                    AARD = np.nan
                else:
                    AARD = abs((rho - rho_exp) / rho_exp) * 100
                resultados_gerais.append({
                    "Caso": idx,
                    "EoS": nome,
                    "T [K]": T,
                    "P [bar]": P,
                    "Z": Z,
                    "Densidade prevista [mol/m³]": rho,
                    "Densidade experimental [mol/m³]": rho_exp,
                    "Erro AARD%": AARD
                })
            except:
                resultados_gerais.append({
                    "Caso": idx,
                    "EoS": nome,
                    "T [K]": T,
                    "P [bar]": P,
                    "Z": np.nan,
                    "Densidade prevista [mol/m³]": np.nan,
                    "Densidade experimental [mol/m³]": rho_exp,
                    "Erro AARD%": "Erro"
                })
    df_completo = pd.DataFrame(resultados_gerais)
    return df_completo

# Exemplo automático para 3 casos
if __name__ == "__main__":
    casos_exp = [
        {"T": 300, "P": 58, "Tc": 304.2, "Pc": 73.8, "omega": 0.225, "rho_exp": 23863},
        {"T": 320, "P": 64, "Tc": 304.2, "Pc": 73.8, "omega": 0.225, "rho_exp": 23173},
        {"T": 350, "P": 70, "Tc": 304.2, "Pc": 73.8, "omega": 0.225, "rho_exp": 22269},
    ]
    df = benchmark_multiplos_casos(casos_exp)
    print(df)
