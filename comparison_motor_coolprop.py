#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# example:
# py -3.13 comparison_motor_coolprop.py --prop Z --ref "teqp GERG-2008" --Tlist "310,320,340" --Pmin 8e6 --Pmax 30e6 --nP 12 --use_Q_filter --export_csv --plot

"""
Comparador completo (CO2 puro) com:
- Bibliotecas: CoolProp (HEOS/PR/SRK), teqp (GERG-2008, PC-SAFT)
- Meu motor: PR, SRK, VPT, BM, E-PPR78, CG, Peneloux, JY, LKP (cúbicas)
- Meu motor (defensável): GERG-2008 e PC-SAFT via wrappers teqp

"""
# testesteste
import argparse
import csv
import numpy as np
import matplotlib.pyplot as plt

import CoolProp.CoolProp as CP
import teqp

# PyFluids (para propriedades base do fluido)
from pyfluids import Fluid, FluidsList

R = 8.314462618  # J/mol/K


# PyFluids: propriedades base do fluido (sem hardcode)

def _pyfluids_fluid_enum(fluid_name: str):
    """
    Mapeia nomes comuns para o enum do PyFluids.
    Ajuste/expanda conforme seus fluidos.
    """
    aliases = {
        "CO2": "CarbonDioxide",
        "CARBONDIOXIDE": "CarbonDioxide",
        "CARBON_DIOXIDE": "CarbonDioxide",
    }
    key = aliases.get(fluid_name.strip().upper(), fluid_name.strip())
    if not hasattr(FluidsList, key):
        raise ValueError(
            f"PyFluids: fluido '{fluid_name}' não encontrado em FluidsList. "
            f"Tente 'CarbonDioxide' ou ajuste o alias em _pyfluids_fluid_enum()."
        )
    return getattr(FluidsList, key)


def _get_attr_any(obj, names):
    for n in names:
        if hasattr(obj, n):
            return getattr(obj, n)
    raise AttributeError(
        f"Objeto {type(obj)} não tem nenhum dos atributos: {names}")


def get_fluid_props_no_hardcode(fluid_name: str):
    """
    Retorna (Tc[K], Pc[Pa], omega[-], M[kg/mol]) sem hardcode:
      - Tc, Pc, M: PyFluids (fallback CoolProp)
      - omega: CoolProp (acentric)
    """
    # 1) PyFluids para Tc, Pc, M
    try:
        fenum = _pyfluids_fluid_enum(fluid_name)
        f = Fluid(fenum)

        # Diferentes versões podem nomear diferente; tenta vários.
        Tc_raw = _get_attr_any(
            f, ["critical_temperature", "critical_temp", "T_critical"])
        Pc_Pa = float(_get_attr_any(
            f, ["critical_pressure", "critical_press", "P_critical"]))
        M_kg_mol = float(_get_attr_any(
            f, ["molar_mass", "molar_mass_kg_per_mol", "M"]))

        # PyFluids frequentemente usa SIWithCelsiusAndPercents => Tc em °C.
        # Se Tc_raw parecer "Celsius" (ex: ~31 para CO2), converte para Kelvin.
        Tc_raw = float(Tc_raw)
        Tc_K = Tc_raw + 273.15 if Tc_raw < 200.0 else Tc_raw

    except Exception:
        # Fallback CoolProp (ainda sem hardcode)
        Tc_K = float(CP.PropsSI("Tcrit", fluid_name))
        Pc_Pa = float(CP.PropsSI("Pcrit", fluid_name))
        M_kg_mol = float(CP.PropsSI("M", fluid_name))

    # 2) omega via CoolProp (sem hardcode)
    try:
        omega = float(CP.PropsSI("acentric", fluid_name))
    except Exception:
        omega = float(CP.PropsSI("acentric_factor", fluid_name))

    return Tc_K, Pc_Pa, omega, M_kg_mol


# Phase filter helpers (CoolProp HEOS)

def is_two_phase_heos(fluid, T, P):
    """Returns True if CoolProp HEOS indicates 2-phase region (0<=Q<=1)."""
    try:
        Q = CP.PropsSI("Q", "T", float(T), "P", float(P), f"HEOS::{fluid}")
        return (0.0 <= Q <= 1.0)
    except Exception:
        return False


# Cubic EOS general form (u,w)

def cubic_Z_roots(A, B, u, w):
    """
    General cubic EOS in Z:
      Z^3 - (1 - B) Z^2 + (A - uB - B^2) Z - (A B + w B^2 + w B^3) = 0

    SRK: u=1, w=0
    PR : u=2, w=-1
    """
    c3 = 1.0
    c2 = -(1.0 - B)
    c1 = (A - u * B - B * B)
    c0 = -(A * B + w * B * B + w * B * B * B)
    roots = np.roots([c3, c2, c1, c0])
    return np.real(roots[np.isreal(roots)])


def choose_gas_root(roots):
    if roots.size == 0:
        return np.nan
    z = np.max(roots)
    if not np.isfinite(z) or z <= 0:
        return np.nan
    return float(z)


def rho_mass_from_Z(Z, T, P, M_kg_per_mol):
    Vm = Z * R * T / P
    if not np.isfinite(Vm) or Vm <= 0:
        return np.nan
    return float((1.0 / Vm) * M_kg_per_mol)


# teqp helpers (CORRIGIDO: pressão total = ideal + residual)

def teqp_pressure_total_pure(model, T, rhomolar):
    """
    IMPORTANT:
    teqp.get_pr(T, rhovec) -> pressão RESIDUAL (não-ideal).
    Pressão total:
        P = rho*R*T + P_residual
    """
    rhomolar = float(rhomolar)
    T = float(T)
    rhovec = np.array([rhomolar], dtype=float)

    R_teqp = float(model.get_R(np.array([1.0], dtype=float)))
    P_res = float(model.get_pr(T, rhovec))          # residual
    P_ideal = rhomolar * R_teqp * T                 # ideal
    return P_ideal + P_res


def solve_rhomolar_bisect_pure(model, T, P_target, rho_guess, max_expand=80, it=80):
    rho_guess = max(float(rho_guess), 1e-12)

    rho_low = max(rho_guess * 0.2, 1e-12)
    rho_high = max(rho_guess * 2.0, 1e-12)

    try:
        P_low = teqp_pressure_total_pure(model, T, rho_low)
        P_high = teqp_pressure_total_pure(model, T, rho_high)
    except Exception:
        return np.nan

    # Expand bracket until P_low <= P_target <= P_high
    for _ in range(max_expand):
        if np.isfinite(P_low) and np.isfinite(P_high) and (P_low <= P_target <= P_high):
            break

        if P_target < P_low:
            rho_low *= 0.5
            try:
                P_low = teqp_pressure_total_pure(model, T, rho_low)
            except Exception:
                return np.nan
        else:
            rho_high *= 2.0
            try:
                P_high = teqp_pressure_total_pure(model, T, rho_high)
            except Exception:
                return np.nan
    else:
        return np.nan

    # Bisection
    for _ in range(it):
        rho_mid = 0.5 * (rho_low + rho_high)
        try:
            P_mid = teqp_pressure_total_pure(model, T, rho_mid)
        except Exception:
            return np.nan

        if not np.isfinite(P_mid):
            return np.nan

        if abs(P_mid - P_target) < max(50.0, 1e-9 * P_target):
            return rho_mid

        if P_mid < P_target:
            rho_low = rho_mid
        else:
            rho_high = rho_mid

    return 0.5 * (rho_low + rho_high)


def teqp_eval(prop, model_key, model, T, P, M, rho_guess_state):
    """
    Resolve rho_molar via pressão total corrigida, depois calcula:
      Z = P / (rho*R*T)
      rho_mass = rho_molar * M
    """
    T = float(T)
    P = float(P)

    R_teqp = float(model.get_R(np.array([1.0], dtype=float)))

    guess = rho_guess_state.get((model_key, T), None)
    if guess is None or (not np.isfinite(guess)) or guess <= 0:
        guess = max(P / (R_teqp * T), 1e-12)

    rhom = solve_rhomolar_bisect_pure(model, T, P, guess)
    if not np.isfinite(rhom) or rhom <= 0:
        rho_guess_state[(model_key, T)] = guess
        return np.nan

    rho_guess_state[(model_key, T)] = rhom

    Z = P / (rhom * R_teqp * T)
    rho_mass = rhom * M
    return float(Z) if prop == "Z" else float(rho_mass)


# MY ENGINE: Cubics and variants

class MyCubicBase:
    def __init__(self, T, P, Tc, Pc, omega):
        self.T = float(T)
        self.P = float(P)
        self.Tc = float(Tc)
        self.Pc = float(Pc)
        self.omega = float(omega)

    def alpha(self, Tr):
        raise NotImplementedError

    def a0_b0(self):
        raise NotImplementedError

    def u_w(self):
        raise NotImplementedError

    def Z(self):
        Tr = self.T / self.Tc
        a0, b0 = self.a0_b0()
        a = a0 * self.alpha(Tr)
        b = b0

        A = a * self.P / (R * R * self.T * self.T)
        B = b * self.P / (R * self.T)

        u, w = self.u_w()
        roots = cubic_Z_roots(A, B, u, w)
        return choose_gas_root(roots)

    def Z_rho(self, M):
        Z = self.Z()
        rho = rho_mass_from_Z(
            Z, self.T, self.P, M) if np.isfinite(Z) else np.nan
        return (float(Z) if np.isfinite(Z) else np.nan,
                float(rho) if np.isfinite(rho) else np.nan)


class MyPR(MyCubicBase):
    def alpha(self, Tr):
        k = 0.37464 + 1.54226 * self.omega - 0.26992 * self.omega ** 2
        return (1 + k * (1 - np.sqrt(Tr))) ** 2

    def a0_b0(self):
        a0 = 0.45724 * (R * R * self.Tc * self.Tc / self.Pc)
        b0 = 0.07780 * (R * self.Tc / self.Pc)
        return a0, b0

    def u_w(self):
        return 2.0, -1.0


class MySRK(MyCubicBase):
    def alpha(self, Tr):
        k = 0.48 + 1.574 * self.omega - 0.176 * self.omega ** 2
        return (1 + k * (1 - np.sqrt(Tr))) ** 2

    def a0_b0(self):
        a0 = 0.42748 * (R * R * self.Tc * self.Tc / self.Pc)
        b0 = 0.08664 * (R * self.Tc / self.Pc)
        return a0, b0

    def u_w(self):
        return 1.0, 0.0


class MyVPT(MyPR):
    def __init__(self, T, P, Tc, Pc, omega, C=0.4):
        super().__init__(T, P, Tc, Pc, omega)
        self.C = float(C)

    def Z(self):
        Tr = self.T / self.Tc
        a0, b0 = self.a0_b0()
        a = a0 * self.alpha(Tr)
        b = b0

        A = a * self.P / (R * R * self.T * self.T)
        B = b * self.P / (R * self.T)
        C = self.C

        c2 = -(1.0 - B)
        c1 = A - 3.0 * B**2 - 2.0 * B - C * B
        c0 = -(A * B - B**2 - B**3 - C * B**2)

        roots = np.roots([1.0, c2, c1, c0])
        r = np.real(roots[np.isreal(roots)])
        return choose_gas_root(r)


class MyBM(MyPR):
    def alpha(self, Tr):
        k = 0.375 + 1.54 * self.omega - 0.27 * self.omega ** 2
        return (1 + k * (1 - np.sqrt(Tr))) ** 2 * (1 - 0.001 * (Tr - 1) ** 2)


class MyEPPR78(MyPR):
    def __init__(self, T, P, Tc, Pc, omega, theta=0.02):
        super().__init__(T, P, Tc, Pc, omega)
        self.theta = float(theta)

    def alpha(self, Tr):
        k = 0.37464 + 1.54226 * self.omega - 0.26992 * self.omega ** 2
        base = (1 + k * (1 - np.sqrt(Tr))) ** 2
        return base * (1 + self.theta * (1 - Tr) ** 2)


class MyCG(MyCubicBase):
    def __init__(self, T, P, Tc, Pc, omega, alpha_type="twu"):
        super().__init__(T, P, Tc, Pc, omega)
        self.alpha_type = str(alpha_type).lower()

    def alpha(self, Tr):
        if self.alpha_type == "twu":
            m = 0.48 + 1.574 * self.omega - 0.176 * self.omega ** 2
        elif self.alpha_type == "soave":
            m = 0.37464 + 1.54226 * self.omega - 0.26992 * self.omega ** 2
        else:
            m = 0.3 + 1.2 * self.omega
        return (1 + m * (1 - np.sqrt(Tr))) ** 2

    def a0_b0(self):
        a0 = 0.45724 * (R * R * self.Tc * self.Tc / self.Pc)
        b0 = 0.08664 * (R * self.Tc / self.Pc)
        return a0, b0

    def u_w(self):
        return 1.0, 0.0


class MyPeneloux(MyPR):
    def __init__(self, T, P, Tc, Pc, omega, c=0.02e-3):
        super().__init__(T, P, Tc, Pc, omega)
        self.c = float(c)

    def Z_rho(self, M):
        Z = self.Z()
        if not np.isfinite(Z):
            return np.nan, np.nan
        Vm = Z * R * self.T / self.P + self.c
        if not np.isfinite(Vm) or Vm <= 0:
            return np.nan, np.nan
        return float(Z), float((1.0 / Vm) * M)


class MyJY(MyPR):
    def __init__(self, T, P, Tc, Pc, omega, delta=0.015e-3):
        super().__init__(T, P, Tc, Pc, omega)
        self.delta = float(delta)

    def Z_rho(self, M):
        Z = self.Z()
        if not np.isfinite(Z):
            return np.nan, np.nan
        Vm = Z * R * self.T / self.P + self.delta
        if not np.isfinite(Vm) or Vm <= 0:
            return np.nan, np.nan
        return float(Z), float((1.0 / Vm) * M)


class MyLKP_simple:
    def __init__(self, T, P, Tc, Pc, omega):
        self.T = float(T)
        self.P = float(P)
        self.Tc = float(Tc)
        self.Pc = float(Pc)
        self.omega = float(omega)
        self.Tr = self.T / self.Tc
        self.Pr = self.P / self.Pc

    def Z_rho(self, M):
        Z0 = 1 + (self.Pr / self.Tr) * 0.1
        Z1 = (self.Pr / self.Tr) * 0.05
        Z = float(Z0 + self.omega * Z1)
        rho = rho_mass_from_Z(Z, self.T, self.P, M)
        return Z, rho


# MY ENGINE: GERG-2008 and PC-SAFT as teqp wrappers

class MyTEQPWrapper:
    def __init__(self, model, key_name):
        self.model = model
        self.key_name = key_name

    def eval(self, prop, T, P, M, rho_guess_state):
        return teqp_eval(prop, self.key_name, self.model, T, P, M, rho_guess_state)


# Engine dispatcher

def myengine_eval(prop, key, T, P, Tc, Pc, omega, M, teqp_wrappers, rho_guess_state):
    T = float(T)
    P = float(P)

    if key == "MY PR":
        Z, rho = MyPR(T, P, Tc, Pc, omega).Z_rho(M)
        return Z if prop == "Z" else rho
    if key == "MY SRK":
        Z, rho = MySRK(T, P, Tc, Pc, omega).Z_rho(M)
        return Z if prop == "Z" else rho
    if key == "MY VPT":
        Z, rho = MyVPT(T, P, Tc, Pc, omega, C=0.4).Z_rho(M)
        return Z if prop == "Z" else rho
    if key == "MY BM":
        Z, rho = MyBM(T, P, Tc, Pc, omega).Z_rho(M)
        return Z if prop == "Z" else rho
    if key == "MY E-PPR78":
        Z, rho = MyEPPR78(T, P, Tc, Pc, omega, theta=0.02).Z_rho(M)
        return Z if prop == "Z" else rho
    if key == "MY CG":
        Z, rho = MyCG(T, P, Tc, Pc, omega, alpha_type="twu").Z_rho(M)
        return Z if prop == "Z" else rho
    if key == "MY Peneloux":
        Z, rho = MyPeneloux(T, P, Tc, Pc, omega, c=0.02e-3).Z_rho(M)
        return Z if prop == "Z" else rho
    if key == "MY JY":
        Z, rho = MyJY(T, P, Tc, Pc, omega, delta=0.015e-3).Z_rho(M)
        return Z if prop == "Z" else rho
    if key == "MY LKP-simple":
        Z, rho = MyLKP_simple(T, P, Tc, Pc, omega).Z_rho(M)
        return Z if prop == "Z" else rho

    if key in teqp_wrappers:
        return teqp_wrappers[key].eval(prop, T, P, M, rho_guess_state)

    return np.nan


# CoolProp eval

def coolprop_eval(prop, backend, fluid, T, P):
    f = f"{backend}::{fluid}"
    try:
        if prop == "Z":
            return float(CP.PropsSI("Z", "T", float(T), "P", float(P), f))
        else:
            return float(CP.PropsSI("D", "T", float(T), "P", float(P), f))
    except Exception:
        return np.nan


# Errors, CSV, plots

def rel_err_pct(val, ref):
    if (not np.isfinite(val)) or (not np.isfinite(ref)) or ref == 0:
        return np.nan
    return 100.0 * (val - ref) / ref


def summarize_errors(err_list):
    e = np.array([x for x in err_list if np.isfinite(x)], dtype=float)
    if e.size == 0:
        return None
    return {
        "mean": float(np.mean(e)),
        "rmse": float(np.sqrt(np.mean(e ** 2))),
        "max_abs": float(np.max(np.abs(e))),
        "n": int(e.size),
    }


def plot_curves(prop, Tlist, Pvec, values_by_model):
    ylab = "Z [-]" if prop == "Z" else "Density [kg/m³]"
    for T in Tlist:
        plt.figure(figsize=(10, 5))
        for key, byT in values_by_model.items():
            y = byT[T]
            if np.any(np.isfinite(y)):
                plt.plot(Pvec / 1e6, y, marker="o", linewidth=1, label=key)
        plt.xlabel("Pressure [MPa]")
        plt.ylabel(ylab)
        plt.title(
            f"{prop} vs Pressure @ T={T:g} K (supercritical/1-phase filtered)")
        plt.grid(True, which="both", alpha=0.3)
        plt.legend(ncols=2, fontsize=8)
        plt.tight_layout()
        plt.show()


# Main
def main():
    p = argparse.ArgumentParser(
        description="CO2 pure: compare libraries vs your engine.")
    p.add_argument("--fluid", default="CO2")
    p.add_argument("--prop", choices=["Z", "rho"], default="Z")
    p.add_argument("--Tlist", default="310,320,340")
    p.add_argument("--Pmin", type=float, default=8e6)
    p.add_argument("--Pmax", type=float, default=30e6)
    p.add_argument("--nP", type=int, default=12)

    p.add_argument("--ref", default="teqp GERG-2008",
                   help="Reference key: 'teqp GERG-2008', 'CoolProp HEOS', 'CoolProp PR', etc.")

    # Tc default agora vem do PyFluids/CoolProp (sem hardcode)
    p.add_argument("--Tc", type=float, default=None,
                   help="Critical temperature for filtering [K]. Default: from PyFluids/CoolProp.")
    p.add_argument("--phase_margin", type=float, default=0.5,
                   help="Margin above Tc for supercritical filter [K].")
    p.add_argument("--use_Q_filter", action="store_true",
                   help="If set, uses CoolProp Q to exclude 2-phase points (recommended).")

    p.add_argument("--export_csv", action="store_true")
    p.add_argument("--csv_name", default="")
    p.add_argument("--plot", action="store_true")
    args = p.parse_args()

    Tlist = [float(x.strip()) for x in args.Tlist.split(",") if x.strip()]
    Pvec = np.linspace(args.Pmin, args.Pmax, args.nP)

    # Propriedades do fluido (sem hardcode)
    Tc, Pc, omega, M = get_fluid_props_no_hardcode(args.fluid)

    # Tc do filtro pode ser sobrescrito por --Tc
    Tc_filter = float(args.Tc) if (args.Tc is not None) else Tc

    # teqp models (CO2 puro)
    # OBS: teqp model names para CO2 são "carbondioxide" no GERG2008resid
    gerg = teqp.make_model(
        {"kind": "GERG2008resid", "model": {"names": ["carbondioxide"]}})

    c = teqp.SAFTCoeffs()
    c.m = 2.0729
    c.sigma_Angstrom = 2.7852
    c.epsilon_over_k = 169.21
    pcsaft = teqp.PCSAFTEOS([c])

    teqp_wrappers = {
        "MY GERG-2008": MyTEQPWrapper(gerg, "MY GERG-2008"),
        "MY PC-SAFT": MyTEQPWrapper(pcsaft, "MY PC-SAFT"),
    }

    # model registry
    models = {
        "CoolProp HEOS": ("coolprop", "HEOS"),
        "CoolProp PR": ("coolprop", "PR"),
        "CoolProp SRK": ("coolprop", "SRK"),
        "teqp GERG-2008": ("teqp", gerg),
        "teqp PC-SAFT": ("teqp", pcsaft),

        "MY PR": ("my", None),
        "MY SRK": ("my", None),
        "MY VPT": ("my", None),
        "MY BM": ("my", None),
        "MY E-PPR78": ("my", None),
        "MY CG": ("my", None),
        "MY Peneloux": ("my", None),
        "MY JY": ("my", None),
        "MY LKP-simple": ("my", None),

        "MY GERG-2008": ("my", None),
        "MY PC-SAFT": ("my", None),
    }

    if args.ref not in models:
        raise SystemExit(
            f"Reference '{args.ref}' not found. Available keys:\n{list(models.keys())}")

    rho_guess_state = {}
    values_by_model = {
        k: {T: np.full_like(Pvec, np.nan, dtype=float) for T in Tlist} for k in models}
    rows = []
    err_by_model = {k: [] for k in models if k != args.ref}

    n_skipped = 0
    for T in Tlist:
        for i, P in enumerate(Pvec):
            # supercritical filter (usa Tc_filter)
            if T <= Tc_filter + args.phase_margin:
                n_skipped += 1
                continue

            # 2-phase filter using Q
            if args.use_Q_filter and is_two_phase_heos(args.fluid, T, P):
                n_skipped += 1
                continue

            # reference value
            kind_ref, obj_ref = models[args.ref]
            if kind_ref == "coolprop":
                ref_val = coolprop_eval(args.prop, obj_ref, args.fluid, T, P)
            elif kind_ref == "teqp":
                ref_val = teqp_eval(args.prop, args.ref,
                                    obj_ref, T, P, M, rho_guess_state)
            else:
                ref_val = myengine_eval(
                    args.prop, args.ref, T, P, Tc, Pc, omega, M, teqp_wrappers, rho_guess_state)

            rec = {"T[K]": float(T), "P[Pa]": float(P)}

            for key, (kind, obj) in models.items():
                if kind == "coolprop":
                    val = coolprop_eval(args.prop, obj, args.fluid, T, P)
                elif kind == "teqp":
                    val = teqp_eval(args.prop, key, obj, T,
                                    P, M, rho_guess_state)
                else:
                    val = myengine_eval(
                        args.prop, key, T, P, Tc, Pc, omega, M, teqp_wrappers, rho_guess_state)

                values_by_model[key][T][i] = val
                rec[f"{args.prop}[{key}]"] = val

            for key in err_by_model:
                e = rel_err_pct(rec[f"{args.prop}[{key}]"], ref_val)
                rec[f"err_%[{key}]-vs-{args.ref}"] = e
                err_by_model[key].append(e)

            rows.append(rec)

    print(
        f"\nFluid base (no hardcode): Tc={Tc:.6f} K | Pc={Pc:.3f} Pa | omega={omega:.6f} | M={M:.9f} kg/mol")
    if args.Tc is not None:
        print(f"Filter Tc override (--Tc): Tc_filter={Tc_filter:.6f} K")
    print(f"Skipped points due to phase filter: {n_skipped}")
    print(f"=== Summary: {args.prop} errors vs reference: {args.ref} ===")
    for key in err_by_model:
        s = summarize_errors(err_by_model[key])
        if s is None:
            print(f"{key}: no valid overlap")
        else:
            print(
                f"{key}: mean={s['mean']:.6f}% | RMSE={s['rmse']:.6f}% | max|e|={s['max_abs']:.6f}% | N={s['n']}")

    # CSV opcional (sem adicionar Tc/Pc/omega/M no arquivo)
    if args.export_csv:
        if not args.csv_name.strip():
            safe_ref = args.ref.replace(" ", "_").replace(
                ":", "_").replace("/", "_")
            args.csv_name = f"CO2_{args.prop}_ALL_vs_{safe_ref}.csv"

        header = ["T[K]", "P[Pa]"]
        for key in models:
            header.append(f"{args.prop}[{key}]")
        for key in err_by_model:
            header.append(f"err_%[{key}]-vs-{args.ref}")

        with open(args.csv_name, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=header, extrasaction="ignore")
            w.writeheader()
            for r in rows:
                w.writerow(r)

        print(f"\nCSV saved: {args.csv_name}")

    if args.plot:
        plot_curves(args.prop, Tlist, Pvec, values_by_model)


if __name__ == "__main__":
    main()
