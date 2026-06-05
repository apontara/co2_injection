#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# example py -3.12 EOS_COMPARISION_Mixtures.py --mix "CO2:0.9,N2:0.1"  --prop Z --Tlist "310,320,340" --Pmin 8e6 --Pmax 30e6 --nP 12 --ref 'CoolProp HEOS' --plot
"""
EOS comparison for pure fluids and mixtures:
- Libraries: CoolProp (HEOS/PR/SRK), teqp (GERG-2008, PC-SAFT)
- Your engine (mixture-capable): PR, SRK (with classical mixing rules)

Key points:
1) Correct cubic polynomial via (u,w):
   SRK: u=1, w=0
   PR : u=2, w=-1
2) Gas-like root: largest real root
3) Phase filter: supercritical + optional 2-phase exclusion via HEOS quality Q
4) teqp pressure FIX: P_total = rho*R*T + P_residual (get_pr returns residual)
5) No CSV export (as requested)
"""

import argparse
import numpy as np
import matplotlib.pyplot as plt

import CoolProp.CoolProp as CP
import teqp

R = 8.314462618  # J/mol/K (precise)


# Mixture parsing & CoolProp strings

def parse_mix_string(mix: str):
    """
    Parse: "CO2:0.9,N2:0.1" -> (["CO2","N2"], [0.9,0.1])
    Normalizes mole fractions to sum=1.
    """
    parts = [p.strip() for p in mix.split(",") if p.strip()]
    comps, xs = [], []
    for p in parts:
        if ":" not in p:
            raise ValueError(
                f"Invalid component entry '{p}'. Use NAME:xi, e.g. CO2:0.9")
        name, frac = p.split(":", 1)
        name = name.strip()
        xi = float(frac.strip())
        if xi < 0:
            raise ValueError(f"Negative fraction for {name}: {xi}")
        comps.append(name)
        xs.append(xi)

    s = float(sum(xs))
    if s <= 0:
        raise ValueError("Sum of fractions must be > 0.")
    xs = [xi / s for xi in xs]
    return comps, xs


def coolprop_fluid_string(backend: str, comps, xs):
    """
    Build CoolProp mixture string:
      f"{backend}::CO2[0.9]&N2[0.1]"
    """
    if len(comps) == 1:
        return f"{backend}::{comps[0]}"
    terms = [f"{c}[{x:.16g}]" for c, x in zip(comps, xs)]
    return f"{backend}::" + "&".join(terms)


# Phase filter helper (CoolProp HEOS)

def is_two_phase_heos(fluid_string_heos: str, T, P):
    """
    Returns True if CoolProp HEOS indicates 2-phase region (0<=Q<=1).
    If Q is not available, returns False.
    """
    try:
        Q = CP.PropsSI("Q", "T", float(T), "P", float(P), fluid_string_heos)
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


# teqp helpers (pressure FIX: total = ideal + residual)

def teqp_pressure_total_pure(model, T, rhomolar):
    """
    teqp.get_pr(T, rhovec) -> residual pressure contribution.
    Total pressure:
        P = rho*R*T + P_residual
    """
    rhomolar = float(rhomolar)
    T = float(T)
    rhovec = np.array([rhomolar], dtype=float)

    R_teqp = float(model.get_R(np.array([1.0], dtype=float)))
    P_res = float(model.get_pr(T, rhovec))
    P_ideal = rhomolar * R_teqp * T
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
    Pure-fluid teqp evaluation: solve rho_molar with corrected total pressure.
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


# CoolProp eval (pure or mixture)
def coolprop_eval(prop, backend, comps, xs, T, P):
    f = coolprop_fluid_string(backend, comps, xs)
    try:
        if prop == "Z":
            return float(CP.PropsSI("Z", "T", float(T), "P", float(P), f))
        else:
            return float(CP.PropsSI("D", "T", float(T), "P", float(P), f))
    except Exception:
        return np.nan


# Component properties from CoolProp (no hardcode properties data from the library)

def get_component_params_from_coolprop(comp_name: str):
    """
    Returns (Tc, Pc, omega, M) for a pure component via CoolProp HEOS backend.
    """
    f = f"HEOS::{comp_name}"
    Tc = float(CP.PropsSI("Tcrit", f))
    Pc = float(CP.PropsSI("pcrit", f))
    omega = float(CP.PropsSI("acentric", f))
    M = float(CP.PropsSI("M", f))  # kg/mol
    return Tc, Pc, omega, M


def get_mixture_critical_T_from_coolprop(comps, xs):
    """
    Best-effort: try CoolProp Tcrit for mixture; if it fails, fallback to x-weighted Tc.
    """
    f_heos = coolprop_fluid_string("HEOS", comps, xs)
    try:
        return float(CP.PropsSI("Tcrit", f_heos))
    except Exception:
        # fallback: mole-fraction weighted Tc of components (approx, only for filtering)
        Tcs = []
        for c in comps:
            Tc, _, _, _ = get_component_params_from_coolprop(c)
            Tcs.append(Tc)
        return float(sum(x * tc for x, tc in zip(xs, Tcs)))


def mixture_molar_mass(comps, xs):
    Ms = []
    for c in comps:
        _, _, _, Mi = get_component_params_from_coolprop(c)
        Ms.append(Mi)
    return float(sum(x * m for x, m in zip(xs, Ms)))  # kg/mol


# My engine: PR/SRK for mixtures (classical mixing rules, kij=0 default)

def pr_kappa(omega):
    return 0.37464 + 1.54226 * omega - 0.26992 * omega**2


def srk_kappa(omega):
    return 0.48 + 1.574 * omega - 0.176 * omega**2


def alpha_soave(kappa, Tr):
    return (1.0 + kappa * (1.0 - np.sqrt(Tr)))**2


def cubic_component_a0_b0(model: str, Tc, Pc):
    """
    Returns (a0, b0) for PR or SRK.
    """
    if model == "PR":
        a0 = 0.45724 * (R * R * Tc * Tc / Pc)
        b0 = 0.07780 * (R * Tc / Pc)
        return a0, b0
    if model == "SRK":
        a0 = 0.42748 * (R * R * Tc * Tc / Pc)
        b0 = 0.08664 * (R * Tc / Pc)
        return a0, b0
    raise ValueError("model must be 'PR' or 'SRK'")


def mix_a_b_PR_SRK(model: str, T, comps, xs, kij=None):
    """
    Classical vdW mixing:
      b_mix = Σ xi bi
      a_mix = Σi Σj xi xj sqrt(ai aj) (1 - kij_ij)
    Default kij = 0.
    """
    n = len(comps)
    if kij is None:
        kij = np.zeros((n, n), dtype=float)

    # component parameters
    a_i = np.zeros(n, dtype=float)
    b_i = np.zeros(n, dtype=float)

    for i, c in enumerate(comps):
        Tc, Pc, omega, _M = get_component_params_from_coolprop(c)
        Tr = float(T) / Tc

        if model == "PR":
            kappa = pr_kappa(omega)
        else:
            kappa = srk_kappa(omega)

        alpha = alpha_soave(kappa, Tr)
        a0, b0 = cubic_component_a0_b0(model, Tc, Pc)

        a_i[i] = a0 * alpha
        b_i[i] = b0

    # b_mix
    b_mix = float(np.dot(xs, b_i))

    # a_mix
    a_mix = 0.0
    for i in range(n):
        for j in range(n):
            a_ij = np.sqrt(a_i[i] * a_i[j]) * (1.0 - float(kij[i, j]))
            a_mix += xs[i] * xs[j] * a_ij

    return float(a_mix), float(b_mix)


def my_cubic_Z(model: str, T, P, comps, xs, kij=None):
    """
    Compute Z for mixture PR/SRK using correct cubic polynomial (u,w).
    """
    a_mix, b_mix = mix_a_b_PR_SRK(model, T, comps, xs, kij=kij)

    A = a_mix * float(P) / (R * R * float(T) * float(T))
    B = b_mix * float(P) / (R * float(T))

    if model == "PR":
        u, w = 2.0, -1.0
    else:
        u, w = 1.0, 0.0

    roots = cubic_Z_roots(A, B, u, w)
    return choose_gas_root(roots)


def myengine_eval(prop, key, T, P, comps, xs, kij=None):
    """
    Your engine (mixture-capable subset here): PR and SRK.
    """
    if key == "MY PR":
        Z = my_cubic_Z("PR", T, P, comps, xs, kij=kij)
        if prop == "Z":
            return Z
        Mmix = mixture_molar_mass(comps, xs)
        return rho_mass_from_Z(Z, T, P, Mmix)

    if key == "MY SRK":
        Z = my_cubic_Z("SRK", T, P, comps, xs, kij=kij)
        if prop == "Z":
            return Z
        Mmix = mixture_molar_mass(comps, xs)
        return rho_mass_from_Z(Z, T, P, Mmix)

    return np.nan


# Error summary & plots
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
    
    # Lista com o nome exato das chaves que você quer plotar
    modelos_desejados = ["CoolProp HEOS", "teqp GERG-2008", "teqp PC-SAFT", "MY PR", "CoolProp PR"]
    
    # Pressão Crítica do CO2 em MPa para bater com o eixo X (7.38 MPa)
    Pc_co2_mpa = 7.38
    
    for T in Tlist:
        plt.figure(figsize=(10, 5))
        
        # 1. Adiciona a linha vertical vermelha tracejada da pressão crítica
        plt.axvline(x=Pc_co2_mpa, color='red', linestyle='--', linewidth=1.5, label='_nolegend_')
        
        # 2. Adiciona o texto de rótulo (P crítico do CO2)
        plt.text(Pc_co2_mpa + 0.5, 0.1, '$P_{c}$ do $CO_2$ (7.38 MPa / 73.8 bar)', 
                 color='red', rotation=90, verticalalignment='bottom', fontsize=9)
        
        for key, byT in values_by_model.items():
            # FILTRO: Só entra no bloco de plotagem se o modelo estiver na lista desejada
            if key in modelos_desejados:
                y = byT[T]
                if np.any(np.isfinite(y)):
                    plt.plot(Pvec / 1e6, y, marker="o", linewidth=1, label=key)
                    
        plt.xlabel("Pressure [MPa]")
        plt.ylabel(ylab)
        
        # Ajusta o título para refletir o filtro e o marcador
        plt.title(f"{prop} vs Pressure @ T={T:g} K (Filtered with Critical P marker)")
        
        plt.grid(True, which="both", alpha=0.3)
        plt.legend(ncols=2, fontsize=8)
        plt.tight_layout()
        plt.show()


# =============================================================================
# Main
# =============================================================================
def main():
    p = argparse.ArgumentParser(
        description="Compare EOS for pure fluids and mixtures (CO2/N2/etc).")
    g = p.add_mutually_exclusive_group(required=False)
    g.add_argument("--fluid", default="", help="Pure fluid name (e.g., CO2).")
    g.add_argument("--mix", default="",
                   help='Mixture "CO2:0.9,N2:0.1" (mole fractions).')

    p.add_argument("--prop", choices=["Z", "rho"], default="Z")
    p.add_argument("--Tlist", default="310,320,340")
    p.add_argument("--Pmin", type=float, default=8e6)
    p.add_argument("--Pmax", type=float, default=30e6)
    p.add_argument("--nP", type=int, default=12)

    p.add_argument("--ref", default="teqp GERG-2008",
                   help="Reference key: 'teqp GERG-2008', 'CoolProp HEOS', 'CoolProp PR', etc.")

    p.add_argument("--phase_margin", type=float, default=0.5,
                   help="Margin above mixture Tc for supercritical filter [K].")
    p.add_argument("--use_Q_filter", action="store_true",
                   help="If set, uses CoolProp Q to exclude 2-phase points (recommended).")
    p.add_argument("--plot", action="store_true")

    args = p.parse_args()

    # Resolve comps/xs
    if args.mix.strip():
        comps, xs = parse_mix_string(args.mix.strip())
    else:
        fluid = (args.fluid.strip() if args.fluid.strip() else "CO2")
        comps, xs = [fluid], [1.0]

    Tlist = [float(x.strip()) for x in args.Tlist.split(",") if x.strip()]
    Pvec = np.linspace(args.Pmin, args.Pmax, args.nP)

    # Mixture critical temperature for filtering
    Tc_mix = get_mixture_critical_T_from_coolprop(comps, xs)

    # Mixture fluid string for HEOS phase check
    f_heos = coolprop_fluid_string("HEOS", comps, xs)

    # teqp models (NOTE: teqp here is pure CO2 only; mixtures would require mixture model setup)
    # For mixtures, keep teqp models out unless you implement teqp mixture models explicitly.
    # If user selects teqp ref with mixture, we stop with a clear error.
    gerg = teqp.make_model(
        {"kind": "GERG2008resid", "model": {"names": ["carbondioxide"]}})
    c = teqp.SAFTCoeffs()
    c.m = 2.0729
    c.sigma_Angstrom = 2.7852
    c.epsilon_over_k = 169.21
    pcsaft = teqp.PCSAFTEOS([c])

    # Model registry
    models = {
        "CoolProp HEOS": ("coolprop", "HEOS"),
        "CoolProp PR": ("coolprop", "PR"),
        "CoolProp SRK": ("coolprop", "SRK"),
        "MY PR": ("my", None),
        "MY SRK": ("my", None),
        # teqp only meaningful for pure CO2 in this script version
        "teqp GERG-2008": ("teqp", gerg),
        "teqp PC-SAFT": ("teqp", pcsaft),
    }

    if args.ref not in models:
        raise SystemExit(
            f"Reference '{args.ref}' not found. Available keys:\n{list(models.keys())}")

    # Block teqp ref for mixtures (unless you explicitly implement teqp mixture models)
    if len(comps) > 1 and models[args.ref][0] == "teqp":
        raise SystemExit(
            "You selected a teqp reference with a mixture.\n"
            "This script's teqp setup is pure CO2 only. Use a CoolProp reference for mixtures "
            "(e.g., --ref \"CoolProp HEOS\") or implement teqp mixture models."
        )

    # mixture molar mass (for rho in teqp pure CO2 ref is ok, for mixtures teqp is disabled)
    Mmix = mixture_molar_mass(comps, xs)

    rho_guess_state = {}
    values_by_model = {
        k: {T: np.full_like(Pvec, np.nan, dtype=float) for T in Tlist} for k in models}
    err_by_model = {k: [] for k in models if k != args.ref}

    n_skipped = 0
    for T in Tlist:
        for i, P in enumerate(Pvec):
            # supercritical filter
            if float(T) <= Tc_mix + float(args.phase_margin):
                n_skipped += 1
                continue

            # 2-phase filter via HEOS quality
            if args.use_Q_filter and is_two_phase_heos(f_heos, T, P):
                n_skipped += 1
                continue

            # reference value
            kind_ref, obj_ref = models[args.ref]
            if kind_ref == "coolprop":
                ref_val = coolprop_eval(args.prop, obj_ref, comps, xs, T, P)
            elif kind_ref == "teqp":
                # pure CO2 only
                M_co2 = float(CP.PropsSI("M", "HEOS::CO2"))
                ref_val = teqp_eval(args.prop, args.ref,
                                    obj_ref, T, P, M_co2, rho_guess_state)
            else:
                ref_val = myengine_eval(
                    args.prop, args.ref, T, P, comps, xs, kij=None)

            # evaluate all models
            for key, (kind, obj) in models.items():
                if kind == "coolprop":
                    val = coolprop_eval(args.prop, obj, comps, xs, T, P)
                elif kind == "teqp":
                    if len(comps) > 1:
                        val = np.nan
                    else:
                        M_co2 = float(CP.PropsSI("M", "HEOS::CO2"))
                        val = teqp_eval(args.prop, key, obj, T,
                                        P, M_co2, rho_guess_state)
                else:
                    val = myengine_eval(args.prop, key, T,
                                        P, comps, xs, kij=None)

                values_by_model[key][T][i] = val

            for key in err_by_model:
                e = rel_err_pct(values_by_model[key][T][i], ref_val)
                err_by_model[key].append(e)

    mix_label = args.mix.strip() if args.mix.strip() else comps[0]
    print(f"\nMixture/Fluid: {mix_label}")
    print(f"Mixture Tc used for filter: {Tc_mix:.6f} K")
    print(f"Skipped points due to phase filter: {n_skipped}")
    print(f"=== Summary: {args.prop} errors vs reference: {args.ref} ===")
    for key in err_by_model:
        s = summarize_errors(err_by_model[key])
        if s is None:
            print(f"{key}: no valid overlap")
        else:
            print(
                f"{key}: mean={s['mean']:.6f}% | RMSE={s['rmse']:.6f}% | max|e|={s['max_abs']:.6f}% | N={s['n']}")

    if args.plot:
        plot_curves(args.prop, Tlist, Pvec, values_by_model)


if __name__ == "__main__":
    main()
