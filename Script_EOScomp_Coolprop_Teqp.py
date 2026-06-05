#!/usr/bin/env python3
# -*- coding: utf-8 -*-
#Example 
# py -3.12 Script_EOScomp_Coolprop_Teqp.py --prop Z --ref PR --panel --plot_errors --export_csv
# py -3.12 Script_EOScomp_Coolprop_Teqp.py--prop Z --ref GERG --panel --plot_errors --scale_mode global --export_csv
# py -3.12 Script_EOScomp_Coolprop_Teqp.py --prop rho --ref PR --Tmin 305 --Tmax 500 --Pmin 7e6 --Pmax 30e6 --panel --plot_errors --export_csv
# py -3.12 Script_EOScomp_Coolprop_Teqp.py --prop rho --ref PR --panel --plot_errors --export_csv



import argparse
import csv
import numpy as np
import matplotlib.pyplot as plt

import CoolProp.CoolProp as CP
import teqp


# ----------------------------
# teqp: P(T,rho) and robust rho(T,P) solver for PURE fluid
# ----------------------------
def teqp_pressure_pure(model, T, rhomolar):
    return float(model.get_pr(T, np.array([rhomolar])))

def solve_rhomolar_bisect_pure(model, T, P_target, rho_guess, max_expand=70, it=70):
    rho_low = max(rho_guess * 0.2, 1e-9)
    rho_high = max(rho_guess * 2.0, 1e-9)

    try:
        P_low = teqp_pressure_pure(model, T, rho_low)
        P_high = teqp_pressure_pure(model, T, rho_high)
    except Exception:
        return np.nan

    for _ in range(max_expand):
        if np.isfinite(P_low) and np.isfinite(P_high) and (P_low <= P_target <= P_high):
            break
        if P_target < P_low:
            rho_low *= 0.5
            try:
                P_low = teqp_pressure_pure(model, T, rho_low)
            except Exception:
                return np.nan
        else:
            rho_high *= 2.0
            try:
                P_high = teqp_pressure_pure(model, T, rho_high)
            except Exception:
                return np.nan
    else:
        return np.nan

    for _ in range(it):
        rho_mid = 0.5 * (rho_low + rho_high)
        try:
            P_mid = teqp_pressure_pure(model, T, rho_mid)
        except Exception:
            return np.nan

        if not np.isfinite(P_mid):
            return np.nan

        if abs(P_mid - P_target) < max(50.0, 1e-8 * P_target):
            return rho_mid

        if P_mid < P_target:
            rho_low = rho_mid
        else:
            rho_high = rho_mid

    return 0.5 * (rho_low + rho_high)


def compute_grids_teqp_pure(model, Tmin, Tmax, nT, Pmin, Pmax, nP, M_kg_per_mol):
    """
    Returns T, P, TT, PP, rho_mass_grid [kg/m3], Z_grid [-]
    """
    T = np.linspace(Tmin, Tmax, nT)
    P = np.logspace(np.log10(Pmin), np.log10(Pmax), nP)
    TT, PP = np.meshgrid(T, P)

    rho_mass = np.full(TT.shape, np.nan, dtype=float)
    Z = np.full(TT.shape, np.nan, dtype=float)

    R = float(model.get_R(np.array([1.0])))

    for j in range(nT):
        Tj = float(TT[0, j])
        rho_guess = max(Pmin / (R * Tj), 1e-9)

        for i in range(nP):
            Tij = float(TT[i, j])
            Pij = float(PP[i, j])

            rhom = solve_rhomolar_bisect_pure(model, Tij, Pij, rho_guess)
            if np.isfinite(rhom) and rhom > 0:
                rho_mass[i, j] = rhom * M_kg_per_mol
                Z[i, j] = Pij / (rhom * R * Tij)
                rho_guess = rhom
            else:
                rho_mass[i, j] = np.nan
                Z[i, j] = np.nan
                rho_guess = max(Pij / (R * Tij), 1e-9)

    return T, P, TT, PP, rho_mass, Z


# ----------------------------
# CoolProp grids (pure CO2)
# ----------------------------
def compute_grids_coolprop(backend, fluid, Tmin, Tmax, nT, Pmin, Pmax, nP):
    f = f"{backend}::{fluid}"
    T = np.linspace(Tmin, Tmax, nT)
    P = np.logspace(np.log10(Pmin), np.log10(Pmax), nP)
    TT, PP = np.meshgrid(T, P)

    rho = np.full(TT.shape, np.nan, dtype=float)
    Z = np.full(TT.shape, np.nan, dtype=float)

    for i in range(PP.shape[0]):
        for j in range(PP.shape[1]):
            Tij = float(TT[i, j])
            Pij = float(PP[i, j])
            try:
                rho[i, j] = CP.PropsSI("D", "T", Tij, "P", Pij, f)
            except Exception:
                rho[i, j] = np.nan
            try:
                Z[i, j] = CP.PropsSI("Z", "T", Tij, "P", Pij, f)
            except Exception:
                Z[i, j] = np.nan

    return T, P, TT, PP, rho, Z


# ----------------------------
# Errors & stats
# ----------------------------
def error_grids(val_model, val_ref):
    abs_err = val_model - val_ref
    rel_err = np.full_like(abs_err, np.nan, dtype=float)
    mask = np.isfinite(val_model) & np.isfinite(val_ref) & (np.abs(val_ref) > 0)
    rel_err[mask] = 100.0 * abs_err[mask] / val_ref[mask]
    return abs_err, rel_err

def stats_from_grid(grid):
    vals = grid[np.isfinite(grid)]
    if vals.size == 0:
        return None
    return {
        "mean": float(np.mean(vals)),
        "rmse": float(np.sqrt(np.mean(vals ** 2))),
        "max_abs": float(np.max(np.abs(vals))),
        "n": int(vals.size),
    }

def print_stats_table(title, maps, ref_key):
    ref = maps[ref_key]
    print(f"\n==================== {title} (Reference: {ref_key}) ====================")
    for k, v in maps.items():
        if k == ref_key:
            continue
        abs_e, rel_e = error_grids(v, ref)
        s_abs = stats_from_grid(abs_e)
        s_rel = stats_from_grid(rel_e)

        print(f"{k}")
        if s_rel is None:
            print("  No valid overlapping points with reference.\n")
            continue
        print(f"  Relative error [%]: mean={s_rel['mean']:.6f} | RMSE={s_rel['rmse']:.6f} | max|e|={s_rel['max_abs']:.6f} | N={s_rel['n']}")
        print(f"  Absolute error:     mean={s_abs['mean']:.6f} | RMSE={s_abs['rmse']:.6f} | max|e|={s_abs['max_abs']:.6f} | N={s_abs['n']}\n")


# ----------------------------
# Plotting: panel with dedicated colorbar axis
# scale_mode:
#   - global: vmin/vmax from global min/max
#   - quantile: robust vmin/vmax via quantiles (recommended for aesthetics)
#   - individual: each panel has its own color scale (best visibility, not strictly comparable by color)
# ----------------------------
def plot_panel_maps(TT, PP, grid_dict, suptitle, cbar_label,
                    scale_mode="quantile", nlevels=60, qmin=0.01, qmax=0.99):
    labels = list(grid_dict.keys())
    grids = list(grid_dict.values())
    n = len(labels)

    fig, axes = plt.subplots(1, n, figsize=(4.5*n, 5), sharey=True)
    if n == 1:
        axes = [axes]

    if scale_mode == "individual":
        fig.subplots_adjust(left=0.05, right=0.98, top=0.88, bottom=0.12, wspace=0.25)
        for ax, lab, g in zip(axes, labels, grids):
            gg = g[np.isfinite(g)]
            if gg.size == 0:
                ax.set_title(lab + " (no data)")
                ax.set_yscale("log")
                ax.set_xlabel("T [K]")
                continue
            vmin = float(np.nanmin(gg))
            vmax = float(np.nanmax(gg))
            levels = np.linspace(vmin, vmax, nlevels)

            cs = ax.contourf(TT, PP/1e5, g, levels=levels, extend="both")
            ax.set_yscale("log")
            ax.set_title(lab)
            ax.set_xlabel("T [K]")
            cbar = fig.colorbar(cs, ax=ax, fraction=0.046, pad=0.04)
            cbar.set_label(cbar_label)

        axes[0].set_ylabel("P [bar]")
        fig.suptitle(suptitle, y=0.96)
        plt.show()
        return

    # global or quantile (shared color scale)
    finite_vals = []
    for g in grids:
        gg = g[np.isfinite(g)]
        if gg.size:
            finite_vals.append(gg)
    if not finite_vals:
        raise RuntimeError("All grids are empty (NaN).")
    all_vals = np.concatenate(finite_vals)

    if scale_mode == "global":
        vmin = float(np.nanmin(all_vals))
        vmax = float(np.nanmax(all_vals))
    else:  # quantile
        vmin = float(np.quantile(all_vals, qmin))
        vmax = float(np.quantile(all_vals, qmax))

    levels = np.linspace(vmin, vmax, nlevels)

    fig.subplots_adjust(left=0.06, right=0.88, top=0.88, bottom=0.12, wspace=0.06)

    cs_last = None
    for ax, lab, g in zip(axes, labels, grids):
        cs_last = ax.contourf(TT, PP/1e5, g, levels=levels, extend="both")
        ax.set_yscale("log")
        ax.set_title(lab)
        ax.set_xlabel("T [K]")

    axes[0].set_ylabel("P [bar]")

    cax = fig.add_axes([0.90, 0.15, 0.02, 0.70])
    cbar = fig.colorbar(cs_last, cax=cax)
    cbar.set_label(cbar_label)

    fig.suptitle(suptitle, y=0.96)
    plt.show()


# ----------------------------
# CSV export
# ----------------------------
def export_csv(filename, TT, PP, maps, ref_key, prop_label):
    """
    CSV columns:
    T[K], P[Pa], value[EOS]..., err_%[EOS]-vs-ref...
    """
    ref = maps[ref_key]
    eos_keys = list(maps.keys())

    with open(filename, "w", newline="") as f:
        w = csv.writer(f)
        header = ["T[K]", "P[Pa]"] + [f"{prop_label}[{k}]" for k in eos_keys] + [
            f"err_%[{k}]-vs-{ref_key}" for k in eos_keys if k != ref_key
        ]
        w.writerow(header)

        nP, nT = TT.shape
        for i in range(nP):
            for j in range(nT):
                Tij = float(TT[i, j])
                Pij = float(PP[i, j])
                row = [Tij, Pij]

                for k in eos_keys:
                    v = maps[k][i, j]
                    row.append(float(v) if np.isfinite(v) else "")

                for k in eos_keys:
                    if k == ref_key:
                        continue
                    _, rel = error_grids(maps[k], ref)
                    v = rel[i, j]
                    row.append(float(v) if np.isfinite(v) else "")

                w.writerow(row)

    print(f"CSV saved: {filename}")


# ----------------------------
# Main
# ----------------------------
def main():
    p = argparse.ArgumentParser(description="CO2 EOS maps for rho(T,P) or Z(T,P) + errors vs chosen reference.")
    p.add_argument("--fluid", default="CO2")
    p.add_argument("--Tmin", type=float, default=273.15)
    p.add_argument("--Tmax", type=float, default=573.15)
    p.add_argument("--nT", type=int, default=90)
    p.add_argument("--Pmin", type=float, default=1e6)
    p.add_argument("--Pmax", type=float, default=30e6)
    p.add_argument("--nP", type=int, default=100)

    # Choose property
    p.add_argument("--prop", choices=["rho", "Z"], default="rho",
                   help="Property to compute/plot: rho (density) or Z (compressibility factor).")

    # Reference selection
    p.add_argument("--ref", choices=["PR", "HEOS", "SRK", "GERG", "PCSAFT"], default="PR",
                   help="Reference EOS for error calculation.")

    # Plot options
    p.add_argument("--panel", action="store_true", help="Plot EOS maps panel for the chosen property.")
    p.add_argument("--plot_errors", action="store_true", help="Plot relative error (%) maps vs reference.")
    p.add_argument("--scale_mode", choices=["quantile", "global", "individual"], default="quantile",
                   help="Color scaling mode for panels.")
    p.add_argument("--qmin", type=float, default=0.01)
    p.add_argument("--qmax", type=float, default=0.99)
    p.add_argument("--nlevels", type=int, default=60)

    # CSV
    p.add_argument("--export_csv", action="store_true")
    p.add_argument("--csv_name", default="", help="If empty, auto name is used.")

    args = p.parse_args()

    # CoolProp backends
    coolprop_backends = ["HEOS", "PR", "SRK"]

    # teqp models
    gerg = teqp.make_model({"kind": "GERG2008resid", "model": {"names": ["carbondioxide"]}})

    c = teqp.SAFTCoeffs()
    c.m = 2.0729
    c.sigma_Angstrom = 2.7852
    c.epsilon_over_k = 169.21
    pcsaft = teqp.PCSAFTEOS([c])

    # Molar mass for teqp density conversion
    M_CO2 = CP.PropsSI("M", "CO2")  # kg/mol

    # Compute maps
    rho_maps = {}
    Z_maps = {}
    TT = PP = None

    for b in coolprop_backends:
        _, _, TT, PP, rho, Z = compute_grids_coolprop(
            b, args.fluid, args.Tmin, args.Tmax, args.nT, args.Pmin, args.Pmax, args.nP
        )
        rho_maps[f"CoolProp {b}"] = rho
        Z_maps[f"CoolProp {b}"] = Z

    _, _, TT, PP, rho_gerg, Z_gerg = compute_grids_teqp_pure(
        gerg, args.Tmin, args.Tmax, args.nT, args.Pmin, args.Pmax, args.nP, M_CO2
    )
    rho_maps["teqp GERG-2008"] = rho_gerg
    Z_maps["teqp GERG-2008"] = Z_gerg

    _, _, TT, PP, rho_pcsaft, Z_pcsaft = compute_grids_teqp_pure(
        pcsaft, args.Tmin, args.Tmax, args.nT, args.Pmin, args.Pmax, args.nP, M_CO2
    )
    rho_maps["teqp PC-SAFT"] = rho_pcsaft
    Z_maps["teqp PC-SAFT"] = Z_pcsaft

    # Pick property map
    if args.prop == "rho":
        maps = rho_maps
        prop_label = "rho_kgm3"
        plot_label = "Density [kg/m³]"
        title_main = "CO2 density ρ(T,P) | EOS comparison"
    else:
        maps = Z_maps
        prop_label = "Z"
        plot_label = "Z [-]"
        title_main = "CO2 compressibility Z(T,P) | EOS comparison"

    # Select reference key
    ref_map = {
        "PR": "CoolProp PR",
        "HEOS": "CoolProp HEOS",
        "SRK": "CoolProp SRK",
        "GERG": "teqp GERG-2008",
        "PCSAFT": "teqp PC-SAFT",
    }
    ref_key = ref_map[args.ref]
    if ref_key not in maps:
        raise RuntimeError(f"Reference '{ref_key}' not available in computed maps keys: {list(maps.keys())}")

    # Print summary stats vs chosen ref
    print_stats_table(args.prop.upper(), maps, ref_key)

    # Plot panel maps
    if args.panel:
        plot_panel_maps(
            TT, PP, maps, suptitle=title_main, cbar_label=plot_label,
            scale_mode=args.scale_mode, nlevels=args.nlevels, qmin=args.qmin, qmax=args.qmax
        )

    # Plot error maps
    if args.plot_errors:
        ref = maps[ref_key]
        err_maps = {}
        for k in maps:
            if k == ref_key:
                continue
            _, rel = error_grids(maps[k], ref)
            err_maps[f"{k} vs {ref_key} [%]"] = rel

        plot_panel_maps(
            TT, PP, err_maps,
            suptitle=f"{args.prop.upper()} relative error vs {ref_key}",
            cbar_label="Error [%]",
            scale_mode=args.scale_mode, nlevels=args.nlevels, qmin=0.01, qmax=0.99
        )

    # Export CSV
    if args.export_csv:
        if not args.csv_name.strip():
            args.csv_name = f"CO2_{prop_label}_EOS_vs_{args.ref}.csv"
        export_csv(args.csv_name, TT, PP, maps, ref_key, prop_label)


if __name__ == "__main__":
    main()
