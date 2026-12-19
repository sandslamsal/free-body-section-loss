"""Consistency checks of the four stored corbel fields.

For each state the script checks the rebuilt mesh, the vectorized constitutive
map against the generator's scalar routine and the band-couple map, the
equilibrium residual and the load factor from the pad reactions, the pad loads
and their centroid, global statics, tie strain against yield, and the sectional
closure on the cut at x = 200 mm.

Reads validation/corbel/stored/corbel_level_<i>.npz.
Writes validation/corbel/inventory.log and validation/corbel/inventory.json.

Run:  python validation/corbel/inventory.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import corbel_common as C


class Tee:
    def __init__(self, path):
        self.f = open(path, "w")

    def __call__(self, *a):
        s = " ".join(str(x) for x in a)
        print(s, flush=True)
        self.f.write(s + "\n")
        self.f.flush()


def main() -> None:
    log = Tee(HERE / "inventory.log")
    out = {"levels": []}

    md0 = C.Model(0.0)
    p, m, mat = md0.prob, md0.mesh, md0.mat
    dx, dy = p.L / p.nx, p.H / p.ny
    band_y = md0.cy[md0.band]
    log("CORBEL MODEL (rebuilt from solver/corbel.py + corbel_newton.corbel_rho)")
    log(f"  bracket L x H x t = {p.L:.0f} x {p.H:.0f} x {p.thickness:.0f} mm, "
        f"clamped face x = 0 (all {int(md0.fixed.sum() // 2)} nodes, ux = uy = 0)")
    log(f"  mesh {p.nx} x {p.ny} cells, two CST per cell: {len(m.tris)} elements, "
        f"{m.n_node} nodes, cell {dx:.3f} x {dy:.3f} mm")
    log(f"  pad: nodes at x = {', '.join(f'{v:.1f}' for v in m.xy[md0.patch_nodes, 0])}"
        f" on y = {p.H:.0f}; uy prescribed equal (rigid pad), ux free; "
        f"P_ref = {p.P_ref / 1e3:.1f} kN")
    log(f"  tie band: rho_x = {C.RHO_NOM} (1 - theta) where the CELL center has "
        f"y > {p.H - C.TIE_BAND:.0f} mm -> cell rows {int(round((band_y.min() - dy / 3) / dy))}"
        f"-{p.ny - 1}, i.e. y = {p.H - 5 * dy:.2f} to {p.H:.0f} mm "
        f"({5 * dy:.2f} mm deep, {int(md0.band.sum())} elements); rho_x = "
        f"{C.RHO_MIN} elsewhere; rho_y = {md0.ry[0]:.4f} everywhere")
    As = C.RHO_NOM * 5 * dy * p.thickness
    log(f"  intact tie: A_s = rho_tie x band depth x t = {As:.1f} mm^2, yield force "
        f"{As * mat.fy / 1e3:.1f} kN; shear span to the pad center / effective depth "
        f"(d = H - band/2 = {p.H - 2.5 * dy:.1f} mm): {450.0 / (p.H - 2.5 * dy):.2f}")
    log(f"  material: f_c {mat.fc} MPa, eta {mat.eta:.3f}, E_c0 {mat.Ec0:.0f} MPa, "
        f"eps_c2 {mat.eps_c2}, f_y {mat.fy}, f_t {mat.ft}, E_s {mat.Es:.0f}, "
        f"eps_u {mat.eps_u}, eps_y {mat.eps_y}")
    out["model"] = {"L": p.L, "H": p.H, "t": p.thickness, "nx": p.nx,
                    "ny": p.ny, "n_elem": len(m.tris), "n_node": m.n_node,
                    "pad_x": m.xy[md0.patch_nodes, 0].tolist(),
                    "P_ref_N": p.P_ref, "rho_tie": C.RHO_NOM,
                    "rho_min": C.RHO_MIN, "rho_y": float(md0.ry[0]),
                    "band_mesh_mm": [p.H - 5 * dy, p.H],
                    "n_band_elem": int(md0.band.sum()),
                    "fc": mat.fc, "Ec0": mat.Ec0, "fy": mat.fy, "ft": mat.ft,
                    "Es": mat.Es, "eps_u": mat.eps_u, "eps_c2": mat.eps_c2}

    for i, loss in enumerate(C.LEVELS):
        z = np.load(HERE / "stored" / f"corbel_level_{i}.npz")
        md = C.Model(float(z["loss"][0]))
        assert abs(md.loss - loss) < 1e-12
        u = z["u"].ravel()
        eps = md.strains(u)
        lam_s = float(z["lam_service"][0])
        tl, td, tok = z["trace_lam"], z["trace_delta"], z["trace_ok"]
        ipk = int(np.argmax(np.where(tok, tl, -np.inf)))
        j = max(int(np.searchsorted(tl[:ipk + 1], lam_s)), 1)
        rec = {"level": i, "loss": loss, "lam_service": lam_s,
               "delta_service_mm": float(z["delta"][0]),
               "lam_peak": float(z["lam_peak"][0]),
               "d_peak_mm": float(z["d_peak"][0]),
               "n_converged": int(tok.sum()), "n_steps": int(tok.size),
               "bracket_steps_mm": [float(td[j - 1]), float(td[j])],
               "bracket_converged": [bool(tok[j - 1]), bool(tok[j])]}
        log(f"\n=== level {i}: imposed section loss {loss:.2f} ===")
        log(f"  stored: service lam {lam_s:.5f} (V = {lam_s * p.P_ref / 1e3:.2f} kN, "
            f"{lam_s / rec['lam_peak'] * 100:.1f} % of this state's peak "
            f"{rec['lam_peak']:.4f} at {rec['d_peak_mm']:.3f} mm), "
            f"delta {rec['delta_service_mm']:.4f} mm")
        log(f"  the stored u is a LINEAR INTERPOLATION between converged? steps "
            f"{td[j - 1]:.3f} ({tok[j - 1]}) and {td[j]:.3f} mm ({tok[j]}); "
            f"trace {rec['n_converged']}/{rec['n_steps']} converged")
        dxy = float(np.abs(z["xy"] - md.mesh.xy).max())
        log(f"  mesh rebuilt: max |xy stored - xy rebuilt| = {dxy:.2e} mm")
        rec["mesh_match_mm"] = dxy

        s_vec = C.sigma_gen(eps, md.rx_imp, md.ry, md.mat)
        s_sca = C.sigma_gen_scalar(eps, md.rx_imp, md.ry, md.mat)
        dv = float(np.abs(s_vec - s_sca).max())
        s_p4 = C.sigma_p4(eps, md.rx_imp, md.ry, md.mat)
        dsx = s_p4[:, 0] - s_vec[:, 0]
        bnd = md.band
        log(f"  vectorized generator map vs scalar generator: max |dsigma| "
            f"{dv:.2e} MPa")
        log(f"  torch map minus generator map, sigma_x: band max "
            f"{np.abs(dsx[bnd]).max():.4f} MPa (mean {dsx[bnd].mean():+.4f}), "
            f"web max {np.abs(dsx[~bnd]).max():.4f} MPa; band sigma_x mean "
            f"{s_vec[bnd, 0].mean():.3f} MPa")
        rec["map_vec_vs_scalar_MPa"] = dv
        rec["map_p4_minus_gen_band_max_MPa"] = float(np.abs(dsx[bnd]).max())
        rec["map_p4_minus_gen_band_mean_MPa"] = float(dsx[bnd].mean())
        rec["map_p4_minus_gen_web_max_MPa"] = float(np.abs(dsx[~bnd]).max())

        F = C.internal_forces(md, eps, loss)
        r = F[md.free]
        V_pad = -float(F[md.patch_y].sum())
        lam_chk = V_pad / p.P_ref
        rn = float(np.linalg.norm(r))
        log(f"  residual at free DOFs: norm {rn:.1f} N ({rn / V_pad * 100:.3f} % of V; "
            f"solver tolerance 5e-4 P_ref = {5e-4 * p.P_ref:.0f} N), max nodal "
            f"{np.abs(r).max():.1f} N")
        log(f"  lam from pad reactions {lam_chk:.5f} vs stored {lam_s:.5f} "
            f"({(lam_chk / lam_s - 1) * 100:+.3f} %)")
        rec.update(resid_norm_N=rn, resid_rel_V=rn / V_pad,
                   resid_max_N=float(np.abs(r).max()), lam_from_pad=lam_chk)

        x_n = md.mesh.xy[md.patch_nodes, 0]
        V_n = -F[md.patch_y]
        xV = float((x_n * V_n).sum() / V_n.sum())
        Hx = F[2 * md.patch_nodes]
        log("  pad nodal loads (kN, + down): " + "  ".join(
            f"x={a:.0f}:{b / 1e3:+.2f}" for a, b in zip(x_n, V_n)))
        log(f"  load centroid x_V = {xV:.2f} mm (pad center 450, inner edge 400); "
            f"uplift nodes {int((V_n < 0).sum())}, uplift total "
            f"{V_n[V_n < 0].sum() / 1e3:.2f} kN; horizontal force at pad "
            f"nodes (free DOFs, residual) sum {Hx.sum():.1f} N")
        rec.update(pad_x=x_n.tolist(), pad_V_kN=(V_n / 1e3).tolist(),
                   x_V_mm=xV, uplift_kN=float(V_n[V_n < 0].sum() / 1e3),
                   pad_horizontal_N=float(Hx.sum()))

        fx = np.where(md.fixed)[0]
        Rx = F[[d for d in fx if d % 2 == 0]].sum()
        Ry = F[[d for d in fx if d % 2 == 1]].sum()
        Fext_y = Ry + F[md.patch_y].sum()
        cl = [d // 2 for d in fx if d % 2 == 1]
        M_clamp = float((-md.mesh.xy[cl, 1] * F[[2 * n for n in cl]]
                         + md.mesh.xy[cl, 0] * F[[2 * n + 1 for n in cl]]).sum())
        M_pad = float((x_n * F[md.patch_y]).sum())
        log(f"  clamp: sum Rx {Rx / 1e3:+.3f} kN, sum Ry {Ry / 1e3:+.3f} kN "
            f"(pad {F[md.patch_y].sum() / 1e3:+.3f}); vertical closure "
            f"{Fext_y:+.1f} N; moment about origin clamp {M_clamp / 1e6:+.3f} "
            f"+ pad {M_pad / 1e6:+.3f} = {(M_clamp + M_pad) / 1e6:+.4f} kN m")
        rec.update(clamp_Rx_kN=float(Rx / 1e3), clamp_Ry_kN=float(Ry / 1e3),
                   global_vertical_closure_N=float(Fext_y),
                   global_moment_closure_kNm=(M_clamp + M_pad) / 1e6)

        exb = eps[bnd, 0]
        cut = bnd & C.strip_sel(md)
        log(f"  tie band eps_x: max {exb.max() * 1e6:.0f} ue, mean "
            f"{exb.mean() * 1e6:.0f} ue, at the cut strip mean "
            f"{eps[cut, 0].mean() * 1e6:.0f} ue; yield {md.mat.eps_y * 1e6:.0f} ue; "
            f"band elements past yield {int((exb > md.mat.eps_y).sum())}/{exb.size}")
        rec.update(tie_eps_max=float(exb.max()), tie_eps_mean=float(exb.mean()),
                   tie_eps_cut=float(eps[cut, 0].mean()),
                   tie_frac_yielded=float((exb > md.mat.eps_y).mean()))

        V = V_pad
        for w in (C.STRIP_W, p.L / p.nx / 2.0 * 1.0001):
            M, N, Vc, yC = C.fullcut(md, eps, loss, w=w)
            Mreq = V * (xV - C.X_CUT) / 1e6
            log(f"  strip +-{w:.1f} mm at x_c {C.X_CUT:.0f}: N {N:+.2f} kN, "
                f"V_cut {Vc:+.2f} kN vs -V {-V / 1e3:.2f}, M about y_C={yC:.0f} "
                f"{M:.3f} vs V a {Mreq:.3f} kN m ({(M / Mreq - 1) * 100:+.2f} %)")
            rec.setdefault("strip_closure", []).append(
                {"w": w, "N_kN": N, "Vcut_kN": Vc, "V_kN": V / 1e3,
                 "M_kNm": M, "Mreq_kNm": Mreq, "yC": yC})
        xy = md.mesh.xy
        R = np.where(xy[:, 0] > C.X_CUT + 1e-6)[0]
        Cx, Cy = F[2 * R].sum(), F[2 * R + 1].sum()
        log(f"  nodal (retained part): sum Fx {Cx:+.1f} N, sum Fy "
            f"{Cy / 1e3:+.3f} kN vs pad {F[md.patch_y].sum() / 1e3:+.3f} kN; "
            f"nodal moment residual {C.nodal_moment(md, eps, loss, V, xV):+.5f} kN m")
        rec.update(nodal_Cx_N=float(Cx), nodal_Cy_kN=float(Cy / 1e3),
                   nodal_moment_resid_kNm=C.nodal_moment(md, eps, loss, V, xV))
        out["levels"].append(rec)

    (HERE / "inventory.json").write_text(json.dumps(out, indent=1))
    log("\n-> inventory.log, inventory.json")


if __name__ == "__main__":
    main()
