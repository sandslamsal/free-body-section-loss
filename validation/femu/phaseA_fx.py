"""Fixed smeared-crack cross-model fields re-converged to a 4 N residual.

For every state, replays the generator's path, then re-solves the last station
to 4 N or, where that stalls, continues from the last converged station at a
quarter increment. The derived keys (u, chk_*, curve, unconv, crack) are
recomputed with the generators' functions, and each file is replaced after a
key, shape and dtype check, the 400 N file kept as <name>_400N.npz; a file that
already carries tol_N is only reported.

Reads oracle/fields_crossmodel.npz, oracle/fields_crossmodel_reg.npz,
oracle/fields_crossmodel_prepeak.npz, oracle/fields_crossmodel_low.npz.
Writes the same files at 4 N, oracle/<name>_400N.npz,
validation/femu/phaseA_fx.json and the cache validation/femu/fxcache/.

Run:  python validation/femu/phaseA_fx.py [workers]   (default 5)
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path
import sys
import time
from multiprocessing import Pool

import numpy as np

import fx_reconv as R

TOL = 4.0
OR = R.P4 / "oracle"
FILES = [("fields_crossmodel.npz", ["40x20", "80x40"], 3.5, "old"),
         ("fields_crossmodel_reg.npz", ["40x20", "60x30", "80x40"], 3.5, "reg"),
         ("fields_crossmodel_prepeak.npz", ["40x20"], 2.0, "old"),
         ("fields_crossmodel_low.npz", ["40x20"], 1.0, "old")]
THETA = [0.0, 0.10, 0.20, 0.30, 0.40]


def job(args):
    fname, tag, delta, law, th = args
    d = np.load(OR / fname)
    key = f"{tag}_{th:.2f}_{delta:.1f}"
    nx, ny = (int(v) for v in tag.split("x"))
    uf = d[f"ufull_{key}"] if f"ufull_{key}" in d.files else d[f"u_{key}"]
    (R.HERE / "fxcache").mkdir(exist_ok=True)
    cache = R.HERE / "fxcache" / f"{Path(fname).stem}_{key}.npz"
    out = R.reconverge_state(0.012 * (1.0 - th), delta, nx, ny, law, TOL, uf,
                             cache=cache)
    import fixed_crack_oracle as FX
    import generate_crossmodel_reg as GR
    R.set_law(law)
    chk = FX.section_check(out["u"], out["g"], out["state"])
    idx = GR.sample_indices(nx, ny)
    res = dict(file=fname, key=key, law=law,
               lam_old=float(d[f"lam_{key}"][0]),
               resid_old=float(d[f"resid_{key}"][0]),
               conv_old=float(d[f"conv_{key}"][0]),
               unconv_old=[int(v) for v in d[f"unconv_{key}"]],
               lam_new=out["lam"], resid_new=out["resid"],
               resid_check=out["resid_check"], conv_new=out["conv"],
               iters=out["iters"], route=out["route"],
               attempts=[[a, float(b)] for a, b in out["attempts"]],
               replay=out["replay"], seconds=out["seconds"],
               intermediate_resid_N=out["intermediate_resid_N"],
               last_converged_station=out["last_converged_station"],
               n_stations=out["n_stations"])
    arrays = {
        f"u_{key}": None if idx is None else out["u"].reshape(-1, 2)[idx],
        f"ufull_{key}": out["u"].reshape(-1, 2),
        f"lam_{key}": np.array([out["lam"]]),
        f"resid_{key}": np.array([out["resid"]]),
        f"conv_{key}": np.array([float(out["conv"])]),
        f"crack_{key}": np.array([float(out["state"]["cracked"].mean())]),
        f"curve_{key}": np.array([[h[0], h[1]] for h in out["hist"]]),
        f"unconv_{key}": np.array([sum(1 for h in out["hist"] if not h[4]),
                                   len(out["hist"])]),
    }
    for kk, vv in chk.items():
        arrays[f"chk_{kk}_{key}"] = np.array([vv])
    if idx is not None:
        sys.path.insert(0, str(R.HERE))
        import reconv_core as RC
        u_old = d[f"u_{key}"]
        mx, rms, _ = RC.strip_change(d["xy"], u_old, arrays[f"u_{key}"])
        res.update(strip_max_pct=mx, strip_rms_pct=rms)
    return res, arrays


def done_already(fname):
    """True if the file already carries tol_N (re-converged and swapped)."""
    return "tol_N" in np.load(OR / fname).files


def report_swapped(fname, tags, delta):
    import reconv_core as RC
    new = np.load(OR / fname)
    old = np.load(OR / Path(fname).stem + "_400N.npz") if False else \
        np.load((OR / fname).with_name(Path(fname).stem + "_400N.npz"))
    rows = []
    for tag in tags:
        for th in THETA:
            key = f"{tag}_{th:.2f}_{delta:.1f}"
            r = dict(file=fname, key=key, law="see phaseA_fx.log",
                     lam_old=float(old[f"lam_{key}"][0]),
                     resid_old=float(old[f"resid_{key}"][0]),
                     conv_old=float(old[f"conv_{key}"][0]),
                     unconv_old=[int(v) for v in old[f"unconv_{key}"]],
                     lam_new=float(new[f"lam_{key}"][0]),
                     resid_new=float(new[f"resid_{key}"][0]),
                     conv_new=bool(new[f"conv_{key}"][0]),
                     route="reported from the swapped file; see "
                           "phaseA_fx.log for the route")
            if f"u_{key}" in new.files:
                mx, rms, _ = RC.strip_change(new["xy"], old[f"u_{key}"],
                                             new[f"u_{key}"])
                r.update(strip_max_pct=mx, strip_rms_pct=rms)
            rows.append(r)
    return rows


def main():
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 5
    t0 = time.time()
    pending = [(f, tags, dl, law) for f, tags, dl, law in FILES
               if not done_already(f)]
    skipped = [(f, tags, dl) for f, tags, dl, law in FILES if done_already(f)]
    for f, tags, dl in skipped:
        print(f"  {f}: already re-converged and swapped, reported from the "
              f"stored files", flush=True)
    jobs = [(f, tag, dl, law, th) for f, tags, dl, law in pending
            for tag in tags for th in THETA]
    jobs.sort(key=lambda j: -int(j[1].split("x")[0]) * j[2])
    results = {}
    with Pool(workers) as pool:
        for res, arr in pool.imap_unordered(job, jobs):
            results[(res["file"], res["key"])] = (res, arr)
            r = res
            print(f"  {r['file']:<30} {r['key']:<15} replay max|du| "
                  f"{r['replay']['max_du_vs_stored']:.1e}  lam "
                  f"{r['lam_old']:.4f} -> {r['lam_new']:.4f}  resid "
                  f"{r['resid_old']:7.0f} -> {r['resid_new']:6.2f} N "
                  f"(check {r['resid_check']:.2f})  "
                  f"{'ok' if r['conv_new'] else 'NOT CONVERGED'}  "
                  + (f"strip max {r['strip_max_pct']:5.1f} % rms "
                     f"{r['strip_rms_pct']:4.2f} %  " if 'strip_max_pct' in r
                     else "")
                  + f"[{r['route']}]  {r['seconds']:.0f} s  "
                  f"[{(time.time() - t0) / 60:.1f} min]", flush=True)
    report = []
    for f, tags, dl in skipped:
        report += report_swapped(f, tags, dl)
    for fname, tags, dl, law in pending:
        d = np.load(OR / fname)
        new = {k: d[k] for k in d.files}
        for tag in tags:
            for th in THETA:
                res, arr = results[(fname, f"{tag}_{th:.2f}_{dl:.1f}")]
                report.append(res)
                for k, v in arr.items():
                    if k not in d.files or v is None:
                        continue
                    new[k] = np.asarray(v).astype(d[k].dtype)
        new["tol_N"] = np.array(TOL)
        for k in d.files:
            a, b = np.asarray(d[k]), np.asarray(new[k])
            assert a.shape == b.shape and a.dtype == b.dtype, (fname, k,
                                                              a.shape, b.shape)
        src = OR / fname
        tmp = src.with_name(src.stem + "_4N.npz")
        np.savez(tmp, **new)
        z = np.load(tmp)
        assert set(z.files) == set(d.files) | {"tol_N"}
        for tag in tags:
            for th in THETA:
                key = f"{tag}_{th:.2f}_{dl:.1f}"
                assert abs(z[f"curve_{key}"][-1, 1] - z[f"lam_{key}"][0]) < 1e-15
                if f"u_{key}" in z.files and f"ufull_{key}" in z.files:
                    import generate_crossmodel_reg as GR
                    nx, ny = (int(v) for v in tag.split("x"))
                    assert np.array_equal(
                        z[f"u_{key}"],
                        z[f"ufull_{key}"][GR.sample_indices(nx, ny)])
        bak = src.with_name(src.stem + "_400N.npz")
        assert not bak.exists()
        shutil.move(src, bak)
        shutil.move(tmp, src)
        print(f"  verified and swapped: {fname} (old kept as {bak.name})",
              flush=True)
    print(f"\nPhase A (fixed-crack fields): {len(report)} states, "
          f"{(time.time() - t0) / 60:.1f} min")
    (R.HERE / "phaseA_fx.json").write_text(json.dumps(
        dict(tol_N=TOL, states=report, minutes=(time.time() - t0) / 60),
        indent=1, default=float))


if __name__ == "__main__":
    main()
