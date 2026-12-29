"""
Full reproduction of the Takahashi, Busch & Scheeres (2013) Toutatis spin-state
/ moment-of-inertia estimation pipeline.

  1. load Horizons ephemerides (run download_ephem.py first),
  2. batch least-squares fit of the 1992-2008 Euler-angle observations,
  3. print the converged state vs. the published Table 2,
  4. validate against the (unfit) angular-velocity data,
  5. write Figure 7 (Euler-angle residuals) and Figure 8 (omega residuals).
"""

import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)  # import siblings regardless of cwd

import data_paper as D
import filter as F
import products
from dynamics import Ephemeris, Model

DATA = os.path.join(HERE, "data")
OUT = os.path.join(HERE, "out")

# --- configuration ------------------------------------------------------
N_ITER = 1  # Gauss-Newton iterations (stops early once |dx/sigma| < 1e-4)
#  OBS_WEIGHT  > 1 : trust the data more (sigma_eff = sigma_obs/OBS_WEIGHT);
#                    also spreads the normalized residual plots upward.
#  PRIOR_WEIGHT> 1 : trust the Table-2 a-priori more (P0/PRIOR_WEIGHT).
#  Both = 1.0 reproduces the paper's inflated-uncertainty weighting.
OBS_WEIGHT = 1.0  # raise (e.g. 3) to spread the residual plots
PRIOR_WEIGHT = 1.0
FIT_OMEGA = False  # EXPERIMENTAL: True also fits the angular velocity (NOT
#                    the paper's approach; see run_filter docstring)
# Rows whose spin vector is corrupt (robust z-score of w3, see
# data_paper.omega_outliers) are left out of the omega validation and of any
# omega fit.  Their Euler angles are fine and stay in the fit.
REJECT_OUTLIERS = True
OUTLIER_NSIGMA = 10.0


def main():
    t_start = time.time()
    os.makedirs(OUT, exist_ok=True)
    eph = Ephemeris(os.path.join(DATA, "ephem_sun.npz"), os.path.join(DATA, "ephem_earth.npz"))
    model = Model(eph)
    jd, eul, om, sig = D.observation_arrays()

    bad_w = np.zeros(len(jd), bool)
    if REJECT_OUTLIERS:
        bad_w, zrob = D.omega_outliers(om, OUTLIER_NSIGMA)
        for j in np.where(bad_w)[0]:
            print(f"  rejected spin vector {D.jd_to_datetime(jd[j]):%Y-%m-%d}: "
                  f"w3={om[j, 2]:+.1f} deg/day  (robust z={zrob[j]:+.1f}, "
                  f"|z|>{OUTLIER_NSIGMA}); its Euler angles stay in the fit")

    print(f"Fitting {len(jd)} Euler-angle observations, "
          f"{D.jd_to_datetime(jd.min()):%Y-%m-%d} .. {D.jd_to_datetime(jd.max()):%Y-%m-%d}\n")
    print(f"weighting: obs_weight={OBS_WEIGHT}, prior_weight={PRIOR_WEIGHT}, "
          f"fit_omega={FIT_OMEGA}\n")
    res = F.run_filter(model, jd, eul, sig, n_iter=N_ITER, lm=0.0,
                       obs_weight=OBS_WEIGHT, prior_weight=PRIOR_WEIGHT,
                       fit_omega=FIT_OMEGA, obs_omega_deg=om, omega_mask=~bad_w)

    # ---------------- Table 2 comparison ----------------
    xf, P = res["xref"], res["P"]
    full = F.free_to_paper(xf)  # paper units (deg, deg/day)
    full[D.IZZ_IDX] = D.X0_INITIAL[D.IZZ_IDX]  # held
    full_sd = F.free_to_paper(np.sqrt(np.diag(P)))

    n_done = len(res["history"])
    state = "converged" if res["converged"] else f"after {n_done} iteration(s), not converged"
    print("=" * 78)
    print(f"Table 2  -  estimated state ({state}) vs. published (Takahashi et al. 2013)")
    print("=" * 78)
    print(f"{'param':6} {'initial':>12} {'this fit':>14} {'+/-1sig':>11}"
          f" {'published':>13} {'pub 1sig':>10}")
    for i, nm in enumerate(D.STATE_NAMES):
        print(f"{nm:6} {D.X0_INITIAL[i]:12.5g} {full[i]:14.6g}"
              f" {full_sd[i]:11.4g} {D.X_PUBLISHED[i]:13.6g} {D.SIGMA_PUBLISHED[i]:10.4g}")

    # ---------------- angular-velocity validation ----------------
    # w is validation-only and never enters the fit (unless FIT_OMEGA).
    # Residuals are observed - computed, as for the Euler angles.
    order = res["order"]
    w_obs = om[order]  # deg/day
    bad = bad_w[order]
    dw = w_obs - res["comp_w"] / F.DEG
    print(f"\nAngular-velocity validation (deg/day RMS, {np.sum(~bad)} of {len(bad)} rows):",
          np.round(np.sqrt(np.mean(dw[~bad] ** 2, axis=0)), 2))

    # Figure 8 normalization: geometry-aware per-observation spin-vector sigmas
    # (an approximation of the unpublished values; see F.omega_sigma_deg)
    sig_w = F.omega_sigma_deg(eul[order, 1])
    yw = dw / sig_w  # post-fit
    yw_pre = (w_obs - res["prefit_w"]) / sig_w  # pre-fit
    rn = res["resid_norm"]  # post-fit Euler, (N,3)

    sol = dict(
        xref=xf, P=P, full=full, full_sd=full_sd,
        resid_norm=rn, prefit_norm=res["prefit_norm"], t_obs=res["t_obs"],
        obs_jd=jd[order], obs_eul=eul[order], obs_sig=sig[order], obs_w=w_obs,
        obs_station=D.observation_stations()[order],
        omega_resid_norm=yw, omega_prefit_norm=yw_pre,
        omega_sigma_deg=sig_w, omega_rejected=bad,
    )
    print("\nDerived products for the figures:", flush=True)
    sol.update(products.compute_products(model, res, jd, eul, om, sig, bad_w,
                                         OBS_WEIGHT, PRIOR_WEIGHT))
    np.savez_compressed(os.path.join(OUT, "solution.npz"), **sol)

    import plots  # after the fit: matplotlib is not needed before

    written = plots.make_figures(sol, OUT)
    print(f"\nWrote {OUT}/solution.npz and {len(written)} figures:")
    for f in written:
        print(f"  {f}")
    print("max |normalized Euler residual| =", round(float(np.max(np.abs(rn))), 3))
    print(f"total run time {time.time() - t_start:.0f} s")


if __name__ == "__main__":
    main()
