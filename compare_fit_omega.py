"""
Demonstration: what happens when the angular velocity is ALSO put into the
fit, instead of being held back for validation (the paper's choice).

Builds the formal 1-sigma uncertainties of the angles-only and the
angles + omega batch fits from the same a-priori and prints them side by side.
Because the radar spin vector is derived from the same orientation imagery as
the Euler angles, adding it double-counts information and artificially
shrinks the covariance - watch the sigmas drop.

The covariance is set by the observation geometry at the first linearization
(n_iter=1 of run_filter), and both fits share that linearization, so one
propagation of the a-priori state and STM serves both.  The corrupt
2008-Nov-22 spin vector (data_paper.omega_outliers) is left out of the omega
rows.
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import data_paper as D
import filter as F
from dynamics import Ephemeris, Model


def main():
    eph = Ephemeris(os.path.join(HERE, "data/ephem_sun.npz"),
                    os.path.join(HERE, "data/ephem_earth.npz"))
    model = Model(eph)
    jd, eul, om, sig = D.observation_arrays()
    bad_w, _ = D.omega_outliers(om)
    order = np.argsort(jd)
    t_obs = jd[order] - D.EPOCH_JD

    print("Propagating the a-priori state and STM (shared by both fits) ...", flush=True)
    _, PHI = F.propagate(model, F.x0_internal(), t_obs, progress=True)
    print()
    W_eul = np.repeat(1.0 / (sig[order, None] * F.DEG) ** 2, 3, axis=1)
    W_w = 1.0 / (F.omega_sigma_deg(eul[order, 1]) * F.DEG) ** 2
    W_w[bad_w[order]] = 0.0
    Lam_ang, _ = F.normal_equations(PHI[:, 0:3, :], np.zeros((len(t_obs), 3)), W_eul)
    Lam_w, _ = F.normal_equations(PHI[:, 3:6, :], np.zeros((len(t_obs), 3)), W_w)
    Lam_ang += F.prior_information()
    s_ang = F.free_to_paper(np.sqrt(np.diag(np.linalg.inv(Lam_ang))))
    s_aw = F.free_to_paper(np.sqrt(np.diag(np.linalg.inv(Lam_ang + Lam_w))))

    print("\n" + "=" * 70)
    print("Formal 1-sigma uncertainty:  angles-only  vs  angles+omega")
    print("=" * 70)
    print(f"{'param':6} {'angles-only':>14} {'angles+omega':>14} {'ratio':>8}"
          f" {'published':>11}")
    for i, nm in enumerate(D.STATE_NAMES):
        r = s_aw[i] / s_ang[i] if s_ang[i] > 0 else float("nan")
        print(f"{nm:6} {s_ang[i]:14.4g} {s_aw[i]:14.4g} {r:8.2f} {D.SIGMA_PUBLISHED[i]:11.4g}")
    print("\nratio < 1 => adding omega *shrinks* the formal uncertainty "
          "(over-optimistic,\nbecause omega is not independent of the fitted "
          "Euler-angle data).")


if __name__ == "__main__":
    main()
