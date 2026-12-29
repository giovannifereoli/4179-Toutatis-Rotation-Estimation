"""
Derived products of a fit for the figures: dense pre-/post-fit trajectories
through each apparition, the spin state and tidal torques along the whole
arc, the encounter geometry and alternative covariances.  run_pipeline.py
saves them in solution.npz, so plots.py can redraw every figure without
refitting.
"""
import warnings

import numpy as np

import data_paper as D
import filter as F
from dynamics import GM_EARTH, GM_SUN, bn_batch, inertia_tensor, tidal_torque

FULL_STEP = 0.05  # [day] sampling of the whole arc (torques, spin state)
TRACK_STEP = 0.01  # [day] sampling through each apparition (tracks)
SPIN_EVERY = 5  # spin state kept every SPIN_EVERY * FULL_STEP days
ZOOM_BLOCK = 5  # torque maxima over ZOOM_BLOCK * FULL_STEP days in the flyby zooms


def _wrap360(a_deg):
    return np.mod(a_deg, 360.0)


def _windows(t_obs, groups):
    """Time window [days past epoch] of each apparition, padded."""
    out = []
    for _, a, b in groups:
        span = t_obs[b] - t_obs[a]
        pad = max(0.4, 0.08 * span)
        out.append((t_obs[a] - pad, t_obs[b] + pad))
    return out


def _block_max(x, n):
    """Maximum over consecutive blocks of n rows (last block may be shorter)."""
    m = int(np.ceil(len(x) / n)) * n
    xp = np.full((m,) + x.shape[1:], np.nan)
    xp[: len(x)] = x
    with warnings.catch_warnings():  # all-NaN blocks (Earth torque off) stay NaN
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmax(xp.reshape((m // n, n) + x.shape[1:]), axis=1)


def torque_history(model, t, S, xf):
    """|L1|, |L2| per Izz from the Sun and the Earth along a trajectory,
    (len(t), 4) = [Sun 1st, Sun 2nd, Earth 1st, Earth 2nd] [rad/day^2]."""
    p9 = F.free_to_params9(xf)
    I, r_cm = inertia_tensor(p9[:6]), p9[6:9]
    bn = bn_batch(S[:, 0], S[:, 1], S[:, 2])
    r_sun = np.array([model.eph.sun_vec(tk) for tk in t])
    r_ear = np.full((len(t), 3), np.nan)
    for k, tk in enumerate(t):
        r = model.eph.earth_vec(tk)
        if r is not None:
            r_ear[k] = r
    out = np.full((len(t), 4), np.nan)
    for c, (GM, r_in) in enumerate(((GM_SUN, r_sun), (GM_EARTH, r_ear))):
        L1, L2 = tidal_torque(GM, np.einsum("nij,nj->ni", bn, r_in), I, r_cm)
        out[:, 2 * c] = np.linalg.norm(L1, axis=1)
        out[:, 2 * c + 1] = np.linalg.norm(L2, axis=1)
    return out


def spin_state(S, xf):
    """Inertial angular momentum per Izz H_N = [BN]^T [I] w [rad/day] and the
    rotational energy 2T/Izz = w.[I]w along a trajectory."""
    p9 = F.free_to_params9(xf)
    I = inertia_tensor(p9[:6])
    w = S[:, 3:6]
    Iw = w @ I.T
    H = np.einsum("nji,nj->ni", bn_batch(S[:, 0], S[:, 1], S[:, 2]), Iw)
    return H, np.einsum("ni,ni->n", w, Iw)


def _drift(H, E):
    """Angle of H from its epoch direction [deg], relative |H| and energy changes."""
    Hn = np.linalg.norm(H, axis=1)
    c = np.clip(H @ H[0] / (Hn * Hn[0]), -1.0, 1.0)
    return np.degrees(np.arccos(c)), Hn / Hn[0] - 1.0, E / E[0] - 1.0


def compute_products(model, res, jd, eul, om, sig, bad_w, obs_weight=1.0, prior_weight=1.0,
                     verbose=True):
    """Everything the figures need beyond the fit itself (dict of arrays)."""
    order = res["order"]
    t_obs = res["t_obs"]
    groups = D.apparitions(jd[order])
    wins = _windows(t_obs, groups)

    # ---- one dense propagation per state: whole arc + each apparition ----
    t_full = np.arange(0.0, wins[-1][1], FULL_STEP)
    t_trk = np.concatenate([np.arange(a, b, TRACK_STEP) for a, b in wins])
    g_trk = np.concatenate([np.full(len(np.arange(a, b, TRACK_STEP)), k)
                            for k, (a, b) in enumerate(wins)])
    t_all, inv = np.unique(np.r_[t_full, t_trk], return_inverse=True)
    i_full, i_trk = inv[: len(t_full)], inv[len(t_full):]
    dense = {}
    for case, x in (("pre", F.x0_internal()), ("post", res["xref"])):
        if verbose:
            print(f"  dense {case}-fit trajectory ({len(t_all)} samples) ...", flush=True)
        dense[case] = F.propagate(model, x, t_all, stm=False)[0]

    out = dict(trk_jd=t_trk + D.EPOCH_JD, trk_group=g_trk)
    for case, S in dense.items():
        Sk = S[i_trk]
        out[f"trk_eul_{case}"] = np.c_[_wrap360(np.degrees(Sk[:, 0])), np.degrees(Sk[:, 1]),
                                       _wrap360(np.degrees(Sk[:, 2]))]
        out[f"trk_w_{case}"] = np.degrees(Sk[:, 3:6])

    # ---- spin state along the whole arc ----
    i_spin = i_full[::SPIN_EVERY]
    out["spin_jd"] = t_full[::SPIN_EVERY] + D.EPOCH_JD
    for case, x in (("pre", F.x0_internal()), ("post", res["xref"])):
        ang, dH, dE = _drift(*spin_state(dense[case][i_spin], x))
        out[f"spin_angle_{case}"], out[f"spin_dH_{case}"], out[f"spin_dE_{case}"] = ang, dH, dE

    # ---- tidal torques along the post-fit trajectory ----
    if verbose:
        print("  tidal-torque history ...", flush=True)
    L = torque_history(model, t_full, dense["post"][i_full], res["xref"])
    per_day = int(round(1.0 / FULL_STEP))
    out["torque_day_jd"] = t_full[::per_day] + D.EPOCH_JD + 0.5
    out["torque_day_max"] = _block_max(L, per_day)
    near = np.isfinite(L[:, 2])  # Earth torque active: flyby windows
    tz, Lz = t_full[near], L[near]
    cut = np.r_[0, np.where(np.diff(tz) > 1.0)[0] + 1, len(tz)]
    zt, zL, zg = [], [], []
    for k in range(len(cut) - 1):
        sl = slice(cut[k], cut[k + 1])
        zt.append(_block_max(tz[sl, None], ZOOM_BLOCK)[:, 0] - 0.5 * ZOOM_BLOCK * FULL_STEP)
        zL.append(_block_max(Lz[sl], ZOOM_BLOCK))
        zg.append(np.full(len(zt[-1]), k))
    out["torque_zoom_jd"] = np.concatenate(zt) + D.EPOCH_JD
    out["torque_zoom_max"] = np.concatenate(zL)
    out["torque_zoom_window"] = np.concatenate(zg)

    # ---- encounter geometry (from the ephemeris samples) ----
    e = model.eph
    out["geo_sun_jd"] = e.sun_t + D.EPOCH_JD
    out["geo_sun_au"] = np.linalg.norm(e.sun_r, axis=1) / D.AU_KM
    out["geo_earth_jd"] = e.ear_t[::4] + D.EPOCH_JD  # 2-h samples
    out["geo_earth_au"] = np.linalg.norm(e.ear_r[::4], axis=1) / D.AU_KM

    # ---- formal covariances at the a-priori linearization: angles only and
    #      angles + spin vector (the double-counting of compare_fit_omega.py) ----
    PHI = res["phi_prefit"]
    zeros = np.zeros((len(t_obs), 3))
    W_eul = np.repeat(1.0 / (sig[order, None] * F.DEG / obs_weight) ** 2, 3, axis=1)
    W_w = 1.0 / (F.omega_sigma_deg(eul[order, 1]) * F.DEG / obs_weight) ** 2
    W_w[bad_w[order]] = 0.0
    Lam = F.prior_information(prior_weight) + F.normal_equations(PHI[:, 0:3, :], zeros, W_eul)[0]
    Lw = F.normal_equations(PHI[:, 3:6, :], zeros, W_w)[0]
    out["sd_angles_omega"] = F.free_to_paper(np.sqrt(np.diag(np.linalg.inv(Lam + Lw))))
    return out
