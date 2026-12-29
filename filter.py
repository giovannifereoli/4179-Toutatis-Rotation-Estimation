"""
State + STM propagation and the batch least-squares filter
(Takahashi, Busch & Scheeres 2013, Section 5; Eqs. 21-34).

Internal units: angles [rad], angular velocity [rad/day], inertia [-],
offset [km], time [days past EPOCH_JD].

Free (estimated) parameter ordering (14, Izz held at 1):
    [alpha, beta, gamma, w1, w2, w3, Ixx, Iyy, Ixy, Iyz, Ixz, rx, ry, rz]
"""

import time

import numpy as np
from scipy.integrate import solve_ivp

import data_paper as D
from dynamics import inertia_tensor

DEG = np.pi / 180.0
NFREE = 14
NDYN = 6  # dynamic states; the other 8 free variables are constant parameters


# unit conversion of an *internal* free-state vector <-> paper (deg) units
def free_to_params9(xf):
    """xf(14) -> params9 = [Ixx,Iyy,Izz,Ixy,Iyz,Ixz, rx,ry,rz] for the RHS."""
    Ixx, Iyy, Ixy, Iyz, Ixz = xf[6:11]
    rx, ry, rz = xf[11:14]
    return np.array([Ixx, Iyy, 1.0, Ixy, Iyz, Ixz, rx, ry, rz])


def x0_internal():
    """A-priori free state (14) in internal units from Table 2."""
    x = D.X0_INITIAL.copy().astype(float)
    # convert angles & rates to rad / rad-per-day
    x[0:3] *= DEG
    x[3:6] *= DEG
    return x[D.FREE_IDX]


def sigma_internal():
    s = D.SIGMA_APRIORI.copy().astype(float)
    s[0:3] *= DEG
    s[3:6] *= DEG
    return s[D.FREE_IDX]


def free_to_paper(v):
    """Free-ordered vector (14) -> full 15-state in paper units (deg, deg/day);
    the held Izz slot is 0 (for a value vector, fill it from X0_INITIAL)."""
    out = np.zeros(len(D.STATE_NAMES))
    out[D.FREE_IDX] = v
    out[0:6] /= DEG
    return out


def omega_sigma_deg(beta_deg):
    """Geometry-aware per-observation spin-vector sigmas [deg/day], (N,3).

    Section 4 quotes 2-10 deg/day and Table 3 omits the actual values.  The
    transverse components w1,w2 are ill-determined near the end-on (small
    beta) geometry: sigma_perp = clip(2/sin^2(beta), 2, 30) deg/day, while the
    dominant w3 keeps 2 deg/day.  An approximation of the unpublished values.
    """
    beta = np.asarray(beta_deg, float)
    sperp = np.clip(2.0 / np.sin(np.deg2rad(beta)) ** 2, 2.0, 30.0)
    return np.column_stack([sperp, sperp, np.full(len(beta), 2.0)])


# ===========================================================================
#  Propagation of  s(6) + STM Phi(14x14)
# ===========================================================================
def propagate(model, xf, t_eval, rtol=1e-10, atol=1e-12, max_step=0.5,
              progress=False, stm=True):
    """Integrate the dynamic 6-state (and, if stm, the STM) from epoch (t=0)
    to each time in t_eval (sorted, >0).  Returns:
        S   : (len(t_eval), 6)  dynamic state at each time
        PHI : (len(t_eval), 14, 14) STM Phi(t_k, t0), or None if not stm

    The parameters are constant, so Phi = [[Phi_s, Phi_p], [0, I]] and only
    its top 6 rows are integrated:  d/dt [Phi_s Phi_p] = A_s [Phi_s Phi_p]
    + [0 A_p],  with A_s = dF/ds (6x6) and A_p = dF/dp (6x8).
    """
    params = free_to_params9(xf)
    I = inertia_tensor(params[:6])
    Iinv = np.linalg.inv(I)
    r_cm = params[6:9].copy()
    T = float(t_eval[-1])
    pg = {"last": time.time()}

    def report(t):
        now = time.time()
        if now - pg["last"] > 3.0:
            print(f"\r    integrating: t={t:7.0f}/{T:.0f} d ({100 * t / T:5.1f}%)",
                  end="", flush=True)
            pg["last"] = now

    if stm:
        z0 = np.concatenate([xf[0:NDYN], np.eye(NDYN, NFREE).ravel()])

        def rhs(t, z):
            sdot, A6 = model.evaluate(t, z[0:NDYN], I, Iinv, r_cm, jac=True)
            Phi = z[NDYN:].reshape(NDYN, NFREE)
            dPhi = A6[:, 0:NDYN] @ Phi
            dPhi[:, NDYN:] += A6[:, NDYN:]
            if progress:
                report(t)
            return np.concatenate([sdot, dPhi.ravel()])
    else:
        z0 = np.array(xf[0:NDYN], float)

        def rhs(t, z):
            if progress:
                report(t)
            return model.evaluate(t, z, I, Iinv, r_cm, jac=False)[0]

    sol = solve_ivp(rhs, (0.0, T), z0, method="DOP853", t_eval=t_eval,
                    rtol=rtol, atol=atol, max_step=max_step)
    if not sol.success:
        raise RuntimeError(sol.message)
    Z = sol.y.T
    S = Z[:, 0:NDYN]
    if not stm:
        return S, None
    PHI = np.zeros((len(Z), NFREE, NFREE))
    PHI[:, 0:NDYN, :] = Z[:, NDYN:].reshape(-1, NDYN, NFREE)
    PHI[:, NDYN:, NDYN:] = np.eye(NFREE - NDYN)
    return S, PHI


# ===========================================================================
#  Batch least-squares filter  (Gauss-Newton on Eq. 34)
# ===========================================================================
def wrap_pi(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def normal_equations(H, y, W):
    """sum_k H_k^T W_k H_k and sum_k H_k^T W_k y_k for stacked observation
    rows: H (N,m,n), y (N,m), W (N,m) diagonal weights (0 = row unused)."""
    HW = H * W[:, :, None]
    return np.einsum("kmi,kmj->ij", HW, H), np.einsum("kmi,km->i", HW, y)


def prior_information(prior_weight=1.0):
    """A-priori information matrix P0^-1 (scaled by prior_weight)."""
    return np.diag(prior_weight / sigma_internal() ** 2)


def run_filter(model, obs_jd, obs_eul_deg, obs_sig_deg, n_iter=8, verbose=True,
               lm=0.0, obs_weight=1.0, prior_weight=1.0,
               fit_omega=False, obs_omega_deg=None, sigma_omega_deg=None,
               omega_mask=None, tol=1e-4):
    """Fit the 3-1-3 Euler-angle observations.  Returns dict with the
    converged free state, covariance, and per-iteration diagnostics.

    obs_weight   : >1 tightens the observation uncertainties (sigma_eff =
                   sigma_obs / obs_weight), i.e. trusts the data more relative
                   to the a-priori.  This also rescales the *normalized*
                   residual plots by obs_weight, so the post-fit points spread
                   out toward the +/-3 sigma band instead of sitting < 1 sigma.
    prior_weight : >1 tightens the a-priori covariance (P0_eff = P0/prior_weight),
                   i.e. holds the solution closer to the Table-2 initial values.
    Note: the paper inflated the observation sigmas to 15/20 deg precisely to
    make the long-arc batch converge, so obs_weight beyond a few may reintroduce
    convergence trouble - raise it gradually.
    tol          : stop when |dx / sigma_apriori| < tol.

    fit_omega    : EXPERIMENTAL (default False = the paper's angles-only fit).
                   If True, the body angular velocity is ALSO added to the
                   observation vector: the partial rows H~_w = Phi[3:6,:] are
                   stacked under the Euler-angle rows.  This is *not* the paper's
                   approach - the radar spin vector is derived from the same
                   orientation imagery as the angles (so it double-counts
                   information and over-tightens the covariance), and its true
                   per-observation uncertainties are geometry dependent and were
                   omitted from Table 3.  Provide obs_omega_deg (N,3).
    sigma_omega_deg : per-component omega sigma [deg/day].  Scalar, (N,) or
                   (N,3).  If None, omega_sigma_deg(beta) is used (see there).
    omega_mask   : (N,) bool, rows whose spin vector may be fitted (False for
                   corrupt rows, see data_paper.omega_outliers).  Default: all.
    """
    t_obs = obs_jd - D.EPOCH_JD  # days past epoch
    order = np.argsort(t_obs)
    t_obs = t_obs[order]
    y_obs = obs_eul_deg[order] * DEG  # rad, shape (N,3)
    sig = obs_sig_deg[order] * DEG / obs_weight  # effective (weighted) sigma
    W_eul = np.repeat(1.0 / sig[:, None] ** 2, 3, axis=1)  # (N,3)

    # ---- optional angular-velocity observations ----
    sigw = None
    if fit_omega:
        if obs_omega_deg is None:
            raise ValueError("fit_omega=True requires obs_omega_deg")
        w_obs = obs_omega_deg[order] * DEG  # rad/day, (N,3)
        if sigma_omega_deg is None:
            sigw = omega_sigma_deg(obs_eul_deg[order, 1])
        else:  # scalar, per-row (N,) or (N,3): rows follow the input order
            s_in = np.asarray(sigma_omega_deg, float)
            if s_in.ndim >= 1 and len(s_in) == len(order) and s_in.shape != (3,):
                s_in = s_in[order]
                if s_in.ndim == 1:
                    s_in = s_in[:, None]
            sigw = np.broadcast_to(s_in, (len(order), 3)).copy()
        sigw = sigw * DEG / obs_weight  # rad/day, (N,3)
        W_w = 1.0 / sigw**2  # per-component weight
        if omega_mask is not None:
            W_w[~np.asarray(omega_mask, bool)[order]] = 0.0

    xbar = x0_internal()  # a-priori mean (free)
    P0inv = prior_information(prior_weight)
    xref = xbar.copy()
    sig_ap = sigma_internal()

    history = []
    converged = False
    for it in range(n_iter):
        if verbose:
            print(f"  iter {it}: propagating {len(t_obs)} obs over {t_obs[-1]:.0f} d ...",
                  flush=True)
        t0 = time.time()
        S, PHI = propagate(model, xref, t_obs, progress=verbose)
        if verbose:
            print(f"\r    propagation done in {time.time() - t0:5.1f}s" + " " * 20, flush=True)
        # residuals (observed - computed), wrapped
        y = wrap_pi(y_obs - S[:, 0:3])  # (N,3)
        if it == 0:  # pre-fit (a-priori state)
            prefit_norm = y / sig[:, None]
            prefit_w = S[:, 3:6] / DEG  # deg/day
            phi_prefit = PHI

        Lam, N = normal_equations(PHI[:, 0:3, :], y, W_eul)  # H~ Phi = Phi[0:3,:]
        Lam += P0inv
        N += P0inv @ (xbar - xref)
        if fit_omega:  # stack the omega rows H~_w = Phi[3:6,:] (rates: no wrap)
            Lw, Nw = normal_equations(PHI[:, 3:6, :], w_obs - S[:, 3:6], W_w)
            Lam += Lw
            N += Nw
        # optional Levenberg-Marquardt damping for robustness on the long,
        # highly phase-sensitive arc
        dx = np.linalg.solve(Lam + lm * np.diag(np.diag(Lam)), N)
        P = np.linalg.inv(Lam)
        xref = xref + dx

        rn = y / sig[:, None]
        rms = np.sqrt(np.mean(rn**2))
        step = np.linalg.norm(dx / sig_ap)
        history.append(dict(it=it, rms_norm=rms, step=step, resid_std=np.std(rn)))
        if verbose:
            print(f"    normalized-RMS={rms:7.4f}  |dx/sigma|={step:.3e}", flush=True)
        if step < tol:
            converged = True
            break

    # final residuals at the updated solution (state only: no STM needed)
    if verbose:
        print("  computing post-fit residuals ...", flush=True)
    t0 = time.time()
    S, _ = propagate(model, xref, t_obs, progress=verbose, stm=False)
    if verbose:
        print(f"\r    propagation done in {time.time() - t0:5.1f}s" + " " * 20, flush=True)
    y_final = wrap_pi(y_obs - S[:, 0:3])
    return dict(
        xref=xref,
        P=P,
        history=history,
        converged=converged,
        t_obs=t_obs,
        order=order,
        resid_norm=y_final / sig[:, None],
        S=S,
        comp_eul=S[:, 0:3],
        comp_w=S[:, 3:6],
        prefit_norm=prefit_norm,
        prefit_w=prefit_w,
        phi_prefit=phi_prefit,  # STM at the a-priori linearization
        fit_omega=fit_omega,
        omega_sigma_deg=(sigw / DEG) if fit_omega else None,
    )


# ===========================================================================
#  Finite-difference validation of the dynamics matrix A
# ===========================================================================
def fd_check_A(model, t, s, params, eps=1e-7):
    """Compare analytic Amat against a central finite-difference Jacobian of
    the augmented RHS [fdot ; 0] w.r.t. the 14 free variables."""

    def aug_rhs(z14):
        return model.fdot(t, z14[0:6], free_to_params9(z14))  # 6-vector

    z = np.concatenate([s, params[[0, 1, 3, 4, 5]], params[6:9]])  # 14 free
    Aana = model.Amat(t, s, params)
    Jnum = np.zeros((6, 14))
    for j in range(14):
        zp = z.copy()
        zm = z.copy()
        h = eps * max(1.0, abs(z[j]))
        zp[j] += h
        zm[j] -= h
        Jnum[:, j] = (aug_rhs(zp) - aug_rhs(zm)) / (2 * h)
    return Aana[0:6, :], Jnum
