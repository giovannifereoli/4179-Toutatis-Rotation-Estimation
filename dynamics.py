"""
Rotational dynamics of a tumbling rigid body subject to solar + terrestrial
tidal torques, following Takahashi, Busch & Scheeres (2013), Sections 2 & 5
and Appendix A.

State (estimated) vector, 15 components (Eq. 23), Izz held fixed:
    X = [alpha, beta, gamma,      3-1-3 Euler angles            [rad]
         w1, w2, w3,              body-frame angular velocity   [rad/day]
         Ixx, Iyy, Izz,           inertia ratios (Izz == 1)     [-]
         Ixy, Iyz, Ixz,
         rx, ry, rz]              COM-COF offset                [km]

Internally the propagated dynamic state is s = [alpha,beta,gamma, w1,w2,w3];
the inertia ratios and offset are constant parameters that enter the RHS.

All angles in radians, time in days (UTC) past EPOCH_JD, distance in km.
"""
import bisect
import math
from datetime import datetime

import numpy as np

from data_paper import EPOCH_JD, GM_EARTH, GM_SUN, MSTAR_OVER_IZZ, _to_jd

DEG = np.pi / 180.0

# ---------------------------------------------------------------------------
#  Time scales.  Horizons state vectors are tabulated in TDB; the radar
#  observation epochs (Table 3) and EPOCH_JD are UTC.  TDB - UTC =
#  32.184 s + (TAI - UTC); the periodic TDB - TT term (< 2 ms) is ignored.
# ---------------------------------------------------------------------------
_LEAP_SECONDS = [  # (first UTC day, TAI - UTC [s]) covering 1991-2009
    (datetime(1991, 1, 1), 26.0),
    (datetime(1992, 7, 1), 27.0),
    (datetime(1993, 7, 1), 28.0),
    (datetime(1994, 7, 1), 29.0),
    (datetime(1996, 1, 1), 30.0),
    (datetime(1997, 7, 1), 31.0),
    (datetime(1999, 1, 1), 32.0),
    (datetime(2006, 1, 1), 33.0),
    (datetime(2009, 1, 1), 34.0),
]
_LEAP_JD = np.array([_to_jd(d) for d, _ in _LEAP_SECONDS])
_LEAP_S = np.array([s for _, s in _LEAP_SECONDS])


def tdb_to_utc_jd(jd_tdb):
    """JD(TDB) -> JD(UTC) for 1991-2009 (leap-second table above)."""
    jd_tdb = np.asarray(jd_tdb, float)
    k = np.clip(np.searchsorted(_LEAP_JD, jd_tdb, side="right") - 1, 0, len(_LEAP_S) - 1)
    return jd_tdb - (32.184 + _LEAP_S[k]) / 86400.0


# ===========================================================================
#  Ephemeris interpolation
# ===========================================================================
class Ephemeris:
    """Holds the Horizons samples and returns the inertial vector r FROM
    Toutatis TO the perturbing body (km) at an arbitrary time t [days past
    EPOCH_JD, UTC].

    Sun  : 1-day samples, two-body f-g series interpolation (Section 3).
    Earth: 30-min samples, linear interpolation; the terrestrial torque is
           only active within +/-1 month of an Earth flyby, so outside the
           sampled windows the Earth contribution is reported as inactive.
    """

    def __init__(self, sun_npz, earth_npz):
        s = np.load(sun_npz)
        self.sun_t = tdb_to_utc_jd(s["jd"]) - EPOCH_JD  # days past epoch
        self.sun_r = np.asarray(s["pos"], float)  # Toutatis wrt Sun  [km]
        self.sun_v = np.asarray(s["vel"], float)  # [km/day]
        e = np.load(earth_npz)
        self.ear_t = tdb_to_utc_jd(e["jd"]) - EPOCH_JD
        self.ear_r = np.asarray(e["pos"], float)  # Toutatis wrt Earth [km]
        # window edges of the (sorted) earth samples, used to mask the torque
        self.ear_tmin, self.ear_tmax = self.ear_t[0], self.ear_t[-1]

        # Python-scalar caches: the RHS calls these once per evaluation, and
        # bisect + math on floats is ~10x cheaper than numpy on scalars.
        self._sun_tl = self.sun_t.tolist()
        self._ear_tl = self.ear_t.tolist()
        r0n = np.linalg.norm(self.sun_r, axis=1)
        self._sun_r0n = r0n.tolist()
        self._sun_alpha = (2.0 / r0n - np.einsum("ij,ij->i", self.sun_v, self.sun_v) / GM_SUN).tolist()
        self._sun_sig0 = (np.einsum("ij,ij->i", self.sun_r, self.sun_v) / math.sqrt(GM_SUN)).tolist()

    # ---- Sun : f-g two-body interpolation from the nearest 1-day node ----
    def sun_vec(self, t):
        tl = self._sun_tl
        i = min(max(bisect.bisect_left(tl, t) - 1, 0), len(tl) - 2)
        # pick the closer of node i / i+1 as the propagation anchor
        if abs(t - tl[i + 1]) < abs(t - tl[i]):
            i += 1
        f, g = _fg_coeffs(self._sun_r0n[i], self._sun_alpha[i], self._sun_sig0[i], t - tl[i], GM_SUN)
        return -(f * self.sun_r[i] + g * self.sun_v[i])  # Toutatis -> Sun

    # ---- Earth : linear interpolation; None outside the sampled windows --
    def earth_vec(self, t):
        if t < self.ear_tmin or t > self.ear_tmax:
            return None
        tl = self._ear_tl
        j = min(max(bisect.bisect_left(tl, t) - 1, 0), len(tl) - 2)
        t0, t1 = tl[j], tl[j + 1]
        if t1 - t0 > 0.1:  # gap between flyby windows -> torque off
            return None
        f = (t - t0) / (t1 - t0)
        return -((1.0 - f) * self.ear_r[j] + f * self.ear_r[j + 1])  # Toutatis -> Earth


def _fg_coeffs(r0n, alpha, sigma0, dt, mu):
    """Lagrange f, g of two-body motion over dt (Danby 1962, ch. 6), from a
    universal-variable Kepler solve.  r0n = |r0|, alpha = 1/a,
    sigma0 = r0.v0 / sqrt(mu)."""
    if dt == 0.0:
        return 1.0, 0.0
    sqmu = math.sqrt(mu)
    chi = sqmu * abs(alpha) * dt  # initial guess for the universal anomaly
    for _ in range(60):
        psi = chi * chi * alpha
        c2, c3 = _stumpff(psi)
        r = chi * chi * c2 + sigma0 * chi * (1.0 - psi * c3) + r0n * (1.0 - psi * c2)
        dchi = (sqmu * dt - chi**3 * c3 - sigma0 * chi * chi * c2 - r0n * chi * (1.0 - psi * c3)) / r
        chi += dchi
        if abs(dchi) < 1e-12 * (1.0 + abs(chi)):
            break
    c2, c3 = _stumpff(chi * chi * alpha)
    return 1.0 - chi * chi / r0n * c2, dt - chi**3 / sqmu * c3


def _stumpff(psi):
    """Stumpff functions c2(psi), c3(psi); Taylor series near zero, where the
    closed forms lose digits to cancellation (psi ~ 1e-5 for 1-day arcs)."""
    if abs(psi) < 1e-2:
        c2 = 0.5 - psi * (1 / 24 - psi * (1 / 720 - psi * (1 / 40320 - psi / 3628800)))
        c3 = 1 / 6 - psi * (1 / 120 - psi * (1 / 5040 - psi * (1 / 362880 - psi / 39916800)))
    elif psi > 0.0:
        s = math.sqrt(psi)
        c2 = (1.0 - math.cos(s)) / psi
        c3 = (s - math.sin(s)) / (s * psi)
    else:
        s = math.sqrt(-psi)
        c2 = (1.0 - math.cosh(s)) / psi
        c3 = (math.sinh(s) - s) / (s * -psi)
    return c2, c3


# ===========================================================================
#  Kinematics / rotation matrices
# ===========================================================================
def tilde(a):
    """Cross-product (skew) matrix [a~] (Eq. 7)."""
    return np.array([[0.0, -a[2], a[1]], [a[2], 0.0, -a[0]], [-a[1], a[0], 0.0]])


def R1(th):
    c, s = np.cos(th), np.sin(th)
    return np.array([[1, 0, 0], [0, c, s], [0, -s, c]])


def R3(th):
    c, s = np.cos(th), np.sin(th)
    return np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])


def BN(alpha, beta, gamma):
    """Inertial -> body rotation matrix, 3-1-3 Euler angles (Eq. 1)."""
    return R3(gamma) @ R1(beta) @ R3(alpha)


def Cmat(alpha, beta, gamma):
    """[C(alpha)] such that alpha_dot = [C] w_B  (Eq. 4)."""
    sb, cb = np.sin(beta), np.cos(beta)
    sg, cg = np.sin(gamma), np.cos(gamma)
    return np.array([[sg, cg, 0.0], [cg * sb, -sg * sb, 0.0], [-sg * cb, -cg * cb, sb]]) / sb


def bn_batch(alpha, beta, gamma):
    """BN for arrays of 3-1-3 angles, shape (..., 3, 3)."""
    sa, ca = np.sin(alpha), np.cos(alpha)
    sb, cb = np.sin(beta), np.cos(beta)
    sg, cg = np.sin(gamma), np.cos(gamma)
    M = np.empty(np.shape(alpha) + (3, 3))
    M[..., 0, 0] = cg * ca - sg * cb * sa
    M[..., 0, 1] = cg * sa + sg * cb * ca
    M[..., 0, 2] = sg * sb
    M[..., 1, 0] = -sg * ca - cg * cb * sa
    M[..., 1, 1] = -sg * sa + cg * cb * ca
    M[..., 1, 2] = cg * sb
    M[..., 2, 0] = sb * sa
    M[..., 2, 1] = -sb * ca
    M[..., 2, 2] = cb
    return M


def tidal_torque(GM, rb, I, r_cm):
    """First- (Eq. 17) and second-degree (Eq. 20) tidal torque per Izz from
    one perturber at body-frame positions rb (..., 3): returns (L1, L2)."""
    rb = np.asarray(rb, float)
    r2 = np.einsum("...i,...i->...", rb, rb)[..., None]
    rn = np.sqrt(r2)
    L1 = -(GM * MSTAR_OVER_IZZ / (r2 * rn)) * np.cross(rb, r_cm)
    L2 = (3.0 * GM / (r2 * r2 * rn)) * np.cross(rb, rb @ I.T)
    return L1, L2


def inertia_tensor(p):
    """p = [Ixx,Iyy,Izz,Ixy,Iyz,Ixz] -> symmetric 3x3."""
    Ixx, Iyy, Izz, Ixy, Iyz, Ixz = p
    return np.array([[Ixx, Ixy, Ixz], [Ixy, Iyy, Iyz], [Ixz, Iyz, Izz]])


def _dI_times(v):
    """3x5 matrix [dI/dIxx v, dI/dIyy v, dI/dIxy v, dI/dIyz v, dI/dIxz v]."""
    return np.array([[v[0], 0.0, v[1], 0.0, v[2]],
                     [0.0, v[1], v[0], v[2], 0.0],
                     [0.0, 0.0, 0.0, v[1], v[0]]])


# ===========================================================================
#  Full RHS  s_dot = F(s; params, t)   and dynamics matrix A
# ===========================================================================
class Model:
    """Torque-driven rotational dynamics.  The tidal torque per Izz from each
    perturber (GM, body-frame position r_b) is the sum of
        first degree  (Eq. 17):  L1 = -G M* Ms / r^3 [r_b~] r_cm
        second degree (Eq. 20):  L2 = 3 G Ms / r^5 [r_b~][I] r_b
    """

    def __init__(self, ephem):
        self.eph = ephem

    def perturbers(self, t):
        """List of (GM, r_in) active at time t (one ephemeris evaluation)."""
        out = [(GM_SUN, self.eph.sun_vec(t))]
        re = self.eph.earth_vec(t)
        if re is not None:
            out.append((GM_EARTH, re))
        return out

    # -------- public wrappers taking the 9 parameters ------------------
    def fdot(self, t, s, params):
        """State derivative of the dynamic 6-state."""
        I = inertia_tensor(params[:6])
        return self.evaluate(t, s, I, np.linalg.inv(I), params[6:9], jac=False)[0]

    def Amat(self, t, s, params):
        """Dynamics matrix A = dFdot/dZ (Appendix A), 14x14, on the augmented
        state Z = [s(6), Ixx,Iyy,Ixy,Iyz,Ixz(5), rx,ry,rz(3)] (Izz held)."""
        I = inertia_tensor(params[:6])
        A = np.zeros((14, 14))
        A[0:6] = self.evaluate(t, s, I, np.linalg.inv(I), params[6:9], jac=True)[1]
        return A

    # -------- core: s_dot and the 6 non-trivial rows of A ---------------
    def evaluate(self, t, s, I, Iinv, r_cm, jac=True):
        """Return (s_dot (6,), A6 (6,14) or None).  I, Iinv, r_cm are constant
        over a propagation, so callers pass them precomputed."""
        a, b, g = float(s[0]), float(s[1]), float(s[2])
        w = np.asarray(s[3:6], float)
        sa, ca = math.sin(a), math.cos(a)
        sb, cb = math.sin(b), math.cos(b)
        sg, cg = math.sin(g), math.cos(g)
        # 3-1-3 inertial -> body, R3(gamma) R1(beta) R3(alpha) written out
        bn = np.array([[cg * ca - sg * cb * sa, cg * sa + sg * cb * ca, sg * sb],
                       [-sg * ca - cg * cb * sa, -sg * sa + cg * cb * ca, cg * sb],
                       [sb * sa, -sb * ca, cb]])

        Iw = I @ w
        wt = tilde(w)
        L = np.zeros(3)
        if jac:
            G = np.zeros((3, 3))  # sum dL/dr_b [r_b~]   (-> dL/d angles)
            dLdI = np.zeros((3, 5))  # dL/d(Ixx,Iyy,Ixy,Iyz,Ixz)
            dLdr = np.zeros((3, 3))  # dL/dr_cm
            rcmt = tilde(r_cm)
        for GM, r_in in self.perturbers(t):
            rb = bn @ r_in  # body-frame position of perturber
            r2 = float(rb @ rb)
            rn = math.sqrt(r2)
            rt = tilde(rb)
            k2 = 3.0 * GM / (r2 * r2 * rn)
            k1 = GM * MSTAR_OVER_IZZ / (r2 * rn)
            Irb = I @ rb
            L2 = k2 * (rt @ Irb)
            L1 = -k1 * (rt @ r_cm)
            L += L1 + L2
            if jac:
                # dL/d(angles) = dL/dr_b [r_b~] B.  Of dL/dr_b only the part
                # from [r_b~] survives: the radial part (through r) is
                # ~ x r_b^T and r_b^T [r_b~] = 0 (a rotation keeps |r_b|).
                G += (k2 * (rt @ I - tilde(Irb)) + k1 * rcmt) @ rt
                dLdI += k2 * (rt @ _dI_times(rb))
                dLdr -= k1 * rt

        # Euler's equation (Eq. 8) with I -> Ixx..Izz (Izz cancels overall)
        wdot = Iinv @ (L - wt @ Iw)
        C = np.array([[sg, cg, 0.0], [cg * sb, -sg * sb, 0.0], [-sg * cb, -cg * cb, sb]]) / sb
        sdot = np.empty(6)
        sdot[0:3] = C @ w  # kinematics (Eq. 4)
        sdot[3:6] = wdot
        if not jac:
            return sdot, None

        A6 = np.zeros((6, 14))
        # d(alpha_dot)/d(alpha,beta,gamma)  (A1-A3); d/d alpha = 0
        w1, w2 = float(w[0]), float(w[1])
        p = sg * w1 + cg * w2
        q = cg * w1 - sg * w2
        A6[0:3, 1] = (-p * cb / sb**2, 0.0, p / sb**2)
        A6[0:3, 2] = (q / sb, -p, -q * cb / sb)
        # d(alpha_dot)/d(omega) = [C]  (A4)
        A6[0:3, 3:6] = C
        # d(omega_dot)/d(alpha,beta,gamma): torque depends on attitude (A5).
        # B maps Euler-angle rates to body rates: w = B alpha_dot (= C^-1).
        B = np.array([[sb * sg, cg, 0.0], [sb * cg, -sg, 0.0], [cb, 0.0, 1.0]])
        A6[3:6, 0:3] = Iinv @ (G @ B)
        # d(omega_dot)/d(omega)  (A6)
        A6[3:6, 3:6] = Iinv @ (tilde(Iw) - wt @ I)
        # d(omega_dot)/d(inertia ratios)  (A7-A10):
        #   Iinv (dL/dI - dI wdot - [w~] dI w)
        A6[3:6, 6:11] = Iinv @ (dLdI - _dI_times(wdot) - wt @ _dI_times(w))
        # d(omega_dot)/d(r_cm)  (A21, A22)
        A6[3:6, 11:14] = Iinv @ dLdr
        return sdot, A6
