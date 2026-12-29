"""
Figures of the reproduction, in the shared journal style (figstyle.py).

run_pipeline.py calls make_figures() after the fit.  To restyle without
refitting, redraw everything from the saved solution:

    python plots.py            # reads out/solution.npz, writes out/*.pdf

Figures (all full text width of new-aiaa unless noted):
    figure7_euler_residuals.pdf     normalized Euler-angle residuals, pre/post fit
    figure8_omega_residuals.pdf     normalized spin-vector residuals (validation)
    figure_state_vs_published.pdf   estimate vs Table 2, in published sigmas (0.62 TW)
    figure_sigma_comparison.pdf     formal 1-sigma vs published, over a-priori 1-sigma
    figure_inertia_corner.pdf       inertia-ratio covariance vs published (0.82 TW)
    figure_correlation.pdf          posterior correlation matrix (0.62 TW)
    figure_euler_tracks.pdf         observed vs computed Euler angles per apparition
    figure_omega_tracks.pdf         observed vs computed spin vector per apparition
    figure_residual_histograms.pdf  residual distributions vs N(0, 1)
    figure_geometry.pdf             Sun / Earth distance and radar epochs
    figure_torques.pdf              tidal-torque history by body and degree
    figure_spin_state.pdf           angular-momentum and energy drift
"""
import logging
import os
import sys
from datetime import datetime

import matplotlib

matplotlib.use("Agg")  # scripts only write files
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import data_paper as D
import figstyle as FIG  # applies the style on import

# matplotlib >= 3.11 warns that CMU Serif regular is weight 500, not 400, on
# every text draw, and then uses that (correct) face anyway
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)

OUT = os.path.join(HERE, "out")
TW = FIG.AIAA_TW

# ---- fixed colour assignments of this project ----------------------------
C_FIT = FIG.BLUE  # this fit (post-fit, estimated state)
C_PRE = FIG.PURPLE  # a priori (pre-fit, Table 2 initial state)
C_PUB = FIG.VERMILLION  # published (Takahashi et al. 2013)
C_OBS = FIG.GREEN  # radar observations (Table 3)
C_FITW = FIG.SKY  # this fit with the spin vector also fitted
BODY_COLOR = {"Sun": FIG.ORANGE, "Earth": FIG.VIOLET}
DEGREE_LS = {1: "--", 2: "-"}
STATION_MARK = {"Goldstone": dict(marker="v", ms=4.5, mfc=FIG.WINE, mec="w", mew=0.4),
                "Arecibo": dict(marker="+", ms=5.0, mec=FIG.WINE, mew=1.0)}
L_FIT, L_PRE, L_PUB = "This Fit", "A Priori (Table 2 Initial)", "Published (Takahashi et al. 2013)"

# residual figures: one colour and marker per vector component
COMP_COLOR = (FIG.BLUE, FIG.VERMILLION, FIG.GREEN)
COMP_MARK = (("o", 4.0), ("s", 3.6), ("D", 3.3))
COMP_DODGE = (-0.22, 0.0, 0.22)  # x offsets so the three components stay distinct
FLAG = dict(ls="none", marker="x", ms=4.5, color="0.15", mew=0.7)

# state-vector labels, in the 15-state (paper) order
PARAM_TEX = [r"$\alpha$", r"$\beta$", r"$\gamma$", r"$\omega_1$", r"$\omega_2$", r"$\omega_3$",
             r"$I_{xx}$", r"$I_{yy}$", r"$I_{zz}$", r"$I_{xy}$", r"$I_{yz}$", r"$I_{xz}$",
             r"$r_x$", r"$r_y$", r"$r_z$"]
GROUPS = [("Attitude", [0, 1, 2]), ("Spin Rate", [3, 4, 5]),
          ("Inertia Ratio", [6, 7, 9, 10, 11]), ("COM-COF Offset", [12, 13, 14])]

_JD_MPL0 = D._to_jd(datetime.fromisoformat(mdates.get_epoch()))


def dnum(jd):
    """Matplotlib date numbers of Julian dates (UTC)."""
    return np.asarray(jd, float) - _JD_MPL0


def savefig(fig, path, width=None):
    """Crop to the printed width (default: the canvas width) and write a PDF."""
    FIG.fit_width(fig, width)
    FIG.save(fig, path, bbox_inches="tight")
    plt.close(fig)
    return path


def tight_grid(fig):
    fig.get_layout_engine().set(w_pad=0.02, h_pad=0.03, wspace=0.04, hspace=0.06)


def tuple_legend(fig, h, l, ncol=None, **kw):
    """Figure legend above a constrained grid (tuple handles drawn side by side)."""
    opts = dict(loc="outside upper center", ncol=ncol or len(h), frameon=False,
                fontsize=FIG.FS_NOTE, handler_map={tuple: HandlerTuple(ndivide=None, pad=0.0)})
    opts.update(kw)
    return fig.legend(h, l, **opts)


def date_ticks(ax, span_days, width_in, fmt="%b %d"):
    """Whole-day ticks across a window of span_days, one per ~0.5 in of a
    panel width_in wide (at least two), so narrow panels do not collide."""
    nt = max(2, int(width_in / 0.5))
    ax.xaxis.set_major_locator(mdates.DayLocator(interval=max(1, int(np.ceil(span_days / nt)))))
    ax.xaxis.set_major_formatter(mdates.DateFormatter(fmt))
    ax.tick_params(axis="x", labelsize=FIG.FS_SMALL)


def break_wraps(x, y, thr=180.0):
    """Insert gaps where a wrapped angle jumps by more than thr degrees."""
    j = np.where(np.abs(np.diff(y)) > thr)[0] + 1
    return np.insert(x, j, np.nan), np.insert(y, j, np.nan)


def earth_windows(jd, thr=0.5):
    """Slices of the (sorted) Earth-ephemeris samples, one per flyby window."""
    cut = np.r_[0, np.where(np.diff(jd) > thr)[0] + 1, len(jd)]
    return [slice(cut[k], cut[k + 1]) for k in range(len(cut) - 1)]


# ===========================================================================
#  Figures 7 and 8: normalized residuals
# ===========================================================================
def sigma_bands(ax, x0, x1):
    """+/-1, 2, 3 sigma levels of a normalized residual as flat grey bands
    with hairlines (named by sigma_labels once the layout is final)."""
    for k, g in ((3, "0.95"), (2, "0.91"), (1, "0.86")):
        ax.fill_between([x0, x1], -k, k, facecolor=g, edgecolor="none", zorder=1)
    for k in (3, 2, 1):
        for sgn in (-1, 1):
            ax.axhline(sgn * k, color="0.7", lw=0.4, zorder=1)
    ax.axhline(0.0, color="0.6", lw=0.4, zorder=1)
    ax.set_xlim(x0, x1)


def sigma_labels(ax):
    """Name the sigma levels just outside the right spine: all three if they
    are far enough apart at the drawn scale, else 1 and 3 sigma, else 3 sigma."""
    fig = ax.figure
    fig.canvas.draw()  # final layout -> axes height
    y0, y1 = ax.get_ylim()
    pt_per_sigma = 72.0 * ax.get_position().height * fig.get_size_inches()[1] / (y1 - y0)
    room = 1.15 * FIG.FS_NOTE
    named = (1, 2, 3) if pt_per_sigma >= room else (1, 3) if 2 * pt_per_sigma >= room else (3,)
    for k in named:
        ax.annotate(rf"{k}$\sigma$", xy=(1.0, k), xycoords=("axes fraction", "data"),
                    xytext=(4, 0), textcoords="offset points", fontsize=FIG.FS_NOTE,
                    color="0.45", ha="left", va="center", annotation_clip=False)


def residual_figure(jd, pre, post, labels, ylabel, path, flag=None, flag_label=None,
                    titles=("Pre-Fit: A Priori State", "Post-Fit: Estimated State")):
    """Normalized residuals of a 3-vector, pre-fit (top) and post-fit (bottom),
    against observation number grouped by radar apparition.

    Rows in `flag` are drawn as dark crosses on the frame edge (off scale) and
    the y-scale is set from the other rows, so those stay legible.
    """
    n = len(jd)
    x = np.arange(1, n + 1, dtype=float)
    flag = np.zeros(n, bool) if flag is None else np.asarray(flag, bool)
    ok = ~flag
    ymax = max(3.5, 1.12 * float(np.nanmax(np.abs(np.r_[pre[ok], post[ok]]))))
    groups = D.apparitions(jd)

    fig, axs = plt.subplots(2, 1, figsize=(TW, 0.45 + 1.45 * 2), sharex=True,
                            sharey=True, layout="constrained")
    tight_grid(fig)
    for ax, data, title in zip(axs, (pre, post), titles):
        sigma_bands(ax, 0.4, n + 0.6)
        for (_, _, last) in groups[:-1]:  # apparition dividers
            ax.axvline(last + 1.5, color="0.55", lw=0.6, ls=":", zorder=2)
        for j, lab in enumerate(labels):
            mk, ms = COMP_MARK[j]
            ax.plot(x[ok] + COMP_DODGE[j], data[ok, j], ls="none", marker=mk, ms=ms,
                    zorder=5 + j, label=lab, **FIG.marker(COMP_COLOR[j]))
        if flag.any():  # off-scale rows: one cross on the edge, on the side they leave
            side = np.sign(np.nansum(data[flag], axis=1))
            ax.plot(x[flag], side * ymax, clip_on=False, zorder=9, **FLAG)
        ax.set_title(title, fontsize=FIG.FS_TEXT, loc="left")
        ax.grid(True, axis="y")
        ax.set_axisbelow(True)
    axs[0].set_ylim(-ymax, ymax)
    ax = axs[-1]
    ax.set_xticks([0.5 * (a + b) + 1 for _, a, b in groups])  # group centres
    ax.set_xticklabels([str(y) for y, _, _ in groups])
    for a_ in axs:
        a_.tick_params(axis="x", length=0)
    ax.set_xlabel("Radar Apparition  [Year]")
    fig.supylabel(ylabel, fontsize=FIG.FS_LABEL)

    h, l = axs[0].get_legend_handles_labels()
    if flag.any():
        h.append(Line2D([], [], **FLAG))
        l.append(flag_label)
    fig.legend(h, l, loc="outside upper center", ncol=len(h), frameon=False,
               fontsize=FIG.FS_NOTE)
    for a_ in axs:
        sigma_labels(a_)
    return savefig(fig, path)


# ===========================================================================
#  Comparison with the published solution (Table 2)
# ===========================================================================
def _group_rows(gap=0.6):
    """y positions (top to bottom) of the free parameters, a gap between groups;
    returns (rows, y, separators, [(group name, y centre)])."""
    rows, ys, seps, names, y = [], [], [], [], 0.0
    for g, (name, idx) in enumerate(GROUPS):
        if g:
            seps.append(y + 0.5 - 0.5 * gap - 0.5)
            y -= gap
        top = y
        for i in idx:
            rows.append(i)
            ys.append(y)
            y -= 1.0
        names.append((name, 0.5 * (top + y + 1.0)))
    return np.array(rows), np.array(ys), seps, names


def state_vs_published(sol, path):
    """Estimate and a priori minus the published value, in published 1-sigma."""
    rows, ys, seps, names = _group_rows()
    pub, spub = D.X_PUBLISHED[rows], D.SIGMA_PUBLISHED[rows]
    pf = (sol["full"][rows] - pub) / spub
    ef = sol["full_sd"][rows] / spub
    pa = (D.X0_INITIAL[rows] - pub) / spub
    xm = max(3.5, 1.08 * float(np.max(np.abs(np.r_[pf + ef, pf - ef, pa]))))

    fig, ax = plt.subplots(figsize=(0.62 * TW, 3.4))
    for k, g in ((3, "0.95"), (2, "0.91"), (1, "0.86")):
        ax.axvspan(-k, k, facecolor=g, edgecolor="none", zorder=0)
    for k in (1, 2, 3):
        for sgn in (-1, 1):
            ax.axvline(sgn * k, color="0.7", lw=0.4, zorder=1)
    lp = ax.axvline(0.0, color=C_PUB, lw=0.9, zorder=2)
    for s_ in seps:
        ax.axhline(s_, color="0.55", lw=0.6, ls=":", zorder=2)
    ha = ax.plot(pa, ys + 0.17, ls="none", marker="D", ms=3.3, zorder=5, **FIG.marker(C_PRE))[0]
    hf = ax.errorbar(pf, ys - 0.17, xerr=ef, fmt="o", ms=4.0, color=C_FIT, mfc=C_FIT, mec="w",
                     mew=0.4, elinewidth=0.9, capsize=0, zorder=6)
    ax.set_yticks(ys)
    ax.set_yticklabels([PARAM_TEX[i] for i in rows])
    ax.tick_params(axis="y", length=0)
    for name, yc in names:
        ax.annotate(name, xy=(1.0, yc), xycoords=("axes fraction", "data"), xytext=(4, 0),
                    textcoords="offset points", fontsize=FIG.FS_NOTE, color=FIG.DARK,
                    ha="left", va="center", annotation_clip=False)
    ax.set_ylim(ys.min() - 0.7, ys.max() + 0.7)
    ax.set_xlim(-xm, xm)
    ax.set_xlabel(r"(Value $-$ Published) / Published 1$\sigma$  [-]")
    ax.grid(True, axis="x")
    ax.set_axisbelow(True)
    bands = tuple(Patch(fc=g, ec="none") for g in ("0.86", "0.91", "0.95")) + (lp,)
    FIG.legend_above(ax, [hf, ha, bands],
                     [rf"{L_FIT} $\pm$ 1$\sigma$", L_PRE,
                      r"Published $\pm$ 1$\sigma$, 2$\sigma$, 3$\sigma$"],
                     ncol=3, fontsize=FIG.FS_NOTE, handlelength=2.0)
    return savefig(fig, path)


def sigma_comparison(sol, path):
    """Formal 1-sigma of this fit (angles only, and with the spin vector) and
    of the published solution, each over the a-priori 1-sigma."""
    rows, _, _, _ = _group_rows()
    sap = D.SIGMA_APRIORI[rows]
    cases = [(L_FIT + " (Angles)", sol["full_sd"][rows] / sap, C_FIT),
             ("This Fit + Spin Vector", sol["sd_angles_omega"][rows] / sap, C_FITW),
             ("Published", D.SIGMA_PUBLISHED[rows] / sap, C_PUB)]
    fig, ax = plt.subplots(figsize=(TW, 2.2))
    x = np.arange(len(rows)) * 1.25
    w = 1.0 / len(cases)
    offs = (np.arange(len(cases)) - (len(cases) - 1) / 2) * w
    for (lab, v, c), off in zip(cases, offs):
        ax.bar(x + off, v, w, color=c, edgecolor="w", lw=0.3, label=lab, zorder=2)
    ax.axhline(1.0, color="0.35", lw=0.6, zorder=3, label=r"A Priori 1$\sigma$")
    k = 0
    for _, idx in GROUPS[:-1]:  # dividers between parameter groups
        k += len(idx)
        ax.axvline(0.5 * (x[k - 1] + x[k]), color="0.55", lw=0.6, ls=":", zorder=1)
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels([PARAM_TEX[i] for i in rows])
    ax.tick_params(axis="x", length=0)
    ax.set_xlim(x[0] - 0.75, x[-1] + 0.75)
    ax.set_ylabel(r"Formal 1$\sigma$ / A Priori 1$\sigma$  [-]")
    ax.grid(True, axis="y")
    ax.set_axisbelow(True)
    FIG.legend_above(ax, ncol=4, fontsize=FIG.FS_NOTE, handlelength=1.2)
    return savefig(fig, path)


def _ellipse(mean, cov, k, npts=200):
    vals, vecs = np.linalg.eigh(cov)
    t = np.linspace(0.0, 2.0 * np.pi, npts)
    e = vecs @ (k * np.sqrt(np.maximum(vals, 0.0))[:, None] * np.array([np.cos(t), np.sin(t)]))
    return mean[0] + e[0], mean[1] + e[1]


def inertia_corner(sol, path):
    """Corner plot of the five estimated inertia ratios: this fit's 1-2-3 sigma
    regions (2-D) and Gaussians (1-D) against the published values +/- 1 sigma
    and the a priori +/- 1 sigma.  Published correlations are not given."""
    idx = [6, 7, 9, 10, 11]
    fpos = [D.FREE_IDX.index(i) for i in idx]
    mu, C = sol["full"][idx], sol["P"][np.ix_(fpos, fpos)]
    sd = np.sqrt(np.diag(C))
    pub, spub = D.X_PUBLISHED[idx], D.SIGMA_PUBLISHED[idx]
    x0, s0 = D.X0_INITIAL[idx], D.SIGMA_APRIORI[idx]
    lo = np.minimum.reduce([mu - 3.3 * sd, x0 - 1.1 * s0, pub - 1.1 * spub])
    hi = np.maximum.reduce([mu + 3.3 * sd, x0 + 1.1 * s0, pub + 1.1 * spub])
    lo, hi = lo - 0.04 * (hi - lo), hi + 0.04 * (hi - lo)
    fills = FIG.hpd_fills(C_FIT)  # 3, 2, 1 sigma tints
    n = len(idx)
    W = 0.82 * TW
    fig, axs = plt.subplots(n, n, figsize=(W, W + 0.45), layout="constrained")
    tight_grid(fig)
    h_pub = h_pre = None
    for i in range(n):
        for j in range(n):
            ax = axs[i, j]
            if j > i:
                ax.set_visible(False)
                continue
            ax.set_xlim(lo[j], hi[j])
            if i == j:  # 1-D marginals
                xg = np.linspace(lo[j], hi[j], 400)
                gauss = lambda m, s: np.exp(-0.5 * ((xg - m) / s) ** 2) / (s * np.sqrt(2 * np.pi))
                y = gauss(mu[j], sd[j])
                ax.fill_between(xg, 0.0, y, facecolor=fills[2], edgecolor="none", zorder=1)
                yp, y0 = gauss(pub[j], spub[j]), gauss(x0[j], s0[j])
                ax.plot(xg, y, color=C_FIT, lw=0.9, zorder=3)
                ax.plot(xg, yp, color=C_PUB, lw=0.9, ls=":", zorder=4)
                ax.plot(xg, y0, color=C_PRE, lw=0.8, ls="--", zorder=2)
                ax.set_ylim(0.0, 1.06 * max(y.max(), yp.max(), y0.max()))
                ax.set_yticks([])
                ax.spines["left"].set_visible(False)
            else:  # 2-D: x = parameter j, y = parameter i
                m2, C2 = mu[[j, i]], C[np.ix_([j, i], [j, i])]
                for k, fc in zip((3, 2, 1), fills):
                    ex, ey = _ellipse(m2, C2, k)
                    ax.fill(ex, ey, facecolor=fc, edgecolor=C_FIT, lw=0.3, zorder=2)
                ex, ey = _ellipse(x0[[j, i]], np.diag(s0[[j, i]] ** 2), 1.0)
                ax.plot(ex, ey, color=C_PRE, lw=0.8, ls="--", zorder=3)
                h_pre = ax.plot(x0[j], x0[i], ls="none", marker="D", ms=3.0, zorder=4,
                                **FIG.marker(C_PRE))[0]
                h_pub = ax.errorbar(pub[j], pub[i], xerr=spub[j], yerr=spub[i], fmt="s",
                                    ms=3.2, color=C_PUB, mfc=C_PUB, mec="w", mew=0.4,
                                    elinewidth=0.8, capsize=0, zorder=6)
                ax.set_ylim(lo[i], hi[i])
                ax.grid(True)
                ax.set_axisbelow(True)
            ax.xaxis.set_major_locator(MaxNLocator(nbins=3))
            if i != j:
                ax.yaxis.set_major_locator(MaxNLocator(nbins=3))
            ax.tick_params(labelsize=FIG.FS_SMALL)
            if i == n - 1:
                ax.set_xlabel(PARAM_TEX[idx[j]] + "  [-]", labelpad=1)
            else:
                ax.tick_params(labelbottom=False)
            if j == 0 and i > 0:
                ax.set_ylabel(PARAM_TEX[idx[i]] + "  [-]", labelpad=1)
            elif i != j:
                ax.tick_params(labelleft=False)
    fit_key = FIG.hpd_handle(C_FIT) + (Line2D([], [], color=C_FIT, lw=0.9),)
    pre_key = (Line2D([], [], color=C_PRE, lw=0.8, ls="--"), h_pre)
    tuple_legend(fig, [fit_key, h_pub, pre_key],
                 [r"This Fit 1$\sigma$, 2$\sigma$, 3$\sigma$", r"Published $\pm$ 1$\sigma$",
                  r"A Priori $\pm$ 1$\sigma$"], handlelength=3.6)
    return savefig(fig, path)


def correlation(sol, path):
    """Posterior correlation matrix of the 14 free parameters."""
    P = sol["P"]
    d = np.sqrt(np.diag(P))
    M = P / np.outer(d, d)
    names = [PARAM_TEX[i] for i in D.FREE_IDX]
    n = len(names)
    fig, ax = plt.subplots(figsize=(0.62 * TW, 3.45))
    im = ax.imshow(M, cmap=FIG.CMAP_DIV, vmin=-1, vmax=1)
    for a in range(n):
        for b in range(n):
            if a != b:
                ax.text(b, a, f"{M[a, b]:+.2f}".replace("0.", "."), ha="center", va="center",
                        fontsize=FIG.FS_SMALL - 1.5,
                        color="w" if abs(M[a, b]) > 0.55 else "0.15")
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(names, fontsize=FIG.FS_SMALL, rotation=45, ha="right",
                       rotation_mode="anchor")
    ax.set_yticklabels(names, fontsize=FIG.FS_SMALL)
    ax.tick_params(length=0, pad=1.5)
    ax.set_xticks(np.arange(n + 1) - 0.5, minor=True)
    ax.set_yticks(np.arange(n + 1) - 0.5, minor=True)
    ax.grid(which="minor", color="w", lw=0.6)
    ax.tick_params(which="minor", length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.03, aspect=30)
    cb.set_label("Posterior Correlation  [-]", fontsize=FIG.FS_NOTE)
    cb.ax.tick_params(labelsize=FIG.FS_SMALL)
    cb.outline.set_linewidth(0.4)
    return savefig(fig, path)


# ===========================================================================
#  Observed vs computed through each apparition
# ===========================================================================
def tracks_figure(sol, kind, path):
    """Observed (Table 3, +/- 1 sigma) and computed pre-fit / post-fit Euler
    angles or spin vector through each apparition: rows = components,
    columns = apparitions."""
    jd = sol["obs_jd"]
    groups = D.apparitions(jd)
    ox, tx, tg = dnum(jd), dnum(sol["trk_jd"]), sol["trk_group"]
    if kind == "euler":
        pre, post = sol["trk_eul_pre"], sol["trk_eul_post"]
        e = sol["obs_eul"]
        obs = np.c_[np.mod(e[:, 0], 360.0), e[:, 1], np.mod(e[:, 2], 360.0)]
        err = np.repeat(sol["obs_sig"][:, None], 3, axis=1)
        flag = np.zeros(len(jd), bool)
        wrap = (True, False, True)
        ylab = [r"$\alpha$  [deg]", r"$\beta$  [deg]", r"$\gamma$  [deg]"]
        ylims = [(0.0, 360.0), (0.0, 180.0), (0.0, 360.0)]
        yticks = [np.arange(0, 361, 90), np.arange(0, 181, 45), np.arange(0, 361, 90)]
        obs_label = r"Radar Euler Angles $\pm$ 1$\sigma$ (Fitted)"
    else:
        pre, post = sol["trk_w_pre"], sol["trk_w_post"]
        obs, err, flag = sol["obs_w"], sol["omega_sigma_deg"], sol["omega_rejected"]
        wrap = (False, False, False)
        ylab = [r"$\omega_1$  [deg/day]", r"$\omega_2$  [deg/day]", r"$\omega_3$  [deg/day]"]
        ylims, yticks = [], [None] * 3
        for r in range(3):
            v = np.r_[pre[:, r], post[:, r], obs[~flag, r] + err[~flag, r],
                      obs[~flag, r] - err[~flag, r]]
            pad = 0.06 * (v.max() - v.min())
            ylims.append((v.min() - pad, v.max() + pad))
        obs_label = r"Radar Spin Vector $\pm$ 1$\sigma$ (Not Fitted)"

    spans = [tx[tg == k].max() - tx[tg == k].min() for k in range(len(groups))]
    ratios = np.sqrt(np.maximum(spans, 3.0))
    widths = (TW - 0.6) * ratios / ratios.sum()  # approximate panel widths [in]
    fig, axs = plt.subplots(3, len(groups), figsize=(TW, 0.45 + 1.45 * 3), sharey="row",
                            layout="constrained", gridspec_kw=dict(width_ratios=ratios))
    tight_grid(fig)
    stations = sol["obs_station"]
    for c, (year, a, b) in enumerate(groups):
        m = tg == c
        sel = np.arange(a, b + 1)
        ok = sel[~flag[sel]]
        for r in range(3):
            ax = axs[r, c]
            for case, col, ls, lw, z in (("pre", C_PRE, "--", 0.8, 3), ("post", C_FIT, "-", 0.9, 4)):
                y = (pre if case == "pre" else post)[m, r]
                xx, yy = break_wraps(tx[m], y) if wrap[r] else (tx[m], y)
                ax.plot(xx, yy, color=col, ls=ls, lw=lw, zorder=z)
            ax.errorbar(ox[ok], obs[ok, r], yerr=err[ok, r], fmt="o", ms=3.4, color=C_OBS,
                        mfc=C_OBS, mec="w", mew=0.4, elinewidth=0.7, capsize=0, zorder=6)
            bad = sel[flag[sel]]
            if len(bad):  # off scale: a cross on the frame edge
                yb = np.where(obs[bad, r] > ylims[r][1], ylims[r][1], ylims[r][0])
                ax.plot(ox[bad], yb, clip_on=False, zorder=9, **FLAG)
            ax.set_xlim(tx[m].min(), tx[m].max())
            ax.set_ylim(*ylims[r])
            if yticks[r] is not None:
                ax.set_yticks(yticks[r])
            else:
                ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
            date_ticks(ax, spans[c], widths[c])
            ax.grid(True, axis="y")
            ax.set_axisbelow(True)
            if c == 0:
                ax.set_ylabel(ylab[r])
            if r == 0:
                ax.set_title(f"{year} ({stations[a]})", fontsize=FIG.FS_TEXT, loc="left")
            if r < 2:
                ax.tick_params(labelbottom=False)
    fig.supxlabel("Observation Date  [UTC]", fontsize=FIG.FS_LABEL)
    h = [Line2D([], [], ls="none", marker="o", ms=3.4, **FIG.marker(C_OBS)),
         Line2D([], [], color=C_FIT, lw=0.9), Line2D([], [], color=C_PRE, lw=0.8, ls="--")]
    l = [obs_label, f"Post-Fit ({L_FIT})", "Pre-Fit (A Priori)"]
    if flag.any():
        h.append(Line2D([], [], **FLAG))
        l.append("Rejected Spin Vector (Off Scale)")
    tuple_legend(fig, h, l)
    return savefig(fig, path)


def residual_histograms(sol, path):
    """Distribution of the normalized residuals, pre-fit and post-fit, against
    the standard normal expected for correctly weighted residuals."""
    flag = sol["omega_rejected"]
    sets = [("Euler Angles (Fitted)", sol["prefit_norm"], sol["resid_norm"], ~np.zeros_like(flag)),
            ("Spin Vector (Not Fitted)", sol["omega_prefit_norm"], sol["omega_resid_norm"], ~flag)]
    fig, axs = plt.subplots(1, 2, figsize=(TW, 2.5), layout="constrained")
    tight_grid(fig)
    for ax, (title, pre, post, ok) in zip(axs, sets):
        a, b = pre[ok].ravel(), post[ok].ravel()
        B = max(4.0, float(np.ceil(np.max(np.abs(np.r_[a, b])))))
        bins = np.arange(-B, B + 1e-9, 0.5)
        h1 = FIG.hist_step(ax, a, bins, C_PRE, zorder=2)
        h2 = FIG.hist_step(ax, b, bins, C_FIT, zorder=3)
        x = np.linspace(-B, B, 400)
        (g,) = ax.plot(x, len(a) * 0.5 * np.exp(-0.5 * x**2) / np.sqrt(2 * np.pi), color="0.35",
                       lw=0.8, zorder=5)
        rms = lambda v: np.sqrt(np.mean(v**2))
        FIG.legend_above(ax, [h1, h2, g],
                         [rf"Pre-Fit (A Priori): RMS ${rms(a):.2f}$",
                          rf"Post-Fit ({L_FIT}): RMS ${rms(b):.2f}$",
                          r"Expected $\mathcal{N}(0, 1)$"],
                         ncol=1, fontsize=FIG.FS_NOTE, title=title, title_fontsize=FIG.FS_NOTE)
        ax.set_xlim(-B, B)
        ax.set_xlabel(r"Normalized Residual  [$\sigma$]")
        ax.grid(True, axis="y")
        ax.set_axisbelow(True)
    axs[0].set_ylabel("Residuals per Bin  [-]")
    return savefig(fig, path)


# ===========================================================================
#  Dynamics context: geometry, torques, spin state
# ===========================================================================
def _arc_and_zooms(n_zoom, height=3.7):
    fig = plt.figure(figsize=(TW, height), layout="constrained")
    axd = fig.subplot_mosaic([["arc"] * n_zoom, [f"z{k}" for k in range(n_zoom)]],
                             height_ratios=[1.25, 1.0])
    tight_grid(fig)
    return fig, axd["arc"], [axd[f"z{k}"] for k in range(n_zoom)]


def _year_axis(ax):
    ax.xaxis.set_major_locator(mdates.YearLocator(2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))


def _month_axis(ax):
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    ax.tick_params(axis="x", labelsize=FIG.FS_SMALL)


def geometry(sol, path):
    """Toutatis' distance from the Sun and the Earth over the arc (top) and
    through each Earth flyby (bottom), with the radar observation epochs."""
    sx, sd = dnum(sol["geo_sun_jd"]), sol["geo_sun_au"]
    ejd, ed = sol["geo_earth_jd"], sol["geo_earth_au"]
    wins = earth_windows(ejd)
    ojd, st = sol["obs_jd"], sol["obs_station"]
    od = np.interp(ojd, ejd, ed)  # observations are all inside the windows
    fig, ax, zs = _arc_and_zooms(len(wins))
    ax.plot(sx, sd, color=BODY_COLOR["Sun"], lw=0.9, zorder=3)
    for w in wins:
        ax.plot(dnum(ejd[w]), ed[w], color=BODY_COLOR["Earth"], lw=0.9, zorder=3)
    for name, mk in STATION_MARK.items():
        s_ = st == name
        ax.plot(dnum(ojd[s_]), od[s_], ls="none", zorder=5, **dict(mk, ms=0.75 * mk["ms"]))
    ax.set_yscale("log")
    ax.set_xlim(sx[0], sx[-1])
    _year_axis(ax)
    ax.set_ylabel("Distance from Toutatis  [AU]")
    ax.grid(True, axis="y", which="major")
    ax.set_axisbelow(True)
    for k, (zax, w) in enumerate(zip(zs, wins)):
        x, y = dnum(ejd[w]), ed[w]
        zax.plot(x, y, color=BODY_COLOR["Earth"], lw=0.9, zorder=3)
        inside = (ojd >= ejd[w][0]) & (ojd <= ejd[w][-1])
        for name, mk in STATION_MARK.items():
            s_ = inside & (st == name)
            zax.plot(dnum(ojd[s_]), od[s_], ls="none", zorder=5, **mk)
        kmin = int(np.argmin(y))
        zax.text(0.5, 0.95, f"Closest {y[kmin]:.3f} AU\n{D.jd_to_datetime(ejd[w][kmin]):%b %d}",
                 transform=zax.transAxes, ha="center", va="top", fontsize=FIG.FS_SMALL,
                 bbox=FIG.BOX, zorder=10)
        zax.set_xlim(x[0], x[-1])
        zax.set_ylim(0.0, 1.05 * y.max())
        _month_axis(zax)
        zax.yaxis.set_major_locator(MaxNLocator(nbins=4))
        zax.tick_params(axis="y", labelsize=FIG.FS_SMALL)
        zax.set_title(f"{D.jd_to_datetime(ejd[w][0]).year} Flyby", fontsize=FIG.FS_TEXT, loc="left")
        zax.grid(True, axis="y")
        zax.set_axisbelow(True)
    zs[0].set_ylabel("Earth Distance  [AU]")
    h = [Line2D([], [], color=BODY_COLOR["Sun"], lw=0.9),
         Line2D([], [], color=BODY_COLOR["Earth"], lw=0.9)]
    h += [Line2D([], [], ls="none", **mk) for mk in STATION_MARK.values()]
    tuple_legend(fig, h, ["Sun", "Earth"] + [f"{n} Radar Epoch" for n in STATION_MARK])
    return savefig(fig, path)


TORQUE_SERIES = [("Sun", 1), ("Sun", 2), ("Earth", 1), ("Earth", 2)]
ARC_BLOCK_DAYS = 10
DEGREE_NAME = {1: "1st Degree (COM-COF)", 2: "2nd Degree (Inertia)"}


def torques(sol, path):
    """Tidal torque per Izz along the post-fit trajectory, by perturber and
    degree: 10-day maxima over the arc (top), 6-h maxima through each Earth
    flyby (bottom)."""
    x, L = dnum(sol["torque_day_jd"]), sol["torque_day_max"]
    nb = len(x) // ARC_BLOCK_DAYS * ARC_BLOCK_DAYS  # 10-day envelope: the spin
    x = x[:nb].reshape(-1, ARC_BLOCK_DAYS).mean(axis=1)  # modulation is ~5-7 days
    L = np.fmax.reduce(L[:nb].reshape(-1, ARC_BLOCK_DAYS, L.shape[1]), axis=1)  # NaN-safe
    zx, zL, zw = dnum(sol["torque_zoom_jd"]), sol["torque_zoom_max"], sol["torque_zoom_window"]
    nz = int(zw.max()) + 1
    fig, ax, zs = _arc_and_zooms(nz, height=3.9)
    for c, (body, deg) in enumerate(TORQUE_SERIES):
        ax.plot(x, L[:, c], color=BODY_COLOR[body], ls=DEGREE_LS[deg], lw=0.8, zorder=3 + c,
                label=f"{body}, {DEGREE_NAME[deg]}")
    ax.set_yscale("log")
    ax.set_xlim(x[0], x[-1])
    _year_axis(ax)
    ax.set_ylabel(f"{ARC_BLOCK_DAYS}-Day Max. $|L|/I_{{zz}}$\n[rad/day$^2$]")
    ax.grid(True, axis="y")
    ax.set_axisbelow(True)
    ylo = np.nanmin(np.where(zL > 0, zL, np.nan))
    yhi = np.nanmax(zL)
    for k, zax in enumerate(zs):
        m = zw == k
        for c, (body, deg) in enumerate(TORQUE_SERIES):
            zax.plot(zx[m], zL[m, c], color=BODY_COLOR[body], ls=DEGREE_LS[deg], lw=0.7,
                     zorder=3 + c)
        zax.set_yscale("log")
        zax.set_ylim(0.7 * ylo, 1.5 * yhi)
        zax.set_xlim(zx[m][0], zx[m][-1])
        _month_axis(zax)
        zax.tick_params(axis="y", labelsize=FIG.FS_SMALL)
        if k:
            zax.tick_params(labelleft=False)
        zax.set_title(f"{D.jd_to_datetime(sol['torque_zoom_jd'][m][0]).year} Flyby",
                      fontsize=FIG.FS_TEXT, loc="left")
        zax.grid(True, axis="y")
        zax.set_axisbelow(True)
    zs[0].set_ylabel("6-h Max. $|L|/I_{zz}$\n[rad/day$^2$]")
    h, l = ax.get_legend_handles_labels()
    tuple_legend(fig, h, l, ncol=2)
    return savefig(fig, path)


def spin_state(sol, path):
    """Drift of the inertial angular momentum (direction and magnitude) and of
    the rotational energy under the tidal torques, pre-fit and post-fit."""
    x = dnum(sol["spin_jd"])
    ejd, ed = sol["geo_earth_jd"], sol["geo_earth_au"]
    close = [dnum(ejd[w][np.argmin(ed[w])]) for w in earth_windows(ejd)]
    rows = [("angle", r"$\mathbf{H}$ Direction Change  [deg]", 1.0),
            ("dH", r"$\Delta|\mathbf{H}| / |\mathbf{H}_0|$  [ppm]", 1e6),
            ("dE", r"$\Delta T / T_0$  [ppm]", 1e6)]
    fig, axs = plt.subplots(3, 1, figsize=(TW, 0.45 + 1.25 * 3), sharex=True, layout="constrained")
    tight_grid(fig)
    for ax, (key, ylab, scale) in zip(axs, rows):
        for xc in close:
            ax.axvline(xc, color="0.55", lw=0.6, ls=":", zorder=1)
        ax.plot(x, scale * sol[f"spin_{key}_pre"], color=C_PRE, lw=0.8, ls="--", zorder=3)
        ax.plot(x, scale * sol[f"spin_{key}_post"], color=C_FIT, lw=0.9, zorder=4)
        if key != "angle":
            ax.axhline(0.0, color="0.35", lw=0.6, zorder=2)
        ax.set_ylabel(ylab)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.grid(True, axis="y")
        ax.set_axisbelow(True)
    axs[-1].set_xlim(x[0], x[-1])
    _year_axis(axs[-1])
    axs[-1].set_xlabel("Date  [UTC]")
    fig.align_ylabels(axs)
    tuple_legend(fig, [Line2D([], [], color=C_FIT, lw=0.9),
                       Line2D([], [], color=C_PRE, lw=0.8, ls="--"),
                       Line2D([], [], color="0.55", lw=0.6, ls=":")],
                 [f"Post-Fit ({L_FIT})", "Pre-Fit (A Priori)", "Earth Closest Approach"])
    return savefig(fig, path)


# ===========================================================================
def make_figures(sol, out=OUT):
    """Every figure, from the arrays run_pipeline saves in solution.npz.
    Returns the paths written."""
    jd = sol["obs_jd"]
    p = lambda name: os.path.join(out, name)
    bad = sol["omega_rejected"]
    day = ", ".join(f"{D.jd_to_datetime(j):%Y-%m-%d}" for j in jd[bad])
    written = [
        residual_figure(jd, sol["prefit_norm"], sol["resid_norm"],
                        [r"$\alpha$", r"$\beta$", r"$\gamma$"],
                        r"Euler-Angle Residual $\rho_i$  [$\sigma$]",
                        p("figure7_euler_residuals.pdf")),
        residual_figure(jd, sol["omega_prefit_norm"], sol["omega_resid_norm"],
                        [r"$\omega_1$", r"$\omega_2$", r"$\omega_3$"],
                        r"Angular-Velocity Residual $y_i$  [$\sigma$]",
                        p("figure8_omega_residuals.pdf"),
                        flag=bad, flag_label=f"Rejected Spin Vector ({day}, Off Scale)",
                        titles=("Pre-Fit: A Priori State",
                                "Post-Fit: Estimated State (Not Fitted)")),
        state_vs_published(sol, p("figure_state_vs_published.pdf")),
        sigma_comparison(sol, p("figure_sigma_comparison.pdf")),
        inertia_corner(sol, p("figure_inertia_corner.pdf")),
        correlation(sol, p("figure_correlation.pdf")),
        tracks_figure(sol, "euler", p("figure_euler_tracks.pdf")),
        tracks_figure(sol, "omega", p("figure_omega_tracks.pdf")),
        residual_histograms(sol, p("figure_residual_histograms.pdf")),
        geometry(sol, p("figure_geometry.pdf")),
        torques(sol, p("figure_torques.pdf")),
        spin_state(sol, p("figure_spin_state.pdf")),
    ]
    return written


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(OUT, "solution.npz")
    out = os.path.dirname(os.path.abspath(path))
    for f in make_figures(dict(np.load(path)), out=out):
        print(f"wrote {f}")
