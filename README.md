# 4179-Toutatis-Rotation-Estimation

Open-source reproduction of Takahashi, Busch & Scheeres (2013), *AJ* **146**:95,
estimating the spin state, moments of inertia, and COM–COF offset of the
tumbling asteroid 4179 Toutatis from its 1992–2008 radar-derived orientation
history, using rigid-body rotational dynamics with Earth and Sun tidal torques.

The pipeline runs a batch least-squares fit of the 3-1-3 Euler-angle
observations, compares the converged 15-state to the published Table 2, and
validates the result against the (unfit) angular-velocity data.

## Requirements

Python 3.9+ and the packages in [requirements.txt](requirements.txt):

```bash
pip install -r requirements.txt
```

`astroquery` is only needed for the one-time ephemeris download.

## Usage

```bash
# 1. Download the JPL Horizons ephemerides into data/ (one-time, needs internet)
python download_ephem.py

# 2. Run the full estimation pipeline
python run_pipeline.py
```

`run_pipeline.py` prints the Table 2 comparison and the angular-velocity
validation, and writes its figures and solution to `out/` (about 2 min for
one iteration on a laptop, including the dense trajectories behind the figures).

To restyle the figures without refitting, redraw them from the saved solution:

```bash
python plots.py
```

### Optional

```bash
# Show how also fitting omega over-shrinks the formal covariance (not the paper's approach)
python compare_fit_omega.py
```

## Repository layout

| File | Purpose |
| --- | --- |
| `download_ephem.py` | Fetch Toutatis ephemerides (Sun 1-day, Earth 30-min per flyby) from JPL Horizons into `data/`. |
| `dynamics.py` | Rigid-body rotational dynamics, ephemeris interpolation, and tidal-torque model. |
| `data_paper.py` | Published a-priori state, observations, and constants from Takahashi et al. (2013). |
| `filter.py` | State + STM propagation and the batch least-squares filter. |
| `run_pipeline.py` | Main entry point: fit, Table 2 comparison, validation, and figures. |
| `products.py` | Dense pre-/post-fit trajectories, torque history, geometry and spin-state drift for the figures. |
| `plots.py` | All figures; `python plots.py` redraws them from `out/solution.npz` (seconds, no refit). |
| `figstyle.py` | Shared journal figure style (same as the MCMC and Cylindrical-Harmonics repositories). |
| `compare_fit_omega.py` | Demonstration of double-counting the spin vector in the fit. |

## Outputs

Written to `out/` by `run_pipeline.py`:

Residuals (the paper's Figures 7 and 8, and their distributions):

- `figure7_euler_residuals.pdf` — pre-fit (top) and post-fit (bottom) normalized Euler-angle residuals.
- `figure8_omega_residuals.pdf` — normalized angular-velocity residuals (validation only).
- `figure_residual_histograms.pdf` — pre-/post-fit residual histograms against N(0, 1), with RMS.

Estimate against the published solution (Table 2):

- `figure_state_vs_published.pdf` — every parameter, this fit and the a priori, in published 1σ units.
- `figure_sigma_comparison.pdf` — formal 1σ of this fit (angles only, and angles + spin vector) and of the paper, relative to the a priori 1σ.
- `figure_inertia_corner.pdf` — inertia-ratio corner plot: this fit's 1-2-3σ regions vs published and a priori ±1σ.
- `figure_correlation.pdf` — posterior correlation matrix of the 14 estimated parameters.

Pre-fit and post-fit trajectories:

- `figure_euler_tracks.pdf` — radar Euler angles with the a priori and post-fit attitude through each apparition.
- `figure_omega_tracks.pdf` — the same for the spin vector (not fitted, so an independent check).
- `figure_spin_state.pdf` — drift of the angular-momentum direction and magnitude and of the rotational energy over 1992–2008.

Dynamical environment:

- `figure_geometry.pdf` — distance from the Sun and the Earth, with the radar epochs, over the arc and per flyby.
- `figure_torques.pdf` — tidal torque by perturber (Sun, Earth) and degree (COM-COF offset, inertia) over the arc and per flyby.

- `solution.npz` — estimated state, covariance, residuals, and every figure input.
- `run.log` — the printed Table 2 comparison and validation.

Full-width figures are drawn at the `new-aiaa` text width (6.5 in): include
them with `\includegraphics[width=\textwidth]{...}`. The three square ones
(state vs published, inertia corner, correlation) are narrower; include them
at their natural size (`\includegraphics{...}`).

## Data notes

- The 2008-Nov-22 spin vector in Table 3 repeats that row's Euler angles (a
  transcription error). A robust z-score test (`data_paper.omega_outliers`)
  flags it; the row's Euler angles stay in the fit, and its spin vector is left
  out of the validation and of any spin-vector fit.
- Horizons tabulates the ephemerides in TDB; they are converted to UTC, the
  time scale of the radar epochs (`dynamics.tdb_to_utc_jd`).

The `data/` and `out/` directories are git-ignored; regenerate them with the
two commands above.

## License

See [LICENSE](LICENSE).
