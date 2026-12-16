"""Generate all report figures (PDF) into figures/. Run from repo root after
analyze_runs.py and offline_prediction.py."""
import json, os, sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, "src")
from workspace import WORLD_POINTS, signed_distance

plt.rcParams.update({"font.size": 7, "axes.labelsize": 7, "axes.titlesize": 7.5,
                     "legend.fontsize": 6.5, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
                     "axes.grid": True, "grid.alpha": .3, "lines.linewidth": 1.0,
                     "figure.dpi": 150, "savefig.bbox": "tight", "pdf.fonttype": 42})
COL = {"A": "#7f7f7f", "B": "#ff7f0e", "C": "#1f77b4"}
LAB = {"A": "A: raw target, MovL", "B": "B: KF + lead, MovL", "C": "C: adaptive KF, ServoP"}
FILES = {"A": "data/runA_raw_movl.xlsx", "B": "data/runB_kalman_lead_movl.xlsx",
         "C": "data/runC_adaptive_kalman_servop.xlsx"}
os.makedirs("figures", exist_ok=True)
D = {}
for k, f in FILES.items():
    d = pd.read_excel(f); d["t"] = d.T_Mono_s - d.T_Mono_s.iloc[0]
    d["lag"] = np.hypot(d.Ball_Raw_X - d.Robot_Actual_X, d.Ball_Raw_Y - d.Robot_Actual_Y)
    D[k] = d
off = json.load(open("results/offline_prediction.json"))


def inset_polygon(P, m):
    """Shrink a convex polygon (CCW or CW) inward by m mm."""
    P = np.asarray(P, float); n = len(P)
    area = 0.5 * np.sum(P[:, 0] * np.roll(P[:, 1], -1) - np.roll(P[:, 0], -1) * P[:, 1])
    sgn = 1 if area > 0 else -1
    lines = []
    for i in range(n):
        a, b = P[i], P[(i + 1) % n]; e = (b - a) / np.linalg.norm(b - a)
        nrm = sgn * np.array([-e[1], e[0]])      # inward normal
        lines.append((a + nrm * m, e))
    out = []
    for i in range(n):
        p1, e1 = lines[i - 1]; p2, e2 = lines[i]
        A = np.array([e1, -e2]).T
        s = np.linalg.solve(A, p2 - p1)
        out.append(p1 + e1 * s[0])
    return np.array(out)


# --- Fig: lag vs time -------------------------------------------------------
fig, ax = plt.subplots(figsize=(3.5, 2.1))
for k in "ABC":
    ax.plot(D[k].t, D[k].lag, color=COL[k], label=LAB[k])
ax.set_xlabel("Time since first detection (s)"); ax.set_ylabel("Ball-to-TCP XY distance (mm)")
ax.legend(); fig.savefig("figures/fig_lag.pdf"); plt.close(fig)

# --- Fig: top view paths -----------------------------------------------------
fig, axs = plt.subplots(1, 3, figsize=(7.1, 2.6), sharey=True)
poly = np.vstack([WORLD_POINTS, WORLD_POINTS[:1]]); ins = inset_polygon(WORLD_POINTS, 10); ins = np.vstack([ins, ins[:1]])
for ax, k in zip(axs, "ABC"):
    d = D[k]
    ax.fill(poly[:, 0], poly[:, 1], color="#e6e6e6", zorder=0); ax.plot(poly[:, 0], poly[:, 1], "k", lw=.8)
    ax.plot(ins[:, 0], ins[:, 1], "r--", lw=.7)
    ax.plot(d.Ball_Raw_X, d.Ball_Raw_Y, color="#1f77b4", label="Ball")
    ax.plot(d.Robot_Actual_X, d.Robot_Actual_Y, "--", color="#ff7f0e", label="TCP")
    ax.plot(284.57, 0, "ks", ms=3); ax.set_title(LAB[k]); ax.set_xlabel("X (mm)"); ax.set_aspect("equal")
axs[0].set_ylabel("Y (mm)"); axs[0].legend(loc="lower left")
fig.savefig("figures/fig_paths.pdf"); plt.close(fig)

# --- Fig: NIS ---------------------------------------------------------------
fig, ax = plt.subplots(figsize=(3.5, 2.1))
for k in "BC":
    d = D[k].iloc[1:]; ax.semilogy(d.t, d.Innovation_D2.clip(lower=1e-3), ".", ms=2.5, color=COL[k], label=f"Run {k}")
ax.axhline(2, color="g", lw=.8); ax.axhline(5.99, color="k", ls="--", lw=.8); ax.axhline(12, color="r", ls="--", lw=.8)
ax.text(12.9, 2.1, "expected mean 2", color="g", ha="right", va="bottom", fontsize=6)
ax.text(12.9, 6.2, r"95% ($\chi^2_2$=5.99)", ha="right", va="bottom", fontsize=6)
ax.text(12.9, 12.5, "gate (12 in C, 16 in B)", color="r", ha="right", va="bottom", fontsize=6)
ax.set_xlabel("Time since first detection (s)"); ax.set_ylabel("Innovation NIS"); ax.set_ylim(1e-3, 40)
ax.legend(loc="lower left"); fig.savefig("figures/fig_nis.pdf"); plt.close(fig)

# --- Fig: overshoot ---------------------------------------------------------
d = D["C"]; m = (d.t >= 2.2) & (d.t <= 3.8)
fig, (a1, a2) = plt.subplots(2, 1, figsize=(3.5, 2.6), sharex=True, gridspec_kw={"height_ratios": [2.2, 1]})
a1.plot(d.t[m], d.Ball_Raw_Y[m], color=COL["C"], label="Ball Y"); a1.plot(d.t[m], d.Robot_Actual_Y[m], "--", color=COL["B"], label="TCP Y")
# polygon edge / margin at the TCP's X (distance along Y)
x_at = float(d.Robot_Actual_X[m].iloc[len(d[m]) // 2])
ys = np.linspace(150, 260, 2000); sd = np.array([signed_distance(x_at, y) for y in ys])
y_edge = ys[np.argmin(np.abs(sd))]; y_marg = ys[np.argmin(np.abs(sd - 10))]
a1.axhline(y_edge, color="r", ls=":", lw=.8); a1.axhline(y_marg, color="k", ls=":", lw=.8)
a1.text(2.22, y_edge + 1.5, f"polygon edge (≈{y_edge:.0f} mm)", color="r", fontsize=6)
a1.text(2.22, y_marg - 7, f"10 mm margin (≈{y_marg:.0f} mm)", fontsize=6)
blocked = d[m & (d.Robot_Actual_Y > y_marg - 0)]
sd_tcp = np.array([signed_distance(x, y) for x, y in zip(d.Robot_Actual_X, d.Robot_Actual_Y)])
viol = (sd_tcp < 10) & m
if viol.any(): a1.axvspan(d.t[viol].min(), d.t[viol].max(), color="r", alpha=.12); a2.axvspan(d.t[viol].min(), d.t[viol].max(), color="r", alpha=.12)
a1.set_ylim(138, 252); a1.set_ylabel("Y (mm)"); a1.legend(loc="lower right")
a2.step(d.t[m], d.Cmd_ID[m], where="post", color="k"); a2.set_ylabel("Cmd ID"); a2.set_xlabel("Time since first detection (s)")
fig.savefig("figures/fig_overshoot.pdf"); plt.close(fig)

# --- Fig: offline prediction -------------------------------------------------
H = [0.05, 0.10, 0.20, 0.30]; fig, ax = plt.subplots(figsize=(3.5, 2.1))
for p, c, lab in (("hold", "#7f7f7f", "Latest raw detection"), ("rawlead", "#ff7f0e", "Raw + finite-diff velocity"), ("kf", "#1f77b4", "Kalman estimate")):
    med = [off["predictor_comparison"][str(h)][p]["median_mm"] for h in H]
    lo = [off["predictor_comparison"][str(h)][p]["ci95_median"][0] for h in H]
    hi = [off["predictor_comparison"][str(h)][p]["ci95_median"][1] for h in H]
    ax.errorbar(np.array(H) * 1000, med, yerr=[np.array(med) - lo, np.array(hi) - med], marker="o", ms=3, capsize=2, color=c, label=lab)
ax.set_xlabel("Prediction horizon (ms)"); ax.set_ylabel("Median position error (mm)"); ax.legend()
fig.savefig("figures/fig_prediction.pdf"); plt.close(fig)

# --- Fig: sigma_a trade-off ---------------------------------------------------
grid = [50, 100, 180, 250, 400, 600, 1000, 1500, 2500]
cv = off["sigma_a_cv"]
mean_err = [np.mean([cv[h]["train_mean_err_by_sigma_a"][str(g)] for h in cv]) for g in grid]
nis = [off["nis_vs_sigma_a"][str(g)]["mean_nis_moving"] for g in grid]
fig, ax = plt.subplots(figsize=(3.5, 2.1)); ax.semilogx(grid, mean_err, "o-", ms=3, color="#1f77b4")
ax.set_xlabel(r"Process noise $\sigma_a$ (mm/s$^2$)"); ax.set_ylabel("Mean 0.2 s prediction error (mm)", color="#1f77b4")
ax2 = ax.twinx(); ax2.semilogx(grid, nis, "s--", ms=3, color="#d62728"); ax2.axhline(2, color="#d62728", ls=":", lw=.8)
ax2.set_ylabel("Mean NIS, moving frames", color="#d62728"); ax2.grid(False)
for g, lab in ((180, "C"), (250, "B")): ax.axvline(g, color="k", lw=.6, alpha=.5); ax.text(g, ax.get_ylim()[1] * .98, lab, ha="center", va="top", fontsize=6)
fig.savefig("figures/fig_sigma_a.pdf"); plt.close(fig)

# --- Fig: feedback age -------------------------------------------------------
fig, ax = plt.subplots(figsize=(3.5, 1.8))
for k in "ABC": ax.hist(D[k].Feed_Age_ms.clip(lower=-10), bins=np.arange(-10, 9, 1), histtype="step", color=COL[k], label=f"Run {k}")
ax.axvline(0, color="k", lw=.5); ax.set_xlabel("Robot feedback age at frame (ms; values below −10 clipped)"); ax.set_ylabel("Frames"); ax.legend()
fig.savefig("figures/fig_feedback_age.pdf"); plt.close(fig)
print("figures written:", sorted(os.listdir("figures")))
