"""Vigilance experiments on the default dataset (generate_blobs(seed=1)); writes PNGs next to this file.

Run from the repo root with an environment that has matplotlib:  python docs/figures/make_figures.py
"""
import sys
from math import comb
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from art.algorithms.dual_vigilance_fuzzy_art import DualVigilanceFuzzyART  # noqa: E402
from art.algorithms.fuzzy_art import FuzzyART  # noqa: E402
from art.algorithms.gaussian_art import GaussianART  # noqa: E402
from art.algorithms.hypersphere_art import HypersphereART  # noqa: E402
from art.execution import ExecutionEngine  # noqa: E402

OUT = Path(__file__).resolve().parent
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
N_ORDERS = 20

plt.rcParams.update({
    "font.size": 11, "axes.edgecolor": INK2, "axes.labelcolor": INK2, "xtick.color": INK2,
    "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.titlecolor": INK, "axes.titlesize": 12,
    "legend.frameon": False, "legend.labelcolor": INK2, "figure.facecolor": "white",
})


def blobs(seed=1, n=3, per=20, spread=0.05):
    """Same generator as gui.models.Dataset.generate_blobs, but keeping the true blob labels."""
    rng = np.random.default_rng(seed)
    centers = rng.uniform(0.15, 0.85, size=(n, 2))
    pts = np.clip(np.vstack([rng.normal(c, spread, size=(per, 2)) for c in centers]), 0, 1)
    labels = np.repeat(np.arange(n), per)
    idx = np.arange(len(pts))
    rng.shuffle(idx)
    return pts[idx], labels[idx]


def ari(a, b):
    ua, ub = np.unique(a), np.unique(b)
    table = np.array([[np.sum((a == i) & (b == j)) for j in ub] for i in ua])
    pairs = sum(comb(int(v), 2) for v in table.ravel())
    ra = sum(comb(int(v), 2) for v in table.sum(1))
    rb = sum(comb(int(v), 2) for v in table.sum(0))
    expected = ra * rb / comb(len(a), 2)
    top = (ra + rb) / 2
    return 1.0 if top == expected else (pairs - expected) / (top - expected)


def train(alg, X):
    eng = ExecutionEngine(alg)
    eng.start(X)
    eng.run_to_completion()
    return alg


def labels_of(alg, X, by_cluster=False):
    lab = alg.predict(X)
    if by_cluster:
        cl = {c.id: c.cluster for c in alg.categories}
        lab = np.array([cl[i] for i in lab])
    return lab


X, Y = blobs()
ORDERS = [np.arange(len(X))] + [np.random.default_rng(100 + s).permutation(len(X)) for s in range(N_ORDERS - 1)]


def sweep(make, rhos, by_cluster=False, count=lambda a, lab: len(a.categories)):
    """For each rho: (counts, aris) over all presentation orders."""
    counts, aris = [], []
    for rho in rhos:
        k, r = [], []
        for order in ORDERS:
            alg = train(make(rho), X[order])
            lab = labels_of(alg, X[order], by_cluster)
            k.append(count(alg, lab))
            r.append(ari(lab, Y[order]))
        counts.append(k)
        aris.append(r)
    return np.array(counts), np.array(aris)


def band(ax, x, values, color, label):
    med = np.median(values, axis=1)
    ax.fill_between(x, values.min(axis=1), values.max(axis=1), color=color, alpha=0.15, linewidth=0)
    ax.plot(x, med, color=color, linewidth=2, label=label)
    return med


# ---------------------------------------------------------------- figure 1: rho sweep, Fuzzy vs Hypersphere
rhos = np.round(np.arange(0.30, 0.951, 0.025), 3)
fz_k, fz_a = sweep(lambda r: FuzzyART(dict(rho=r)), rhos)
hs_k, hs_a = sweep(lambda r: HypersphereART(dict(rho=r)), rhos)

fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.2))
band(a1, rhos, fz_k, BLUE, "Fuzzy ART (boxes)")
band(a1, rhos, hs_k, ORANGE, "Hypersphere ART (circles)")
a1.axhline(3, color=INK2, linestyle=(0, (4, 3)), linewidth=1)
a1.text(0.305, 3.4, "3 true clusters", color=INK2, fontsize=9)
a1.set(xlabel="vigilance ρ", ylabel="number of categories", title="Higher ρ → more, smaller categories")
a1.set_yscale("log")
a1.set_yticks([1, 2, 3, 5, 10, 20, 40])
a1.set_yticklabels(["1", "2", "3", "5", "10", "20", "40"])
a1.legend(loc="upper left")
band(a2, rhos, fz_a, BLUE, "Fuzzy ART")
band(a2, rhos, hs_a, ORANGE, "Hypersphere ART")
a2.set(xlabel="vigilance ρ", ylabel="ARI vs. generating clusters", title="Agreement with the true clusters",
       ylim=(-0.05, 1.05))
fig.text(0.5, -0.02, f"Default dataset (3 blobs × 20 points). Line = median, band = min–max over {N_ORDERS} "
         "presentation orders. α = 0.001, β = 1.", ha="center", color=INK2, fontsize=9)
fig.tight_layout()
fig.savefig(OUT / "vigilance_sweep.png", dpi=200, bbox_inches="tight")
plt.close(fig)

# ---------------------------------------------------------------- figure 2: Gaussian ART rho sweep (log scale)
g_rhos = np.logspace(-5, np.log10(0.6), 25)
ga_k, ga_a = sweep(lambda r: GaussianART(dict(rho=float(r), gamma=0.1)), g_rhos)
fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.0))
band(a1, g_rhos, ga_k, AQUA, "Gaussian ART")
a1.axhline(3, color=INK2, linestyle=(0, (4, 3)), linewidth=1)
a1.set(xscale="log", xlabel="vigilance ρ (log scale)", ylabel="number of categories",
       title="Gaussian ART: ρ is a likelihood threshold")
band(a2, g_rhos, ga_a, AQUA, "Gaussian ART")
a2.set(xscale="log", xlabel="vigilance ρ (log scale)", ylabel="ARI vs. generating clusters",
       title="Agreement with the true clusters", ylim=(-0.05, 1.05))
for ax in (a1, a2):
    ax.axvline(0.01, color=INK2, linestyle=(0, (1, 2)), linewidth=1)
a2.text(0.011, 0.02, "default 0.01 ≈ 3σ", color=INK2, fontsize=9)
fig.text(0.5, -0.02, f"γ = 0.1. Line = median, band = min–max over {N_ORDERS} presentation orders.",
         ha="center", color=INK2, fontsize=9)
fig.tight_layout()
fig.savefig(OUT / "vigilance_gaussian.png", dpi=200, bbox_inches="tight")
plt.close(fig)

# ---------------------------------------------------------------- figure 3: what the boxes look like
TRUE = [BLUE, ORANGE, AQUA]


def draw_points(ax):
    for k in range(3):
        ax.scatter(*X[Y == k].T, s=22, color=TRUE[k], edgecolor="white", linewidth=0.6, zorder=3)
    ax.set(xlim=(0, 1), ylim=(0, 1), aspect="equal", xticks=[0, 0.5, 1], yticks=[0, 0.5, 1])
    ax.grid(False)


def draw_box(ax, w, color=INK2, lw=1.4):
    lo, hi = w[:2], 1 - w[2:]
    size = np.maximum(hi - lo, 0.004)
    ax.add_patch(plt.Rectangle(lo, *size, fill=False, edgecolor=color, linewidth=lw, zorder=2))


fig, axes = plt.subplots(1, 3, figsize=(11, 3.9))
for ax, rho in zip(axes, [0.6, 0.75, 0.9]):
    alg = train(FuzzyART(dict(rho=rho)), X)
    draw_points(ax)
    for c in alg.categories:
        draw_box(ax, c.weight)
    ax.set_title(f"ρ = {rho}: {len(alg.categories)} boxes, ARI {ari(alg.predict(X), Y):.2f}")
fig.text(0.5, -0.02, "Fuzzy ART after one pass in the default order. Point colour = true cluster, grey "
         "rectangles = learned categories. Box size ≤ M(1 − ρ).", ha="center", color=INK2, fontsize=9)
fig.tight_layout()
fig.savefig(OUT / "vigilance_boxes.png", dpi=200, bbox_inches="tight")
plt.close(fig)

# ---------------------------------------------------------------- figure 4: dual vigilance
fig, axes = plt.subplots(1, 2, figsize=(8, 4.1))
alg = train(FuzzyART(dict(rho=0.9)), X)
draw_points(axes[0])
for c in alg.categories:
    draw_box(axes[0], c.weight)
axes[0].set_title(f"Fuzzy ART ρ = 0.9\n{len(alg.categories)} boxes = {len(alg.categories)} clusters")
dv = train(DualVigilanceFuzzyART(dict(rho=0.9, rho_lb=0.85)), X)
draw_points(axes[1])
clusters = sorted({c.cluster for c in dv.categories})
for c in dv.categories:
    draw_box(axes[1], c.weight, color=[INK, INK2, YELLOW][clusters.index(c.cluster) % 3], lw=1.6)
lab = labels_of(dv, X, by_cluster=True)
axes[1].set_title(f"Dual Vigilance ρ_ub = 0.9, ρ_lb = 0.85\n{len(dv.categories)} boxes → {len(clusters)} clusters, "
                  f"ARI {ari(lab, Y):.2f}")
fig.text(0.5, -0.02, "Same box size limit (ρ = ρ_ub = 0.9); the lower vigilance groups boxes into clusters "
         "(box outline style = cluster).", ha="center", color=INK2, fontsize=9)
fig.tight_layout()
fig.savefig(OUT / "dual_vigilance.png", dpi=200, bbox_inches="tight")
plt.close(fig)

# ---------------------------------------------------------------- dual vigilance table
print("rho_lb sweep at rho_ub = 0.9 (default order):")
for lb in [0.6, 0.7, 0.75, 0.8, 0.85, 0.9]:
    a = train(DualVigilanceFuzzyART(dict(rho=0.9, rho_lb=lb)), X)
    lab = labels_of(a, X, by_cluster=True)
    print(f"  rho_lb={lb}: boxes={len(a.categories)} clusters={len(set(lab))} ARI={ari(lab, Y):.2f}")
print("written to", OUT)

# ---------------------------------------------------------------- summary table (default parameters, all orders)
print("\nAll variants, default parameters, over", len(ORDERS), "orders (first = default order):")
for name, make, by_cluster in [
    ("Fuzzy ART rho=0.75", lambda: FuzzyART(dict(rho=0.75)), False),
    ("Dual Vigilance 0.9/0.85", lambda: DualVigilanceFuzzyART(dict(rho=0.9, rho_lb=0.85)), True),
    ("Hypersphere ART rho=0.75", lambda: HypersphereART(dict(rho=0.75)), False),
    ("Gaussian ART rho=0.01 g=0.1", lambda: GaussianART(dict(rho=0.01, gamma=0.1)), False),
]:
    ks, cs, rs = [], [], []
    for order in ORDERS:
        a = train(make(), X[order])
        lab = labels_of(a, X[order], by_cluster)
        ks.append(len(a.categories))
        cs.append(len(set(lab)))
        rs.append(ari(lab, Y[order]))
    print(f"  {name}: categories {min(ks)}/{int(np.median(ks))}/{max(ks)}  clusters {min(cs)}/{int(np.median(cs))}/"
          f"{max(cs)}  ARI default-order {rs[0]:.2f} mean {np.mean(rs):.2f} min {min(rs):.2f}")

print("\nFuzzy ART rho=0.75, effect of beta (default order / median categories over orders):")
for b in [1.0, 0.5, 0.2, 0.1]:
    ks = [len(train(FuzzyART(dict(rho=0.75, beta=b)), X[o]).categories) for o in ORDERS]
    a = train(FuzzyART(dict(rho=0.75, beta=b)), X)
    print(f"  beta={b}: categories {ks[0]} (median {int(np.median(ks))})  ARI {ari(a.predict(X), Y):.2f}")

# ---------------------------------------------------------------- figure 5: ARI vs vigilance, one panel per algorithm
lbs = np.round(np.arange(0.50, 0.901, 0.025), 3)
dv_k, dv_a = sweep(lambda lb: DualVigilanceFuzzyART(dict(rho=0.9, rho_lb=float(lb))), lbs, by_cluster=True,
                   count=lambda a, lab: len(set(lab)))
panels = [
    ("Fuzzy ART (boxes)", rhos, fz_a, BLUE, "vigilance ρ", False),
    ("Hypersphere ART (circles)", rhos, hs_a, ORANGE, "vigilance ρ", False),
    ("Gaussian ART (ellipses)", g_rhos, ga_a, AQUA, "vigilance ρ (log scale)", True),
    ("Dual Vigilance (clusters of boxes)", lbs, dv_a, YELLOW, "lower vigilance ρ_lb  (ρ_ub = 0.9)", False),
]
fig, axes = plt.subplots(1, 4, figsize=(14, 3.6), sharey=True)
for ax, (title, x, values, color, xlabel, logx) in zip(axes, panels):
    med = band(ax, x, values, color, title)
    best = int(np.argmax(med))
    ax.scatter([x[best]], [med[best]], s=40, color=color, edgecolor="white", linewidth=1.5, zorder=4)
    ax.annotate(f"{med[best]:.2f}", (x[best], med[best]), textcoords="offset points", xytext=(0, 8),
                ha="center", color=INK, fontsize=10)
    ax.set(title=title, xlabel=xlabel, ylim=(-0.05, 1.12))
    if logx:
        ax.set_xscale("log")
axes[0].set_ylabel("ARI vs. generating clusters")
fig.text(0.5, -0.03, f"Default dataset. Line = median, band = min–max over {N_ORDERS} presentation orders; "
         "the dot marks the best median ARI.", ha="center", color=INK2, fontsize=9)
fig.tight_layout()
fig.savefig(OUT / "ari_per_algorithm.png", dpi=200, bbox_inches="tight")
plt.close(fig)
print("best median ARI:", {t: round(float(np.median(v, axis=1).max()), 2) for t, _, v, *_ in panels})
