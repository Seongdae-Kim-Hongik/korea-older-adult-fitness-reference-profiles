"""Figures 1-3 from results_2020_2024.json."""
import json, os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

res = json.load(open(sys.argv[1], encoding="utf-8"))
out = sys.argv[2]
os.makedirs(out, exist_ok=True)
plt.rcParams.update({"font.family": "Arial", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
ages = ["65–69", "70–74", "75–79", "80+"]
x = np.arange(4)
col = {"Men": "#1f5fbf", "Women": "#c23b22"}

def letter(ax, s):
    ax.text(-0.16, 1.04, s, transform=ax.transAxes, fontsize=18, fontweight="bold")

# Figure 1: centiles
fig, axes = plt.subplots(1, 3, figsize=(12, 4.2))
for ax, (v, lab), L in zip(axes, [("chair30", "30-s chair stand (repetitions)"), ("tug3m", "3-m Timed Up-and-Go (s)"), ("flex", "Sit-and-reach (cm)")], "ABC"):
    for sex in ["Men", "Women"]:
        d = [res["centiles"][sex][a][v] for a in ages]
        ax.fill_between(x, [r["p25"] for r in d], [r["p75"] for r in d], color=col[sex], alpha=0.15, lw=0)
        ax.plot(x, [r["p50"] for r in d], "-o", color=col[sex], label=f"{sex}, median")
        ax.plot(x, [r["p10"] for r in d], "--", color=col[sex], lw=1, label=f"{sex}, P10 and P90")
        ax.plot(x, [r["p90"] for r in d], "--", color=col[sex], lw=1)
    ax.set_xticks(x, ages)
    ax.set_xlabel("Age group (years)")
    ax.set_ylabel(lab)
    letter(ax, L)
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=4, frameon=False)
fig.tight_layout(rect=(0, 0.08, 1, 0.96), w_pad=3)
fig.savefig(f"{out}/Figure_1.png", dpi=600)
plt.close(fig)

# Figure 2: latent class item probabilities
prof = res["lca4_profiles"]
items = ["Low grip\nstrength", "Poor chair\nstand", "Slow Timed\nUp-and-Go", "Poor\nflexibility", "High body\nfat"]
names = ["Class 1: few impairments", "Class 2: limited flexibility", "Class 3: slower mobility", "Class 4: multiple impairments"]
colors = ["#2a9d8f", "#e9a82b", "#7b5ea7", "#c23b22"]
fig, ax = plt.subplots(figsize=(9, 4.6))
xi = np.arange(5)
for k, p in enumerate(prof):
    ax.bar(xi + (k - 1.5) * 0.2, np.array(p["item_probs"]) * 100, 0.2, color=colors[k], label=f"{names[k]} ({p['share_pct']:.1f}%)")
ax.set_xticks(xi, items)
ax.set_ylabel("Probability of impairment (%)")
ax.set_ylim(0, 100)
ax.legend(frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.18))
fig.tight_layout()
fig.savefig(f"{out}/Figure_2.png", dpi=600)
plt.close(fig)

# Figure 3: decomposition contributions
ob = res["oaxaca"]
panels = [("age80_tug", "Timed Up-and-Go (s)\n80+ vs 65–69 years", ["grip", "flex", "height", "bf_pct", "female", "era_post"]),
          ("age80_chair", "Chair stand (repetitions)\n80+ vs 65–69 years", ["grip", "flex", "height", "bf_pct", "female", "era_post"]),
          ("sex_tug", "Timed Up-and-Go (s)\nwomen vs men", ["grip", "flex", "height", "bf_pct", "age"])]
lab = {"grip": "Grip strength", "flex": "Flexibility", "height": "Height", "bf_pct": "Body fat", "female": "Sex", "era_post": "Period", "age": "Age group"}
fig, axes = plt.subplots(1, 3, figsize=(12, 4.2))
for ax, (key, title, vs), L in zip(axes, panels, "ABC"):
    bv = dict(ob[key]["by_var"])
    bv["age"] = sum(bv.get(a, 0) for a in ["age70", "age75", "age80"])
    vals = [bv[v] for v in vs] + [ob[key]["unexplained"]]
    labs = [lab[v] for v in vs] + ["Unexplained"]
    y = np.arange(len(vals))[::-1]
    ax.barh(y, vals, color=["#1f5fbf"] * (len(vals) - 1) + ["#9aa0a6"])
    ax.axvline(0, color="black", lw=0.8)
    ax.set_yticks(y, labs)
    ax.set_title(f"{title}\nobserved gap {ob[key]['raw_gap']:+.2f}", fontsize=10)
    ax.set_xlabel("Contribution to gap")
    ax.text(-0.42, 1.08, L, transform=ax.transAxes, fontsize=18, fontweight="bold")
fig.tight_layout(w_pad=2.5)
fig.savefig(f"{out}/Figure_3.png", dpi=600)
plt.close(fig)
