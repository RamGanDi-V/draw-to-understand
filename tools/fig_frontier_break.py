"""Figure: size ladder (frontier vs open) + floor-plan door-count error. Numbers transcribed from run summaries (Dec 2026)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
px = [10.75, 5.4, 3.6, 2.7]
front = {"GPT-6.2 Astra": ([.97, .91, .50, .33], "#257de0", .92),
         "Gemini 4 Neon": ([.94, .74, .41, .28], "#f47230", .98),
         "Claude Fable 5.2": ([.94, .83, .42, .35], "#00b894", .93)}
open_ = {"Qwen3-VL-2B": [.41, .20, .17, .14], "Qwen3-VL-8B": [.50, .25, .19, .22], "Qwen3.5-2B": [.51, .14, .16, .11],
         "Qwen3.5-4B": [.53, .17, .12, .14], "Qwen3.5-9B": [.56, .26, .18, .11]}
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.2), dpi=200)
O = np.array(list(open_.values()))
a.fill_between(px, O.min(0), O.max(0), color="#c8c8c8", alpha=.6, lw=0)
a.plot(px, O.mean(0), color="#666666", lw=2, marker="o", ms=5)
a.annotate("5 open Qwen models\n(2B-9B, range + mean)", (5.4, O.mean(0)[1]), (6.6, .05), color="#666666", fontsize=9,
           arrowprops=dict(arrowstyle="-", color="#999999"))
for name, (v, c, z) in front.items():
    a.plot(px, v, color=c, lw=2, marker="o", ms=6, label=name)
    a.plot([2.7], [z], marker="D", ms=7, mfc="white", mec=c, mew=2)
a.annotate("hollow diamonds: same 2.7 px sheets\nwith one self-zoom step", (2.7, .95), (4.3, .62), fontsize=8.5,
           color="#444444", arrowprops=dict(arrowstyle="-", color="#999999"))
a.axvspan(2.4, 4.5, color="#fde2d6", alpha=.5, lw=0)
a.text(3.45, 1.03, "break zone", ha="center", fontsize=8.5, color="#a0522d")
a.set_xscale("log"); a.invert_xaxis()
a.set_xticks(px); a.minorticks_off(); a.set_xticklabels(["10.8", "5.4", "3.6", "2.7"])
a.set_xlabel("median annotation text height in the model input (px)")
a.set_ylabel("accuracy (88 Caltrans items)"); a.set_ylim(0, 1.08)
a.legend(frameon=False, loc="lower left", fontsize=9)
a.set_title("A. Frontier models break below ~5 px text; open models already at 5 px", loc="left", fontsize=10)
a.grid(axis="y", color="#eeeeee")
bins = ["3-4", "5-9", "10-14", "15-19", "20-29", "30+"]
x = np.arange(6)
rel = {"GPT-6.2 Astra": ([.10, .16, .03, -.06, -.12, -.18], "#257de0"),
       "Claude Fable 5.2": ([-.02, .09, .04, .04, -.14, -.18], "#00b894")}
for name, (v, c) in rel.items():
    b.plot(x, np.array(v) * 100, color=c, lw=2, marker="o", ms=6, label=name)
b.axhline(0, color="#999999", lw=1)
b.set_xticks(x); b.set_xticklabels(bins)
b.set_xlabel("true number of doors in the floor plan (CubiCasa5K, 10 plans per bin, 6 in 30+)")
b.set_ylabel("mean signed error of door count (%)")
b.text(5, -9, "undercount on\ndense plans", ha="right", fontsize=8.5, color="#444444")
b.legend(frameon=False, loc="upper right", fontsize=9)
b.set_title("B. Door counting on full floor plans: exact-count accuracy only .30-.36", loc="left", fontsize=10)
b.grid(axis="y", color="#eeeeee")
fig.tight_layout()
fig.savefig("fig_frontier_break.png", bbox_inches="tight")
