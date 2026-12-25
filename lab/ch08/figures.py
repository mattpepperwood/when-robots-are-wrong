"""Draws every chapter 8 figure from results.json, in colour and in greyscale."""
import json, sys
from pathlib import Path
LAB = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(LAB))
import numpy as np
from matplotlib.patches import Patch
from rwr.figstyle import plt, W, DASH, DOT, HATCH_BAD, HATCH_UNK, draw_all

R = json.loads((LAB / "results/ch08/results.json").read_text())
X = dict(ylabel="Speed (m/s)", ylim=(0, 4), xlim=(0, 3))


def opener(c):
    O = R["opener"]
    fig, axes = plt.subplots(2, 1, figsize=(W, 2.75), sharex=True, gridspec_kw=dict(hspace=.5))
    for ax, k, v, end in zip(axes, ("slow", "fast"), (2.0, 3.6), ("stops", "hits the wall")):
        P = np.array(O[k]["path"]); col = c["ok"] if k == "slow" else (c["bad"] if c["mode"] == "colour" else "#111111")
        ax.axvspan(-.16, 0, color="#dddddd", lw=0, hatch="////", ec="#bbb"); ax.axvline(0, color="#222", lw=1.4)
        ax.plot([1.3, 0], [-.42, -.42], color="#999", lw=.8)
        for i, (d, s) in enumerate(P):
            last = i == len(P) - 1; d = max(d, 0)
            ax.add_patch(plt.Rectangle((d, -.4), .085, .5, fc=col if last else "white", ec=col, lw=1.1, alpha=1 if last else .35 + .5 * i / len(P), zorder=2 + i))
            if s > .3 and not last: ax.annotate("", (d - .035 * s, .42), (d, .42), arrowprops=dict(arrowstyle="-|>", color=col, lw=.9, shrinkA=0, shrinkB=0, mutation_scale=6))
        ax.set_title(f"{v:.1f} m/s: brakes at once and {end}", pad=4)
        ax.set(yticks=[], ylim=(-.5, .75), xlim=(1.32, -.16)); ax.spines["left"].set_visible(False)
    axes[1].set_xticks([1.2, .9, .6, .3, 0]); axes[1].set_xlabel("Distance to the wall (m)")
    axes[0].text(-.08, .12, "wall", rotation=90, ha="center", va="center", fontsize=7.5, bbox=dict(fc="white", ec="none", pad=1.2))
    return fig


def exact(c):
    E = R["exact"]; v, s = np.array(E["v"]), np.array(E["stop"])
    fig, ax = plt.subplots(figsize=(W, 2.95))
    ax.fill_betweenx(v, s, 3, color=c["band"], lw=0)
    ax.fill_betweenx(v, 0, s, facecolor="white", edgecolor="#bbbbbb", hatch=HATCH_UNK, lw=0)
    ax.plot(s, v, color=c["ink"], lw=2)
    for m, at in ((.5, 3.45), (1, 3.05), (1.5, 2.6)):
        k = s + m <= 3; ax.plot((s + m)[k], v[k], color=c["ok"], lw=.8, ls=DOT)
        ax.text(np.interp(at, v, s) + m, at, f"{m:g} m", fontsize=7, ha="center", va="center", color=c["ok"], bbox=dict(fc=c["band"], ec="none", pad=1))
    for k, col, mk in (("slow", c["ok"], "o"), ("fast", c["bad"], "X")):
        P = np.array(R["opener"][k]["path"]); P[:, 0] = np.maximum(P[:, 0], 0)
        ax.plot(*P.T, color=col, lw=1.3, marker=mk, ms=4.5, mec="white", mew=.4, ls="-" if k == "slow" else DASH, clip_on=False, zorder=4)
    ax.text(2.35, .75, "safe: the cart can still stop", ha="center", fontsize=8.5, bbox=dict(fc=c["band"], ec="none", pad=1))
    ax.text(.42, 3.55, "too late", ha="center", fontsize=8.5, bbox=dict(fc="white", ec="none", pad=1.5))
    ax.set(**X, xlabel="Distance to the wall (m)")
    return fig


def growth(c):
    G = R["growth"]; v = np.array(G["v"])
    fig, ax = plt.subplots(figsize=(W, 2.45))
    for k, ls, col, at in (("10", DOT, c["unk"], 3.6), ("25", (0, (5, 1.5)), c["unk"], 3.6), ("50", (0, (3, 1, 1, 1)), c["ok"], 3.6), ("final", "-", c["ink"], 3.6)):
        e = np.maximum(G["edges"][k], 0); ax.plot(e, v, ls=ls, color=col)
        lab = f"{G['sweeps']} sweeps:\nsettled" if k == "final" else f"{k} sweeps"
        ax.text(np.interp(at, v, e) + (.05 if k == "final" else 0), 4.06 if k != "final" else 3.3, lab, fontsize=7.2, ha="left" if k == "final" else "center", va="bottom" if k != "final" else "center")
    e = [np.interp(4, v, G["edges"][k]) for k in ("10", "25", "50")]
    for t, x in zip(ax.texts[:3], e): t.set_x(x)
    ax.set(xlabel="Distance to the wall (m)", ylabel="Speed (m/s)", ylim=(0, 4), xlim=(0, 3))
    return fig


def rules(c):
    E = R["exact"]; v, s = np.array(E["v"]), np.array(E["stop"])
    fig, axes = plt.subplots(1, 3, figsize=(W, 2.35), sharey=True, gridspec_kw=dict(wspace=.12))
    d, w = (np.arange(150) + .5) * .02, (np.arange(200) + .5) * .02
    true = d[:, None] >= np.interp(w, v, s)
    for ax, k, t in zip(axes, ("nearest", "linear", "worst"), ("Nearest node", "Weighted average", "Worst corner")):
        M = np.array(R["maps"][k]) == 1
        ax.contourf(d, w, (M & true).T.astype(float), levels=[.5, 2], colors=[c["band"]])
        for A, h, col in ((M & ~true, HATCH_BAD, c["bad"]), (~M & true, HATCH_UNK, c["unk"])):
            if A.sum() > 60:
                q = ax.contourf(d, w, A.T.astype(float), levels=[.5, 2], colors=[c["badband"] if h == HATCH_BAD else "white"], hatches=[h]); q.set_edgecolor(col); q.set_linewidth(0)
        ax.plot(s, v, color=c["ink"], lw=1.4)
        ax.set(xlim=(0, 3), ylim=(0, 4), xticks=[0, 1, 2]); ax.set_title(t)
    axes[0].set_ylabel("Speed (m/s)"); axes[1].set_xlabel("Distance to the wall (m)")
    fig.legend(handles=[Patch(fc=c["badband"], ec=c["bad"], hatch=HATCH_BAD, lw=0, label="false-safe"), Patch(fc="white", ec=c["unk"], hatch=HATCH_UNK, lw=0, label="false-unsafe"),
                        Patch(fc=c["band"], label="correctly called safe")], loc="lower center", ncol=3, bbox_to_anchor=(.5, -.16), handlelength=2.4)
    return fig


def lag(c):
    L = R["lag"]; v = np.array(L["v"])
    fig, ax = plt.subplots(figsize=(W, 2.7))
    for a, ls, col, lab in (("1.0", "-", c["ok"], "brake already on"), ("0.5", DOT, c["unk"], "half on"), ("0.0", DASH, c["bad"], "brake off, 0.3 s to come on")):
        q = L["slices"][a]; ax.plot(q["exact"], v, ls=ls, color=col, label=lab)
        ax.plot(q["grid"][::8], v[::8], ls="none", marker={"1.0": "o", "0.5": "^", "0.0": "X"}[a], ms=4.5, color=col, mec="white", mew=.5)
    ax.plot(1.35, 3, marker="s", ms=7, color=c["ink"], zorder=5); ax.annotate("same place, same speed", (1.35, 3), (.12, 3.62), fontsize=7.5, arrowprops=dict(arrowstyle="-", lw=.6))
    ax.legend(loc="lower right", handlelength=3); ax.set(xlabel="Distance to the wall (m)", ylabel="Speed (m/s)", ylim=(0, 4), xlim=(0, 3.3))
    return fig


if __name__ == "__main__":
    draw_all("ch08", (opener, exact, growth, rules, lag))
