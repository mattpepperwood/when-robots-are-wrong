"""Draws every chapter 1 figure from results.json, in colour and in greyscale."""
import json, sys
from pathlib import Path
LAB = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(LAB))
import numpy as np
from rwr.figstyle import plt, W, DASH, DOT, HATCH_BAD, HATCH_UNK, draw_all

R = json.loads((LAB / "results/ch01/results.json").read_text())
M, C = R["model"], R["crash"]; V, T, B = (np.array(M[k]) for k in ("speeds", "true", "believed"))


def opener(c):
    fig, axes = plt.subplots(2, 1, figsize=(W, 2.75), sharex=True, gridspec_kw=dict(hspace=.5))
    dark = c["bad"] if c["mode"] == "colour" else "#111111"
    for ax, k, col, t in zip(axes, ("imagined", "real"), (c["ok"], dark), ("What the cart expected", "What happened")):
        P = np.array(C[k]["path"])
        ax.axvspan(-.2, 0, color="#dddddd", lw=0, hatch="////", ec="#bbb"); ax.axvline(0, color="#222", lw=1.4); ax.plot([1.72, 0], [-.42, -.42], color="#999", lw=.8)
        for i, (d, s) in enumerate(P):
            last = i == len(P) - 1; d = max(d, 0)
            ax.add_patch(plt.Rectangle((d, -.4), .11, .5, fc=col if last else "white", ec=col, lw=1.1, ls="--" if k == "imagined" else "-", alpha=1 if last else .35 + .5 * i / len(P), zorder=2 + i))
        ax.set_title(t, pad=4); ax.set(yticks=[], ylim=(-.5, .55), xlim=(1.72, -.2)); ax.spines["left"].set_visible(False)
    axes[0].annotate("stops with 10 cm\nto spare", (.14, .13), (.62, .28), fontsize=7.5, va="center", arrowprops=dict(arrowstyle="-", lw=.6))
    axes[1].annotate(f"reaches the wall at {C['real']['end'][1]:.1f} m/s", (.05, .13), (.75, .36), fontsize=7.5, va="center", arrowprops=dict(arrowstyle="-", lw=.6))
    axes[1].set_xticks([1.5, 1, .5, 0]); axes[1].set_xlabel("Distance to the wall (m)")
    axes[0].text(-.1, 0, "wall", rotation=90, ha="center", va="center", fontsize=7.5, bbox=dict(fc="white", ec="none", pad=1.2))
    return fig


def model(c):
    fig, ax = plt.subplots(figsize=(W, 2.6))
    ax.axvspan(2.2, 4, facecolor="white", edgecolor="#cccccc", hatch=HATCH_UNK, lw=0)
    ax.plot(M["v"], M["y"], ls="none", marker="o", ms=3.2, color=c["unk"], mec="white", mew=.3); ax.plot(V, np.polyval(M["line"], V), color=c["bad"], ls=DASH); ax.plot(V, M["true_brake"], color=c["ink"])
    box = dict(fc="white", ec="none", pad=1.5)
    ax.text(3.35, 5.12, "what the cart learned", ha="center", fontsize=8, bbox=box); ax.text(3.02, 2.62, "the truth", ha="right", fontsize=8, bbox=box); ax.text(1.1, 3.75, "60 recorded stops", ha="center", fontsize=8); ax.text(3.1, 1.45, "never recorded", ha="center", fontsize=8, bbox=box)
    ax.set(xlabel="Speed (m/s)", ylabel="How hard it brakes (m/s²)", xlim=(0, 4), ylim=(1, 6)); return fig


def map(c):
    fig, ax = plt.subplots(figsize=(W, 3.05))
    ax.fill_betweenx(V, np.maximum(T, B), 3, color=c["band"], lw=0)
    ax.fill_betweenx(V, B, T, where=T > B, facecolor=c["badband"], edgecolor=c["bad"], hatch=HATCH_BAD, lw=0)
    ax.plot(T, V, color=c["ink"]); ax.plot(B, V, color=c["bad"], ls=DASH)
    ax.axhline(2.2, color=c["unk"], lw=.8, ls=DOT); ax.text(2.95, 2.26, "nothing recorded above this speed", ha="right", fontsize=7.2)
    ax.plot(C["d"], C["v"], marker="X", ms=9, color=c["ink"], mec="white", mew=.8, zorder=5)
    ax.annotate("the cart at the\nstart of the chapter", (C["d"], C["v"]), (2.38, 3.05), fontsize=7.5, ha="center", va="center", arrowprops=dict(arrowstyle="-", lw=.6), bbox=dict(fc=c["band"], ec="none", pad=1))
    ax.text(2.1, .9, "can stop, and knows it", ha="center", fontsize=8.5); ax.text(.42, 3.45, "too late,\nand it knows", ha="center", va="center", fontsize=8.5)
    ax.annotate("false-safe", (1.02, 2.98), (.3, 2.55), fontsize=8.5, fontweight="bold", ha="center", va="center", arrowprops=dict(arrowstyle="-", lw=.6))
    ax.set(xlabel="Distance to the wall (m)", ylabel="Speed (m/s)", xlim=(0, 3), ylim=(0, 4)); return fig


def rubric(c):
    fig, axes = plt.subplots(2, 1, figsize=(W, 3.0), sharex=True, sharey=True, gridspec_kw=dict(hspace=.36)); b = np.arange(-.05, 1.2001, .05)
    for ax, k, t in zip(axes, "AB", ("Cart A: brakes late", "Cart B: brakes 30 cm earlier")):
        Q = R["rubric"][k]; d, kind = np.array(Q["d"]), np.array(Q["kind"]); ok = (kind != 0) & (kind != 4); n = Q["counts"]
        ax.axvspan(.05, .30, color=c["band"], lw=0); h = np.histogram(np.minimum(d[ok], 1.19), b)[0]
        ax.bar(b[:-1], h, .05, align="edge", color=c["unk"], ec="white", lw=.4)
        ax.bar(-.1, n["crash"], .05, align="edge", color="white", ec=c["bad"], hatch=HATCH_BAD, lw=.8)
        ax.text(-.075, n["crash"] + 8, f"{n['crash']}\ncrashed", ha="center", fontsize=7.2); ax.axvline(0, color="#222", lw=1.3)
        ax.set_title(t); ax.set(ylabel="Trials", ylim=(0, 420), xlim=(1.2, -.14)); ax.text(.97, 300, f"{n['late']} more ran\nout of time", fontsize=7.2, ha="center")
    axes[0].text(.175, 375, "target zone", ha="center", fontsize=7.2)
    axes[1].set_xlabel("Distance to the wall when the cart stops (m)"); axes[1].set_xticks([1.2, .9, .6, .3, 0]); return fig


if __name__ == "__main__":
    draw_all("ch01", (opener, model, map, rubric))
