"""Draws every chapter 10 figure from results.json, in colour and in greyscale."""
import json, sys
from pathlib import Path
LAB = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(LAB))
import numpy as np
from rwr.figstyle import plt, W, DASH, DOT, HATCH_BAD, HATCH_UNK, draw_all

R = json.loads((LAB / "results/ch10/results.json").read_text())
V = np.array(R["truth"]["v"]); T = np.array(R["exact_edge"])
STY = (("sigma", "ok", "-", "by the ensemble's doubt"), ("distance", "ink", DOT, "by distance to the data"), ("flat", "bad", DASH, "the same everywhere"))


def opener(c):
    M = R["median"]; e0, e2 = (np.minimum(M["edge"][k], 4) for k in "02")
    fig, axes = plt.subplots(1, 2, figsize=(W, 2.75), sharey=True, gridspec_kw=dict(wspace=.08))
    for ax, e, t in zip(axes, (e0, e2), ("The learned map, as computed", "After allowing for doubt")):
        ax.fill_betweenx(V, np.maximum(e, T), 4, color=c["band"], lw=0)
        ax.fill_betweenx(V, e, T, where=T > e, facecolor=c["badband"], edgecolor=c["bad"], hatch=HATCH_BAD, lw=0)
        ax.fill_betweenx(V, T, e, where=e > T, facecolor="white", edgecolor=c["unk"], hatch=HATCH_UNK, lw=0)
        ax.plot(T, V, color=c["ink"]); ax.plot(e, V, color=c["bad"], ls=DASH, lw=1.3)
        ax.axhline(2.2, color=c["unk"], lw=.8, ls=DOT); ax.set(xlim=(0, 3), ylim=(0, 4), xticks=[0, 1, 2]); ax.set_title(t)
        ax.plot(np.full(len(M["v"]), 2.93), M["v"], ls="none", marker="_", ms=6, mew=.7, color=c["ink"], clip_on=False)
    axes[0].text(2.82, 2.28, "no data above this speed", ha="right", fontsize=7); axes[0].text(2.82, 1.0, "speeds with data", ha="right", fontsize=7)
    axes[0].annotate("called safe,\nis not", (1.75, 3.62), (.12, 3.25), fontsize=7.5, arrowprops=dict(arrowstyle="-", lw=.6))
    axes[1].annotate("a thin strip\nis left", (2.12, 3.82), (.12, 3.25), fontsize=7.5, arrowprops=dict(arrowstyle="-", lw=.6))
    axes[0].set_ylabel("Speed (m/s)"); fig.supxlabel("Distance to the wall (m)", fontsize=8, y=-.03)
    return fig


def models(c):
    fig, axes = plt.subplots(1, 2, figsize=(W, 2.5), sharey=True, gridspec_kw=dict(wspace=.08))
    for ax, k, t in zip(axes, ("median", "worst"), ("A typical ensemble", "The worst of the 600")):
        M = R[k]; m, s = np.array(M["mean"]), np.array(M["sd"])
        ax.fill_between(V, m - 2 * s, m + 2 * s, color=c["band"], lw=0); ax.plot(V, m, color=c["ok"], ls=DASH, label="ensemble mean, with 2 $\\sigma_e$")
        ax.plot(V, R["truth"]["brake"], color=c["ink"], label="truth"); ax.plot(M["v"], M["y"], ls="none", marker=".", ms=3.5, color=c["unk"], label="readings")
        ax.set(xlim=(0, 4), ylim=(1, 8), xlabel="Speed (m/s)"); ax.set_title(t)
    axes[0].set_ylabel("Full braking (m/s²)"); axes[0].legend(loc="upper left", handlelength=2.4, fontsize=7.2)
    return fig


def tradeoff(c):
    fig, (a, b) = plt.subplots(1, 2, figsize=(W, 2.55), gridspec_kw=dict(wspace=.32))
    C = R["curves"]; r = np.array(R["rho"]); q = r <= 5
    a.plot(r[q], 100 * np.array(C["sigma"]["fsv"])[q], color=c["bad"], ls=DASH); a.plot(r[q], 100 * np.array(C["sigma"]["fuv"])[q], color=c["ok"])
    a.text(.15, 3.05, "false-safe", fontsize=7.5); a.text(3.1, 7.6, "false-\nunsafe", fontsize=7.5, ha="right")
    a.set(xlabel="How many $\\sigma_e$ are taken off, $\\rho$", ylabel="Share of the region (%)", xlim=(0, 5), ylim=(0, 10)); a.set_title("Gain and loss")
    for k, col, ls, lab in STY:
        b.plot(100 * np.array(C[k]["fuv"]), 100 * np.array(C[k]["fsv"]), color=c[col], ls=ls, label=lab)
    b.plot(100 * C["sigma"]["fuv"][8], 100 * C["sigma"]["fsv"][8], "o", color=c["ok"], ms=5, mec="white"); b.text(100 * C["sigma"]["fuv"][8] + .25, 100 * C["sigma"]["fsv"][8] + .1, "$\\rho=2$", fontsize=7.5)
    b.set(xlabel="False-unsafe (%)", ylabel="False-safe (%)", xlim=(0, 8), ylim=(0, 3.6)); b.legend(fontsize=7.2, handlelength=2.4, loc="upper right", bbox_to_anchor=(1.04, 1.03)); b.set_title("Three margins compared")
    return fig


def spread(c):
    fig, axes = plt.subplots(2, 1, figsize=(W, 3.2), sharex=True, gridspec_kw=dict(hspace=.28))
    o = np.argsort(np.mean(R["sample"]["fsv0"], 1))
    for ax, k, t in zip(axes, ("fsv0", "fsv2"), ("Trusting the ensemble's mean", "Taking off 2 $\\sigma_e$")):
        S = 100 * np.array(R["sample"][k])[o]; x = np.arange(len(S))
        ax.vlines(x, S.min(1), S.max(1), color=c["unk"], lw=.7); ax.plot(np.repeat(x, S.shape[1]), S.ravel(), ls="none", marker=".", ms=2.6, color=c["bad"])
        ax.plot(x, S.mean(1), ls="none", marker="_", ms=5, mew=1.4, color=c["ink"]); ax.axhline(S.mean(), color=c["ok"], lw=.9, ls=DOT)
        ax.set(ylabel="False-safe (%)", ylim=(-.15, 5.4), xlim=(-1, 60)); ax.set_title(t)
    axes[1].set_xlabel("The 60 data sets, in order of their mean in the upper panel"); axes[1].set_xticks([])
    return fig


def loop(c):
    L = R["loop"]; x = np.arange(7); fig, ax = plt.subplots(figsize=(W, 2.3))
    for off, k, col, h, lab in ((-.2, "trusting", c["bad"], HATCH_BAD, "trusting the learned map"), (.2, "rho2", c["ok"], None, "after taking off 2 $\\sigma_e$")):
        y = 100 * np.array(L[k]["by_speed"]); ax.bar(x + off, y, .36, color="white" if h else col, edgecolor=col, hatch=h, lw=.8, label=lab)
        for i, q in zip(x, y):
            if q >= .5: ax.text(i + off, q + 1.5, f"{q:.0f}%", ha="center", fontsize=7)
    ax.set_xticks(x, ["0.5–1", "1–1.5", "1.5–2", "2–2.5", "2.5–3", "3–3.5", "3.5–4"]); ax.set(xlabel="Approach speed (m/s)", ylabel="Crashes (%)", ylim=(0, 82)); ax.legend(loc="upper left")
    return fig


if __name__ == "__main__":
    draw_all("ch10", (opener, models, tradeoff, spread, loop))
