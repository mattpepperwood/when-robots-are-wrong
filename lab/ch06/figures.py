"""Draws every chapter 6 figure from results.json, in colour and in greyscale."""
import json, sys
from pathlib import Path
import numpy as np
LAB = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(LAB))
from rwr.figstyle import W, DASH, DOT, draw_all, plt
R = json.loads((LAB / "results/ch06/results.json").read_text())
pc = lambda x: 100 * np.array(x)
mean = lambda L: pc([d["mean"] for d in L])


def opener(c):
    O = R["opener"]; x, y = np.array(O["x"]), 100 * np.array(O["constant"][4]); s = y >= 0
    fig, ax = plt.subplots(figsize=(W, 3.0)); ax.axhspan(-60, 0, color="#e4e4e4", lw=0); ax.axhline(0, color="#222", lw=1.4)
    ax.scatter(x[s], y[s], s=17, color=c["ok"], ec="white", lw=.4, zorder=3)
    ax.scatter(x[~s], y[~s], s=42, marker="X", color="#111" if c["mode"] == "grey" else c["bad"], ec="white", lw=.6, zorder=4)
    ax.text(1.42, 38, "stopped within the bound", fontsize=7.5); ax.text(1.42, -27, "needed more room than stated", fontsize=7.5)
    ax.set(xlabel="Speed reading (m/s)", ylabel="Room left inside the bound (cm)", xlim=(1.4, 3.4), ylim=(min(y.min() - 3, -10), y.max() + 6))
    return fig


def reliability(c):
    fig, ax = plt.subplots(figsize=(3.3, 3.0)); L = R["reliability"]; x = pc(L["level"])
    ax.plot([48, 97], [48, 97], color="#222", lw=.7); ax.annotate("exactly as stated", (67, 66.6), (72, 56), fontsize=7, arrowprops=dict(arrowstyle="-", lw=.6, color="#222"))
    ax.plot(x, mean(L["flexible"]["raw"]), color=c["bad"], ls=DASH, marker="s", ms=5.5, mec="white", mew=.6, label="from training errors")
    ax.plot(x, mean(L["flexible"]["conformal"]), color=c["ok"], marker="o", ms=5.5, mec="white", mew=.6, label="calibrated")
    ax.set(xlabel="Stated probability (%)", ylabel="Stops within the bound (%)", xlim=(48, 98), ylim=(48, 98)); ax.legend(loc="upper left", handlelength=2.8)
    return fig


def law(c):
    from scipy import stats
    fig, ax = plt.subplots(figsize=(W, 2.2)); x = np.linspace(.6, 1, 500)
    for n, ls, xt, yt in ((20, DOT, 75, 3.4), (100, DASH, 82.3, 9), (500, "-", 85.2, 22)):
        k = int(np.ceil((n + 1) * .9 - 1e-9)); ax.plot(100 * x, stats.beta.pdf(x, k, n + 1 - k), color=c["ok"], ls=ls); ax.text(xt, yt, f"{n} stops", fontsize=8, ha="center")
    ax.axvline(90, color="#222", lw=.7); ax.set(yticks=[], xlabel="True coverage of one calibrated 90% bound (%)", xlim=(65, 100), ylim=(0, None)); ax.spines["left"].set_visible(False)
    return fig


def speed(c):
    fig, ax = plt.subplots(figsize=(W, 2.6)); v = R["speed_axis"]
    ax.axhline(90, color="#222", lw=.7); ax.text(2.99, 90.7, "stated: 90%", fontsize=7, ha="right")
    for k, col, ls, lab in (("constant", c["bad"], DASH, "same margin at every speed"), ("groups", c["unk"], DOT, "one margin per speed group"), ("scaled", c["ok"], "-", "margin grows with speed squared")):
        ax.plot(v, pc(R["speed"][k]["curve"]), color=col, ls=ls, label=lab)
    ax.set(xlabel="True start speed (m/s)", ylabel="Stops within the bound (%)", xlim=(1.5, 3), ylim=(65, 100)); ax.legend(loc="lower left", handlelength=2.8)
    return fig


def floor(c):
    fig, ax = plt.subplots(figsize=(W, 2.5)); F = R["floor"]; x = [f["grip"] for f in F["scaled"]]
    ax.axhline(90, color="#222", lw=.7); ax.text(.401, 91.2, "stated: 90%", fontsize=7); ax.axvline(.5, color="#999", lw=.7, ls=DOT); ax.text(.5015, 22, "calibrated here", fontsize=7)
    ax.plot(x, mean([f["all"] for f in F["scaled"]]), color=c["ok"], marker="o", ms=5, mec="white", mew=.6, label="all stops")
    ax.plot(x, pc([f["groups"][2] for f in F["constant"]]), color=c["bad"], ls=DASH, marker="s", ms=5, mec="white", mew=.6, label="fast stops, same margin at every speed")
    ax.set(xlabel="Average grip of the floors in use (friction coefficient)", ylabel="Stops within the bound (%)", ylim=(20, 101)); ax.legend(loc="lower right", bbox_to_anchor=(1, .12), handlelength=2.8)
    return fig


def days(c):
    fig, ax = plt.subplots(figsize=(W, 2.7)); D = R["days"]; ax.axhline(90, color="#222", lw=.7); ax.text(.02, 91, "stated: 90%", fontsize=6.6)
    for key, col, mk, dx, lab in (("pooled", c["bad"], "s", -.09, "all 100 stops"), ("one_per_day", c["ok"], "o", .09, "one random stop per day")):
        P = [(i + dx, d[key]) for i, d in enumerate(D) if key in d]
        for x, d in P: ax.plot([x, x], [100 * d["q05"], 100 * d["q95"]], color=col, lw=2.4 if key == "pooled" else 1.2, alpha=.55 if key == "pooled" else 1, solid_capstyle="butt", zorder=2)
        ax.plot([x for x, _ in P], [100 * d["mean"] for _, d in P], ls="none", marker=mk, color=col, ms=6.5, mec="white", mew=.7, label=lab, zorder=3)
    ax.set_xticks(range(len(D)), [f"{d['days']} × {d['stops']}" for d in D]); ax.set(xlabel="Days × stops per day (always 100 calibration stops)", ylabel="Stops within the bound (%)", ylim=(40, 101), xlim=(-.3, 6.3)); ax.legend(loc="lower right")
    return fig


if __name__ == "__main__": draw_all("ch06", [opener, reliability, law, speed, floor, days])
