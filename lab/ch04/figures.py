"""Draws every chapter 4 figure from results.json, in colour and in greyscale."""
import json, sys
from pathlib import Path
import numpy as np
LAB = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(LAB))
from rwr.figstyle import W, DASH, DOT, HATCH_BAD, draw_all, plt
R = json.loads((LAB / "results/ch04/results.json").read_text())
pc = lambda x: 100 * np.array(x)


def opener(c):
    O = R["opener"]; p = 100 * R["parts"]["B"]["real"]
    fig, ax = plt.subplots(figsize=(W, 2.9)); y = np.arange(5)[::-1] + 1.4
    ax.axvline(p, color="#222", lw=1.2, ls=DOT); ax.text(p + 1, 5.75, "failure rate on the stand-in floor", fontsize=7.5, va="center")
    for yi, n, k, (lo, hi) in zip(y, O["n"], O["k"], O["ci"]):
        ax.plot([100 * lo, 100 * hi], [yi, yi], color=c["bad"], lw=5, solid_capstyle="butt"); ax.plot(100 * k / n, yi, "s", color=c["bad"], ms=6.5, mec="white", mew=1)
    lo, hi = O["real_ci"][0]; ax.plot([100 * lo, 100 * hi], [0, 0], color=c["ok"], lw=5, solid_capstyle="butt"); ax.plot(100 * O["real_k"] / O["real_n"], 0, "o", color=c["ok"], ms=8, mec="white", mew=1)
    ax.axhline(.7, color="#ccc", lw=.7); ax.set_yticks([*y, 0], [f"{n:,}".replace(",", " ") + " simulated" for n in O["n"]] + ["50 on the floor"]); ax.tick_params(left=False); ax.spines["left"].set_visible(False)
    ax.set(xlabel="Failure rate (%), with 95% interval", xlim=(0, 70), ylim=(-.5, 6.1))
    return fig


def ranking(c):
    K = R["ranking"]; fig, ax = plt.subplots(figsize=(3.7, 3.3)); s, r, k = pc(K["sim"]), pc(K["real"]), np.array(K["kind"])
    ax.plot([0, 70], [0, 70], color="#222", lw=.7); ax.text(20.5, 14.5, "simulator is right", fontsize=7, rotation=20, rotation_mode="anchor")
    for kind, col, mk, lab in (("curve", c["bad"], "s", "curve"), ("line", c["unk"], "^", "straight line"), ("fixed", c["ok"], "o", "fixed distance")):
        ax.scatter(s[k == kind], r[k == kind], s=34, color=col, marker=mk, ec="white", lw=.6, zorder=3, label=lab)
    for nm, dx, dy in (("A", 1, .5), ("B", -1.9, 1.2), ("C", 1, -2.5), ("F", 1, -2.5)):
        i = K["name"].index(nm); ax.text(s[i] + dx, r[i] + dy, nm, fontsize=8.5, fontweight="bold")
    ax.set(xlabel="Failure rate in the simulator (%)", ylabel="Failure rate on the floor (%)", xlim=(0, 30), ylim=(0, 74)); ax.legend(loc="lower right", handletextpad=.2, bbox_to_anchor=(1.32, .0))
    return fig


def flip(c):
    fig, axes = plt.subplots(1, 3, figsize=(W, 2.3), sharey=True, gridspec_kw=dict(wspace=.12))
    for ax, k, lab, mult, here in zip(axes, ("grip", "delay", "noise"), ("Average grip", "Braking delay (ms)", "Sensor error (%)"), (1, 1000, 100), (("sim", "real"),) * 3):
        F = R["flip"][k]; x = mult * np.array(F["x"]); w = R["worlds"]
        ax.plot(x, pc(F["B"]), color=c["bad"], ls=DASH, label="policy B"); ax.plot(x, pc(F["F"]), color=c["ok"], label="policy F")
        ax.axvline(mult * w["sim"][k], color="#999", lw=.8, ls=DOT); ax.axvline(mult * w["real"][k], color="#222", lw=.8)
        ax.set(xlabel=lab, ylim=(0, 48), xlim=(x.min(), x.max()))
    axes[0].invert_xaxis(); axes[0].set_ylabel("Failure rate (%)"); fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=2, bbox_to_anchor=(.5, 1.02), handlelength=2.8)
    axes[2].text(5.3, 45, "simulator", fontsize=7, rotation=90, va="top", ha="left", color="#555"); axes[2].text(7.3, 45, "floor", fontsize=7, rotation=90, va="top", ha="left")
    return fig


def combine(c):
    C = R["combine"]; n = [int(k) for k in C]
    fig, (a, b) = plt.subplots(1, 2, figsize=(W, 2.5), gridspec_kw=dict(wspace=.34))
    for k, col, ls, mk, lab in (("wilson", c["unk"], DOT, "^", "real trials only"), ("tuned", c["bad"], DASH, "s", "with this simulator"), ("perfect", c["ok"], "-", "o", "with a perfect one")):
        a.plot(n, pc([C[str(i)][k]["value"] for i in n]), color=col, ls=ls, marker=mk, ms=5, mec="white", mew=.6)
        b.plot(n, pc([C[str(i)][k]["width"] for i in n]), color=col, ls=ls, marker=mk, ms=5, mec="white", mew=.6, label=lab)
    a.axhline(95, color="#222", lw=.7); a.set(ylabel="Intervals with the truth (%)", ylim=(85, 100)); a.set_title("Coverage"); b.set(ylabel="Average width (points)", ylim=(0, 58)); b.set_title("Width"); b.legend(loc="upper right", handlelength=2.6)
    for ax in (a, b): ax.set_xscale("log"); ax.set_xticks(n, [str(i) for i in n]); ax.minorticks_off(); ax.set_xlabel("Real trials")
    return fig


def random(c):
    X = R["random"]; P = R["parts"]["B"]; h, e = np.histogram(pc(X["B"]), np.arange(0, 95, 5))
    fig, ax = plt.subplots(figsize=(W, 2.3)); ax.bar(e[:-1], h, 5, align="edge", color="#d5d5d5", ec="white", lw=.8)
    top = h.max()
    for x, lab, ls, ha, dx in ((100 * P["sim"], "original simulator", DOT, "left", 1), (100 * P["real"], "stand-in floor", "-", "left", 1)):
        ax.axvline(x, color="#222", lw=1.3, ls=ls); ax.text(x + dx, top * 1.07, lab, fontsize=7.5, ha=ha)
    ax.set(xlabel="Failure rate of policy B in a randomised simulator (%)", ylabel="Simulators", xlim=(0, 85), ylim=(0, top * 1.17))
    return fig


if __name__ == "__main__": draw_all("ch04", [opener, ranking, flip, combine, random])
