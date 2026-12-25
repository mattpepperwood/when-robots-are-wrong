"""Draws every chapter 3 figure from results.json, in colour and in greyscale."""
import json, sys
from pathlib import Path
import numpy as np
LAB = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(LAB))
from rwr.figstyle import W, DASH, DOT, draw_all, plt
R = json.loads((LAB / "results/ch03/results.json").read_text())
pc = lambda x: 100 * np.array(x)


def opener(c):
    fig, axes = plt.subplots(1, 2, figsize=(W, 3.1), sharey=True, gridspec_kw=dict(wspace=.08))
    O = R["opener"]; a = np.array(O["A"])
    for ax, key, title in zip(axes, ("B_other", "B_same"), ("Separate days", "Same day, same start speed")):
        b = np.array(O[key])
        ax.axhspan(-.30, 0, color="#dddddd", lw=0); ax.axhline(0, color="#222", lw=1.4)
        g = np.random.default_rng(1); j = g.uniform(-.09, .09, 12)
        if key == "B_same":
            j *= 0
            for x, y in zip(b, a): ax.plot([0, 1], [x, y], color="#777", lw=.9, zorder=1)
        for x, y, col, mk in ((0, b, c["bad"], "s"), (1, a, c["ok"], "o")):
            s = y >= 0
            ax.scatter(x + j[s], y[s], s=28, color=col, marker=mk, ec="white", lw=.6, zorder=3)
            ax.scatter(x + j[~s], y[~s], s=52, color="#111" if c["mode"] == "grey" else col, marker="X", ec="white", lw=.6, zorder=3)
        ax.set_title(title); ax.set_xticks([0, 1], ["Policy B", "Policy A"]); ax.set(xlim=(-.45, 1.45), ylim=(-.27, .43))
    axes[0].set_ylabel("Distance to the wall at the end (m)"); axes[1].tick_params(left=False)
    axes[0].text(1.4, -.03, "reached the wall", ha="right", va="top", fontsize=7.5)
    return fig


def power(c):
    P = R["power"]; n = P["n"]; T = P["by_cm"]["5"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(W, 2.5), gridspec_kw=dict(wspace=.3, width_ratios=[1.45, 1]))
    for key, col, ls, mk in (("separate", c["bad"], DASH, "s"), ("paired", c["ok"], "-", "o")):
        a.plot(n, pc([x[0] for x in T[key]]), color=col, ls=ls, marker=mk, ms=4.5, mec="white", mew=.5, label=key + (" days" if key == "separate" else " trials"))
        b.plot(n, pc(R["size"][key]), color=col, ls=ls, marker=mk, ms=4.5, mec="white", mew=.5)
    a.axhline(80, color="#222", lw=.7); a.text(11, 82, "80%", fontsize=7); b.axhline(5, color="#222", lw=.7); b.text(11, 5.2, "allowed: 5%", fontsize=7)
    a.set(ylabel="Tests that find A better (%)", ylim=(0, 102)); a.set_title("A really is better"); a.legend(loc="upper left", bbox_to_anchor=(-.01, .78), handlelength=2.6)
    b.set(ylabel="Tests that claim a difference (%)", ylim=(0, 10)); b.set_title("No true difference")
    for ax in (a, b):
        ax.set_xscale("log"); ax.set_xticks([10, 100, 1000], ["10", "100", "1000"]); ax.set_xlabel("Trials of each policy")
    return fig


def peeking(c):
    K = R["peek"]
    fig, ax = plt.subplots(figsize=(W, 2.6)); ax.axhline(5, color="#222", lw=.7); ax.text(995, 5.4, "allowed: 5%", fontsize=7, ha="right")
    for key, col, ls, lab in (("naive", c["bad"], DASH, "exact test, checked after every pair"), ("once", c["unk"], DOT, "exact test, checked once at the end"), ("bet", c["ok"], "-", "betting test, checked after every pair")):
        ax.plot(K["n"], pc(K[key]), color=col, ls=ls, label=lab)
    ax.set(xlabel="Pairs tested so far", ylabel="False winners declared (%)", xlim=(0, 1000), ylim=(0, 25)); ax.legend(loc="upper left", handlelength=2.8)
    return fig


def wealth(c):
    fig, axes = plt.subplots(1, 2, figsize=(W, 2.6), sharey=True, gridspec_kw=dict(wspace=.1))
    x = np.arange(1, 401)
    for ax, L, t in zip(axes, (R["peek"]["null_log"], R["wealth"]["real_log"]), ("C against B: no true difference", "A against B: A is better")):
        for y, ls in zip(L, ("-", DASH, DOT, (0, (6, 1.5, 1, 1.5)))): ax.plot(x, np.exp(y), color=c["ok"], ls=ls, lw=1.2)
        ax.axhline(20, color="#222", lw=.8); ax.axhline(1, color="#bbb", lw=.6); ax.set_yscale("log")
        ax.set_title(t); ax.set(xlabel="Pairs tested so far", xlim=(0, 400), ylim=(.02, 5e4))
    axes[0].text(8, 26, "declare a winner at 20", fontsize=7); axes[0].set_ylabel("Wealth (starts at 1)")
    axes[0].set_yticks([.1, 1, 10, 100, 1000, 10000], ["0.1", "1", "10", "100", "1000", "10 000"])
    return fig


def training(c):
    D = R["training_dots"]; T = R["training"]["10"]
    fig, ax = plt.subplots(figsize=(W, 2.3)); g = np.random.default_rng(2)
    for y, (k, lab, col, mk) in enumerate((("early", "Curve, earlier\ndemonstrator", c["ok"], "o"), ("physics", "Physics shape", c["unk"], "^"), ("curve", "Curve", c["bad"], "s"))):
        ax.scatter(pc(D[k]), y + g.uniform(-.2, .2, len(D[k])), s=15, color=col, marker=mk, ec="white", lw=.4, zorder=3)
        ax.plot([100 * T[k]["mean"]] * 2, [y - .36, y + .36], color="#111", lw=1.6, zorder=4)
        ax.text(-.4, y, lab, ha="right", va="center", fontsize=8)
    ax.set(yticks=[], xlabel="True failure rate of one trained policy (%)", ylim=(-.5, 2.5), xlim=(0, None)); ax.spines["left"].set_visible(False)
    return fig


if __name__ == "__main__": draw_all("ch03", [opener, power, peeking, wealth, training])
