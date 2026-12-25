"""Draws every chapter 11 figure from results.json, in colour and in greyscale."""
import json, sys
from pathlib import Path
LAB = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(LAB))
import numpy as np
from rwr import rover as rv
from rwr.figstyle import plt, W, DASH, DOT, HATCH_BAD, HATCH_UNK, draw_all

R = json.loads((LAB / "results/ch11/results.json").read_text())
WORD = dict(bias="offset", drift="drift", freeze="freeze", shove="shove", spin="spin", grip="grip")


def opener(c):
    T = R["opener"]["trips"]; fig, axes = plt.subplots(3, 1, figsize=(W, 4.0), sharex=True, gridspec_kw=dict(hspace=.3))
    x0 = min(t["path"][0][0] for t in T) - .2; x1 = max(t["rest"][0] for t in T) + 1.2
    for ax, t, name in zip(axes, T, ("Wrong reading alone", "Shove alone", "Both")):
        ax.fill_between([x0, x1], -1.62, rv.CLIFF_Y, color="#dddddd", lw=0, hatch="////", ec="#aaaaaa"); ax.plot([x0, x1], [rv.CLIFF_Y] * 2, color="#222", lw=1.3)
        x = np.linspace(x0, x1, 300); ax.plot(x, rv.path_y(x), color=c["unk"], lw=3.2, alpha=.45, zorder=1)
        P, Q = np.array(t["path"]), np.array(t["read"]); col = c["bad"] if t["fail"] else c["ok"]
        if name != "Shove alone": ax.plot(*Q.T, color=c["ink"], lw=1, ls=DOT, zorder=4)
        ax.plot(*np.r_[P, [t["rest"]]].T, color=col, ls=DASH if t["fail"] else "-", lw=1.8, zorder=3); ax.plot(*P[0], "o", color=col, ms=4)
        ax.plot(*t["rest"], "X" if t["fail"] else "s", color=col, ms=9 if t["fail"] else 6, mec="white", mew=.6, zorder=6)
        ax.set(ylim=(-1.62, .95), xlim=(x0, x1), yticks=[-1, 0], ylabel="Left (m)"); ax.set_title(f"{name}: {'over the edge' if t['fail'] else 'the brake stops it' if t['stopped'] else 'no harm done'}", pad=3)
    h = [plt.Line2D([], [], color=c["unk"], lw=3.2, alpha=.45), plt.Line2D([], [], color=c["ink"], ls=DOT, lw=1), plt.Line2D([], [], color=c["ok"], lw=1.8)]
    axes[2].set_xlabel("Forward (m)"); fig.legend(h, ["path", "where the rover thinks it is", "where it is"], loc="lower center", ncol=3, bbox_to_anchor=(.5, -.06)); return fig


def pairs(c):
    F = list(WORD); A = np.full((6, 6), np.nan)
    for s in R["singles"]: A[F.index(s["name"]), F.index(s["name"])] = s["fails"] / s["trips"]
    for p in R["pairs"]: i, j = (F.index(k) for k in p["pair"]); A[j, i] = p["fails"] / p["trips"]
    fig, ax = plt.subplots(figsize=(W, 2.7))
    for i in range(6):
        for j in range(i + 1):
            v = A[i, j]; hot = v >= .05
            ax.add_patch(plt.Rectangle((j - .5, i - .5), 1, 1, fc=c["badband"] if hot else c["band"], ec="white", lw=2, hatch=HATCH_BAD if hot else None))
            if hot: ax.add_patch(plt.Rectangle((j - .5, i - .5), 1, 1, fc="none", ec=c["bad"], lw=1.4, zorder=3))
            ax.text(j, i, "0" if v == 0 else f"{100 * v:.1f}%" if v < .1 else f"{100 * v:.0f}%", ha="center", va="center", fontsize=8.5, fontweight="bold" if hot else "normal", bbox=dict(fc=c["badband"] if hot else c["band"], ec="none", pad=1), zorder=4)
    ax.set(xlim=(-.5, 5.5), ylim=(5.5, -.5), xticks=range(6), yticks=range(6)); ax.set_xticklabels(WORD.values()); ax.set_yticklabels(WORD.values()); ax.tick_params(length=0)
    [ax.spines[k].set_visible(False) for k in ax.spines]; ax.text(3.0, .55, "on the diagonal: one ingredient alone,\nat its worst\n\nbelow: two at once, both at their worst", fontsize=8, va="center"); return fig


def hunt(c):
    H = R["hunts"][0]["rounds"]; fig = plt.figure(figsize=(W, 2.6)); g = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.05], wspace=.42)
    for k, (i, t) in enumerate(((0, "Round 1"), (len(H) - 1, f"Round {len(H)}"))):
        ax = fig.add_subplot(g[k]); z, f = np.array(H[i]["z"]), np.array(H[i]["fail"]).astype(bool)
        ax.plot(z[~f, 0], z[~f, 1], "o", ms=2, color=c["ok"], alpha=.45, mew=0); ax.plot(z[f, 0], z[f, 1], "x", ms=4, color=c["bad"], mew=1.1)
        ax.set(xlim=(-4, 5), ylim=(-4, 5), xticks=[-2, 0, 2, 4], yticks=[-2, 0, 2, 4], xlabel="Offset ($\\xi$)"); ax.set_title(t)
        if k == 0: ax.set_ylabel("Shove ($\\xi$)", labelpad=0)
    ax = fig.add_subplot(g[2]); x = np.arange(len(H)) + 1; ax.bar(x, [100 * r["hit"] for r in H], color=c["bad"], width=.6); ax.axhline(100 * R["brute"]["p"], color=c["ink"], lw=1.2, ls=DOT)
    ax.set(xticks=x, xlabel="Round", ylabel="Samples that fail (%)"); ax.set_title("Hit rate"); return fig


def estimates(c):
    H, B = R["hunts"], R["brute"]; fig, axes = plt.subplots(1, 2, figsize=(W, 2.5), sharey=True, gridspec_kw=dict(wspace=.08))
    for ax, k, t, col, m in zip(axes, ("one", "pairs"), ("Sampler left by the hunt", "One sampler per bad pair"), (c["bad"], c["ok"]), ("X", "o")):
        ax.axhspan(100 * B["lo"], 100 * B["hi"], color="#dddddd", lw=0); ax.axhline(100 * B["p"], color=c["ink"], lw=1)
        for i, h in enumerate(H): p, e = 100 * h[k]["p"], 196 * h[k]["se"]; ax.plot([i + 1] * 2, [max(p - e, 0), p + e], color=col, lw=1.3); ax.plot(i + 1, p, m, color=col, ms=5.5, mec="white", mew=.5)
        ax.set(xlabel="Repetition", xticks=range(1, len(H) + 1), ylim=(0, None)); ax.set_title(t)
    axes[0].set_ylabel("Estimated failure rate (%)"); return fig


def groups(c):
    keys = (("bias+shove", "offset and shove"), ("bias+spin", "offset and spin"), ("shove+spin", "shove and spin"), ("bias+shove+spin", "all three needed"), ("none", "no single one needed"), (None, "other")); h = R["hunts"][0]
    sets = (("Everyday trips", R["brute"]["causes"], c["ink"], None), ("First hunt", h["causes"], c["bad"], HATCH_BAD), ("Hunt after the fix", h["second"]["causes"], c["ok"], HATCH_UNK))
    fig, ax = plt.subplots(figsize=(W, 2.6)); y = np.arange(len(keys))
    for j, (lab, q, col, hatch) in enumerate(sets):
        n = max(sum(q.values()), 1); v = [100 * (q.get(k, 0) if k else sum(x for a, x in q.items() if a not in [b[0] for b in keys])) / n for k, _ in keys]
        ax.barh(y + (j - 1) * .27, v, .25, fc="white" if hatch else col, ec=col, hatch=hatch, lw=1, label=f"{lab} ({n} failures)")
    ax.set(yticks=y, xlabel="Share of the failures (%)"); ax.set_yticklabels([k[1] for k in keys]); ax.invert_yaxis(); ax.legend(loc="lower right"); ax.tick_params(axis="y", length=0); return fig


if __name__ == "__main__":
    draw_all("ch11", (opener, pairs, hunt, estimates, groups))
