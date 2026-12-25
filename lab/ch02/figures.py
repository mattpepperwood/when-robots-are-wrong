"""Draws every chapter 2 figure from results.json, in colour and in greyscale."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("pdf")
import matplotlib.pyplot as plt
import numpy as np

LAB = Path(__file__).resolve().parents[1]
R = json.loads((LAB / "results/ch02/results.json").read_text())
W = 5.1
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "font.size": 8,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .6, "axes.edgecolor": "#777", "xtick.color": "#444",
    "ytick.color": "#444", "axes.labelcolor": "#222", "text.color": "#222", "pdf.fonttype": 42, "lines.linewidth": 1.6})
PAL = {"colour": dict(ok="#1F5FA8", bad="#D9660A", unk="#8a8a8a", band="#e4ecf6"),
       "grey": dict(ok="#333333", bad="#7a7a7a", unk="#a5a5a5", band="#ececec")}


def opener(c):
    fig, axes = plt.subplots(2, 1, figsize=(W, 3.5), sharex=True, gridspec_kw=dict(hspace=.34))
    for ax, day in zip(axes, ("good", "bad")):
        D = R["opener"][day]; d = np.array(D["d"]); y = np.arange(len(d))[::-1]
        ax.axvspan(-.42, 0, color="#dddddd", lw=0, hatch="////", ec="#bbb")
        ax.axvline(0, color="#222", lw=1.4)
        for yi, di in zip(y, d):
            ax.plot([1.1, max(di, 0)], [yi, yi], color="#cfcfcf", lw=.9, zorder=1)
        s = d >= 0
        ax.scatter(d[s], y[s], s=30, color=c["ok"], ec="white", lw=.7, zorder=3)
        ax.scatter(np.full((~s).sum(), -.05), y[~s], s=58, marker="X", color="#111" if c is PAL["grey"] else c["bad"], ec="white", lw=.7, zorder=3)
        k = int((~s).sum())
        ax.set_title(f"{'Monday' if day == 'good' else 'Tuesday'}: {k} crash{'es' if k != 1 else ''} in {len(d)} trials", loc="left", fontsize=9, fontweight="bold")
        ax.set(yticks=[], xlim=(1.1, -.42), ylim=(-.8, len(d) - .2)); ax.spines["left"].set_visible(False)
    axes[1].set_xticks([1, .8, .6, .4, .2, 0])
    axes[0].text(-.21, 4.5, "wall", ha="center", va="center", rotation=90, fontsize=8, bbox=dict(fc="white", ec="none", pad=1.5))
    axes[1].set_xlabel("Distance to the wall when the cart stops (m)")
    return fig


def exact(c):
    fig, axes = plt.subplots(1, 2, figsize=(W, 2.35), sharey=True, gridspec_kw=dict(wspace=.12))
    E = R["exact"]; p = 100 * np.array(E["p"])
    for ax, n in zip(axes, (10, 50)):
        ax.axhline(95, color="#222", lw=.7)
        ax.plot(p, 100 * np.array(E[f"wald_{n}"]), color=c["bad"], ls=(0, (4, 1.6)), label="textbook (Wald)")
        ax.plot(p, 100 * np.array(E[f"wilson_{n}"]), color=c["ok"], label="Wilson")
        ax.set_title(f"{n} trials", loc="left", fontsize=8.5, fontweight="bold")
        ax.set(xlabel="True failure rate (%)", ylim=(50, 101), xlim=(0, 50))
    axes[0].set_ylabel("Intervals containing the truth (%)")
    axes[1].legend(frameon=False, loc="lower right", handlelength=2.6)
    return fig


def friction(c):
    C = R["cart"]; mu = np.array(C["mu"])
    from scipy import stats
    fig, (a, b) = plt.subplots(2, 1, figsize=(W, 2.9), sharex=True, gridspec_kw=dict(height_ratios=[1, 1.7], hspace=.28))
    x = np.linspace(.32, .68, 300)
    a.fill_between(x, stats.norm.pdf(x, .5, .055), color=c["unk"], alpha=.35, lw=0); a.plot(x, stats.norm.pdf(x, .5, .055), color=c["unk"], lw=1.2)
    a.set(yticks=[], ylim=(0, 8)); a.spines["left"].set_visible(False)
    a.set_title("How often each kind of day occurs", loc="left", fontsize=8.5, fontweight="bold")
    b.plot(mu, 100 * np.array(C["pf"]), color="#222")
    b.axhline(100 * C["p"], color=c["ok"], lw=1.1, ls=(0, (1, 1.2)))
    b.text(.655, 100 * C["p"] + 2, "average over all days", ha="right", fontsize=7.5)
    b.set_title("Failure rate on that day", loc="left", fontsize=8.5, fontweight="bold")
    b.set(xlabel="Floor grip on the day (friction coefficient)", ylabel="Failure rate (%)", ylim=(0, 100), xlim=(.34, .66))
    return fig


def sessions(c):
    D = R["designs"]; x = np.arange(len(D))
    fig, ax = plt.subplots(figsize=(W, 2.8))
    ax.axhline(95, color="#222", lw=.7); ax.text(-.35, 96.2, "promised: 95%", fontsize=7, ha="left")
    for key, col, mk, ls, lab in (("session_t", c["unk"], "^", (0, (1, 1.2)), "t interval across days"),
                                  ("wilson", c["bad"], "s", (0, (4, 1.6)), "Wilson, ignoring days"),
                                  ("session_wilson", c["ok"], "o", "-", "Wilson on effective trials")):
        pts = [(i, 100 * d[key]["value"]) for i, d in enumerate(D) if key in d]
        ax.plot(*zip(*pts), color=col, marker=mk, ls=ls, ms=6, mec="white", mew=.7, label=lab)
    ax.set_xticks(x, [f"{d['S']} × {d['m']}" for d in D])
    ax.set(xlabel="Days × trials per day (always 50 trials)", ylabel="Intervals containing the truth (%)", ylim=(35, 103), xlim=(-.4, 5.3))
    ax.legend(frameon=False, loc="lower right", handlelength=2.8)
    return fig


def neff(c):
    rho = R["cart"]["icc"]; m = np.arange(1, 51)
    fig, ax = plt.subplots(figsize=(W, 2.5))
    for S, ls in ((5, "-"), (10, (0, (5, 1.6))), (20, (0, (1, 1.2)))):
        y = S * m / (1 + (m - 1) * rho)
        ax.plot(m, y, color=c["ok"], ls=ls); ax.text(50.8, y[-1], f"{S} days", va="center", fontsize=8)
    ax.set(xlabel="Trials per day", ylabel="Effective trials", xlim=(0, 56), ylim=(0, 78)); ax.set_xticks([1, 10, 20, 30, 40, 50])
    return fig


for mode, c in PAL.items():
    out = LAB.parent / "tex/figures" / mode; out.mkdir(parents=True, exist_ok=True)
    for f in (opener, exact, friction, sessions, neff):
        fig = f(c); fig.savefig(out / f"ch02-{f.__name__}.pdf", bbox_inches="tight", pad_inches=.03, metadata={"CreationDate": None}); plt.close(fig)
