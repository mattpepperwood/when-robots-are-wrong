"""Draws every chapter 9 figure from results.json, in colour and in greyscale."""
import json, sys
from pathlib import Path
LAB = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(LAB))
import numpy as np
from rwr import rover as rv, safeset as ss, filters as F
from rwr.figstyle import plt, W, DASH, DOT, draw_all

R = json.loads((LAB / "results/ch09/results.json").read_text())


def ground(ax, x0, x1, lo=-1.62):
    ax.fill_between([x0, x1], lo, rv.CLIFF_Y, color="#dddddd", lw=0, hatch="////", ec="#aaaaaa"); ax.plot([x0, x1], [rv.CLIFF_Y] * 2, color="#222", lw=1.3)


def opener(c):
    O = R["opener"]; fig, axes = plt.subplots(2, 1, figsize=(W, 3.25), sharex=True, gridspec_kw=dict(hspace=.28))
    for ax, k, title in zip(axes, ("none", "filtered"), ("The policy alone", "The same policy, with a filter")):
        P = np.array(O[k]); x1 = P[:, :, 0].max() + .3; ground(ax, -.2, 21); x = np.linspace(0, 21, 400); ax.plot(x, rv.path_y(x), color=c["unk"], lw=3.2, alpha=.45, zorder=1)
        for i in range(P.shape[1]):
            tf = O["t_fell"][i] if k == "none" else -1; q = P[:, i]
            ax.plot(*q.T, color=c["bad"] if tf >= 0 else c["ok"], ls=DASH if tf >= 0 else "-", lw=.9, zorder=3)
            if tf >= 0: ax.plot(*q[-1], "x", color=c["bad"], ms=7, mew=2, zorder=5, clip_on=False)
            if k == "filtered":
                on = np.array(O["changed"])[:, i] == 1; z = np.where(on[:, None], q[:len(on)], np.nan); ax.plot(*z.T, color=c["ink"], lw=3, zorder=4, solid_capstyle="butt")
        ax.set(ylim=(-1.62, 1.35), xlim=(-.2, 21), yticks=[-1, 0, 1], ylabel="Left (m)"); ax.set_title(title, pad=3)
        ax.text(.3, -1.42, "over the edge", fontsize=7, va="center", bbox=dict(fc="white", ec="none", pad=1))
    axes[1].plot([], [], color=c["ink"], lw=3, label="filter changing the turn"); axes[1].legend(loc="upper left", bbox_to_anchor=(.52, 1.24), borderpad=0)
    axes[1].set_xlabel("Forward (m)"); return fig


def distance(c):
    fig, axes = plt.subplots(1, 2, figsize=(W, 2.7), sharey=True, gridspec_kw=dict(wspace=.1)); v = np.linspace(0, 4, 200); s = ss.stop_constant(v, F.BRAKE)
    for ax, k, t in zip(axes, ("distance", "braking"), ("Filter on distance alone", "Filter on braking distance")):
        ax.fill_betweenx(v, s, 3, color=c["band"], lw=0); ax.plot(s, v, color=c["ink"], lw=1.2)
        for kap, ls, m in ((1, "-", "o"), (.1, DASH, "s"), (.03, (0, (6, 1.5, 1, 1.5)), "^"), (.01, DOT, "D")):
            r = next(r for r in R["cruise"] if r["filter"] == k and r["want"] == 3 and r["kappa"] == kap); P = np.array(r["path"]); d, w = np.maximum(P[:, 0], 0), P[:, 1]
            col = c["bad"] if r["crash"] else c["ok"]; ax.plot(d, w, color=col, ls=ls, lw=1.5, label=f"{kap:g}", zorder=3)
            if r["crash"]: ax.plot(0, r["impact"], "X", color=col, ms=8, mec="white", mew=.6, clip_on=False, zorder=6)
        ax.set(xlim=(0, 3), ylim=(0, 3.5), xlabel="Distance to the wall (m)"); ax.set_title(t)
    axes[0].set_ylabel("Speed (m/s)")
    hit = [r["impact"] for r in R["cruise"] if r["filter"] == "distance" and r["want"] == 3 and r["kappa"] in (1, .1, .03)]
    for x, y, s in ((.14, hit[0] + .2, f"{hit[0]:.1f} m/s"), (.14, hit[1] - .26, f"{hit[1]:.1f}"), (.14, hit[2] - .17, f"{hit[2]:.1f}")): axes[0].text(x, y, s, fontsize=7, color=c["bad"], bbox=dict(fc="white" if y > 1 else c["band"], ec="none", pad=.5), zorder=7)
    h = [plt.Line2D([], [], color=c["ink"], ls=l) for l in ("-", DASH, (0, (6, 1.5, 1, 1.5)), DOT)]
    fig.legend(h, ["$\\kappa$ = 1", "0.1", "0.03", "0.01"], loc="lower center", ncol=4, bbox_to_anchor=(.5, -.13), handlelength=3.2); return fig


def rover(c):
    fig, axes = plt.subplots(1, 2, figsize=(W, 2.3), gridspec_kw=dict(wspace=.3, width_ratios=[1.15, 1.2])); ax = axes[0]; r = rv.SPEED / (F.GRIP * rv.TURN_MAX); th = np.radians(50)
    ground(ax, -.45, 1.5); x, y = 0, rv.CLIFF_Y + .62; cx, cy = x + r * np.sin(th), y + r * np.cos(th); a = np.linspace(-np.pi / 2 - th, -np.pi / 2 + .5, 60)
    ax.plot(cx + r * np.cos(a), cy + r * np.sin(a), color=c["ok"], lw=1.8); ax.plot(x, y, "o", color=c["ink"], ms=6); ax.annotate("", (x + .42 * np.cos(th), y - .42 * np.sin(th)), (x, y), arrowprops=dict(arrowstyle="-|>", color=c["ink"], lw=1.2, shrinkA=0, shrinkB=0))
    low = cy - r; ax.plot([x, cx + .75], [low, low], color=c["unk"], ls=DOT, lw=1); ax.plot([x, x + .5], [y, y], color=c["unk"], ls=DOT, lw=1)
    ax.annotate("", (-.12, low), (-.12, y), arrowprops=dict(arrowstyle="<->", lw=.8, shrinkA=0, shrinkB=0)); ax.text(-.17, (y + low) / 2, "drop", ha="right", va="center", fontsize=7.5)
    ax.annotate("", (cx + .62, rv.CLIFF_Y), (cx + .62, low), arrowprops=dict(arrowstyle="<->", lw=.8, shrinkA=0, shrinkB=0)); ax.text(cx + .67, (rv.CLIFF_Y + low) / 2, "h", fontsize=9, va="center", style="italic")
    ax.text(.3, y - .15, "$\\theta$", fontsize=9); ax.set(xlim=(-.42, 1.38), ylim=(-1.5, -.2), aspect="equal", xticks=[], yticks=[]); ax.set_title("The room it needs"); [ax.spines[k].set_visible(False) for k in ("left", "bottom")]
    ax = axes[1]; ground(ax, 0, 4.4, -1.45); ax.plot([0, 4.4], [rv.CLIFF_Y + .05] * 2, color=c["unk"], ls=DOT, lw=1)
    for q, ls, col in zip(R["turning"], ("-", DASH, (0, (6, 1.5, 1, 1.5)), DOT), (c["ink"], c["ok"], c["ok"], c["ok"])):
        P = np.array(q["path"]); ax.plot(*P.T, ls=ls, color=col, lw=1.5, label=f"$\\kappa$ = {q['kappa']:g}")
    ax.legend(loc="upper right", handlelength=2.8); ax.set(xlim=(0, 4.4), ylim=(-1.45, .4), xlabel="Forward (m)", ylabel="Left (m)"); ax.set_title("Told to drive straight on"); return fig


def limits(c):
    M = R["limits"]; fig, axes = plt.subplots(1, 2, figsize=(W, 2.2), sharey=True, gridspec_kw=dict(wspace=.12)); ax = axes[0]; x = [r["mu"] for r in M["floor"]]
    for k, ls, m, col, lab in (("one", DASH, "X", c["bad"], "$\\kappa$ = 1"), ("tenth", DOT, "^", c["unk"], "$\\kappa$ = 0.1"), ("weak", "-", "o", c["ok"], "built for grip 0.30")):
        ax.plot(x, [100 * r[k]["crash"] for r in M["floor"]], ls=ls, marker=m, ms=4, markevery=2, color=col, label=lab, clip_on=False)
    ax.axvline(F.BRAKE / 9.81, color=c["ink"], lw=.8); ax.text(F.BRAKE / 9.81 + .004, 75, "grip the\nfilter assumes", fontsize=7, va="center"); ax.legend(loc="upper center", bbox_to_anchor=(.5, -.2), handlelength=2.6)
    ax.set(xlabel="Grip of the floor (friction)", ylabel="Trials that crash (%)", ylim=(-2, 102)); ax.set_title("A worse floor"); ax = axes[1]; x = [r["ms"] for r in M["late"]]
    for k, ls, m, col, lab in (("one", DASH, "X", c["bad"], "$\\kappa$ = 1"), ("tenth", DOT, "^", c["unk"], "$\\kappa$ = 0.1"), ("repair", "-", "o", c["ok"], "reading rolled forward")):
        ax.plot(x, [100 * r[k]["crash"] for r in M["late"]], ls=ls, marker=m, ms=4, color=col, label=lab, clip_on=False)
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.2), handlelength=2.6); ax.set(xlabel="Age of the reading (ms)"); ax.set_title("A late reading"); return fig


if __name__ == "__main__":
    draw_all("ch09", (opener, distance, rover, limits))
