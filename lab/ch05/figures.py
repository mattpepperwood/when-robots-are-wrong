"""Draws every chapter 5 figure from results.json."""
import json, sys
from pathlib import Path
import numpy as np
LAB = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(LAB))
from rwr.figstyle import DASH, DOT, HATCH_BAD, W, draw_all, plt
R = json.loads((LAB / "results/ch05/results.json").read_text())
A = lambda x: np.array(x)


def opener(c):
    Q = R["rover"]; fig, axes = plt.subplots(3, 1, figsize=(W, 4.15), sharex=True, gridspec_kw=dict(hspace=.38))
    side = A(Q["side"])
    for ax, (paths, title) in zip(axes, ((A(Q["demos"]), "The demonstrators: half pass left, half pass right"),
            (A(Q["paths"]["average"]), "A policy that learned their average"), (A(Q["paths"]["commit"]), "A policy that picks one side"))):
        hit = np.hypot(paths[-1, :, 0], paths[-1, :, 1]) < .36
        for i in range(paths.shape[1]):
            ax.plot(paths[:, i, 0], paths[:, i, 1], color=c["bad"] if hit[i] else c["unk"] if ax is axes[0] else c["ok"], lw=.7, ls=DASH if hit[i] else "-", alpha=.75)
        ax.add_patch(plt.Circle((0, 0), .2, fc="#444", ec="none", zorder=4))
        ax.plot(*paths[-1][hit].T, ls="", marker="x", ms=5, mew=1.3, color="#111" if c["mode"] == "grey" else c["bad"], zorder=5)
        n = int(hit.sum()); ax.set_title(title + ("" if ax is axes[0] else f": {n or 'none'} of {len(hit)} hit the post"))
        ax.set(aspect="equal", xlim=(-3.05, 3.05), ylim=(-.98, .98), yticks=[-.5, 0, .5])
    axes[1].set_ylabel("Sideways position (m)"); axes[2].set_xlabel("Forward position (m)")
    return fig


def gear(c):
    E = {k: A(v) for k, v in R["example"].items()}; u = E["grid"]
    fig, (a, b) = plt.subplots(2, 1, figsize=(W, 4.1), sharex=True, gridspec_kw=dict(height_ratios=[2.1, 1], hspace=.25))
    tot = np.hypot(E["sd_n"], E["sd_e"])
    a.axvspan(.1, .6, color="#f3f3f3", lw=0)
    a.fill_between(u, E["mean"] - 2 * tot, E["mean"] + 2 * tot, color=c["band"], lw=0, label="noise and ignorance together")
    a.fill_between(u, E["mean"] - 2 * E["sd_e"], E["mean"] + 2 * E["sd_e"], color=c["ok"], alpha=.45, lw=0, label="ignorance alone")
    a.plot(E["u"], E["y"], ".", ms=3, color=c["ink"], alpha=.6); a.plot(u, E["mean"], color=c["ok"], label="ensemble average")
    s = (u > .08) & (u < .62); a.plot(u[s], E["worn"][s], color=c["bad"], ls=DASH, label="the gear, if a tooth is worn")
    a.plot(u, E["sound"], color=c["ink"], lw=.9, ls=DOT, label="the gear, if sound")
    a.legend(loc="upper left", fontsize=7.5); a.set_ylabel("Turn rate (rad/s)"); a.text(.35, -1.45, "nothing logged here", ha="center", fontsize=7.5); a.set_ylim(-1.75, 1.95)
    a.set_title("What the ensemble believes")
    b.axvspan(.1, .6, color="#f3f3f3", lw=0)
    b.plot(u, E["sd_n"], color=c["unk"], ls=DASH); b.plot(u, E["sd_e"], color=c["ok"])
    b.text(-.98, E["sd_n"][0] + .02, "noise", fontsize=7.5); b.text(-.98, -.001, "ignorance", fontsize=7.5, va="top"); b.set_ylim(-.035, None)
    b.set(xlabel="Steering command", ylabel="Std. dev. (rad/s)", xlim=(-1, 1)); b.set_title("How it divides its doubt")
    return fig


def coverage(c):
    B = R["gear"]["by_u"]; u = A(B["u"]); D = R["more_data"]; n = [d["n"] for d in D]
    fig, (a, b) = plt.subplots(1, 2, figsize=(W, 2.5), gridspec_kw=dict(wspace=.36, width_ratios=[1.15, 1]))
    a.axvspan(.1, .6, color="#f0f0f0", lw=0); a.axhline(95, color=c["ink"], lw=.6)
    a.plot(u, 100 * A(B["worn"]), color=c["bad"], ls=DASH, label="gear with a worn tooth"); a.plot(u, 100 * A(B["sound"]), color=c["ok"], label="sound gear")
    a.set(xlabel="Steering command", ylabel="Truth within two σ$_e$ (%)", ylim=(-3, 103), xlim=(-1, 1)); a.text(-.93, 78, "sound gear", fontsize=7.5); a.text(.14, 30, "worn tooth", fontsize=7.5, ha="right")
    a.set_title("Is the doubt honest?")
    for k, col, ls, mk, lab in (("sd_n", c["unk"], DASH, "^", "noise"), ("sd_e_hole", c["ok"], "-", "o", "ignorance, in the hole"), ("sd_e_data", c["ok"], DOT, "s", "ignorance, near data")):
        b.loglog(n, [d[k] for d in D], color=col, ls=ls, marker=mk, ms=5, mec="white", mew=.6, label=lab)
    b.set(xlabel="Logged commands", ylabel="Std. dev. (rad/s)", ylim=(.0018, .4)); b.set_xticks([30, 300, 3000], ["30", "300", "3000"]); b.minorticks_off()
    b.legend(loc="lower left", fontsize=7, handlelength=2.6); b.set_title("What more data buys")
    return fig


FAM = (("constant", "bad", DASH, "s"), ("quadratic", "ok", "-", "o"), ("network", "unk", DOT, "^"))


def cart(c):
    C = R["cart"]; F = C["first"]; V = A(F["V"])
    fig, (a, b) = plt.subplots(1, 2, figsize=(W, 2.65), gridspec_kw=dict(wspace=.34))
    a.axvspan(2, 3, color="#f0f0f0", lw=0); a.plot(F["v"], F["y"], ".", ms=3, color=c["ink"], alpha=.6)
    for k, col, ls, mk in FAM:
        m, s = A(F["fit"][k]["mean"]), A(F["fit"][k]["sd"])
        a.fill_between(V, m - 2 * s, m + 2 * s, color=c[col], alpha=.22, lw=0); a.plot(V, m, color=c[col], ls=ls, label=k)
    a.plot(V, F["truth"], color=c["ink"], lw=1, label="truth"); a.set(xlabel="Speed (m/s)", ylabel="Braking deceleration (m/s²)", ylim=(0, 7), xlim=(0, 3))
    a.legend(loc="lower left", fontsize=7.5); a.set_title("One log, three models")
    b.axvspan(2, 3, color="#f0f0f0", lw=0)
    for k, col, ls, mk in FAM:
        x = C["families"][k]; b.plot(x["v"], 100 * A(x["short"]), color=c[col], ls=ls, marker=mk, ms=5, mec="white", mew=.6)
    b.set(xlabel="Speed when braking starts (m/s)", ylabel="Asks for too little room (%)", ylim=(-3, 103), xlim=(.4, 3.05)); b.set_title("After adding two σ$_e$")
    return fig


def spread(c):
    S = {k: A(v) for k, v in R["rover"]["spread"].items()}
    fig, (a, b) = plt.subplots(1, 2, figsize=(W, 2.5), gridspec_kw=dict(wspace=.34))
    a.plot(S["t"], S["left"], color=c["unk"], label="left passers"); a.plot(S["t"], S["right"], color=c["unk"], ls=DOT, label="right passers")
    a.plot(S["t"], S["average"], color=c["bad"], ls=DASH, label="learned average")
    a.set(xlabel="Time into the plan (s)", ylabel="Turn rate (rad/s)", ylim=(-1.75, 1.75)); a.legend(loc="lower left", fontsize=7.5); a.set_title("Turns planned at the start")
    b.plot(S["t"], S["between"], color=c["unk"]); b.plot(S["t"], S["within"], color=c["unk"], ls=DASH); b.plot(S["t"], S["sd_e"], color=c["ok"])
    j = 17
    b.text(S["t"][j] + .1, S["between"][j] + .03, "between the sides", fontsize=7.5); b.text(.02, S["within"][:8].max() + .05, "within a side", fontsize=7.5)
    b.text(1.95, -.015, "ensemble disagreement σ$_e$", fontsize=7.5, va="top", ha="right")
    b.set(xlabel="Time into the plan (s)", ylabel="Std. dev. (rad/s)", ylim=(-.09, .9)); b.set_title("Where the spread comes from")
    return fig


def plans(c):
    fig, ax = plt.subplots(figsize=(W, 2.7))
    for q, col, ls, mk, lab in (("average", c["bad"], DASH, "s", "averages the demonstrators"), ("redraw", c["unk"], DOT, "^", "picks a side at every plan"), ("commit", c["ok"], "-", "o", "picks a side once")):
        x = [r for r in R["rover"]["rows"] if r["policy"] == q]; t = [r["plan"] * .05 for r in x]; y = 100 * A([r["lost"] for r in x])
        ax.errorbar(t, y, yerr=[y - 100 * A([r["lo"] for r in x]), 100 * A([r["hi"] for r in x]) - y], color=col, ls=ls, marker=mk, ms=6, mec="white", mew=.7, elinewidth=.8, capsize=2, label=lab)
    ax.set(xlabel="Length of each plan before the rover looks again (s)", ylabel="Trips ending in failure (%)", ylim=(-2, 100), xlim=(0, 2.08)); ax.legend(loc="upper left")
    return fig


draw_all("ch05", [opener, gear, coverage, cart, spread, plans])
