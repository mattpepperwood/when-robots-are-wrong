"""Draws every chapter 7 figure from results.json and web.json."""
import json, sys
from pathlib import Path
import numpy as np
LAB = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(LAB))
from rwr.figstyle import DASH, DOT, W, draw_all, plt
from rwr.rover import CLIFF_Y, path_y
R = json.loads((LAB / "results/ch07/results.json").read_text()); I, Mo = R["imitation"], R["monitors"]
REPLAY = json.loads((LAB / "results/ch07/web.json").read_text())["replay"]
A = lambda x: np.array(x)
MON = (("distance", "ok", "-", "o", "distance to data"), ("disagreement", "unk", DOT, "^", "disagreement"), ("prediction", "bad", DASH, "s", "prediction error"))


def cliff(ax, lo, hi, bottom):
    ax.axhspan(bottom, CLIFF_Y, fc="#e6e6e6", ec="#bbb", hatch="////", lw=0); ax.axhline(CLIFF_Y, color="#222", lw=1.2)


def opener(c):
    O = R["opener"]; L, T, lost = A(O["laps"]), A(O["trips"]), A(O["lost"])
    fig, (a, b) = plt.subplots(2, 1, figsize=(W, 3.6), sharex=True, gridspec_kw=dict(hspace=.3))
    top = max(1.2, min(2.6, T[:, :, 1].max() + .15)); hi = T[:, :, 0].max()
    for ax in (a, b):
        cliff(ax, 0, hi, -1.75); ax.set(ylim=(-1.75, top), xlim=(0, hi))
    for i in range(L.shape[1]): a.plot(L[:, i, 0], L[:, i, 1], color=c["ink"], lw=1)
    x = np.linspace(0, hi, 400); b.plot(x, path_y(x), color="#bbbbbb", lw=3, zorder=0)
    for i in range(T.shape[1]):
        k = len(T) if lost[i] < 0 else lost[i] + 1
        b.plot(T[:, i, 0], T[:, i, 1], color=c["bad"] if lost[i] >= 0 else c["ok"], ls=DASH if lost[i] >= 0 else "-", lw=.8)
        if lost[i] >= 0: b.plot(*T[lost[i], i], marker="x", ms=6, mew=1.6, color="#111" if c["mode"] == "grey" else c["bad"])
    a.set_title("What the rover learned from: three careful laps"); b.set_title(f"What it did: {int((lost >= 0).sum())} of {len(lost)} trips got lost")
    a.text(hi * .985, -1.5, "over the edge", fontsize=7.5, ha="right", va="center", bbox=dict(fc="white", ec="none", pad=1.5)); a.set_ylabel("Sideways (m)"); b.set_ylabel("Sideways (m)"); b.set_xlabel("Forward position (m)")
    return fig


def grow(c):
    fig, (a, b) = plt.subplots(1, 2, figsize=(W, 2.6), gridspec_kw=dict(wspace=.36))
    S = (("three", c["bad"], DASH, "3 careful laps"), ("six", c["unk"], DOT, "6 careful laps"), ("three_corrected", c["ok"], (0, (6, 1.5, 1, 1.5)), "3 careful + 3 corrected"), ("untidy", c["ok"], "-", "3 untidy laps"))
    for k, col, ls, lab in S:
        g = A(I["grow"][k])[1]; t = np.arange(len(g)) * .05; g = np.convolve(g, np.ones(20) / 20, "valid"); a.semilogy(t[:len(g)], g, color=col, ls=ls, lw=1.4, label=lab)
        y = 100 * A(I["tests"]["smooth"][k]["curve"]); b.plot(np.arange(len(y)), y, color=col, ls=ls)
    a.set(xlabel="Time (s)", ylabel="Steering error (rad/s)", xlim=(0, 30)); a.set_title("Error on its own states"); b.set_title("Trips lost so far")
    b.set(xlabel="Time (s)", ylabel="Trips lost (%)", xlim=(0, 30), ylim=(-2, 100)); b.legend(*a.get_legend_handles_labels(), loc="upper left", fontsize=7, handlelength=3)
    return fig


def states(c):
    fig, axes = plt.subplots(1, 3, figsize=(W, 1.95), sharey=True, gridspec_kw=dict(wspace=.12))
    for ax, k, t in zip(axes, ("three", "one_corrected", "untidy"), ("3 careful laps", "with 1 corrected lap", "3 untidy laps")):
        s = A(I["laps"][k]); y = 100 * (s[:, 1] - path_y(s[:, 0])); ax.axhline(0, color="#bbb", lw=.6)
        new = np.arange(len(s)) >= 360
        ax.plot(s[~new, 0] % 6, y[~new], ".", ms=2, color=c["ink"]); ax.plot(s[new, 0] % 6, y[new], "x", ms=3, mew=.7, color=c["ok"])
        ax.set(xlabel="Position in the lap (m)", xlim=(0, 6)); ax.set_title(t, fontsize=8); ax.set_yscale("symlog", linthresh=5, linscale=1.6)
        ax.set_yticks([-50, -5, 0, 5, 50], ["-50", "-5", "0", "5", "50"]); ax.minorticks_off(); ax.set_ylim(-90, 90)
    axes[0].set_ylabel("Offset from path (cm)")
    return fig


def traces(c):
    fig, axes = plt.subplots(3, 2, figsize=(W, 3.7), sharex="col", gridspec_kw=dict(hspace=.22, wspace=.24))
    for j, (k, title) in enumerate((("drift", "A sideways reading that drifts"), ("stuck", "A sensor that sticks"))):
        x = REPLAY[k][0]; t = np.arange(len(x["x"])) * .2; end = min(max(x["fell"], 0) * .05 + .6, 20)
        for i, (m, col, ls, mk, lab) in enumerate(MON):
            ax = axes[i, j]; y = A(x["w"][m]) / x["tau"][m][5]; keep = t[:len(y)] <= x["fell"] * .05
            ax.plot(t[:len(y)][keep], np.minimum(y[keep], 3.6), color=c[col], ls=ls, lw=1.3); ax.axhline(1, color=c["ink"], lw=.7)
            ax.axvline(x["start"] * .05, color="#999", lw=.8, ls=DOT); ax.axvline(x["last"] * .05, color=c["ink"], lw=1.3)
            al = x["alarm"][m][5]
            if 0 <= al < x["fell"]: ax.plot(al * .05, 1, marker="o", ms=6, color=c["ink"], mec="white", mew=.7, zorder=5, clip_on=False)
            ax.set(ylim=(0, 3.8), xlim=(max(x["start"] * .05 - 3, 0), end), yticks=[0, 1, 2, 3])
            if j == 0: ax.set_ylabel(lab, fontsize=7.5)
        axes[0, j].set_title(title); axes[2, j].set_xlabel("Time (s)")
    return fig


def lead(c):
    fig, axes = plt.subplots(2, 2, figsize=(W, 3.7), sharex=True, sharey=True, gridspec_kw=dict(hspace=.3, wspace=.14)); d = A(Mo["delays"])
    for ax, (k, t) in zip(axes.flat, (("knock", "Knocked round"), ("slip", "Slippery floor"), ("drift", "Drifting reading"), ("stuck", "Stuck sensor"))):
        for m, col, ls, mk, lab in MON:
            ax.plot(d, 100 * A(Mo["table"][k][m][5]["by_delay"]), color=c[col], ls=ls, marker=mk, ms=4.5, mec="white", mew=.5, markevery=5, label=lab)
        ax.set_title(f"{t} ({Mo['falls'][k]['n']} falls)"); ax.set(ylim=(-4, 106), xlim=(0, 2.02)); ax.set_xticks([0, .5, 1, 1.5, 2], ["0", "0.5", "1", "1.5", "2"])
    for ax in axes[1]: ax.set_xlabel("Time from alarm to braking (s)")
    for ax in axes[:, 0]: ax.set_ylabel("Falls prevented (%)")
    axes[1, 1].legend(loc="center left", bbox_to_anchor=(.02, .52), fontsize=7.5)
    return fig


draw_all("ch07", [opener, grow, states, traces, lead])
