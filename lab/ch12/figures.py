"""Draws every chapter 12 figure from results.json, in colour and in greyscale."""
import json, sys
from pathlib import Path
LAB = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(LAB))
import numpy as np
from rwr.figstyle import plt, W, DASH, DOT, HATCH_BAD, HATCH_UNK, draw_all

R = json.loads((LAB / "results/ch12/results.json").read_text()); PRO = json.loads((LAB / "ch12/protocol2.json").read_text())
FALLS = ("hard fall", "soft fall")


def body(q):
    """Hip, top of the trunk, and hip-knee-foot of both legs, from one row of joint positions."""
    x, z, t = q[0], q[1] + .93, q[2]; legs = []
    for h, k in ((q[3], q[4]), (q[5], q[6])):
        kx, kz = x + .44 * np.sin(h - t), z - .44 * np.cos(h - t); legs.append(((x, kx, kx + .44 * np.sin(h - t - k)), (z, kz, kz - .44 * np.cos(h - t - k))))
    return (x, x + .5 * np.sin(t)), (z, z + .5 * np.cos(t)), legs


def draw(ax, q, dx, trunk, leg2, a=1.0, lw=1.0):
    tx, tz, legs = body(q); j = dict(solid_capstyle="round", alpha=a)
    ax.plot(np.add(legs[1][0], dx), legs[1][1], color=leg2, lw=1.5 * lw, **j); ax.plot(np.add(legs[0][0], dx), legs[0][1], color=trunk, lw=1.5 * lw, **j); ax.plot(np.add(tx, dx), tz, color=trunk, lw=3.6 * lw, **j)


def opener(c):
    O = R["opener"]; fig, axes = plt.subplots(2, 1, figsize=(W, 2.6), gridspec_kw=dict(hspace=.2)); n, gap = 11, .95
    end = O["fell"] * .01; t0 = max(0, end - 1.6)
    for ax, k, title in zip(axes, ("sim", "real"), ("In the simulator it was trained in", "On the stand-in for reality")):
        Q = np.array(O[k]); times = np.linspace(t0, end, n); bad = k == "real"
        for i, t in enumerate(times):
            q = Q[min(round(t / .05), len(Q) - 1)].copy(); q[0] = 0; last = bad and i >= n - 1
            draw(ax, q, i * gap, c["bad"] if last else c["ok"], c["unk"]); ax.text(i * gap, -.13, f"{t:.1f}", ha="center", va="top", fontsize=7)
            if t0 <= O["push"][0] <= end and i == int(np.argmin(np.abs(times - O["push"][0]))):
                s = np.sign(O["push"][1]); ax.annotate("", (i * gap + s * .08, 1.32), (i * gap - s * .5, 1.32), arrowprops=dict(arrowstyle="-|>", lw=1.2, color=c["ink"]))
        ax.plot([-.6, n * gap - .35], [0, 0], color=c["ink"], lw=.9); ax.set(xlim=(-.7, n * gap - .25), ylim=(-.3, 1.55), xticks=[], yticks=[], aspect="equal"); ax.set_title(title, pad=2)
        for s in ax.spines.values(): s.set_visible(False)
    axes[1].text((n - 1) * gap / 2, -.42, "Seconds since the start of the walk", ha="center", va="top", fontsize=8); return fig


def outcomes(c):
    F = R["first"]; rows = [("A, simulator", F["sim"]["A"]), ("A, stand-in", F["real"]["A"]), None, ("C, simulator", R["sim"]["A"]), ("C, stand-in", R["real"]["A"]), ("C with monitor\nand fallback, stand-in", R["real"]["stack"]), ("D, stand-in", R["real"]["B"])]
    sty = [("fall", lambda e: e["hard fall"] + e["soft fall"], dict(facecolor=c["badband"], edgecolor=c["bad"], hatch=HATCH_BAD)), ("safe stop", lambda e: e["safe stop"], dict(facecolor=c["unk"], edgecolor=c["unk"])),
           ("short walk", lambda e: e["short walk"], dict(facecolor="white", edgecolor=c["unk"], hatch=HATCH_UNK)), ("complete", lambda e: e["complete"], dict(facecolor=c["ok"], edgecolor=c["ok"]))]
    fig, ax = plt.subplots(figsize=(W, 2.75)); y = 0; ticks = []
    for r in rows:
        if r is None: y -= .5; continue
        e = r[1]["ends"]; n = sum(e.values()); x = 0
        for name, f, kw in sty:
            v = 100 * f(e) / n; ax.barh(y, v, left=x, height=.68, lw=.6, label=name if not ticks else None, **kw); x += v
        ticks.append((y, r[0])); y -= 1
    ax.set_yticks([t[0] for t in ticks], [t[1] for t in ticks]); ax.set(xlim=(0, 100), xlabel="Share of walks (%)"); ax.spines["left"].set_visible(False); ax.tick_params(axis="y", length=0)
    ax.legend(ncol=4, loc="lower center", bbox_to_anchor=(.42, 1.0), fontsize=7.5, handlelength=1.4, columnspacing=1.2); return fig


def parts(c):
    P = R["parts"]; names = [("none", "simulator as it is"), ("grip", "less grip"), ("motors", "weaker motors"), ("noise", "noisier readings"), ("delay", "later readings"), ("contact", "softer floor, stiffer joints"), ("all", "all of them: the stand-in")]
    fig, ax = plt.subplots(figsize=(W, 2.5))
    for who, col, mk, d, ls, lab in (("A", "bad", "s", .13, DASH, "A, first audit"), ("C", "ok", "o", -.13, "-", "C, second audit")):
        for i, (k, _) in enumerate(names):
            v = P[k][who]; ax.plot([100 * v["lo"], 100 * v["hi"]], [-i + d] * 2, color=c[col], lw=1.2, ls=ls if ls == "-" else DASH); ax.plot(100 * v["value"], -i + d, marker=mk, color=c[col], ms=5.5, mec="white", mew=.6, ls="none", label=lab if i == 0 else None)
    ax.set_yticks([-i for i in range(len(names))], [n for _, n in names]); ax.set(xlim=(0, 100), xlabel="Walks that end in a fall (%)"); ax.grid(axis="y", lw=.4, color="#ddd"); ax.legend(loc="lower center", bbox_to_anchor=(.5, 1.0), ncol=2, fontsize=7.5); return fig


def warning(c):
    fig, (a, b) = plt.subplots(1, 2, figsize=(W, 2.6), gridspec_kw=dict(wspace=.5, width_ratios=[1.35, 1])); styles = ["-", DASH, DOT, (0, (6, 1.5, 1, 1.5)), (0, (3, 1)), (0, (1, .6))]
    for E, ls in zip(R["trace"], styles):
        t = np.arange(len(E["w"])) * .01; a.plot(t, E["w"], color=c["bad"], lw=1.2, ls=ls); y = E["w"][E["last"]]; a.plot([E["last"] * .01] * 2, [y - .11, y + .11], color=c["ink"], lw=1.6, solid_capstyle="butt")
    a.axhline(1, color=c["ok"], lw=1.1); a.text(.68, 1.03, "alarm threshold", fontsize=7.2); a.set(xlabel="Seconds since the start of the walk", ylabel="Score / threshold", xlim=(0, None), ylim=(0, None)); a.set_title(f"The {len(R['trace'])} falls of C")
    F = R["watch"]; names = [("lean", "lean of\nthe trunk"), ("distance", "distance"), ("disagreement", "disagree-\nment"), ("prediction", "prediction\nerror")]; v = [100 * (R["watch_sim_tau"] if k == R["score"] else F[k])["false"]["value"] for k, _ in names]
    b.barh(range(4), v, height=.6, facecolor=c["badband"], edgecolor=c["bad"], hatch=HATCH_BAD, lw=.6); b.axvline(5, color=c["ink"], lw=1, ls=DASH); b.set_yticks(range(4), [n for _, n in names], fontsize=7.2); b.invert_yaxis(); b.set(xlim=(0, 100), xlabel="Good walks stopped (%)"); b.set_title("Thresholds from\nthe simulator"); return fig


def case(c):
    fig, ax = plt.subplots(figsize=(W, 3.5)); fig.subplots_adjust(0, 0, 1, 1); ax.set(xlim=(0, 100), ylim=(-2, 66)); ax.axis("off"); G = R["gates"]
    def box(x, y, w, h, s, ok=None, bold=False):
        kw = dict(facecolor=c["band"] if ok is None else "white", edgecolor=c["ink"] if ok is None else c["ok"] if ok else c["bad"], lw=.9 if ok is not False else 1.3, ls="-" if ok is not False else DASH)
        ax.add_patch(plt.Rectangle((x, y), w, h, **kw)); ax.text(x + w / 2, y + h / 2, s, ha="center", va="center", fontsize=6.7, fontweight="bold" if bold else "normal", linespacing=1.25)
    box(13, 55, 74, 10, "Claim: in the declared conditions, the walker with its\nmonitor and fallback falls in at most 5% of walks", bold=True)
    tops = [(1, "It seldom falls,\nand still walks"), (26, "It is an improvement\non what we had"), (51, "When it is about to\nfall, something acts"), (76, "We looked for trouble\nand found none")]
    for x, s in tops:
        box(x, 36, 23, 11, s); ax.plot([50, 50, x + 11.5, x + 11.5], [55, 51, 51, 47], color=c["ink"], lw=.7)
    ev = {1: [("G1", "falls"), ("G2", "complete\nwalks")], 26: [("G3", "paired test\nagainst D")], 51: [("G4", "false\nalarms"), ("G5", "warning\nin time")], 76: [("G6", "hunt with\ngentle pushes")]}
    for x, L in ev.items():
        for i, (g, s) in enumerate(L):
            y = 20 - 17 * i; box(x + 3, y, 20, 13, f"{g}: {s}\n" + ("passed" if G[g] else "NOT PASSED"), ok=G[g]); ax.plot([x + 1.2, x + 1.2, x + 3], [36, y + 6.5, y + 6.5], color=c["ink"], lw=.7)
    ax.text(26, 8, "Assumed, not shown:\nthe stand-in resembles\na real floor; no push is\nlarger than declared", fontsize=6.7, va="center", style="italic"); return fig


draw_all("ch12", [opener, outcomes, parts, warning, case])
