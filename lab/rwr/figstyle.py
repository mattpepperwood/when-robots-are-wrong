"""One look for every figure. Usage: draw_all('ch05', [fig_a, fig_b]); each function takes the palette c.

c['ok']  blue   = truly safe / does what it claims      (solid lines, circles)
c['bad'] orange = false-safe / claims more than is true (dashed lines, crosses or squares)
c['unk'] grey   = unknown / other                       (dotted lines, triangles)
c['ink'] text and neutral lines; c['band'] pale fill; c['mode'] 'colour' or 'grey'.
Colour never carries meaning alone: also use line style, marker or hatch (HATCH_BAD, HATCH_UNK).
"""
from pathlib import Path
import matplotlib
matplotlib.use("pdf")
import matplotlib.pyplot as plt

W = 5.1                      # text width in inches: every figure is this wide
DASH, DOT = (0, (4, 1.6)), (0, (1, 1.2))
HATCH_BAD, HATCH_UNK = "////", "...."
PAL = {"colour": dict(mode="colour", ok="#1F5FA8", bad="#D9660A", unk="#8a8a8a", ink="#222222", band="#e4ecf6", badband="#fbe6d6"),
       "grey": dict(mode="grey", ok="#333333", bad="#7a7a7a", unk="#a5a5a5", ink="#222222", band="#ececec", badband="#d6d6d6")}
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "font.size": 8,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .6, "axes.edgecolor": "#777", "xtick.color": "#444",
    "ytick.color": "#444", "axes.labelcolor": "#222", "text.color": "#222", "pdf.fonttype": 42, "lines.linewidth": 1.6,
    "axes.titlesize": 8.5, "axes.titleweight": "bold", "axes.titlelocation": "left", "legend.frameon": False, "hatch.linewidth": .5})


def draw_all(ch, functions):
    for mode, c in PAL.items():
        out = Path(__file__).resolve().parents[2] / "tex/figures" / mode; out.mkdir(parents=True, exist_ok=True)
        for f in functions:
            fig = f(c)
            fig.savefig(out / f"{ch}-{f.__name__}.pdf", bbox_inches="tight", pad_inches=.03, metadata={"CreationDate": None})
            plt.close(fig)
