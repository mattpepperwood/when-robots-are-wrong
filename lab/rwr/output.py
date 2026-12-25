"""Shared output code: results, provenance record and the numbers file the text reads."""
import hashlib, json, platform
from datetime import datetime, timezone
from pathlib import Path
import numpy as np, scipy

LAB = Path(__file__).resolve().parents[1]


def _plain(x):
    if isinstance(x, dict): return {str(k): _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)): return [_plain(v) for v in x]
    if isinstance(x, np.ndarray): return _plain(x.tolist())
    if isinstance(x, np.generic): return x.item()
    return x


def save(ch, results, numbers, web=None, *, seed, seconds, sources):
    """ch: 'ch05'. numbers: {Name: text}, used as \\nName. web: test cases or replay data.
    sources: lab files (relative to lab/) that produced the results."""
    out = LAB / "results" / ch; out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(_plain(results), indent=1, allow_nan=False), encoding="utf-8")
    if web is not None:
        (out / "web.json").write_text(json.dumps(_plain(web), allow_nan=False), encoding="utf-8")
    for k in numbers:
        if not k.isalpha(): raise ValueError(f"LaTeX names may only contain letters: {k}")
    (LAB.parent / f"tex/{ch}-numbers.tex").write_text("% Written by the lab. Do not edit.\n" + "".join(
        f"\\newcommand{{\\n{k}}}{{{v}}}\n" for k, v in numbers.items()), encoding="utf-8")
    record = dict(command=f"python {ch}/run.py", seed=seed, seconds=round(seconds, 1),
        finished_utc=datetime.now(timezone.utc).isoformat(), python=platform.python_version(),
        numpy=np.__version__, scipy=scipy.__version__, platform=platform.platform(),
        source_sha256={s: hashlib.sha256((LAB / s).read_bytes()).hexdigest() for s in sources},
        results_sha256=hashlib.sha256((out / "results.json").read_bytes()).hexdigest())
    (out / "record.json").write_text(json.dumps(record, indent=1), encoding="utf-8")


def pct(x, d=0): return f"{100 * x:.{d}f}\\%"
def rng(c, d=0): return f"{100 * c[0]:.{d}f}\\% to {100 * c[1]:.{d}f}\\%"
