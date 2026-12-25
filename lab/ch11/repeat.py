"""Repeats chapter 11 with another seed, training included:  python ch11/repeat.py  (then run.py, which reads the summary).

The chapter audits one trained stack. This says what changes with the next one. Writes results/ch11/repeat.json. Several minutes.
"""
import json
import run
from rwr.output import _plain

SEED = 1111


def main():
    R = run.audit(SEED); B, P = R["brute"], R["pooled"]; last = [h["rounds"][-1]["hit"] for h in R["hunts"]]
    out = dict(seed=SEED, p=B["p"], lo=B["lo"], hi=B["hi"], layers=B["layers"], stopped=B["stopped"], single_fails=sum(s["fails"] for s in R["singles"]), dangerous=len(R["dangerous"]),
               pairs_failing={"+".join(q["pair"]): q["fails"] for q in R["pairs"]}, bias_drift=next(q["fails"] / q["trips"] for q in R["pairs"] if tuple(q["pair"]) == ("bias", "drift")),
               cover=R["cover"], one=P["one"]["p"], pairs=P["pairs"]["p"], patched=P["patched"]["p"], hit=[min(last), max(last)])
    (run.LAB / "results/ch11/repeat.json").write_text(json.dumps(_plain(out), indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
