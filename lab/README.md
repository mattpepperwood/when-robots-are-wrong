# Lab for *When Robots Are Wrong*

Every experiment in the book. CPU only, no graphics card. Python 3.12; the versions used are in `requirements.txt`. MuJoCo is needed only for chapter 12.

From this folder:

    python ch02/run.py        # experiments; also writes the numbers the text uses
    python ch02/figures.py    # figures, in colour and greyscale
    python ch02/answers.py    # exercise answers
    PYTHONPATH=. python -m pytest tests

Some chapters have an extra first step, needed only if you want to redo everything:

| Chapter | First run | Why |
|---|---|---|
| 7, 9, 11 | `python chNN/repeat.py` | Repeats the main results with other random seeds; the chapters quote these |
| 12 | `python ch12/train.py` | Trains the walkers; the trained parameters are included |

Most chapters finish in about a minute. Chapters 5, 7, 9 and 11 take several.

Every run writes `results/chNN/record.json`: seed, library versions, running time and a fingerprint of the source files.

## What is where

| File in `rwr/` | Content | Used in |
|---|---|---|
| `cart.py` | The cart and its learned braking rule | 1, 2, 3, 4, 6, 8, 9 |
| `safeset.py` | Stopping distance, value iteration, false-safe and false-unsafe shares | 1, 8, 9, 10 |
| `learned_brake.py` | The cart's braking, learned with a gap in the data | 1, 10 |
| `rover.py`, `rover_policy.py` | The rover and its learned policies | 5, 7, 9, 11 |
| `walker.py` | The walker (MuJoCo) | 12 |
| `intervals.py` | Wilson, exact and day-counting intervals | throughout |
| `compare.py` | Paired tests, power, a test that may be watched | 3 |
| `worlds.py`, `predpower.py` | Simulator and stand-in for reality; combining simulated and real trials | 4 |
| `ensemble.py` | Small network ensembles | 5, 7, 9, 10, 11, 12 |
| `conformal.py` | Calibrated thresholds | 6, 12 |
| `filters.py` | Safety filters | 9, 11 |
| `stack.py` | Policy, monitors and filter together, with faults | 11 |
| `output.py`, `figstyle.py` | Saving results and drawing | throughout |

## Where the methods come from

Each chapter cites the published method it uses, and its `run.py` says which. The robots, their flaws and their faults were invented for this book. They are teaching examples and not models of real machines. Where the book combines or adapts published methods, the chapter says so and tests the result by simulation.
