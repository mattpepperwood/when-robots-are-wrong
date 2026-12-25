# When Robots Are Wrong: code

The experiments, interactive pages and exercise answers for *When Robots Are Wrong: Measuring Failure, Uncertainty and Safety for Learned Robot Policies* by Matt Pepperwood.

Everything runs on an ordinary computer without a graphics card. All robots here are simulated.

## Start

    git clone https://github.com/mattpepperwood/when-robots-are-wrong
    cd when-robots-are-wrong/lab
    python -m venv .venv
    .venv/bin/pip install -r requirements.txt        # Windows: .venv\Scripts\pip
    .venv/bin/python ch01/run.py                     # Windows: .venv\Scripts\python

Use Python 3.12. Only chapter 12 needs MuJoCo.

To try an interactive page, open `web/1/index.html` in a browser. Each page is a single file and needs no internet connection.

## What is here

| Folder | Content |
|---|---|
| `lab/` | One folder per chapter with its experiments, the shared package `rwr`, tests and the recorded results. See [lab/README.md](lab/README.md) |
| `web/` | The twelve interactive pages, one per chapter |
| `answers/` | Answers to the exercises |
| `tex/` | Empty. The experiments write the numbers and figures used in the text here |

## Chapters

| | Topic | Lab | Page | Answers |
|---|---|---|---|---|
| 1 | The Robot That Was Sure | [lab/ch01](lab/ch01) | [web/1](web/1/index.html) | [answers](answers/ch01.md) |
| 2 | How Many Trials? | [lab/ch02](lab/ch02) | [web/2](web/2/index.html) | [answers](answers/ch02.md) |
| 3 | Is Policy A Better Than B? | [lab/ch03](lab/ch03) | [web/3](web/3/index.html) | [answers](answers/ch03.md) |
| 4 | Simulation as Evidence | [lab/ch04](lab/ch04) | [web/4](web/4/index.html) | [answers](answers/ch04.md) |
| 5 | Two Kinds of Uncertainty | [lab/ch05](lab/ch05) | [web/5](web/5/index.html) | [answers](answers/ch05.md) |
| 6 | Honest Error Bars | [lab/ch06](lab/ch06) | [web/6](web/6/index.html) | [answers](answers/ch06.md) |
| 7 | Noticing the Unfamiliar | [lab/ch07](lab/ch07) | [web/7](web/7/index.html) | [answers](answers/ch07.md) |
| 8 | Safe Sets | [lab/ch08](lab/ch08) | [web/8](web/8/index.html) | [answers](answers/ch08.md) |
| 9 | Safety Filters | [lab/ch09](lab/ch09) | [web/9](web/9/index.html) | [answers](answers/ch09.md) |
| 10 | When the Model Is Learned | [lab/ch10](lab/ch10) | [web/10](web/10/index.html) | [answers](answers/ch10.md) |
| 11 | Hunting for Failures | [lab/ch11](lab/ch11) | [web/11](web/11/index.html) | [answers](answers/ch11.md) |
| 12 | A Full Audit and Its Safety Case | [lab/ch12](lab/ch12) | [web/12](web/12/index.html) | [answers](answers/ch12.md) |

## Checks

    cd lab && PYTHONPATH=. python -m pytest tests
    cd web/1 && node test.mjs

On Windows PowerShell, use `$env:PYTHONPATH="."; python -m pytest tests` for the first line.

The page tests compare each page with the results recorded by the Python code.

## Licence

The code is under the [MIT licence](LICENSE). The text of the book, and the answers in `answers/`, are copyright Matt Pepperwood and are not covered by it.

Found a mistake? Please open an issue. More at [pepperwoodpress.pages.dev](https://pepperwoodpress.pages.dev/).
