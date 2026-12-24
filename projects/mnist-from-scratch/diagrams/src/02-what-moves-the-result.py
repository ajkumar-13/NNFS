"""Project mnist-from-scratch, figure 2: one seed on seven settings of the computer, and ten seeds.

Writes diagrams/02-what-moves-the-result.svg. The counts are read from the two tables in docs/EVALUATION.md.
"""
import re
import sys
from collections import Counter
from pathlib import Path

sys.dont_write_bytecode = True
PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(next(p / "series-standard" / "tools" for p in PROJECT.parents
                            if (p / "series-standard" / "tools" / "figkit.py").exists())))
from figkit import Figure  # noqa: E402

report = (PROJECT / "docs" / "EVALUATION.md").read_text(encoding="utf-8")
part = {h: report.split(f"## {h}\n")[1].split("\n## ")[0] for h in ("Other computers", "Other seeds")}
same = [int(n.replace(",", "")) for n in re.findall(r"^\| [^|]*thread[^|]* \| ([\d,]+) \|", part["Other computers"], re.M)]
seeds = [int(n.replace(",", "")) for n in re.findall(r"^\| \d \| [\d.]+ \| ([\d,]+) \|", part["Other seeds"], re.M)]
assert len(same) == 7 and set(same) == {9800} and len(seeds) == 10 and seeds[0] == 9800
LO, HI = 9770, 9830
assert LO < min(seeds) and max(seeds) < HI

fig = Figure(
    "02-what-moves-the-result", "What moves the result?",
    "Two rows of dots over a scale of correct answers out of 10,000. Upper row: seven runs with seed 0 on different numbers of threads and kinds of "
    f"processor, all at 9,800. Lower row: ten seeds at {', '.join(f'{n:,}' for n in sorted(seeds))}.",
    subtitle="Correct answers out of 10,000 test digits. Each dot is one training of 20 epochs.", height=540)
X = lambda n: 296 + 600 * (n - LO) / (HI - LO)  # noqa: E731
with fig.data():
    for t in range(LO, HI + 1, 10):
        fig._path(f"M{X(t):g},120V432", "gridline")
        fig.text(X(t), 456, f"{t:,}", "tick", anchor="middle", snap=False)
    for counts, base, color in ((Counter(same), 248, "orange"), (Counter(seeds), 408, "blue")):
        for n, k in counts.items():
            for i in range(k):
                fig.marker(X(n), base - 16 * i, "circle", color, size=10)
fig.edge((280, 264), (912, 264), color="rule")
fig.edge((280, 424), (912, 424), color="rule")
fig.text(40, 196, "Seed 0, seven times", "head")
fig.text(40, 220, "1 to 12 threads,", "note")
fig.text(40, 240, "three kinds of processor", "note")
fig.text(40, 372, "Ten seeds", "head")
fig.text(40, 396, "the same computer", "note")
fig.text(596, 488, "correct answers", "note", anchor="middle")
fig.write()
