# binary-classifier

A small neural network in plain NumPy that tells two interleaved half-circles of points apart, and a script that says how good that is: it places the network between a plain straight line and the best rule that can exist. The network has two hidden layers of 16 neurons and trains in about two seconds on a laptop. This folder belongs to a project page on axonn.in, which explains what the numbers mean.

## Install

You need [uv](https://docs.astral.sh/uv/), which installs Python 3.13 if you do not have it. In this folder:

```bash
uv sync --frozen --no-dev
```

There is no data to fetch. The points are generated on your computer. After this command, nothing here needs a network connection.

## Train and test

```bash
uv run --no-dev python -m binary_classifier.train
uv run --no-dev python -m binary_classifier.evaluate
```

The first command writes `moons_weights.npz`. The second prints the loss, the accuracy and which class was taken for which, and writes `decision_grid.npz`, a table of the network's answers for your own plotting program.

| Option | Command | Meaning |
|---|---|---|
| `--init small` | train | the first weights that are too small. Others: `he` (default), `xavier` |
| `--noise`, `--n-samples` | train | default: 0.1, 1000 |
| `--epochs`, `--seed` | train | default: 2000, 0 |
| `--weights` | train, evaluate, `how_good.py`, `draw_boundary.py` | the file to write or to read, ending in `.npz` |
| `--grid FILE.npz` | evaluate | another name for the table. It never replaces a file of another kind |
| `--min-accuracy 0.97` | evaluate | exit code 1 if the accuracy is lower, for use in a script |

The weights file also holds the points and the options of the run, so the commands that read it need only its name. The layer sizes, the learning rate and the L2 strength are fixed in the code, so that a result of this project always means the same network.

## How good is it?

```bash
uv run --no-dev python scripts/how_good.py
uv run --no-dev python scripts/draw_boundary.py
uv run --no-dev python scripts/seed_sweep.py
```

The first script compares the network with a straight line and with the best possible rule, also on 100,000 new points, and counts the neurons that bend something. (It ignores a bend at the edge that concerns less than 1 percent of the points. `evaluate` counts those as "switching", so its numbers are higher.) The second draws the network's decision and the test points into `boundary.svg`, which every browser opens (`--points training` draws the others, and `--out` changes the name; it never replaces another picture). The third trains 30 networks, with ten seeds and three kinds of first weights, which takes about a minute.

## Is my result the documented one?

Training and testing print two fingerprints of the weights. For seed 0 and the default options, ours are:

```text
weights sha256 45aa16ad4bd6e9d5aad2f01673e0c185cfdf446481e073d8dd81cffcbd6e33dc
rounded sha256 ea0952810787ea0f53aef045eaf1fc7a218f5292643f070ebf30dedee38d39e4
```

- **Both are the same:** your weights are ours, bit for bit.
- **Only the second is the same:** your weights are ours up to the last digits. Another processor may round in other places.
- **Neither is the same:** then look at the test. If you have not changed an option, anything from about 97 percent up is still a sound network.

## What it is not for

- It knows these two half-circles and nothing else. The commands do not read your own data.
- Its accuracy says nothing about other tasks. The points are made up, and the test points come from the same recipe as the others.
- A training that is killed can leave a file like `NAME.npz.1234.part` behind. It holds untrained weights: delete it.
- A run cannot be continued. The file does not hold the state of the optimiser.

## Tests

```bash
uv sync --frozen
uv run pytest
```

The first command adds the test tools, and fetches them if they are not on your computer yet. The tests themselves need no network connection.

## Licence

MIT, see `LICENSE`.
