# california-housing-regression

A small neural network in plain NumPy that predicts the value of homes in 20,640 Californian neighbourhoods from the census of 1990, and two scripts that ask how good that is: for which homes, and in places it has never seen. It has two hidden layers of 64 neurons, and trains in under a minute on a laptop. This folder belongs to a project page on axonn.in, which explains what the numbers mean.

## Install

You need [uv](https://docs.astral.sh/uv/), which installs Python 3.13 if you do not have it. In this folder:

```bash
uv sync --frozen --no-dev
uv run --no-dev python scripts/download_california_housing.py
```

The second command fetches one file of 0.4 MB into `cal_housing_cache/`, and keeps it only if its checksum is the expected one. After that, nothing here needs a network connection.

## Train and test

```bash
uv run --no-dev python -m california_housing_regression.train
uv run --no-dev python -m california_housing_regression.evaluate
```

The first command writes `cal_housing_weights.npz`. The second prints the errors in dollars, separately for the neighbourhoods at the limit of 500,001 dollars, and compares the network with two simple rules.

| Option | Command | Meaning |
|---|---|---|
| `--epochs`, `--batch-size` | train | default: 200, 256 |
| `--seed` | train, evaluate, how_wrong | default: 0. It also decides which neighbourhoods are tested, so give the same one each time |
| `--weights` | train, evaluate, how_wrong | the file to write or to read, ending in `.npz` |
| `--data-dir` | all | another folder with the data |
| `--min-r2 0.77` | evaluate | exit code 1 if R² is lower, for use in a script |
| `--predictions FILE.npz` | evaluate | also write the predicted and the published values. It never replaces a file of another kind |

The layer sizes, the learning rate and the L2 strength are fixed in the code, so that a result of this project always means the same network.

## How good is it?

```bash
uv run --no-dev python scripts/how_wrong.py
uv run --no-dev python scripts/new_places.py
```

The first script reads the trained weights and prints the errors in price bands. The second trains ten networks itself, which takes a few minutes. It tests them once on neighbourhoods chosen at random, and once on whole squares of the map, and compares them with five simpler rivals. The ten nearest in place and income are better than the network in the first test. In the second, a line that also gets squares and products of the inputs is about as good as the network. With `--side 0.1` the squares are smaller, and with `--shift 0.5 0.5` their borders lie half a degree further north and east. The result depends on such choices, so try more than one.

## Is my result the documented one?

Training and testing print two fingerprints of the weights. For seed 0 and the default options, ours are:

```text
weights sha256 ad8a93d75e5cffe293d02dc1ae55c453f496cf935819061fe852111a7f9a8069
rounded sha256 8f70c3889adacc9ac64557907111ad41b332ef958bcd04baf23e429f72cb507b
```

- **Both are the same:** your weights are ours, bit for bit.
- **Only the second is the same:** your weights are ours up to the last digits. Another processor may round in other places.
- **Neither is the same:** then look at R² for the test. If you have not changed an option, anything from about 0.77 up is still a sound network.

## What it is not for

- It does not value a house, then or now. It knows neighbourhoods, in dollars of 1990.
- Its error is larger in places that are not in the data, and it does not warn you.
- A training that is killed can leave a file like `NAME.npz.1234.part` behind. It holds untrained weights: delete it.
- A run cannot be continued. The file holds the weights and the scaling, and not the state of the optimiser.

## Tests

```bash
uv sync --frozen
uv run pytest
```

The first command adds the test tools, and fetches them if they are not on your computer yet. The tests themselves need no data and no network connection.

## Licence

MIT, see `LICENSE`. The data was published by R. Kelley Pace and Ronald Barry in 1997, from the census of 1990. It is not part of this folder.
