# mnist-from-scratch

A small neural network in plain NumPy that learns to read the handwritten digits of MNIST. It has two hidden layers of 128 neurons, trains in a few minutes on a laptop, and reads about 98 of 100 test digits correctly. This folder belongs to a project page on axonn.in, which explains how it was built and what the number means.

## Install

You need [uv](https://docs.astral.sh/uv/), which installs Python 3.13 if you do not have it. In this folder:

```bash
uv sync --frozen --no-dev
uv run --no-dev python scripts/download_mnist.py
```

The second command fetches the four MNIST files, 11.6 MB, into `mnist_cache/`, and keeps a file only if its checksum is the expected one. After that, training and testing the network need no network connection.

## Train and test

```bash
uv run --no-dev python -m mnist_from_scratch.train
uv run --no-dev python -m mnist_from_scratch.evaluate
```

The first command writes `mnist_weights.npz`. The second prints the accuracy, the accuracy of each digit, and which digits were taken for which.

| Option | Command | Meaning |
|---|---|---|
| `--epochs`, `--batch-size`, `--seed` | train | default: 20, 128, 0 |
| `--weights` | both | the file to write or to read, ending in `.npz` |
| `--data-dir` | both | another folder with the four MNIST files |
| `--min-accuracy 0.975` | evaluate | exit code 1 if the accuracy is lower, for use in a script |

The layer sizes, the learning rate, the L2 strength and the dropout rate are fixed in the code, so that a result of this project always means the same network.

## Is my result the documented one?

Both commands print two fingerprints of the weights. For seed 0 and the default options, ours are:

```text
weights sha256 a38647f981b44e6b77d52938a2664af031836569e852cb1d0471a6a7a7dc47e5
rounded sha256 eed8c6827cd74ab5c748de72db2254553f19cbe8c2ac8981fedd6708dbb20db9
```

- **Both are the same:** your weights are ours, bit for bit.
- **Only the second is the same:** your weights are ours up to the last binary digits. With another number of processor threads or another processor, the computer rounds in other places. In our seven runs, this changed none of the 10,000 answers.
- **Neither is the same:** then look at the accuracy. If you have not changed an option, anything from about 97.5 percent up is still a sound network.

## Move the digits

```bash
uv run --no-dev python scripts/moved_digits.py
```

This moves every test digit by one to six pixels and counts how many are still read correctly.

## What it is not for

- It reads MNIST pictures: 28 by 28 pixels, light on dark, with the digit in the middle. It does not prepare your own scans or photos.
- It always answers with one of ten digits. It never says that it does not know.
- A run cannot be continued. The file holds the weights, and not the state of the optimiser.

## Tests

```bash
uv sync --frozen
uv run pytest
```

The first command adds the test tools, and fetches them if they are not on your computer yet. The tests themselves need no data and no network connection.

## Licence

MIT, see `LICENSE`. MNIST is by Yann LeCun, Corinna Cortes and Christopher J. C. Burges, under CC BY-SA 3.0. It is not part of this folder.
