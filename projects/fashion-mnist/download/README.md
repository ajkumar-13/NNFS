# fashion-mnist

A small neural network in plain NumPy that tells ten kinds of clothes apart in the pictures of Fashion-MNIST, and a script that checks how far you can trust its confidence. It has two hidden layers of 128 neurons, trains in a few minutes on a laptop, and gets about 87 of 100 test pictures right. This folder belongs to a project page on axonn.in, which explains what the numbers mean.

## Install

You need [uv](https://docs.astral.sh/uv/), which installs Python 3.13 if you do not have it. In this folder:

```bash
uv sync --frozen --no-dev
uv run --no-dev python scripts/download_fashion_mnist.py
```

The second command fetches the four files of Fashion-MNIST, 30.9 MB, into `fashion_mnist_cache/`, and keeps a file only if its checksum is the expected one. After that, training and testing the network need no network connection.

## Train and test

```bash
uv run --no-dev python -m fashion_mnist.train
uv run --no-dev python -m fashion_mnist.evaluate
```

The first command writes `fashion_mnist_weights.npz`. The second prints the accuracy, the accuracy of each class, and which classes were taken for which.

| Option | Command | Meaning |
|---|---|---|
| `--epochs`, `--batch-size`, `--seed` | train | default: 20, 128, 0 |
| `--weights` | train, evaluate, how_sure | the file to write or to read, ending in `.npz` |
| `--data-dir` | all | another folder with the four files |
| `--min-accuracy 0.86` | evaluate | exit code 1 if the accuracy is lower, for use in a script |

The layer sizes, the learning rate, the L2 strength and the dropout rate are fixed in the code, so that a result of this project always means the same network.

## How sure is it?

```bash
uv run --no-dev python scripts/how_sure.py
```

This prints three tables: how often the network is right when it says that it is so and so sure, what is left if the doubtful answers go to a person, and what it says about pictures that are upside down, have light and dark swapped, or are pure noise.

If you have trained several networks, each from another seed, compare them:

```bash
uv run --no-dev python scripts/compare_networks.py seed0.npz seed1.npz seed2.npz
```

This shows in which group of answers each network's confidence is furthest from the truth, and which mistakes they all make together.

## Is my result the documented one?

Training and testing print two fingerprints of the weights. For seed 0 and the default options, ours are:

```text
weights sha256 bb6c47c027bc09f00a1e0438f682933710e74d08db368365a47316774a19cc5b
rounded sha256 9efa2fda1eca1c6e105b886bffe3692cc83e01e8aa17a09d201d6e9241415f69
```

- **Both are the same:** your weights are ours, bit for bit.
- **Only the second is the same:** your weights are ours up to the last digits. With another number of processor threads, the computer rounds in other places. In our runs, this changed none of the 10,000 answers.
- **Neither is the same:** then look at the accuracy. If you have not changed an option, anything from about 86 percent up is still a sound network.

## What it is not for

- It reads the files of Fashion-MNIST: 28 by 28 pixels, light clothes on a dark background. It does not prepare your own photos.
- A high confidence means something for such pictures only. For others it can be high and wrong.
- A run cannot be continued. The file holds the weights, and not the state of the optimiser.

## Tests

```bash
uv sync --frozen
uv run pytest
```

The first command adds the test tools, and fetches them if they are not on your computer yet. The tests themselves need no data and no network connection.

## Licence

MIT, see `LICENSE`. Fashion-MNIST is by Zalando SE, under the MIT licence. It is not part of this folder.
