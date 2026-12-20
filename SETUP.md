# Setting up and running the series

Every command the series needs, kept in one place for setting up a server or a fresh machine. Readers run a post's scripts from its code panel; the posts carry no commands.

## Environment

Python 3 with NumPy, and from post 04 on the `nnfs` package, which supplies `spiral_data`, `vertical_data` and the seed (`nnfs.init()`). The scripts were last run with Python 3.13. There is no library to install: the classes are written in the posts.

```bash
python -m pip install numpy nnfs
```

## Post scripts

Every script at the top level of a post's `snippets/` runs from the series root with no arguments, in under two minutes on a laptop CPU, writes nothing into the repository, and prints what its post quotes:

```bash
python posts/NN-slug/snippets/<name>.py
```

Some scripts take an optional argument that runs a longer or wider version of the same experiment. The posts quote the default run unless they say otherwise; each script's docstring describes its arguments.

### Post 09: optimisation by search

```bash
python posts/09-introduction-to-optimisation/snippets/random_selection.py 100000     # another budget of draws
python posts/09-introduction-to-optimisation/snippets/random_perturbation.py long     # 100,000 iterations, about 15 seconds
python posts/09-introduction-to-optimisation/snippets/random_perturbation.py seeds    # 20 other streams of nudges, about 90 seconds
python posts/09-introduction-to-optimisation/snippets/gradient_descent_preview.py long  # 100,000 steps, about 30 seconds
```

### Post 22: the gradient-descent optimiser

```bash
python posts/22-gradient-descent-optimiser/snippets/learning_rate.py full   # 10,001 epochs instead of 2,001
python posts/22-gradient-descent-optimiser/snippets/seed_spread.py 10       # seeds 0 to 9
python posts/22-gradient-descent-optimiser/snippets/seed_spread.py long     # 50,001 epochs, seeds 0 to 4
```

### Posts 30 to 33: more seeds

The training scripts of posts 30 to 33 run seeds 0 to 4, or seed 0 alone, by default, and take other seeds as arguments:

```bash
python posts/30-l1-and-l2-regularisation/snippets/seeds_l2.py 5 6 7 8 9
python posts/31-dropout/snippets/seeds_rate_10.py 5 6 7 8 9
python posts/32-mini-batching/snippets/head_to_head.py 0 1 2 3 4 5 6 7 8 9   # also decay.py and batch_8.py; about twice the time
python posts/32-mini-batching/snippets/batch_100.py 5 6 7 8 9              # also no_shuffle.py
python posts/33-weight-initialisation/snippets/depth_he.py 5 6 7 8 9       # also depth_sgd.py and depth_small.py
python posts/33-weight-initialisation/snippets/spiral_wins.py $(seq 0 19)   # twenty seeds, about 7 minutes
```

## Long jobs

The runs that take longer than two minutes live under a post's `snippets/jobs/`. Times are for pure NumPy on a laptop CPU.

### Post 30: L1 and L2 regularisation

```bash
python posts/30-l1-and-l2-regularisation/snippets/jobs/more_data.py   # 1,000 samples per class, about 15 to 20 minutes
```

### Post 31: dropout

```bash
python posts/31-dropout/snippets/jobs/paired.py         # seed-by-seed counts, about 6 to 12 minutes; other seeds as arguments
python posts/31-dropout/snippets/jobs/smaller_step.py   # learning rate 0.002, 2 to 4 minutes
python posts/31-dropout/snippets/jobs/more_data.py      # 1,000 samples per class, about 20 to 40 minutes
python posts/31-dropout/snippets/jobs/wider.py          # 512 hidden neurons, about 25 to 45 minutes
```

## Figures

Every figure is regenerated from its source script under the post's `diagrams/src/`, which runs from anywhere and writes the SVG beside it:

```bash
python posts/NN-slug/diagrams/src/<name>.py
```

The hand-drawn companions and the poster come from `assets/diagrams/excalidraw-generator/`, which is authoring material on the author's machine. It needs Node.js:

```bash
cd assets/diagrams/excalidraw-generator
npm install
npm run build:01          # one post's companions, into posts/01-.../diagrams/excalidraw/
npm run build:poster      # the poster, into poster/
```

## Projects

Each project is a separate package with its own locked environment, managed with [uv](https://docs.astral.sh/uv/), which fetches Python 3.13 if it is missing. Run each block from the series root. A project's download script fetches its dataset into a cache directory inside the project and checks it against its SHA-256; checkpoints and predictions are written into the project directory and are git-ignored.

### MNIST from scratch (`nn-p01`)

```bash
cd projects/mnist-from-scratch
uv sync --frozen
uv run python scripts/download_mnist.py
uv run python -m mnist_from_scratch.train
uv run python -m mnist_from_scratch.evaluate
```

### Binary classifier on two moons (`nn-p02`)

The data is generated, so there is no download step.

```bash
cd projects/binary-classifier
uv sync --frozen
uv run python -m binary_classifier.train
uv run python -m binary_classifier.evaluate
```

### Fashion-MNIST (`nn-p03`)

```bash
cd projects/fashion-mnist
uv sync --frozen
uv run python scripts/download_fashion_mnist.py
uv run python -m fashion_mnist.train
uv run python -m fashion_mnist.evaluate
```

### California housing regression (`nn-p04`)

```bash
cd projects/california-housing-regression
uv sync --frozen
uv run python scripts/download_california_housing.py
uv run python -m california_housing_regression.train
uv run python -m california_housing_regression.evaluate
```

### Project checks

In each project directory:

```bash
uv run pytest --cov=src --cov-fail-under=95
uv run ruff check . && uv run ruff format --check .
```

## Checks

The author's checks, run from the series root with the sibling `series-standard/` repository beside it:

```bash
python ../series-standard/tools/validate.py . --strict            # the whole series
python ../series-standard/tools/validate.py . --posts 01 --strict # one post
python tools/lint_repo.py                                         # validator plus the series checks
python tools/lint_repo.py --posts 01 --run                        # one post, with its snippets
python ../series-standard/tools/publish_rules.py .                # what is published
python ../series-standard/tools/build_questions_html.py .         # question review viewer into .review/
```
