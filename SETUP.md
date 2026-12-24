# Setting up and running the series

Every command the series needs, kept in one place for setting up a server or a fresh machine. Readers run a post's scripts from its code panel; the posts carry no commands. **For the axonn.in team:** the last section, "The website's code panel (for the axonn.in team)", lists everything the server needs for the code panel.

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

Some scripts take an optional argument that runs a longer or wider version of the same experiment. The posts quote the default run unless they say otherwise. The arguments are listed below, and nowhere else.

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

## The mystery cases (for the axonn.in team)

A mystery case is a page of its own at the end of a part, in `cases/<slug>/`, with an `index.md`, a `frontmatter.yaml` and one figure. Its questions stand in the text. A case has no quiz and no script to run.

| Part | Folder | Id |
|---|---|---|
| I | `cases/the-seventh-swan/` | `nn-c01` |
| III | `cases/the-bitter-soup/` | `nn-c03` |
| V | `cases/the-missing-goldfish/` | `nn-c05` |
| VI | `cases/the-deckchairs-in-the-apple-tree/` | `nn-c06` |
| VII | `cases/the-gooseberry-jam/` | `nn-c07` |
| VIII | `cases/the-fondue-in-the-snowdrift/` | `nn-c08` |

How to import and show a case, and how it fits into the series map, is described in Section 10 of the AI Security series' `SETUP.md`. The same rules hold here: skip a case whose `status` is `draft`, and link it by its id.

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

With `scripts/moved_digits.py` the trained network is scored on moved test digits. The project has a page and a download since version 1.1.0; the other three projects have them too (below).

**The page (for the axonn.in team).** It follows the project-page rules of the other series, described in Section 9 of the `SETUP.md` of AI Security. To check it after the import:

- the page shows three figures and nine questions that open, and has no quiz;
- its place in the list of projects is after post 32, and `[text](nn-p01)` in posts 04, 27, 28, 30, 31, 32 and 35 and in *Convolutional Neural Networks from Scratch* opens it;
- the five code files open from the page, without a Run button;
- the downloaded file is `mnist-from-scratch-1.1.1.zip`, with the size and the SHA-256 that stand in the page's `frontmatter.yaml`;
- no address on the website returns the project's `README.md` or anything from its `docs/`.

After a change to the project, build the download again from the series root: `python ../series-standard/tools/readerzip.py projects/mnist-from-scratch`. A released version is never rebuilt under the same number.

### Binary classifier on two moons (`nn-p02`)

The data is generated, so there is no download step.

```bash
cd projects/binary-classifier
uv sync --frozen
uv run python -m binary_classifier.train
uv run python -m binary_classifier.evaluate
```

With `scripts/how_good.py` the network is compared with a straight line and with the best possible rule, and `scripts/draw_boundary.py` draws its decision. The project has a page and a download since version 1.1.0. For the axonn.in team, the checks after the import are those of `nn-p01`, with these differences: three figures and seven questions; its place is after post 34; `[text](nn-p02)` in posts 27, 33, 34 and 35 opens it; there are six code files; the downloaded file is `binary-classifier-1.1.1.zip`.

### Fashion-MNIST (`nn-p03`)

```bash
cd projects/fashion-mnist
uv sync --frozen
uv run python scripts/download_fashion_mnist.py
uv run python -m fashion_mnist.train
uv run python -m fashion_mnist.evaluate
```

With `scripts/how_sure.py` the network's confidence is compared with the truth. The project has a page and a download since version 1.1.0. For the axonn.in team, the checks after the import are those of `nn-p01`, with these differences: three figures and eight questions; its place is after post 33; `[text](nn-p03)` in posts 27, 28, 30, 31 and 35 and in *Convolutional Neural Networks from Scratch* opens it; there are six code files; the downloaded file is `fashion-mnist-1.1.1.zip`.

### California housing regression (`nn-p04`)

```bash
cd projects/california-housing-regression
uv sync --frozen
uv run python scripts/download_california_housing.py
uv run python -m california_housing_regression.train
uv run python -m california_housing_regression.evaluate
```

With `scripts/how_wrong.py` the errors are printed by price, and with `scripts/new_places.py` the network is tested on whole squares of the map (about five minutes). The project has a page and a download since version 1.1.0. For the axonn.in team, the checks after the import are those of `nn-p01`, with these differences: three figures and seven questions; its place is after post 32; `[text](nn-p04)` in posts 08, 12, 27, 30, 34 and 35 opens it; there are six code files; the downloaded file is `california-housing-regression-1.1.1.zip`.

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

## The website's code panel (for the axonn.in team)

This section lists what the server needs so that the Run button works on all 192 scripts the posts show, which are the `.py` files at the top level of each `snippets/` folder. All 192 were run on 2026-12-22 on the author's Windows laptop, from a copy of the committed files, each from its own folder, with outgoing network connections refused. All exited normally and printed a result. Since then the code of five scripts has changed (one in post 07, two in post 11, one in post 21 and one in post 29); these were run and timed again on 2026-12-24. The others differ in comments and descriptions only. They were not run on Linux.

**Files.** A post's own `snippets/` folder is enough. Some scripts import another script of the same folder, so copy the whole folder and not only the open file. No script reads anything outside it, and the data is generated in memory.

**Packages.** Tested with Python 3.13.5 and these versions:

| Package | Version tested | Needed by |
|---|---|---|
| `numpy` | 2.3.5 | 183 scripts |
| `nnfs` | 0.5.1 | 108 scripts, from post 04 on |

```bash
pip install numpy==2.3.5 nnfs==0.5.1
```

**How to run a script.** From the script's own folder, `python <file>.py`, with no arguments and no input. Some scripts accept an optional argument for a longer run (see "Post scripts" above); the panel must not pass one, since several of those runs pass or come near the time limit. No script needs the network, a GPU, an environment variable or a writable folder. Set `PYTHONDONTWRITEBYTECODE=1` if the folder is read-only.

**Limits.** The panel's limits of 180 seconds and 1 GB of memory are enough. No script took more than 54 seconds, timed one at a time on a laptop that was busy with other work. About fifty scripts, in posts 22 to 34, train several networks and keep a processor core busy for 20 to 54 seconds each, so several readers at once will need several cores. The slowest and largest are:

| Script | Time | Peak memory |
|---|---|---|
| post 23, `seed_spread.py` | 53 s | 30 MB |
| post 24, `seed_spread.py` and `beta_sweep.py` | 49 s each | 32 MB |
| post 31, `seeds_rate_50.py`, `seeds_rate_20.py` and `seeds_rate_10.py` | 42 to 46 s | 30 MB |
| post 28, `wider.py` | 40 s | 149 MB |
| post 29, `test_set_tuning.py` | 23 s | 183 MB, the largest |

**Not for the Run button.** The scripts under `snippets/jobs/` in posts 30 and 31 take from 2 to 45 minutes. The panel does not show them, nor the projects.

**Checking the installation.** Run this from the series root. It should print nothing, and takes about half an hour:

```bash
for f in posts/*/snippets/*.py; do
  out=$(cd "$(dirname "$f")" && python "$(basename "$f")" 2>&1) || echo "FAILED  $f"
  [ -n "$out" ] || echo "EMPTY   $f"
done
```
