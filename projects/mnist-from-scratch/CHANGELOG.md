# Changelog

All notable changes to this project are recorded here, in the form of [Keep a Changelog](https://keepachangelog.com/en/1.1.0/). Versions follow semantic versioning: a change that alters the weights of the documented seed 0 run is a major version.

## [1.1.1] - 2026-12-24

Repairs after an independent review. The model, the training and the weights of the documented run are the same.

### Changed

- The trainer creates its temporary file before the first epoch, and fills it with the untrained weights to take the space. A folder that it cannot write to, or a full disk, is reported at once; before, the whole training ran and its weights were lost.
- The temporary files carry the process number, and the trainer tries for ten seconds to replace a weights file that another program has open. If that fails, or if the user interrupts the wait, it keeps the finished file and names it.
- Names that Windows does not allow, and write-protected files, are refused before anything is loaded.
- `scripts/moved_digits.py` also prints how many of the answers to dark ink on light paper lie below a confidence of 0.9.
- 33 more tests, 228 in all.

### Fixed

- A weights file whose header gives the type as an empty pair of brackets, or as a pair with one entry, ended in a traceback. Now every failure to read a header is refused with `error:` and a sentence. A header written by Python 2 no longer prints a warning.
- Weights that are finite but too large to compute with gave a normal report and exit status 0. They are refused with exit status 1, also when the overflow happens in a hidden layer and does not show in the probabilities.
- Two trainings that saved to one name at the same moment could end in a `PermissionError` and leave a `.part` file.
- With the output sent to a file on Windows, a file name in another script ended the command in a traceback after the weights were written.
- The download promised `https` only, but followed a redirect to `http`. Such a redirect is refused.
- The page: the suggested training with another batch size replaced the documented weights; the difference between two networks moves by about as much as the result of one, and not more; the printed fingerprint function is the one in `model.py`; a note says that the figures show light pixels dark on a light page.

## [1.1.0] - 2026-12-24

The first version with a page and a download for readers. The model and the weights of the documented run are the same.

### Added

- `rounded sha256`, a second fingerprint of the weights after rounding to 8 decimals, printed by both commands. The exact fingerprint depends on the number of processor threads and on the processor type; the rounded one was the same in seven settings of one computer.
- `scripts/moved_digits.py`, which scores the network on test digits moved by one to six pixels, and on dark ink on light paper.
- The page (`index.md`, `frontmatter.yaml`, `diagrams/`) and the download (`download/`).
- 38 more tests, 195 in all.

### Changed

- The documented check asks for 0.975 and no longer for 0.98, which was the result of one seed, and which six of ten seeds miss.
- The test dataset is generated when the tests start, and is no longer committed.
- The docstrings of the classes no longer name posts by their ids.
- The weights loader refuses arrays that are encrypted, compressed in a way NumPy does not write, or larger than their place in the network allows.

### Fixed

- The download gave up at the first interruption and lost what it had. It now continues where it stopped, gives up only after five attempts in a row that bring nothing new, and reports its progress on large files.
- Some crafted weights files ended in a traceback, and a small one could make the loader take hundreds of megabytes. All are now refused with `error:` and a sentence.
- The documents promised that the locked environment repeats the run bit for bit, without saying that this holds on one computer with one number of threads. They also said that differences in the last bit grow during training. Measured, they stay below 1e-13.

## [1.0.0] - 2026-10-05

The first release under the series' project contract. The four loose scripts became a tested package with a pinned environment, a checked dataset and a documented, repeatable result. The model and its training configuration did not change: from seed 0 the package produces, bit for bit, the weights the earlier scripts produced.

### Added

- The package `mnist_from_scratch` under `src/`, with `pyproject.toml` and `uv.lock`. The quickstart is `uv sync --frozen`, then `uv run python scripts/download_mnist.py`, `uv run python -m mnist_from_scratch.train` and `uv run python -m mnist_from_scratch.evaluate`.
- `scripts/download_mnist.py`, which fetches the four MNIST files over `https` and keeps each only if its size and SHA-256 match the record in `data.py`.
- A SHA-256 fingerprint of the weights, printed by the trainer and by the evaluation, so that two runs can be compared bit for bit.
- `--min-accuracy` on the evaluation, which exits with status 1 when the test accuracy is below the given fraction.
- `--data-dir` on all three commands.
- The parameter count and the training time in the printed output.
- Validation of every option, of the dataset files and of the weights file, with messages that name the command to run next.
- 157 tests with a coverage floor of 95 percent, a tiny synthetic dataset in MNIST's format under `tests/fixtures/`, and `scripts/make_test_fixture.py`, which generates it.
- `docs/ARCHITECTURE.md` with the architecture figure, `docs/EVALUATION.md`, `docs/SECURITY.md`, and four decision records under `docs/adr/`.

### Changed

- Weights are written to `mnist_weights.npz`, an archive of six plain arrays, and the option that names the file is `--weights` on both commands. It was `--checkpoint`, and the file was a pickle.
- The dataset is read only from the four original IDX files, and their SHA-256 is checked on every load. The trainer and the evaluation no longer download anything.
- NumPy is pinned to 2.3.5 and Python to 3.13, the versions the documented result was measured on.
- The trainer indexes each mini-batch through the epoch's permutation and no longer builds a shuffled copy of the dataset. The batches, and therefore the weights, are the same.
- The evaluation parses only the two test files.
- The README states measured figures. It said "roughly 97 percent" test accuracy; the documented run gives 98.00 percent, with a test loss of 0.0628 where the sample output showed 0.0892. It said 8 and 5 are the hardest digits; in the documented run 9 is the hardest, at 95.14 percent, and with another seed it was 2.

### Removed

- The scikit-learn backend and the `--backend` option. scikit-learn is no longer a dependency.
- `requirements.txt`, replaced by `pyproject.toml` and `uv.lock`.
- Support for pickle checkpoints. A `mnist_weights.pkl` written by the earlier scripts no longer loads; run the trainer again, which in the locked environment gives the same weights as an `.npz` file.

### Fixed

- The trainer's description said the L2 penalty was applied to every dense layer. It is applied to the two hidden layers' weights only, as it always was in the code, and the documentation now says so.

### Security

- Loading weights no longer unpickles a file, so a weights file cannot run code. Arrays are read with `allow_pickle=False` and checked for name, shape, type and finite values before they reach the network.
- Downloaded files are verified by size and SHA-256 and are never left in place when the check fails.
