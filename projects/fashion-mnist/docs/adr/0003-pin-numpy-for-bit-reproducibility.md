# 0003. Pin NumPy exactly, and treat the order of random draws as part of the result

- Status: accepted
- Date: 2026-10-05, amended 2026-12-24

## Context

The documented result is one run from seed 0, and other series quote its figures to the last digit. For those figures to stay checkable, a rerun has to give the same weights, not merely similar ones. Two things decide whether it does.

The first is the random stream. The series' classes draw from NumPy's global generator: `randn` for the initial weights, `permutation` for the shuffle, `binomial` for the dropout masks. NumPy guarantees that this legacy generator produces the same stream for the same seed in every version, so the draws are stable as long as the code asks for them in the same order.

The second is floating-point arithmetic. Every matrix product goes through the linear algebra library bundled in the NumPy wheel, and a different build can round the last bit of a sum differently. On 2026-10-05 the series' MNIST project (`nn-p01`), which has this network and this training loop, ran one epoch from the same seed under NumPy 2.3.5 and under NumPy 2.5.3 on the same machine: the two sets of weights were not bit-identical. This record first said that over 9,380 updates such differences grow, so that the final figures are tied to the build. That had not been measured; see the amendment below. This project did not repeat that experiment on its own data, and the effect of a newer version on its 20-epoch accuracy was not measured.

Under NumPy 2.3.5 the restructured package reproduces, bit for bit, the weights that the project's earlier scripts produced from seed 0 on the same day: both have the fingerprint recorded in `docs/EVALUATION.md`.

## Decision

1. `pyproject.toml` requires `numpy==2.3.5`, not a range, and `uv.lock` records the wheel hashes. `.python-version` selects Python 3.13, the version the result was measured on.
2. The order of the random draws is a contract: `np.random.seed(seed)` once at the start of `train`; then the three layers draw their weights in the order dense1, dense2, dense3; then every epoch draws one permutation of the 60,000 indices, and every batch draws one mask for each dropout layer, first then second. Nothing else may draw from the generator during a run. Evaluation draws nothing.
3. A change to the loop that is meant to be neutral has to keep the fingerprint of the documented run. The move from a shuffled copy of the dataset to indexing each batch through the permutation was accepted on that evidence: the batches are the same arrays, the weights are identical, and the peak memory falls by one copy of the training set.
4. Both commands print `weights sha256`, the fingerprint of the six arrays, so that anyone can tell an identical rerun from a merely close one. The amendment adds a second, rounded one.

## Amendment of 2026-12-24

The number of threads and the processor type change the last bits too, inside the pinned wheel: OpenBLAS splits a product among its threads, and picks a kernel for the processor. The MNIST project measured this in seven settings. Here, seed 0 was trained with 1, 4 and 12 threads. The runs with 1 and 4 threads are equal; they differ from the documented run with 12 by at most 3.6e-11 in a parameter, about a thousand times as much as on MNIST, and all 10,000 test answers are the same. So the figures do not depend on the number of threads.

A checksum of the exact bytes is therefore too strict a test between two computers. Since version 1.1.0 both commands also print `rounded sha256`, taken after rounding to 8 decimals. All three runs agree on it. It can still differ by bad luck, when a parameter lies next to a rounding border. The threads are not fixed by the project: a fixed number above the processor's own is cut down by the library, and a fixed small one would slow others down for no gain in the result.

## Consequences

- Upgrading NumPy is a deliberate act: change the pin, rerun the quickstart, compare the fingerprint and the figures with `docs/EVALUATION.md`, and if they moved, publish a new evaluation under a new major version and tell the series that cite the old figures.
- A security fix in a later NumPy does not arrive by itself. `docs/SECURITY.md` schedules the audit that would catch one.
- Bit-identity is claimed for the locked environment on the processor family it was measured on. Another processor can select other kernels inside the same wheel; the exact fingerprint then differs even though the code and the lock are the same. The rounded one agreed in every case measured so far.
- The global generator is kept although a local `numpy.random.Generator` is the modern practice, because moving to it would change every draw and with it every published figure (record 0001).
- `tests/test_model.py` checks the order of the initial draws against an independent generator, and `tests/test_train.py` replays a three-epoch run on the generated test data whose losses and output biases were recorded from the earlier scripts.
