"""Both searches again, on seeds 1 and 2. Takes about 60 seconds.

Each seed draws its own points, folds and first weights. Look at which learning rate wins and by how much,
and at whether the narrow networks ever come near the wide ones.
"""
import nnfs

import grid
import search
from kfold import SETUP


def run(seeds):
    nnfs.init()
    print(SETUP)
    print()
    for seed in seeds:
        results = search.sweep(seed, verbose=False)
        print("learning rates  ", search.summary(seed, results))
        known = {(lr, 64): accs for lr, accs in results.items()}     # width 64 is already scored
        print("grid (rate/width)", grid.summary(seed, grid.grid(seed, known, verbose=False)))


if __name__ == "__main__":
    run([1, 2])
