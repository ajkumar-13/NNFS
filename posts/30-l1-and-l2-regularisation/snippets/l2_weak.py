"""Five training runs with L2 at 1e-4, a fifth of the strength of seeds_l2.py, seeds 0 to 4.

Each row is one seed, measured on the finished network.
Compare the spread between the seeds with the distance to seeds_l2.py.
Both loss columns are data losses, and the penalty has a column of its own. The last four columns
describe the 128 weights of the first layer.
The summary below the table separates the weights of dead neurons, which output 0 for every training
point, from those of live ones.

The five runs take 30 to 50 seconds.
"""
import nnfs

from network import SETUP, spread

nnfs.init()
print(SETUP)
spread(l2=1e-4)
