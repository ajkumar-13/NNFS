"""Five training runs with L1 and L2 together, both at 5e-4 on the first layer, seeds 0 to 4.

Each row is one seed, measured on the finished network.
On seed 0, look at the training accuracy before you praise the small gap.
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
spread(l1=5e-4, l2=5e-4)
