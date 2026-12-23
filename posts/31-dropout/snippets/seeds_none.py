"""Five training runs without a dropout layer, seeds 0 to 4.

Each row is one seed, measured on the finished network. Look at three numbers: the training accuracy
through the mask (the mean over 100 random masks, with the lowest and highest in brackets), the
training accuracy with the mask off, and the test accuracy. The next two columns are their differences
in points. The last two are the loss on the test points and the number of dead hidden neurons, which
output 0 for every training point.

Without a mask, the first two numbers are the same. The last line of the output scores these networks through
a dropout layer that they were not trained with.

The runs take between half a minute and a minute and a half.
"""
import nnfs

from network import SETUP, spread

nnfs.init()
print(SETUP)
spread(rate=None)
