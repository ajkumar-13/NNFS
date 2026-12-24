# Evaluation

Measured: 2026-10-05, and on 2026-12-24 the rounded fingerprint, seeds 3 to 9, the seven other starts, the price bands and the new places, with the rule of place and income and the line with products for version 1.1.1. Every figure on this page was printed by the commands shown, run from this directory in a freshly created environment, or is a closed form written out beside it.

## The claim

Trained from seed 0 with the documented command, the 4,801-parameter network reaches $R^2 = 0.8231$ on the 4,128 block groups of the test fold, with an RMSE of 49,222 dollars and an MAE of 33,708 dollars, measured in dollars against the published values.

The claim is false if the commands below, run in the locked environment, print a lower $R^2$. The last command makes that a check: it exits with status 1 when the test $R^2$ is under 0.77. The limit leaves room below the lowest of ten seeds, 0.7883. Version 1.0.0 asked for 0.82, which nine of the ten miss.

## How to reproduce it

```bash
uv sync --frozen
uv run python scripts/download_california_housing.py
uv run python -m california_housing_regression.train
uv run python -m california_housing_regression.evaluate --min-r2 0.77
```

| Item | Value |
|---|---|
| Seed | 0 (the default of `--seed`); it fixes the split, the initial weights and the shuffles |
| Data | `cal_housing.tgz` with the SHA-256 recorded in `src/california_housing_regression/data.py`; 20,640 block groups, split into 16,512 for training and 4,128 for testing |
| Scaling | features and target standardised with the mean and standard deviation of the training fold only; the training fold's target has mean 206,663 dollars and standard deviation 114,978 dollars |
| Training | 200 epochs, mini-batches of 256, 65 steps an epoch, Adam with learning rate 0.01 and decay 0.0001, L2 0.0001 on the hidden weights |
| Software | Python 3.13.5, NumPy 2.3.5, installed from `uv.lock` by uv 0.11.7 |
| Machine | Intel Core i7-9750H (2.60 GHz), 7.8 GB of memory, Windows 10, CPU only |

## Results

| Figure | Training fold | Test fold |
|---|---|---|
| Block groups | 16,512 | 4,128 |
| $R^2$ | 0.8458 | 0.8231 |
| RMSE | 45,152 dollars | 49,222 dollars |
| MAE | 31,240 dollars | 33,708 dollars |
| Mean error, prediction minus published value | 4,408 dollars | 6,794 dollars |
| MSE in standardised units, without the penalty | 0.1542 | 0.1833 |

| Figure | Value |
|---|---|
| Parameters | 4,801 |
| Training loss in epoch 200, data loss plus L2 penalty | 0.1715 |
| Training time, 200 epochs | 17.9 s |
| Fingerprint of the weights | `ad8a93d75e5cffe293d02dc1ae55c453f496cf935819061fe852111a7f9a8069` |

The parameter count is also a closed form: $(8 \times 64 + 64) + (64 \times 64 + 64) + (64 \times 1 + 1) = 576 + 4{,}160 + 65 = 4{,}801$.

The test RMSE is $49{,}222 / 206{,}663 = 23.8$ percent of the mean house value of the training fold. The gap between the folds is $0.8458 - 0.8231 = 0.0227$ in $R^2$ and $49{,}222 - 45{,}152 = 4{,}070$ dollars in RMSE: the network fits the rows it trained on somewhat better than the rows it did not, as expected, and the gap is small beside the error itself.

### Against two baselines

Both baselines are fitted on the training fold and scored on the test fold, by the same evaluation command.

| Model | Test RMSE | Test MAE | Test $R^2$ |
|---|---|---|---|
| The training mean, 206,663 dollars for every block group | 117,040 dollars | 92,511 dollars | -0.0001 |
| A least-squares line on the eight standardised features | 70,477 dollars | 52,597 dollars | 0.6374 |
| This network | 49,222 dollars | 33,708 dollars | 0.8231 |

The mean's $R^2$ is not exactly zero because $R^2$ is measured against the mean of the test fold, and the training mean is a slightly different number. The line is what a network with no hidden layer could reach at best under the same loss. The two hidden layers take the RMSE from 70,477 to 49,222 dollars, a reduction of $(70{,}477 - 49{,}222) / 70{,}477 = 30.2$ percent.

### At the census cap

The census recorded every median value above the cap as 500,001 dollars. That is the value of 965 of the 20,640 block groups: 758 in the training fold and 207 in the test fold.

| Part of the test fold | Block groups | RMSE | MAE | Mean prediction | Mean error |
|---|---|---|---|---|---|
| At the cap | 207 | 71,679 dollars | 44,172 dollars | 468,755 dollars | -31,246 dollars |
| Below the cap | 3,921 | 47,744 dollars | 33,155 dollars | 200,994 dollars | 8,802 dollars |

For the 207 capped block groups the network predicts 468,755 dollars on average, 31,246 dollars under the recorded value. The recorded value is itself a floor, not the true median, so the error against the true value of those homes is larger than this table can show and cannot be measured from this data. Below the cap the network predicts 8,802 dollars too high on average. The two parts combine to the test fold's mean error: $(207 \times (-31{,}246) + 3{,}921 \times 8{,}802) / 4{,}128 = 6{,}794$ dollars.

### The training log

```text
loading California housing from cal_housing_cache
  train: (16512, 8)    test: (4128, 8)
  target: mean $206,663, standard deviation $114,978 (training fold)
  parameters 4,801
training for 200 epochs, batch_size=256 (65 steps/epoch), seed=0

epoch   1 | loss 0.8192 | train_mse 0.8171 | lr 0.009936
epoch  20 | loss 0.2274 | train_mse 0.2154 | lr 0.008850
epoch  40 | loss 0.2128 | train_mse 0.1999 | lr 0.007937
epoch  60 | loss 0.1990 | train_mse 0.1864 | lr 0.007195
epoch  80 | loss 0.1961 | train_mse 0.1833 | lr 0.006579
epoch 100 | loss 0.1955 | train_mse 0.1823 | lr 0.006061
epoch 120 | loss 0.1878 | train_mse 0.1745 | lr 0.005618
epoch 140 | loss 0.1834 | train_mse 0.1699 | lr 0.005236
epoch 160 | loss 0.1812 | train_mse 0.1675 | lr 0.004902
epoch 180 | loss 0.1775 | train_mse 0.1637 | lr 0.004609
epoch 200 | loss 0.1715 | train_mse 0.1575 | lr 0.004348

trained in 17.9 s
wrote weights to cal_housing_weights.npz
weights sha256 ad8a93d75e5cffe293d02dc1ae55c453f496cf935819061fe852111a7f9a8069
rounded sha256 8f70c3889adacc9ac64557907111ad41b332ef958bcd04baf23e429f72cb507b
```

The `loss` column is the mean over the epoch's batches of the mean squared error plus the L2 penalty, and `train_mse` is the same mean of the mean squared error alone, both in standardised units. In epoch 200 the penalty is $0.1715 - 0.1575 = 0.0140$, or 8.2 percent of the loss. `train_mse` is averaged while the weights are still moving, which is why its last value, 0.1575, is not the 0.1542 that the evaluation measures on the training fold with the final weights.

### The evaluation report

```text
restoring weights from cal_housing_weights.npz
loading California housing from cal_housing_cache
  parameters 4,801
  weights    sha256 ad8a93d75e5cffe293d02dc1ae55c453f496cf935819061fe852111a7f9a8069
  rounded    sha256 8f70c3889adacc9ac64557907111ad41b332ef958bcd04baf23e429f72cb507b
  split      seed 0: 16,512 training and 4,128 test block groups

[train]  n=16,512
  MSE (standardised units)  0.1542
  RMSE (dollars)            $45,152
  MAE  (dollars)            $31,240
  mean error (dollars)      $4,408
  R^2                       0.8458

[test]  n=4,128
  MSE (standardised units)  0.1833
  RMSE (dollars)            $49,222
  MAE  (dollars)            $33,708
  mean error (dollars)      $6,794
  R^2                       0.8231

Test fold by top-coding (the census records every value above the cap as $500,001):
  at the cap     n=207  RMSE $71,679  MAE $44,172  mean prediction $468,755  mean error -$31,246
  below the cap  n=3,921  RMSE $47,744  MAE $33,155  mean prediction $200,994  mean error $8,802
  the training fold holds 758 block groups at the cap

Baselines on the test fold, fitted on the training fold:
  training mean         RMSE $117,040  MAE $92,511  R^2 -0.0001
  linear least squares  RMSE $70,477  MAE $52,597  R^2 0.6374
  this network          RMSE $49,222  MAE $33,708  R^2 0.8231
```

## Repeatability

The fingerprint above was printed four times on 2026-10-05, on the one machine:

1. by the project's scripts as they stood before version 1.0.0, which read the data through scikit-learn 1.9.0;
2. by this package, reading the archive itself;
3. by this package again in a second, freshly created environment, which is the run reported on this page;
4. by this package under NumPy 2.5.3 in place of the locked 2.3.5.

So restructuring the code into a package and replacing the scikit-learn loader changed nothing in the model: the raw arrays are identical, the standardised folds are identical, and the weights are identical bit for bit. The first and second runs also printed the same test figures to every digit shown (record [0004](adr/0004-statlib-archive-with-checksum.md)). The fourth run shows that on this machine the result survived one change of NumPy version; it is one observation, and the pin stays (record [0003](adr/0003-pin-numpy-for-bit-reproducibility.md)).

On 2026-12-24 seed 0 was trained with 1, 4 and 12 threads. All three runs gave the documented weights bit for bit. The MNIST and Fashion-MNIST projects, whose matrices are larger, see the last digits change with the number of threads. Another processor was not tried.

## Other seeds

Nine more runs, identical except for `--seed`. The seed fixes the split as well as the initial weights, so each row is a different network scored on a different test fold.

```bash
uv run python -m california_housing_regression.train --seed 1 --weights seed1.npz
uv run python -m california_housing_regression.evaluate --seed 1 --weights seed1.npz
```

| Seed | Test $R^2$ | Test RMSE | Test MAE | Test mean error | Training $R^2$ | Linear baseline, test $R^2$ | Mean prediction at the cap |
|---|---|---|---|---|---|---|---|
| 0 | 0.8231 | 49,222 | 33,708 | 6,794 | 0.8458 | 0.6374 | 468,755 |
| 1 | 0.8135 | 49,593 | 33,692 | 2,125 | 0.8417 | 0.6232 | 457,814 |
| 2 | 0.8074 | 50,710 | 34,647 | 4,182 | 0.8448 | 0.6155 | 451,827 |
| 3 | 0.7883 | 52,456 | 35,704 | 8,962 | 0.8407 | 0.5817 | 466,752 |
| 4 | 0.7948 | 52,654 | 34,513 | -1,211 | 0.8447 | 0.5614 | 437,186 |
| 5 | 0.7906 | 52,638 | 34,675 | 1,161 | 0.8496 | 0.5947 | 440,856 |
| 6 | 0.7998 | 51,820 | 34,383 | 414 | 0.8427 | 0.6023 | 449,089 |
| 7 | 0.8024 | 51,997 | 34,508 | -11,597 | 0.8370 | 0.5971 | 428,325 |
| 8 | 0.8147 | 49,458 | 33,300 | -5,220 | 0.8448 | 0.6067 | 437,822 |
| 9 | 0.8073 | 51,077 | 34,123 | 2,883 | 0.8471 | 0.6188 | 455,356 |

The documented seed is the best of the ten. The test $R^2$ runs from 0.7883 to 0.8231, with a mean of 0.8042. In all ten the network is far above the linear baseline and predicts the capped block groups tens of thousands of dollars too low.

### The split or the start?

With the split of seed 0 kept and the global generator started from 1 to 7 instead, so that only the initial weights and the shuffles change, the test $R^2$ was 0.8207, 0.8218, 0.8233, 0.8178, 0.8179, 0.8244 and 0.8292. Even the lowest of the seven is above each of the other nine seeds in the table. So most of the spread between seeds comes from which block groups are tested, and the test fold of seed 0 is an easy one. These runs used the package's `fit` from a scratch script; the commands have no option for them.

## By price

Printed by `uv run python scripts/how_wrong.py` for the documented weights. Errors are prediction minus published value, in dollars.

```text
at most  25,000 dollars away: 54.2% of 4,128
at most  50,000 dollars away: 79.1% of 4,128
at most 100,000 dollars away: 94.9% of 4,128

by published value         number   mean error      RMSE
  under $100,000              740      +21,655    39,015
  $100,000 to $150,000        754      +19,638    40,535
  $150,000 to $200,000        888      +12,258    36,932
  $200,000 to $250,000        559       +8,378    45,596
  $250,000 to $300,000        399       +1,775    55,222
  $300,000 to $400,000        429      -13,174    66,506
  $400,000 or more            359      -37,355    77,363

by predicted value         number   mean error      RMSE
  under $100,000              549       +5,543    21,701
  $100,000 to $150,000        790       +4,313    31,831
  $150,000 to $200,000        885       +2,085    45,626
  $200,000 to $250,000        654       +5,945    52,221
  $250,000 to $300,000        438      +11,436    61,174
  $300,000 to $400,000        467      +11,216    70,404
  $400,000 or more            345      +16,277    62,851

recorded at the cap of $500,001: 207; predicted above it: 80, of which 68 are at it
```

Sorted by the published value, cheap block groups look badly over-predicted. Sorted by the prediction, which is all a user has, the mean error under 100,000 dollars is 5,543. Selecting by the truth selects the errors too. With seed 1 the two figures are +13,068 and -7,241, with seed 2 +21,028 and +955, so the first is no correction for the second.

Half of the predictions are within 22,714 dollars, and 79 percent within the RMSE. The largest 5 percent of the errors, 206 of 4,128, make up 49 percent of the sum of squares.

## New places

Printed by `uv run python scripts/new_places.py`. Every block group is tested once, by a network that did not see its group. First the block groups are dealt singly into five groups at random, then in whole squares of one degree: 55 squares, dealt from the fullest to the emptiest, each to the smallest group so far, which gives five groups of exactly 4,128.

```text
Every block group dealt by itself
  group 1 of 5: 4,128 block groups, the network's RMSE is $52,389; income weight 0.03
  group 2 of 5: 4,128 block groups, the network's RMSE is $49,005; income weight 0.1
  group 3 of 5: 4,128 block groups, the network's RMSE is $51,819; income weight 0.03
  group 4 of 5: 4,128 block groups, the network's RMSE is $52,079; income weight 0.1
  group 5 of 5: 4,128 block groups, the network's RMSE is $49,122; income weight 0.1
                          RMSE        MAE      R^2
  training mean        $115,397   $ 91,174   -0.0001
  least-squares line   $ 72,699   $ 53,163   0.6031
  line with products   $ 61,048   $ 42,976   0.7201
  five nearest         $ 51,701   $ 32,914   0.7993
  ten, place + income  $ 46,880   $ 29,662   0.8349
  network              $ 50,905   $ 33,992   0.8054

Whole squares, side in degrees: 1
  group 1 of 5: 4,128 block groups, the network's RMSE is $77,134; income weight 3
  group 2 of 5: 4,128 block groups, the network's RMSE is $72,119; income weight 1
  group 3 of 5: 4,128 block groups, the network's RMSE is $62,561; income weight 1
  group 4 of 5: 4,128 block groups, the network's RMSE is $51,448; income weight 1
  group 5 of 5: 4,128 block groups, the network's RMSE is $54,335; income weight 3
                          RMSE        MAE      R^2
  training mean        $117,518   $ 92,791   -0.0372
  least-squares line   $ 75,300   $ 55,041   0.5742
  line with products   $ 65,532   $ 46,328   0.6775
  five nearest         $101,609   $ 74,213   0.2246
  ten, place + income  $ 75,863   $ 52,257   0.5678
  network              $ 64,287   $ 44,283   0.6896
```

- **The strongest rival among known neighbours.** "Ten, place + income" is the mean published value of the ten training block groups that are nearest when the squared distance is latitude, longitude times 0.8, and the income in standard deviations times a weight. In the usual test it beats the network by 4,025 dollars in RMSE and by 4,330 in MAE. A reviewer proposed it; up to version 1.1.0 the strongest rival here was the five nearest.
- **How the weight is chosen.** For each of the five tests anew, from its four training groups alone: each of the four is predicted from the other three with the weights 0.03, 0.1, 0.3, 1 and 3 (degrees for one standard deviation), every fourth row is asked, and the weight with the smallest squared error is taken. The chosen weights stand in the output. In squares, the income counts far more than among neighbours. The number ten was fixed beforehand, from the review, and not chosen this way. The network's settings were not tuned either.
- **The line with products.** A least-squares line with 44 columns and an intercept: the eight inputs, their eight squares and their 28 products, where rooms, bedrooms, population and people per household enter as logarithms. All scaling and the fit use the four training groups only, and nothing is tuned. The form was not found blindly: a reviewer tried several variants with the scored data in view, so its figures are a little too kind to it. The logarithms matter. Without them, a few huge values rule the fit, and the RMSE is 172,072 dollars in the usual test and between 149,126 and 596,746 in the six cuts below.
- **The five nearest.** The mean published value of the five nearest training block groups, by latitude and longitude alone, has almost the network's RMSE in the usual test and a lower MAE. In the test fold of seed 0, 54.6 percent of the block groups have a training block group with the same coordinates, which the file gives to two decimals, and 76.9 percent have one within a kilometre.
- **In whole squares** the network's RMSE grows by 26 percent, that of the ten with place and income by 62 percent, that of the five nearest by 97 percent, the line's by 4 percent, and that of the line with products by 7 percent. The network is 1,245 dollars ahead of the line with products there, which is less than another start of its weights can change: two gave 66,676 and 65,780.
- **Smaller squares.** With `--side 0.1`, about ten kilometres, the RMSE is 54,035 dollars for the network, 76,094 for the five nearest, 57,182 for the ten with place and income, 73,221 for the line, 62,128 for the line with products and 115,642 for the mean. In such small squares the network is ahead of all five.
- **Edges.** A tested block group at the edge of a square can still have a close neighbour in the training part, so even this test is somewhat kind.
- **Another cut of the map.** The option `--shift` moves the borders of the squares to the north and to the east. RMSE in dollars, one start of the weights (seed 0):

| Shift, in degrees | Network | Line with products | Line | Ten, place + income | Five nearest | Training mean | Block groups in the largest group |
|---|---|---|---|---|---|---|---|
| 0, 0 | 64,287 | 65,532 | 75,300 | 75,863 | 101,609 | 117,518 | 4,128 |
| 0.5, 0 | 61,134 | 64,662 | 74,593 | 77,323 | 110,477 | 117,689 | 5,553 |
| 0, 0.5 | 67,212 | 65,215 | 74,560 | 73,300 | 103,241 | 118,826 | 4,128 |
| 0.25, 0.25 | 68,747 | 68,241 | 75,826 | 78,719 | 108,724 | 121,707 | 6,750 |
| 0.75, 0.75 | 64,448 | 64,294 | 75,156 | 82,452 | 121,411 | 116,796 | 4,473 |
| 0.5, 0.5 | 80,702 | 66,261 | 74,319 | 78,487 | 154,604 | 119,446 | 7,239 |
| Mean of the six | 67,755 | 65,701 | 74,959 | 77,691 | 116,678 | 118,664 | |

The network's figures in this table come from runs with one thread. In two cuts the number of threads changes them: 64,502 dollars with 2 threads and 64,837 with 12 at 0.75, 0.75, and 80,700 with 2 or 12 at 0.5, 0.5. A rounding in the last digit grows during the training there. In the page's own cut, 1, 2 and 12 threads gave the same RMSE.

Over the six cuts, the network is ahead of the line with products twice and behind it four times. In the last row it loses to the plain line as well, and it did so from another start too (78,094). One group accounts for it, with an RMSE of 139,621. It holds the area around San Diego, 1,608 block groups between 32.54 and 33.49 degrees north, while only 97 block groups south of 33 degrees remain in training. There the mean published value is 197,056 dollars, and the network predicts 336,919 on average (RMSE 186,369), the line 213,421 (RMSE 70,290), and the line with products 231,123 (RMSE 71,583). The network extrapolates. The largest single error is a prediction of 738,411 for 187,500, and leaving out the five largest errors changes the total by less than 400 dollars, so it is not a matter of a few rows.

## Limits of the claim

- **It is one run, and the best of ten.** The headline is seed 0. Read the result as "about 0.79 to 0.82", or take the cross-validated 0.8054, and quote a figure with its seed.
- **The top-coded rows have no true value.** 207 of the 4,128 test rows record the cap, not the median value. Every error on this page is against the recorded value, so the figures say how well the network reproduces the census table, and understate the error on the most expensive block groups by an unknown amount.
- **The errors are not uniform.** An RMSE of 49,222 dollars is 23.8 percent of the mean value. For a block group worth 100,000 dollars the same absolute error is a much larger fraction; see the price bands.
- **The network is off on average too,** by +6,794 dollars on the test fold and +4,408 dollars on the training fold in the documented run, and by between -11,597 and +8,962 dollars on the test folds of the other nine seeds. A least-squares fit has zero mean error on its training data by construction; this network, stopped after 200 epochs of mini-batch steps, does not.
- **No validation set was held out.** The settings were fixed before this evaluation and were not tuned as part of it; the run trains on the whole training fold, and the test fold is used only to report. The figure is not evidence that these settings are the best ones. Anyone who changes a setting and compares test figures is tuning on the test fold.
- **It is not shown that this table needs a network.** Against the five rivals measured here, the network loses among known neighbours, and in whole squares of a degree a line with 44 columns does about as well. Other rules, and other settings of the network, may do better than either.
- **A random split ignores geography.** Neighbouring block groups resemble each other, and latitude and longitude are features, so a test row usually has near neighbours in the training fold. For a region the network has not seen, use the figures under New places. For gaps between known block groups, the rule of place and income is more accurate than the network.
- **The data is the 1990 census.** The dollar figures are 1990 dollars, and the model is not a valuation tool for any later year.
- **Bit-identity is local.** It was shown on one processor. The split uses NumPy's `default_rng`, whose stream is not promised to stay the same across NumPy versions, and the matrix products go through the linear algebra library in the wheel, so the version is pinned.
- **The training time is a wall-clock reading** on a laptop that was running other work at the same time. The five 200-epoch runs made that day with this package printed 20.9, 17.7, 17.7, 19.0 and 17.9 s, so read it as "about 20 seconds".

## Use

- 2026-10-05: the series itself. `nn-008` sends its readers here as the place where the series meets mean squared error, which no post derives. No use outside the series is recorded yet.
