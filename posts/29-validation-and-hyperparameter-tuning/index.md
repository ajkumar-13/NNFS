# 29 - Validation and hyperparameter tuning

> **TL;DR.** Nobody learns the learning rate. Somebody has to choose it, usually by trying several values and comparing the scores. In this post we do that properly, with a third set of data and with k-fold cross-validation, and we measure what it costs to do it badly. Three of the mistakes hide in a single line of code each, and none of them raises an error.

![Five rows, folds 1 to 5, each a strip of the five parts A to E of the 300 spiral points of seed 0, 60 points each, with part i in blue as the validation part of fold i and the other four, 240 points, training a new network with learning rate 0.1 and 64 hidden neurons. The validation accuracies are 0.800, 0.817, 0.717, 0.800 and 0.733, mean 0.773. A sixth row, the final model, trains on all 300 points, training accuracy 0.927, and is scored once on a test set of 300 further points that the search never used: 0.793, 238 of 300.](diagrams/01-kfold-and-test-set.svg)

*The whole procedure on seed 0. The test set on the right waits until the end.*

<details>
<summary>In a hurry? The whole post in one minute</summary>

Reading the full post? Leave this closed, because it gives away the answers.

- **A score that helped to choose is too kind.** The best of several scores belongs in part to the luckiest candidate. So we choose on validation data, and report a number from a test set that took no part.
- **The damage depends on the race.** The best of eight test accuracies was too high by 0.05 to 1.8 points on 300 test points, and by 2.9 to 5.0 points on 60.
- **In k-fold cross-validation, every point validates once.** On our 300 points, the 5-fold mean scattered 2.6 times less than a single split.
- **Shuffle once, before the cut.** On data sorted by class, the unshuffled folds scored 0.120, where guessing gives 0.333.
- **Big differences hold, small ones do not.** Rates of 0.5 and 1.0 lost on all five seeds. Between 0.05 and 0.1, our runs do not decide.
- **Anything that is fitted to data belongs inside the fold loop.** One line outside it turned pure noise into an accuracy of 0.887.

**Have ten minutes?** Read [Section 2](#2-the-three-way-split) for the lucky winner, and [Section 6](#6-data-leakage-the-silent-failure-mode) for the leak.

</details>

> **Before you start.**
>
> **Prerequisites:** [Post 28 - Generalisation and testing](nn-028).
>
> **Safe to skip?** Yes, if you can write a k-fold split that validates every sample exactly once, say what a test accuracy is worth after it has picked a learning rate, and put a preprocessing step in the right place of a cross-validation loop.
>
> **After reading, you will be able to:**
>
> - State why the test set is touched exactly once and what reusing it for tuning does to the reported number.
> - Implement k_fold_split in NumPy so that every sample is validated exactly once.
> - Compare hyperparameter candidates by their k-fold scores and read the result against its spread.
> - Recognise the common forms of data leakage and state the preprocessing rules that prevent them.

---

## 1. The question: how can a search leave a test number worth trusting?

On a wet Saturday, thirty children throw paper planes through a school gym, one throw each. The longest flies 31 metres. The toy shop is so pleased that it sells the plane as a kit and prints the 31 on the box. On Monday, the winner throws the same plane ten more times. It flies 24 metres on average.

Nobody has cheated. Every throw is part plane and part moment: the wrist, the air, somebody opening a door. The longest of thirty throws usually belongs to a good plane that also had a good moment. Monday's throws took no part in the choice, so theirs is the number for the box.

In a neural network, training finds the **parameters**, the weights and biases. The **hyperparameters** have to be set before it starts: the layers, their width and activation, the optimiser with its learning rate, momentum and decay, the number of epochs, and the scale of the first weights ([post 33](nn-033)).

To choose them, we let several settings compete on data that they have not trained on. A measured accuracy is the true one plus the luck of its points, so the winner is a little like our plane. **When a score has picked the winner, what can we still report as its accuracy on new data?**

## 2. The three-way split

Not that score. We need a Saturday and a Monday, so the data are cut into three parts that share no point:

| Part | Typical share | What it decides | How often |
|---|:---:|---|---|
| **Training** | 60 to 80% | the weights and biases | every update |
| **Validation** | 10 to 20% | the hyperparameters | every experiment |
| **Test** | 10 to 20% | nothing: it gives the report | once |

A **candidate** is one setting of the hyperparameters. The work goes like this:

1. Train every candidate on the training set.
2. Score each on the validation set, and choose the best. Decide beforehand whether accuracy or loss counts, because the two can disagree ([post 28](nn-028)).
3. Train the winner again on training and validation data together, if you like.
4. Score it on the test set, once, and report the number.

> **Watch out.** The test number disappoints, you change the learning rate, and you test again. Now the test set has helped to choose, and it has become a second validation set. If the shop tries planes until one does well on a Monday, Monday is just another contest.

What does this cost? For each of five seeds, we train eight networks on 300 spiral points, with learning rates from 0.01 to 0.1. Then we draw 200 test sets of 300 points. On each, we do what is forbidden: we pick the network with the best test accuracy, and report that accuracy. Another 30,000 points tell us how good it really is.

> **Predict first.** The eight networks turn out differently from seed to seed. On one seed, the best of them is truly four points better than all the others. On another, five of the eight are within two points of each other. On which seed is the reported accuracy more inflated, on average?
>
> - **A.** On the first, because the winner has the higher score
> - **B.** On the second, because the networks are so close
> - **C.** On both alike, because eight networks compete on 300 points each time

<details>
<summary>Check your prediction</summary>

**B.** On the second seed, the report was 1.8 points too high on average, and on the first only 0.05. A network that is far ahead usually wins, on lucky and unlucky test sets alike, so its luck averages out. Among equals, it is the luck that decides, and so the winner is mostly a lucky one. More candidates or fewer points also give luck more room.

![A dot plot with one row per seed 0 to 4 of the mean, over 200 test sets, of the reported test accuracy minus the accuracy on 30,000 further points, in percentage points, beside a dotted line at zero. Chosen by test accuracy on 60 points, red diamonds: 3.29, 2.86, 4.74, 5.02 and 3.68. On 300 points, hollow red circles: 0.53, 0.05, 1.24, 1.82 and 0.62. Chosen on one set and reported on the next, blue squares: 0.02, −0.21, 0.15, 0.11 and −0.18.](diagrams/02-test-set-tuning.svg)

*How far the reported accuracy lies above the true one, on average. For the blue squares, one set chose the network, and the next one gave the report.*

With test sets of 300 points, the report is too high by 0.05 to 1.8 points on average, and with 60 points by 2.9 to 5.0. The blue squares are the three-way split. They miss the truth by 0.21 points at most, in either direction.

</details>

By the formula of post 28, an accuracy of 0.8 is measured as $0.8 \pm 0.023$ on 300 points, and as $0.8 \pm 0.052$ on 60. The average bias stays below this scatter on every seed, so a single report will not betray it: with 300 points, on every seed, 31 to 96 of the 200 reports even came out below the truth.

<details>
<summary>Show the script's output</summary>

[`test_set_tuning.py`](codebox), for the seed with the largest bias, and the three averages. "Further" are the 30,000 points.

```text
seed 3  accuracy on the 30,000 further points, per candidate: [0.732 0.75  0.767 0.754 0.681 0.742 0.762 0.759]
        200 test sets of 300: chosen by test accuracy, mean (test - further) +0.0182, positive on 169, negative on 31
        chosen on one set, reported on the next: mean (test - further) +0.0011
chosen by test accuracy, 300 points      over the five seeds: +0.0005 to +0.0182, mean +0.0085
chosen by test accuracy, 60 points       over the five seeds: +0.0286 to +0.0502, mean +0.0392
chosen on one set, reported on the next  over the five seeds: -0.0021 to +0.0015, mean -0.0002
```

</details>

## 3. k-fold cross-validation

A fifth of our 300 points makes a validation set of 60, with a scatter of about 5 points. **k-fold cross-validation** gets more out of the same data by letting the validation part rotate:

1. Shuffle the data once, and cut it into $k$ equal parts, the **folds**. We take $k = 5$.
2. For each fold $i$, train a *new* network on the other four, and measure its accuracy $E_i$ on fold $i$.
3. The score of the candidate is the mean, $\bar{E} = \frac{1}{5} \sum_{i=1}^{5} E_i$.

Every point is validated once, by a network that did not train on it, so $\bar{E}$ is an accuracy over 300 points and not over 60.

If the five $E_i$ were independent, their mean would scatter $\sqrt{5} \approx 2.24$ times less than a single one. But any two of the five networks share three of their four training folds. So we measured it. Only the shuffle changes, and the data, the learning rate and the first weights stay:

![Eight rows, shuffles 0 to 7 of the same 300 points of seed 0 with learning rate 0.1 and the same initial weights, each a green band over its five fold accuracies with a tick per fold and a blue dot at their mean, from 0.717 to 0.817 with mean 0.773 for shuffle 0 to 0.600 to 0.850 with mean 0.737 for shuffle 3. A last row is a blue band over the eight means, 0.723 to 0.800. The 40 single folds have a standard deviation of 0.064, the eight means one of 0.025.](diagrams/03-steadiness.svg)

*Eight shuffles of one dataset. Each green tick is what a single split of 60 points would have told us.*

One and the same setting gets anything from 0.600 to 0.883 on a single split. The 5-fold means stay between 0.723 and 0.800, and scatter 2.59 times less. (From only eight means, that factor is rough.)

> **Watch out.** All eight means come from the same 300 points. No shuffle removes the luck of having drawn these, so the blue band shows only part of the uncertainty.

<details>
<summary>Show the script's output</summary>

From [`steadiness.py`](codebox). As everywhere in this post, the standard deviation is that of `np.std`, which divides by the number of values.

```text
one split of 60 (40 values):  0.600 to 0.883, standard deviation 0.064
5-fold mean (8 values):       0.723 to 0.800, standard deviation 0.025
ratio of the standard deviations 2.59   sqrt(5) = 2.24
```

</details>

The price is $k$ trainings for each candidate. Kohavi (1995) compared cross-validation with the bootstrap on real datasets, and recommended ten stratified folds (Section 7) for choosing a model. The test set does not rotate. It stays outside.

## 4. A minimal k-fold implementation

```python
def k_fold_indices(n, k=5, shuffle=True, seed=0):
    """Yield (train_idx, val_idx) for each of the k folds of n samples."""
    idx = np.arange(n)
    if shuffle:
        np.random.default_rng(seed).shuffle(idx)    # a generator of its own, shuffled once

    folds = np.array_split(idx, k)                  # sizes differ by at most one
    for i in range(k):
        val_idx = folds[i]
        train_idx = np.concatenate([folds[j] for j in range(k) if j != i])
        yield train_idx, val_idx


def k_fold_split(X, y, k=5, shuffle=True, seed=0):
    """Yield (train_X, train_y, val_X, val_y) for each fold."""
    for train_idx, val_idx in k_fold_indices(len(X), k, shuffle, seed):
        yield X[train_idx], y[train_idx], X[val_idx], y[val_idx]
```

The shuffle has a generator of its own, so a split does not disturb the global stream that `spiral_data` and `Layer_Dense` draw from.

> **Tip.** Score all candidates on the same folds, with one split seed. In Section 3, the shuffle alone moved one setting from 0.723 to 0.800.

`np.array_split` gives the first folds one sample more if $k$ does not divide $n$. **A fold size of `n // k` loses the remainder**: for 300 points and $k = 7$, six points are never validated, and no error appears.

> **Find the mistake.** A colleague moves the shuffle into the loop: before each of the five folds, all 300 row numbers are shuffled again, and the first 60 become the validation part. "It never trains on its own validation points," they say, "and more shuffling can only be fairer." What is lost?

<details>
<summary>Show the mistake</summary>

**The folds no longer share out the points.** A point escapes each draw with probability 0.8, and all five with $0.8^5 \approx 0.33$. So on average, 98 of the 300 points are never validated, and others more than once. Each single score is honest, but their mean is no longer an accuracy over all 300 points.

</details>

What if we leave out the shuffle? `spiral_data` returns its points sorted by class, 100 of each.

> **Predict first.** On shuffled folds, a learning rate of 0.05 scores 0.770. We cut the same 300 points into five folds *without* a shuffle. What is the 5-fold mean now?
>
> - **A.** Still about 0.77, because each point is validated once, as before
> - **B.** About 0.33, because the network can only guess
> - **C.** Far below 0.33, because the training parts lack whole stretches of an arm

<details>
<summary>Check your prediction</summary>

**C.** It is 0.120. The first fold holds 60 points of the first class and nothing else, a whole stretch of one spiral arm. The network has never seen a point of this class there. Yet it does not guess: it has learned the other arms, and gives their classes. In that fold, it gets 5 percent right.

</details>

<details>
<summary>Show the checks, and both kinds of folds</summary>

[`kfold.py`](codebox) checks the split, and then trains on the folds of both kinds.

```text
n=300 k=5  validation sizes [60, 60, 60, 60, 60]  every sample validated once: True  largest train/validation overlap: 0  train + validation = n: True
n=300 k=7  validation sizes [43, 43, 43, 43, 43, 43, 42]  every sample validated once: True  largest train/validation overlap: 0  train + validation = n: True
same seed, same folds: True   other seed, same folds: False
global random stream untouched by the split: True
classes per validation fold, shuffled: [[18, 24, 18], [22, 19, 19], [17, 16, 27], [21, 21, 18], [22, 20, 18]]
```

```text
n=300 k=5  fold size 60  samples validated 300  never validated 0
n=300 k=7  fold size 42  samples validated 294  never validated 6
```

```text
shuffle=False  classes per validation fold [[60, 0, 0], [40, 20, 0], [0, 60, 0], [0, 20, 40], [0, 0, 60]]
               fold accuracies [0.05  0.167 0.217 0.133 0.033]  mean 0.120
shuffle=True   classes per validation fold [[18, 24, 18], [22, 19, 19], [17, 16, 27], [21, 21, 18], [22, 20, 18]]
               fold accuracies [0.733 0.8   0.783 0.85  0.683]  mean 0.770
```

</details>

## 5. Comparing learning rates with k-fold

For each candidate, we train a new network in every fold, with 1,000 full-batch updates of the Adam of [post 27](nn-027), and score it forward only, as in [post 28](nn-028). We try five learning rates on five seeds. Each seed has its own points, folds and first weights.

<details>
<summary>Show the function, and the exact setup</summary>

```python
def k_fold_accuracies(X, y, learning_rate, n_neurons=64, k=5, seed=0):
    """The k validation accuracies of one candidate, on folds and initial weights fixed by seed."""
    fold_accs = []
    for tr_X, tr_y, va_X, va_y in k_fold_split(X, y, k=k, seed=seed):
        model = train(tr_X, tr_y, learning_rate, n_neurons, seed=100 + seed)   # a new network every fold
        fold_accs.append(accuracy(model, va_X, va_y))
    return np.array(fold_accs)
```

The setup is the same for all training runs of this post. `nnfs.init()` sets float32. For seed $s$, `np.random.seed(s)` is followed by `spiral_data(samples=100, classes=3)`, and a second call draws the test set. The network is `Layer_Dense(2, 64)`, ReLU, `Layer_Dense(64, 3)`, and softmax with cross-entropy, with the classes of posts [16](nn-016) and [19](nn-019). The weights are drawn after `np.random.seed(100 + s)`, so all folds, and all candidates of one width, start from the same weights. The optimiser is `Optimizer_Adam(learning_rate=lr)` without decay, and the folds come from `np.random.default_rng(s)`.

These runs are ten times shorter than those of posts 27 and 28, which also used a decay. So do not compare the accuracies.

</details>

![Seven rows, each a green band over seeds 0 to 4 of the 5-fold mean accuracy, with a tick per seed and a dot for seed 0, beside a dotted line at 0.333, guessing. Learning rate 0.01: 0.640 to 0.730; 0.05: 0.603 to 0.770, best in 1 of 5 seeds; 0.1: 0.713 to 0.797, best in 4 of 5 seeds; 0.5: 0.350 to 0.453; 1.0: 0.343 to 0.403. With 16 hidden neurons, 0.05: 0.423 to 0.537 and 0.1: 0.423 to 0.517.](diagrams/04-learning-rates-over-seeds.svg)

*Five learning rates $\alpha$ with 64 hidden neurons. The last two rows belong to [Section 8](#8-the-grid-search-loop).*

**The large rates are out.** On every seed, 0.5 and 1.0 stay below 0.46, and the three smaller rates reach at least 0.60.

**Between 0.05 and 0.1, nothing is settled.** On seed 0, the rate 0.1 leads by 0.003, which is *one* point out of 300. Over the five seeds, its lead is +0.003, +0.010, −0.023, +0.110 and +0.037. The runs favour 0.1, and do not establish it. The rate 0.01 is behind 0.1 on all five seeds, by 0.040 to 0.077.

> **Tip.** Translate a lead into samples before you believe it. Then hold it against the spread between folds, here 0.04 to 0.06 for these two rates on seed 0, and against other seeds. If it is smaller than both, call it a tie.

<details>
<summary>Show all five seeds</summary>

Seed 0, from [`search.py`](codebox):

```text
lr=0.01   mean_acc=0.720 std=0.053  folds [0.7   0.767 0.717 0.783 0.633]
lr=0.05   mean_acc=0.770 std=0.057  folds [0.733 0.8   0.783 0.85  0.683]
lr=0.1    mean_acc=0.773 std=0.040  folds [0.8   0.817 0.717 0.8   0.733]
lr=0.5    mean_acc=0.423 std=0.083  folds [0.5   0.45  0.267 0.483 0.417]
lr=1.0    mean_acc=0.347 std=0.058  folds [0.4   0.433 0.3   0.3   0.3  ]

seed 0  0.01: 0.720  0.05: 0.770  0.1: 0.773  0.5: 0.423  1.0: 0.347  | best 0.1, ahead of 0.05 by 0.003
best learning rate on each single fold: [[0.1], [0.1], [0.05], [0.05], [0.1]]
```

Seeds 1 to 4, from [`seeds_1_2.py`](codebox) and [`seeds_3_4.py`](codebox):

```text
learning rates   seed 1  0.01: 0.660  0.05: 0.727  0.1: 0.737  0.5: 0.350  1.0: 0.343  | best 0.1, ahead of 0.05 by 0.010
learning rates   seed 2  0.01: 0.640  0.05: 0.737  0.1: 0.713  0.5: 0.387  1.0: 0.360  | best 0.05, ahead of 0.1 by 0.023
learning rates   seed 3  0.01: 0.673  0.05: 0.603  0.1: 0.713  0.5: 0.453  1.0: 0.403  | best 0.1, ahead of 0.01 by 0.040
learning rates   seed 4  0.01: 0.730  0.05: 0.760  0.1: 0.797  0.5: 0.453  1.0: 0.403  | best 0.1, ahead of 0.05 by 0.037
```

</details>

## 6. Data leakage: the silent failure mode

**Data leakage** is any path on which information from the validation or test data reaches the training or the choice of a model. Tuning on the test set is one. Here are three more, and none of them raises an error.

**Preprocessing that is fitted to all the data.** Many steps before the network learn something themselves: the mean and standard deviation for scaling, a vocabulary, a choice of features. Fit them on the training part, and apply them unchanged to the other parts.

**Features from the future.** To forecast tomorrow's price, somebody uses a moving average that includes tomorrow. When the forecast is needed, that number does not exist. So data ordered in time are not shuffled: train on the past, and test on what came after.

**Features that stand in for the label.** Will this customer buy? The column "called to cancel the order" knows, but it is filled in only after an order. For a new customer, it is empty.

Rows that belong together, like the notes of one piano in post 28, also have to stay on one side of the split.

How much can the first kind do? Hastie, Tibshirani and Friedman describe an example, and ours is like it: 100 rows, 2,000 random features, and labels that are half 0 and half 1, in random order. On new rows, no classifier can do better than 0.5 on average.

We keep the 20 features whose class means differ most. A plain classifier then gives each row the class with the nearer mean, and is scored by 5-fold cross-validation, with a correct split.

> **Predict first.** The 20 features are selected once, on all 100 rows, before the folds are cut. Which accuracy does the cross-validation report?
>
> - **A.** About 0.9
> - **B.** About 0.7
> - **C.** About 0.5

<details>
<summary>Check your prediction</summary>

**A.** Over ten seeds, it reports 0.82 to 0.92, with a mean of 0.887. Among 2,000 random features, some agree with 100 labels by pure chance, and we picked exactly those. The selection had seen the labels of *all* rows, so the agreement also holds in the validation rows. It ends there: on 2,000 new rows, the same model scores 0.503. With the selection inside the fold loop, the cross-validation gives 0.523, close to chance.

![Three rows on an accuracy axis from 0.3 to 1.0 beside a dotted line at 0.5, chance on these random labels, each a band over ten seeds with a tick per seed and a dot at the mean. Features selected on all 100 rows, then 5-fold, in red: 0.82 to 0.92, mean 0.887. Selected again on the 80 training rows of each fold, in blue: 0.38 to 0.62, mean 0.523. The leaky pipeline's model on 2,000 new rows, in green: 0.49 to 0.52, mean 0.503.](diagrams/05-leakage.svg)

```text
selected before the split   [0.92 0.89 0.87 0.82 0.89 0.9  0.92 0.85 0.92 0.89]  mean 0.887
selected inside each fold   [0.58 0.48 0.55 0.38 0.58 0.62 0.46 0.49 0.57 0.52]  mean 0.523
leaky pipeline on new rows  [0.52 0.5  0.51 0.49 0.51 0.5  0.51 0.51 0.5  0.49]  mean 0.503
```

</details>

<details>
<summary>Show the right version</summary>

The selection stands inside the fold loop. The whole script is [`leakage.py`](codebox).

```python
def clean(X, y, seed):
    fold_accs = []
    for tr_X, tr_y, va_X, va_y in k_fold_split(X, y, k=5, seed=seed):
        columns = select_features(tr_X, tr_y)         # fitted on the training rows of this fold
        fold_accs.append(centroid_accuracy(tr_X[:, columns], tr_y, va_X[:, columns], va_y))
    return np.mean(fold_accs)
```

</details>

What a leak costs depends on the step. Scaling uses no labels: on the spiral, leaving out a fold moves the means by at most 0.029, where the features have a standard deviation of about 0.41. But you rarely know the size of a leak beforehand, so there is one rule for all: **split first, then fit every step on the training part only, inside the fold loop.**

> **Tip.** If one feature predicts suspiciously well, do not celebrate yet. First find out who writes it down, and when.

## 7. Picking $k$ and other practical defaults

With a few hundred or a few thousand samples, people usually take 5 or 10 folds, or fewer if training is slow.

<details>
<summary>Show the usual choice for other sizes</summary>

These are conventions, and the sizes are rough.

| Samples | Usual choice | Why |
|---|---|---|
| a million or more | one 80/10/10 split | 100,000 validation points have next to no noise, and $k$ trainings are expensive |
| 10,000 to a million | one split, or 5-fold | computing time against precision |
| 100 to 10,000 | 5-fold or 10-fold | the noise of a single validation part matters |
| under 100 | **leave-one-out**, which is k-fold with $k = n$ | every sample is needed for training |

Leave-one-out takes $n$ trainings. Its training sets are almost the same, so its estimate can vary a lot from dataset to dataset (Hastie, Tibshirani and Friedman, chapter 7).

</details>

**Stratified folds.** Our shuffled folds hold 16 to 27 points of a class, where 20 would be even. **Stratified** k-fold shuffles and cuts each class on its own, so that every fold gets its fair share. This matters most when a class is rare.

**The final network is usually a little better than its k-fold score.** It trains on all the data, and the folds on four fifths. At a rate of 0.1, our final networks score 0.03 to 0.10 more on the 30,000 further points than their 5-fold means, on all five seeds. (Different points are part of that comparison too.)

**The winner's k-fold score has been through a contest.** Luck pushes it up, the smaller training sets push it down, and we do not know which is stronger. So it is for choosing, and not for the report.

> **Good to know.** If you cannot spare a test set, **nested cross-validation** repeats the whole search inside each fold of an outer loop. With five folds in both, that is 25 trainings per candidate.

## 8. The grid-search loop

Which candidates do we measure? **Grid search** takes a few values of each hyperparameter, and tries every combination. [`grid.py`](codebox) tries two learning rates with two widths, 16 and 64 neurons.

**Sixteen neurons are too few.** On all five seeds, both settings with 64 beat both with 16 (the last rows of the figure in Section 5). The learning rate is as open as before.

On seed 0, the winner has a k-fold mean of 0.773. Trained again on all 300 points, it gets 0.927 of them right, and on the test set 238 of 300. **The number to report is 0.793.**

<details>
<summary>Show the script's output</summary>

```text
lr=0.05  n_neurons=16  mean_acc=0.537 std=0.066
lr=0.05  n_neurons=64  mean_acc=0.770 std=0.057
lr=0.1   n_neurons=16  mean_acc=0.423 std=0.060
lr=0.1   n_neurons=64  mean_acc=0.773 std=0.040

winner (learning rate, width): (0.1, 64)
k-fold mean of the winner 0.773
retrained on all 300 points: training accuracy 0.927, test accuracy 0.793 (238 of 300)
```

On seeds 1 to 4, the winners have k-fold means of 0.737, 0.737, 0.713 and 0.797, and test accuracies of 0.857, 0.713, 0.770 and 0.863.

</details>

A grid grows fast. Three values for each of four hyperparameters make 81 candidates, and 405 trainings with five folds. **Random search** draws every candidate at random, the learning rate usually on a logarithmic scale.

> **Predict first.** You tune a learning rate and a decay, and can afford 16 candidates. What you do not know: on your problem, the decay hardly matters. How many *different learning rates* do you get to see with a 4 by 4 grid, and how many with random search?
>
> - **A.** 16 and 16
> - **B.** 4 and 16
> - **C.** 4 and 4

<details>
<summary>Check your prediction</summary>

**B.** The grid tries each of its four learning rates four times, with four decays that make no difference. In random search, every draw brings a new learning rate. Bergstra and Bengio (2012) give this as the reason why random search found good settings with fewer trials than a grid: on most of their datasets, only a few of the hyperparameters really mattered.

</details>

**Bayesian optimisation** (Snoek, Larochelle and Adams, 2012) goes one step further. It fits a model to the scores so far, and lets it propose the next candidate.

## 9. Make it run: the splits, the searches and their spread

| Script | What it shows | Time |
|---|---|:---:|
| [`kfold.py`](codebox) | the split, its checks, two faulty splits | 10 s |
| [`test_set_tuning.py`](codebox) | the best of eight test accuracies | 35 s |
| [`steadiness.py`](codebox) | eight shuffles of one dataset | 25 s |
| [`search.py`](codebox), [`grid.py`](codebox) | both searches on seed 0 | 25 s, 20 s |
| [`seeds_1_2.py`](codebox), [`seeds_3_4.py`](codebox) | both searches on seeds 1 to 4 | 60 s each |
| [`leakage.py`](codebox) | the features selected from noise | 3 s |

## Case file: forty puppies and a sofa

The school below is invented. The numbers come from small training runs on made-up dogs.

A school trains truffle dogs for a year. A dog that does not take to it moves to a good sofa earlier. Can a network tell at the start which puppies will pass? The file has 160 dogs of past years, about half of which passed, and three columns:

| Column | Source |
|---|---|
| truffles found, out of ten hidden ones | the first day |
| weight | the first day |
| walks in the wood | the walk book |

You scale the columns with the mean and standard deviation of all 160 dogs. Then you put 40 dogs aside as a test set, and compare six settings of a small network on the other 120, with 5-fold cross-validation. The winner gets 0.942, and is trained on all 120.

Before you open the test set, the school asks about this spring's forty puppies, who started three weeks ago. The network says that all forty will fail.

> **Case question 1.** Three things deserve a second look. Which one explains the forty sofas?
>
> - **A.** The scaling
> - **B.** The choice among six settings
> - **C.** The walks

<details>
<summary>Check your answer</summary>

**C.** The walk book counts until a dog leaves. Dogs that pass have a year of walks in it, and dogs that fail have fewer, so the column knows the result. After three weeks, every puppy has only a few walks, and looks like a dog that went home early. Take the column out, or count only the first three weeks of every dog. The scaling is a real leak too, and goes inside the folds. But it uses no labels, and it would not send every puppy the same way. A lucky choice makes 0.942 a little too kind, and the network would still pass some puppies.

</details>

You repair what was wrong, and search again on the 120 dogs. The three best settings now lie within three dogs of each other. No network has been scored on the 40 test dogs. The school wants one honest number for its brochure.

> **Case question 2.** What do you do with the 40 dogs?
>
> - **A.** Score the winner on them, and report the result
> - **B.** Score the best three on them, and report the best result
> - **C.** Add them to the 120, search again, and report the winner's mean

<details>
<summary>Check your answer</summary>

**A.** The 5-fold means are 0.767, 0.742 and 0.742, too close to say which setting is best. That is no reason to call in the test set: whoever picks among three with it has turned it into Saturday. Plan C makes the search a little better, and leaves you without a Monday, because the winner's mean has been through the contest.

</details>

<details>
<summary>Close the case</summary>

The winner gets 28 of the 40 right. The brochure says 70 percent, and adds that with so few dogs, such a number scatters by about 7 points. We repeated the story with thirty made-up schools. In all thirty, the walks sent every puppy home. Plan B would have raised the brochure's number by 3.4 points on average, and the accuracy on new dogs by 0.3. The puppies stay for now.

</details>

## Common pitfalls

A last look at the traps, each of which you have now met:

1. Reporting the score that picked the winner.
2. Changing the model after the test, and testing again on the same data.
3. Shuffling data that are ordered in time, or not shuffling sorted data.
4. Calling a lead of one sample a win.
5. Fitting a preprocessing step on all the data, before the split.

## Further reading

- Bergstra, J. and Bengio, Y., *["Random Search for Hyper-Parameter Optimization"](https://jmlr.org/papers/v13/bergstra12a.html)* (Journal of Machine Learning Research, 2012).
- Hastie, T., Tibshirani, R., and Friedman, J., *[The Elements of Statistical Learning](https://hastie.su.domains/ElemStatLearn/)*, chapter 7, section 7.10 (Springer, 2009).
- Kaufman, S., Rosset, S., Perlich, C., and Stitelman, O., *["Leakage in Data Mining: Formulation, Detection, and Avoidance"](https://doi.org/10.1145/2382577.2382579)* (ACM Transactions on Knowledge Discovery from Data, 2012). A formal treatment of the leaks of Section 6.
- Kinsley, H. and Kukieła, D., *[Neural Networks from Scratch in Python](https://nnfs.io/)*, chapter 11 (2020).
- Kohavi, R., *["A Study of Cross-Validation and Bootstrap for Accuracy Estimation and Model Selection"](https://www.ijcai.org/Proceedings/95-2/Papers/016.pdf)* (IJCAI, 1995).
- Snoek, J., Larochelle, H., and Adams, R. P., *["Practical Bayesian Optimization of Machine Learning Algorithms"](https://arxiv.org/abs/1206.2944)* (NeurIPS, 2012).

## What to read next

- **[Post 30 - L1 and L2 regularisation](nn-030):** a penalty on large weights, whose strength $\lambda$ is the next hyperparameter to choose on validation data.
- **[Post 31 - Dropout](nn-031):** a second regulariser.
