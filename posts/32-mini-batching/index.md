# 32 - Mini-batching

> **TL;DR.** So far, every update has used the whole training set. In this post we cut it into small random batches and update after each one, so the updates become many and cheap, and each gradient only an estimate. We measure how rough it is, and let small batches race against the full set on our spiral. Who wins, and at what price?

![A worked schedule on the 300 rows of the spiral, each strip as wide as the rows it holds. In epoch 0 the full batch is one cell of 300 rows and one update, after which the optimiser's counter iterations reads 1; batches of 32 cut the same rows into nine cells of 32 and a last of 12, one forward pass, backward pass and update each, the counter reading 1 to 10. In later epochs the rows are shuffled again and the counter runs on: 11 to 20 in epoch 1, 9,991 to 10,000 in epoch 999.](diagrams/01-two-loops.svg)

*One epoch, which is one pass over the 300 training points, with the full set and with batches of 32. The optimiser's counter never restarts.*

<details>
<summary>In a hurry? The whole post in one minute</summary>

Reading the full post? Leave this closed, because it gives away the answers.

- **The gradient of a random batch is right on average, and rough each time.** On our network with fixed weights, a batch of 32 misses the full gradient by more than that gradient's own length.
- **After the same number of epochs, batches of 32 won on nine seeds of ten.** They had made ten times as many updates.
- **After the same number of updates, there was no reliable order.** But the small batches got there with a tenth of the arithmetic.
- **A batch can be too small.** With 8 rows and the same learning rate, training did far worse.
- **The optimiser counts updates, not epochs.** A decay chosen for the full batch has to be divided by the updates per epoch.
- **Shuffle the rows and labels together.** Without the shuffle, or with the labels left behind, our training failed and no error appeared.

**Have ten minutes?** Read [Section 3](#3-the-two-loop-structure) for the loop, and [Section 6](#6-what-the-trade-does-to-training-measured) for the race.

</details>

> **Before you start.**
>
> **Prerequisites:** [Post 22 - Gradient-descent optimiser](nn-022), [Post 28 - Generalisation and testing](nn-028).
>
> **Safe to skip?** Yes, if you can write a shuffled two-loop training script, and say how many updates an epoch holds and what the optimiser's counter counts.
>
> **After reading, you will be able to:**
>
> - Distinguish full-batch gradient descent, true SGD and mini-batch SGD by what each step consumes and the gradient noise that results.
> - Extend the single-loop training pattern into the two-loop epoch-by-batch structure with shuffling.
> - Choose a batch size for a given dataset.

---

## 1. The question: what did the full-batch loop leave out?

Two comedians have the same new joke, and the pause before the last line is not right yet. Both play to 300 guests a night, seated by lot at nine tables of 32 and a small one of 12 beside the kitchen.

The first tells the joke to the whole room, asks all 300 guests whether the pause should be longer or shorter, and changes it once. The second goes from table to table, asks only that table, and changes the pause before the next.

At midnight, both have heard 300 opinions. The first has made one well-founded change. The second has made ten, and some went the wrong way. Who has the better joke by Friday?

Every training loop of posts 22 to 31 works like the first comedian. The whole training set goes into every gradient, so one **epoch**, a pass over that set, is one update. This is **full-batch gradient descent**. **What limits it on a larger dataset, and what can replace it?**

**Memory, if the dataset is large.** A forward pass keeps a row of activations for each sample. For the 60,000 training images of MNIST, the inputs take a modest 188.2 MB in float32. For a common benchmark of 1,281,167 images with $224 \times 224 \times 3$ values each, they take 771 GB.

**One update per pass, always.** Twenty epochs are 20 updates, however many rows you have. Our [MNIST project](nn-p01) updates after every 128 images, so its 20 epochs hold 9,380 updates. It reaches 98.00 percent on the test set.

## 2. The three regimes

The **batch size** $B$ is the number of rows behind each gradient, and $N$ is the number in the training set. There are three cases:

| Regime | Batch size | Updates per epoch | The gradient |
|---|:---:|:---:|---|
| **Full-batch gradient descent** | $N$ | 1 | exact for the training set |
| **Mini-batch SGD** | $1 < B < N$ | $\lceil N / B \rceil$, rounded up | an estimate |
| **True SGD** | 1 | $N$ | the roughest estimate |

SGD is stochastic gradient descent ([post 22](nn-022)). Strictly, that means $B = 1$, but today the name is used for random batches of any size.

The loss is a mean over rows, so the full gradient $\mathbf{g}$ is the mean of $N$ single-row gradients. The batch gradient $\mathbf{g}_B$ is the mean of $B$ of them. If the batch is drawn at random, $\mathbf{g}_B$ equals $\mathbf{g}$ on average over all possible draws: the estimate is **unbiased**. A table of guests seated by lot may be wrong, but its errors lean to neither side.

How large is the error? Let $\sigma^2$ be the mean squared distance of a single-row gradient from $\mathbf{g}$. For a random batch of $B$ different rows ($\mathbb{E}$ is the average over all possible draws),

$$\mathbb{E} \, \lVert \mathbf{g}_B - \mathbf{g} \rVert^2 = \frac{\sigma^2}{B} \cdot \frac{N - B}{N - 1}$$

The root of this is the typical error, the **gradient noise**. The first factor makes it fall as $1/\sqrt{B}$, so four times the rows only halve it. The second factor is 1 for a single row, and 0 when the batch is the whole set, where nothing is left to chance.

> **Predict first.** We freeze the spiral network at one set of weights. Its full gradient, a vector of 387 numbers, has a length of 0.457. How far from it does the gradient of 32 random points typically lie?
>
> - **A.** About 0.05, a tenth of that length
> - **B.** About 0.15, a third of it
> - **C.** About 0.5, more than all of it

<details>
<summary>Check your prediction</summary>

**C.** We drew 2,000 batches, and the typical error was 0.5124. On these weights, a single row misses the full gradient by 6.59 times its length, and a batch of 32 by 1.12 times. Still, such a step is not worthless. The errors point in all directions and cancel over many batches, while the part that is right adds up.

![A chart on logarithmic axes of the root-mean-square distance between a batch gradient and the full-batch gradient against the batch size from 1 to 300, on the spiral network at fixed weights. Purple diamonds mark the measured values, 3.0115 at 1, 1.0647 at 8, 0.5124 at 32, 0.2489 at 100, 0.2069 at 128 and 0 at 300; they lie on the solid closed form with the factor for rows drawn without replacement, which bends down to 0 at 300, while the dashed line sigma over root B stays straight and ends at 0.1768. A dotted line marks the length of the full gradient, 0.4570, and a table beside the chart lists all three columns.](diagrams/02-gradient-noise.svg)

*The measured noise (diamonds) and the formula (solid line). The dashed line leaves out the second factor.*

</details>

The measured noise agrees with the formula within 2 percent at every size ([`gradient_noise.py`](codebox)).

<details>
<summary>Show the script's output</summary>

The second line is the unbiasedness in numbers. The gradients of one epoch of batches of 32, weighted by their sizes, average to the full gradient, apart from rounding. Without the second factor, we would expect 23 percent too much noise at $B = 100$, a third of our small dataset.

```text
length of the full-batch gradient: 0.4570
largest difference from the full-batch gradient, weighted by batch size: 5.6e-17
spread of the 300 single-row gradients, sigma: 3.0631
   B  measured  sigma/sqrt(B)  with the factor sqrt((N-B)/(N-1))  measured / length of full gradient
   1    3.0115         3.0631                               3.0631        6.59
   8    1.0647         1.0830                               1.0702        2.33
  32    0.5124         0.5415                               0.5126        1.12
 100    0.2489         0.3063                               0.2505        0.54
 128    0.2069         0.2707                               0.2053        0.45
 300    0.0000         0.1768                               0.0000        0.00
```

</details>

**An epoch does not always cost the same.** Every update also touches all parameters, and Python adds its overhead. On 6,400 random rows of MNIST's shape, an epoch with $B = 1$ took more than a hundred times as long as a full-batch one, and with $B = 128$ less than ten times ([`timing.py`](codebox)).

## 3. The two-loop structure

The loop of post 22 gets a second loop inside it. This is `train()` from [`network.py`](codebox), shortened:

```python
    for epoch in range(epochs):
        # 1. A new order of the rows for every epoch.
        idx = order(n_samples)
        X_shuf = X[idx]
        y_shuf = y[idx]
        ...
        for start in range(0, n_samples, batch_size):
            X_batch = X_shuf[start:start + batch_size]
            y_batch = y_shuf[start:start + batch_size]

            ...                             # forward, backward and update, on this batch
            optimizer.post_update_params()
```

`order` is `np.random.permutation`, and the last dots stand for the old loop body with `X_batch` in place of `X`. No class changes: each layer works on the batch that it saw last, and the loss class ([post 19](nn-019)) divides by its rows.

**The last batch is usually shorter.** The inner loop runs $\lceil N / B \rceil$ times. For MNIST with $B = 128$, that is 469. For the 300 spiral points and $B = 32$ it is 10, and the tenth batch holds 12. The slice stops at the end of the array, so no special case is needed. Those 12 rows give a noisier gradient, and still one full update.

> **Find the mistake.** To keep all batches equal, a colleague skips the short one. A reviewer objects: "Twelve of your 300 points are never trained on. That is 4 percent of the data, thrown away." What has the reviewer missed?

<details>
<summary>Show the mistake</summary>

**The shuffle.** In every epoch, twelve *other* points are left over. Over 1,000 epochs, each point misses about 40, and takes part in all the rest. Data loaders often offer this as an option. The reviewer would be right if the rows kept one order throughout, because then the same twelve would always be last.

</details>

**What if we leave out the shuffle?** Then the batches are no random draw any more: one table is full of dentists, and the next one of their patients. Our spiral is stored like that, 100 points of the first class, then the second, then the third. So each batch of 100 pulls every output towards one label. After 1,000 epochs, the training accuracy on five seeds was 44.00 to 60.33 percent, against 79.00 to 87.33 with the shuffle. No error appears.

> **Watch out.** Rows and labels need the *same* `idx`. When we shuffled `X` alone, the loss was still above $\ln 3 = 1.0986$, the loss of guessing among three classes ([post 08](nn-008)), after 200 epochs. On all five seeds, exactly a third of the points were right. If a loss sticks at $\ln K$ for $K$ classes, check the labels.

Create the optimiser once, before both loops. Inside the inner one, every batch meets a counter at 0. The decay never starts, and once Adam's averages have filled, the bias correction shrinks the steps to about 0.316 of their length ([post 27](nn-027), Section 4). The run still learns, but its training loss was higher on all five seeds.

<details>
<summary>Show the output for the three mistakes</summary>

From [`no_shuffle.py`](codebox), the number of points of each class in a batch. With batches of 32, the training accuracy was 38.00 to 61.67 percent, against 86.67 to 91.67 with the shuffle. Without the shuffle, 48 to 63 of the 64 hidden neurons were dead at the end, at both batch sizes, which means zero on every training point.

```text
batch size 100: [(100, 0, 0), (0, 100, 0), (0, 0, 100)]
```

From [`what_can_go_wrong.py`](codebox), `X` shuffled without `y`, on seed 0:

```text
ln 3 = 1.0986
seed  first epoch loss  last epoch loss  train loss  train acc
   0            1.1962           1.1005      1.1025     0.3333
```

The optimiser inside the loop. Adam's averages live on the layers, so they survive, and only the counter is lost. The correct runs end with a loss of 0.3025 on seed 0, and of 0.2417 on seed 1.

```text
seed  counter at the end  last rate  train loss  train acc
   0                   1   0.020000      0.4920     0.7700
   1                   1   0.020000      0.2845     0.8933
the corrections with the counter stuck at 0: first moment / 0.1, second moment / 0.001, step x 0.316
```

</details>

## 4. The complete loop with Adam: a documented run

We take the data, network and optimiser of [post 28](nn-028): 300 points, 64 hidden neurons, and Adam at 0.02 with a decay of $10^{-5}$. With batches of 32, 1,000 epochs are 10,000 updates. On seed 0, the finished network reaches 87.33 percent on the training points and 77.00 on the test points.

<details>
<summary>Show the exact setup and the log</summary>

`nnfs.init()` is called once. For each seed, `np.random.seed` is followed by the training points, the weights at `0.01 * randn`, and the test points. The shuffles draw from the same stream after that.

```text
seed 0, 300 rows, BATCH_SIZE = 32, EPOCHS = 1000: 10 batches an epoch, the last of 12 rows
epoch   0 | loss 1.1028 | acc 0.3467 | updates    10 | lr 0.019998
epoch   9 | loss 1.0655 | acc 0.4100 | updates   100 | lr 0.019980
epoch  99 | loss 0.7145 | acc 0.6600 | updates  1000 | lr 0.019802
epoch 499 | loss 0.4364 | acc 0.8233 | updates  5000 | lr 0.019048
epoch 998 | loss 0.3210 | acc 0.8700 | updates  9990 | lr 0.018184
epoch 999 | loss 0.3275 | acc 0.8733 | updates 10000 | lr 0.018182
forward-only after the last update: training loss 0.3025, accuracy 0.8733; test loss 0.5408, accuracy 0.7700
epoch loss over the last 100 epochs: 0.2965 to 0.3972; epoch accuracy: 0.8400 to 0.8833
```

</details>

**What does the loss of an epoch describe?** The script averages the ten batch losses. But each was measured before its own update, so they belong to ten different networks. The last epoch reports 0.3275, and the finished network, scored forward-only on all 300 points, has 0.3025.

> **Watch out.** Printing `loss` after the inner loop gives the loss of the last batch alone, here 12 points. In the last 100 epochs it swung between 0.0282 and 0.8937, and the average of the ten only between 0.2965 and 0.3972. In that average, 12 points weigh as much as 32 others. For a mean over rows, weight each loss by its batch size.

With `batch_size = len(X)`, we have the old loop again. If the rows also keep their stored order, it repeats the run of post 28 to the last printed digit.

<details>
<summary>Show both means, and the full batch in two orders</summary>

[`network.py`](codebox) computes both means on the trained network, without updates in between. The rows are in stored order here, so the short batch holds a single class:

```text
batch sizes: [32, 32, 32, 32, 32, 32, 32, 32, 32, 12]
mean of the batch losses 0.2912; weighted by batch size 0.3025; loss of all 300 rows at once 0.3025
```

[`full_batch.py`](codebox) trains seed 0 with one batch of 300. Shuffling the rows inside it changes only the rounding of the sums. But that is enough: after 10,001 updates, it is another network.

```text
the weights of dense1 are equal for 1 updates; after update 2 the largest difference is 1.3e-07 (float32)
rows in          updates  train loss  train acc  test loss  test acc
stored order       10001      0.0806     0.9633     1.1168    0.8233
shuffled order     10001      0.0873     0.9567     0.9908    0.8333
```

</details>

## 5. What the counter counts now

`post_update_params` raises `iterations` once per call, and it is now called once per batch. For Adam's bias correction, that is right, because its averages take in one gradient per update. The decay of [post 23](nn-023) reads the same counter.

> **Predict first.** With a decay of $10^{-2}$, the learning rate falls to about a tenth over 1,000 full-batch epochs. We change the batch size to 32, and nothing else. Where does the training loss end, compared with the full batch on the same seed?
>
> - **A.** Higher on all five seeds
> - **B.** Lower on all five seeds
> - **C.** Higher on some seeds, and lower on others

<details>
<summary>Check your prediction</summary>

**A.** The mean loss rose from 0.5591 to 0.9146, although the network got ten times as many updates. The rate had fallen to about a tenth after 100 epochs, and to about a hundredth at the end. Over ten seeds, the loss was higher on nine. With a decay of $10^{-3}$ instead, it was lower than before on all ten, and lower than with the full batch on nine.

![Top, the learning rate 0.02 over 1 plus decay times t against the epoch from 0 to 1,000 on a logarithmic rate axis, t counting updates: the full batch with decay 10 to the minus 2 and batches of 32 with decay 10 to the minus 3 fall along one curve to 0.00182, while batches of 32 with the decay kept at 10 to the minus 2 count ten updates an epoch and end at 0.000198. Bottom, the training loss after 1,000 epochs on seeds 0 to 4 as one band per run with a tick per seed: 0.3778 to 0.7427, mean 0.5591, for the full batch; 0.8844 to 0.9541, mean 0.9146, with the decay kept; 0.3950 to 0.5213, mean 0.4790, with the decay divided by 10, in blue.](diagrams/03-decay-counts-updates.svg)

*Above, the learning rate against the epoch. Below, where the training loss ended.*

</details>

After $t$ updates, the learning rate is

$$\alpha_t = \frac{\alpha_0}{1 + \text{decay} \cdot t}$$

It has halved after $1/\text{decay}$ *updates*. With $\lceil N/B \rceil$ updates in an epoch, it comes that many times sooner. To get the old schedule back, divide the decay by the updates per epoch, here by 10.

<details>
<summary>Show the three runs in numbers</summary>

Seeds 0 to 4, 1,000 epochs each, from [`decay.py`](codebox). Accuracies are in percent.

| Batch size | Decay | Updates | Last rate | Training loss (mean) | Training accuracy |
|:---:|:---:|:---:|:---:|:---:|:---:|
| 300 | $10^{-2}$ | 1,000 | 0.001820 | 0.3778 to 0.7427 (0.5591) | 65.67 to 86.67 |
| 32 | $10^{-2}$ | 10,000 | 0.000198 | 0.8844 to 0.9541 (0.9146) | 50.33 to 63.00 |
| 32 | $10^{-3}$ | 10,000 | 0.001818 | 0.3950 to 0.5213 (0.4790) | 75.33 to 86.00 |

The settings of post 23, a rate of 1.0 and a decay of $10^{-3}$ over 10,001 epochs, would end at 0.0099 with batches of 32 instead of 0.0909. A decay of $10^{-4}$ restores the 0.0909. An old schedule is not always a good one: with a decay of $10^{-5}$, the runs of Section 6 end lower still on seeds 0 to 4.

</details>

> **Tip.** Work out the last rate before you start. In our MNIST project, a decay of $10^{-4}$ takes 0.001 down to 0.000516 over 9,380 updates. With $10^{-3}$, it would end at 0.000096.

## 6. What the trade does to training, measured

Now the two comedians meet, with the setup of Section 4. All runs are scored forward-only after the last update. First, we give both 1,000 epochs.

The batches of 32 had the lower training loss on nine of ten seeds, and the higher test accuracy on nine. On ten more seeds, it was eight and eight. But they had made 10,000 updates, and the full batch 1,000.

> **Predict first.** So we give the full batch 10,000 epochs. Now both make 10,000 updates, and the full batch has an exact gradient every time. On how many of ten seeds do the batches of 32 still have the higher test accuracy?
>
> - **A.** On none or one
> - **B.** On about half
> - **C.** On nine or ten

<details>
<summary>Check your prediction</summary>

**B.** On six of the first ten seeds, and on six of the next ten. That is no reliable order. The training loss of the small batches was lower on five seeds, and then on two, which does not settle it either. The case for small batches here is their price: a tenth of the arithmetic.

![Two dot charts with one row per run of the table, each a band over seeds 0 to 4 with a tick per seed and a dot for seed 0, batches of 32 in blue; left the training loss from 0 to 1, right the test accuracy from 50 to 90 percent. At 1,000 epochs each, batches of 32, with 10,000 updates, have a loss band of 0.24 to 0.32 against 0.23 to 0.60 for the full batch, and the highest accuracy band, 77 to 82 percent. At about 10,000 updates each, the full batch, 100 and 32 overlap in both charts and batches of 8 sit far behind, at a loss of 0.59 to 0.78 and 54 to 63 percent. At 1,000 updates each, the full batch is ahead of batches of 32 in both charts.](diagrams/04-epochs-against-updates.svg)

*All runs on seeds 0 to 4, grouped by what is held equal.*

</details>

**After only 1,000 updates each,** the full batch had the lower training loss on 19 of the 20 seeds. So early in training, an exact step was worth more than a rough one.

<details>
<summary>Show all runs in numbers</summary>

Seeds 0 to 4. The loss is the mean, and accuracies are in percent, with the mean in brackets.

| Batch size | Epochs | Updates | Script | Training loss | Training accuracy | Test accuracy |
|:---:|:---:|:---:|---|:---:|:---:|:---:|
| 300 | 1,000 | 1,000 | `head_to_head.py` | 0.4294 | 73.67 to 91.33 (82.47) | 66.67 to 79.67 (73.33) |
| 100 | 1,000 | 3,000 | `batch_100.py` | 0.4193 | 79.00 to 87.33 (82.47) | 75.67 to 79.67 (76.87) |
| 32 | 1,000 | 10,000 | `head_to_head.py` | 0.2809 | 86.67 to 91.67 (89.07) | 77.00 to 82.00 (79.60) |
| 300 | 10,000 | 10,000 | `head_to_head.py` | 0.1992 | 87.67 to 95.67 (91.27) | 76.00 to 84.00 (80.67) |
| 100 | 3,334 | 10,002 | `batch_100.py` | 0.2358 | 87.33 to 93.67 (90.93) | 78.33 to 83.33 (81.13) |
| 8 | 264 | 10,032 | `batch_8.py` | 0.6766 | 61.67 to 65.67 (63.87) | 54.00 to 63.33 (59.07) |
| 32 | 100 | 1,000 | `head_to_head.py` | 0.7399 | 56.33 to 69.00 (65.60) | 52.33 to 67.33 (60.87) |

</details>

### Can a batch be too small?

Yes. After about 10,000 updates with batches of 8, the best training accuracy on five seeds was 65.67 percent. The worst with 32 was 86.67. More neurons were dead, which means zero on every training point: 44 to 52 of the 64, against 27 to 38. With half the learning rate, fewer died on all five seeds, and the accuracy rose to between 67.00 and 79.00 percent. So choose the batch size and the learning rate together.

<details>
<summary>How much of the noise does Adam average away?</summary>

At fixed weights and $\beta_1 = 0.9$, Adam's moving average of the gradients keeps a share of $\sqrt{(1 - \beta_1)/(1 + \beta_1)} = 0.2294$ of the noise, if the batches are independent. We measured 0.2284. The batches of a shuffled epoch share no row, and their errors cancel even better: 0.1388 was left.

</details>

### Does the noise help on new data?

Keskar et al. (2017) report that large batches led to sharper minima and generalised worse, on six networks for images and speech. The explanation is debated, and our runs cannot decide it. After equal epochs, the small batches tested better, but also trained better, and that alone could explain it.

## 7. Choosing a batch size

A large batch has to fit in memory, and it takes few steps in a fixed number of epochs. A very small one pays the overhead of an update many times, and its noise may need a smaller learning rate. Between these limits there is room: on the spiral, 32 and 100 were hard to tell apart after equal updates.

> **Tip.** Start from a customary value, like the 128 of our MNIST project for 60,000 images. Then try sizes two to four times smaller and larger on validation data ([post 29](nn-029)), over several seeds, with the learning rate tuned for each.

**The papers do not name one size.** Goyal et al. (2017) raised the learning rate in proportion to the batch size, with a slow start, and kept the accuracy of an image classifier up to batches of about 8,000. Masters and Luschi (2018) got their best test results with 32 rows or fewer, on other networks.

> **Good to know.** Batch sizes are often powers of two, because GPUs commonly run faster with them (Goodfellow, Bengio and Courville, 2016, section 8.1.3). Our NumPy code showed no such effect at 128 against 100.

## 8. Variants and naming

- **Iteration, step and update** all mean one change of the parameters.
- **Sampling with replacement** draws each batch from the whole set again, as the analysis of Bottou, Curtis and Nocedal (2018) assumes. A row can then come twice in an epoch, or not at all.
- **Evaluation in batches** is for a test set that does not fit in memory. It needs no shuffle, but a weighted mean of the losses.
- **Gradient accumulation** imitates a batch that memory cannot hold: average the gradients of several small ones, and update once.

> **Find the mistake.** A colleague wants the gradient of 128 rows, but memory allows only 32. So the loop runs forward and backward on four batches in turn, and then calls the optimiser once. "That is gradient accumulation," says the colleague. What does the optimiser really get?

<details>
<summary>Show the mistake</summary>

**The gradient of the last 32 rows.** Our layers *assign* `dweights` and `dbiases` in every `backward` call, so each batch overwrites the one before. Three quarters of the work is lost, and no error appears. The sums have to be kept outside the layers. And because each batch gradient is already a mean over 32 rows, the sum of four has to be divided by 4.

</details>

## 9. Make it run: the scripts

| Script | What it shows | Time |
|---|---|:---:|
| [`counts.py`](codebox), [`gradient_noise.py`](codebox), [`timing.py`](codebox) | the counts, and the noise and time of Section 2 | 1 s, 3 s, 30 s |
| [`network.py`](codebox) | the classes, both loops, and the run of Section 4 | 3 s |
| [`no_shuffle.py`](codebox), [`what_can_go_wrong.py`](codebox) | the mistakes of Section 3 | 20 s, 15 s |
| [`full_batch.py`](codebox), [`decay.py`](codebox) | one batch of 300, and the decay of Section 5 | 15 s, 35 s |
| [`head_to_head.py`](codebox), [`batch_100.py`](codebox), [`batch_8.py`](codebox) | the runs of Section 6 | 50 s, 20 s, 25 s |

The scripts print five seeds. The counts over ten and twenty come from longer runs.

## Case file: the runner who finished on a bridge

The photo service below is invented. The numbers come from small training runs on made-up photos.

The service works at a marathon, at three places: the start, a bridge and the finish. A small network has to tell the place from two numbers per photo, its brightness and its share of sky. It learns from last year's 9,600 photos, which lie in the file as they came off three memory cards: 3,200 from the start, then 3,200 from the bridge, then 3,200 from the finish.

In each of 10 epochs, the script cuts this file from top to bottom into batches of 32. The last line that it prints looks good:

```text
epoch 9 | acc 0.850
```

The next morning, a runner who ordered the finish has received a bridge, and a man eating a banana. You score the finished network, forward only, on *the same* 9,600 photos. It gets 59.0 percent right: 5.9 percent of the starts, 72.2 of the bridges, and 98.8 of the finishes.

> **Case question 1.** The script counts correctly. How can it print 85.0 percent?
>
> - **A.** It scored each batch with a network that had just practised on the same place
> - **B.** It scored photos that the network had learned by heart
> - **C.** It scored each batch before the update, and the last update spoiled the network

<details>
<summary>Check your answer</summary>

**A.** For 100 batches in a row, there is only one place. In the last epoch, the first five batches of each card got 11.5 percent right. From the 21st on, it was 95.1 percent, because the network had moved over to the new place, and was forgetting the old ones. So the printed figure describes 300 networks, most of them tested on what they had just practised. The finished network has just been at the finish.

Answer B does not fit, because your own check used the same photos. Answer C is true about the order, but one update changed the accuracy by 0.1 points.

</details>

The technician wants to repair the script with one line, and has three ideas.

> **Case question 2.** Which line is enough?
>
> - **A.** Shuffle the 32 photos inside each batch, anew in every epoch
> - **B.** Shuffle the 3,200 photos of each place among themselves, anew in every epoch
> - **C.** Shuffle all 9,600 photos once, before the first epoch, and keep that order

<details>
<summary>Check your answer</summary>

**C.** Now every batch is a random draw from all three places. The batches are the same in each epoch, which is less than our loop does, but here it was enough: 80.6 percent for the finished network, and 80.7 with a new shuffle in every epoch. Plan A changes only the rounding, because the mean over 32 photos does not depend on their order. Plan B draws new batches, but still from one place at a time, and ended at 59.6.

</details>

<details>
<summary>Close the case</summary>

The rows and labels get one common shuffle, and a new one in every epoch costs hardly more. The printed accuracy then *falls*, from 85.0 to 80.8 percent, and the network is far better. So the script also gets a last line, a forward-only score after training, for each place separately. We repeated the story with ten sets of made-up photos. The old script printed 80 to 85 percent every time, and its finished network reached 35 to 60. With a full shuffle, once or in every epoch, it reached 79 to 81. The man with the banana has asked for a print.

</details>

## Common pitfalls

A last look at the traps, each of which you have now met:

1. Cutting batches from data stored class by class, or shuffling the rows without their labels.
2. Creating the optimiser inside a loop, so that its counter restarts.
3. Keeping a decay that was chosen for one update per epoch.
4. Comparing batch sizes after equal epochs, without counting the updates.
5. Reporting the figure that the loop prints, instead of a forward-only score.

## Further reading

- Bottou, L., Curtis, F. E., and Nocedal, J., *["Optimization Methods for Large-Scale Machine Learning"](https://arxiv.org/abs/1606.04838)* (SIAM Review, 2018).
- Goodfellow, I., Bengio, Y., and Courville, A., *[Deep Learning](https://www.deeplearningbook.org/contents/optimization.html)*, section 8.1.3 (MIT Press, 2016).
- Goyal, P., et al., *["Accurate, Large Minibatch SGD: Training ImageNet in 1 Hour"](https://arxiv.org/abs/1706.02677)* (arXiv:1706.02677, 2017).
- Keskar, N. S., et al., *["On Large-Batch Training for Deep Learning: Generalization Gap and Sharp Minima"](https://arxiv.org/abs/1609.04836)* (ICLR, 2017).
- Kinsley, H. and Kukieła, D., *[Neural Networks from Scratch in Python](https://nnfs.io/)*, chapter 19 (2020).
- Masters, D. and Luschi, C., *["Revisiting Small Batch Training for Deep Neural Networks"](https://arxiv.org/abs/1804.07612)* (arXiv:1804.07612, 2018).

## What to read next

- **[Post 33 - Weight initialisation](nn-033):** the scale `0.01 * randn` that every layer has used so far, and what replaces it in deep networks.
- **[Post 23 - Learning-rate decay](nn-023):** the schedule whose counter now counts batches.
