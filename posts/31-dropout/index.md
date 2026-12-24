# 31 - Dropout

> **TL;DR.** Dropout switches off a random part of a layer on every training pass, and leaves the whole layer on when the network is used. It takes about twenty lines of code, and the papers that introduced it report better results on new data. In this post we build it, check its gradient, and try it on our spiral network, where things go differently. We also take a popular sign of success, a test accuracy above the training accuracy, and find out what it measures.

![Three rows of five cells for one dropout layer at drop rate 0.2. Training, forward: activations of 1 times the stored mask 1.25, 1.25, 1.25, 1.25, 0 give the output 1.25, 1.25, 1.25, 1.25, 0, which sums to 5 as the input does. Training, backward: dvalues 0.1, minus 0.2, 0.3, 0.4, minus 0.5 times the same mask give dinputs 0.125, minus 0.25, 0.375, 0.5, 0. Evaluation with training=False: no mask is drawn and the output is a copy of the input.](diagrams/01-two-modes.svg)

*One dropout layer that drops 20 percent of its inputs on average. In training, a random **mask** zeroes some entries and enlarges the others, and the backward pass uses the same mask again. In evaluation the layer copies its input. [Section 4](#4-the-inverted-dropout-scale) explains the 1.25.*

<details>
<summary>In a hurry? The whole post in one minute</summary>

Reading the full post? Leave this closed, because it gives away the answers.

- **Dropout zeroes each activation with probability $p$ during training.** Every sample gets its own random pattern, so no neuron can count on a particular other one.
- **The survivors are divided by $1 - p$.** This keeps the average unchanged, so in evaluation the layer only copies its input.
- **One network stands in for a crowd.** A layer of $n$ neurons contains $2^n$ smaller networks that share their weights. With one hidden layer, the full network has exactly the average of their logits.
- **On our 64-neuron spiral network, dropout did harm.** At $p = 0.1$ the test accuracy fell on all ten seeds, by 9.33 to 31.33 points, because the network no longer fitted its training data.
- **"Test above training" came from the mask.** It showed up in 17 of 30 dropout runs when the training data were scored through the mask, and in none of them with the mask off.
- **With 512 neurons, the harm was gone.** The gap between training and test narrowed on all five seeds, and the test accuracy stayed about where it was.
- **Pass `training=False` for every number that you report.** Forgetting it raises no error. In our test it cost up to 8 points.

**Have ten minutes?** Read [Section 4](#4-the-inverted-dropout-scale) for the scale, and [Section 8](#8-results-on-the-spiral) for the experiment.

</details>

> **Before you start.**
>
> **Prerequisites:** [Post 28 - Generalisation and testing](nn-028).
>
> **Safe to skip?** Yes, if you can write an inverted-dropout layer with its backward pass from memory, and can say why a training accuracy measured through the mask should not be compared with a test accuracy.
>
> **After reading, you will be able to:**
>
> - Explain why random masking attacks co-adaptation and why the ensemble view makes the gain unsurprising.
> - Implement Layer_Dropout with the inverted convention: scale by 1/(1 - p) in training, identity at test time.
> - Wire dropout into the forward and backward passes of the pipeline with the train-versus-test switch.

---

## 1. The question: what does zeroing random activations do?

A lifeboat crew practises every Thursday. Before each launch the coxswain draws lots, and a few of the crew stay ashore. Nobody knows in advance who it will be. So everybody learns to read the radar, and nobody remains the only one who can start the pump. When a real call comes in, the whole crew goes.

Dropout does this to a layer. On every training pass, each activation is set to zero with probability $p$. When the network is evaluated, every neuron is on. The weight penalties of [post 30](nn-030) act on the loss, and dropout acts on the forward pass.

What is the drill meant to prevent? Hinton and co-authors, who introduced the method in 2012, called it **co-adaptation**: a hidden neuron is useful only together with particular other neurons. Two pictures illustrate the idea, and we do not measure either of them here.

- **A neuron that leans on another.** Neuron $B$ learns a small correction to what neuron $A$ does. On the training data, the pair fits. On new data $A$ responds a little differently, and the correction is wrong.
- **A neuron that stores examples.** It fires for a handful of training points and for almost nothing else. The training loss falls, and points that the network has not seen gain nothing.

Dropout does not forbid such habits. It makes them unreliable, because $A$ may be missing on any pass, and so may the neuron that stores a point. What should survive is features that still help when part of the layer is gone.

The drill has a price, though. A crew of twelve can spare two people. A crew that is only just large enough to launch the boat cannot. So our question has two halves: **what does zeroing random activations during training do to a network, and why must evaluation leave every neuron on?**

## 2. Two readings: co-adaptation and the implicit ensemble

Co-adaptation is one way to explain dropout. The other is statistical, and starts by counting. A layer of $n$ neurons has $2^n$ subsets, so a network with one dropout layer contains $2^n$ **thinned networks**, one for each choice of which neurons stay on. The rate $p$ does not change this number, only how often each one is drawn. For the 64 neurons of our spiral network, that is about $1.8 \times 10^{19}$. Training can draw only a tiny part of them. But they all use the same weights, so a step for one of them changes the others too.

Averaging the predictions of several models, an **ensemble**, is a standard way to reduce the test error, and it normally costs a training run for each model. Seen this way, dropout trains a huge ensemble with shared weights, and the full network stands in for its average in a single pass. If that works, a better test result is no surprise.

### How good is the stand-in?

For a network whose single hidden layer feeds a softmax, Hinton et al. (2012) give an exact answer. The full network outputs the **renormalised geometric mean** of the class probabilities of all thinned networks: average the logarithms, undo the logarithm, and rescale so that the probabilities sum to 1.

The argument has two steps. First, the logits are linear in the mask, and [Section 4](#4-the-inverted-dropout-scale) scales the mask so that each entry is 1 on average. So the average of the logits over all masks, each weighted by its probability, equals the logits of the full network. Second, a logit is the logarithm of a probability plus a constant that all classes share, and the softmax removes that constant. Averaging logits is therefore averaging logarithms.

[`ensemble.py`](codebox) checks this on a network that is small enough to list in full: 2 inputs, 8 ReLU neurons, 3 classes, random weights and $p = 0.5$. It runs all 256 masks on 300 spiral points. The averaged logits agree with the full network to within $8.4 \times 10^{-15}$, which is rounding. The ordinary mean of the probabilities differs by up to 0.23, although it picks the same class on all 300 points. One thinned network alone is a poor stand-in: on average, it picks another class than the full network on 37.5 percent of the points.

![Left: a network of 2 inputs, 8 ReLU neurons and 3 classes with a mask that keeps 5 neurons; the 3 dropped ones are dashed and unconnected. Right: for 0 to 8 kept neurons, a band from the lowest to the highest share of the 300 points on which a thinned network picks another class than the full network, with its mean: 76.7, 64.6, 54.2, 45.0, 36.8, 29.4, 22.4, 15.4 and 8.0 percent, and a dotted line at the mean over all 256 masks, 37.5.](diagrams/02-thinned-networks.svg)

*All 256 thinned networks of the small example. On average, the fewer neurons a mask keeps, the more often the thinned network disagrees with the full one. Even the mask that keeps all eight disagrees on 8.0 percent of the points, because the scale doubles every activation.*

<details>
<summary>Show the script's output</summary>

```text
masks: 256, their probabilities sum to 1.000000; points: 300; p = 0.5
mean of the logits over the masks, against the full network:        largest gap 8.4e-15
renormalised geometric mean of the probabilities, against the full: largest gap 2.4e-15
arithmetic mean of the probabilities, against the full:             largest gap 0.2293
points where the arithmetic mean and the full network pick the same class: 300 of 300
one thinned network against the full network: it picks another class on 6.3 to 76.7 percent of the points (mean over the masks 37.5)
the same by the number of neurons a mask keeps, in percent of the points:
kept   masks   lowest    mean   highest
   0       1     76.7    76.7      76.7
   1       8     23.0    64.6      76.7
   2      28      6.3    54.2      76.7
   3      56      6.3    45.0      76.7
   4      70      6.3    36.8      76.7
   5      56      6.3    29.4      76.7
   6      28      6.3    22.4      76.7
   7       8      6.3    15.4      54.0
   8       1      8.0     8.0       8.0
```

</details>

With another non-linear layer behind the dropout, the full network only approximates the average. Srivastava et al. (2014) report that this works well in practice. How much a given network gains, neither reading tells us. That we have to measure.

## 3. The dropout rate

The one hyperparameter is the **dropout rate** $p$, the probability that an activation is set to zero. Each entry is drawn on its own, so the number of neurons that a sample keeps is random too. For 64 neurons, [`layer_dropout.py`](codebox) prints:

```text
   p   mean kept   standard deviation   P(all 64 kept)   scale 1 / (1 - p)
 0.1        57.6                 2.40         1.18e-03               1.111
 0.2        51.2                 3.20         6.28e-07                1.25
 0.5        32.0                 4.00         5.42e-20                   2
 0.8        12.8                 3.20         1.84e-45                   5
```

The mean is $64(1 - p)$, the standard deviation $\sqrt{64 p (1 - p)}$, and the chance of keeping everything $(1 - p)^{64}$. Even at $p = 0.1$, only about one sample in 850 sees the whole layer.

The original papers mostly used $p = 0.5$ for hidden layers and 0.2 for the inputs, in networks with hundreds or thousands of neurons per layer. We use 0.1, like the [MNIST](nn-p01) and [Fashion-MNIST](nn-p03) projects of this series, and we also try 0.2 and 0.5.

> **Tip.** Choose the rate as you choose a learning rate: on validation data ([post 29](nn-029)), never on the test set, and over several seeds. In our runs, the results differ more from seed to seed than from one rate to the next.

## 4. The inverted-dropout scale

If we zero a fraction $p$ of a layer, its sum shrinks by the same fraction on average. The next layer learns weights that suit these smaller inputs. Then comes evaluation with every neuron on, and the inputs are suddenly larger by a factor of $1/(1 - p)$. At $p = 0.2$, that is 25 percent. There are two places to correct this:

- **At evaluation.** The original papers train with a mask of 0 and 1, and multiply by the keep probability $1 - p$ at test time.
- **In training.** **Inverted dropout** divides the surviving activations by $1 - p$ during training. Evaluation then needs no correction at all.

This series uses the second. Let $a$ be an activation, and let $m$ be its mask entry, which is 1 with probability $1 - p$ and 0 otherwise. The layer outputs $a m / (1 - p)$. The average of $m$ is $1 - p$, so the average output, written $\mathbb{E}[\cdot]$, is

$$\mathbb{E}\left[\frac{a \, m}{1 - p}\right] = \frac{a (1 - p)}{1 - p} = a$$

The next layer therefore receives the same input on average in both modes. The price is noise. The variance of $m$, its mean squared distance from its average, is $p(1 - p)$, and a constant factor enters it squared, so

$$\text{Var}\left[\frac{a \, m}{1 - p}\right] = \frac{a^2}{(1 - p)^2} \, p (1 - p) = a^2 \, \frac{p}{1 - p}$$

At $p = 0.5$, the standard deviation of an entry is as large as the entry itself. Here is one draw for five activations of 1 at $p = 0.2$, the one in the figure at the top:

```text
mask of 0 and 1:        [1 1 1 1 0]  sum of a * mask: 4.0
mask / (1 - p):         [1.25 1.25 1.25 1.25 0.  ]  sum: 5.0
```

> **Predict first.** On the next pass, the mask happens to keep all five activations. What is the sum of the output now?
>
> - **A.** 5, because the scale restores the sum
> - **B.** 6.25
> - **C.** 4, because one in five is dropped on average

<details>
<summary>Check your prediction</summary>

**B.** All five survivors are divided by 0.8, and $5 \times 1.25 = 6.25$. The scale restores the *average over many masks*, and not the sum of each draw. A sum of exactly 5 needs exactly four survivors, which happens on about two passes in five. All five survive with probability $0.8^5$, on about one pass in three.

</details>

Over 200,000 masks the averages settle. For activations between 0.5 and 3, the mean output came within about 0.1 percent of the input, and the variance within 0.4 percent of the formula.

<details>
<summary>Show the script's output</summary>

```text
activations a:               [0.5 1.  2.  0.  3. ]
mean, mask only:             [0.3998 0.8    1.5999 0.     2.3973]  closed form (1 - p) * a: [0.4 0.8 1.6 0.  2.4]
mean, mask / (1 - p):        [0.4997 1.     1.9999 0.     2.9966]  closed form a
variance, mask / (1 - p):    [0.0626 0.25   1.0002 0.     2.2577]  closed form a^2 * p / (1 - p): [0.0625 0.25   1.     0.     2.25  ]
```

</details>

## 5. The `Layer_Dropout` class

The layer has no parameters to learn, only a mask to draw and to remember.

```python
class Layer_Dropout:

    def __init__(self, rate):
        # 'rate' is the drop probability p. The arithmetic needs the keep
        # probability 1 - p, so that is what the layer stores.
        self.rate = 1 - rate

    def forward(self, inputs, training=True):
        self.inputs = inputs
        if not training:
            self.output = inputs.copy()                         # evaluation: identity, no draw
            return
        # Inverted dropout: a fresh mask of 0 and 1 / (1 - p) on every call.
        self.binary_mask = np.random.binomial(1, self.rate, size=inputs.shape) / self.rate
        self.output = inputs * self.binary_mask

    def backward(self, dvalues):
        self.dinputs = dvalues * self.binary_mask               # the mask of the last training forward
```

**The mask has the shape of the input.** For a batch of 300 samples and 64 neurons, `np.random.binomial` draws 19,200 zeros and ones. Every sample gets its own pattern, so one pass can train up to 300 thinned networks at once. Despite its name, `binary_mask` holds 0 and $1/(1 - p)$, because the scale is already in it.

> **Watch out.** The argument is the drop probability, and the attribute is the *keep* probability: after `Layer_Dropout(0.2)`, `layer.rate` is 0.8. With a drop rate of 1 the class divides zero by zero, and every output is `nan`. NumPy only warns. The papers can mislead you too: Srivastava et al. write $p$ for the keep probability, so their 0.8 is our 0.2.

**The backward pass follows from the chain rule.** In training the layer computes $o = a \, m'$ for each entry, where $m'$ is the stored mask of 0 and $1/(1 - p)$. So $\partial o / \partial a = m'$, and with the rule of [post 16](nn-016), `dinputs = dvalues * binary_mask`. A dropped entry passes back zero. A kept one passes back its gradient, enlarged by the same factor as on the way forward.

> **Watch out.** Set the random seed once, before the data and the weights are drawn. If `np.random.seed(0)` stands inside the training loop, "to make the run repeatable", every pass draws the same mask. [`what_can_go_wrong.py`](codebox) shows it for three epochs. The weights can then adapt to that fixed pattern, which is what dropout was meant to prevent.

## 6. Dropout in the network

The layer goes after the activation and before the next dense layer:

```text
X -> Layer_Dense(2, 64) -> ReLU -> Layer_Dropout(0.1) -> Layer_Dense(64, 3) -> softmax and loss
```

The training loop is the one of posts [27](nn-027) and [28](nn-028). Two calls are new, and their neighbours read from them:

```python
dense1.forward(X)
activation1.forward(dense1.output)
dropout1.forward(activation1.output, training=True)     # new
dense2.forward(dropout1.output)                         # reads the dropout layer
loss = loss_activation.forward(dense2.output, y)

loss_activation.backward(loss_activation.output, y)
dense2.backward(loss_activation.dinputs)
dropout1.backward(dense2.dinputs)                       # new
activation1.backward(dropout1.dinputs)                  # reads the dropout layer
dense1.backward(activation1.dinputs)
```

The optimiser never hears about the new layer, which has no parameters. The whole loop stands in [`network.py`](codebox).

### Checking a gradient that changes on every pass

The gradient check of [post 21](nn-021) compares two forward passes. With dropout, these would draw two different masks and compare two different networks. So [`gradient_check.py`](codebox) draws one mask, keeps it, and checks that one thinned network, with 4 hidden neurons and $p = 0.5$.

On seed 0, all four gradients have a relative error of at most $4.3 \times 10^{-9}$. Over ten seeds, nine stay below the pass mark of $10^{-7}$. Seed 2 reaches $1.1 \times 10^{-6}$, while no absolute gap on any seed exceeds $4.6 \times 10^{-11}$. That is the tiny-gradient case of post 21, and not a wrong formula.

> **Find the mistake.** A colleague writes `self.dinputs = dvalues.copy()` in `backward` and forgets the mask. The gradient check gives a relative error of $2.9 \times 10^{-9}$ for `dense2.dweights` and $2.4 \times 10^{-10}$ for `dense2.dbiases`. "Both pass," says the colleague, "so my dropout layer is correct." What is wrong with that?

<details>
<summary>Show the mistake</summary>

**The check looked on the wrong side of the layer.** The gradients of `dense2` are finished before the gradient reaches the dropout layer, so they are right whatever its `backward` does. The mistake shows in `dense1`, where the relative error of the weights is 0.85. Two other wrong versions, one without the scale and one with a freshly drawn mask, also pass at `dense2` and fail at `dense1`. None of them raises an error.

</details>

## 7. The train-versus-test switch

The rule is short. The mask is on in passes that are followed by an update, and off in every pass whose numbers you report.

| Pass | `training=` | The dropout layer | The network that runs |
|---|:---:|---|---|
| Training, forward | `True` | draws a mask, scales by $1/(1 - p)$ | its own thinned network for each sample |
| Training, backward | no argument | multiplies by the stored mask | the same thinned networks |
| Validation or test, forward | `False` | copies its input | the full network |

In code, the test pass of post 28 gains one argument: `dropout1.forward(activation1.output, training=False)`.

> **Watch out.** `forward` defaults to `training=True`. A test pass that omits the argument drops neurons, and nothing complains. We scored one trained network 100 times this way. The test accuracy changed from pass to pass, was too low in 99 of the 100, and missed the true value by up to 8.00 points. If two test passes over the same weights disagree, look here first.

That answers the second half of our question. The full network stands in for the ensemble, and a masked pass shows only random members of it. The scale was chosen so that the full network needs no correction. And a number that changes from pass to pass is hard to compare with anything.

`backward` has no switch and uses the mask of the last *training* pass. If there has been none, it stops with an `AttributeError`. Called after an evaluation pass, it silently uses an old mask, so evaluation should never call it.

## 8. Results on the spiral

Now the drill meets our crew. We take the network of [post 28](nn-028), with 2 inputs, 64 hidden neurons and 3 classes, trained on 300 spiral points and tested on 300 fresh ones. The only change is the dropout layer.

<details>
<summary>The exact setup</summary>

`nnfs.init()` is called once. Then, for each seed, we draw the training points, the weights at `0.01 * randn`, and the test points from a second `spiral_data` call. The optimiser is Adam with a learning rate of 0.02 and a decay of 1e-5, for 10,001 epochs on the full batch. Post 28 drew its test points after training. The loop now draws masks, so we draw the test points just before it, which gives the same 300 points. Without a dropout layer, the runs reproduce the results of post 28 digit for digit.

</details>

> **Predict first.** Without dropout, seeds 0 to 4 reach 78 to 96 percent on the training points and 67 to 83 percent on the test points. The network overfits. Now we drop one activation in ten during training. What happens to the test accuracy?
>
> - **A.** It rises by a few points, because overfitting is what dropout is for
> - **B.** It stays about the same, because one activation in ten is too little to matter
> - **C.** It falls on every seed

<details>
<summary>Check your prediction</summary>

**C.** Over seeds 0 to 9, it fell by 9.33 to 31.33 points. The other rates did harm on all ten seeds too, by 4.33 to 32.00 points at $p = 0.2$ and by 5.00 to 23.67 at $p = 0.5$. Answer A is the usual hope, and the reason to try dropout at all. Why it fails here is what we look at next.

</details>

### The network stopped fitting

At $p = 0.1$, the gap between training and test accuracy did narrow on all ten seeds, which is easy to report as a success. But it narrowed because the training accuracy fell even further than the test accuracy. With the mask off, the ten networks reach 55.00 to 74.33 percent on their own training points, where the networks without dropout reach 78.00 to 96.33.

This is **under-fitting**: the network no longer learns the data that it is given. Post 28 saw the same pattern when it cut the layer to 8 neurons, a smaller gap and a worse model. Dead neurons, which output 0 for every training point, do not explain it, because there are about as many without dropout as with it. One number is mixed: the test *loss* was lower with dropout on 2 to 4 of the ten seeds at each rate, probably because these networks are less confident when they are wrong.

Can so small a rate really do that? Here is a clue. We take the five networks that were trained *without* dropout, change no weight, and score their training points through random masks.

> **Predict first.** With every neuron on, these networks get 78 to 96 percent of their training points right. What do they get through a mask that drops one activation in ten?
>
> - **A.** Less than 50 percent
> - **B.** About 70 to 87 percent, a tenth less than before
> - **C.** The same as before, because the scale preserves the average

<details>
<summary>Check your prediction</summary>

**A.** They got 41.10 to 47.73 percent, where guessing gives 33. The loss rose from between 0.08 and 0.47 to between 7.37 and 8.09. Answer B treats the accuracy as if each neuron held its own share of it. Answer C is right about the average input of the next layer, but each pass sees one noisy draw, and here the noise is large.

</details>

The variance of [Section 4](#4-the-inverted-dropout-scale) shows where the noise comes from. Logit $k$ is a sum of terms $w_{kj} a_j$, one for each hidden neuron $j$, and the mask adds noise of variance $\frac{p}{1 - p} \sum_j w_{kj}^2 a_j^2$ to it. The larger the terms, the more a mask disturbs their sum.

Training with the mask leads away from such a fit. We trained the five fitted networks for another 10,001 epochs, now with dropout. Their training accuracy with the mask off fell on every seed, by 9.33 to 32.33 points. This crew had nobody to spare. Post 28 had already found that 128 neurons test better than 64.

### When the test accuracy is the higher one

A test accuracy above the training accuracy is sometimes taken as a sign that dropout works. To see what is behind it, we measured three things on every finished network: the training accuracy through the mask (the mean over 100 masks), the training accuracy with the mask off, and the test accuracy.

![Twenty rows, seeds 0 to 4 without dropout and at p = 0.1, 0.2 and 0.5, on an accuracy axis from 50 to 100 percent, each with three marks: training accuracy through the mask, training accuracy with the mask off, and test accuracy. Without dropout the two training marks coincide. With dropout the mask-on mark is left of the mask-off mark in every row, and the test mark is right of the mask-on mark on 1, 1 and 4 of the five seeds, but left of the mask-off mark in all 20 rows. Two columns print the two differences in points.](diagrams/03-three-accuracies.svg)

*Seeds 0 to 4 at each rate. In some rows the test accuracy (diamond) lies to the right of the hollow circle, the training accuracy through the mask. In no row does it lie to the right of the filled circle, the same network with the mask off.*

Over ten seeds, the test accuracy was above the masked training accuracy in 4 runs at $p = 0.1$, in 4 at $p = 0.2$, and in 9 at $p = 0.5$. With the mask off on both sides, that happened in none of the thirty runs. With ten times the data it is starker still: on all five seeds, the test accuracy was 5.23 to 6.38 points above the masked training accuracy, and below the one with the mask off.

The mask alone costs 3.31 to 8.49 points of training accuracy at $p = 0.1$, and 6.13 to 10.88 at $p = 0.5$. So the comparison sets thinned networks on the training data against the full one on the test data. The difference mixes the handicap of the mask with the real gap, and the test accuracy comes out higher when the handicap is the larger of the two.

> **Tip.** The accuracy that a training loop prints comes through the mask of that epoch. For a fair gap, score the training data again after the last update, forward only and with `training=False`.

<details>
<summary>Show the ranges for each rate</summary>

Seeds 0 to 4. Accuracies are in percent, and the last two columns are differences in points.

| Dropout layer | Script | Training, mask on | Training, mask off | Test | Mask off minus test | Mask on minus test |
|---|---|:---:|:---:|:---:|:---:|:---:|
| none | `seeds_none.py` | 78.00 to 96.33 | 78.00 to 96.33 | 67.33 to 82.67 | 10.67 to 14.00 | 10.67 to 14.00 |
| $p = 0.1$ | `seeds_rate_10.py` | 53.07 to 69.50 | 58.00 to 74.33 | 54.00 to 66.33 | 2.00 to 11.67 | $-2.93$ to 6.92 |
| $p = 0.2$ | `seeds_rate_20.py` | 54.81 to 64.88 | 61.33 to 72.67 | 50.67 to 63.00 | 6.67 to 11.33 | $-0.89$ to 5.88 |
| $p = 0.5$ | `seeds_rate_50.py` | 56.11 to 58.44 | 64.33 to 67.00 | 53.33 to 62.33 | 3.00 to 11.00 | $-4.97$ to 2.78 |

</details>

### More data, smaller steps, or a bigger crew?

We changed one thing at a time and ran seeds 0 to 4 again, without dropout and with $p = 0.1$. The table shows the test accuracy in percent.

| Setup | Without dropout | With $p = 0.1$ | Change, seed by seed |
|---|:---:|:---:|---|
| As above | 67.33 to 82.67 | 54.00 to 66.33 | lower on all five |
| Ten times the data, training and test | 81.47 to 87.77 | 50.67 to 65.13 | lower on all five, by 22.63 to 35.23 points |
| A learning rate of 0.002 | 75.67 to 84.67 | 45.67 to 52.33 | lower on all five, by 25.33 to 39.00 points |
| 512 hidden neurons | 82.00 to 88.67 | 83.33 to 88.33 | higher on three, equal on one, lower on one |

More data did not rescue the small network. Neither did smaller steps, which we tried because the mask makes every gradient noisy. Srivastava et al. advise the opposite, a larger learning rate or more momentum, and report that dropout networks typically take two to three times as long to train. We have measured neither.

The bigger crew changed the picture. With 512 neurons, dropout stopped doing harm. Did it help? The changes run from $-0.33$ to $+2.67$ points. One test point is worth 0.33, and an accuracy on 300 points scatters by about 2.2 (post 28), so this is no measured gain. But on all five seeds the test loss fell and the gap narrowed, from between 8.33 and 17.33 points to between 4.33 and 9.67. That is how a regulariser is supposed to act.

> **Good to know.** `Layer_Dropout(0.0)` drops nothing, and yet it is not quite the same as no layer. Its mask is stored in float64, which changes the rounding of one gradient. After 10,001 epochs on seed 0, the test accuracy differed by 2.67 points. So our baseline has no dropout layer at all, and one run decides little.

So, for a single hidden layer of 64 neurons on the spiral, trained as here, dropout is the wrong tool. These runs do not show that it is useless in general. The [MNIST project](nn-p01) uses $p = 0.1$ and an L2 penalty on two hidden layers of 128 neurons, and reaches 98.00 percent on the test set. It has no run without dropout, so it does not tell us what dropout contributed.

## 9. Where dropout sits in the toolkit

[Post 28](nn-028) named four levers against overfitting. With more data as a fifth, all have now been tried on the spiral, each in the setup of its own post:

| Lever | Acts on | What we measured |
|---|---|---|
| More data | the training set | 1,000 samples per class: gap of 1.17 to 3.03 points instead of 10.67 to 14.00 |
| Capacity | the architecture | 8 neurons: smaller gap, far lower test accuracy; 128 neurons: higher test accuracy (post 28) |
| Epoch budget | the schedule | stopping at the lowest test loss lowered the test accuracy in all five runs (post 28) |
| L1, L2 penalties | the loss and the weight gradients | L1 raised the test accuracy on ten of ten seeds, L2 on eight ([post 30](nn-030)) |
| Dropout | the forward and backward passes of training | lowered the test accuracy on ten of ten seeds at each of three rates |

A penalty inflates the training loss that the loop prints, but the network is the same in both modes. Dropout alone trains a different network from the one it evaluates. That is why it needs a switch, and why its training numbers need care.

> **Good to know.** Leaving the mask on at test time can be a decision instead of a mistake. Gal and Ghahramani (2016) run many masked passes over the same input, and read the spread of the predictions as a measure of the model's uncertainty.

## 10. Make it run: the scripts

| Script | What it shows |
|---|---|
| [`network.py`](codebox) | the classes and the training loop, and one pass in each mode |
| [`layer_dropout.py`](codebox) | the mask, the scale and the averages of Sections 3 to 5 |
| [`ensemble.py`](codebox) | all 256 thinned networks of Section 2 |
| [`gradient_check.py`](codebox) | the check with one fixed mask |
| [`what_can_go_wrong.py`](codebox) | six mistakes, made on purpose |
| [`seeds_none.py`](codebox), [`seeds_rate_10.py`](codebox), [`seeds_rate_20.py`](codebox), [`seeds_rate_50.py`](codebox) | seeds 0 to 4 at each rate, with the three accuracies of Section 8 |

The first four take about a second each. The others train networks and take half a minute to a minute and a half. Four longer jobs, of 2 to 45 minutes on a laptop CPU, gave the counts over ten seeds, the retrained networks, and the last three rows of the table of setups.

## Case file: the knock on the cheese

The dairy below is invented, and so are its numbers. The rules that you need come from this post.

A dairy checks its wheels of cheese by knocking on them. A small network with 48 hidden neurons hears two numbers per knock and sorts each wheel into one of three grades. The team trained it with and without dropout, five seeds each, and measured everything with the mask off:

| Network | Training accuracy, mean | Validation accuracy, mean |
|---|:---:|:---:|
| no dropout | 94% | 81% |
| `Layer_Dropout(0.3)` | 75% | 72% |

A colleague wants the second one: "The gap fell from 13 points to 3. It generalises better." You decide which network goes into the cellar.

> **Case question 1.** Which one do you choose?
>
> - **A.** The one with dropout, because its gap is smaller
> - **B.** Neither, because a gap of 13 points rules out the first, and 72% the second
> - **C.** The one without dropout

<details>
<summary>Check your answer</summary>

**C.** On wheels that it has not trained on, it is right 81 times in 100, and the other one 72 times. The gap shrank because the training accuracy fell by 19 points, more than the validation accuracy did. That is under-fitting, as on our spiral. Answer B treats the gap as a verdict, but the 81 percent were measured on new wheels.

</details>

> **Case question 2.** Meanwhile, a technician has put the dropout network on the device in the cellar. The technician followed the original paper: no mask, and every hidden activation multiplied by $1 - p = 0.7$. The network was trained with the class of this post. What does the output layer receive?
>
> - **A.** Inputs of the right size on average
> - **B.** Inputs that are 30 percent too small
> - **C.** Inputs that are about 43 percent too large

<details>
<summary>Check your answer</summary>

**B.** The class already divided the survivors by 0.7 during training, so the output layer has learned to expect the full activations. The device corrects a second time. Each convention is right by itself, and the mixture is wrong. Answer C describes the opposite mixture: a bare mask in training and no correction afterwards, which gives $1/0.7 \approx 1.43$.

</details>

<details>
<summary>Close the case</summary>

The network without dropout goes into the cellar, and the scaling step on the device goes out. Your note gives both accuracies and not only the gap. If the team wants to try dropout again, it should start with a wider layer, compare several seeds with and without it on validation data, and keep a test set for the end.

</details>

## Common pitfalls

A last look at the traps, each of which you have now met:

1. Leaving the mask on in a test pass, because `forward` defaults to `training=True`.
2. Comparing a training accuracy through the mask with a test accuracy without it.
3. Taking a small gap for success, when the network has stopped fitting its training data.
4. Reading `layer.rate` as the drop rate. It holds the keep probability $1 - p$.
5. Correcting the scale twice, or not at all, by mixing the two conventions.
6. Checking only the gradients that are computed before the dropout layer is reached.

## Further reading

- Gal, Y. and Ghahramani, Z., *["Dropout as a Bayesian Approximation: Representing Model Uncertainty in Deep Learning"](https://proceedings.mlr.press/v48/gal16.html)* (ICML, 2016). The mask kept on at test time, read as uncertainty.
- Goodfellow, I., Bengio, Y., and Courville, A., *[Deep Learning](https://www.deeplearningbook.org/contents/regularization.html)*, chapter 7 (MIT Press, 2016). Dropout among the other regularisers, with the ensemble view.
- Hinton, G., Srivastava, N., Krizhevsky, A., Sutskever, I., and Salakhutdinov, R., *["Improving Neural Networks by Preventing Co-adaptation of Feature Detectors"](https://arxiv.org/abs/1207.0580)* (arXiv:1207.0580, 2012). The report that introduced dropout.
- Kinsley, H. and Kukieła, D., *[Neural Networks from Scratch in Python](https://nnfs.io/)*, chapter 15 (2020).
- Srivastava, N., Hinton, G., Krizhevsky, A., Sutskever, I., and Salakhutdinov, R., *["Dropout: A Simple Way to Prevent Neural Networks from Overfitting"](https://jmlr.org/papers/v15/srivastava14a.html)* (Journal of Machine Learning Research, 2014). The full account, with thinned networks and the choice of rates.
- Wager, S., Wang, S., and Liang, P., *["Dropout Training as Adaptive Regularization"](https://arxiv.org/abs/1307.1493)* (NeurIPS, 2013). Dropout related to an L2 penalty for generalised linear models.

## What to read next

- **[Post 32 - Mini-batching](nn-032):** the training loop split into batches, the form in which the released projects use this layer.
- **[Post 30 - L1 and L2 regularisation](nn-030):** the regulariser that acts on the weights, which did raise the test accuracy of the spiral network.
