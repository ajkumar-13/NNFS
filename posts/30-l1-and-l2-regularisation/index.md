# 30 - L1 and L2 regularisation

> **TL;DR.** A network that fits noise tends to have large weights, so we make it pay for them. L1 charges for the size of each weight, and L2 for its square. We add both to our dense layer, try them on the spiral, and check what L1 is famous for: weights that become exactly zero.

![Two charts over one weight w from −1.5 to 1.5 at a strength of 0.01. Left, the penalty: L1, lambda times the absolute value of w, is a V with its corner at 0 and reaches 0.015 at the ends; L2, lambda times w squared, is a parabola and reaches 0.0225. Right, the gradient of each penalty as the dense layer computes it: L1 is −0.01 for every negative weight and +0.01 for every positive one and for w = 0; L2 is the line 2 lambda w from −0.03 to 0.03. The two gradients are equal at w = 0.5 and w = −0.5.](diagrams/01-penalty-and-gradient.svg)

*What one weight costs, on the left, and how hard the penalty pulls at it, on the right. The strength $\lambda$ is 0.01.*

<details>
<summary>In a hurry? The whole post in one minute</summary>

Reading the full post? Leave this closed, because it gives away the answers.

- **A penalty makes size cost something.** L1 adds $\lambda \sum |w|$ to the loss, and L2 adds $\lambda \sum w^2$.
- **L1 pulls at every weight with the same force $\lambda$.** L2 pulls with $2 \lambda w$, hard at large weights and hardly at small ones.
- **L1 did not make a single weight exactly zero.** Our gradient steps jump over zero.
- **On the spiral, both helped.** At $\lambda = 5 \times 10^{-4}$, each raised the test accuracy on all five seeds. Over ten seeds, L1 did so on ten and L2 on eight.
- **Strengths from $10^{-4}$ to $10^{-3}$ look alike.** At $10^{-2}$ the network underfits.
- **L2 is weight decay under plain gradient descent, and not under Adam.** On a weight that only the penalty moves, Adam cancels the strength.

**Have ten minutes?** Read [Section 3](#3-what-each-gradient-does-to-a-weight) for the two pulls, and [Section 7](#7-results-on-the-spiral) for the measurements.

</details>

> **Before you start.**
>
> **Prerequisites:** [Post 16 - Coding backpropagation](nn-016), [Post 28 - Generalisation and testing](nn-028).
>
> **Safe to skip?** Yes, if you can write both penalties and their gradients from memory, add them to the backward pass of a dense layer, and say what plain gradient steps on an L1 penalty do to a small weight.
>
> **After reading, you will be able to:**
>
> - Write the L1 and L2 penalties and derive the gradient of each.
> - Explain why L1 induces sparsity and L2 shrinkage, from the size of each penalty's gradient.
> - Extend Layer_Dense with weight_regularizer_l1 and weight_regularizer_l2 that hook into the existing forward and backward passes.
> - Choose a sensible regularisation strength from a sweep read on held-out data over several seeds.

---

## 1. The question: what does a penalty on weight size change?

The hedges of a village have grown so high that nobody can see around the corners. The council has two ideas for a tax. The first charges the same for every centimetre of height. The second charges by the square of the height.

Under the second, the owner of a three-metre hedge reaches for the shears at once, because the top centimetres are the dear ones. The knee-high hedges stay: their last centimetre costs next to nothing. Under the first, a centimetre costs the same on every hedge. The tall ones lose a little, and the small ones that nobody much cared for disappear.

A hedge that shelters somebody's beans survives both, somewhat lower, unless the tax is too high.

In our network, the hedges are the weights. In [post 28](nn-028), they grew while the test loss climbed. A network that fits single noisy points has to change its output steeply between neighbours, and at a given size it can only do so with large weights. So we add a second term to the loss:

$$L_{\text{total}} = L_{\text{data}} + L_{\text{reg}}$$

$L_{\text{data}}$ is the loss that we had so far. $L_{\text{reg}}$ depends only on the weights, and grows with their size. So a weight should only grow if that lowers the data loss by more than it raises the penalty. This is **regularisation**. **How does it change the loss, the gradient, and the weights that training ends with?**

## 2. The two penalties and their gradients

Let $w_m$ run over all weights of a layer. The **regularisation strength** $\lambda \ge 0$ is a hyperparameter, the rate of the tax.

**L1** adds up the absolute values:

$$L_{\text{reg}}^{\text{L1}} = \lambda \sum_m |w_m|$$

Only one term of the sum contains $w_m$. For $w_m > 0$ it is $\lambda w_m$, and for $w_m < 0$ it is $-\lambda w_m$. So

$$\frac{\partial L_{\text{reg}}^{\text{L1}}}{\partial w_m} = \lambda \, \text{sign}(w_m) \qquad (w_m \ne 0)$$

At $w_m = 0$ the V has its corner, and there is no derivative. The code will have to pick a value.

**L2** adds up the squares:

$$L_{\text{reg}}^{\text{L2}} = \lambda \sum_m w_m^2 \qquad \frac{\partial L_{\text{reg}}^{\text{L2}}}{\partial w_m} = 2 \lambda \, w_m$$

So L1 pulls at every weight except 0 with the same force, and L2 in proportion to the weight. At the same $\lambda$, the two are equal where $\lambda = 2 \lambda |w|$, so at $|w| = 0.5$.

> **Watch out.** Some texts write the L2 penalty as $\frac{\lambda}{2} \sum w^2$, with the gradient $\lambda w$. For the same effect, their $\lambda$ has to be twice ours.

<details>
<summary>Show both gradients in numbers</summary>

[`network.py`](codebox) prints both at $\lambda = 0.01$:

| Weight $w$ | L1 gradient $\lambda \, \text{sign}(w)$ | L2 gradient $2 \lambda w$ |
|:---:|:---:|:---:|
| 0.01 | 0.01 | 0.0002 |
| 0.1 | 0.01 | 0.002 |
| 0.5 | 0.01 | 0.01 |
| 1 | 0.01 | 0.02 |
| 10 | 0.01 | 0.2 |
| 100 | 0.01 | 2 |

</details>

## 3. What each gradient does to a weight

Take a hedge that shelters nothing: a weight whose only gradient is the penalty. [`single_weight.py`](codebox) starts it at 0.0105 and makes 1,000 plain gradient steps with $\alpha = 0.1$ and $\lambda = 0.01$.

**L1 subtracts.** Every step takes $\alpha \lambda = 0.001$ off the weight. After ten steps, 0.0005 is left.

> **Predict first.** Where is this weight during the other 990 steps?
>
> - **A.** At exactly 0, because L1 pulls until nothing is left
> - **B.** On both sides of 0 in turn, because the step does not get any shorter
> - **C.** Ever closer to 0, because the pull weakens along with the weight

<details>
<summary>Check your prediction</summary>

**B.** The eleventh step takes off 0.001 again, and the weight lands at $-0.0005$. There the sign is negative, so the next step goes back up, and so on. In 1,000 steps, the weight is never 0. Answer C describes L2.

</details>

**L2 multiplies.** Every step takes off $\alpha \cdot 2 \lambda w$, which multiplies the weight by $1 - 2 \alpha \lambda = 0.998$. A large weight loses a lot, and a small one little. After 1,000 steps, $0.0105 \cdot 0.998^{1000} = 0.001418$ is left. This hedge is cut every day, and never gone.

![Two charts of the weight against the step, from 0.0105, under each penalty alone with plain steps at a learning rate of 0.1 and lambda 0.01. Left, steps 0 to 20: the L1 weight falls by 0.001 per step to 0.0005 at step 10 and then jumps between 0.0005 and −0.0005, never 0, while the L2 weight barely moves. Right, steps 0 to 1,000: the L2 weight follows 0.0105 times 0.998 to the power t, 0.008595 at step 100 and 0.001418 at step 1,000; the L1 weight stays in a band from −0.0005 to 0.0005 from step 10 on.](diagrams/02-one-weight-plain-steps.svg)

*The same 1,000 steps twice, on a short and on a long time scale.*

Then why is L1 said to produce **sparsity**, many weights of zero? Because the *minimum* of an L1-penalised loss can lie at exactly zero. Suppose that the data would like a weight to be $a$, and the total loss is $\frac{1}{2}(w - a)^2 + \lambda |w|$. If $|a| \le \lambda$, it is smallest at $w = 0$: there the data pulls with the force $|a|$, and the tax can hold against it with up to $\lambda$. Under L2, the minimum lies at $a / (1 + 2 \lambda)$, closer to zero but not there.

Tibshirani's lasso (1996) uses this to select the variables of a linear regression. But the method has to treat the corner of the V specially. Plain gradient steps do not. They jump over it. The penalty and the data together move the weight by at most $2 \alpha \lambda$ per step, so it stays within that distance of zero.

<details>
<summary>Show the script's output</summary>

The last line starts at exactly 0. Our class uses the sign $+1$ there, so even this weight does not stay.

```text
step      L1 weight    L2 weight
   1       0.009500     0.010479
  10       0.000500     0.010292
  11      -0.000500     0.010271
  12       0.000500     0.010251
 100       0.000500     0.008595
1000       0.000500     0.001418
L1 after step 10: |w| stays at 0.000500 to 0.000500; steps with w == 0: 0 of 1000
L2 factor per step: 1 - 2 * learning rate * lambda = 0.998; start * factor^1000 = 0.001418
L1 from a weight of exactly 0: -0.001  0  -0.001  0
```

</details>

## 4. The forward pass: the penalty joins the reported loss

The layer stores the strengths, and the `Loss` base class of [post 08](nn-008) gets a new method:

```python
    # Added in post 30: the penalty of one layer, zero when no strength is set.
    def regularization_loss(self, layer):
        regularization_loss = 0.0

        if layer.weight_regularizer_l1 > 0:
            regularization_loss += layer.weight_regularizer_l1 * np.sum(np.abs(layer.weights))
        if layer.weight_regularizer_l2 > 0:
            regularization_loss += layer.weight_regularizer_l2 * np.sum(layer.weights ** 2)
        ...                                    # the same two for the biases

        return regularization_loss
```

The training loop calls it once per dense layer, through the cross-entropy object inside the combined class of [post 19](nn-019):

```python
data_loss = loss_activation.forward(dense2.output, y)

regularization_loss = (loss_activation.loss.regularization_loss(dense1) +
                       loss_activation.loss.regularization_loss(dense2))
loss = data_loss + regularization_loss
```

> **Watch out.** A test pass scores predictions, so it reports the data loss alone. Our L2 run on seed 0 ends with a training data loss of 0.1396 plus a penalty of 0.0637, which makes 0.2033. Compare the test data loss, 0.4823, with 0.1396 and not with 0.2033.

Biases have strengths of their own. They do not make an output steeper, so they are often left untaxed.

## 5. The backward pass: extra terms in `Layer_Dense`

The gradient of a sum is the sum of the gradients. So the layer of [post 16](nn-016) adds the gradient of the penalty to that of the data. Its constructor takes four strengths, all 0.0 by default.

```python
    def backward(self, dvalues):
        self.dweights = np.dot(self.inputs.T, dvalues)          # shape of weights
        self.dbiases = np.sum(dvalues, axis=0, keepdims=True)   # shape of biases

        # Added in post 30: the gradient of each penalty, added to the data gradient.
        if self.weight_regularizer_l1 > 0:
            dL1 = np.ones_like(self.weights)
            dL1[self.weights < 0] = -1
            self.dweights += self.weight_regularizer_l1 * dL1
        if self.weight_regularizer_l2 > 0:
            self.dweights += 2 * self.weight_regularizer_l2 * self.weights
        ...                                                     # the same two for the biases

        self.dinputs = np.dot(dvalues, self.weights.T)          # shape of inputs
```

The first line writes `dweights` afresh on every call, so nothing piles up. `dinputs` gets no new term. The optimisers stay as they are.

At the corner, any value from $-\lambda$ to $+\lambda$ could be defended. Our class gives a weight of exactly zero $+\lambda$.

<details>
<summary>One layer worked through, forward and backward</summary>

Take the weights $0.5, -2, 0$ in the first row and $1, 0.1, -0.2$ in the second, with both strengths at 0.01. Then $\sum |w| = 3.8$ and $\sum w^2 = 5.3$, and the penalty is $0.038 + 0.053 = 0.091$. With a data gradient of zero, `backward` stores the penalty terms alone:

```text
dweights, penalty terms only:
[[ 0.02  -0.05   0.01 ]
 [ 0.03   0.012 -0.014]]
```

For the weight $-2$, the two terms are $-0.01$ and $-0.04$. The zero weight gets its $+0.01$.

The tests are `> 0`, so our class skips a strength of $-0.01$ without a word. The projects [MNIST](nn-p01), [Fashion-MNIST](nn-p03) and [California housing](nn-p04) reject it.

</details>

## 6. Checking the new terms

If we had forgotten the penalty in `backward`, the printed loss would go up, the weights would never feel anything, and no error would appear. So [`gradient_check.py`](codebox) measures the slopes with central differences, as in [post 21](nn-021), for L1, L2 and both on ten seeds each.

In 29 of the 30 checks, the relative error is below the pass mark of $10^{-7}$. The last one has an absolute gap of at most $6.9 \times 10^{-11}$: the tiny gradient of post 21 again. Real mistakes stand out. Without the L2 term, the relative errors are 0.14 to 1.1, and without its factor 2, they are 0.07 to 1.3.

> **Find the mistake.** A colleague uses the `backward` of Section 5, with L2 at 0.01 on every array. The gradient check fails: in `dense2.dweights`, the largest absolute gap is 0.0451. "That is $2 \cdot 0.01$ times my largest weight, 2.2567," they say. "So the L2 term in `backward` is wrong." The loss function of the check ends like this:
>
> `data_loss = loss_activation.forward(dense2.output, y)`
>
> `return data_loss`

<details>
<summary>Show the mistake</summary>

**The check compares two different losses.** `backward` holds the gradient of the total loss, and the measured slopes belong to the data loss alone. The gap is the L2 term, in the right size. Add the `regularization_loss` of both layers to what the function returns.

</details>

<details>
<summary>Show the output of both scripts</summary>

[`gradient_check.py`](codebox), on ten seeds and at the corner of L1. At a weight of exactly 0, even correct code fails: the central difference sees the same penalty on both sides, and measures a slope of 0, where our class adds $\lambda$. Random weights practically never hit the corner.

```text
== Seeds 0 to 9: the largest relative error over the four arrays
penalties             largest relative error   largest absolute gap   seeds above the pass mark
L2 = 0.01             3.2e-07                  6.9e-11                [6]
L1 = 0.01             1.4e-08                  6.4e-11                []
L1 = L2 = 0.01        1.8e-08                  8.6e-11                []

== A weight of exactly zero under L1 = 0.01 (seed 0, dense2.weights[0, 0] set to 0)
dense2.dweights against the loss with the penalty: largest absolute gap 0.010000
the other three arrays: largest relative error 5.8e-10
the code's sign at w = 0: +1, so it adds 0.01; central difference of 0.01 * |w| at 0: 0
```

[`what_can_go_wrong.py`](codebox), with the largest relative error and the largest absolute gap in brackets:

```text
gradient         correct              no term in backward   term without the 2
dense2.dweights  3.9e-09 (1.8e-11)    1.1e+00 (4.5e-02)     1.3e+00 (2.3e-02)
dense2.dbiases   1.2e-10 (2.0e-11)    1.4e-01 (5.3e-02)     7.2e-02 (2.7e-02)
dense1.dweights  5.9e-09 (1.8e-11)    1.0e+00 (1.4e-02)     5.0e-01 (7.2e-03)
dense1.dbiases   2.0e-10 (1.1e-11)    1.0e+00 (1.8e-02)     5.0e-01 (8.9e-03)
```

</details>

## 7. Results on the spiral

We train a network as large as that of post 28 on five seeds: without a penalty, with L2, and with L1, both at $\lambda = 5 \times 10^{-4}$ on the first layer.

<details>
<summary>The exact setup</summary>

`nnfs.init()` is called once. Then, for each seed, we draw 300 training points, 300 test points and the weights at `0.01 * randn`, in this order. The network is `Layer_Dense(2, 64)`, ReLU, `Layer_Dense(64, 3)`, softmax and cross-entropy, trained for 10,001 full-batch epochs by Adam with a learning rate of 0.05 and a decay of 1e-5. The penalties sit on the weights and biases of `dense1`.

On seed 7, both penalties together reach 56.67 percent on the test points. In posts [27](nn-027) and [28](nn-028), the learning rate was 0.02, and the test points came after the weights. So our runs without a penalty are not theirs, and we compare only with our own. All figures are measured forward-only after the last update.

</details>

![One row per run for seeds 0 to 4, three runs per seed: no penalty, L2 and L1, both at 5 times 10 to the minus 4, on an accuracy axis from 70 to 100 percent. Each run is a line from its test accuracy, a solid mark, to its training accuracy, a hollow mark. On every seed the L2 and L1 lines start further right than the line without a penalty and are shorter: test accuracy 78.67, 84.00 and 80.33 percent on seed 0, 73.00, 85.67 and 86.67 on seed 1, 77.33, 81.00 and 83.00 on seed 2, 81.33, 84.67 and 83.33 on seed 3, 82.33, 86.67 and 83.33 on seed 4.](diagrams/03-train-and-test-per-seed.svg)

*Compare the three lines of one seed. The length of a line is the gap.*

**L2 helped on all five seeds.** The test accuracy rose by 3.33 to 12.67 points, the gap narrowed by 3.00 to 5.67 points, and the test loss fell.

**So did L1, but it narrowed the gap less.** The test accuracy rose by 1.00 to 13.67 points, and the gap narrowed by 0.67 to 3.33 points. (The smallest rise is within the noise of a test set, about 2.2 points by post 28, Section 4.)

**Then we ran seeds 5 to 9.** L1 raised the test accuracy on all five, and L2 on three. That makes ten of ten seeds for L1, and eight for L2, with one tie and one loss of 1.00 point. Each narrowed the gap on nine. L1 was ahead of L2 on six seeds and behind on four, which is no ranking.

<details>
<summary>Show the ranges for each penalty</summary>

Seeds 0 to 4. Accuracies are in percent, and the gap is in points. Both penalties together gave the smallest gap, 1.67 points on seed 0, mostly because the training accuracy fell to 82.00 percent. On seed 7, they cost 24.00 points of test accuracy.

| Penalty on `dense1` | Script | Training accuracy | Test accuracy | Gap | Test data loss |
|---|---|:---:|:---:|:---:|:---:|
| none | `seeds_none.py` | 84.67 to 97.67 | 73.00 to 82.33 | 11.67 to 16.67 | 0.758 to 1.073 |
| L2, $5 \times 10^{-4}$ | `seeds_l2.py` | 92.67 to 96.33 | 81.00 to 86.67 | 7.00 to 12.33 | 0.455 to 0.636 |
| L1, $5 \times 10^{-4}$ | `seeds_l1.py` | 95.00 to 97.33 | 80.33 to 86.67 | 9.33 to 16.00 | 0.485 to 0.775 |
| L1 and L2, both $5 \times 10^{-4}$ | `seeds_l1_l2.py` | 82.00 to 96.33 | 77.33 to 88.00 | 1.67 to 11.33 | 0.440 to 0.682 |

</details>

### What became of the hedges

The sum of the squares is 14 to 39 times smaller under L2, and 5 to 11 times under L1. No weight ended at exactly zero in any run, as Section 3 leads us to expect. So we count those that are *nearly* zero.

> **Predict first.** Without a penalty, none of the 128 weights ends within 0.001 of zero. With L1, 6 to 22 do, depending on the seed. How many do with L2?
>
> - **A.** None on any seed, because L2 hardly pulls at small weights
> - **B.** More than with L1 on every seed, because L2 shrank the weights more
> - **C.** About 0 to 20, because on some weights nothing pulls against L2

<details>
<summary>Check your prediction</summary>

**C.** It is 0 to 18, and on seed 0 even more than with L1. These weights belong to dead neurons ([post 06](nn-006)), which output 0 on every training point. So the data send them no gradient. They are hedges that shelter nothing, and any tax wears them away.

</details>

![Two stacked bar charts of the weights of the first layer below 0.001 after training, one bar per seed, 0 to 4. Left, L2 at 5 times 10 to the minus 4: 18, 0, 4, 12 and 6 weights, all of them in dead neurons. Right, L1 at the same strength: 7 and 9, 2 and 4, 3 and 11, 6 and 16, 3 and 8 weights in dead and in live neurons, totals 16, 6, 14, 22 and 11.](diagrams/04-near-zero-weights.svg)

*Grey bars belong to dead neurons, and coloured ones to neurons that still fire.*

In the neurons that still fire, L2 leaves no weight near zero, and L1 leaves 4 to 16. There is the textbook difference, and the raw count had hidden it.

> **Tip.** When somebody reports a sparse network, ask two things: below which threshold does a weight count as zero, and how many of these belong to dead neurons?

<details>
<summary>Show what the penalties did to the weights</summary>

The 128 weights of `dense1`, over seeds 0 to 4:

| Penalty on `dense1` | $\sum \lvert w \rvert$ | $\sum w^2$ | Dead neurons of 64 | Weights with $\lvert w \rvert < 0.001$ | Of these, in live neurons | Weights equal to 0 |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| none | 321.91 to 504.13 | 1,935.66 to 4,183.64 | 12 to 23 | 0 | 0 | 0 |
| L2, $5 \times 10^{-4}$ | 86.79 to 109.45 | 99.64 to 141.04 | 0 to 11 | 0 to 18 | 0 | 0 |
| L1, $5 \times 10^{-4}$ | 124.11 to 144.36 | 345.70 to 435.02 | 4 to 7 | 6 to 22 | 4 to 16 | 0 |
| L1 and L2, both $5 \times 10^{-4}$ | 64.21 to 81.17 | 74.72 to 95.38 | 11 to 18 | 4 to 22 | 0 to 8 | 0 |

In dead neurons, L2 even does the more thorough job: 40 of their 44 weights are within 0.001 of zero, against 21 of 52 under L1. This reverses the plain steps of Section 3, and Adam is the likely reason. [`single_weight.py`](codebox) gives Adam one weight with a penalty and nothing else, for 10,001 steps with the settings of our runs. Of the last 1,000 steps, the weight is within 0.001 of zero on 940 under L2, and on 214 under L1, because Adam keeps jumping over the corner. It is never exactly 0.

</details>

### More data instead

With 1,000 points per class in place of 100, the gap is only 0.90 to 3.00 points without any penalty, and there is little left for L2 to do. On four seeds, it changed the test accuracy by $-0.43$ to $+1.30$ points. (On the fifth, the run without a penalty got stuck.)

## 8. Choosing $\lambda$

We had fixed the strength $5 \times 10^{-4}$ before we compared anything. Is it a good one?

![Two dot charts, one row per L2 strength, 0, 10 to the minus 4, 5 times 10 to the minus 4, 10 to the minus 3 and 10 to the minus 2, each row a band over seeds 0 to 4 with a tick per seed and a dot at the mean. Left, training accuracy from 80 to 100 percent: the three middle strengths sit between 92.67 and 98.67, and 10 to the minus 2 falls to 81.00 to 89.00. Right, test accuracy from 70 to 95 percent, with mean test accuracies of 78.53, 84.67, 84.40, 83.53 and 77.33: the bands of the three middle strengths overlap almost entirely, and their means lie 5.0 to 6.1 points above that of no penalty.](diagrams/05-strength-sweep.svg)

*L2 at four strengths. Each band runs from the lowest to the highest of five seeds, and grey is no penalty.*

**From $10^{-4}$ to $10^{-3}$, we cannot tell the strengths apart.** Their means lie within 1.2 points, and the seeds of one strength up to 10 points apart. All three beat no penalty, by 5.0 to 6.1 points in the mean.

**At $10^{-2}$, the tax is too high.** The training accuracy falls to between 81.00 and 89.00 percent, and the test accuracy is below that of the untaxed network on four of the five seeds. This is underfitting, with the smallest mean gap of the sweep.

> **Watch out.** The loss of the training loop cannot tell you which strength is best. On average it goes up at every step of our sweep, from 0.1603 to 0.5161, while the test accuracy first rises and then falls.

To choose a strength, compare the candidates on validation data, and open the test set once, for the winner ([post 29](nn-029)). (We looked at it for every strength, but choose nothing here.) If training and validation accuracy are both low, the strength is probably too high. If only the validation accuracy is low, the strength may be too low, or you need another lever.

> **Tip.** Search in powers of ten first, say from $10^{-5}$ to $10^{-2}$, with several seeds each. Refine only where candidates differ by more than seeds do. And tune L1 and L2 separately: the same $\lambda$ multiplies different sums.

<details>
<summary>Show the sweep in numbers</summary>

| L2 strength | Script | Training accuracy | Test accuracy (mean) | Gap | $\sum w^2$ in `dense1` |
|---|---|:---:|:---:|:---:|:---:|
| 0 | `seeds_none.py` | 84.67 to 97.67 | 73.00 to 82.33 (78.53) | 11.67 to 16.67 | 1,935.66 to 4,183.64 |
| $10^{-4}$ | `l2_weak.py` | 95.00 to 98.67 | 78.33 to 88.33 (84.67) | 6.67 to 16.67 | 347.29 to 463.01 |
| $5 \times 10^{-4}$ | `seeds_l2.py` | 92.67 to 96.33 | 81.00 to 86.67 (84.40) | 7.00 to 12.33 | 99.64 to 141.04 |
| $10^{-3}$ | `l2_strong.py` | 93.33 to 95.67 | 81.00 to 86.67 (83.53) | 7.00 to 13.67 | 61.57 to 72.44 |
| $10^{-2}$ | `l2_too_strong.py` | 81.00 to 89.00 | 76.00 to 79.67 (77.33) | 3.33 to 13.00 | 7.98 to 11.52 |

The weights shrink with every step up, and no two neighbouring rows overlap in the last column. On seed 0 at $5 \times 10^{-4}$, the penalty ends at 0.0890 under L1, and at 0.0637 under L2.

</details>

## 9. Weight decay and priors

Put the new gradient into the update of [post 22](nn-022), and collect the terms with $w$:

$$w \leftarrow w - \alpha \left( \frac{\partial L_{\text{data}}}{\partial w} + 2 \lambda w \right) = (1 - 2 \alpha \lambda) \, w - \alpha \frac{\partial L_{\text{data}}}{\partial w}$$

So with plain gradient descent, each step shrinks every weight by a fixed factor, and follows the data as usual. This is **weight decay**. Krogh and Hertz (1992) analysed why it can improve generalisation. But our runs used Adam.

> **Predict first.** We hand Adam one weight of 1, with an L2 penalty as its only gradient, for 100 steps at a learning rate of 0.001. With $\lambda = 1$, the weight ends at 0.9017. Where does it end with $\lambda = 0.0001$?
>
> - **A.** At about 0.9, almost the same place
> - **B.** At about 0.99998, because the pull is ten thousand times weaker
> - **C.** At about 0.99, because the root in Adam softens the difference

<details>
<summary>Check your prediction</summary>

**A.** It ends at 0.9018. Adam divides the average gradient by the root of the average square ([post 27](nn-027)), and a factor that sits in both cancels. So each step is about one learning rate long. Answer B is what the fixed factor would give, the last column of [`single_weight.py`](codebox):

```text
lambda    Adam, L2 in the gradient    w * (1 - 2 * 0.001 * lambda)^100
0.0001    0.901793                    0.999980
0.01      0.901744                    0.998002
1         0.901744                    0.818567
```

</details>

This weight had no data to listen to. In a real run, the gradient of the data enters the same averages, and the strength did matter in Section 8. Loshchilov and Hutter (2019) proposed to shrink the weights directly, beside the adaptive step, by a fixed factor. That is AdamW.

> **Good to know.** If the data loss is a negative log-likelihood, a penalty is a **prior**, a belief about the weights from before the data. L2 stands for a Gaussian prior around zero, and L1 for a Laplace prior, with a sharp peak there.

<details>
<summary>Which variance belongs to which strength?</summary>

The negative logarithm of a Gaussian density with mean 0 and variance $\sigma^2$ is $w^2 / (2 \sigma^2)$ plus a constant. If the data loss is the sum over the samples, $\lambda w^2$ therefore means $\sigma^2 = 1 / (2 \lambda)$. If it is the mean over $N$ samples, as in this series, it means $\sigma^2 = 1 / (2 N \lambda)$. A stronger penalty is a firmer belief in small weights.

</details>

## 10. Make it run: the scripts

| Script | What it shows | Time |
|---|---|:---:|
| [`network.py`](codebox) | the classes and the training loop, the gradients of Section 2, the layer of Section 5 | 1 s |
| [`single_weight.py`](codebox) | one weight under each penalty, with plain steps and with Adam | 1 s |
| [`gradient_check.py`](codebox), [`what_can_go_wrong.py`](codebox) | the check of Section 6, and three mistakes | 1 s each |
| [`seeds_none.py`](codebox), [`seeds_l2.py`](codebox), [`seeds_l1.py`](codebox), [`seeds_l1_l2.py`](codebox) | the runs of Section 7 | 30 to 50 s each |
| [`l2_weak.py`](codebox), [`l2_strong.py`](codebox), [`l2_too_strong.py`](codebox) | the other strengths of Section 8 | 30 to 50 s each |

[`more_data.py`](codebox), a longer job, trained ten networks on 3,000 points in 10 to 20 minutes. All scripts need the `nnfs` package.

## Case file: the hoses on the bench

The test bench below is invented. The numbers come from small training runs on made-up hoses.

Once a year, the fire brigades of a county send in their hoses. Each hose is held under pressure for five minutes. Two numbers are written down: the drop in pressure, from 0 to 0.6 bar, and the stretch of the hose, from 1 to 9 percent. An expert decides: engine, training ground or scrap.

A small network learns this from 90 hoses. It writes a card for the expert, with a probability for each verdict. Both layers pay an L1 penalty, and three strengths were tried. For the 200 hoses of the validation set, the script printed `loss = data_loss + regularization_loss`:

| $\lambda$ | Printed loss, 200 validation hoses | $\sum \lvert w \rvert$, both layers |
|:---:|:---:|:---:|
| 0.0003 | 1.505 | 164.73 |
| 0.001 | 0.796 | 36.93 |
| 0.03 | 0.820 | 9.80 |

The networks get about equally many of these hoses right, 146 to 151. So the probabilities have to decide.

> **Case question 1.** Which strength do you choose?
>
> - **A.** 0.001, because its printed loss is the lowest
> - **B.** 0.0003, because its penalty pulls the least and leaves the data the most say
> - **C.** 0.03, because its predictions are the best of the three

<details>
<summary>Check your answer</summary>

**C.** The card shows predictions, and the penalty is no part of them. Take $\lambda \sum |w|$ off each printed loss. That leaves $1.505 - 0.049 = 1.456$, then $0.796 - 0.037 = 0.759$, and for 0.03 only $0.820 - 0.294 = 0.526$.

</details>

In the first layer of the chosen network, the weights of the pressure drop add up to 4.38 in absolute value, and those of the stretch to 0.45. "L1 has done its job," says the head of the bench. "The network hardly uses the stretch. We can stop measuring it."

> **Case question 2.** What do you say?
>
> - **A.** Yes, because L1 pushes the weights of inputs that are not needed towards zero
> - **B.** No, because a weight of the one input cannot be compared with a weight of the other
> - **C.** No, because an input that is not needed would have weights of exactly zero

<details>
<summary>Check your answer</summary>

**B.** One unit of the first input is a whole bar, more than any hose loses. One unit of the second is a single percent. Over its whole range, the pressure drop moves the hidden sums by $4.38 \cdot 0.6 = 2.6$ in all, and the stretch by $0.45 \cdot 8 = 3.6$. This does not prove that the stretch matters, but the small weights prove nothing either. The penalty knows nothing of units. Answer C fails because gradient steps leave no exact zeros.

</details>

<details>
<summary>Close the case</summary>

The strength 0.03 goes into the report, with data losses only. The tape measure stays: trained without the stretch, at six strengths from 0.0001 to 0.03, the network got at most 114 of the 200 hoses right. For the next version, both inputs are first brought to a common scale, fitted on the training hoses, so that the tax treats them alike.

We made up ten such benches. On nine, the printed loss preferred 0.001 to 0.03. On 5,000 new hoses each, 0.03 had the lower data loss on seven of the ten. On one it was far too strong. So every bench needs a sweep of its own.

</details>

## Common pitfalls

A last look at the traps, each of which you have now met:

1. Adding the penalty to the loss and forgetting the gradient.
2. Reporting a penalty inside a test or validation loss.
3. Expecting exact zeros from L1 with gradient steps.
4. Counting the weights of dead neurons as sparsity.
5. Choosing $\lambda$ from one seed, or from the loss of the training loop.
6. Expecting a fixed decay from L2 under Adam.

## Further reading

- Bishop, C. M., *[Pattern Recognition and Machine Learning](https://www.microsoft.com/en-us/research/people/cmbishop/prml-book/)*, chapter 3 (Springer, 2006). Regularised least squares and its Bayesian reading.
- Goodfellow, I., Bengio, Y., and Courville, A., *[Deep Learning](https://www.deeplearningbook.org/contents/regularization.html)*, section 7.1 (MIT Press, 2016).
- Kinsley, H. and Kukieła, D., *[Neural Networks from Scratch in Python](https://nnfs.io/)*, chapter 14 (2020).
- Krogh, A. and Hertz, J. A., *["A Simple Weight Decay Can Improve Generalization"](https://papers.nips.cc/paper/1991/hash/8eefcfdf5990e441f0fb6f3fad709e21-Abstract.html)* (NeurIPS, 1992).
- Loshchilov, I. and Hutter, F., *["Decoupled Weight Decay Regularization"](https://arxiv.org/abs/1711.05101)* (ICLR, 2019).
- Tibshirani, R., *["Regression Shrinkage and Selection via the Lasso"](https://doi.org/10.1111/j.2517-6161.1996.tb02080.x)* (Journal of the Royal Statistical Society, 1996).

## What to read next

- **[Post 31 - Dropout](nn-031):** the other regulariser of the series, which acts on activations instead of weights.
- **[Post 29 - Validation and hyperparameter tuning](nn-029):** how a strength is chosen without spending the test set.
