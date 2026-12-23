# 25 - AdaGrad

> **TL;DR.** So far, one learning rate has served all 387 parameters of our spiral network, although their first gradients differ by a factor of up to about 40,000. AdaGrad gives every parameter a rate of its own, worked out from the gradients that this parameter has received. In this post we build it, watch its first ten updates, and compare it with gradient descent and momentum on five seeds. We also see what its memory costs.

![Two charts of the weights w1 and w2 of the loss w1 squared over 100 plus w2 squared against the step, from the start (1, 1), where the gradients are 0.02 and 2.0, for 100 steps with a learning rate of 0.1. Under gradient descent, left, w2 is at 0.8 after one step and at 2.0 times 10 to the minus 10 after 100, while w1 ends at 0.8186. Under AdaGrad, right, the two weights take one path, 0.5537 after 10 steps and 0.027387 after 100, with caches of 0.004011 and 40.11.](diagrams/01-one-rate-two-weights.svg)

*Two weights on their way to zero, with the same start and the same learning rate. On the left, the weight with the small gradient is left behind. On the right, each weight's step is divided by the root of its **cache**, the sum of all its squared gradients so far.*

<details>
<summary>In a hurry? The whole post in one minute</summary>

Reading the full post? Leave this closed, because it gives away the answers.

- **One rate cannot suit gradients of very different sizes.** What is right for the large ones leaves the small ones crawling.
- **AdaGrad divides each step by the root of the parameter's own cache.** The scale of the gradient cancels, and every first step is about as long as the learning rate.
- **At a rate of 1, that first step is a jump.** The loss of our spiral network goes from 1.10 to 9.91 in two updates, and 32 of 64 hidden neurons are dead by epoch 10.
- **It still beats plain gradient descent.** Its accuracy is higher on all five seeds. Against momentum, it is ahead on three.
- **The cache never shrinks, so no rate ever rises.** AdaGrad is made for rare gradients. In long runs with steady ones, its steps wear out.

**Have ten minutes?** Read [Section 2](#2-the-adagrad-idea) for the rule, and [Section 7](#7-what-happens-when-it-runs) for the run.

</details>

> **Before you start.**
>
> **Prerequisites:** [Post 24 - Momentum](nn-024).
>
> **Safe to skip?** Yes, if you can write the AdaGrad update with its cache from memory, say how long the first step of every parameter is, and explain why the effective learning rate of a parameter never rises.
>
> **After reading, you will be able to:**
>
> - Explain why one global learning rate cannot suit parameters whose gradients differ in scale.
> - Implement Optimizer_Adagrad with a per-layer weight_cache and bias_cache.
> - Predict when AdaGrad helps and when its shrinking effective learning rates dominate.

---

## 1. The question: what does one learning rate cost?

The caretaker of a block of flats answers every complaint. The third floor writes four pages in capitals: the lift is a death trap. The ground floor writes one line, in pencil: the tap may be dripping a little. If noise decides, the tap will drip until spring.

So the caretaker opens a file for each flat, and weighs every new letter against what that flat has sent before. Now the first pencilled line counts as much as the first four pages of capitals.

But no letter is ever thrown away. Ten years on, the third floor's file is as thick as a mattress, and this time the ceiling really is coming down.

The optimisers of posts [22](nn-022) to [24](nn-024) keep no such files. They multiply every gradient of the network by the same learning rate $\alpha$. We ask: **what does that one number cost when gradients differ in size, and what can replace it?**

A loss with two weights shows the cost:

$$L(w_1, w_2) = \frac{w_1^2}{100} + w_2^2$$

Its minimum is at $(0, 0)$. At $(1, 1)$ the partial derivatives are $2 w_1 / 100 = 0.02$ and $2 w_2 = 2.0$, a factor of 100 apart. In [`adagrad.py`](codebox), gradient descent starts there with three different rates:

```text
gradient descent, alpha =  0.1: first steps 0.002 and 0.2; after 100 steps w1 = 0.8186, w2 = 2.037e-10
gradient descent, alpha =  0.5: first steps 0.01 and 1; after 100 steps w1 = 0.3660, w2 = 0
gradient descent, alpha = 10.0: first steps 0.2 and 20; after   5 steps w1 = 0.3277, w2 = -2.476e+06
```

A rate of 0.5 takes $w_2$ to its minimum in one step, and is far too small for $w_1$. A rate of 10 suits $w_1$ and throws $w_2$ into the millions. No rate in between helps. One step multiplies $w_2$ by $1 - 2\alpha$ and $w_1$ by $1 - \alpha/50$. The first factor is below 1 in size only for $0 < \alpha < 1$, and for all these rates the second one is above 0.98.

## 2. The AdaGrad idea

AdaGrad, short for *adaptive gradient*, was introduced by Duchi, Hazan and Singer (2011). For a parameter $\theta$ whose gradient at update $t$ is $g_t = \partial L / \partial \theta$, the file is a cache $G$. It starts at $G_0 = 0$ and adds up the squared gradients.

$$G_t = G_{t-1} + g_t^2$$

The step is then divided by the square root of the cache:

$$\theta_t = \theta_{t-1} - \frac{\alpha}{\sqrt{G_t} + \epsilon} \, g_t$$

The small constant $\epsilon$, $10^{-7}$ in our class, keeps the denominator above zero. The factor $\alpha / (\sqrt{G_t} + \epsilon)$ is the **effective learning rate** of this one parameter. Every weight and every bias has its own cache, and so its own rate.

**Why the square?** It removes the sign. A plain sum of gradients would stay near zero for a parameter that swings to and fro, which is the very parameter that needs shorter steps.

**Why the root?** Multiply all gradients of a parameter by a constant $c > 0$. The cache grows by $c^2$ and its root by $c$, so the step $\alpha g_t / \sqrt{G_t}$ does not change (we leave $\epsilon$ aside). In particular, the first step is $\alpha g_1 / \lvert g_1 \rvert$: it has the length $\alpha$, whatever the gradient is.

> **Watch out.** Forget the root, and the first step is about $1/g$: 10 for a gradient of 0.1, and 909 for one of 0.001. On our spiral network, one such update makes a weight as large as 1,580, and the loss is stuck at 10.9066 for the next 100 epochs.

With the root in place, the two weights of Section 1 travel together, as in the figure at the top. The caches differ by a factor of 10,000, their roots by 100, and that cancels the factor of 100 between the gradients.

<details>
<summary>Show the script's output</summary>

```text
AdaGrad, alpha = 0.1: after   1 steps w1 = 0.900000, w2 = 0.900000, caches 0.0004 and 4
AdaGrad, alpha = 0.1: after  10 steps w1 = 0.553732, w2 = 0.553731, caches 0.002272 and 22.72
AdaGrad, alpha = 0.1: after 100 steps w1 = 0.027387, w2 = 0.027387, caches 0.004011 and 40.11
```

</details>

## 3. A worked example: the cache grows forever

One parameter receives the gradient $g = 0.5$ at every update, with $\alpha = 1$. Its cache is $G_t = 0.25\,t$, so the effective rate is $1/\sqrt{0.25\,t} = 2/\sqrt{t}$. The step is the rate times the gradient, $1/\sqrt{t}$.

> **Predict first.** The first 100 updates move this parameter by 18.6. How far has it moved after 10,000 updates?
>
> - **A.** About 200
> - **B.** About 1,860
> - **C.** Hardly further than 18.6

<details>
<summary>Check your prediction</summary>

**A.** The sum $1 + 1/\sqrt{2} + 1/\sqrt{3} + \dots$ up to $1/\sqrt{t}$ grows like $2\sqrt{t}$, so a hundred times the updates give about ten times the distance. Answer B would need steps that keep their length. Answer C goes too far the other way: the distance grows slowly, but without limit.

</details>

![Two log-log charts over 1 to 10,000 updates with a learning rate of 1. Left, the effective learning rate for three constant gradients, three parallel lines: for 0.2 it falls from 5 to 0.05, for 0.5 from 2 to 0.02, through the table's values, and for 2.0 from 0.5 to 0.005; at update 1,000 the caches are 40 and 4,000 and the rates 0.158 and 0.0158. Right, for the gradient 0.5, the distance moved: AdaGrad through the table's values to 198.54, gradient descent 0.5 per step to 5,000.](diagrams/02-constant-gradient.svg)

*Left: with a constant gradient, every rate falls like $1/\sqrt{t}$, and a gradient ten times smaller keeps a rate ten times larger. Right: gradient descent never tires, and moves 0.5 at every step, 5,000 in all.*

Unlike the decay of post 23, this shrinking is separate for each parameter, and nobody sets it. It follows from the gradients that came in.

<details>
<summary>Show the table behind the figure</summary>

```text
      t        G     sqrt(G)   alpha/sqrt(G)   distance moved
      1     0.25     0.500       2.0000           1.00
      2     0.50     0.707       1.4142           1.71
     10     2.50     1.581       0.6325           5.02
    100    25.00     5.000       0.2000          18.59
   1000   250.00    15.811       0.0632          61.80
  10000  2500.00    50.000       0.0200         198.54
```

</details>

## 4. The structural flaw: rates that only fall

A square is never negative, so $G_t \ge G_{t-1}$ at every update, and nothing in the rule lowers a cache. The effective rate of a parameter can fall or stay where it is. It cannot rise.

After $t$ updates, the cache is $t$ times the mean of the squared gradients. Write $g_\text{rms}$ for the root of that mean, the typical size of the gradient, and leave $\epsilon$ and any decay aside:

$$\frac{\alpha}{\sqrt{G_t}} = \frac{\alpha}{g_\text{rms} \sqrt{t}}$$

So, while the typical size stays the same, halving a rate takes four times as many updates. With $\alpha = 1$, 10,000 updates with gradients of a typical size of 1 take the rate down to 0.01. With a typical size of 0.01, it is still at 1. Large gradients and long runs are where the shrinking bites.

It also bites late. Large gradients from the first updates stay in the cache for good. When the parameter has to move again, thousands of updates later, and the new gradients are much smaller, it barely follows. This is not the dead neuron of [post 17](nn-017), whose gradient is zero: here the letter arrives, and the file is too thick.

## 5. The optimiser class

AdaGrad gets a class of its own beside `Optimizer_SGD`. The constructor takes `epsilon` where that of post 24 took `momentum`, and `pre_update_params` and `post_update_params` are those of [post 23](nn-023):

```python
class Optimizer_Adagrad:

    def __init__(self, learning_rate=1.0, decay=0.0, epsilon=1e-7):
        self.learning_rate         = learning_rate
        self.current_learning_rate = learning_rate
        self.decay                 = decay
        self.epsilon               = epsilon
        self.iterations            = 0

    # pre_update_params and post_update_params: as in post 23.

    def update_params(self, layer):
        # Lazy cache creation on first call.
        if not hasattr(layer, 'weight_cache'):
            layer.weight_cache = np.zeros_like(layer.weights)
            layer.bias_cache   = np.zeros_like(layer.biases)

        # Accumulate squared gradients.
        layer.weight_cache += layer.dweights ** 2
        layer.bias_cache   += layer.dbiases ** 2

        # Per-parameter update.
        layer.weights -= self.current_learning_rate * layer.dweights / \
                         (np.sqrt(layer.weight_cache) + self.epsilon)
        layer.biases  -= self.current_learning_rate * layer.dbiases / \
                         (np.sqrt(layer.bias_cache)   + self.epsilon)
```

**The cache is filled before it is used.** So the current gradient already stands in its own denominator, which is what makes the first step $\alpha$ long. With an empty cache, that step would be $\alpha g / \epsilon$, ten million times $\alpha g$.

**The decay is still there.** The $\alpha$ of the formula is `current_learning_rate`, so the effects of schedule and cache multiply.

> **Watch out.** As in post 24, leave out the `hasattr` test, and the arrays are emptied on every call. Then the cache holds a single squared gradient, and every step is as long as the learning rate. On seed 0 of the spiral, all 64 hidden neurons end up dead.

Like the velocities of post 24, the caches live on the layer, with one entry for each weight and each bias.

> **Watch out.** As in post 24, a new optimiser object finds the old arrays on the layers. It restarts only the schedule.

And $\epsilon$? A parameter whose gradients have all been exactly zero has a cache of zero. With $\epsilon = 0$, its step would be $0/0$, and NumPy would warn, write `nan` into the weight, and carry on.

> **Good to know.** Some put $\epsilon$ under the root, $\sqrt{G + \epsilon}$. That is not wrong, but it is another algorithm: it shortens the first step wherever the gradient is not well above $\sqrt{\epsilon} = 3.2 \times 10^{-4}$. More than half of the first gradients of our network lie below that, so do not compare results across the two forms.

<details>
<summary>Show the script's output on epsilon and the emptied cache</summary>

```text
first gradient          1e-01     1e-03     1e-04     1e-05
step, epsilon outside   1.0000    0.9999    0.9990    0.9901
step, epsilon inside    1.0000    0.9535    0.3015    0.0316
the two agree while |g| is well above sqrt(epsilon) = 3.16e-04
```

```text
steps for the gradients 0.5 and 0.0: [ 1. nan]   warning: invalid value encountered in divide
with epsilon = 1e-7:                [ 0.9999998 -0.       ]
```

```text
epoch    10: loss 4.9378, accuracy 0.3433, dead neurons 54 of 64
epoch   100: loss 2.8459, accuracy 0.3600, dead neurons 60 of 64
epoch 10000: loss 1.0986, accuracy 0.3333, dead neurons 64 of 64
```

</details>

## 6. The training loop

The loop is that of posts 23 and 24, with its four update lines. One line is different:

```python
optimizer = Optimizer_Adagrad(learning_rate=1.0, decay=1e-4)
```

The decay is ten times milder than in post 24, because the caches lower the rates as well. It leaves half of the learning rate at the end. Whether that is the better choice depends on the seed: with $10^{-3}$, the final loss is higher on three of five seeds and lower on two.

## 7. What happens when it runs

The data, the network and seed 0 are those of [post 22](nn-022). The weights start at a scale of 0.01. In the first backward pass, the 387 gradients range in size from $3.4 \times 10^{-8}$ to $1.4 \times 10^{-3}$, and plain gradient descent crawled from here.

> **Predict first.** The untrained network has a loss of 1.0986. What does it look like after the first two updates of AdaGrad, with $\alpha = 1$?
>
> - **A.** Almost the same, because the gradients are tiny
> - **B.** Clearly lower, because now every parameter takes a proper step
> - **C.** Several times higher, because the steps are far too long

<details>
<summary>Check your prediction</summary>

**C.** It goes to 6.2613, and then to 9.9083. The size of a gradient no longer matters, so almost every parameter moves by about 1 in the first update. For a weight near 0.01, that is a jump. Answer B forgets that a gradient tells which way is down *here*, and not a whole unit away.

</details>

### A rough start

After such a jump the gradients are large, so the caches fill at once and the steps become short. By epoch 10, the loss is back at 1.1331.

But something stays broken. By then, 32 of the 64 hidden neurons are dead: they output zero for all 300 samples. In the end it is 34. On seeds 1 to 4, too, nearly all of these neurons die in the first ten updates.

![Two charts of the documented run on seed 0 on one logarithmic epoch axis from 1 to 10,000. Top, the loss on a log scale: 6.2613 at epoch 1 and 9.9083 at epoch 2, back to 1.1331 at epoch 10, when 32 of the 64 hidden neurons are dead, then below ln 3 and down to 0.3847. Bottom, the effective rates on a log scale: the median of the 387 falls from 18.42 at epoch 1 to 1.20, and the smallest from 1.171 to 0.045.](diagrams/03-spiral-run.svg)

*The rates collapse in the first few updates, and then fall slowly.*

> **Tip.** Read AdaGrad's $\alpha$ as a distance and not as a multiplier. Compare it with the size of the weights before you start a run.

The network recovers, and ends at a loss of 0.3847 with 84.0 percent right. How far have the rates come down by then?

> **Find the mistake.** "I have checked the rates at the end of your run," says a colleague. "The median over all 387 parameters is 1.20, more than the learning rate that you started with. So this talk of dying rates is only theory." What has the colleague overlooked?

<details>
<summary>Show the mistake</summary>

**More than half of these rates belong to parameters that no longer learn.** A dead neuron passes no gradient to its two incoming weights, its bias and its three outgoing weights. The caches of these six parameters stop growing. Only the schedule still lowers their rates, which stay high and multiply zero. With 34 dead neurons, that is 204 of the 387 parameters, and their median rate is 3.71. Among the other 183, the median is 0.41, and 148 of them are below 1. The files of the dead neurons are thin because nobody lives there any more.

</details>

### Shrunk, and not dead

Among the 183 parameters that still learn, the median rate falls from 2.36 at epoch 100 to 0.41 at the end, a factor of 5.8. The schedule accounts for a factor of 2.0, and the caches for the other 2.9.

The loss still falls at the end, but slowly: by 0.0085 in the last 1,000 epochs, against 0.1149 between epochs 1,000 and 2,000. Whether shorter steps or flatter ground are to blame, this run cannot tell us.

<details>
<summary>Show the whole run in numbers</summary>

The loss, the accuracy and the dead neurons belong to the forward pass of the epoch, and the other columns to the state after its update. `below 1` counts the effective rates below 1. The smallest rate is the scheduled rate over the root of the largest cache: at the end, $0.5/\sqrt{123} = 0.045$.

```text
first update: |gradient| from 3.4e-08 to 1.4e-03 (median 9.3e-05); |step| from 0.254 to 1.000 (median 0.999)
 epoch    loss   acc    dead   lr      G median   G max     rate median  rate min  below 1   mean |step|
     0  1.0986  0.360    0   1.0000  8.74e-09  1.98e-06    10685.16   709.779       0   9.94e-01
     1  6.2613  0.343    0   0.9999  2.95e-03  7.29e-01       18.42     1.171       0   9.42e-01
     2  9.9083  0.303   13   0.9998  3.09e-02  2.48e+00        5.69     0.634      20   5.31e-01
    10  1.1331  0.360   32   0.9990  6.71e-02  8.16e+00        3.86     0.350      46   9.08e-03
   100  1.0114  0.453   34   0.9901  8.21e-02  8.61e+00        3.46     0.337      48   1.18e-02
  1000  0.6704  0.690   34   0.9091  1.24e-01  1.44e+01        2.58     0.240      88   5.63e-03
  2000  0.5555  0.787   34   0.8333  1.30e-01  2.05e+01        2.32     0.184      99   4.59e-03
  5000  0.4585  0.813   34   0.6667  1.59e-01  4.93e+01        1.67     0.095     136   2.92e-03
  9000  0.3932  0.840   34   0.5263  1.69e-01  1.15e+02        1.28     0.049     170   1.20e-03
 10000  0.3847  0.840   34   0.5000  1.72e-01  1.23e+02        1.20     0.045     177   9.42e-04
final: loss 0.3847, accuracy 0.8400, dead neurons 34 of 64
smallest change of any cache entry between two consecutive epochs: 0.0e+00
```

```text
epoch   100: 204 parameters of dead neurons, rate median 7.34, 197 above 1; the other 183, rate median 2.36, 142 above 1
epoch 10000: 204 parameters of dead neurons, rate median 3.71, 175 above 1; the other 183, rate median 0.41, 35 above 1
```

</details>

### Five seeds

After such a start, is the method any good? Here it is beside the optimisers of posts 22 and 24, each at the settings of its own post.

![A dot plot of the final accuracy on the spiral after 10,001 epochs, one row per seed, on an axis from 50 to 100 percent, with a dot each for gradient descent, momentum and AdaGrad. AdaGrad's diamonds, labelled 84.0, 75.7, 81.7, 92.7 and 79.7 for seeds 0 to 4, lie right of gradient descent on every row, right of momentum on seeds 1, 2 and 3, and left of it on seeds 0 and 4.](diagrams/04-five-seeds.svg)

*AdaGrad (blue) ends to the right of gradient descent on every seed. Its order with momentum changes from seed to seed.*

**Against gradient descent, AdaGrad has the higher accuracy on all five seeds,** by 1.0 to 28.0 points. The last epoch of gradient descent is a matter of timing (post 22), so we also took means over the last 1,000 epochs. The result holds, with 3.9 to 25.4 points, and the mean loss is lower on all five as well.

**Against momentum, there is no winner.** On seed 0, AdaGrad is 11.7 points behind. But it is ahead on seeds 1, 2 and 3, by accuracy and by loss. Momentum's accuracies lie between 68.7 and 98.0 percent, and those of AdaGrad between 75.7 and 92.7.

Both pay with neurons. AdaGrad ends with 22 to 42 dead ones and momentum with 13 to 48, where gradient descent has 2 to 11.

<details>
<summary>Show the loss, the accuracy and the dead neurons of all fifteen runs</summary>

Each cell gives the final loss, the final accuracy, and the number of dead neurons out of 64.

| Seed | `Optimizer_SGD(learning_rate=1.0)` | `Optimizer_SGD(learning_rate=1.0, decay=1e-3, momentum=0.9)` | `Optimizer_Adagrad(learning_rate=1.0, decay=1e-4)` |
|:---:|:---:|:---:|:---:|
| 0 | 0.8737, 0.6467, 3 | 0.1209, 0.9567, 13 | 0.3847, 0.8400, 34 |
| 1 | 0.5091, 0.7467, 6 | 0.5986, 0.6867, 32 | 0.5319, 0.7567, 42 |
| 2 | 0.9906, 0.5367, 11 | 0.5271, 0.7300, 48 | 0.3792, 0.8167, 34 |
| 3 | 0.3943, 0.8700, 2 | 0.3687, 0.8167, 37 | 0.2191, 0.9267, 22 |
| 4 | 0.4843, 0.7867, 3 | 0.0865, 0.9800, 23 | 0.4048, 0.7967, 38 |

</details>

## 8. When AdaGrad is the right choice

The home ground of AdaGrad is **sparse gradients**: parameters that only now and then receive a gradient, like the weights of an input that is almost always zero. A schedule lowers their rate while they wait. A cache does not.

> **Predict first.** Two parameters are trained for 1,000 updates with $\alpha = 1$ and no decay. The first receives a gradient of 1 at every update, and the second the same gradient at every hundredth. How much larger is the effective rate of the second one at the end?
>
> - **A.** 100 times
> - **B.** 10 times
> - **C.** Not at all: the two rates are equal

<details>
<summary>Check your prediction</summary>

**B.** The caches are 1,000 and 10, and one over the root gives rates of 0.0316 and 0.3162. Answer A forgets the root. Answer C forgets that the cache is a sum over all updates, and that a zero adds nothing to it.

</details>

> **Good to know.** This is the setting of the original paper. It also proves guarantees, but for convex problems, and the loss of a neural network with a hidden layer is in general not convex.

Section 4 tells us when the price is low: in short runs, and with small gradients. The spiral has small ones, so a median rate of 0.41 was left. A typical size of 1 would have left 0.005.

The opposite case is a long run with sizeable gradients at every update. For that, posts [26](nn-026) and [27](nn-027) use caches that can shrink again.

## 9. Make it run: six scripts

| Script | What it shows | Time |
|---|---|:---:|
| [`adagrad.py`](codebox) | the class, the small examples of Sections 1, 2, 3 and 8, and the run of Section 7 | 7 s |
| [`what_can_go_wrong.py`](codebox) | the missing root, the emptied cache, and two mistakes with $\epsilon$ | 10 s |
| [`seeds_sgd.py`](codebox), [`seeds_momentum.py`](codebox), [`seeds_adagrad.py`](codebox) | five seeds for each optimiser | 35 to 50 s each |
| [`seeds_decay.py`](codebox) | AdaGrad with ten times the decay | 35 to 50 s |

All need the `nnfs` package. The means over 1,000 epochs, and the dead neurons at epoch 10 on seeds 1 to 4, come from longer logs of the same runs.

## Case file: the four sung lines

The studio below is invented. The numbers come from small training runs on subtitle lines that we made up.

A studio subtitles films. A single dense layer with softmax is to learn how long each line stays on the screen, short, normal or long, from four yes-or-no marks. *Two speakers* is set on 483 of the 1,200 training lines, and *sung* on just four. Sung lines should always stay long.

All 1,200 lines go into every update, and there is time for 200 updates. The first gradients of the *two speakers* weights reach 0.13 in size, and those of the *sung* weights 0.0022.

| Gradient descent, rate | Mean loss, last 50 epochs | Updates that raised the loss | Lines right, of 1,200 | Sung lines right |
|:---:|:---:|:---:|:---:|:---:|
| 1 | 0.486 | 0 | 1,102 | 0 of 4 |
| 3 | 0.456 | 0 | 1,103 | 1 of 4 |
| 10 | 0.544 | 77 | 1,103 | 1 of 4 |

The editors themselves agree on about 92 percent of the lines, so the studio is content, until the first musical comes in.

> **Case question 1.** The budget stays at 200 updates. Which change do you try first?
>
> - **A.** A rate of 5, because the best one must lie between 3 and 10
> - **B.** A rate of 10 with the decay of post 23, because that calms the bouncing
> - **C.** AdaGrad with a rate of 1, because the *sung* weights hardly move

<details>
<summary>Check your answer</summary>

**C.** The gradients differ by a factor of about 60, because a mark on four lines adds little to a mean over 1,200. That is the trouble of Section 1, and plans A and B still look for one rate for everybody. We tried both, B with a tenth of the rate left at the end, and each got one sung line right. AdaGrad got all four, with 1,106 lines in total and a mean loss of 0.442.

</details>

A large streaming service has trained such a network with AdaGrad from its first day, with a rate of 1 and no decay. It makes one update for every 60 new lines, about ten for each film. After 10,000 films and 100,000 updates, its house style changes: two speakers no longer earn a line extra time.

> **Case question 2.** How do you get it to follow after as few films as possible?
>
> - **A.** Set the caches to zero, and go on training on the new lines
> - **B.** Create a new optimiser object, and go on training on the new lines
> - **C.** Change nothing, and go on training on the new lines

<details>
<summary>Check your answer</summary>

**A.** The *two speakers* weights have received gradients at almost every update, so their files are thick. Plan B leaves the caches on the layer, and without a decay there is no schedule to restart. Under plan C, the new mistakes do bring large gradients, but these make the caches larger still, and the rates smaller.

</details>

<details>
<summary>Close the case</summary>

We tried it on twelve streams of new lines, and waited until the network kept nine in ten of the two-speaker lines right. With the old caches, that took 45 to 58 updates, about five films. With empty ones, it took 1 to 20, and mostly less than one film. The price is a rough start: the first steps are as long as the rate again, so for a few updates other lines go wrong as well. The service empties the caches, checks the first two films by hand, and asks whether the caches could do that by themselves ([post 26](nn-026)).

</details>

## Common pitfalls

A last look at the traps, each of which you have now met:

1. Choosing $\alpha$ as if for gradient descent. Here it is the length of the first step.
2. Expecting fresh rates from a new optimiser object. The caches stay on the layers.
3. Reading one median over all rates, when half of them belong to dead neurons.
4. Ranking AdaGrad and momentum by one seed.

## Further reading

- Duchi, J., Hazan, E., and Singer, Y., *["Adaptive Subgradient Methods for Online Learning and Stochastic Optimization"](https://jmlr.org/papers/v12/duchi11a.html)* (Journal of Machine Learning Research, 2011). The original AdaGrad paper.
- Goodfellow, I., Bengio, Y., and Courville, A., *[Deep Learning](https://www.deeplearningbook.org/contents/optimization.html)*, chapter 8 (MIT Press, 2016).
- Kinsley, H. and Kukieła, D., *[Neural Networks from Scratch in Python](https://nnfs.io/)*, chapter 10 (2020).
- Ruder, S., *["An Overview of Gradient Descent Optimization Algorithms"](https://arxiv.org/abs/1609.04747)* (arXiv:1609.04747, 2016).

## What to read next

- **[Post 26 - RMSProp](nn-026):** the sum becomes a moving average, so that a cache can shrink again.
- **[Post 27 - Adam](nn-027):** that cache together with the velocity of [post 24](nn-024), and a correction for the first steps.
