# 23 - Learning-rate decay

> **TL;DR.** At a learning rate of 1, our spiral network learns in jumps, and gentler rates hardly get anywhere. In this post we let the rate shrink during the run: long steps first, short ones at the end. The formula fits on one line, and the optimiser needs only two short methods more. Then we measure what the shrinking buys, and what it costs.

![Top: the learning rate alpha_t = alpha_0 / (1 + d t) with alpha_0 = 1 over updates 0 to 10,000. d = 0 stays at 1, d = 10 to the minus 4 ends at 0.5, d = 10 to the minus 3, in blue, is at a half at update 1,000, a quarter at 3,000 and an eighth at 7,000, and d = 10 to the minus 2 is at 0.5 after 100 updates. Bottom: bars of the sum of the 10,001 rates, 10,001.0, 6,932.2, 2,398.4 and 462.0, which are 100.0, 69.3, 24.0 and 4.6 percent of the constant rate's sum.](diagrams/02-schedule-and-budget.svg)

*Above, the learning rate for four values of the **decay rate** $d$, the number that sets how fast it falls. Below, all the rates of a run added up: the distance that the run would cover if every gradient had length 1 and pointed the same way.*

<details>
<summary>In a hurry? The whole post in one minute</summary>

Reading the full post? Leave this closed, because it gives away the answers.

- **The rate falls with the number of updates.** $\alpha_t = \alpha_0 / (1 + d \cdot t)$ is at half its start after $1/d$ updates, and each further halving takes twice as long.
- **Choose $d$ from the end.** To have $1/k$ of the rate left at update $T$, take $d = (k - 1)/T$.
- **Two methods and a counter are enough.** One computes the rate before the layers are updated, and the other counts the step afterwards.
- **Decay calmed the loss on all five seeds.** The largest rise in one step fell from between 0.0553 and 1.1043 to at most 0.0152.
- **Mostly, it did not end lower.** The rates at $d = 10^{-3}$ add up to 24 percent of the constant ones, and the mean loss at the end was lower on one seed of five.
- **A flat loss is no proof of a minimum.** With $d = 10^{-2}$, all five runs came to a halt near 1.06. Back at a rate of 1, all five learned again.

**Have ten minutes?** Read [Section 6.1](#61-five-seeds-with-and-without-decay) for the measurement, and [Section 7.1](#71-reading-a-plateau) for the flat loss.

</details>

> **Before you start.**
>
> **Prerequisites:** [Post 22 - Gradient-descent optimiser](nn-022).
>
> **Safe to skip?** Yes, if you can write an optimiser whose rate follows $\alpha_0 / (1 + d \cdot t)$, with a counter that advances once per update, and can find out whether a flat loss comes from the rate or from the gradient.
>
> **After reading, you will be able to:**
>
> - Derive and explain the decay schedule alpha(t) = alpha_0 / (1 + d t) and choose a sensible decay rate d.
> - Extend Optimizer_SGD with pre_update_params, post_update_params and an iterations counter.
> - Diagnose whether a plateau is a learning-rate issue or a local-minimum issue.

---

## 1. The question: can one learning rate serve the whole run?

A stone carver wants to make an owl out of a block of limestone. On the first day, the heavy chisel takes off pieces as big as a fist. A week later a finer one shapes the wings, and at the very end comes sandpaper.

Keep the heavy chisel to the end, and it will take off the beak. Reach for the sandpaper on the second morning, and after a month of honest work you own a very smooth block. There is hardly any dust on the floor by then, either. Is the owl finished, or is the paper too fine?

Our network has the same trouble with its steps. In [post 22](nn-022), a learning rate of 1 got far and bounced: on seed 0, the loss rose on 4,628 of the 10,000 updates. A rate of 0.1 never bounced, and ran out of updates. We want long steps early and short ones late, and a constant rate has to choose.

So we ask: **can a rate that shrinks during the run do both jobs, and what does the shrinking cost?**

## 2. The decay formula

We make the rate a function of the number of updates already made. Such a function is called a **schedule**:

$$\alpha_t = \frac{\alpha_0}{1 + d \cdot t}$$

- $\alpha_0$ is the **initial learning rate** (`learning_rate`).
- $d$ is the **decay rate** (`decay`), a small number, zero or positive.
- $t$ is the **update counter** (`iterations`): 0 for the first update, 1 for the second, and so on.

The formula comes from one rule: at every update, the *reciprocal* of the rate grows by the same amount, $d/\alpha_0$. It starts at $1/\alpha_0$, so after $t$ updates it is

$$\frac{1}{\alpha_t} = \frac{1}{\alpha_0} + t \cdot \frac{d}{\alpha_0} = \frac{1 + d \cdot t}{\alpha_0}$$

Turn both sides over, and you have the schedule. For $d > 0$ it has three properties:

- **It falls at every update,** because the denominator grows with $t$.
- **You can read off when it reaches a fraction.** The rate is $\alpha_0/k$ when $1 + d \cdot t = k$, so at $t = (k - 1)/d$. It is halved at $1/d$, quartered at $3/d$, and down to an eighth at $7/d$. Each halving takes twice as long as the one before.
- **It tends to zero and never gets there.** No update is ever switched off.

### 2.1. What different values of $d$ look like

It is one curve at different speeds, because only the product $d \cdot t$ enters the formula. What $d = 10^{-3}$ does in 1,000 updates, $d = 10^{-2}$ does in 100.

<details>
<summary>Show the rates at chosen updates</summary>

[`decay_schedule.py`](codebox) prints them for $\alpha_0 = 1$:

```text
     t   d=0        d=0.0001   d=0.001    d=0.01     d=0.1
     0     1.0000     1.0000     1.0000     1.0000     1.0000
     1     1.0000     0.9999     0.9990     0.9901     0.9091
   100     1.0000     0.9901     0.9091     0.5000     0.0909
  1000     1.0000     0.9091     0.5000     0.0909     0.0099
  5000     1.0000     0.6667     0.1667     0.0196     0.0020
 10000     1.0000     0.5000     0.0909     0.0099     0.0010
```

</details>

### 2.2. Choosing $d$

Is 0.001 a good decay rate? It is easier to say what fraction $1/k$ of the rate should be left at the last update $T$. Solve $1 + d \cdot T = k$ for $d$:

$$d = \frac{k - 1}{T}$$

Our run has $T = 10{,}000$. To keep a tenth, we need $d = 9 \times 10^{-4}$, which we round to $10^{-3}$. To keep a half, $d = 10^{-4}$, and for a hundredth about $10^{-2}$. A tenth is a common starting point and no more than that, so [Section 6](#6-what-happens-when-it-runs) tries all three.

Tune the initial rate first, with `decay=0`, and $d$ afterwards. If you change both at once, you cannot tell which of them changed the result.

> **Watch out.** A decay rate belongs to a number of updates. The same $d$ in a longer run leaves less of the rate at the end.

## 3. Why $1/(1 + d \cdot t)$ and not something else

Our schedule is often called **inverse-time decay**. Three others are common:

- **Step decay** multiplies the rate by a fixed factor at fixed updates, for example by 0.5 at every 1,000th. You have to choose where the steps go.
- **Exponential decay** is $\alpha_t = \alpha_0 \gamma^t$, with $\gamma$ slightly below 1. All its halvings take equally long, $\ln 2 / \ln(1/\gamma)$ updates.
- **Cosine decay** follows half a cosine wave from $\alpha_0$ down to a small floor, over a number of updates fixed in advance (Loshchilov and Hutter, 2017).

Let three schedules start at 1 and agree on a half at update 1,000. By update 10,000, inverse time still has 9 percent of its rate, and the exponential and the step schedule have a thousandth.

<details>
<summary>Show the three schedules</summary>

```text
gamma = 0.999307
     t   inverse time   exponential   step
     0         1.0000        1.0000   1.0000
   500         0.6667        0.7071   1.0000
  1000         0.5000        0.5000   0.5000
  3000         0.2500        0.1250   0.1250
  7000         0.1250        0.0078   0.0078
 10000         0.0909        0.0010   0.0010
```

</details>

### How far can a run get?

Each update moves the parameters by the rate times the gradient. So the sum of all the rates of a run is the distance that it would cover if the gradient always had length 1 and always pointed the same way. We call it the **budget** of the run.

So decay has a price, known before anything is trained: $d = 10^{-3}$ leaves 24 percent of the constant rate's budget, and $d = 10^{-2}$ less than 5.

> **Predict first.** With $d = 10^{-3}$, the rate falls from 1 to a half in the first 1,000 updates, which add 693 to the budget. The next halving takes 2,000 updates. How much do these add?
>
> - **A.** About half as much
> - **B.** About the same again
> - **C.** About twice as much

<details>
<summary>Check your prediction</summary>

**B.** Half the rate for twice as long gives the same sum, 693 again. The next 4,000 updates, down to an eighth, add another 693. So under this schedule every *halving* is worth the same, however many updates it takes. To gain one more, the run has to get about twice as long.

</details>

<details>
<summary>Show the sums</summary>

```text
d=0       sum   10001.0   share of the constant rate 100.0%
d=0.0001  sum    6932.2   share of the constant rate  69.3%
d=0.001   sum    2398.4   share of the constant rate  24.0%
d=0.01    sum     462.0   share of the constant rate   4.6%
d=0.1     sum      69.6   share of the constant rate   0.7%
exponential, gamma above: sum    1441.8
```

</details>

The sum is also a reason for this form. For noisy gradients, the classical route to a proof of convergence goes through two conditions, usually named after Robbins and Monro (1951):

- $\sum_t \alpha_t = \infty$, so that the steps can still cover any distance;
- $\sum_t \alpha_t^2 < \infty$, so that the noise is averaged away.

Rates that fall like $1/t$ meet both. An exponential schedule fails the first, because its sum is finite. Bottou (2012) recommends a schedule of our form for training linear models with stochastic gradient descent.

> **Good to know.** This is no guarantee for us. The proofs come with assumptions that we have not checked for our network, and they do not promise the best minimum. And our gradient comes from all 300 samples, so it has no sampling noise. We shrink the rate against overshooting.

## 4. The updated optimiser class

Two methods are new. One computes the rate before the layers are updated, and the other counts the update after the last layer.

```python
class Optimizer_SGD:

    def __init__(self, learning_rate=1.0, decay=0.0):
        self.learning_rate         = learning_rate
        self.current_learning_rate = learning_rate
        self.decay                 = decay
        self.iterations            = 0

    def pre_update_params(self):
        if self.decay:
            self.current_learning_rate = self.learning_rate / \
                (1.0 + self.decay * self.iterations)

    def update_params(self, layer):
        layer.weights -= self.current_learning_rate * layer.dweights
        layer.biases  -= self.current_learning_rate * layer.dbiases

    def post_update_params(self):
        self.iterations += 1
```

![A card with the class Optimizer_SGD. Beside the constructor's attributes stand the symbols alpha_0 for learning_rate, alpha_t for current_learning_rate, d for decay and t for iterations. Tags mark pre_update_params and post_update_params as run once per step and update_params as run once per layer; in update_params the parameters layer.weights and layer.biases are orange and the gradients layer.dweights and layer.dbiases purple. On the left, arrows run from the constructor call, once before the loop, and from the four calls of every step, pre_update_params, update_params for dense1 and for dense2, and post_update_params, to their methods.](diagrams/03-optimizer-class.svg)

*The class, with the calls that the training loop makes to it.*

**It keeps two rates.** `learning_rate` is $\alpha_0$ and is never overwritten. `current_learning_rate` is $\alpha_t$, stored so that every layer of a step uses the same one.

**The default is no decay.** With `decay=0.0`, the test `if self.decay:` skips the division, and the loop of post 22 still works as before.

> **Watch out.** A printed rate is no evidence that the rate was used. If `update_params` still reads `self.learning_rate`, the log shows the rate falling as planned, and every step is taken at the full rate. If the loop forgets one of the two new calls, nothing decays at all. None of this raises an error.

**The first update uses $\alpha_0$ itself.** The counter starts at 0, and it is read before it is raised. The last of our 10,001 updates has index 10,000 and uses $1/11 = 0.0909$.

> **Find the mistake.** "Why a whole method for one line?" asks a colleague, deletes `post_update_params` and its call in the loop, and writes `self.iterations += 1` at the end of `update_params`. The network has two dense layers. The script runs, and the rate falls. What has gone wrong?

<details>
<summary>Show the mistake</summary>

**The counter now counts layers, not steps.** `update_params` runs twice per step, so after 10,001 steps the counter stands at 20,002, and the rate falls as if the decay were twice as strong. In [`what_can_go_wrong.py`](codebox), the last step uses 0.0476 instead of 0.0909, and the budget shrinks from 2,398.4 to 1,522.8. With ten layers, the decay would be ten times too strong.

</details>

## 5. The training loop with decay

Data, network and seed are those of post 22. The optimiser gets its `decay`, two calls are new, and the log prints the rate:

```python
optimizer = Optimizer_SGD(learning_rate=1.0, decay=1e-3)

for epoch in range(10001):
    # Forward, accuracy, backward: as in post 22.
    ...

    # Update with decay.
    optimizer.pre_update_params()
    optimizer.update_params(dense1)
    optimizer.update_params(dense2)
    optimizer.post_update_params()

    if epoch % 1000 == 0:
        print(f'epoch {epoch:5d}  loss {loss:.4f}  '
              f'acc {accuracy:.4f}  lr {optimizer.current_learning_rate:.4f}')
```

In [`train_with_decay.py`](codebox), every printed loss is lower than the one before. The first 1,000 epochs lower it by only 0.0355, although they have the highest rates. As in post 22, the network starts on nearly flat ground, where the gradients are tiny.

<details>
<summary>Show the log</summary>

`lr` is the rate that the update of this epoch used. The loss was measured just before that update.

```text
epoch     0  loss 1.0986  acc 0.3600  lr 1.0000
epoch  1000  loss 1.0631  acc 0.4433  lr 0.5000
epoch  2000  loss 0.9996  acc 0.4900  lr 0.3333
epoch  3000  loss 0.9771  acc 0.4867  lr 0.2500
epoch  4000  loss 0.9319  acc 0.5367  lr 0.2000
epoch  5000  loss 0.8935  acc 0.5633  lr 0.1667
epoch  6000  loss 0.8626  acc 0.5867  lr 0.1429
epoch  7000  loss 0.8357  acc 0.5933  lr 0.1250
epoch  8000  loss 0.8063  acc 0.5933  lr 0.1111
epoch  9000  loss 0.7820  acc 0.6333  lr 0.1000
epoch 10000  loss 0.7612  acc 0.6467  lr 0.0909
```

</details>

> **Watch out.** The counter belongs to the optimiser and not to the network. Hand the same object to a second network, and the schedule goes on where the first run stopped. Give each run a new optimiser, or set `optimizer.iterations = 0`.

## 6. What happens when it runs

### 6.1. Five seeds, with and without decay

On seed 0, decay looks like a clear gain. The loss ends at 0.7612, and at 0.8737 with the constant rate. Both get 64.7 percent right.

But that is one seed, and the last loss of a run that bounces is a matter of luck. So [`seed_spread.py`](codebox) trains both versions on seeds 0 to 4, and takes the mean loss over the last 1,000 epochs.

> **Predict first.** On how many of the five seeds does decay have the lower mean loss?
>
> - **A.** One
> - **B.** Three or four
> - **C.** All five

<details>
<summary>Check your prediction</summary>

**A.** Only on seed 0, the one that we had looked at first. On the other four, the constant rate was ahead.

</details>

**What decay delivered on every seed is calm.** On four of the five, the loss still goes up on many updates, but by far less. The largest rise is about a quarter of the constant rate's on seed 0, and under a hundredth of it on the others. The bands in the figure are narrow, so it hardly matters at which of these epochs you stop.

![For seeds 0 to 4, the loss in the last 1,000 of 10,001 epochs as a band from its lowest to its highest value, with a tick at the mean and a dot at epoch 10,000, once for the constant rate d = 0 in grey and once for d = 10 to the minus 3 in blue. The grey bands are 0.098 to 2.283 wide, from 0.835 to 0.933 on seed 0 up to 0.352 to 2.636 on seed 3; the blue ones are 0.021 to 0.035 wide and lie between 0.731 and 0.934. Columns give the largest one-step rise, 0.0553 to 1.1043 without decay and at most 0.0152 with it, the mean loss, lower with decay on seed 0 only, and the width of each band.](diagrams/01-last-epochs-per-seed.svg)

*Grey is the constant rate, and blue is decay. Compare first the width of the bands, and then the ticks, which mark the means.*

**What it did not deliver is a reliably better network.** The mean accuracy, too, was higher with decay on only two seeds, and lower on three.

So decay is a trade. We get a steady run, and pay with 76 percent of the budget. In these 10,001 epochs, by the mean loss, that was a bad bargain on four seeds of five.

<details>
<summary>Show the full table</summary>

`rises` counts the updates after which the loss was higher, and `largest` is the largest single rise. `|gradient|` is the length of the gradient over all 387 parameters at the end. The last two columns are means over the last 1,000 epochs.

```text
seed  setting     loss    acc     rises  largest  loss in the last 1,000 epochs   |gradient|  mean loss  mean acc
   0  constant    0.8737  0.6467   4628   0.0553  0.835 to 0.933                  0.6569      0.8703     0.6132
   0  decay 1e-3  0.7612  0.6467   3973   0.0152  0.761 to 0.782                  0.3898      0.7714     0.6570
   1  constant    0.5091  0.7467   4665   0.2879  0.483 to 1.231                  0.4293      0.5880     0.7203
   1  decay 1e-3  0.7335  0.6933    925   0.0002  0.733 to 0.763                  0.3323      0.7486     0.6819
   2  constant    0.9906  0.5367   4154   0.2551  0.793 to 1.326                  0.8130      0.8905     0.5619
   2  decay 1e-3  0.9107  0.5800      0   0.0000  0.911 to 0.934                  0.0254      0.9222     0.5714
   3  constant    0.3943  0.8700   4501   1.1043  0.352 to 2.636                  0.5946      0.4159     0.8454
   3  decay 1e-3  0.7310  0.6700   3252   0.0099  0.731 to 0.766                  0.6955      0.7500     0.6869
   4  constant    0.4843  0.7867   4765   0.3507  0.483 to 1.461                  0.0581      0.5842     0.7262
   4  decay 1e-3  0.7750  0.6367   4356   0.0017  0.775 to 0.797                  0.2408      0.7867     0.6255
```

</details>

### 6.2. A smaller and a larger decay

[`decay_too_small.py`](codebox) and [`decay_too_large.py`](codebox) train the same five seeds with two other decay rates.

**$d = 10^{-4}$ takes off the highest jumps and little else.** The loss still rises on more than four updates in ten, but by at most 0.0722. The final losses are spread about as widely as with a constant rate.

**$d = 10^{-2}$ gives the calmest curves of all, and the worst networks.** No step raises the loss by as much as a millionth. But the five runs end between 1.0457 and 1.0725, barely below the 1.0986 of the untrained network. On every seed, that is the highest final loss of the four settings. The block is very smooth, and there is no owl.

<details>
<summary>Show the ranges over the five seeds</summary>

```text
decay 1e-4  final loss 0.4610 to 1.0095   final accuracy 0.4633 to 0.8233   rises 4090 to 4719   largest rise 0.0425 to 0.0722
decay 1e-2  final loss 1.0457 to 1.0725   final accuracy 0.3967 to 0.4633   largest rise 0.000000 to 0.000000
```

</details>

## 7. What decay solves, and what it does not

**It works against overshooting.** With the right gradient over all samples, a small enough step lowers the loss ([post 20](nn-020), Section 5). So if the loss goes up, the step was too long, and a smaller rate shortens it.

**It is no way to get further.** It can save what overshooting wastes, as on seed 0. But from the same point, each decayed step is shorter than a constant one, and on four seeds of five that cost more than it saved. To get further in as many epochs, we need better aimed steps, the subject of [post 24](nn-024).

**It cannot move a network whose gradient is zero.** At a local minimum, the update is the rate times zero, whatever the rate is.

### 7.1. Reading a plateau

Let's go back to the five runs with $d = 10^{-2}$. In their last 1,000 epochs, the loss fell by less than 0.001. At the end, the gradient over all 387 parameters had a length of 0.0030 to 0.0094. In Section 6.1, seven of the ten runs ended with one about a hundred times as long. No dust on the floor: is the owl finished?

> **Predict first.** We take these five networks as they are, set the rate back to 1, and train for 3,000 more epochs. What does the loss do?
>
> - **A.** It stays near 1.06 on all five
> - **B.** It falls on one or two of them
> - **C.** It falls on all five

<details>
<summary>Check your prediction</summary>

**C.** It falls to between 0.7384 and 0.9548, and the accuracy rises by 10 to 18 points. The rate had been halved after 100 updates and was below a tenth after 1,000, before the network was off its flat starting ground. A gradient is short on any flat ground, and not only at a minimum.

![A dot chart with one row per seed 0 to 4 on a loss axis from 0.7 to 1.15, with a dotted line at ln 3 = 1.0986. A hollow circle marks the loss after 10,001 epochs with d = 10 to the minus 2, between 1.0457 and 1.0725, and a diamond the loss after 3,000 more epochs at a constant rate of 1, between 0.7384 and 0.9548. Columns give both losses and the accuracies, which rise from 39.7 to 46.3 percent to 53.3 to 63.7 percent.](diagrams/04-plateau-test.svg)

*The same five networks before (circle) and after (diamond) the rate was set back to 1.*

</details>

An update is the rate times the gradient, so a loss can stand still for two reasons. The length of the gradient alone does not tell you which. The test does:

| What you see | Cause | What helps |
|---|---|---|
| The loss jumps up and down | The rate is too large here | Decay, or a smaller rate |
| The loss creeps, and falls again when the rate is restored | The rate has run out | A smaller $d$ |
| The loss stays flat at every rate that does not make it jump | The gradient is near zero: a minimum, very flat ground, or a dead hidden layer (post 22) | No schedule |

> **Tip.** When a loss goes flat, look at `current_learning_rate` first. If it is below a hundredth of its start, suspect the rate, and go on with a new optimiser object.

<details>
<summary>Show the numbers of the five runs</summary>

```text
seed  loss    acc     last rate  |gradient|  fall in the last 1,000 epochs   loss after  acc after
   0  1.0725  0.3967  0.0099     0.0058      0.00031                         0.9548      0.5333
   1  1.0539  0.4400  0.0099     0.0042      0.00009                         0.8449      0.5467
   2  1.0636  0.4633  0.0099     0.0052      0.00019                         0.9019      0.5667
   3  1.0636  0.4200  0.0099     0.0030      0.00004                         0.7486      0.5967
   4  1.0457  0.4633  0.0099     0.0094      0.00081                         0.7384      0.6367
```

</details>

## 8. Why three methods instead of one

Two extra methods for a division and an increment look like a lot of ceremony. They pay off in the next four posts. [Momentum](nn-024), [AdaGrad](nn-025), [RMSProp](nn-026) and [Adam](nn-027) change what `update_params` does with the gradient. The other two methods and the four update lines of the loop stay as they are, so each of these optimisers gets the decay of this post for free.

## 9. Make it run: schedule, training, seeds

| Script | What it shows | Time |
|---|---|:---:|
| [`decay_schedule.py`](codebox) | the class, the schedules and the sums | 1 s |
| [`what_can_go_wrong.py`](codebox) | five mistakes, on layers whose gradients are all 1 | 1 s |
| [`train_with_decay.py`](codebox) | the run of Section 5 | 7 s |
| [`seed_spread.py`](codebox) | both settings on seeds 0 to 4 | 70 s |
| [`decay_too_small.py`](codebox), [`decay_too_large.py`](codebox) | the two other decay rates, and the plateau test | 40 to 50 s each |

The last four scripts need the `nnfs` package for the spiral data. The layers and the loss are those of posts [16](nn-016) and [19](nn-019).

## Case file: three kinds of red

The workshop below is invented. The numbers come from a small training run on thread colours that we made up.

A workshop repairs old carpets. Before a hole is closed, somebody has to know whether the red wool was dyed with madder, with cochineal, or in a factory. A small network is to tell from two readings of a colour meter. It learns from 150 threads whose dye is known.

A colleague tried it with 500 updates, at an initial rate of 1. The decay was 0.018, so that a tenth of the rate was left at the end. It looked promising, so a long run followed, with nothing changed but the number of updates:

| Run | Updates | Rate at the end | Loss | Threads right |
|---|:---:|:---:|:---:|:---:|
| Trial | 500 | 1/10 | 0.41 | 75% |
| Long run | 8,000 | 1/145 | 0.35 | 82% |

"Sixteen times the work," says the colleague, "and almost nothing to show for it. In the last 1,000 updates, the loss fell by 0.002. Two readings are not enough to tell the reds apart. We need the meter with a third one."

> **Case question 1.** How large is the budget of the long run, the sum of its rates, compared with that of the trial?
>
> - **A.** About sixteen times as large
> - **B.** About twice as large
> - **C.** About the same

<details>
<summary>Check your answer</summary>

**B.** Count the halvings, because each is worth the same. Down to 1/10, the rate is halved a little more than three times (1/2, 1/4, 1/8). Down to 1/145, it is a little more than seven times (1/128). So the budget has only a little more than doubled. Added up exactly, the sums are 128 and 277.

</details>

> **Case question 2.** The workshop has to decide about the meter. What do you do first?
>
> - **A.** Go on from the trained network at a rate of 1, for 1,000 updates
> - **B.** Go on with the same optimiser for another 8,000 updates
> - **C.** Order the meter

<details>
<summary>Check your answer</summary>

**A.** This is the test of Section 7.1. If the loss falls, the rate had run out, and the long run says little about the meter. If it only jumps about, repeat the test at a lower rate. If it stays flat, the colleague may have a point. Plan B sounds patient, but twice as many updates bring only one more halving, and add 38 to a budget of 277. Plan C takes a flat loss for a minimum.

</details>

<details>
<summary>Close the case</summary>

You run the test, and after 1,000 updates the loss is at 0.04. The two readings were enough to separate these 150 threads. For the next long run, you choose the decay from its own length: $9/8{,}000 \approx 0.0011$. It ends at a loss of 0.016. The meter stays in the catalogue for now.

</details>

## Common pitfalls

A last look at the traps, each of which you have now met:

1. Raising the counter in `update_params`, where it counts layers instead of steps.
2. Keeping the decay rate when the number of updates changes.
3. Judging decay by one seed, or by one last loss.
4. Taking a smooth curve for a good one, or a flat one for a minimum.

## Further reading

- Bottou, L., *["Stochastic Gradient Descent Tricks"](https://www.microsoft.com/en-us/research/publication/stochastic-gradient-tricks/)* (Neural Networks: Tricks of the Trade, 2012).
- Goodfellow, I., Bengio, Y., and Courville, A., *[Deep Learning](https://www.deeplearningbook.org/contents/optimization.html)*, chapter 8 (MIT Press, 2016).
- Kinsley, H. and Kukieła, D., *[Neural Networks from Scratch in Python](https://nnfs.io/)*, chapter 10 (2020).
- Loshchilov, I. and Hutter, F., *["SGDR: Stochastic Gradient Descent with Warm Restarts"](https://arxiv.org/abs/1608.03983)* (ICLR, 2017).
- Robbins, H. and Monro, S., *["A Stochastic Approximation Method"](https://doi.org/10.1214/aoms/1177729586)* (Annals of Mathematical Statistics, 1951).

## What to read next

- **[Post 24 - Momentum](nn-024):** a velocity that carries the direction of earlier steps, so that the steps are better aimed and not only smaller.
- **[Post 32 - Mini-batching](nn-032):** there, one epoch holds many updates. The counter counts updates, so the decay has to be chosen again.
