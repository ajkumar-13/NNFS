# 26 - RMSProp

> **TL;DR.** AdaGrad gives every parameter a learning rate of its own, but its cache never forgets, so no rate can ever rise again. RMSProp changes one statement: the sum becomes an average that forgets. We run both optimisers on ten seeds, and look at the price: nothing in the new rule makes a run settle down.

![Two charts of the cache against the step. Left, a gradient of constant size 0.5 on log-log axes: AdaGrad's sum climbs as 0.25 t to 25,000 at step 100,000, while RMSProp's average with rho 0.9 is within 1 percent of 0.25 from step 44 and stays there. Right, the gradient falls from 2 to 0.1 at step 1,000: AdaGrad stays above 4,000, RMSProp with rho 0.9 drops to the new level 0.01 within 101 steps, and with rho 0.999 it falls from 2.5292 to 0.01 over 10,130 steps.](diagrams/01-sum-against-average.svg)

*The same gradients go into both caches. The grey one adds up their squares, and the blue ones average them. The **decay factor** $\rho$ sets how slowly the average forgets.*

<details>
<summary>In a hurry? The whole post in one minute</summary>

Reading the full post? Leave this closed, because it gives away the answers.

- **The cache becomes a moving average.** In $G \leftarrow \rho G + (1 - \rho) g^2$, old squared gradients fade by the factor $\rho$ at every step.
- **So it is bounded, and it can fall.** It never exceeds the largest squared gradient that it has been fed. Its memory is about $1/(1 - \rho)$ steps long.
- **The learning rate becomes a distance.** While a gradient keeps its size, each step is about $\alpha$ long, for large and small gradients alike.
- **A sudden large gradient causes a leap.** The cache is still used to small ones.
- **On the spiral, RMSProp mostly ends higher.** It beats AdaGrad on seven of ten seeds. But on eight, its loss shoots above 1.5 somewhere in the last 1,000 epochs.
- **A longer memory did not calm it.** With $\rho = 0.999$, the late spikes were higher than with 0.9 on all five seeds.

**Have ten minutes?** Read [Section 4](#4-the-update-rule) for the length of the steps, and [Section 7](#7-results-on-the-spiral) for the runs.

</details>

> **Before you start.**
>
> **Prerequisites:** [Post 25 - AdaGrad](nn-025).
>
> **Safe to skip?** Yes, if you can write the cache update of RMSProp from memory, say why that cache is bounded where AdaGrad's sum is not, and say how far the first update moves a parameter when the cache starts at zero.
>
> **After reading, you will be able to:**
>
> - Explain why an exponential moving average of squared gradients gives a bounded cache and how the decay factor rho sets its memory horizon.
> - Implement Optimizer_RMSprop with per-layer caches and sensible defaults for the learning rate, rho and epsilon.
> - Place RMSProp between AdaGrad and Adam by naming what it keeps from the first and what the second adds to it.

---

## 1. The question: what one-line change bounds AdaGrad's cache?

A cat moves into a flat beside a railway line. A month later, a passing train is worth one small hop, no more than a dropped teaspoon was in its old, quiet home. The cat does not react to noise. It reacts to noise compared with what it is used to.

Then the line closes for repairs. Will the cat hear a teaspoon again? One kind of cat adds up every train that it has ever heard, and its hops get smaller from week to week. It will sleep through the teaspoon, and through the fishmonger at the door. The other kind forgets a little of the old noise every day, and after some quiet weeks a teaspoon is worth a hop again. It has one drawback: it never becomes a calm cat.

AdaGrad is the first cat. The noise is the size of a gradient, what the cat is used to is the root of the cache, and the hop is the step. The cache $G_t = \sum_{s \le t} g_s^2$ can only grow. A parameter that saw large gradients early on pays for them ever after.

We want the second cat: **which small change makes the cache forget, and what does the forgetting cost?**

## 2. The exponential moving average

An **exponential moving average** mixes the old average with the newest value, in fixed shares:

$$G_t = \rho \, G_{t-1} + (1 - \rho) \, g_t^2$$

The decay factor $\rho$, from 0 up to but not including 1, is the share of the old cache that survives a step. The cache starts at $G_0 = 0$. Three properties follow.

**The cache is bounded.** Suppose that no squared gradient exceeds some number $M$. If $G_{t-1} \le M$, then $G_t \le \rho M + (1 - \rho) M = M$. It starts at 0, so it never gets above the largest squared gradient that it has been fed. With a constant $\alpha$, the effective rate therefore never falls below $\alpha / (\sqrt{M} + \epsilon)$.

**The cache follows the gradient.** Let the squared gradient have the same value $c$ at every step. Subtract $c$ from both sides of the rule, and you get

$$G_t - c = \rho \, (G_{t-1} - c)$$

So the gap between the cache and $c$ shrinks by the factor $\rho$ at every step, whether the cache is too low or too high. From a start at zero, $G_t = c \, (1 - \rho^t)$.

**Old values fade.** Put the rule into itself again and again, and you get $G_t = (1 - \rho) \sum_{k=0}^{t-1} \rho^k g_{t-k}^2$. A squared gradient that is $k$ steps old counts $\rho^k$ times as much as the newest one.

![A chart of the weight a squared gradient k steps old carries, as a share of the newest one's, against the age on a logarithmic axis from 1 to 10,000 steps. AdaGrad is a flat line at 1. The three RMSProp curves, rho to the k, fall through a dotted line at 1/e: rho 0.9 at 0.3487 at age 10, rho 0.99 at 0.3660 at age 100, and rho 0.999 at 0.3677 at age 1,000.](diagrams/02-memory-horizon.svg)

*How much an old squared gradient still counts. AdaGrad, the flat line, never forgets.*

The memory is said to be about $1/(1 - \rho)$ steps long, its **horizon**: 10 steps for $\rho = 0.9$, 100 for 0.99 and 1,000 for 0.999. This is a rule of thumb, and nothing is cut off there. At that age, a value still counts a little over a third as much as the newest.

<details>
<summary>Show the script's output</summary>

[`ema_cache.py`](codebox) prints the powers of $\rho$. The last column is the share of the total weight that the newest $1/(1 - \rho)$ values carry.

```text
rho     1/(1-rho)  rho^10      rho^100     rho^1000    rho^(1/(1-rho))  weight of the newest 1/(1-rho)
0.9     10         0.3487      2.66e-05    1.75e-46    0.3487           0.6513
0.99    100        0.9044      3.66e-01    4.32e-05    0.3660           0.6340
0.999   1000       0.9900      9.05e-01    3.68e-01    0.3677           0.6323
1/e = 0.3679
```

</details>

## 3. AdaGrad against RMSProp, side by side

In the figure at the top, both rules get the same two streams of gradients.

**A steady gradient, on the left.** AdaGrad's cache grows without end, so its effective rate keeps falling, like $1/\sqrt{t}$. RMSProp's rate comes to rest.

**A gradient that shrinks, on the right.** It has the size 2 for 1,000 steps, and 0.1 from then on. With $\rho = 0.9$, the cache is down at its new level after 101 steps, and the factor $1/\sqrt{G}$ has risen from 0.5 to 10. With $\rho = 0.999$, the same takes 10,130 steps. AdaGrad's factor stays below 0.016, because the 4,000 from the loud days never leaves its cache.

> **Predict first.** Take $\rho = 0.8$. When the gradient shrinks from 2 to 0.1, the cache is within 1 percent of its new level, 0.01, after 48 steps. Now the trains come back: the gradient jumps from 0.1 to 2, and the new level is 4. After how many steps is the cache within 1 percent of it?
>
> - **A.** About 20
> - **B.** About 50
> - **C.** About 200

<details>
<summary>Check your prediction</summary>

**A.** In both directions, the gap starts at 3.99 and shrinks by the factor 0.8 per step. On the way down, it has to get below 1 percent of 0.01. On the way up, it only has to get below 1 percent of 4, which is 0.04, and that takes 21 steps. This cat gets used to noise faster than to quiet.

</details>

<details>
<summary>Show both streams in numbers</summary>

The steady gradient of size 0.5. RMSProp's cache follows $0.25 \, (1 - 0.9^t)$:

| Step $t$ | AdaGrad $G_t$ | AdaGrad $1/\sqrt{G_t}$ | RMSProp $G_t$ ($\rho = 0.9$) | RMSProp $1/\sqrt{G_t}$ |
|:---:|:---:|:---:|:---:|:---:|
| 1 | 0.250 | 2.0000 | 0.0250 | 6.3246 |
| 2 | 0.500 | 1.4142 | 0.0475 | 4.5883 |
| 10 | 2.500 | 0.6325 | 0.1628 | 2.4782 |
| 100 | 25.000 | 0.2000 | 0.2500 | 2.0000 |
| 1,000 | 250.000 | 0.0632 | 0.2500 | 2.0000 |
| 10,000 | 2,500.000 | 0.0200 | 0.2500 | 2.0000 |
| 100,000 | 25,000.000 | 0.0063 | 0.2500 | 2.0000 |

The gradient that shrinks after step 1,000:

```text
     t   AdaGrad G   RMSProp 0.9   RMSProp 0.999
  1000     4000.00        4.0000          2.5292
  1050     4000.50        0.0306          2.4063
  1100     4001.00        0.0101          2.2894
  2000     4010.00        0.0100          0.9363
 11000     4100.00        0.0100          0.0101
rho 0.9: within 1 percent of the new level 0.01 after 101 steps
rho 0.999: within 1 percent of the new level 0.01 after 10,130 steps
AdaGrad: 1/sqrt(G) is 0.0158 at t = 1,000 and 0.0154 at t = 21,000; RMSProp 0.9: 0.5000 and 10.0000
```

</details>

## 4. The update rule

The step is AdaGrad's. Only $G_t$ is now the moving average:

$$\theta_t = \theta_{t-1} - \frac{\alpha}{\sqrt{G_t} + \epsilon} \, g_t$$

How long is it? While the gradient keeps its size, the cache settles at $g^2$, and its root at $|g|$. The gradient cancels, and the step is about $\alpha$ long, **whatever the size of the gradient**. Train or teaspoon, each is worth one hop, once the cat is used to it.

So under RMSProp, the learning rate is roughly the distance that a parameter moves per update. AdaGrad's steps start like this and wear out, and these do not. If you want shorter steps at the end of a run, the learning rate itself has to come down, with the decay of [post 23](nn-023).

> **Predict first.** With $\rho = 0.999$, the cache of a parameter has settled at 0.01, for gradients of size 0.1. Its steps are $\alpha$ long. Then a gradient of size 2 arrives, twenty times as large. How long is this one step?
>
> - **A.** Still about $\alpha$
> - **B.** Between 2 and 5 times $\alpha$
> - **C.** More than 10 times $\alpha$

<details>
<summary>Check your prediction</summary>

**C.** The new square is 4, but it enters with a weight of only 0.001. The cache becomes $0.999 \cdot 0.01 + 0.001 \cdot 4 = 0.01399$, with a root of 0.118. The step is $\alpha \cdot 2 / 0.118 \approx 17 \alpha$. This is the first train after the repairs, and the cat goes up the curtains. With $\rho = 0.9$, the cache would have risen to 0.409 at once, and the step would be $3.1 \alpha$.

</details>

## 5. The optimiser class

Compared with `Optimizer_Adagrad`, there is one more argument, `rho`, a default learning rate of 0.02 in place of 1, and one changed statement, written once for the weights and once for the biases:

```python
class Optimizer_RMSprop:

    def __init__(self, learning_rate=0.02, decay=0.0,
                 epsilon=1e-7, rho=0.9):
        ...                                    # as in post 25
        self.rho                   = rho

    def update_params(self, layer):
        ...                                    # create the caches if they are missing, as in post 25

        # Moving average of squared gradients: the two statements that differ from AdaGrad.
        layer.weight_cache = self.rho * layer.weight_cache + \
                             (1 - self.rho) * layer.dweights ** 2
        layer.bias_cache   = self.rho * layer.bias_cache + \
                             (1 - self.rho) * layer.dbiases ** 2

        ...                                    # the step, as in post 25
```

The whole class is in [`rmsprop.py`](codebox). The default of 0.9 for $\rho$ goes back to the source of the method. That is no paper but a lecture, number 6.5 in Geoffrey Hinton's online course of 2012, cited as Tieleman and Hinton (2012).

> **Watch out.** Do not carry over the learning rate of 1 from AdaGrad or gradient descent. A weight that starts near 0.01 would then move by about 1 at each update. After 1,000 epochs on the spiral, five such runs had 40.3 to 58.3 percent right. With a rate of 0.02, each did better, with 63.7 to 74.7 percent.

> **Find the mistake.** A colleague finds the factor $1 - \rho$ superfluous and writes `cache = rho * cache + gradient ** 2`. "Old values still fade by $\rho$ at every step," they say. "So it forgets just as fast, and the optimiser is the same." What does the factor do?

<details>
<summary>Show the mistake</summary>

**It makes the sum an average.** The colleague is right about the forgetting. But without the factor, every cache is $1/(1 - \rho)$ times as large, and every step is shorter by the root of that. For $\rho = 0.999$, the root is 31.6, so a rate of 0.02 acts like 0.0006. The rate is no longer the distance of a step, and it changes its meaning whenever you change $\rho$.

</details>

> **Watch out.** Hand RMSProp a layer that AdaGrad has trained, and it finds AdaGrad's sum in the cache. In our test, with $\rho = 0.999$, that sum took about 14,000 updates to fade. For a fresh start, set both caches to zero.

<details>
<summary>Show the script's output for both mistakes</summary>

```text
seed   rate 1.0: loss at epoch 1   loss at 1,000   accuracy at 1,000   |   rate 0.02: the same three
   0    10.7153   0.9072   0.5833   |     2.8219   0.6373   0.7300
   1     9.6171   0.9001   0.5500   |     2.3801   0.6649   0.6533
   2    10.3693   1.2062   0.4033   |     3.4394   0.7620   0.6900
   3    10.3156   0.9747   0.5033   |     3.2581   0.7692   0.6367
   4     9.4022   0.9872   0.5600   |     1.9202   0.5399   0.7467
```

```text
no cache on the layer: first step 0.632436
cache 122.9 on the layer: first step 0.000180; cache within 1 percent of g^2 = 0.01 after 14,015 updates
```

</details>

## 6. The training loop

The loop is that of posts 23 to 25. We compare AdaGrad, as we ran it in post 25, with RMSProp:

```python
    documented_run("AdaGrad", Optimizer_Adagrad(learning_rate=1.0, decay=1e-4))
    documented_run("RMSProp", Optimizer_RMSprop(learning_rate=0.02, decay=1e-5, rho=0.999))
```

The decay lowers RMSProp's rate only from 0.02 to 0.018. We use $\rho = 0.999$ here, and Section 8 tries the default.

## 7. Results on the spiral

### 7.1. The documented run and its caches

Data, network and seed 0 are those of [post 22](nn-022), with 10,001 epochs:

| | AdaGrad | RMSProp |
|---|:---:|:---:|
| Loss at the end | 0.3847 | 0.2379 |
| Points right at the end | 84.0% | 90.0% |
| Mean step, epoch 100 | 0.0118 | 0.0105 |
| Mean step, epoch 10,000 | 0.00094 | 0.00608 |

The two learning rates are 50 times apart, and yet the steps are about equally long at epoch 100. AdaGrad divides by the root of a large sum, and RMSProp by that of a small average. Then they part: AdaGrad's steps shrink by a factor of 12.5, and RMSProp's by a factor of 1.7.

![Two charts of the documented runs on seed 0 over 10,001 epochs, AdaGrad in grey and RMSProp in blue. Top, the loss on a log axis: AdaGrad falls smoothly to 0.3847; RMSProp falls lower, to 0.2379, but spikes again and again, and its highest loss of the last 1,000 epochs is 1.6829 at epoch 9,130. Bottom, the mean distance moved per update on a log axis: AdaGrad's falls from 1.18 times 10 to the minus 2 at epoch 100 to 9.42 times 10 to the minus 4, RMSProp's from 1.05 times 10 to the minus 2 to 6.08 times 10 to the minus 3.](diagrams/03-documented-runs.svg)

*Every epoch of both runs. Compare the spikes in the loss with those in the length of the steps.*

**The caches do go down.** At the end, 259 of RMSProp's 387 caches are smaller than at epoch 1,000. Of these, 186 prove little: they belong to dead neurons ([post 17](nn-017)), whose gradient is zero, so their caches just fade. But 73 belong to the 201 parameters that still learn. Under AdaGrad, no cache is smaller.

**The spikes are the other side of it.** Around epoch 9,130, the loss climbs from 0.30 to 1.68 within 15 epochs. Nine epochs later, it is back at 0.24. Steps that stay long keep the network learning, and they can also overshoot.

> **Tip.** Do not judge an RMSProp run by its last epoch, which may sit on a spike. Take the mean over the last 1,000, for example.

<details>
<summary>Show the caches at seven epochs, and the spike</summary>

`scale` is the effective rate, and `|update|` the length of a step. Medians and means are over all 387 parameters.

```text
== AdaGrad: Optimizer_Adagrad, learning_rate 1.0, decay 0.0001
 epoch   loss     accuracy   rate      median cache   largest cache   median scale   mean |update|
     0   1.0986   0.3600     1.00000   8.740e-09      1.985e-06        10685.163     9.94e-01
     1   6.2613   0.3433     0.99990   2.946e-03      7.291e-01           18.423     9.42e-01
    10   1.1331   0.3600     0.99900   6.706e-02      8.155e+00            3.858     9.08e-03
   100   1.0114   0.4533     0.99010   8.206e-02      8.614e+00            3.456     1.18e-02
  1000   0.6704   0.6900     0.90909   1.242e-01      1.439e+01            2.580     5.63e-03
  5000   0.4585   0.8133     0.66667   1.589e-01      4.931e+01            1.673     2.92e-03
 10000   0.3847   0.8400     0.50000   1.725e-01      1.229e+02            1.204     9.42e-04
caches smaller at epoch 10,000 than at epoch 1,000: 0 of 387
dead hidden neurons at epoch 10,000: 34 of 64 (the same as at epoch 1,000); their 204 parameters: 204 zero gradients, 0 caches smaller
the other 183 parameters: 0 caches smaller; median scale 1.319 at epoch 1,000 and 0.409 at epoch 10,000

== RMSProp: Optimizer_RMSprop, learning_rate 0.02, decay 1e-05, rho 0.999
 epoch   loss     accuracy   rate      median cache   largest cache   median scale   mean |update|
     0   1.0986   0.3600     0.02000   8.740e-12      1.985e-09         6543.771     5.84e-01
     1   2.8219   0.3167     0.02000   1.664e-06      2.261e-04           15.504     5.69e-01
    10   1.2039   0.3300     0.02000   2.458e-05      2.816e-03            4.034     2.89e-02
   100   1.0134   0.4667     0.01998   2.422e-05      2.587e-03            4.060     1.05e-02
  1000   0.6373   0.7300     0.01980   2.722e-05      1.277e-02            3.796     1.12e-02
  5000   0.3125   0.8633     0.01905   1.857e-06      4.841e-02           13.977     6.80e-03
 10000   0.2379   0.9000     0.01818   1.040e-07      6.369e-02           56.371     6.08e-03
caches smaller at epoch 10,000 than at epoch 1,000: 259 of 387
dead hidden neurons at epoch 10,000: 31 of 64 (the same as at epoch 1,000); their 186 parameters: 186 zero gradients, 186 caches smaller
the other 201 parameters: 73 caches smaller; median scale 1.266 at epoch 1,000 and 0.920 at epoch 10,000
```

The highest late loss, as epoch, loss and accuracy. In the last 1,000 epochs, the loss was above twice its median on 19.

```text
around the highest late loss, epoch 9130:
  9115   0.3033   0.8667
  9121   0.6545   0.7467
  9127   0.8526   0.7267
  9130   1.6829   0.6133
  9133   1.1322   0.6500
  9136   0.2873   0.8700
  9139   0.2423   0.8900
```

</details>

### 7.2. Ten seeds

One seed is one draw, so we repeat both runs on seeds 0 to 9.

![Three dot plots, one row per seed from 0 to 9, AdaGrad as a grey circle and RMSProp as a blue diamond. Final accuracy: RMSProp ahead on seven seeds, behind on seeds 3, 5 and 7, from 77.00 to 95.00 percent against 75.67 to 92.67. Lowest accuracy of the last 1,000 epochs: AdaGrad stays within 1.34 points of its final accuracy, RMSProp falls below a dotted line at 70 percent on eight seeds, to 45.67 at the lowest. Highest loss of the last 1,000 epochs: AdaGrad at most 0.5384, RMSProp above a dotted line at 1.5 on eight seeds, up to 4.7996.](diagrams/04-ten-seeds.svg)

*Where the runs end, on the left, and what happened in their last 1,000 epochs.*

**RMSProp is ahead on seven of the ten seeds, and behind on seeds 3, 5 and 7.** The means over the last 1,000 epochs give the same seven and the same three.

**Its last epoch is a noisy reading.** On eight of the ten seeds, the late loss passes 1.5 at least once, although those runs end between 0.13 and 0.36. On eight seeds, not the same eight, the accuracy falls below 70 percent. AdaGrad's late accuracy never drops by more than four of the 300 points below its final one.

<details>
<summary>Show the table for all twenty runs</summary>

The settings are `Optimizer_Adagrad(learning_rate=1.0, decay=1e-4)` and `Optimizer_RMSprop(learning_rate=0.02, decay=1e-5, rho=0.999)`. Accuracies are in percent, and "late" means the last 1,000 epochs.

| Seed | AdaGrad final loss | AdaGrad final accuracy | AdaGrad lowest late accuracy | AdaGrad highest late loss | RMSProp final loss | RMSProp final accuracy | RMSProp lowest late accuracy | RMSProp highest late loss |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| 0 | 0.3847 | 84.00 | 83.67 | 0.3933 | 0.2379 | 90.00 | 59.33 | 1.6829 |
| 1 | 0.5319 | 75.67 | 75.33 | 0.5384 | 0.2663 | 89.00 | 61.67 | 1.8076 |
| 2 | 0.3792 | 81.67 | 80.33 | 0.3820 | 0.3148 | 87.33 | 66.67 | 1.5053 |
| 3 | 0.2191 | 92.67 | 92.33 | 0.2283 | 0.2226 | 91.67 | 52.00 | 3.6640 |
| 4 | 0.4048 | 79.67 | 78.67 | 0.4137 | 0.1252 | 95.00 | 70.00 | 1.6136 |
| 5 | 0.3265 | 84.67 | 83.67 | 0.3329 | 0.4882 | 77.33 | 66.33 | 0.7458 |
| 6 | 0.3408 | 84.67 | 84.33 | 0.3506 | 0.2488 | 89.00 | 45.67 | 4.7996 |
| 7 | 0.2987 | 89.67 | 89.00 | 0.3104 | 0.5061 | 77.00 | 75.67 | 0.5483 |
| 8 | 0.3778 | 83.67 | 83.67 | 0.3849 | 0.3252 | 85.67 | 57.33 | 1.5976 |
| 9 | 0.3508 | 82.00 | 81.67 | 0.3571 | 0.3555 | 85.33 | 48.00 | 2.9183 |

</details>

## 8. Choosing $\rho$

A small $\rho$ gives a cache that reacts within a few steps, and a large one a cache that is smooth and slow. At $\rho = 0$, the cache is just the current squared gradient. The step becomes $\alpha \, g / (|g| + \epsilon)$, so every step has practically the length $\alpha$, unless the gradient is close to zero.

> **Watch out.** At the other end, $\rho = 1$ gives every new gradient a weight of zero. The cache stays at its starting value of 0, each gradient is divided by $\epsilon$ alone, and our network is thrown to a loss of 10.75. Ten epochs into the run, it was still there.

Libraries use 0.9 or 0.99 as their default. We ran 0.999. Was that a good idea? [`seeds_rho.py`](codebox) repeats seeds 0 to 4 with 0.9.

> **Predict first.** For each of the five seeds, compare the highest loss of the last 1,000 epochs under both settings. Which one has the higher spike?
>
> - **A.** $\rho = 0.9$, on most seeds
> - **B.** $\rho = 0.999$, on all five seeds
> - **C.** Neither: it changes from seed to seed

<details>
<summary>Check your prediction</summary>

**B.** With 0.999, the highest late loss is between 1.51 and 3.66, and with 0.9 between 0.39 and 0.72. A longer average is smoother, so A sounds sensible. But it is the *cache* that is smooth, and not the run. We have not measured the cause, but Section 4 suggests one: a slow cache takes long to notice that a gradient has grown, and until then the steps are too long.

</details>

And the accuracy? With 0.999, it is higher at the end on all five seeds, by 2 to 16 points. By the mean over the last 1,000 epochs, the steadier reading, 0.999 is ahead on four, and behind on seed 0 with 89.2 against 91.3 percent.

<details>
<summary>Show both settings for each seed</summary>

| Seed | $\rho = 0.9$ final accuracy | $\rho = 0.9$ highest late loss | $\rho = 0.999$ final accuracy | $\rho = 0.999$ highest late loss |
|:---:|:---:|:---:|:---:|:---:|
| 0 | 84.00 | 0.4172 | 90.00 | 1.6829 |
| 1 | 87.00 | 0.3947 | 89.00 | 1.8076 |
| 2 | 71.33 | 0.7240 | 87.33 | 1.5053 |
| 3 | 80.00 | 0.7170 | 91.67 | 3.6640 |
| 4 | 88.67 | 0.3980 | 95.00 | 1.6136 |

</details>

## 9. RMSProp as the bridge to Adam

RMSProp still lacks two things.

**It has no memory of direction.** A square has lost its sign, and the step uses the newest gradient alone. The velocity of [post 24](nn-024) would remember directions.

**It does nothing about its empty start.** Think of a kitten that has never heard a sound. After the first update, the cache holds only $(1 - \rho) \, g^2$. So the first step of a parameter is not $\alpha$ long but $\alpha / \sqrt{1 - \rho}$, whatever its gradient (as long as $\epsilon$ is small beside it). The factor is 3.16 for $\rho = 0.9$, 10 for 0.99 and 31.6 for 0.999.

In our run, that makes 0.632, for weights that start near 0.01. The mean first step was 0.584, and the loss jumped from 1.0986 to 2.8219.

[Adam](nn-027) supplies both pieces. It keeps a moving average of the gradient beside the one of its square. And it divides each average by the total weight that it has collected so far, its **bias correction**. For our cache, that is $1 - \rho^t$, which is $1 - \rho$ at the first step, so the factor above cancels.

## 10. Make it run: eight scripts

| Script | What it shows | Time |
|---|---|:---:|
| [`ema_cache.py`](codebox) | the streams of Sections 2 and 3, and the first step | 1 s |
| [`rmsprop.py`](codebox) | the classes, and both runs on seed 0 | 15 s |
| [`what_can_go_wrong.py`](codebox) | a rate of 1, $\rho = 1$, $\epsilon = 0$, and AdaGrad's old cache | 10 s |
| [`seeds_adagrad.py`](codebox), [`seeds_adagrad_more.py`](codebox) | AdaGrad on ten seeds | 35 s each |
| [`seeds_rmsprop.py`](codebox), [`seeds_rmsprop_more.py`](codebox) | RMSProp on ten seeds | 35 s each |
| [`seeds_rho.py`](codebox) | $\rho = 0.9$ on five seeds | 35 s |

All but the first need the `nnfs` package for the spiral data.

## Case file: two bad mornings

The workshop is invented. The numbers come from small training runs on made-up lamp readings.

A town repairs its own street lamps. From two readings, a small network is to tell what is broken: the LED, the power supply or the light sensor. In a trial of 60 nights, it is trained anew every night on the same 240 lamps, from new random weights. RMSProp makes 1,500 updates, with a learning rate of 0.2, no decay, and $\rho = 0.99$. In the morning, the network of the last update goes on the workbench.

On 57 mornings, it gets at least 226 of the 240 lamps right. Here are two of the other three, with a normal night between them:

| Night | Right at the last update | Last 500 updates: mean | lowest | highest |
|:---:|:---:|:---:|:---:|:---:|
| 2 | 219 | 219 | 171 | 224 |
| 3 | 238 | 237 | 182 | 238 |
| 38 | 220 | 235 | 192 | 237 |

> **Case question 1.** On which of the two bad nights did the workshop most likely just stop at a bad moment?
>
> - **A.** Only on night 2
> - **B.** Only on night 38
> - **C.** On both

<details>
<summary>Check your answer</summary>

**B.** On night 38, the mean is 235 and the last value 220, so most of the 500 networks before it were better. It was saved during a dip. Twenty updates earlier it had 236 right, and twenty updates later it would have had 237. On night 2, the last value is as good as the mean, and even the best of the 500 had only 224. No moment in that stretch was a good one.

</details>

> **Case question 2.** Which change do you try first?
>
> - **A.** Add a decay, so that a twentieth of the learning rate is left at the last update
> - **B.** Raise $\rho$ to 0.999, so that the average takes in more gradients
> - **C.** Make 200 more updates, so that the network gets out of the dip

<details>
<summary>Check your answer</summary>

**A.** Nothing in this recipe makes the steps shorter towards the end. The decay does. Proposal B sounds calmer, but in Section 8 the longer memory had the higher spikes, and it does nothing to shorten the steps. Proposal C helps night 38. But night 2 is not in a dip, and on another night the next dip may come just as the longer run ends.

</details>

<details>
<summary>Close the case</summary>

We tried A and B on the same 60 starts. With the decay, the worst morning has 234 lamps right. With $\rho = 0.999$, five mornings fall below 200, which never happened before. And those five were not saved in a dip: like night 2, they had been stuck for the last 500 updates. The decay also rescued night 2, with 238 right from the same start. So that start was not to blame, although we have not found out what went wrong on the way. You write the decay into the recipe, and from now on the log also shows the mean of the last 500 updates.

</details>

## Common pitfalls

A last look at the traps, each of which you have now met:

1. Judging a run by its last epoch, which may sit on a spike.
2. Carrying a learning rate over from gradient descent or AdaGrad. Here it is the length of a step.
3. Leaving out the factor $1 - \rho$, so that the rate changes its meaning with $\rho$.
4. Expecting a longer memory to give a calmer run.
5. Handing over a trained layer with the old caches still on it.

## Further reading

- Goodfellow, I., Bengio, Y., and Courville, A., *[Deep Learning](https://www.deeplearningbook.org/contents/optimization.html)*, chapter 8, the section on RMSProp (MIT Press, 2016).
- Kinsley, H. and Kukieła, D., *[Neural Networks from Scratch in Python](https://nnfs.io/)*, chapter 10 (2020).
- Ruder, S., *["An Overview of Gradient Descent Optimization Algorithms"](https://arxiv.org/abs/1609.04747)* (arXiv:1609.04747, 2016), the section on RMSprop.
- Tieleman, T. and Hinton, G., *["Lecture 6.5: RMSProp"](https://www.cs.toronto.edu/~tijmen/csc321/slides/lecture_slides_lec6.pdf)* (Coursera: Neural Networks for Machine Learning, 2012).

## What to read next

- **[Post 27 - Adam](nn-027):** the average of the gradient joins the average of its square, and a correction tames the first step.
- **[Post 24 - Momentum](nn-024):** the memory of direction that RMSProp lacks, and the other half of Adam.
