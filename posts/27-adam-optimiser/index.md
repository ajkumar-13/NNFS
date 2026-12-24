# 27 - Adam

> **TL;DR.** Adam joins two memories: the direction of the last gradients, as in momentum, and their usual size, as in RMSProp. Both start at zero, so at first both are far too small, and Adam corrects them with two divisions. In this post we build it, take the correction out to see what it does, and run all six optimisers of Part VI. On the first seed, Adam looks like the clear winner, so we try some more.

![A flow diagram of the Adam update for one parameter. The gradient g t forks into two lanes. Top, the first moment with beta 1 = 0.9, m t = beta 1 m t minus 1 plus (1 minus beta 1) g t, then its correction, m hat t = m t over (1 minus beta 1 to the t). Bottom, the second moment with beta 2 = 0.999, v t = beta 2 v t minus 1 plus (1 minus beta 2) g t squared, then its correction v hat t = v t over (1 minus beta 2 to the t). Both feed the update theta t = theta t minus 1 minus alpha times m hat t over (root of v hat t plus epsilon). Under each line, the first update of a constant gradient 0.5: m 1 = 0.05 and v 1 = 0.00025, corrected to 0.5 and 0.25, a step of one learning rate.](diagrams/01-adam-update.svg)

*One gradient feeds two moving averages, called **moments**. The blue boxes are new in this post.*

<details>
<summary>In a hurry? The whole post in one minute</summary>

Reading the full post? Leave this closed, because it gives away the answers.

- **Adam averages the gradient and its square.** The first average gives the direction of the step, and the root of the second one its scale.
- **Both averages start at zero.** After $t$ updates, they have collected only $1 - \beta^t$ of their weight, so Adam divides by exactly that.
- **The correction is a brake.** Without it, the first step is 3.2 times as long as the learning rate, and the twelfth 6.6 times.
- **Taking the brake off helped at one rate and ruined training at another.** At 0.02, all five seeds ended higher. At 0.1, all five ended far lower.
- **Adam won on seed 0, and on no other seed of five.** Over ten seeds, Adam and RMSProp are level.
- **Its strength is that the learning rate means something.** It is about the length of a step, whatever the size of the gradient, so rates of 0.001, 0.02 and 0.1 all trained our network.

**Have ten minutes?** Read [Section 3](#3-bias-correction) for the correction, and [Section 7](#7-six-optimisers-five-seeds) for the comparison.

</details>

> **Before you start.**
>
> **Prerequisites:** [Post 24 - Momentum](nn-024), [Post 26 - RMSProp](nn-026).
>
> **Safe to skip?** Yes, if you can write the five lines of the Adam update from memory, say why $t$ starts at 1, and give the size of the first step.
>
> **After reading, you will be able to:**
>
> - Decompose the Adam update into its first-moment average, its second-moment average and its bias correction, and say what each contributes.
> - Implement Optimizer_Adam with two buffers per parameter array and reproduce the documented spiral run.
> - Reason about when Adam is the wrong default, from the measured seed spread and the published cases.

---

## 1. The question: can momentum and the RMSProp cache be used together?

Two friends open a tea stall at a railway station, and adjust their blend a little every evening. One notes what the guests said, with plus for too strong and minus for too weak. Each entry is nine tenths of the last one plus a tenth of today's verdict. The other notes how far off the blend usually is, and mixes more slowly: 999 parts of the old entry, one part of today. The first number divided by the second decides how much to change.

On the first evening, both notebooks are empty, and they count that as zero. So most of each entry comes from days on which there was no stall. Both numbers are far too small, and one is divided by the other. Will the friends change too little, or too much?

Momentum ([post 24](nn-024)) is the first friend: it changes what stands on top of the update, and replaces the newest gradient by a mix of recent ones. RMSProp ([post 26](nn-026)) is the second: it changes what stands below, the root of a moving average of the squares.

**What do we get if we keep both, and what else does the combination need?** The answer is Adam, by Kingma and Ba (posted in 2014, published in 2015). The name stands for *adaptive moment estimation*. The first moment is the mean of the gradient, and the second that of its square.

## 2. The Adam update rule

Take one parameter $\theta$ with the gradient $g_t$ at update $t$, counted from 1. Both moments start at zero, $m_0 = v_0 = 0$:

$$\begin{aligned}
m_t &= \beta_1 \, m_{t-1} + (1 - \beta_1) \, g_t \quad &\text{(first moment)}\\
v_t &= \beta_2 \, v_{t-1} + (1 - \beta_2) \, g_t^2 \quad &\text{(second moment)}\\
\hat{m}_t &= \frac{m_t}{1 - \beta_1^{\,t}} \quad &\text{(bias-corrected first moment)}\\
\hat{v}_t &= \frac{v_t}{1 - \beta_2^{\,t}} \quad &\text{(bias-corrected second moment)}\\
\theta_t &= \theta_{t-1} - \alpha \cdot \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon} \quad &\text{(parameter update)}
\end{aligned}$$

The second line is the cache of post 26, with $\rho$ now called $\beta_2$. (So the second friend, to be exact, notes squares, and takes the root before dividing.) The last one is the RMSProp step, with $\hat{m}_t$ in place of the raw gradient. The first line differs from the velocity of post 24, $v \leftarrow \beta v - \alpha g$, in two ways. The factor $1 - \beta_1$ makes $m$ an average and not a growing sum. And the learning rate enters only in the last line.

> **Watch out.** The letter $v$ has changed its job. In post 24, it was the velocity. Here it is the average of the *squared* gradient.

## 3. Bias correction

### 3.1. What the zero start does to the averages

After the first update, $m$ holds a tenth of the gradient, and $v$ a thousandth of its square. As estimates of a mean, both are far too small. For a constant gradient $g$, put the first line into itself again and again, and add up the geometric series:

$$m_t = (1 - \beta_1) \sum_{k=0}^{t-1} \beta_1^k \, g = (1 - \beta_1^t) \, g$$

So $m_t$ has collected the share $1 - \beta_1^t$ of its full weight. Divide by the share, and you get $g$ back. The same holds for $v_t$, with $\beta_2$ and $g^2$.

If the gradient varies around a mean that stays the same, the expected value of $\hat{m}_t$ is that mean. If the mean itself drifts, the correction is approximate.

The two corrections fade at different speeds. The one for $m$ is a factor of 10 at the first update and 1.005 at the fiftieth. The one for $v$ starts at 1,000, it is still 10.5 at step 100 and 1.58 at step 1,000. Both switch themselves off, because $\beta^t$ goes to zero.

### 3.2. What the correction does to the step

At the first update, the corrected moments are $\hat{m}_1 = g_1$ and $\hat{v}_1 = g_1^2$. The step is $\alpha \, g_1 / (|g_1| + \epsilon)$: one learning rate, against the sign of the gradient. Whether a gradient has the size $10^4$ or $10^{-4}$, its weight moves by about 0.001, the default rate. Only gradients about as tiny as $\epsilon$, or smaller, move it clearly less.

> **Predict first.** Now we delete the two correction lines, and keep $\beta_1 = 0.9$ and $\beta_2 = 0.999$. How long is the first step?
>
> - **A.** About 32 learning rates, like the first step of RMSProp with $\rho = 0.999$
> - **B.** About a tenth of a learning rate, because $m_1$ is only a tenth of the gradient
> - **C.** About 3 learning rates, because both moments are too small and the root is hit harder

<details>
<summary>Check your prediction</summary>

**C.** At $t = 1$ the factor is $0.1 / \sqrt{0.001} = 3.162$. The numerator is 10 times too small, and the denominator $\sqrt{1000} \approx 32$ times. Answer A looks only at the denominator, and B only at the numerator. The friends at the tea stall change too much.

</details>

And later? For any gradients, and with $\epsilon$ left aside, the uncorrected step is the corrected one times a factor that depends on $t$ alone:

$$\frac{m_t}{\sqrt{v_t}} = \frac{1 - \beta_1^t}{\sqrt{1 - \beta_2^t}} \cdot \frac{\hat{m}_t}{\sqrt{\hat{v}_t}}$$

The right half of the figure draws this factor. It climbs to 6.569 at the twelfth update, because $m$ fills up long before $v$ does. Then it falls slowly, and stays above 1.1 until $t = 1750$.

![Two charts against the update t on a log axis from 1 to 10,000, for beta 1 = 0.9 and beta 2 = 0.999. Left, the correction factor 1 over (1 minus beta to the t) on a log scale: for m it falls from 10 to 1.535 at t = 10 and 1.000 at t = 100; for v from 1,000 to 100.451 at t = 10, 10.503 at t = 100, 1.582 at t = 1,000 and 1.007 at t = 5,000. Right, the step for a constant gradient in learning rates: 1 at every t with the correction; without it 3.162 at t = 1, 6.528 at t = 10, 3.241 at t = 100 and 1.258 at t = 1,000, largest at 6.569 at t = 12 and above 1.1 until t = 1,750.](diagrams/02-bias-correction.svg)

*Left, the two correction factors. Right, the length of the step under a constant gradient, with the correction in blue and without it in black.*

So with the default decay rates, the correction is a brake on the early updates. Thanks to it, the first step is one learning rate long whatever the two decay rates are. Without it, $\beta_2 = 0.9999$ would make it 10 times as long.

Does it matter in training? We ran the spiral of [Section 6](#6-what-happens-when-it-runs) with and without the two lines, at a learning rate of 0.02. Without them, the final accuracy is higher on every one of five seeds. The means are 96.1 and 89.0 percent.

<details>
<summary>Show both versions for each seed</summary>

Final training accuracy in percent:

| Seed | 0 | 1 | 2 | 3 | 4 | mean |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| Adam (`seeds_adam.py`) | 96.3 | 82.3 | 81.3 | 88.7 | 96.3 | 89.0 |
| Adam, uncorrected | 96.7 | 97.0 | 96.3 | 93.3 | 97.3 | 96.1 |

</details>

> **Find the mistake.** "Five seeds out of five," says a colleague. "The correction does harm. Let's delete it from the class." What else could explain the result, and which run would you ask for?

<details>
<summary>Show the mistake</summary>

**The runs differ in the length of the early steps.** Without the correction, they are up to 6.6 times as long. Perhaps 0.02 is just low for this problem. So ask for a run at a higher rate.

At 0.1, the corrected Adam reaches 89.3 to 98.7 percent. The uncorrected one collapses: it ends between 41.7 and 52.0 percent, behind on all five seeds. Kingma and Ba report something similar: without the correction, their variational autoencoder was unstable in the first epochs when $\beta_2$ was close to 1.

</details>

### 3.3. What the defaults mean

The class starts with $\alpha = 0.001$, $\beta_1 = 0.9$, $\beta_2 = 0.999$ and $\epsilon = 10^{-7}$. By the rule of thumb of post 26, the direction then follows about the last 10 gradients, and the scale about the last 1,000. The long memory is meant for sparse gradients, say Kingma and Ba. If most gradients of a parameter are zero, a good estimate of their usual size has to look back over many updates.

> **Good to know.** The paper suggests the same values, except for an $\epsilon$ of $10^{-8}$. We keep the $10^{-7}$ of our other optimisers.

## 4. The optimiser class

The methods `pre_update_params` and `post_update_params` are those of [post 23](nn-023). What is new is in `update_params`:

```python
class Optimizer_Adam:

    def __init__(self, learning_rate=0.001, decay=0.0,
                 epsilon=1e-7, beta_1=0.9, beta_2=0.999):
        ...                                    # stores them, as in post 26

    def update_params(self, layer):
        if not hasattr(layer, 'weight_cache'):
            layer.weight_momentums = np.zeros_like(layer.weights)
            layer.weight_cache     = np.zeros_like(layer.weights)
            layer.bias_momentums   = np.zeros_like(layer.biases)
            layer.bias_cache       = np.zeros_like(layer.biases)

        # The same five steps follow for the biases.
        # 1) First moment: moving average of the gradient.
        layer.weight_momentums = self.beta_1 * layer.weight_momentums + \
                                 (1 - self.beta_1) * layer.dweights

        # 2) Its bias correction. The counter is raised after this call, hence the + 1.
        t = self.iterations + 1
        weight_m_hat = layer.weight_momentums / (1 - self.beta_1 ** t)

        # 3) Second moment: moving average of the squared gradient.
        layer.weight_cache = self.beta_2 * layer.weight_cache + \
                             (1 - self.beta_2) * layer.dweights ** 2

        # 4) Its bias correction.
        weight_v_hat = layer.weight_cache / (1 - self.beta_2 ** t)

        # 5) Parameter update.
        layer.weights -= self.current_learning_rate * weight_m_hat / \
                         (np.sqrt(weight_v_hat) + self.epsilon)
```

The whole class is in [`adam.py`](codebox). Every parameter now has two buffers, which makes 774 extra numbers for the 387 parameters of our network.

> **Watch out.** Forget the `+ 1`, and the first update divides by $1 - \beta^0 = 0$. NumPy warns and carries on. After one call, all 128 weights of the first layer are `nan`.

If you forget to call `post_update_params`, $t$ stays at 1, and the moments are divided by 0.1 and 0.001 for ever. Under a constant gradient, the steps first get too long, and in the end settle at $10 / \sqrt{1000} = 0.316$ of the learning rate. The decay never acts, and no error appears.

> **Find the mistake.** "The corrected value is the better estimate, so it belongs in the buffer," says a colleague, and writes `weight_m_hat` back into `layer.weight_momentums`, and `weight_v_hat` into `layer.weight_cache`. The first update comes out as before. What about the second?

<details>
<summary>Show the mistake</summary>

**The averages are corrected twice.** After the first update, the buffers hold the full $g$ and $g^2$. If the same gradient comes again, nothing is missing, and the class still divides by 0.19 and 0.002. The first moment becomes 5.3 times too large, and the second 500 times. The step shrinks to 0.24 learning rates, the third one to 0.04, and soon the network stands still.

</details>

> **Watch out.** A layer trained by AdaGrad or RMSProp already has a `weight_cache`, so Adam creates no buffers and stops with an `AttributeError`. Use new layers, or delete the old cache.

## 5. The training loop

Only one line differs from posts 23 to 26:

```python
    optimizer = Optimizer_Adam(learning_rate=0.02, decay=1e-5)
```

This rate is twenty times the default of the class.

> **Watch out.** Do not hand Adam the learning rate of 1 that served gradient descent. On our five seeds, the loss is above 4 after one update. After 1,000, the accuracy is between 33 and 52 percent, where guessing gives 33.

## 6. What happens when it runs

Data, network and seed 0 are those of [post 22](nn-022), with 10,001 epochs, and we measure on the 300 training points. The loss falls from $\ln 3 = 1.0986$ to 0.0806, and 289 of the 300 points are right, which is 96.3 percent.

<details>
<summary>Show the log</summary>

```text
epoch     0  loss 1.0986  acc 0.3600
epoch   100  loss 0.7692  acc 0.6733
epoch  1000  loss 0.2382  acc 0.9133
epoch  2000  loss 0.1621  acc 0.9333
epoch  5000  loss 0.1097  acc 0.9467
epoch 10000  loss 0.0806  acc 0.9633

final loss 0.0806   final accuracy 0.9633 (289 of 300)
peak accuracy 0.9767 first reached at epoch 9309
first epoch with accuracy of 0.9 or more: 722
```

</details>

## 7. Six optimisers, five seeds

Now all six optimisers of Part VI run from the same start, each with the settings of its own post. On seed 0, there is no contest. Adam has the lowest loss at epochs 100, 1,000 and 10,000, and the highest accuracy at the end.

<details>
<summary>Show all six runs on seed 0</summary>

```text
optimiser                seed  loss@100  loss@1000  final loss  accuracy  peak acc  epoch of 90%
SGD (post 22)               0    1.0869     1.0623      0.8737    0.6467    0.6700         never
SGD, decay (post 23)        0    1.0882     1.0631      0.7612    0.6467    0.6900         never
SGD, momentum (post 24)     0    1.0535     0.4472      0.1209    0.9567    0.9567         1,526
AdaGrad (post 25)           0    1.0114     0.6704      0.3847    0.8400    0.8500         never
RMSProp (post 26)           0    1.0134     0.6373      0.2379    0.9000    0.9100         6,503
Adam (post 27)              0    0.7692     0.2382      0.0806    0.9633    0.9767           722
```

</details>

One seed is one draw of the points and of the first weights. Here are seeds 0 to 4:

![A chart of the final training accuracy on the spiral after 10,001 epochs for the six optimisers of Part VI, one row each, a band from the lowest to the highest of seeds 0 to 4 with a tick per seed and a dot for seed 0, on an axis from 50 to 100 percent. Gradient descent, post 22: seed 0 64.7, mean 71.7, best on no seed. Learning-rate decay, post 23: 64.7, mean 64.5, none. Momentum, post 24: 95.7, mean 83.4, best on seed 4. AdaGrad, post 25: 84.0, mean 82.7, best on seed 3. RMSProp, post 26: 90.0, mean 90.6, best on seeds 1 and 2. Adam, this post, in blue: 96.3, mean 89.0, best on seed 0.](diagrams/04-six-optimisers.svg)

*Read the dots alone, and Adam wins. Then read the bands.*

**Adam is the best of the six on seed 0 and on no other seed.** It comes second on two seeds and third on two. Against momentum, it is ahead on four of the five. All these are readings of the last epoch. The means over the last 1,000 epochs keep Adam and RMSProp in the same order: 88.5 and 90.3 percent.

**On these seeds, it is quicker and steadier than RMSProp.** After 1,000 epochs, its loss is the lower one on all five seeds. In the last 1,000, its accuracy never falls more than 4.7 points below the final value, while RMSProp's drops to 70 percent or less on every seed.

<details>
<summary>Show the final accuracy for each seed</summary>

In percent. The first four rows are the runs of posts 22 to 25. The best figure of each seed is in bold, and four different optimisers hold one.

| Optimiser | seed 0 | seed 1 | seed 2 | seed 3 | seed 4 | mean |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| SGD | 64.7 | 74.7 | 53.7 | 87.0 | 78.7 | 71.7 |
| SGD, decay | 64.7 | 69.3 | 58.0 | 67.0 | 63.7 | 64.5 |
| SGD, momentum | 95.7 | 68.7 | 73.0 | 81.7 | **98.0** | 83.4 |
| AdaGrad | 84.0 | 75.7 | 81.7 | **92.7** | 79.7 | 82.7 |
| RMSProp | 90.0 | **89.0** | **87.3** | 91.7 | 95.0 | 90.6 |
| Adam | **96.3** | 82.3 | 81.3 | 88.7 | 96.3 | 89.0 |

</details>

> **Predict first.** On these five seeds, RMSProp has the higher mean, 90.6 against 89.0 percent. We run both on five more. How do their means over all ten compare?
>
> - **A.** RMSProp still leads by a point or two
> - **B.** The two are less than one point apart
> - **C.** Adam leads by more than three points

<details>
<summary>Check your prediction</summary>

**B.** The means are 87.3 percent for Adam and 86.7 for RMSProp, and each ends above the other on five seeds. RMSProp now runs from 77.0 to 95.0 percent, and Adam from 79.7 to 96.3. When the runs of one optimiser lie up to 18 points apart, a lead of 1.6 points over five seeds means little.

</details>

> **Tip.** Before you compare two optimisers, look at how far apart the seeds of *one* of them lie.

### What a different learning rate does

None of the six settings was chosen as the best of a search. For Adam, we tried two more rates on seeds 0 to 4. All fifteen runs train, although the rates differ by a factor of 100. The highest one does best on four of the five seeds.

<details>
<summary>Show the three rates in numbers</summary>

| Learning rate | Final accuracy, five seeds | mean | Final loss | Seeds that pass 90 percent |
|---|:---:|:---:|:---:|:---:|
| 0.001 | 88.0 to 93.3 | 90.6 | 0.1863 to 0.3404 | 3 |
| 0.02 (documented) | 81.3 to 96.3 | 89.0 | 0.0806 to 0.4722 | 2 |
| 0.1 | 89.3 to 98.7 | 94.8 | 0.0390 to 0.2655 | 5 |

</details>

![A chart of Adam's final training accuracy on the spiral after 10,001 epochs, one row per setting, each a band from the lowest to the highest of seeds 0 to 4 with a tick per seed and a dot for seed 0, on an axis from 40 to 100 percent, with the mean and the number of seeds past 90 percent at the right. In blue, with the correction: learning rate 0.001, 88.0 to 93.3, mean 90.6, 3 of 5; 0.02, 81.3 to 96.3, mean 89.0, 2 of 5; 0.1, 89.3 to 98.7, mean 94.8, 5 of 5. In grey, without the correction: 0.02, 93.3 to 97.3, mean 96.1, 5 of 5; 0.1, 41.7 to 52.0, mean 46.7, 0 of 5.](diagrams/03-rates-and-correction.svg)

*Blue is Adam as we built it, and grey the version without the correction from [Section 3.2](#32-what-the-correction-does-to-the-step).*

Changing one number moved Adam's mean from 89.0 to 94.8 percent, more than what separates it from RMSProp. So these runs do not rank the top four.

## 8. Why Adam became the default

Many people reach for Adam first. So do the four projects of this series: [MNIST](nn-p01) and [Fashion-MNIST](nn-p03) at the default rate of 0.001, [two moons](nn-p02) and [California housing](nn-p04) at 0.01.

**The learning rate has a meaning.** It is about the length of a step while the recent gradients agree, however large they are. So a rate that worked for one problem is a sensible first guess for the next.

> **Predict first.** The gradient of a parameter flips between 1 and −1 at every update, a thousand times. How long are Adam's steps in the end?
>
> - **A.** About a twentieth of the learning rate
> - **B.** About one learning rate
> - **C.** Exactly zero

<details>
<summary>Check your prediction</summary>

**A.** The squares are all 1, so their average is 1. In the average of the gradients, most of it cancels, but the newest one counts a little more than the one before. What remains is $(1 - \beta_1)/(1 + \beta_1) = 0.0526$. Where gradients contradict each other, Adam steps carefully.

</details>

A step can also be longer. When a gradient arrives after a long time of zeros, the step is close to $(1 - \beta_1) / \sqrt{1 - \beta_2} = 3.16$ learning rates. Kingma and Ba call this an upper bound. But if the gradient stays, the next steps are longer still, as in the black curve of Section 3.2.

**Every parameter has a rate of its own.** And unlike AdaGrad's, that rate can rise again.

## 9. When Adam is the wrong default

**When a tuned alternative does better on new data.** Wilson and co-authors (2017) compared adaptive methods, Adam among them, with gradient descent and momentum on several deep-learning tasks. The adaptive ones often did worse on held-out data, even where they did better in training. So far, we have only looked at training points.

**When memory is short.** Adam keeps two extra numbers per parameter, and momentum one. For 100 million parameters in float32, Adam's buffers take 800 MB.

## 10. Variants worth knowing

Each variant changes one part of the rule.

- **AdamW** (Loshchilov and Hutter, 2019). An L2 penalty ([post 30](nn-030)) in the gradient is divided by $\sqrt{\hat{v}}$ too, so weights with a history of large gradients shrink less. AdamW shrinks the weights directly instead.
- **AMSGrad** (Reddi, Kale and Kumar, 2018). On some examples of the authors, Adam does not converge. Their repair divides by the largest second moment so far, so that a rate cannot rise again.
- **NAdam** (Dozat, 2016). Adam with Nesterov's momentum in the first moment.
- **Lion** (Chen et al., 2023). The step is the sign of a momentum term, and one buffer per parameter is enough.

## 11. Make it run: Adam, its checks and the comparison

| Script | What it shows | Time |
|---|---|:---:|
| [`bias_correction.py`](codebox) | the factors and the first update of Section 3 | 1 s |
| [`what_can_go_wrong.py`](codebox) | four mistakes with the class | 5 s |
| [`adam.py`](codebox), [`all_six.py`](codebox) | Adam, and all six optimisers, on seed 0 | 10 s, 45 s |
| [`seeds_adam.py`](codebox), [`seeds_adam_more.py`](codebox), [`seeds_rmsprop.py`](codebox), [`rate_low.py`](codebox), [`rate_high.py`](codebox), [`no_bias_correction.py`](codebox), [`no_bias_correction_high.py`](codebox) | five seeds for one setting | 40 s each |

RMSProp on seeds 5 to 9 comes from [post 26](nn-026).

## Case file: quiet hours at the parrot rescue

The rescue centre below is invented. The numbers come from small training runs on bird calls that we made up.

A parrot rescue wants to know from a call whether a bird is hungry, frightened or bored. A small network learns it from 210 recordings, with Adam at a rate of 0.01 and no decay.

The laptop may only run while the birds are outside, because one of them has learned to imitate its fan, and nobody can bear two of them. So the script saves a file after 5,000 updates, and the next session goes on from there. After every break the loss jumps. You print the updates around the first one:

| | Before the break | 1st after | 2nd after | 3rd after |
|---|:---:|:---:|:---:|:---:|
| Loss, measured before the update | 0.1621 | 0.1621 | 0.3702 | 0.2185 |
| Typical step of an output weight, in learning rates | 0.04 | 3.14 | 3.14 | 1.87 |

A volunteer suspects a bad recording. But the first loss after the break is the old one, so the recordings and the weights are as before.

> **Case question 1.** The optimiser remembers two things: the counter `iterations`, and the averages on the layers. What did the new session start without?
>
> - **A.** Without the counter, but with the averages
> - **B.** Without the averages, but with the counter
> - **C.** Without either of them

<details>
<summary>Check your answer</summary>

**B.** The averages start at zero, but the counter stands at 5,000, so the class takes them for full and corrects almost nothing. That gives the uncorrected first step of Section 3.2. If both were missing, $t$ would be 1, and the correction would hold the first step at one learning rate. And if only the counter were missing, the step would be too short, as in Section 4.

</details>

The script will be repaired. But the birds go out in five minutes, and today you only have the old file.

> **Case question 2.** Which plan disturbs the network least?
>
> - **A.** Load the file as before, and take the two correction lines out of the class
> - **B.** Load the file as before, and let the loss come back down by itself
> - **C.** Load only the weights and biases, into new layers with a new optimiser

<details>
<summary>Check your answer</summary>

**C.** Now both the averages and the counter start from nothing, which is what the correction was made for. Plan A changes next to nothing, because after 5,000 updates the correction has faded. Plan B is right that the loss comes back, but the jump comes first.

</details>

<details>
<summary>Close the case</summary>

We tried it from twelve starts. With the old file, the loss jumped to between 1.4 and 9.2 times its value, and needed 27 to 81 updates to come back to within 1 percent. With plan C, it rose by 3 to 41 percent. With the averages and the counter both saved, it rose by at most 0.2 percent. So the new file holds the weights, the biases, four buffers for each layer and the counter. The parrot has moved on, and now does the sound of the laptop starting up.

</details>

## Common pitfalls

A last look at the traps, each of which you have now met:

1. Counting $t$ from 0, which turns the weights into `nan` without an exception.
2. Taking the correction for a boost. With the defaults, it shortens the early steps.
3. Writing the corrected moments back into the buffers.
4. Giving Adam the learning rate of gradient descent.
5. Ranking optimisers by one seed.

## Further reading

- Chen, X., et al., *["Symbolic Discovery of Optimization Algorithms"](https://arxiv.org/abs/2302.06675)* (NeurIPS, 2023). Lion.
- Dozat, T., *["Incorporating Nesterov Momentum into Adam"](https://openreview.net/forum?id=OM0jvwB8jIp57ZJjtNEZ)* (ICLR Workshop, 2016). NAdam.
- Kingma, D. P. and Ba, J., *["Adam: A Method for Stochastic Optimization"](https://arxiv.org/abs/1412.6980)* (ICLR, 2015). The original paper.
- Kinsley, H. and Kukieła, D., *[Neural Networks from Scratch in Python](https://nnfs.io/)*, chapter 10 (2020).
- Loshchilov, I. and Hutter, F., *["Decoupled Weight Decay Regularization"](https://arxiv.org/abs/1711.05101)* (ICLR, 2019). AdamW.
- Reddi, S. J., Kale, S., and Kumar, S., *["On the Convergence of Adam and Beyond"](https://openreview.net/forum?id=ryQu7f-RZ)* (ICLR, 2018). AMSGrad.
- Wilson, A. C., Roelofs, R., Stern, M., Srebro, N., and Recht, B., *["The Marginal Value of Adaptive Gradient Methods in Machine Learning"](https://arxiv.org/abs/1705.08292)* (NeurIPS, 2017).

## What to read next

- **[Post 28 - Generalisation and testing](nn-028):** the network trained here meets spiral points that it has never seen.
- **[Post 32 - Mini-batching](nn-032):** the same `Optimizer_Adam` with one update per batch, as [MNIST](nn-p01), [Fashion-MNIST](nn-p03) and [California housing](nn-p04) use it.
