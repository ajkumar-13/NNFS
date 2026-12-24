# 24 - Momentum

> **TL;DR.** Gradient descent forgets each step as soon as it is taken. Where the loss is steep in one direction and gentle in another, it bounces across and creeps along. **Momentum** gives the optimiser a memory, at the cost of one more number per parameter. In this post we build it, try it on a small surface and on the spiral, and look at the price: what has gathered speed does not stop at the goal.

![Two vector diagrams with tables of the parts along and across. Left, without momentum, step 1 (-0.1900, -1.9000) and step 2 (-0.1864, 1.7100) form a V, and their sum (-0.3764, -0.1900) is nearly flat. Right, with momentum 0.9, 0.9 times step 1 (-0.1710, -1.7100) plus the same gradient step gives step 2, (-0.3574, 0.0000).](diagrams/02-steps-added.svg)

*Two steps on a loss that is steep across and gentle along. On the left, gradient descent takes one after the other. On the right, momentum keeps 0.9 of the first step and adds it to the second **gradient step**, $-\alpha g_2$: the learning rate times the gradient, downhill.*

<details>
<summary>In a hurry? The whole post in one minute</summary>

Reading the full post? Leave this closed, because it gives away the answers.

- **The rule adds up past steps.** Each parameter has a velocity, $v \leftarrow \beta v - \alpha g$, and moves by it. Parts that oppose each other cancel, and parts that agree build up.
- **A steady gradient grows the step to $1/(1 - \beta)$ times its size.** That is ten times for $\beta = 0.9$.
- **The bounce does not vanish.** On our ravine, the path crosses the floor as far as before, and travels twice as far along it.
- **Momentum helped on the spiral.** It ended with a lower loss than decay alone on all five seeds, and with a higher accuracy on four.
- **The runs overshoot.** On every seed, the loss with momentum rose above that of the untrained network, and came down again.
- **More memory alone is not better.** With $\beta = 0.99$ at the same learning rate, the accuracy on each seed was below that without momentum.

**Have ten minutes?** Read [Section 2](#2-the-vector-cancellation-intuition) for the idea, and [Section 7](#7-what-happens-when-it-runs) for the measurement.

</details>

> **Before you start.**
>
> **Prerequisites:** [Post 22 - Gradient-descent optimiser](nn-022), [Post 23 - Learning-rate decay](nn-023).
>
> **Safe to skip?** Yes, if you can write the velocity update from memory, say where the learning rate enters it in each of the two common conventions, and add it to an optimiser class as one buffer per parameter array.
>
> **After reading, you will be able to:**
>
> - Explain momentum as vector cancellation across steps: opposing parts of consecutive steps cancel and agreeing parts add up.
> - Implement momentum inside Optimizer_SGD with a per-layer weight_momentums buffer.
> - Translate between the two sign conventions of the velocity: learning rate inside and subtracted, or gradient added and the rate applied at the step.

---

## 1. The question: what does gradient descent lose by forgetting?

A gardener takes lettuces to town on a flat boat, shoving it along the canal with a pole. No shove is quite straight. One sends the boat a little forward and a lot to the right, and the next a little forward and a lot to the left.

Where the canal is choked with weeds, each shove is over almost as soon as it is made. The boat jerks from side to side and hardly gets anywhere. In clear water, it keeps most of its motion until the next shove. Now the sideways parts work against each other, the forward parts add up, and the boat glides. There is one drawback. At the landing stage the gardener stops shoving, and the boat does not. The lettuces first visit the baker, two houses further on.

Gradient descent is the boat in the weeds. It takes its step and forgets it. Here is a small loss on which that hurts, a ravine that is steep across ($y$) and gentle along its floor ($x$):

$$L(x, y) = \frac{x^2 + 100 y^2}{2}$$

The gradient is $(x, 100y)$, and the minimum lies at the origin. We start at $(10, 1)$ with a learning rate of 0.019. Each step multiplies $y$ by $1 - 0.019 \cdot 100 = -0.9$, so the point jumps to the opposite wall. It multiplies $x$ by $1 - 0.019 = 0.981$, so the point creeps along the floor. A smaller rate calms the bounce and slows the creep. A rate above $2/100$ makes the bounce grow.

Flat ground is the other weak spot: a small gradient makes a small step, however many steps before it went the same way. So we ask: **what can an optimiser do with the gradients that it has already seen?**

## 2. The vector-cancellation intuition

Look at the first two steps, on the left of the figure above. Across the ravine they disagree, and along the floor they agree. Gradient descent takes both in full, so it goes to the other wall and almost all the way back.

Momentum adds them *before* it moves. It keeps a **velocity**, a running sum of past steps in which older ones count for less. With a momentum coefficient of 0.9, the new step is 0.9 times the last step plus the new gradient step:

$$0.9 \cdot (-0.19, \, -1.9) + (-0.1864, \, +1.71) = (-0.3574, \, 0)$$

The parts across cancel, here exactly, and the step along is nearly twice as long. [`ravine.py`](codebox) goes on from there:

| Part of the step across | Step 1 | Step 2 | Step 3 | Step 4 |
|---|:---:|:---:|:---:|:---:|
| No momentum | −1.90 | 1.71 | −1.54 | 1.39 |
| Momentum 0.9 | −1.90 | 0 | 1.71 | 0 |

> **Predict first.** Both versions take 100 steps, and we add up how far each travels *across* the ravine, back and forth. How far does the one with momentum get?
>
> - **A.** About as far as without momentum
> - **B.** About half as far
> - **C.** Less than a tenth as far

<details>
<summary>Check your prediction</summary>

**A.** It is 18.902 against 18.999. Every second step across is zero, but the others are the same jumps as before: $-1.9$, then $1.71$, and so on. The bounce is not removed, only spread over twice as many steps. The gain lies along the floor, as the next figure shows.

</details>

![Two charts of the ravine L = (x squared + 100 y squared)/2 with elliptical contours, each a 100-step path from (10, 1) with learning rate 0.019. Without momentum the path zig-zags from wall to wall while it creeps along the floor and ends at x = 1.4686, loss 1.0784. With momentum 0.9 it holds still across on every second step, runs past the minimum to x = -2.84, comes back and ends at x = 0.0523, loss 0.0027. Travel across is 18.999 against 18.902, travel along 8.531 against 17.834.](diagrams/01-ravine-paths.svg)

*The same 100 steps without and with momentum. In the lower chart, follow the path past the minimum and back.*

With momentum, the point travels twice as far along the floor, and ends with a loss 400 times lower. It also runs past the landing stage, to $x = -2.84$, and has to come back.

## 3. The momentum formula

For a parameter $\theta$, a weight or a bias, with the gradient $g_t$ at step $t$:

$$v_t = \beta \, v_{t-1} - \alpha \, g_t, \qquad \theta_t = \theta_{t-1} + v_t$$

- $v_t$ is the **velocity**, one number for each parameter. It starts at zero, so the first step is a plain gradient step.
- $\beta$ is the **momentum coefficient**, from 0 up to but not including 1, and `momentum` in the code. It is the share of the old velocity that survives a step. With $\beta = 0$, we are back at gradient descent.
- $\alpha$ is the *current* learning rate, so the decay of post 23 still works.

**How large can a step get?** Suppose that the gradient always has the same value $g$. Then the first step has the size $\alpha g$, the second $\beta$ times that plus another $\alpha g$, and the $n$-th

$$\alpha g \, (1 + \beta + \dots + \beta^{n-1}) = \alpha g \, \frac{1 - \beta^n}{1 - \beta},$$

which approaches $\alpha g / (1 - \beta)$. For $\beta = 0.9$, that is ten plain steps. We call the factor $\alpha / (1 - \beta)$ the **step limit**.

**What is in the velocity?** Write the rule out, and at a constant rate you get $v_t = -\alpha \sum_{k \ge 0} \beta^k g_{t-k}$. A gradient that is $k$ steps old counts $\beta^k$. The weights add up to $1/(1 - \beta)$, which is also called the **horizon**: roughly how many steps the velocity remembers.

![Left, the size of the velocity under a gradient that never changes, against the step on logarithmic axes, for beta 0.5, 0.9 and 0.99: it levels off at 2, 10 and 100 plain steps, and the values printed at t = 1, 2, 3, 10, 50 and 1,000 are marked. Right, stems for the weight 0.9 to the k of a gradient k steps old, k from 0 to 29: the latest ten carry 0.651 of a total weight of 10.](diagrams/03-velocity-horizon.svg)

*Left, how the step grows under a steady gradient. Right, how much an old gradient still counts at $\beta = 0.9$.*

> **Predict first.** At $\beta = 0.9$, a steady gradient has brought the velocity to its limit of ten plain steps. From the next step on, the gradient is exactly zero. How far does the parameter still travel?
>
> - **A.** Not at all
> - **B.** About ten plain steps
> - **C.** About 90 plain steps

<details>
<summary>Check your prediction</summary>

**C.** The next step is $0.9 \cdot 10 = 9$, the one after it 8.1, and so on. Together that is $9/(1 - 0.9) = 90$. This is how momentum crosses flat ground, and how the boat gets to the baker. On the ravine, the ground rises again beyond the minimum, and the gradient brakes.

</details>

> **Watch out.** With $\beta = 1$, nothing is ever forgotten, and the path does not settle. On the ravine, between steps 1,000 and 2,000, the loss still swings between 0.136 and 145. It began at 100.

Polyak's **heavy-ball method** of 1964 is this rule, written as $\theta_{t+1} = \theta_t - \alpha g + \beta (\theta_t - \theta_{t-1})$: the last difference is our velocity. Rumelhart, Hinton and Williams used such a term in their 1986 paper on backpropagation.

> **Good to know.** **Nesterov's variant** takes the gradient at the point to which the old velocity alone would carry the parameter. We do not build it, but Sutskever and co-authors (2013) compare the two. Nor is our $\beta$ quite the $\beta_1$ of Adam ([post 27](nn-027)): there the new gradient is multiplied by $1 - \beta_1$, which turns the sum into an average.

### 3.1. The two sign conventions

You will meet the rule in two forms:

| Convention | Velocity | Parameter update | Buffer holds |
|---|---|---|---|
| Learning rate inside (this series) | $v_t = \beta v_{t-1} - \alpha g_t$ | $\theta \leftarrow \theta + v_t$ | the step itself |
| Gradient added | $u_t = \beta u_{t-1} + g_t$ | $\theta \leftarrow \theta - \alpha u_t$ | a sum of gradients |

At a constant learning rate, they take the same path with the same $\alpha$ and $\beta$, and $v_t = -\alpha u_t$ translates one buffer into the other.

Under decay, the paths part. In our form, each gradient went into the buffer with the rate of its own step, and keeps it. In the other form, today's rate scales the whole history. On the ravine with a decay of 0.01, the two end at losses of 0.003174 and 0.001451.

> **Watch out.** Take the velocity line from one form and the update line from the other, `v = beta * v + g` with `weights += v`, and the steps go uphill, without a learning rate to restrain them. On the ravine, the loss leaps from 100 to 510,250 in the first step.

## 4. Where the velocity lives

Momentum needs one velocity for each weight and each bias. So every parameter array gets a second array of the same shape, a **buffer**.

We store the buffers on the layer, as `layer.weight_momentums` and `layer.bias_momentums`. The optimiser creates them when it first meets a layer, so it can serve any number of layers and keeps no list of them. The other common design holds the buffers inside the optimiser.

> **Find the mistake.** A colleague compares two settings in one script. For the second run, they draw new weights, assign them to the same two layer objects, and create a new optimiser. "New weights, new optimiser, so it is a clean start," they say. Is it?

<details>
<summary>Show the mistake</summary>

**The velocity of the first run is still on the layers.** The optimiser finds the buffers and goes on from them. On the ravine, the second run should begin with the step $(-0.19, -1.90)$, and begins with $(-0.64, -0.36)$. No error appears. For a fresh start, create new layers. To *continue* a run, keep the buffers as well as the weights.

</details>

## 5. The optimiser class with momentum

The class of post 23 gets one more argument and a new `update_params`. The other two methods stay as they are, and [`momentum_sgd.py`](codebox) has the whole class.

```python
class Optimizer_SGD:

    def __init__(self, learning_rate=1.0, decay=0.0, momentum=0.0):
        ...                                    # as in post 23
        self.momentum              = momentum

    def update_params(self, layer):
        if self.momentum:
            # The velocity buffers are created on the first call, full of zeros.
            if not hasattr(layer, 'weight_momentums'):
                layer.weight_momentums = np.zeros_like(layer.weights)
                layer.bias_momentums   = np.zeros_like(layer.biases)

            # New velocity = beta * old velocity - current learning rate * gradient.
            weight_updates = self.momentum * layer.weight_momentums \
                           - self.current_learning_rate * layer.dweights
            layer.weight_momentums = weight_updates

            ...                                # the same two lines for the biases
        else:
            # No momentum: the update of post 23.
            weight_updates = -self.current_learning_rate * layer.dweights
            bias_updates   = -self.current_learning_rate * layer.dbiases

        # The step is the velocity, added.
        layer.weights += weight_updates
        layer.biases  += bias_updates
```

The gradient is subtracted inside the velocity, and the velocity is *added* to the parameter.

Over 100 steps on the ravine, the class agrees with the formula of Section 3 to the last bit.

> **Watch out.** Leave out the `hasattr` test, and the buffers are zeroed in *every* call. The old velocity is then always zero, and you have plain gradient descent with an unused argument. Nothing fails.

## 6. The training loop

The loop is that of post 23. The optimiser is still called in the same three places, so we only create it differently:

```python
optimizer = Optimizer_SGD(learning_rate=1.0, decay=1e-3, momentum=0.9)
```

## 7. What happens when it runs

Data, network and seed are those of posts 22 and 23, with 10,001 epochs. We compare the run with decay from post 23 with the same run plus momentum. On seed 0:

| | Loss, epoch 1,000 | Loss, epoch 10,000 | Points right at the end |
|---|:---:|:---:|:---:|
| Decay only | 1.0631 | 0.7612 | 64.7% |
| Decay and momentum 0.9 | 0.4472 | 0.1209 | 95.7% |

Both start at $\ln 3 = 1.0986$. After 1,000 epochs, the run without momentum has hardly left its flat starting ground.

The zig-zag of the ravine exists here too. We count the steps that point against the one before, which means that the dot product of the two, over all 387 parameters, is negative. On seed 0, there are 8,188 among 10,000 without momentum, and 1,128 with it. The count falls on four of our five seeds, and on seed 2 it hardly changes.

> **Predict first.** Without momentum, the loss never rises above the 1.0986 of the untrained network, on any of our seeds. With momentum, how high does it get on seed 0?
>
> - **A.** Above 4
> - **B.** About 1.5
> - **C.** Not above 1.0986 either

<details>
<summary>Check your prediction</summary>

**A.** It reaches 4.690 at epoch 1,765, long after it had fallen below 0.5. A velocity that has built up keeps going when the surface turns, and the network overshoots. On the other four seeds, the peak lies between 1.476 and 3.017. All five runs came down again.

So a single spike under momentum is not yet a bug. If the loss does not come back from it, look at the step limit $\alpha/(1 - \beta)$ first. It may be too large.

</details>

### Five seeds

[`seed_spread.py`](codebox) repeats both runs from seeds 0 to 4. **On all five, momentum ends with the lower loss:** 0.0865 to 0.5986, against 0.7310 to 0.9107. After 1,000 epochs, it is already far ahead on each.

**The size of the gain varies a lot.** The accuracy with momentum lies between 68.7 and 98.0 percent, against 58.0 to 69.3 without. On seed 1, it is even slightly lower, 68.7 against 69.3. Seed 0 is one of the two best.

**The loss curve does not get smoother.** With momentum, the loss rises less often on two seeds, and more often on three.

> **Good to know.** Decay alone was a modest opponent. Against the constant rate of post 22, momentum has the lower final loss on four seeds, and the higher accuracy on three. Measured against that run's means over the last 1,000 epochs, the counts are the same.

<details>
<summary>Show both runs for each seed</summary>

`loss rose` counts the updates after which the loss was higher.

```text
seed  optimiser      loss@1000  final loss  accuracy  peak loss  loss rose  step against the last
   0  decay only        1.0631      0.7612    0.6467      1.099      3,973                  8,188
   0  momentum 0.9      0.4472      0.1209    0.9567      4.690      2,856                  1,128
   1  decay only        1.0511      0.7335    0.6933      1.099        925                  5,715
   1  momentum 0.9      0.6630      0.5986    0.6867      1.559      4,111                    194
   2  decay only        1.0604      0.9107    0.5800      1.099          0                    542
   2  momentum 0.9      0.5771      0.5271    0.7300      2.178      4,011                    584
   3  decay only        1.0608      0.7310    0.6700      1.099      3,252                  6,884
   3  momentum 0.9      0.5403      0.3687    0.8167      1.476      3,722                    102
   4  decay only        1.0303      0.7750    0.6367      1.099      4,356                  8,942
   4  momentum 0.9      0.3697      0.0865    0.9800      3.017      3,587                    371
```

</details>

## 8. Choosing $\beta$

If remembering ten steps helps, should we remember a hundred?

> **Predict first.** [`beta_sweep.py`](codebox) trains the five seeds with $\beta = 0.99$, and leaves the learning rate and the decay as they were. Compare each accuracy with those of the other two runs from the same seed. How do they come out?
>
> - **A.** Most are above the run with 0.9
> - **B.** All five are below the run without momentum
> - **C.** Most lie between the two

<details>
<summary>Check your prediction</summary>

**B.** They lie between 39.0 and 67.7 percent. The likely reason is the length of the steps. They can now grow to a hundred times a plain one, and the learning rate of 1 comes from runs with plain steps. The final loss is a little kinder: on three of the five seeds, it is still below that of decay alone.

</details>

![Two dot charts with one row per momentum coefficient, 0, 0.5, 0.9 and 0.99, each row a band over five seeds with one tick per seed and a dot for seed 0. Final loss: 0.7310 to 0.9107, 0.3661 to 0.7216, 0.0865 to 0.5986 and 0.5612 to 1.0237. Accuracy: 58.0 to 69.3, 71.3 to 85.7, 68.7 to 98.0 and 39.0 to 67.7 percent, with means of 64.5, 80.2, 83.4 and 54.5 percent.](diagrams/04-beta-over-seeds.svg)

*Four coefficients, five seeds each. Compare the width of the bands as well as their place.*

**0.5 helps on every seed,** in loss and in accuracy. Yet more than eight steps in ten still point against the last one. Half of the old step is too little to stop the zig-zag.

**Between 0.5 and 0.9, these runs do not decide.** On seed 0, 0.9 wins clearly, with 95.7 percent against 78.0. But 0.5 is ahead on two of the five seeds, in loss and in accuracy. And 0.9 has both the highest accuracy of these ten runs and the lowest.

So choose $\alpha$ and $\beta$ together. Raise $\beta$ alone, and the step limit $\alpha/(1 - \beta)$ goes up with it. A larger $\beta$ usually needs a smaller $\alpha$. Our sweep did not test that. But where Sutskever and co-authors chose the rate to suit, larger coefficients tended to do better. 0.9 is the customary first value, and no guarantee.

<details>
<summary>Show the tables for the spiral and for the ravine</summary>

| $\beta$ | Horizon $1/(1 - \beta)$ | Final loss, five seeds | Accuracy, five seeds | Mean accuracy | Steps against the last |
|:---:|:---:|:---:|:---:|:---:|:---:|
| 0 (decay only) | 1 | 0.7310 to 0.9107 | 0.5800 to 0.6933 | 0.6453 | 542 to 8,942 |
| 0.5 | 2 | 0.3661 to 0.7216 | 0.7133 to 0.8567 | 0.8020 | 8,459 to 9,500 |
| 0.9 | 10 | 0.0865 to 0.5986 | 0.6867 to 0.9800 | 0.8340 | 102 to 1,128 |
| 0.99 | 100 | 0.5612 to 1.0237 | 0.3900 to 0.6767 | 0.5447 | 17 to 214 |

The ravine after 100 steps, where 0.5 damps the bounce best and 0.9 ends with the lowest loss:

```text
beta    x      |y|        loss      travel across  travel along  across steps that reverse
0.00   1.4686  2.66e-05     1.0784         18.999         8.531                         99
0.50   0.1834  4.60e-16     0.0168          4.872         9.817                         36
0.90   0.0523  5.15e-03     0.0027         18.902        17.834                         49
0.99   1.6948  6.78e-01    24.4354         96.638        69.025                         48
```

</details>

## 9. Make it run: five scripts

| Script | What it shows | Time |
|---|---|:---:|
| [`ravine.py`](codebox) | the ravine and the formula | 1 s |
| [`what_can_go_wrong.py`](codebox) | four mistakes, on the ravine | 1 s |
| [`momentum_sgd.py`](codebox) | the classes, and both runs on seed 0 | 15 s |
| [`seed_spread.py`](codebox) | both runs on seeds 0 to 4 | 70 s |
| [`beta_sweep.py`](codebox) | $\beta = 0.5$ and 0.99 on the same seeds | 70 s |

The layers and the loss are those of posts [16](nn-016) and [19](nn-019).

## Case file: the white film

The factory below is invented. The numbers come from small training runs with the class of this post, on measurements that we made up.

A chocolate factory gets bars back that have turned white, for one of three reasons: heat, damp or scuffing. A small network with 16 hidden neurons is to tell them apart from two readings of the surface. It learns from 180 bars whose history is known.

A colleague has tried three settings from the same three starts, for 600 updates without decay. The untrained network has a loss of 1.10. A hidden neuron is dead if it outputs zero for all 180 bars.

| Learning rate | $\beta$ | Final loss, three runs | Dead hidden neurons, of 16 |
|:---:|:---:|:---:|:---:|
| 1 | 0 | 0.77, 0.42, 0.62 | 2, 0, 2 |
| 1 | 0.9 | 0.74, 0.01, 0.01 | 4, 1, 4 |
| 1 | 0.99 | 0.91, 0.93, 1.10 | 14, 15, 16 |

"A long memory is bad for our bars," says the colleague. "Old gradients only confuse the network."

> **Case question 1.** There is time for three more runs. Which setting tests that explanation?
>
> - **A.** $\beta = 0.99$ with a learning rate of 2
> - **B.** $\beta = 0.9$ with a learning rate of 0.1
> - **C.** $\beta = 0.99$ with a learning rate of 0.1

<details>
<summary>Check your answer</summary>

**C.** The third row differs from the second in two ways: the memory is longer, and the step limit has gone from 10 to 100. In [post 22](nn-022), steps that were too long also left dead neurons behind. At a rate of 0.1, the memory stays long and the limit is back at 10. If the runs still fail, the colleague has a point. Setting A raises the limit to 200, and settles nothing. Setting B has the short memory, so it says nothing about the long one.

</details>

The three runs of the right setting come back with final losses of 0.62, 0.01 and 0.04, and with 3, 2 and 6 dead neurons.

> **Case question 2.** Which sentence do you sign?
>
> - **A.** The new setting is better than our 0.9 with a rate of 1.
> - **B.** These runs do not support the colleague's explanation.
> - **C.** With $\beta = 0.99$, any learning rate below 1 is safe.

<details>
<summary>Check your answer</summary>

**B.** The long memory was there again, and the collapse was not. At the same step limit, it did no clear harm. Sentence A looks at the first start only. On the third it is the other way round, and three starts cannot rank settings that are this close. Sentence C makes a rule out of one learning rate. At 0.5, the step limit would be 50, and nobody has tried that.

</details>

<details>
<summary>Close the case</summary>

You keep $\beta = 0.9$ with a rate of 1, and repeat both settings from ten starts. Six runs with 0.9 end below a loss of 0.1, and five with 0.99. So there is still no reason to switch. What matters more is that the other four of your ten runs ended at 0.49 or higher. For the factory, you train from several starts and keep the run that does best on bars it has not seen. The colleague crosses out the sentence about the confused network, and writes "steps too long" in the margin.

</details>

## Common pitfalls

A last look at the traps, each of which you have now met:

1. Zeroing the buffers in every call, which gives plain gradient descent without a word of warning.
2. Raising $\beta$ and leaving $\alpha$ where it was.
3. Reusing layers for a second run, with the velocity of the first still on them.
4. Judging a coefficient by one seed.

## Further reading

- Goodfellow, I., Bengio, Y., and Courville, A., *[Deep Learning](https://www.deeplearningbook.org/contents/optimization.html)*, chapter 8 (MIT Press, 2016).
- Kinsley, H. and Kukieła, D., *[Neural Networks from Scratch in Python](https://nnfs.io/)*, chapter 10 (2020).
- Polyak, B. T., *["Some Methods of Speeding up the Convergence of Iteration Methods"](https://doi.org/10.1016/0041-5553%2864%2990137-5)* (USSR Computational Mathematics and Mathematical Physics, 1964).
- Qian, N., *["On the Momentum Term in Gradient Descent Learning Algorithms"](https://doi.org/10.1016/S0893-6080%2898%2900116-6)* (Neural Networks, 1999).
- Rumelhart, D., Hinton, G., and Williams, R., *["Learning Representations by Back-Propagating Errors"](https://doi.org/10.1038/323533a0)* (Nature, 1986).
- Sutskever, I., Martens, J., Dahl, G., and Hinton, G., *["On the Importance of Initialization and Momentum in Deep Learning"](https://proceedings.mlr.press/v28/sutskever13.html)* (ICML, 2013).

## What to read next

- **[Post 25 - AdaGrad](nn-025):** a learning rate for each parameter, set by the history of its squared gradients.
- **[Post 27 - Adam](nn-027):** the velocity of this post as a moving average, combined with a rate for each parameter.
