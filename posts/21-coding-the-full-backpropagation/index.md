# 21 - Coding the full backpropagation

> **TL;DR.** The whole pass of our spiral classifier, forward and backward, fits into fifteen lines. It runs at once, but so can a wrong one, and therefore we test it three times, each time looking closer. The last test is the strictest, and yet it can call correct code wrong. We find out why, and how to set it up so that you can trust it.

![Three rows, one per test of the same network. The first loss is one number, compared with the loss of a uniform guess. The shapes are four empty dashed frames, 2 by 3, 1 by 3, 3 by 3 and 1 by 3, for dweights and dbiases of dense1 and dense2, compared with the shapes of the four parameter arrays. The gradient check looks at the same four arrays with all cells filled, 21 values, compared with 21 slopes measured with the forward pass alone.](diagrams/01-three-tests.svg)

*How much of the network each test looks at. A **gradient check** compares every stored gradient with a measured slope.*

<details>
<summary>In a hurry? The whole post in one minute</summary>

Reading the full post? Leave this closed, because it gives away the answers.

- **The whole pass is twelve statements under three comments:** four objects, four forward calls, four backward calls. It leaves 21 gradients for 21 parameters.
- **The first loss should be close to $\ln 3$.** That is a weak test. It comes out right even when the ReLU is skipped.
- **Each gradient must have the shape of its parameter.** A mismatch is a bug. A match says nothing about the values.
- **The gradient check compares all 21 values with measured slopes.** On ten seeds, the largest relative error is $4.5 \times 10^{-8}$.
- **The check can fail on correct code.** On the script's own starting weights it fails on ten seeds of ten, because of tiny gradients and, on most seeds, ReLU corners. In `float32` it fails too.
- **Read two numbers, not one.** A gap near $10^{-11}$ is rounding, even if the relative error misses the pass mark.

**Have ten minutes?** Read [Section 5](#5-the-third-test-a-gradient-check-of-the-whole-network) for the check, and [Section 6](#6-when-correct-code-fails-the-check) for its false alarms.

</details>

> **Before you start.**
>
> **Prerequisites:** [Post 20 - Assembling full backpropagation](nn-020).
>
> **Safe to skip?** Yes, if you can write the script from memory, give the shape of each of its four gradient arrays, and set up a gradient check of a whole network that passes for the right reasons.
>
> **After reading, you will be able to:**
>
> - Read a fifteen-line script that runs a full forward and backward pass on the spiral dataset.
> - Inspect the four gradient arrays the script produces.
> - Sanity-check a gradient implementation by matching gradient shapes to parameter shapes.
> - Check the backward pass of a whole network against central differences in float64.

---

## 1. The question: what does the whole pass look like as one script, and is its output right?

A translator hands in the manual of a chainsaw, 21 pages in a language that you cannot read. Is it any good?

A friend reads the first sentence, and it sounds fine. You count: 21 pages, each with the right number of lines. And page 9 may still tell people to hold the saw by the chain. So a second translator, who has never seen the original, turns every page back into your language, and you compare. Page 14 comes back different. Whose mistake is that, the first translator's or the second's?

Our backward pass is about to hand us 21 numbers, and no number shows by itself whether it is right. So we ask: **what does the whole pass look like as one script, and is its output right?**

## 2. The whole pass in fifteen lines

The data are the 300 spiral points of [post 04](nn-004), 100 per class. The Python classes are those of posts [16](nn-016) and [19](nn-019), unchanged. This is everything else:

```python
# Network.
dense1 = Layer_Dense(2, 3)                            # 2 inputs, 3 hidden neurons
activation1 = Activation_ReLU()
dense2 = Layer_Dense(3, 3)                            # 3 hidden neurons, 3 classes
loss_activation = Activation_Softmax_Loss_CategoricalCrossentropy()

# Forward.
dense1.forward(X)                                     # (300, 2) -> (300, 3)
activation1.forward(dense1.output)                    # (300, 3), shape unchanged
dense2.forward(activation1.output)                    # (300, 3) -> (300, 3)
loss = loss_activation.forward(dense2.output, y)      # logits and labels -> one number

# Backward.
loss_activation.backward(loss_activation.output, y)   # predictions and labels -> (300, 3)
dense2.backward(loss_activation.dinputs)              # stores (3, 3), (1, 3), (300, 3)
activation1.backward(dense2.dinputs)                  # stores (300, 3), masked
dense1.backward(activation1.dinputs)                  # stores (2, 3), (1, 3), (300, 2)
```

The script is short because the classes do the work. [Post 20](nn-020), Section 3, explains what each backward call is handed.

The network has $6 + 3 + 9 + 3 = 21$ parameters. After the last line, `dweights` and `dbiases` on the two dense layers hold 21 gradients. No parameter has changed: this is one pass, and not yet training.

> **Watch out.** On fresh objects, a backward call in the wrong place stops at once. If `dense2.backward` comes first, Python says that the combined class `has no attribute 'dinputs'`. But if the objects have already been through one right pass, as in a notebook, the old `dinputs` is still there, and the same mistake goes through in silence.

So it runs. That was the easy half.

## 3. The first test: the first loss

The script prints a loss of 1.0986104. A uniform guess over three classes costs $\ln 3 = 1.0986123$ ([post 08](nn-008), Section 8.1). That fits, because with weights at a scale of 0.01, no prediction is further than $6.8 \times 10^{-5}$ from $1/3$. How much does that tell us?

> **Predict first.** Somebody makes a slip in the second group of lines and writes `dense2.forward(dense1.output)`. The ReLU is skipped. What is the first loss now?
>
> - **A.** Still about 1.0986
> - **B.** Clearly higher
> - **C.** There is none: `dense2` stops with an error

<details>
<summary>Check your prediction</summary>

**A.** It is 1.09861, just as before. The shapes fit, so nothing stops. And without the ReLU, the logits are still products of tiny weights, so every prediction is still close to $1/3$. The network has lost its non-linearity, but while it is untrained, it makes no use of it.

</details>

About the backward pass, this test says nothing at all: no `backward` has run yet.

## 4. The second test: the shapes

Entry $(j, k)$ of `dense1.dweights` says how the loss changes with entry $(j, k)$ of `dense1.weights`. So the two arrays must have the same shape, and the same holds for the other three pairs. In our script, all four pairs fit. A mismatch would be a bug, for example a wrong argument or a wrong axis.

> **Tip.** Test shapes on a network whose sizes all differ. Ours has three hidden neurons and three classes, so `dense2.weights` is square, and a transposed gradient would still have the shape `(3, 3)`.

None of the 21 gradients is zero, but all are small: the largest is $3.6 \times 10^{-4}$ in size. That is no bad sign. In `dense2.dbiases`, the classes nearly cancel, because they are balanced ([post 20](nn-020), Section 5). The other three arrays each contain a factor from the small weights. These tiny numbers will matter soon.

<details>
<summary>Show the shapes and all 21 gradients</summary>

```text
parameter        shape    gradient          shape    same   largest |entry|   exact zeros
dense1.weights   (2, 3)   dense1.dweights   (2, 3)   True   1.8e-04           0
dense1.biases    (1, 3)   dense1.dbiases    (1, 3)   True   3.6e-04           0
dense2.weights   (3, 3)   dense2.dweights   (3, 3)   True   1.6e-04           0
dense2.biases    (1, 3)   dense2.dbiases    (1, 3)   True   2.0e-05           0
```

```text
dense1.dweights:
[[ 1.577e-04  7.837e-05  4.732e-05]
 [ 1.816e-04  1.105e-05 -3.310e-05]]
dense1.dbiases: [[-3.606e-04  9.661e-05 -1.037e-04]]
dense2.dweights:
[[ 5.441e-05  1.074e-04 -1.618e-04]
 [-4.079e-05 -7.168e-05  1.125e-04]
 [-5.301e-05  8.582e-05 -3.281e-05]]
dense2.dbiases: [[-1.073e-05 -9.461e-06  2.003e-05]]
```

</details>

## 5. The third test: a gradient check of the whole network

Our second translator is the central difference of [post 10](nn-010). It moves one parameter up and down by a small step $h$, and takes the slope of the loss. It needs only the forward pass, so it cannot repeat a mistake that was made in `backward`. The function `numerical_gradient` of [post 16](nn-016), Section 7, does this for a whole array. We only tell it how to compute our loss:

```python
    def loss_fn():
        dense1.forward(X)
        activation1.forward(dense1.output)
        dense2.forward(activation1.output)
        return loss_activation.forward(dense2.output, y)
```

As in post 16, $h$ is $10^{-5}$, and an array passes if its largest relative error $|a - n| / \max(|a|, |n|)$ is below $10^{-7}$. Here $a$ is the stored gradient and $n$ the measured one.

[`gradient_check.py`](codebox) differs from our script in two ways. It never calls `nnfs.init()`, so everything stays in `float64`. And it draws new weights and biases from a standard normal distribution, at scale 1 instead of 0.01. We may do that, because the code under test is the same for any weights. [Section 6](#6-when-correct-code-fails-the-check) shows why we must.

```text
gradient         shape    largest |entry|   largest relative error   largest absolute gap
dense2.dweights  (3, 3)   1.2e-01           3.5e-10                  1.4e-11   pass
dense2.dbiases   (1, 3)   4.6e-01           6.1e-11                  1.6e-11   pass
dense1.dweights  (2, 3)   5.7e-02           3.3e-10                  1.9e-11   pass
dense1.dbiases   (1, 3)   3.3e-01           1.4e-11                  4.7e-12   pass
```

All 21 gradients agree with the measurement to nine digits or more. The two lines of `dense1` say most, because everything that reaches `dense1` has come through the three calls before it.

> **Good to know.** The check needs two forward passes per parameter, 42 here and 774 for the network of Part VI. So we test with it, and do not train with it.

### Does it notice a mistake?

A test that has never failed is hard to trust. So [`what_can_go_wrong.py`](codebox) leaves out one line of the combined class, `self.dinputs /= samples`. The loss stays the same, all shapes fit, and the rows of the first gradient still add up to zero. Of our three tests, only the gradient check objects. All four arrays fail with a relative error of $0.9967 = 1 - 1/300$, because every gradient is 300 times too large.

> **Predict first.** We repair that line and break another. In `Layer_Dense.backward`, the biases now get `np.mean(dvalues, axis=0, keepdims=True)`, where `np.sum` would be right. How many of the four arrays fail?
>
> - **A.** None
> - **B.** Two
> - **C.** All four

<details>
<summary>Check your prediction</summary>

**B.** The two `dbiases` fail, this time because they are 300 times too small. Nobody reads them on the way back: what `dense2` hands on is `dinputs`, and that is made from `dvalues` and the weights. So `dense2.dweights` and `dense1.dweights` still pass. The pattern of the failures points at the line.

</details>

### Ten seeds, and forty more

On seeds 0 to 9 the check passes. On seeds 10 to 49, the same code misses the mark six times, at worst with $3.8 \times 10^{-4}$. A bug after all? No: the largest absolute gap over all fifty seeds is $6.0 \times 10^{-11}$, so the measurement is as good as ever. Some gradients are just tiny.

<details>
<summary>Show the output for all seeds</summary>

```text
seed   closed gates   smallest |Z1|   largest relative error   in                largest absolute gap
   0   600            1.3e-01         3.5e-10                  dense2.dweights   1.9e-11
   1   653            1.7e-03         3.1e-09                  dense2.dweights   2.0e-11
   2   414            3.9e-03         5.1e-10                  dense1.dweights   5.9e-11
   3   191            3.6e-04         1.0e-08                  dense1.dweights   4.5e-11
   4   58             1.4e-04         7.3e-09                  dense1.dweights   3.5e-11
   5   422            4.3e-03         5.9e-09                  dense1.dweights   3.0e-11
   6   73             1.8e-04         2.2e-09                  dense1.dweights   6.0e-11
   7   626            1.1e-03         2.3e-10                  dense2.dweights   1.3e-11
   8   600            2.6e-01         2.3e-10                  dense2.dbiases    1.2e-11
   9   531            4.1e-04         4.5e-08                  dense2.dweights   4.1e-11

above the mark on 6 of 40 seeds: [17, 19, 20, 28, 36, 47]
largest relative error 3.8e-04 on seed 17; largest absolute gap 5.6e-11
```

</details>

> **Watch out.** A passed check says that `backward` belongs to your *forward* pass. If the forward pass has a mistake of its own, the check confirms the gradient of the wrong network.

## 6. When correct code fails the check

Why did we draw new weights? Here is the same correct code, still in `float64`, on the script's own start: weights at 0.01, biases at zero, seed 0.

```text
gradient         shape    largest |entry|   largest relative error   largest absolute gap
dense2.dweights  (3, 3)   1.6e-04           4.0e-07                  1.3e-11   FAIL
dense2.dbiases   (1, 3)   2.0e-05           6.1e-07                  6.5e-12   FAIL
dense1.dweights  (2, 3)   1.8e-04           1.4e-03                  6.8e-08   FAIL
dense1.dbiases   (1, 3)   3.6e-04           1.0e-01                  1.1e-05   FAIL
```

So it goes on all ten seeds from 0 to 9. This time the second translator is at fault, for two different reasons.

### Small gradients

Look at `dense2` first. Its absolute gaps are near $10^{-11}$, as in the check that passed. But its gradients are about 770 and 23,000 times smaller than there, so the same gap is a much larger share of them. On a page with a single word, one changed word is everything.

> **Find the mistake.** "Then relative errors are the problem," says a colleague. "I use only the absolute gap, and pass everything below $10^{-3}$. Now the check on the script's own start passes, as it should." What is wrong with that?

<details>
<summary>Show the mistake</summary>

**A `backward` that stores only zeros would pass as well.** The largest of the 21 gradients here is $3.6 \times 10^{-4}$. So replacing all of them by zero leaves no gap above that, well below the colleague's mark. A gap means something only beside the size of the gradient, and beside the gap that rounding alone produces. You need both columns.

</details>

### A step across the corner

The lines of `dense1` are another matter. A gap of $1.1 \times 10^{-5}$ is about a million times the rounding level.

The reason is the corner of the ReLU. If the step carries a pre-activation across 0, one measurement falls on the flat side and the other on the steep side. The result is a mixture, neither slope 0 nor slope 1. With weights at 0.01, all 900 pre-activations in $\mathbf{Z}_1$ are smaller than 0.018 in size, and sixteen lie within $h$ of 0.

Nine of the sixteen are exactly 0. They come from the first point of each spiral arm: at the origin, zero biases leave all three neurons at 0.

> **Predict first.** We take these three samples out and run the check on the other 297. What happens to the gap of $1.1 \times 10^{-5}$ in `dense1.dbiases`?
>
> - **A.** It falls to about $10^{-11}$
> - **B.** It falls by about half
> - **C.** It stays about the same

<details>
<summary>Check your prediction</summary>

**C.** The three samples have the same input, so they get the same prediction, exactly $1/3$ for each class, and the same wrong slopes. But they carry three different labels, one per class. So their contributions cancel, as always when the classes are balanced, and the errors cancel with them. The gap comes from the other seven entries, which belong to seven samples elsewhere on the spiral.

![Two scatter plots of the 300 spiral points of seed 0, class 0 as blue circles, class 1 as orange squares and class 2 as green triangles: the whole plane on the left, the square from minus 0.2 to 0.2 around the origin enlarged on the right. Three grey lines through the origin mark where each hidden neuron's pre-activation is 0 under the 0.01 weights and zero biases. Red rings mark the ten samples with an entry of Z1 within h of 0: three at the origin, one of each class, and seven on the lines, between 0.02 and 0.71 from the origin.](diagrams/02-relu-corners.svg)

*With zero biases, every hidden neuron switches on a line through the origin.*

Without those seven as well, the largest gap falls to $1.9 \times 10^{-11}$, and what still fails does so on small gradients alone.

</details>

`dense2` was never in danger, because a step on its parameters does not move $\mathbf{Z}_1$.

![A scatter plot on two logarithmic axes, the largest relative error of a gradient array across and its largest absolute gap up, four points per check. The passing check at scale 1, blue circles, lies left of the pass mark of 10 to the minus 7 with gaps near 10 to the minus 11. The check on the 0.01 weights, orange triangles, has its two dense2 points just right of the mark at the same gaps, and its two dense1 points far higher, at gaps of 6.8 times 10 to the minus 8 and 1.1 times 10 to the minus 5; dashed arrows take them down to the rounding level once the ten samples are left out, hollow squares. A dotted line marks 6.0 times 10 to the minus 11, the largest gap at scale 1 over 50 seeds. The missing division, red diamonds, sits at a relative error of 1 with gaps from 17 to 140.](diagrams/03-error-and-gap.svg)

*Both numbers of each array, for four checks. Of all the points to the right of the pass mark, only the red ones come from wrong code.*

> **Tip.** If a gap is far above rounding, repeat the check with a step ten times smaller. A wrong formula keeps its gap. A corner can drop out: with $h = 10^{-6}$, our gap of $1.1 \times 10^{-5}$ falls to $5.9 \times 10^{-11}$, because no sample that counts is within reach of the step any more. Rounding itself grows about tenfold.

### Too few digits

The next false alarm comes from `nnfs.init()`. It makes the arrays `float32`, which keep about seven digits, and two losses a step of $10^{-5}$ apart differ only around the last of them ([post 10](nn-010), Section 6.1). Here is the check of Section 5 again, with weights at scale 1:

| After `nnfs.init()` | Largest relative error |
|---|:---:|
| $h = 10^{-5}$ | $1.9 \times 10^{-1}$ |
| $h = 10^{-2}$ | $1.5 \times 10^{-4}$ |
| $h = 10^{-5}$, arrays converted to `float64` | $2.0 \times 10^{-3}$ |

> **Watch out.** As the last row shows, converting the arrays afterwards is not enough: `nnfs.init()` also replaces `np.dot`. Run gradient checks in a program that has not called it.

### A loss that is clipped

The last one you know from [post 19](nn-019), Section 7. If a true class gets a probability below $10^{-7}$, the reported loss is flat there, and the measured slopes miss that sample. This gap is large, and no smaller step removes it. In our fifty runs it never happened. With larger weights or larger inputs it can.

So a trustworthy check of our network needs four things: `float64`, weights and biases of ordinary size, no pre-activation within $h$ of 0, and no true class below the clip. If it still fails, look at the gap and at the size of the gradient before you blame anyone.

## 7. Make it run: the script and its check

[`forward_backward.py`](codebox) holds the script and the first two tests, [`gradient_check.py`](codebox) the third, and [`what_can_go_wrong.py`](codebox) the false alarms.

<details>
<summary>Show the check without the ten samples near a corner</summary>

```text
largest |Z1| 1.7e-02; samples with an entry of Z1 within h of 0: 10, of which at the origin: 3
the same check without those samples:
gradient         shape    largest |entry|   largest relative error   largest absolute gap
dense2.dweights  (3, 3)   1.8e-04           3.1e-07                  1.2e-11   FAIL
dense2.dbiases   (1, 3)   5.8e-03           8.9e-09                  1.0e-11   pass
dense1.dweights  (2, 3)   1.8e-04           1.5e-06                  9.6e-12   FAIL
dense1.dbiases   (1, 3)   3.0e-04           6.3e-08                  1.2e-11   pass
```

</details>

## Case file: the balloon stays in the shed

The club below is invented, and so are its numbers. The rules that you need come from this post.

A balloon club has a small network, `dense1`, a ReLU and `dense2`. It reads the wind at the ground and at 300 metres, and suggests flying, waiting or staying down. In spring, its gradient check passed. Since then, three members have each changed something:

- Mornings without any wind used to be left out. Now they are in the data, as two zeros.
- The hidden layer has grown from five neurons to eight.
- Stay-down mornings count three times in the loss, because a wrong "fly" is the dangerous mistake.

The first loss is close to $\ln 3$, and every shape fits. You run the check, in `float64` and with weights and biases at scale 1. The readings are scaled to about 1 as well, and no true class has a probability near the clip:

| Gradient | Largest stored entry | Gap at $h = 10^{-5}$ | Gap at $h = 10^{-6}$ |
|---|:---:|:---:|:---:|
| `dense2.dweights` | 0.44 | 0.37 | 0.37 |
| `dense2.dbiases` | 0.34 | 0.25 | 0.25 |
| `dense1.dweights` | 0.66 | 0.18 | 0.18 |
| `dense1.dbiases` | 0.63 | 0.17 | 0.17 |

> **Case question 1.** Each member suspects somebody else's change. Who is right?
>
> - **A.** "The zeros. They put windless mornings on the corner of every ReLU."
> - **B.** "The eight neurons. More weights mean smaller gradients, and those fail."
> - **C.** "The loss. `backward` still works for the old one."

<details>
<summary>Check your answer</summary>

**C.** The gaps are a large share of the gradients in all four arrays, and a smaller step does not change them. With the clip ruled out, that is a wrong formula. Corners would leave `dense2` alone, and with biases at scale 1, an input of zeros does not put a neuron at 0. Tiny gradients would show gaps near $10^{-11}$. The first loss had to be silent: if every sample costs about $\ln 3$, so does any weighted mean of them.

</details>

Now every member has to show that their own change is right. For the third, that starts with the loss: `forward` returns the weighted mean, each sample's loss times its weight, divided by the sum of all weights.

> **Case question 2.** What must the first gradient be for this weighted loss? How does it differ from the old $(\hat{\mathbf{y}} - \mathbf{y})/N$?
>
> - **A.** The whole array is multiplied by 3, and $N$ stays
> - **B.** The rows of the stay-down mornings are multiplied by 3, and the sum of the weights replaces $N$
> - **C.** The column of the class "stay down" is multiplied by 3, and the sum of the weights replaces $N$

<details>
<summary>Check your answer</summary>

**B.** The weight belongs to a sample, and a sample is a row. Its loss now carries a factor of 3, and so does every slope of that loss. The divisor has to be the one that `forward` uses. Answer C would treble one entry in every row, also on mornings when flying was fine.

</details>

<details>
<summary>Close the case</summary>

You sign a `backward` with weighted rows, and the check passes. From now on it runs after every change to `forward` as well as to `backward`, and it prints the gap beside the relative error. What it cannot tell you is whether 3 is the right weight. Nor does it know the weather. Until the network has proved itself on mornings that it has never seen, the pilot decides, and on doubtful days the balloon stays in the shed.

</details>

## Common pitfalls

A last look at the traps, each of which you have now met:

1. Taking a first loss near $\ln 3$, or four matching shapes, as proof of a right backward pass.
2. Checking gradients on the 0.01 weights and zero biases of a fresh network, or after `nnfs.init()`.
3. Reading a relative error without the gap, or a gap without the size of the gradient.
4. Changing the loss in `forward` and forgetting `backward`.

## Further reading

- Goodfellow, I., Bengio, Y., and Courville, A., *[Deep Learning](https://www.deeplearningbook.org/contents/mlp.html)*, section 6.5 (MIT Press, 2016). [Section 11.5](https://www.deeplearningbook.org/contents/guidelines.html) compares a backward pass with finite differences.
- Kinsley, H. and Kukieła, D., *[Neural Networks from Scratch in Python](https://nnfs.io/)*, chapter 9 (2020).
- Stanford CS231n, *[Convolutional Neural Networks for Visual Recognition](https://cs231n.github.io/neural-networks-case-study/)*, course notes, "Putting it together: Minimal Neural Network Case Study". A two-layer classifier on spiral data, with loose arrays.

## What to read next

- **[Post 22 - Gradient-descent optimiser](nn-022):** the update that turns the four gradient arrays into new parameters, and the loop that repeats this script.
- **[Post 33 - Weight initialisation](nn-033):** what the scale of the first weights, 0.01 here, does to signals and gradients.
