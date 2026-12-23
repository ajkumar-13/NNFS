# 12 - Backpropagation through a single neuron

> **TL;DR.** One neuron gives an answer, the answer is wrong, and we want to know how the error would change if we nudged each of its weights. In this post we work that out by hand for three inputs, a ReLU and a squared error, and then check it by measuring. Repeating one small step 200 times makes the neuron learn, and we can say in advance how fast. We also meet a loss of exactly zero that is no success at all.

![A two-row diagram of one neuron. The forward row runs left to right: the inputs 1, -2, 3 and the bias input 1 times the weights -3, -1, 2 and the bias 1 give the products -3, 2, 6 and 1, their sum is z = 6, ReLU gives y hat = 6, and the squared error against the target 0 gives L = 36. The backward row runs right to left: factor 1, 2 times (y hat minus y), is 12, factor 2, the ReLU derivative at z > 0, is 1, and factor 3, the sum, is 1, so an upstream gradient of 12 reaches the parameters, where factor 4, the input, gives the gradients 12 times 1 = 12, 12 times -2 = -24, 12 times 3 = 36 and 12 times 1 = 12 for the bias.](diagrams/01-single-neuron-backprop.svg)

*One neuron, there and back. The upper row calculates the loss. The lower row starts at the loss and works out one slope for each weight and for the bias. [Section 4](#4-the-backward-pass) goes through its four factors one at a time.*

<details>
<summary>In a hurry? The whole post in one minute</summary>

Reading the full post? Leave this closed, because it gives away the answers.

- **The gradient of one weight is a product of four local derivatives.** They belong to the squared error, the ReLU, the sum, and the product of input and weight.
- **All parameters share the first three.** Their product is the upstream gradient, here 12. Only the last factor differs: it is the input of that weight, and 1 for the bias.
- **The four gradients are 12, $-24$, 36 and 12.** A central difference agrees to within $10^{-9}$.
- **Each step multiplies the loss by 0.49** at a learning rate of 0.01, so it falls from 36 to 17.64 and on towards zero.
- **The factor depends on the learning rate and the inputs.** Above a learning rate of $1/30$, a step passes the target.
- **A step that is too long can switch the ReLU off.** Then every gradient is zero and learning stops. If the target is 0, the loss is 0 as well, and it looks like a success.

**Have ten minutes?** Read [Section 4](#4-the-backward-pass) for the four factors, and [Section 6](#6-one-gradient-descent-step) for the step.

</details>

> **Before you start.**
>
> **Prerequisites:** [Post 10 - Derivatives, partial derivatives, and gradients](nn-010), [Post 11 - The chain rule](nn-011).
>
> **Safe to skip?** Yes, if you can write $\partial L / \partial w_i$ for a ReLU neuron with a squared error as a product of local derivatives, say which of them every parameter shares, and predict the loss after one step of gradient descent.
>
> **After reading, you will be able to:**
>
> - Identify the four chain-rule factors in the backward pass of a single neuron.
> - Compute by hand the gradient of a squared-error loss with respect to each weight and the bias of a three-input ReLU neuron.
> - Run a 200-iteration gradient-descent loop on one neuron and predict how fast its loss falls towards zero.

---

## 1. The question: what does the chain rule look like on the smallest network?

Dinner is over, and the bill is on the table: one fish at 20 euros, three soups at 6 euros each, and a cover charge of 4 euros. Two empty bottles went back, and their deposit of 1 euro each comes off. That makes 40 euros. The house adds 10 percent for service, so you pay 44.

"The soup was too dear," says somebody. What if it had cost one euro more? Three soups add 3 euros to the sum, and the service turns them into 3.30. A deposit one euro *higher* would have saved you 2.20, because two bottles went back.

Nobody has to add up the bill four times for this. An extra euro in the sum costs 1.10 at the end, whichever line it comes from. You work that out once, and then ask of each line how often its price was counted.

A neuron writes the same kind of bill. The inputs are the numbers of items, the weights are the prices, and the bias is the cover charge. In place of the service there is a ReLU and a loss. The question is: **which local derivatives multiply to give the gradient of the loss with respect to each parameter, and what do they come to?**

[Post 11](nn-011) supplied the chain rule. Now we use it once with numbers all the way. The aim is not a useful model, but a recipe that the rest of Part V can extend.

## 2. The setup

Our neuron has three inputs:

| Quantity | Symbol | Value |
|---|---|---|
| Inputs | $x_1, x_2, x_3$ | 1, $-2$, 3 |
| Weights | $w_1, w_2, w_3$ | $-3$, $-1$, 2 |
| Bias | $b$ | 1 |
| Target output | $y$ | 0 |

As in [post 01](nn-001), the mathematics counts from 1 and the code from 0, so `inputs[0]` holds $x_1$. The forward pass is three formulas:

$$z = x_1 w_1 + x_2 w_2 + x_3 w_3 + b$$

$$\hat{y} = \text{ReLU}(z) = \max(0, z)$$

$$L = (\hat{y} - y)^2$$

Here $z$ is the weighted sum plus the bias, also called the **pre-activation**, and $\hat{y}$ is the output of the neuron. In [post 08](nn-008), $\hat{y}$ was a predicted probability. Here it is an ordinary number, and so is the target $y$. The squared error suits such a target, and its derivative is one line. Averaged over a batch, it is the mean squared error of our [California housing project](nn-p04).

The inputs and the target are data, and we treat them as constants. Gradient descent may move only the parameters, the three weights and the bias. So we are looking for four partial derivatives, which together form the gradient $\nabla L$ of [post 10](nn-010).

## 3. The forward pass, by hand

We put the numbers in:

$$z = (1)(-3) + (-2)(-1) + (3)(2) + 1 = -3 + 2 + 6 + 1 = 6$$

$$\hat{y} = \text{ReLU}(6) = 6, \qquad L = (6 - 0)^2 = 36$$

The neuron should say 0 and says 6. Keep the two values on the way, $z$ and $\hat{y}$. The backward pass needs both.

## 4. The backward pass

Four functions lie between $w_1$ and the loss: a product, a sum, the ReLU and the squared error. So the chain rule gives four factors. We write them from the loss to the weight:

$$\frac{\partial L}{\partial w_1} = \underbrace{\frac{\partial L}{\partial \hat{y}}}_{\text{factor 1}} \cdot \underbrace{\frac{\partial \hat{y}}{\partial z}}_{\text{factor 2}} \cdot \underbrace{\frac{\partial z}{\partial (x_1 w_1)}}_{\text{factor 3}} \cdot \underbrace{\frac{\partial (x_1 w_1)}{\partial w_1}}_{\text{factor 4}}$$

Each factor is a **local derivative**: the slope of one function with respect to its own input, at the value from the forward pass.

- **Factor 1, the squared error.** The slope of $(\hat{y} - y)^2$ is $2(\hat{y} - y)$, which is $2 \cdot (6 - 0) = 12$.
- **Factor 2, the ReLU.** Since $z$ is positive, the slope is 1 ([post 10](nn-010), section 3.1).
- **Factor 3, the sum.** The other terms stand still, so $z$ changes by exactly as much as the term $x_1 w_1$ does. The slope is 1.
- **Factor 4, the product.** The input $x_1$ is a constant here, so the slope of $x_1 w_1$ with respect to $w_1$ is $x_1$, which is 1.

Now we multiply all four:

$$\frac{\partial L}{\partial w_1} = 12 \cdot 1 \cdot 1 \cdot 1 = 12$$

This is a rate, not a change. If we raise $w_1$ by 0.001, the loss rises by about 0.012.

### 4.1. The pattern is clearer than the formula

Which of the four factors would be different for another weight? **Only factor 4.** The first three are the same for all four parameters, like the service on every line of the bill. Their product is the **upstream gradient**, the gradient that arrives from the side of the loss. Here it is 12. Because factor 3 is 1, it equals $\partial L / \partial z$.

For a weight, factor 4 is its input. The bias is added to $z$ directly and multiplied by nothing, so its factor is 1:

$$\frac{\partial L}{\partial w_i} = \frac{\partial L}{\partial z} \cdot x_i, \qquad \frac{\partial L}{\partial b} = \frac{\partial L}{\partial z}$$

**The gradient of a weight is the upstream gradient times the input of that weight.** Larger networks use the same sentence, with vectors and matrices in place of single numbers. From [post 16](nn-016) on, the code calls the upstream gradient `dvalues`.

> **Watch out.** Do not take the upstream gradient for the loss. The loss is a value, 36 here. The upstream gradient is a slope, 12 here, and it is the one that multiplies the inputs.

> **Predict first.** We change only the third weight, $w_3$, from 2 to 3. The inputs, the other weights and the bias stay as they are. The gradient of the *first* weight was 12. What is it now?
>
> - **A.** 12, because its own input $x_1$ has not changed
> - **B.** 18
> - **C.** 13, because one weight went up by 1

<details>
<summary>Check your prediction</summary>

**B.** The third term is now 9 instead of 6, so $z$ is 9. The upstream gradient becomes $2 \cdot 9 = 18$, and with an input of 1 so does the gradient of $w_1$. Answer A sees factor 4 and forgets factor 1, which depends on the output and through it on every weight. On the bill, the service was a fixed 10 percent. Here the shared factor changes with the numbers.

</details>

### 4.2. When the ReLU is off

Factor 2 is 1 only because $z$ is positive. For a negative $z$, the ReLU returns 0 and its slope is 0. The upstream gradient is then 0, however large the loss is. All four gradients vanish, and no parameter moves.

With the weights $(-3, -1, -2)$, for example, $z$ is $-6$ and the output is 0. Against a target of 1 the loss is 1, and after 200 updates it is still 1. No learning rate helps, because each one is multiplied by zero.

> **Good to know.** In [post 06](nn-006), a neuron was dead when it was off for *every* sample. We have only one sample here, so one negative $z$ is enough. At exactly $z = 0$ our code uses a slope of 0, as everywhere in this series.

## 5. All four gradients

With this rule, the rest is quick:

| Parameter | Upstream gradient (factors 1 to 3) | Factor 4 | Gradient |
|:---:|:---:|:---:|:---:|
| $w_1$ | 12 | 1 | **12** |
| $w_2$ | 12 | $-2$ | $\mathbf{-24}$ |
| $w_3$ | 12 | 3 | **36** |
| $b$ | 12 | 1 | **12** |

So $\nabla L = (12, -24, 36, 12)$.

**The signs make sense.** The output is too high, so $z$ has to come down. The weight $w_2$ multiplies a negative input, like the deposit on the bill, so raising it lowers $z$. Its gradient is negative, and the update will *raise* it. The other three will be lowered.

**The sizes follow the inputs.** The input that is largest in size gives the gradient that is largest in size. A weight whose input is 0 gets a gradient of 0, because with that input it has no effect on the output.

## 6. One gradient-descent step

We use the update rule of [post 09](nn-009) with a learning rate of $\alpha = 0.01$. Each parameter moves against its gradient, for example $w_1$ to $-3 - 0.01 \cdot 12 = -3.12$. The figure shows all four, and what they do to $z$:

![On the left, the update new = old minus 0.01 times the gradient, row by row: w1 from -3 with gradient 12 to -3.12, w2 from -1 with gradient -24 to -0.76, w3 from 2 with gradient 36 to 1.64, and the bias from 1 with gradient 12 to 0.88, with a note that the negative gradient of w2 raises it. On the right, a table of the terms of z before and after the step: -3 to -3.12, 2 to 1.52, 6 to 4.92 and 1 to 0.88, changes -0.12, -0.48, -1.08 and -0.12. Their sum z goes from 6 to 4.20, 0.7 times 6, and the loss L = z squared from 36 to 17.64, 0.49 times 36.](diagrams/02-one-step.svg)

*Every term of $z$ falls, also the one whose weight goes up. The input counts twice: it makes the step longer, and then multiplies it on the way into $z$. So the third term falls nine times as far as the first.*

One step has brought $z$ from 6 to 4.20 and the loss from 36 to $4.20^2 = 17.64$, which is 49 percent. That is no coincidence. Write $g$ for the upstream gradient. The update subtracts $\alpha g x_i$ from each weight and $\alpha g$ from the bias. So the next pre-activation is

$$z_{\text{new}} = \sum_i x_i (w_i - \alpha g x_i) + (b - \alpha g) = z - \alpha g \bigl(x_1^2 + x_2^2 + x_3^2 + 1\bigr)$$

The bracket is $1 + 4 + 9 + 1 = 15$, the squared inputs plus 1 for the bias. While $z$ is positive and the target is 0, the upstream gradient is $g = 2z$. Therefore

$$z_{\text{new}} = z \,(1 - 2 \alpha \cdot 15) = z\,(1 - 0.3) = 0.7\,z$$

Each step multiplies $z$ by 0.7, and the loss, which is $z^2$, by $0.7^2 = 0.49$. After $t$ steps,

$$z_t = 6 \cdot 0.7^{\,t}, \qquad L_t = 36 \cdot 0.49^{\,t}$$

The loss goes 36, 17.64, 8.6436, 4.2354, and so on. The factor depends on the learning rate and on the inputs, and not on the weights.

> **Predict first.** Somebody records the same inputs in a unit half as large, so they become $(2, -4, 6)$. The weights are halved to match, and $z$ is still 6. The learning rate stays at 0.01. Where does $z$ land after one step?
>
> - **A.** Below zero
> - **B.** At 4.20 again, because $z$, the loss and the upstream gradient are the same
> - **C.** At 2.40, because the inputs are twice as large

<details>
<summary>Check your prediction</summary>

**A.** The bracket holds *squared* inputs, and is now $4 + 16 + 36 + 1 = 57$. So $z$ falls by $0.01 \cdot 12 \cdot 57 = 6.84$, to $-0.84$. Answer B is right about the start and wrong about the step. A learning rate that suited the old unit is too large for the new one.

</details>

### 6.1. Why the loss approaches zero but never exactly reaches it

The nearer the output is to the target, the smaller the upstream gradient, and the smaller the next step. At our learning rate, and in exact arithmetic, the loss never arrives. On a computer, two things look like an arrival.

**The first is only the display.** With four decimal places, the loss prints as `0.0000` from iteration 19 on. At iteration 20 it is really $2.3 \times 10^{-5}$, and the gradients are not zero.

**The second is real.** In our `float64` run, the loss becomes exactly `0.0` at iteration 113 (the number may differ on your machine). Here $z$ is a sum of four terms of ordinary size, and such a sum cannot resolve a result far below $10^{-16}$. This is the rounding error of [post 10](nn-010), section 6.1. In the end the four terms cancel exactly, and from then on every gradient is zero.

![A chart of the loss of the 200-iteration loop against the iteration, 0 to 120, on a log axis. The run lies on the dashed straight line 36 times 0.49 to the t from 36 at iteration 0, crosses the dotted line at 5 times 10 to the -5 below which the loss prints as 0.0000 at iteration 19, leaves the straight line in steps near 10 to the -30 from about iteration 100, and is exactly 0.0 from iteration 113, marked by a dotted vertical line. A table lists what the loop prints at iterations 0, 16, 20, 100 and 120: 36.0000, 0.0004, 0.0000, 0.0000 and 0.0000, against the values 36, 3.976 times 10 to the -4, 2.292 times 10 to the -5, 3.155 times 10 to the -30 and 0.](diagrams/03-loss-decay.svg)

*On an axis of powers of ten, a constant factor per step is a straight line. The run follows it until rounding takes over.*

### 6.2. When one step is too long

If 0.01 works, why not take larger steps? For a general target, the upstream gradient is $g = 2(z - y)$ while $z$ is positive. The same steps then give

$$z_{\text{new}} - y = (z - y)(1 - 30\alpha)$$

Each step multiplies the *gap* between output and target. Above $\alpha = 1/30$ the factor is negative, and the step passes the target.

> **Predict first.** We set the target to 1, so the gap at the start is 5. One run uses a learning rate of 0.035, where the factor is $-0.05$. Another uses 0.05, where it is $-0.5$. Which run reaches the target in the end?
>
> - **A.** Both, because the gap shrinks in size at every step
> - **B.** Only the one with 0.035
> - **C.** Neither, because both pass the target

<details>
<summary>Check your prediction</summary>

**B.** With 0.035 the gap becomes $-0.25$, so $z$ is 0.75. That is still positive, and the next steps close the gap. With 0.05 the gap becomes $-2.5$, so $z$ is $-1.5$. The ReLU is off, the gradients are zero, and the loss stays at 1. Answer A would be right for a neuron without the ReLU. The formula holds only while $z$ is positive.

</details>

[`what_can_go_wrong.py`](codebox) runs 200 updates at several learning rates, for the target 0 of this post and for the target 1:

| $\alpha$ | Target 0: $z$ after one step | Loss at the end | Target 1: $z$ after one step | Loss at the end |
|:---:|:---:|:---:|:---:|:---:|
| 0.01 | 4.20 | 0 | 4.50 | about 0 |
| 0.035 | $-0.30$ | 0 | 0.75 | 0 |
| 0.05 | $-3.00$ | 0 | $-1.50$ | **1** |
| 1 | $-174.00$ | 0 | $-144.00$ | **1** |

Look at the first column of losses. Only the zero in the first row was reached by learning. A learning rate of 1 throws $z$ to $-174$ and gets a perfect loss after a single step. But the neuron has only been switched off. It returns 0, which happens to be the target, and with this input it can learn nothing more.

> **Tip.** When a loss drops to exactly zero, or stops moving, print $z$ and the gradients next to it. A negative $z$ together with gradients of zero means that the ReLU is off, whatever the loss says.

## 7. Why "back" propagation

The backward pass starts at the loss, at the right end of the forward chain, and walks left. It carries a running gradient and multiplies it by the local derivative of each function that it passes:

```text
Loss  <-  ReLU  <-  Sum  <-  Multiply  <-  Weights
 12       x 1       x 1      x x_i
```

Factors 1 to 3 are multiplied once and then reused for every parameter. That is why we start at the loss, and it is the "back" in backpropagation.

We stop at the weights, because they are what we want to update. A layer in a network also passes $\partial L / \partial x$, the gradient of its inputs, back to the layer before it ([post 15](nn-015)).

## 8. Make it run: the hand calculation and the 200-iteration loop

[`by_hand.py`](codebox) does Sections 3 to 6, [`training_loop.py`](codebox) runs the 200 iterations, and [`what_can_go_wrong.py`](codebox) makes the mistakes on purpose. Nothing in them is random, and each takes about a second.

### 8.1. The four gradients, computed and measured

The backward pass is one short function. It takes the two values that we kept, $z$ and $\hat{y}$:

```python
def backward(z, yhat, inputs, target):
    """The chain rule, right to left. Returns (upstream, dweights, dbias)."""
    dloss_dyhat = 2.0 * (yhat - target)       # factor 1: squared error
    dyhat_dz = 1.0 if z > 0 else 0.0          # factor 2: ReLU
    dz_dterm = 1.0                            # factor 3: a sum passes the gradient to each term
    upstream = dloss_dyhat * dyhat_dz * dz_dterm
    dweights = upstream * inputs              # factor 4 for weight i is the input x_i
    dbias = upstream * 1.0                    # factor 4 for the bias is 1
    return upstream, dweights, dbias
```

The `d` in `dweights` stands for "gradient of the loss with respect to". `upstream * inputs` is one number times an array, so all three weight gradients appear at once.

A wrong derivation can still give plausible numbers, so we also *measure*, with the central difference of [post 10](nn-010) on one parameter at a time. It needs only forward passes, and knows nothing about our four factors:

```text
== The same four numbers measured: central difference, h = 1e-5
dL/dw_1  chain rule   12.0   central difference   12.000000000
dL/dw_2  chain rule  -24.0   central difference  -24.000000000
dL/dw_3  chain rule   36.0   central difference   36.000000001
dL/db    chain rule   12.0   central difference   12.000000000
largest gap between the two columns: 7.7e-10
```

They agree to within $10^{-9}$. The measurement took eight forward passes for four parameters, and the chain rule took one forward and one backward pass.

> **Find the mistake.** A colleague writes the last line of the backward pass as `dbias = upstream * inputs[0]`, "because every gradient is the upstream gradient times an input". The check on our neuron gives 12 for the formula and 12.000000000 for the measurement. "Nine decimals," says the colleague. "The line is correct." What is wrong with that?

<details>
<summary>Show the mistake</summary>

**The test cannot see the error.** The bias has no input. Its factor is 1, and `inputs[0]` happens to be 1 as well. With `inputs[1]` the line would give $-24$, and with `inputs[2]` 36, where the measurement says 12. Test with inputs that all differ from 1. No error message will help here, because the update runs with a wrong number too.

</details>

### 8.2. The training loop

[`training_loop.py`](codebox) repeats three stages 200 times: forward to compute, backward to differentiate, update to descend. The training loops of the later posts have the same three stages in the same order.

> **Watch out.** Take the slopes at the $z$ and $\hat{y}$ of the *current* parameters. If you compute the upstream gradient once before the loop and reuse it, only the first update is right. After that, each step uses a slope from a place that the neuron has already left.

The loss falls as Section 6 predicted. Up to iteration 60, every printed value agrees with $36 \cdot 0.49^{\,t}$ in all its digits. Then rounding begins to show.

<details>
<summary>Show the script's output</summary>

Each line of the output shows the loss before the update of that iteration.

```text
iter   0  loss = 36.0000   (exactly 3.600e+01)
iter   4  loss = 2.0753   (exactly 2.075e+00)
iter   8  loss = 0.1196   (exactly 1.196e-01)
iter  12  loss = 0.0069   (exactly 6.897e-03)
iter  16  loss = 0.0004   (exactly 3.976e-04)
iter  20  loss = 0.0000   (exactly 2.292e-05)
iter  40  loss = 0.0000   (exactly 1.459e-11)   z = 3.820e-06
iter  60  loss = 0.0000   (exactly 9.291e-18)   z = 3.048e-09
iter  80  loss = 0.0000   (exactly 5.916e-24)   z = 2.432e-12
iter 100  loss = 0.0000   (exactly 3.155e-30)   z = 1.776e-15
iter 120  loss = 0.0000   (exactly 0.000e+00)   z = 0.000e+00
iter 199  loss = 0.0000   (exactly 0.000e+00)   z = 0.000e+00
first iteration with a loss of exactly 0.0: 113
final weights = [-3.4 -0.2  0.8]
final bias    = 0.600000
final z       = 0.000e+00
```

</details>

## Case file: no salt tonight

The road service below is invented, and so are its numbers. The rules that you need come from this post.

In a mountain town, a single ReLU neuron plans how many tonnes of road salt to load for the night. Three sensor readings go in, and the ReLU keeps the plan from being negative. In the morning the crew reports what was really needed, and the neuron takes one step of gradient descent on the squared error. On Monday, somebody raised the learning rate from 0.02 to 0.2, "so that it learns faster".

| Night | $z$ | Plan, tonnes | Needed, tonnes | Gradients of the three weights, then of the bias |
|---|:---:|:---:|:---:|---|
| Monday | 18 | 18 | 10 | 32, $-16$, 16, 16 |
| Tuesday | $-4.2$ | 0 | 11 | all 0 |
| Wednesday | $-3.9$ | 0 | 12 | all 0 |

Since Tuesday the driver has loaded without the neuron, so the roads are safe. The readings were much the same on all three nights. You are asked to find out what is wrong.

> **Case question 1.** The log says: "All gradients are zero since Tuesday. Training complete." What do the zeros tell you?
>
> - **A.** The plans now fit what is needed, so there is nothing left to correct
> - **B.** All three sensors send 0, because a weight with an input of 0 has a gradient of 0
> - **C.** The error does not get past the ReLU

<details>
<summary>Check your answer</summary>

**C.** On Tuesday, factor 1 was $2(0 - 11) = -22$, so there was plenty to learn from. But $z$ is negative, factor 2 is 0, and nothing arrives at the parameters. Answer A does not fit the table: the plans are 0, and 11 and 12 tonnes were needed. Answer B would explain the three weights, but not the bias, which has no input.

</details>

> **Case question 2.** Which repair do you sign?
>
> - **A.** Raise the bias until $z$ is positive on readings like these, and go back to a learning rate of 0.02
> - **B.** Go back to 0.02, and give the neuron a few more nights
> - **C.** Multiply the loss by 100, so that small gradients count

<details>
<summary>Check your answer</summary>

**A.** With a positive $z$ the ReLU has a slope of 1, and the error reaches the parameters again. Answer B takes away the cause and leaves the damage: while $z$ stays negative, every step is 0.02 times zero. Only very different readings could wake the neuron up. In answer C, factor 1 grows a hundredfold and is still multiplied by 0.

</details>

<details>
<summary>Close the case</summary>

Monday's gradients tell the story. The bias gradient, 16, is the upstream gradient. Divide the other three by it, and you have the inputs: 2, $-1$ and 1. The squared inputs plus 1 make 7, so the step lowered $z$ by $0.2 \cdot 16 \cdot 7 = 22.4$, from 18 to $-4.4$. At 0.02 it would have gone to 15.76, a little closer to the 10. You sign the repair, ask for $z$ in the log, and add a warning for nights on which all four gradients are zero.

</details>

## Common pitfalls

A last look at the traps, each of which you have now met:

1. Multiplying the gradient of the bias by an input. A test with an input of 1 does not notice it.
2. Reusing slopes from an earlier forward pass, after the parameters have moved.
3. Choosing a learning rate that suits other inputs. The safe size depends on their squares.
4. Reading a loss of zero, or a gradient of zero, as success without looking at $z$.

## Further reading

- Goodfellow, I., Bengio, Y., and Courville, A., *[Deep Learning](https://www.deeplearningbook.org/contents/mlp.html)*, section 6.5 (MIT Press, 2016). Backpropagation and other ways of computing derivatives.
- Kinsley, H. and Kukieła, D., *[Neural Networks from Scratch in Python](https://nnfs.io/)*, chapter 9 (2020).
- Linnainmaa, S., *["The Representation of the Cumulative Rounding Error of an Algorithm as a Taylor Expansion of the Local Rounding Errors"](https://people.idsia.ch/~juergen/linnainmaa1970thesis.pdf)* (Master's thesis, University of Helsinki, 1970).
- Rumelhart, D., Hinton, G., and Williams, R., *["Learning Representations by Back-Propagating Errors"](https://doi.org/10.1038/323533a0)* (Nature, 1986).
- Werbos, P. J., *["Beyond Regression: New Tools for Prediction and Analysis in the Behavioral Sciences"](https://gwern.net/doc/ai/nn/1974-werbos.pdf)* (PhD thesis, Harvard University, 1974).

## What to read next

- **[Post 13 - Backpropagation through a layer of neurons](nn-013):** the same recipe for several neurons that share one set of inputs.
- **[Post 16 - Coding backpropagation](nn-016):** the upstream gradient becomes `dvalues`, and the recipe becomes a `backward` method on `Layer_Dense`.
