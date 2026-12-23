# 11 - The chain rule

> **TL;DR.** A weight in the first layer reaches the loss only by way of everything behind it: a ReLU, a second layer, a softmax. The rules of post 10 stop at the first bracket. In this post we learn the rule that gets through, and send it through a whole network. Two things are easy to get wrong: the point at which each slope is taken, and the order in which tables of slopes are multiplied.

![Two rows. Forward, left to right: x = 1 enters h(x) = 3x + 1, giving u = 4, which enters g(u) = u squared, giving v = 16, which enters f(v) = 2v cubed, giving y = 8,192. Backward, right to left: starting from 1, the arrows multiply by f prime at v = 16, which is 1,536, then by g prime at u = 4, which is 8, then by h prime at x = 1, which is 3, giving dy/dv = 1,536, dy/du = 12,288 and dy/dx = 36,864, the value a central difference through the whole chain also gives.](diagrams/01-chain-rule.svg)

*Three functions in a row, each fed by the one before it. The upper row calculates values, and the lower row slopes. A **local slope** belongs to one function alone. [Section 5](#5-the-extended-chain-rule) works through the numbers.*

<details>
<summary>In a hurry? The whole post in one minute</summary>

Reading the full post? Leave this closed, because it gives away the answers.

- **Functions in a row: multiply their slopes.** For $y = f(g(x))$ the derivative is $f'(g(x)) \cdot g'(x)$.
- **Take each slope at the value that its own function received.** For $3(2x^2)^5$ at $x = 1$ this gives 960. The outer slope taken at $x$ gives 60.
- **Several paths: add them.** Along one path the slopes multiply. A variable that reaches the output along two paths gets the sum of both products.
- **A weight gets one factor for each function from its own layer to the loss.** In our two-layer classifier, that is four for the first layer and two for the second.
- **Start at the loss.** All the gradients share their first factor, and the running product stays a single row. For our small network it takes 36 multiplications instead of 126.
- **It agrees with the measurement.** The product of four measured tables matches the slope through the whole network to within $6.0 \times 10^{-11}$.

**Have ten minutes?** Read [Section 2](#2-the-rule-formally) for the rule, and [Section 6](#6-the-chain-rule-applied-to-a-neural-network) for the network.

</details>

> **Before you start.**
>
> **Prerequisites:** [Post 10 - Derivatives, partial derivatives, and gradients](nn-010).
>
> **Safe to skip?** Yes, if you can differentiate $(3x + 2)^4$ without expanding it, say at which value each factor is evaluated, and write the gradient for a first-layer weight of a two-layer network as a product with one derivative per function.
>
> **After reading, you will be able to:**
>
> - State the chain rule in one sentence, including the point at which each local derivative is evaluated.
> - Apply the chain rule to a polynomial composition without expanding it.
> - Identify the local derivative of each function in a small neural-network composition.
> - Predict how many local-derivative factors appear in the gradient for a weight in any given layer.
> - Check a chain-rule result against a central difference taken through the whole composition.

---

## 1. The question: how is a derivative computed when it is buried several functions deep?

You turn the crank of an old ice-cream machine a little, and the paddle in the tub turns much further. How much further? You look at one pair of gear wheels at a time. In the first pair, a wheel turns 3 times as far as the crank. In the second, the paddle turns 2 times as far as that wheel.

So the paddle turns 6 times as far as the crank, and not 5, because the second pair doubles whatever arrives. And you never had to look at both pairs at once.

Now imagine that the wheels of the second pair are not round, so that their ratio changes as they turn. Then you also have to know how *that* pair is standing at the moment.

A neural network is such a machine, a **composition of functions**: the output of one is the input of the next. For one sample $\mathbf{x}$ with the true label $y$, the classifier of [post 07](nn-007) and the cross-entropy (CE) of [post 08](nn-008) make this expression:

$$L = \text{CE}\Bigl(\text{softmax}\bigl(\text{ReLU}(\mathbf{x}\mathbf{W}_1 + \mathbf{b}_1)\,\mathbf{W}_2 + \mathbf{b}_2\bigr),\ y\Bigr)$$

How does $L$, on the outside, change when an entry of $\mathbf{W}_1$, deep inside, is nudged? The power rule and the sum rule of [post 10](nn-010) do not reach into a bracket. The rule for functions inside functions is the **chain rule**.

> **Good to know.** The rule is far older than neural networks. What they needed was a good order in which to apply it, from the output back. Linnainmaa (1970) and Werbos (1974) described it, and Rumelhart, Hinton and Williams (1986) made it widely known as **backpropagation**.

## 2. The rule, formally

We begin with two functions. Let $y$ depend on $z$, and $z$ on $x$:

$$y = f(z) \quad \text{with} \quad z = g(x), \qquad \text{so} \quad y = f(g(x))$$

Here $g$ is the **inner function**, which is applied first. The **outer function** $f$ receives what $g$ returned. The slope of one function with respect to its own input is its **local derivative**, or local slope.

> **Predict first.** At $x = 2$, the slope of $g$ is 3. At the same input 2, the slope of $f$ is 4. What is the slope of $f(g(x))$ at $x = 2$?
>
> - **A.** 12
> - **B.** 7
> - **C.** You cannot tell from these numbers

<details>
<summary>Check your prediction</summary>

**C.** The outer function never sees the 2. It sees $g(2)$, and you do not know what that is. Suppose $g(2) = 5$, and the slope of $f$ at 5 is 10. Then the slope is $10 \cdot 3 = 30$. Answer A multiplies, which is right, but it reads the second pair of wheels at the position of the crank.

</details>

In symbols: a derivative is a rate, so a small nudge $\Delta x$ changes $z$ by about $g'(x)\,\Delta x$. That change is itself a small nudge to the input of $f$:

$$\Delta y \approx f'(z)\,\Delta z \approx f'(z)\,g'(x)\,\Delta x$$

Divide by $\Delta x$, and let the nudge shrink to zero. If both functions have a slope at these points, what remains is the chain rule:

$$\frac{dy}{dx} = \frac{dy}{dz} \cdot \frac{dz}{dx} = f'(z) \cdot g'(x) = f'(g(x)) \cdot g'(x)$$

In one sentence: **the derivative of a composition is the derivative of the outer function, evaluated at the value the inner function produced, times the derivative of the inner function.**

> **Good to know.** The $dz$ seems to cancel as in a fraction. That helps you to remember the rule, but it is no proof. A full proof also treats the case in which $z$ does not change although $x$ does (Strang, section 4.1).

### 2.1. A first example

Take $y = (2x + 1)^2$. Inside is $g(x) = 2x + 1$, with $g'(x) = 2$. Outside is $f(z) = z^2$, with $f'(z) = 2z$. So

$$\frac{dy}{dx} = f'(g(x)) \cdot g'(x) = 2(2x + 1) \cdot 2 = 8x + 4$$

At $x = 1.5$ the inner value is 4, and the slope is $8 \cdot 2 = 16$, as [post 10](nn-010) measured. The tempting answer $2(2x + 1) = 8$ is only half of that, because it is the outer factor alone.

### 2.2. What the chain rule is *not*

**It is not the product rule.** In $(2x + 1)^2$, one function is applied to the result of another. In $x^2 \cdot (2x + 1)$, two functions of the same $x$ are multiplied. The derivative of such a product $f(x) \cdot g(x)$ is a sum of two terms: $f'(x)\,g(x) + f(x)\,g'(x)$.

**It is not limited to one variable.** [Section 5.1](#51-the-same-rule-with-partial-derivatives) has the form with partial derivatives.

## 3. A non-network example: distance, time, and fuel

A car drives at a constant speed and uses fuel at a constant rate:

| Quantity | Symbol | Relationship |
|---|:---:|---|
| Time in hours | $x$ | we choose it |
| Distance in km | $z = 60x$ | 60 km per hour |
| Fuel in litres | $y = z / 30$ | 1 litre per 30 km |

How much fuel does it use per hour? The formula for $y$ does not mention time, which acts on the fuel only through the distance:

$$\frac{dy}{dx} = \frac{dy}{dz} \cdot \frac{dz}{dx} = \frac{1}{30} \cdot 60 = 2 \quad \text{litres per hour}$$

The units fit too: litres per km, times km per hour, gives litres per hour.

## 4. A polynomial example

What is the derivative of $3(2x^2)^5$? We take three steps.

**Step 1. Split it.** The inner function is $g(x) = 2x^2$, and the outer one is $f(z) = 3z^5$.

**Step 2. Differentiate each one alone,** with the power rule:

$$g'(x) = 4x, \qquad f'(z) = 15 z^4$$

**Step 3. Multiply, with the outer derivative taken at the inner value:**

$$\frac{d}{dx}\bigl[3(2x^2)^5\bigr] = f'(g(x)) \cdot g'(x) = 15 (2x^2)^4 \cdot 4x = 15 \cdot 16 x^8 \cdot 4x = 960 x^9$$

Expanding first gives the same: $3(2x^2)^5 = 96x^{10}$, and the power rule turns that into $960x^9$.

![Three cards work the derivative of 3 times (2x squared) to the fifth. Split it: g(x) = 2x squared, f(z) = 3z to the fifth. Differentiate each: g prime (x) = 4x, f prime (z) = 15z to the fourth. Multiply, with f prime at z = g(x): 960x to the ninth, which at x = 1 is f prime (2) times g prime (1) = 240 times 4 = 960. Beside them, the curve near x = 1 with its tangent of slope 960 at the point (1, 96), and an almost flat line of slope 60, f prime (1) times g prime (1).](diagrams/03-three-step-pattern.svg)

*The three steps, and the curve near $x = 1$ with its tangent. The nearly flat line belongs to the mistake below.*

> **Watch out.** At $x = 1$, the outer function receives $z = 2$, so the right factors are $f'(2) = 240$ and $g'(1) = 4$. Take both at $x$ instead, and you get $15 \cdot 4 = 60$, too small by a factor of 16.

## 5. The extended chain rule

With three functions, $y = f(g(h(x)))$, there is one more factor:

$$\frac{dy}{dx} = f'\bigl(g(h(x))\bigr) \cdot g'\bigl(h(x)\bigr) \cdot h'(x)$$

The figure at the top shows this for $h(x) = 3x + 1$, $g(u) = u^2$ and $f(v) = 2v^3$ at $x = 1$. Walking forward, the functions receive 1, 4 and 16. We take each slope at that value: $h'(1) = 3$, $g'(4) = 8$ and $f'(16) = 6 \cdot 16^2 = 1{,}536$. Their product is $36{,}864$. Expanding first gives the same: $y = 2(3x + 1)^6$, and $36(3x + 1)^5 = 36{,}864$ at $x = 1$.

In the same way, $n$ functions give $n$ factors, so a deeper network has a longer product.

### 5.1. The same rule with partial derivatives

What if there are two ways from $x$ to the output? Let $L = u + v$, with $u = 2x$ and $v = x^2$. A nudge in $x$ travels along both paths at once. Each path is a chain of its own, and the results are added:

$$\frac{\partial L}{\partial x} = \frac{\partial L}{\partial u} \cdot \frac{\partial u}{\partial x} + \frac{\partial L}{\partial v} \cdot \frac{\partial v}{\partial x} = 1 \cdot 2 + 1 \cdot 2x = 2 + 2x$$

At $x = 3$, the paths contribute 2 and 6, and the slope is 8. Differentiating $2x + x^2$ directly gives the same. In short: **multiply along a path, and add over the paths.**

> **Watch out.** It is easy to follow one path and forget the others. In a network, a hidden activation usually feeds several neurons of the next layer. [Post 15](nn-015) adds up their contributions.

## 6. The chain rule, applied to a neural network

Back to our classifier, with one sample $\mathbf{x}$. Four functions stand between the input and the loss:

$$\mathbf{z}_1 = \mathbf{x}\mathbf{W}_1 + \mathbf{b}_1, \qquad \mathbf{a}_1 = \text{ReLU}(\mathbf{z}_1), \qquad \mathbf{z}_2 = \mathbf{a}_1\mathbf{W}_2 + \mathbf{b}_2, \qquad L = \text{CE}\bigl(\text{softmax}(\mathbf{z}_2),\ y\bigr)$$

Here $\mathbf{x}$, $\mathbf{z}$ and $\mathbf{a}$ are single rows of the batch matrices, and $L$ is one number. We count softmax and cross-entropy as one function, because [post 19](nn-019) will differentiate them together. Four functions give four factors:

$$\frac{\partial L}{\partial \mathbf{W}_1} = \frac{\partial L}{\partial \mathbf{z}_2} \cdot \frac{\partial \mathbf{z}_2}{\partial \mathbf{a}_1} \cdot \frac{\partial \mathbf{a}_1}{\partial \mathbf{z}_1} \cdot \frac{\partial \mathbf{z}_1}{\partial \mathbf{W}_1}$$

These functions take several numbers, so each factor is a table of partial derivatives, with one row per output and one column per input. Such a table is called a **Jacobian**, and the dots are matrix products ([post 02](nn-002)). For the network of [post 09](nn-009), with 2 inputs, 3 hidden neurons and 3 classes, the tables are:

| Factor | Its function | Shape | What it holds |
|---|---|:---:|---|
| $\partial L / \partial \mathbf{z}_2$ | softmax and cross-entropy | $(1, 3)$ | how the loss responds to each logit |
| $\partial \mathbf{z}_2 / \partial \mathbf{a}_1$ | second dense layer | $(3, 3)$ | the entries of $\mathbf{W}_2$, with rows and columns swapped |
| $\partial \mathbf{a}_1 / \partial \mathbf{z}_1$ | ReLU | $(3, 3)$ | the ReLU slope of each neuron, 1 or 0, on the diagonal |
| $\partial \mathbf{z}_1 / \partial \mathbf{W}_1$ | first dense layer | $(3, 6)$ | the inputs $\mathbf{x}$, and zeros |

The product has shape $(1, 6)$, with one number for each entry of $\mathbf{W}_1$, read row by row.

> **Predict first.** For one sample, the weighted sums of the hidden neurons are $\mathbf{z}_1 = (1.2, -1.6, 1.7)$. How many of the six entries of $\partial L / \partial \mathbf{W}_1$ must be zero, whatever the values of $\mathbf{W}_2$?
>
> - **A.** None, because every weight is part of the network
> - **B.** Two
> - **C.** Three

<details>
<summary>Check your prediction</summary>

**B.** The second neuron has a negative sum, so its ReLU slope is 0, and that factor stands in the product of both its weights. The zeros are no bug: a small nudge of these weights leaves the output of ReLU at 0. If this happens for every sample, the neuron is dead ([post 06](nn-006)).

</details>

Here is that sample with all its numbers. [Section 8.2](#82-the-four-factors-of-the-network-measured) says how they were measured.

![Forward, left to right: x = (1, minus 2) passes Dense 1 to give z1 = (1.2, minus 1.6, 1.7), ReLU to give a1 = (1.2, 0.0, 1.7), Dense 2 to give z2 = (minus 0.66, 1.39, 0.84), and softmax with cross-entropy to give L = 2.584; the second hidden neuron is outlined as switched off. Under each function, its measured table of local derivatives, with arrows running right to left: dL/dz2 of shape (1, 3) is minus 0.9245, 0.5863, 0.3383; dz2/da1 of shape (3, 3) holds the entries of W2; da1/dz1 of shape (3, 3) has 1, 0, 1 on its diagonal; dz1/dW1 of shape (3, 6) holds only the inputs 1 and minus 2 and zeros. Their product, reshaped to (2, 3), is minus 0.2255, 0, 1.15 and 0.451, 0, minus 2.3, with a zero middle column, and a central difference through the whole network agrees to 6.0 times 10 to the minus 11.](diagrams/02-chain-in-a-network.svg)

*Read the lower row from right to left, as the arrows do. The gradient at the bottom has the shape of $\mathbf{W}_1$, with one column per neuron.*

And the paths of Section 5.1? The first hidden activation, $a_{1,1}$, reaches the loss through three logits. The matrix product adds the three paths for us. With the first row of $\mathbf{W}_2$, which is $(0.3, -0.2, 0.5)$, it gives the slope of the loss for this activation:

$$\frac{\partial L}{\partial a_{1,1}} = -0.9245 \cdot 0.3 + 0.5863 \cdot (-0.2) + 0.3383 \cdot 0.5 \approx -0.2255$$

### 6.1. Counting the factors

How long the product gets depends on where the parameter enters: **one factor for the function that the parameter sits in, and one for every function after it, up to and including the loss.**

| Parameter | Functions from the parameter to the loss | Factors |
|---|---|:---:|
| $\mathbf{W}_1$ or $\mathbf{b}_1$ | dense 1, ReLU, dense 2, softmax with cross-entropy | 4 |
| $\mathbf{W}_2$ or $\mathbf{b}_2$ | dense 2, softmax with cross-entropy | 2 |

So $\partial L / \partial \mathbf{W}_2$ is $\partial L / \partial \mathbf{z}_2 \cdot \partial \mathbf{z}_2 / \partial \mathbf{W}_2$. For a bias, the last factor is taken with respect to the bias instead. Functions *before* the parameter add no factor. They only set the values at which the factors are taken.

Now let a network have $K$ dense layers, with an activation between any two neighbours, and softmax with cross-entropy at the end. Between a weight in layer $k$ and the loss stand its own dense layer, an activation and a dense layer for each of the $K - k$ later layers, and the loss function:

$$\text{factors for a weight in layer } k = 1 + 2(K - k) + 1 = 2(K - k) + 2$$

For $K = 2$ this gives 4 and 2, and for three layers 6, 4 and 2.

### 6.2. Why the product is taken from the loss end

The four tables stand in a fixed order, but we may begin at either end. The result is the same, and the work is not.

> **Predict first.** Multiplying an $(a, b)$ table by a $(b, c)$ table takes $a \cdot b \cdot c$ multiplications. Our tables have the shapes $(1, 3)$, $(3, 3)$, $(3, 3)$ and $(3, 6)$. Beginning on the right, with the weights, takes 126. How many does it take from the left, with the loss?
>
> - **A.** 126 as well, because the result is the same
> - **B.** 63
> - **C.** 36

<details>
<summary>Check your prediction</summary>

**C.** From the loss, the running product is always a single row: $9 + 9 + 18 = 36$. From the weights, it is a table with six columns, and only the last step makes it a row: $54 + 54 + 18 = 126$.

</details>

The row stays a row because $L$ is one number. The table from the other end has one column for each weight.

There is a second saving. The products for all four parameter arrays begin with $\partial L / \partial \mathbf{z}_2$, and those for $\mathbf{W}_1$ and $\mathbf{b}_1$ share their first three factors. A pass from the loss computes each shared part once, and everything further in reuses it. So one walk back serves all the parameters, where the numerical gradient of [post 10](nn-010) needs two evaluations of the network for each. **Backpropagation is the chain rule in an order that reuses the intermediate products.**

## 7. The pattern, in three steps

The three steps of [Section 4](#4-a-polynomial-example) work for a network too:

1. **Split it.** Read off the architecture: which functions, in which order.
2. **Differentiate each one alone.** Posts 12 to 19 do this.
3. **Multiply.** Posts [20](nn-020) and [21](nn-021) assemble the backward pass.

Step 2 is why a backward pass needs a forward pass first, which keeps its values: the local derivatives are taken there.

## 8. Make it run: the chain rule against finite differences

Now we measure, with the central difference of [post 10](nn-010) and its step $h = 10^{-5}$. [`chain_rule_checks.py`](codebox) checks the small functions, and [`network_chain.py`](codebox) the network. Neither uses random numbers.

### 8.1. Scalar chains

`chain_derivative` walks forward, records each local derivative at the value that its function receives, and then multiplies. For the polynomial of Section 4 at $x = 1$, the script prints:

```text
  local derivatives, outermost first: 240 * 4   (2 factors)
  chain rule 960.000000   central difference 960.000001   relative gap 1.2e-09
```

The central difference evaluates the whole expression at two nearby points. It uses none of our local derivatives, so it cannot repeat a mistake that we made in one of them. The other examples of Sections 2 to 5 agree as well.

> **Watch out.** The check can mislead at a corner. $\text{ReLU}(2x - 1)$ has one at $x = 0.5$, where ReLU receives exactly 0. With the convention of post 10, the chain rule gives $0 \cdot 2 = 0$. The central difference reaches over the corner and returns 1, the average of the slopes 0 and 2 on its two sides.

### 8.2. The four factors of the network, measured

For the network we use no formula for any local derivative. The script takes the sample $\mathbf{x} = (1, -2)$ with true class 0 and fixed weights, and measures each table on its own function, at the values that the forward pass delivered there. They are the tables in the figure of [Section 6](#6-the-chain-rule-applied-to-a-neural-network). The one for the loss equals the softmax output with 1 subtracted at the true class, as [post 19](nn-019) derives.

Then the script multiplies the four tables. Separately, it nudges each entry of $\mathbf{W}_1$ and calculates the whole loss again:

```text
product of the four factors, reshaped to the shape of W1:
[[-0.2255  0.0000  1.1500]
 [ 0.4510  0.0000 -2.3000]]
central difference through the whole network:
[[-0.2255  0.0000  1.1500]
 [ 0.4510  0.0000 -2.3000]]
largest gap between the two: 6.0e-11
```

The gap is about what the central differences themselves get wrong at this step size. The same check passes for $\mathbf{W}_2$ with two factors and for $\mathbf{b}_1$ with four.

<details>
<summary>Show the function that measures a table</summary>

```python
def local_derivatives(function, point, h=1e-5):
    """Table of d output_i / d input_j at point, one central difference per input."""
    point = np.asarray(point, dtype=np.float64)
    columns = []
    for j in range(point.size):
        step = np.zeros_like(point)
        step[j] = h                              # move input j only
        columns.append((function(point + step) - function(point - step)) / (2 * h))
    return np.stack(columns, axis=1)             # shape (n_outputs, n_inputs)
```

</details>

> **Find the mistake.** A colleague swaps the two tables in the middle. "Both are $(3, 3)$, so the result has the right shape. And the order of factors never matters: $240 \cdot 4$ is $4 \cdot 240$." The middle column of the result is now $-0.7825$ and $1.5649$. What is wrong with the argument?

<details>
<summary>Show the mistake</summary>

**Numbers may swap places, and tables may not.** The ReLU table now stands next to $\partial L / \partial \mathbf{z}_2$, so its zero erases the second *logit* and not the second hidden neuron. That is how a switched-off neuron gets a gradient. Swap the *last* two tables, and NumPy stops you, because $(3, 6)$ times $(3, 3)$ is not defined. With two square tables of the same size, no shape error warns you.

</details>

A lost factor can hide too. If the script leaves out the ReLU table, four of the six entries are still right, because the two active neurons have a ReLU slope of 1. Only the middle column is wrong, with $-0.7238$ and $1.4477$ where zeros belong.

> **Tip.** Compare every entry of a gradient, or the largest gap over all of them. In a single chain, divide the measured slope by yours. If one factor was lost, the ratio is that factor, often 2 or the value of an input.

Measuring every table is far too slow for training. Posts 13 to 15 replace the tables by short matrix expressions.

## Case file: two more turns

The canal lock below is invented, and so are its numbers. The rules that you need come from this post.

A lock keeper turns a crank, which lifts a paddle and lets water into the chamber. The water may rise by at most 1.5 mm per second, or it throws the boats about. For $t$ turns, with $t$ at least 1:

| Step | Formula |
|---|---|
| Opening $h$ of the paddle in cm, after one turn of slack | $h = 4t - 4$ |
| Flow $q$ in litres per second, through a V-shaped gap | $q = h^2 / 2$ |
| Rise $r$ of the water in mm per second | $r = q / 200$ |

Six turns are usual, and give $h = 20$, $q = 200$ and $r = 1$. A new instruction allows eight, with this note: "At six turns, the rate changes by $\frac{1}{200} \cdot 6 \cdot 4 = 0.12$ per turn. Two more turns make it 1.24, well below 1.5." You are asked to sign it.

> **Case question 1.** What is wrong with the 0.12?
>
> - **A.** The factor in the middle, which should be 20
> - **B.** The multiplication, because three steps in a row have to be added
> - **C.** The last factor, which should be less than 4, because the first turn does nothing

<details>
<summary>Check your answer</summary>

**A.** The slope of $h^2 / 2$ is $h$, taken at the value that this step receives. It receives 20 centimetres, and not 6 turns. So the rate is $\frac{1}{200} \cdot 20 \cdot 4 = 0.4$ per turn. Answer C mixes up value and slope: the slack lowers $h$, but each further turn still adds 4 centimetres.

</details>

> **Case question 2.** You repeat the estimate for eight turns with the right rate. How does the real speed at eight turns compare with it?
>
> - **A.** It is the same, because the chain rule is exact
> - **B.** The water rises faster than the estimate
> - **C.** The water rises more slowly

<details>
<summary>Check your answer</summary>

**B.** The estimate is $1 + 2 \cdot 0.4 = 1.8$. Eight turns really give $h = 28$, $q = 392$ and $r = 1.96$. The chain rule gives the exact slope *at six turns*. On the way to eight, the factor in the middle grows from 20 to 28. A slope speaks about small nudges, and two turns are not small here.

</details>

<details>
<summary>Close the case</summary>

You do not sign. Eight turns would exceed the limit, and even the corrected estimate says so. Seven turns give $h = 24$, $q = 288$ and $r = 1.44$, just below 1.5, so the instruction may allow seven whole turns.

</details>

## Common pitfalls

A last look at the traps, each of which you have now met:

1. Taking the outer derivative at $x$ instead of at the value that the outer function received.
2. Losing a factor, which in a network can leave most of the entries correct.
3. Following one path to the loss and forgetting the others, whose contributions are added.
4. Changing the order of tables, which is silent when they are square and of equal size.

## Further reading

- Goodfellow, I., Bengio, Y., and Courville, A., *[Deep Learning](https://www.deeplearningbook.org/contents/mlp.html)*, section 6.5 (MIT Press, 2016). The chain rule is in section 6.5.2.
- Griewank, A. and Walther, A., *[Evaluating Derivatives: Principles and Techniques of Algorithmic Differentiation](https://doi.org/10.1137/1.9780898717761)*, chapter 3 (SIAM, 2008). The two orders of evaluating a chain, and their costs.
- Kinsley, H. and Kukieła, D., *[Neural Networks from Scratch in Python](https://nnfs.io/)*, chapter 8 (2020).
- Linnainmaa, S., *["The Representation of the Cumulative Rounding Error of an Algorithm as a Taylor Expansion of the Local Rounding Errors"](https://people.idsia.ch/~juergen/linnainmaa1970thesis.pdf)* (Master's thesis, University of Helsinki, 1970).
- Rumelhart, D., Hinton, G., and Williams, R., *["Learning Representations by Back-Propagating Errors"](https://doi.org/10.1038/323533a0)* (Nature, 1986).
- Strang, G., *[Calculus](https://ocw.mit.edu/courses/res-18-001-calculus-fall-2023/)*, third edition, section 4.1 (Wellesley-Cambridge). The chain rule and its proof, free to read.
- Werbos, P. J., *["Beyond Regression: New Tools for Prediction and Analysis in the Behavioral Sciences"](https://gwern.net/doc/ai/nn/1974-werbos.pdf)* (PhD thesis, Harvard University, 1974).

## What to read next

- **[Post 12 - Backpropagation through a single neuron](nn-012):** the chain rule on a very small network, with numbers at every step.
- **[Post 19 - Softmax derivatives and the combined backward pass](nn-019):** where the factor $\partial L / \partial \mathbf{z}_2$ gets its formula.
