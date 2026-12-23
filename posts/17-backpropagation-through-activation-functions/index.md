# 17 - Backpropagation through activation functions

> **TL;DR.** Between two dense layers sits an activation, and on the way back the gradient has to cross it. For ReLU, sigmoid and tanh this takes one line of NumPy, and only the slope in that line changes. We derive the slopes and see what they do to a gradient. Then we try the same line on softmax, where it runs without complaint and gives the wrong answer.

![Two rows, each the row dvalues = 5, 6, 7 times a 3 by 3 Jacobian at z = 1, minus 2, 3, rows a1 to a3, columns z1 to z3, with the diagonal outlined. Top, sigmoid: only the diagonal is non-zero, 0.196612, 0.104994 and 0.045177, and the product 0.98306, 0.62996, 0.31624 equals dvalues * f_prime(Z), one multiply per entry. Bottom, softmax: all nine entries are non-zero, and the product minus 0.208216, minus 0.004467, 0.212683 matches the central difference, which the element-wise line misses by 0.731.](diagrams/01-elementwise-vs-coupled.svg)

*A **Jacobian** is a table of slopes: how much each output $a_k$ changes with each input $z_j$. For sigmoid, everything off the diagonal is 0. For softmax, nothing is.*

<details>
<summary>In a hurry? The whole post in one minute</summary>

Reading the full post? Leave this closed, because it gives away the answers.

- **An element-wise activation needs one line,** `dinputs = dvalues * f_prime(Z)`. Each output depends on one input, so the chain rule keeps one term.
- **For ReLU the line is a mask.** The gradient passes unchanged where the input was positive, and becomes 0 elsewhere.
- **Sigmoid and tanh read their slope from the cached output:** $a(1 - a)$ and $1 - a^2$. Computed from the input, the line is wrong and raises no error.
- **ReLU is cheap in two ways.** Its backward pass needs a comparison and no arithmetic, and its slope of 1 does not shrink the gradient. A sigmoid passes at most a quarter.
- **Softmax is coupled.** Every output depends on every input, so all terms of the sum count. In our example, the one-line version is off by up to 0.731, with two wrong signs.
- **A central difference catches a wrong slope and a dropped term,** if the test batch has positive and negative inputs. It does not catch a missing `.copy()`.

**Have ten minutes?** Read [Section 3.1](#31-the-slopes-of-sigmoid-and-tanh) for the slopes, and [Section 4](#4-why-softmax-is-different) for softmax.

</details>

> **Before you start.**
>
> **Prerequisites:** [Post 16 - Coding backpropagation](nn-016).
>
> **Safe to skip?** Yes, if you can write the backward pass of ReLU, sigmoid and tanh, and say why the same recipe fails for softmax.
>
> **After reading, you will be able to:**
>
> - Apply the element-wise activation backward in one line for ReLU, sigmoid, or tanh.
> - Say why ReLU's backward needs less arithmetic than sigmoid's although the code shape is the same.
> - Explain why softmax cannot be backpropagated element-wise.

---

## 1. The question: what does an activation do to the gradient on its way back?

In the corridor of an old hotel, every lamp has a dimmer of its own. Turn up lamp 5 for a guest, and nobody else notices.

The dining room is different. Its lamps share one small generator, which always gives the same power, and the dimmers only divide it. Turn one lamp up, and all the others get darker. A wish about one lamp now concerns every dimmer in the room.

On the way back, an activation has to turn wishes about lamps into wishes about dimmers. Going forward, it made $\mathbf{A} = f(\mathbf{Z})$ from the output $\mathbf{Z}$ of a dense layer. Now it is told how the loss reacts to each output, $\partial L / \partial \mathbf{A}$ (`dvalues`), and must work out how the loss reacts to each input, $\partial L / \partial \mathbf{Z}$ (`dinputs`).

Take one sample, with $m$ inputs $z_j$ and $m$ outputs $a_k$. An input reaches the loss through every output that it influences, and the chain rule adds up these paths, as in [post 15](nn-015):

$$\frac{\partial L}{\partial z_j} = \sum_{k=1}^{m} \frac{\partial L}{\partial a_k} \cdot \frac{\partial a_k}{\partial z_j}$$

The last factors are the slopes of the activation itself. As a table with row $k$ and column $j$, they are its Jacobian. How many of them are not zero depends on the activation:

- **Element-wise,** like the corridor: ReLU, sigmoid and tanh. Each output depends on its own input alone, so every term with $k \ne j$ is zero, and one term is left.
- **Coupled,** like the dining room: softmax. Every output depends on every input, and no term drops out.

## 2. ReLU's backward, in detail

ReLU is $f(z) = \max(0, z)$. Its slope is 1 for a positive input and 0 for a negative one ([post 10](nn-010)). At exactly 0 there is strictly no derivative, and this series uses 0. With only the term $k = j$ left, the sum of Section 1 becomes

$$\frac{\partial L}{\partial z_k} = \frac{\partial L}{\partial a_k} \cdot \frac{d a_k}{d z_k} = \begin{cases} \dfrac{\partial L}{\partial a_k} & z_k > 0 \\ 0 & z_k \le 0 \end{cases}$$

In words: **the gradient passes unchanged where the input was positive, and becomes zero where it was not.**

### 2.1. Worked example

Take the example of post 16 again: the inputs are $[1, -2, 3]$, and the gradients $[5, 6, 7]$ arrive. ReLU passes back $[5, 0, 7]$.

The input of neuron 2 lies on the flat side. A small change in it leaves the output at 0 and cannot change the loss, however large the gradient that arrives. On the other side the slope is exactly 1, and nothing is lost.

> **Predict first.** A dense layer with 2 inputs and 3 neurons stores one column of weights per neuron. A ReLU follows it. For all four samples of a batch, the pre-activation of neuron 2 is negative. Which gradients of the dense layer are zero, whatever arrives at the ReLU?
>
> - **A.** The second column of `dweights`, and the second entry of `dbiases`
> - **B.** The second row of `dweights`, and the second entry of `dbiases`
> - **C.** None, because the gradients that arrive at the ReLU are not zero

<details>
<summary>Check your prediction</summary>

**A.** The mask clears the second column of `dinputs`. Column 2 of `dweights` adds up these entries, each times an input, and the second bias gradient adds up the entries themselves. A *row* of `dweights` belongs to an input, and all three neurons share it. Answer C forgets that the mask comes before the weights.

</details>

So this batch cannot teach neuron 2 anything, as [`what_can_go_wrong.py`](codebox) shows. If the same holds for all the data, it is the **dead neuron** of [post 06](nn-006). The usual remedies are a smaller learning rate, which makes it less likely that a step switches a neuron off, and a leaky ReLU ([Section 3.3](#33-why-relus-backward-needs-the-least-arithmetic)).

### 2.2. The code

```python
class Activation_ReLU:

    def forward(self, inputs):
        self.inputs = inputs                    # cached: backward needs the sign of every input
        self.output = np.maximum(0, inputs)

    def backward(self, dvalues):
        self.dinputs = dvalues.copy()           # a copy, so the caller's array is left alone
        self.dinputs[self.inputs <= 0] = 0      # no gradient where the input was not positive
```

This is the class of [post 16](nn-016), unchanged. The figure sends our example through it, there and back, as [`relu_backward.py`](codebox) does:

![A card for the class Activation_ReLU, its forward method above its backward method, with the line self.inputs = inputs tagged cached. Forward, left to right: the inputs 1, minus 2, 3 go in and the output 1, 0, 3 comes out. Backward, right to left in purple: dvalues 5, 6, 7 goes in and dinputs 5, 0, 7 comes out, its 0 outlined under the input minus 2. Every array has shape 1 by 3, and the caller's dvalues is unchanged after the call.](diagrams/02-relu-backward.svg)

*The upper row runs first, and leaves the input behind from which the lower row makes its mask.*

> **Watch out.** Without `.copy()`, the mask would write its zeros into the caller's array too ([post 16](nn-016), Section 4.1).

### 2.3. Testing the input or testing the output

For plain ReLU, the mask `self.output <= 0` selects the same positions as `self.inputs <= 0`: the output is never negative, and it is 0 exactly when the input is not positive. We test the input because the derivative is written that way.

## 3. The general element-wise pattern

For any element-wise activation $a_k = f(z_k)$, one term of the sum is left:

$$\frac{\partial L}{\partial z_k} = \frac{\partial L}{\partial a_k} \cdot f'(z_k)$$

For a whole batch, this is `dinputs = dvalues * f_prime(Z)`. There is no matrix product, and all three arrays have the same shape. ReLU's mask is this line with slopes of 0 and 1. A new activation costs one derivative:

| Activation | $f(z)$ | $f'(z)$ | Backward |
|---|---|---|---|
| **ReLU** | $\max(0, z)$ | $1$ if $z > 0$, else $0$ | mask: zero where $z \le 0$ |
| **Sigmoid** | $\sigma(z) = 1 / (1 + e^{-z})$ | $\sigma(z) \, (1 - \sigma(z))$ | multiply by $a \, (1 - a)$ |
| **Tanh** | $(e^z - e^{-z}) / (e^z + e^{-z})$ | $1 - \tanh^2(z)$ | multiply by $1 - a^2$ |

### 3.1. The slopes of sigmoid and tanh

Both slopes follow from the chain rule and two facts that we take as given. First, $e^z$ is its own derivative ([post 10](nn-010), Section 2.4). Second, the power rule also holds for the exponent $-1$: the derivative of $u^{-1}$ is $-u^{-2}$.

**Sigmoid.** Write $\sigma(z) = u^{-1}$ with $u = 1 + e^{-z}$. Then $d\sigma/du = -u^{-2}$ and $du/dz = -e^{-z}$, and the two minus signs cancel:

$$\sigma'(z) = \frac{e^{-z}}{(1 + e^{-z})^2} = \frac{1}{1 + e^{-z}} \cdot \frac{e^{-z}}{1 + e^{-z}} = \sigma(z) \, \bigl(1 - \sigma(z)\bigr)$$

The last step uses $1 - \sigma(z) = e^{-z} / (1 + e^{-z})$.

**Tanh.** Multiply the numerator and the denominator of $\tanh(z)$ by $e^{-z}$. This gives $(1 - e^{-2z}) / (1 + e^{-2z}) = 2\sigma(2z) - 1$, so tanh is a stretched and shifted sigmoid. With the result above, and another factor 2 from the inner $2z$:

$$\tanh'(z) = 4 \, \sigma(2z) \, \bigl(1 - \sigma(2z)\bigr) = \bigl(1 + \tanh(z)\bigr)\bigl(1 - \tanh(z)\bigr) = 1 - \tanh^2(z)$$

The middle step uses $\sigma(2z) = (1 + \tanh(z))/2$, from the identity above.

Each slope is written in terms of the function's own value. So `backward` needs no new exponential. It reads the cached output:

```python
class Activation_Sigmoid:

    def forward(self, inputs):
        self.inputs = inputs
        self.output = 1 / (1 + np.exp(-inputs))

    def backward(self, dvalues):
        # f'(z) = sigma(z) * (1 - sigma(z)), read from the cached output
        self.dinputs = dvalues * self.output * (1 - self.output)
```

`Activation_Tanh` differs in two lines. Its output is `np.tanh(inputs)`, and its `backward` stores `dvalues * (1 - self.output ** 2)`. Tanh returns in [post 33](nn-033), and the sigmoid in [post 34](nn-034).

> **Watch out.** The formula $\sigma(1 - \sigma)$ wants the *output*. `dvalues * Z * (1 - Z)` has the right shape and raises no error, and on a random $3 \times 4$ batch it is off by up to 2.59. The same slip with tanh is `1 - Z ** 2`.

How large are these slopes? Both peak at $z = 0$, the sigmoid's at 0.25 and tanh's at 1.

> **Predict first.** One neuron has the input $z = 4$. Which activation passes more of the gradient back there?
>
> - **A.** Tanh
> - **B.** Both the same amount
> - **C.** Sigmoid

<details>
<summary>Check your prediction</summary>

**C.** The slope of tanh at 4 is four times the slope of the sigmoid at *8*. But far from zero, the sigmoid's slope falls by a factor of almost $e$ with each step of 1, and tanh has gone twice as far. The slopes are 0.0177 and 0.0013. Answer A holds at 0.

</details>

The figure sends the upstream gradient $[5, 6, 7]$ through all three:

![Three charts for z from minus 4 to 4, each with an activation in green and its slope in purple: ReLU, whose slope steps from 0 to 1 at z = 0 and is 0 at z = 0 itself; sigmoid, whose slope a(1 - a) peaks at 0.25; and tanh, whose slope 1 - a squared peaks at 1. Dots mark the slope at z = 1, minus 2, 3. The tables under the charts give the slopes and dinputs for dvalues = 5, 6, 7: 1, 0, 1 and 5, 0, 7 for ReLU; 0.197, 0.105, 0.045 and 0.983, 0.630, 0.316 for sigmoid; 0.420, 0.071, 0.010 and 2.100, 0.424, 0.069 for tanh. A line at the bottom gives the code all three share, dinputs = dvalues * f_prime(Z).](diagrams/03-elementwise-family.svg)

*On the way back, only the purple curves count. None of them is ever below 0, so none of the three activations turns the sign of a gradient around.*

Far from zero, sigmoid and tanh go flat. Here the **saturation** of [post 06](nn-006) does its damage: at $z = 10$, a sigmoid passes less than a twenty-thousandth of what it receives.

<details>
<summary>Show the script's output</summary>

From [`elementwise_backward.py`](codebox):

```text
== Section 3: one upstream gradient through three activations
Z       = [ 1. -2.  3.]
dvalues = [5. 6. 7.]
                  local slope f_prime(Z)    dinputs = dvalues * f_prime(Z)
ReLU        [1.000000 0.000000 1.000000]         [5.00000 0.00000 7.00000]
sigmoid     [0.196612 0.104994 0.045177]         [0.98306 0.62996 0.31624]
tanh        [0.419974 0.070651 0.009866]         [2.09987 0.42390 0.06906]

== Section 3.1: the two slopes at their peak and far from it
z                         0           2           5          10
sigmoid slope      2.50e-01    1.05e-01    6.65e-03    4.54e-05
tanh slope         1.00e+00    7.07e-02    1.82e-04    8.24e-09
```

</details>

### 3.2. The Jacobian view

For an element-wise activation, the Jacobian of a sample is zero wherever $k \ne j$. It is **diagonal**, with the slopes $f'(z_k)$ on the diagonal.

With the gradient written as a row, the sum of Section 1 is the product `dvalues @ J`. A diagonal matrix multiplies each entry of the row by its own diagonal value, and that is the element-wise line. The matrix form is correct, but most of its numbers are zeros.

### 3.3. Why ReLU's backward needs the least arithmetic

The three classes look alike: a cache in `forward`, and a line or two in `backward`. What differs is the work for each element.

- **ReLU** needs one comparison, and no arithmetic on the gradient. Its slope is 0 or 1, so an entry is either kept or replaced by 0.
- **Sigmoid** needs a subtraction and two multiplications. Its forward pass needs an exponential, while ReLU's is one maximum. **Tanh** is similar.

> **Good to know.** This counts operations, and is not a timing. Our ReLU also copies `dvalues` and writes through a mask, which is not free.

ReLU is cheap in a second way: on its active side, the slope is exactly 1, so it costs the *gradient* nothing. A sigmoid takes at least three quarters each time, and over many layers little is left. The weights in between scale the gradient too, but this loss is a main reason why hidden layers usually get a ReLU ([post 06](nn-006)).

ReLU's own weakness is the zero on the other side, and several variants soften it. **Leaky ReLU** has a small slope there, commonly 0.01. **Parametric ReLU** (He and colleagues, 2015) learns that slope, which then needs a gradient of its own. **GELU** (Hendrycks and Gimpel, 2016) replaces the corner by a smooth curve. All are element-wise, so `dinputs` stays one line.

## 4. Why softmax is different

Now to the dining room. For one sample, the outputs of softmax are

$$a_k = \frac{e^{z_k}}{\sum_{j} e^{z_j}}$$

They always sum to 1, the fixed power of the generator, and the denominator contains every input.

> **Predict first.** The three outputs of a softmax are 0.2, 0.2 and 0.6. We raise the first input until its output is 0.3, and do not touch the other two inputs. How do the other two outputs pay for the extra 0.1?
>
> - **A.** Each gives 0.05
> - **B.** The second gives 0.025, and the third 0.075
> - **C.** The third gives all of it, because it has the most

<details>
<summary>Check your prediction</summary>

**B.** The ratio of two softmax outputs depends only on the gap between their inputs ([post 06](nn-006)). Inputs 2 and 3 have not moved, so their outputs stay at 1 to 3, and the 0.7 that is left splits into 0.175 and 0.525. Each gives up one eighth of what it had.

</details>

So the Jacobian is not diagonal:

$$\frac{\partial a_k}{\partial z_j} = \begin{cases} a_k (1 - a_k) & k = j \\ -a_k a_j & k \ne j \end{cases}$$

[Post 19](nn-019) derives these entries, but you can already read them. The diagonal is positive, because an input raises its own output. The rest is negative, because the others pay, each in proportion to its size $a_k$.

In our example, all nine entries are non-zero (see the figure at the top). But the diagonal looks like the sigmoid's slope, which makes the one-line version tempting. [`softmax_is_coupled.py`](codebox) tries both:

```python
full = dvalues @ jacobian                       # sum over k of dL/da_k * d a_k / d z_j
diagonal_only = dvalues * a * (1 - a)           # the element-wise line, which keeps k = j only
```

A central difference ([post 10](nn-010)) decides between them:

```text
== Two candidate backward passes for dvalues = [5.000000 6.000000 7.000000]
full Jacobian product : [-0.208216 -0.004467  0.212683]
central difference    : [-0.208216 -0.004467  0.212683]
element-wise line     : [0.522287 0.035190 0.762469]
```

The full product agrees. The element-wise line is off by up to 0.731, and two of its three signs are wrong.

Why is the true gradient at the first input negative, when every number that arrived is positive? Raising this input takes power mostly from the third output, where one unit adds 7 to the loss, and gives it to the first, where one unit adds only 5. The element-wise line misses what the others pay.

> **Watch out.** Nothing warns you when you give softmax the element-wise line. The shape is right, and NumPy raises no error.

<details>
<summary>Show the script's output</summary>

```text
== Section 4: one sample through softmax
z = [ 1.000000 -2.000000  3.000000]
a = [0.118500 0.005900 0.875601]  sum = 1.000000

== Raising z_1 alone by 0.1 moves every output
a after  = [0.129350 0.005827 0.864823]
change   = [ 0.010851 -0.000073 -0.010778]

== The Jacobian, entry (k, j) = d a_k / d z_j
[[ 0.104457 -0.000699 -0.103758]
 [-0.000699  0.005865 -0.005166]
 [-0.103758 -0.005166  0.108924]]
non-zero entries: 9 of 9
every column sums to zero: True
```

</details>

Written like this, softmax over $K$ classes needs a $K \times K$ table for every sample. [Post 19](nn-019) shows that together with the loss nearly all of it cancels.

## 5. Toolkit status

`Layer_Dense` and `Activation_ReLU` now have both of their methods. Two backward methods are still missing: that of the loss ([post 18](nn-018)) and that of softmax ([post 19](nn-019)).

## 6. Make it run: every backward against a finite difference

A `backward` method is a claim about a derivative, so we test it with a central difference. This needs a loss whose gradient at the output of the activation is known. The scripts use $L = \sum \text{dvalues} \cdot f(\mathbf{Z})$, with `dvalues` a fixed array of random numbers. Each output is multiplied by one of them, so $\partial L / \partial \mathbf{A}$ is exactly `dvalues`.

Then each entry of $\mathbf{Z}$ moves by $h = 10^{-5}$ up and down. On a random $3 \times 4$ batch in float64, the measured slopes and `dinputs` differ by less than $10^{-10}$ for all three activations.

No input of this batch lies near ReLU's corner ([post 10](nn-010), Section 3.1). At exactly $z = 0$, a central difference would give 0.5, the slope of neither side.

> **Find the mistake.** A colleague tests a new ReLU on the inputs 0.4, 1.3, 2.0 and 0.7, with random `dvalues`. The largest gap is about $10^{-11}$. "So my `backward` works," says the colleague. What is wrong with that?

<details>
<summary>Show the mistake</summary>

**The mask was never needed.** All four inputs are positive, so the right answer is `dvalues` itself, and a `backward` without any mask passes too. A ReLU test needs inputs on both sides of the corner. In our batch, 9 are positive and 3 negative.

</details>

## Case file: the plank that went to the stove

The sawmill below is invented, and so are its numbers. The rules that you need come from this post.

A sawmill photographs every plank, and a network with six hidden layers sorts it: floor, shelf or firewood. The apprentice has written new activation classes and trained the network again. Yesterday, a flawless oak plank went to the stove.

You test the classes on one sample each, and log what they receive and pass on:

| Class | `dvalues` | `dinputs` |
|---|:---:|:---:|
| ReLU | $[2, -3, 4]$ | $[2, -3, 0]$ |
| Sigmoid | $[2, -3, 4]$ | $[0.5, -0.48, -0.96]$ |
| Tanh | $[2, -3, 4]$ | $[1.8, -0.3, 0.02]$ |

> **Case question 1.** The log does not show the inputs. Which row is wrong, whatever they were?
>
> - **A.** ReLU
> - **B.** Sigmoid
> - **C.** Tanh

<details>
<summary>Check your answer</summary>

**B.** Divide `dinputs` by `dvalues`, and you have the slopes: 0.25, 0.16 and $-0.24$. All are small enough for a sigmoid, but its slope is never negative. Computed from the input, it can be: at $z = 1.2$, $z(1 - z)$ is $-0.24$. ReLU let a negative number through and removed a positive one, but its mask looks at the sign of the *input*, so its row can be right. The slopes of tanh are 0.9, 0.1 and 0.005, all between 0 and 1.

</details>

The softmax received $[0, -2, 0]$ and passed on $[0, -0.5, 0]$. "The two zeros must be right," says the apprentice. "Nothing arrived there, and zero times any slope is zero."

> **Case question 2.** What do you answer?
>
> - **A.** The whole row is right
> - **B.** Only the zeros are right, and the middle entry should be $-2$
> - **C.** The zeros are wrong, because inputs 1 and 3 also move output 2

<details>
<summary>Check your answer</summary>

**C.** The first input gets a sum of three terms, one for each output. The one for output 2 is $-2 \cdot (-a_2 a_1)$, and that is not zero. The $-0.5$ can be right: only output 2 received a gradient, and $a_2(1 - a_2)$ is 0.25 for $a_2 = 0.5$. So the class uses the element-wise line, which computes this entry and drops the others.

</details>

All six hidden layers, you learn, use the sigmoid: "Its backward is one line, just like ReLU's."

<details>
<summary>Close the case</summary>

Both classes are repaired, and compared with a central difference on inputs of both signs. The hidden layers get a ReLU: the activations alone of six sigmoid layers, even correct ones, leave at most $0.25^6$ of a gradient, one part in 4,096. Then the training starts again, because its gradients were wrong. Until a test on labelled planks shows that it worked, a person guards the stove.

</details>

## Common pitfalls

A last look at the traps, each of which you have now met:

1. Leaving out `.copy()`, so that the mask changes the caller's array.
2. Computing the slope of sigmoid or tanh from the input instead of the cached output.
3. Giving softmax the element-wise line, which keeps the diagonal and drops the rest.
4. Testing a ReLU on positive inputs only.

## Further reading

- Glorot, X., Bordes, A., and Bengio, Y., *["Deep Sparse Rectifier Neural Networks"](https://proceedings.mlr.press/v15/glorot11a.html)* (AISTATS, 2011).
- Goodfellow, I., Bengio, Y., and Courville, A., *[Deep Learning](https://www.deeplearningbook.org/contents/mlp.html)*, section 6.3 (MIT Press, 2016).
- He, K., Zhang, X., Ren, S., and Sun, J., *["Delving Deep into Rectifiers"](https://arxiv.org/abs/1502.01852)* (ICCV, 2015). The parametric ReLU.
- Hendrycks, D. and Gimpel, K., *["Gaussian Error Linear Units (GELUs)"](https://arxiv.org/abs/1606.08415)* (arXiv:1606.08415, 2016).
- Kinsley, H. and Kukieła, D., *[Neural Networks from Scratch in Python](https://nnfs.io/)*, chapter 9 (2020).

## What to read next

- **[Post 18 - Backpropagation through the loss function](nn-018):** where the first `dvalues` of the backward pass comes from.
- **[Post 19 - Softmax derivatives and the combined backward pass](nn-019):** the full softmax Jacobian, and the cancellation that avoids building it.
