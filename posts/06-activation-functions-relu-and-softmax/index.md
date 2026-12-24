# 06 - Activation functions: ReLU and Softmax

> **TL;DR.** In post 03, a second layer turned out to be a waste of time, because nothing stood between it and the first. In this post we build what was missing: one line of code that turns negative numbers into zero. Then we build a second function for the end of the network, one that turns raw scores into probabilities. Its formula is short and correct, and if you type it in as it stands, it breaks on large numbers.

![Two line charts of the output against the input x from -1 to 3 for the network of Section 1.1, one input, three hidden neurons and one output, with its nine printed outputs as dots. Left, without an activation: the two layers collapse to one layer with W star = 1 and b star = -2, and the output is the straight line x - 2, written as output = x - 2, slope 1, in the empty upper left. Right, with ReLU between the same layers: a zigzag that is 0 up to x = 0, rises to 1 at x = 1, falls to 0 at x = 2 and rises to 1 at x = 3, with slopes 0, 1, -1 and 1; diamonds mark the kinks at x = 0, 1 and 2, one per hidden neuron, and the output is written as a1 - 2 a2 + 2 a3 with a k = max(0, x + b k) and b1 = (0, -1, -2).](diagrams/01-why-nonlinearity.svg)

*The same two layers, without and with a function between them. On the right it is **ReLU**, which replaces every negative number by 0. A **kink** is a point where the line changes its direction.*

<details>
<summary>In a hurry? The whole post in one minute</summary>

Reading the full post? Leave this closed, because it gives away the answers.

- **An activation function keeps two layers apart.** Without a non-linear one between them, two dense layers do the work of one.
- **ReLU is `max(0, z)`.** In our small network, each hidden neuron adds one kink, where its weighted sum crosses zero. Where all neurons are on, the network is a straight line again.
- **ReLU itself does not shrink a training signal where it is on.** The sigmoid scales it by at most 0.25, and ten sigmoids by less than a millionth.
- **Softmax turns a row of scores into probabilities that sum to 1.** Only the gaps between the scores count: adding the same number to a whole row changes nothing.
- **Subtract the largest score of each row before `np.exp`.** Without this, scores around 1000 give `nan`. In `float32`, scores around 90 are enough.
- **ReLU goes after every hidden layer, and softmax after the last layer of a classifier.** Never put a ReLU in front of the softmax.
- **An untrained network answers "one third each".** Its scores are nearly equal, so its probabilities are too.

**Have ten minutes?** Read [Section 1.1](#11-one-network-run-both-ways) for the kinks, and [Section 4.2](#42-the-numerical-stability-trick) for the formula that breaks.

</details>

> **Before you start.**
>
> **Prerequisites:** [Post 03 - Stacking layers and the forward pass](nn-003), [Post 05 - Array summation, keepdims, and broadcasting](nn-005).
>
> **Safe to skip?** Yes, if you can say why two dense layers with nothing between them are one layer, write `Activation_ReLU` and an overflow-safe `Activation_Softmax` from memory, and name the activation that belongs on each layer of a classifier.
>
> **After reading, you will be able to:**
>
> - State in one sentence why dense layers need a non-linear activation between them.
> - Implement an Activation_ReLU class whose forward method follows the Layer_Dense pattern.
> - Implement an Activation_Softmax class that turns each row of logits into probabilities that sum to 1.
> - Explain why softmax subtracts the per-row maximum before exponentiating, and what goes wrong without that step.
> - Explain why hidden layers use ReLU while the output layer of a classifier uses softmax.

---

## 1. The question: what has to sit between two layers?

You have euros and need shillings, and the exchange office does it in two steps. The first window gives 2 crowns per euro and keeps a fee of 10 crowns. The second gives 3 shillings per crown. A clever customer writes one line on a card: *6 shillings per euro, minus 30.* It is right for 20 euros, and for 200. Who needs two windows?

Then a child comes with 3 euros. That makes 6 crowns, minus the fee of 10. The window does not ask the child for the missing 4 crowns. It has a rule: *if the result is below zero, we pay nothing.* So the child gets nothing, while the card says minus 12 shillings.

With this small rule, no single rate and fee describe the office any more. Up to 5 euros you get nothing, and from there on the payout rises. The line has a kink.

Two windows without the rule are the two layers of [post 03](nn-003). There we had

$$\mathbf{Z}_2 = (\mathbf{X}\mathbf{W}_1 + \mathbf{b}_1)\mathbf{W}_2 + \mathbf{b}_2 = \mathbf{X}\underbrace{(\mathbf{W}_1 \mathbf{W}_2)}_{\mathbf{W}_\ast} + \underbrace{(\mathbf{b}_1 \mathbf{W}_2 + \mathbf{b}_2)}_{\mathbf{b}_\ast}$$

written here with one column of weights per neuron, as in [post 04](nn-004). The rates multiply, the first fee is converted along with the money, and one layer is left.

The rule is an **activation function**, a function that is applied to a layer's weighted sums before they are handed on. We write $\mathbf{Z}$ for the weighted sums of a layer and $\mathbf{A} = f(\mathbf{Z})$ for what the activation makes of them:

$$\mathbf{A}_2 = f_2(f_1(\mathbf{X}\mathbf{W}_1 + \mathbf{b}_1)\mathbf{W}_2 + \mathbf{b}_2)$$

Now $f_1$ stands between the two weight matrices. If it had the form $az + b$, we could still multiply everything out. A function that does not have this form is a **non-linearity**, and with it the two layers no longer merge into one for every input.

This leaves two questions. **Which function should stand there? And why does the last layer of a classifier need a different one?**

### 1.1. One network, run both ways

Our office has one chain of windows, so its line has one kink. A layer has many windows side by side, and the next layer adds up what they pay, with weights that may also be negative. [`why_nonlinearity.py`](codebox) does this with one input, three hidden neurons and one output:

```python
# One input feature, three hidden neurons, one output neuron.
# Weights are stored as (n_inputs, n_neurons), the layout of post 04.
W1 = np.array([[1.0, 1.0, 1.0]])            # (1, 3)
b1 = np.array([[0.0, -1.0, -2.0]])          # (1, 3)
W2 = np.array([[1.0], [-2.0], [2.0]])       # (3, 1)
b2 = np.array([[0.0]])                      # (1, 1)

X = np.arange(-1.0, 3.5, 0.5).reshape(-1, 1)    # nine inputs from -1 to 3, shape (9, 1)

# Without an activation: two dense layers, one after the other.
Z1        = np.dot(X, W1) + b1
no_activ  = np.dot(Z1, W2) + b2

# With ReLU between the same two layers.
A1        = np.maximum(0, Z1)
with_relu = np.dot(A1, W2) + b2
```

The figure at the top shows both results. Without the activation, all 10 parameters together make the line $x - 2$, which one layer with a single weight and a single bias can draw.

With ReLU, the same 10 parameters make a zigzag. Each hidden neuron computes $x$ plus its own bias, and is *off*, with output 0, until this sum passes zero. The biases are 0, $-1$ and $-2$, so the neurons switch on at $x = 0$, 1 and 2. There are the kinks.

No dense layer without an activation can do this. The network gives 0 at $x = 0$ and at $x = 2$. A straight line through these two points gives 0 at $x = 1$ as well, and the network gives 1.

> **Predict first.** The figure stops at $x = 3$. What does the network with ReLU give at $x = 10$?
>
> - **A.** A number between 0 and 1, because the zigzag goes on
> - **B.** 10, because ReLU leaves positive numbers as they are
> - **C.** 8

<details>
<summary>Check your prediction</summary>

**C.** The three hidden sums are 10, 9 and 8. All are positive, so ReLU changes none of them, and the output is $10 - 2 \cdot 9 + 2 \cdot 8 = 8$. That is $x - 2$, the line of the network without an activation. Answer A expects more kinks, but there is one per hidden neuron, and all three are used up at $x = 2$. Answer B forgets that the second layer still mixes.

</details>

<details>
<summary>Show the script's output</summary>

```text
W_star = [1.]  b_star = [-2.]
two layers without an activation equal the one layer: True

    x   no activation   one layer   with ReLU
 -1.0            -3.0        -3.0         0.0
 -0.5            -2.5        -2.5         0.0
  0.0            -2.0        -2.0         0.0
  0.5            -1.5        -1.5         0.5
  1.0            -1.0        -1.0         1.0
  1.5            -0.5        -0.5         0.5
  2.0             0.0         0.0         0.0
  2.5             0.5         0.5         0.5
  3.0             1.0         1.0         1.0

slopes without an activation: [1.]
slopes with ReLU:             [-1.  0.  1.]
with ReLU: f(0) = 0.0  f(2) = 0.0  their midpoint = 0.0  but f(1) = 1.0
```

</details>

### 1.2. How far the activation reaches

Three kinks make a zigzag. With enough of them, you can follow a curve as closely as you like. Post 03 named the theorems behind this: Cybenko (1989) for sigmoid-shaped activations, and Hornik (1991) for a much wider class. Leshno, Lin, Pinkus and Schocken (1993) showed that one hidden layer with enough neurons can do it with *every* continuous activation that is not a polynomial. That includes ReLU.

The theorems say that suitable weights exist, on a closed and bounded range of inputs. Finding them is the work of posts 09 to 27.

## 2. ReLU, formally

ReLU is short for *rectified linear unit*:

$$\text{ReLU}(z) = \max(0, z)$$

A negative input becomes 0, and a positive one passes through unchanged. This is the rule of the exchange window.

![Two charts. Left, ReLU of z = max(0, z) for z from -3 to 3: a flat line at 0 for negative inputs, labelled negative in, 0 out, a kink at z = 0, and a diagonal labelled positive in, unchanged, with dots at the five inputs 1, -2, 3, -0.5 and 0 and their outputs 1, 0, 3, 0 and 0, also listed as an in and out table in the upper left. Right, the slopes for z from -5 to 5: ReLU's is 0 below zero and 1 above it, with a solid dot at 0 and an open dot at 1 for z = 0, and a legend saying the solid one is used at z = 0 and the open one is not; the sigmoid's peaks at 0.25 at z = 0 and tanh's at 1, and both fall towards 0 on either side.](diagrams/02-relu.svg)

*Left, two straight pieces that meet at zero. Right, the slopes of ReLU and of two older activations, which we compare next.*

### 2.1. Why ReLU and not the older alternatives

Before ReLU, most networks used the **sigmoid**, $\sigma(z) = 1/(1 + e^{-z})$, or its relative tanh. Both are smooth curves that *saturate*: far from zero they become flat, and their slope falls towards 0.

The slope matters in training. There a correction signal, the gradient of posts 10 to 21, travels backwards through the layers, and each activation multiplies it by its slope. The sigmoid's slope is at most 0.25. So after ten sigmoid layers, the activations alone leave at most $0.25^{10}$ of the signal, about a millionth. If a neuron sits on a flat part, it is far less: at $z = 5$ the slope is 0.0066.

This is the **vanishing-gradient problem** (Hochreiter, 1991): the early layers of such a deep network receive almost no correction and hardly learn. The slope of tanh reaches 1, but only at $z = 0$. ReLU has slope 1 for every positive input, however large, so there the activation shrinks nothing. The weights between the layers still can.

<details>
<summary>Show the script's output</summary>

[`relu.py`](codebox) prints the slopes:

```text
largest sigmoid slope, at z = 0: 0.25
largest tanh slope, at z = 0:    1.0
    z   ReLU slope   sigmoid slope   tanh slope
  0.5            1        2.35e-01     7.86e-01
  2.5            1        7.01e-02     2.66e-02
  5.0            1        6.65e-03     1.82e-04
 10.0            1        4.54e-05     8.24e-09
0.25 ** 10 = 9.5367431640625e-07
```

</details>

Glorot, Bordes and Bengio (2011) found that deep networks with ReLU did as well as tanh networks or better. A year later, AlexNet (Krizhevsky, Sutskever and Hinton, 2012) used ReLU and won the ImageNet competition, the best-known contest in image recognition, by a wide margin. ReLU was one of several ingredients.

The textbook of Goodfellow, Bengio and Courville (2016) recommends ReLU as the default for hidden layers. It costs one comparison per number.

### 2.2. What ReLU is *not*

**It is not smooth.** At $z = 0$ the slope jumps from 0 to 1, so the corner itself has no slope. The code has to choose a value, and [post 17](nn-017) chooses 0.

> **Find the mistake.** "It does not matter which value we choose," says a colleague. "The weighted sums are decimal numbers. In practice, none of them is ever exactly 0." Think of the spiral data and the layer of post 04. What is wrong with that?

<details>
<summary>Show the mistake</summary>

**Our data hit the kink exactly.** The first point of each spiral arm is the origin, and the biases start at 0. So all weighted sums of these three points are exactly 0. In the network of [Section 5](#5-the-forward-pass-end-to-end), this happens to 9 of the 900 inputs of the ReLU. The value chosen for the kink is used on real data, from the first pass on.

</details>

**It does not centre its outputs around zero.** They are never negative, so their average is above zero as soon as one is positive. For 100,000 random inputs from the standard normal distribution, `relu.py` gives a mean of 0.002 before ReLU and 0.398 after it. In theory it is $1/\sqrt{2\pi} \approx 0.399$. The next layer receives inputs that are shifted to one side. [Batch normalisation](cnn-014) in *Convolutional Neural Networks from Scratch* subtracts a mean, which is one way to remove such a shift.

**It does not protect a neuron from dying.** A neuron that is off for *some* samples is doing its job. One that is off for *every* sample is a **dead neuron**. Its slope is 0 everywhere, so no correction reaches its weights. Leaky ReLU avoids this by giving negative inputs a small slope. GELU (Hendrycks and Gimpel, 2016), a smooth relative of ReLU, does not set all negative inputs to 0 either. [Post 17](nn-017) returns to them, and this series does not need them.

> **Watch out.** You can create a dead neuron with one careless bias. With weights $(1, 1)$ and bias $-3$, the largest weighted sum over the 300 spiral points is $-1.653$, so the neuron outputs 0 for all of them. No error tells you. In training, an update that is too large can do the same. To find dead neurons, run all your data through the layer, and look for columns of zeros after the ReLU.

### 2.3. Implementation

The class follows the pattern of `Layer_Dense`:

```python
class Activation_ReLU:

    def forward(self, inputs):
        self.output = np.maximum(0, inputs)
```

`np.maximum` compares each entry with 0 and keeps the larger number. The result has the shape of the input, whatever that is:

```python
inputs = np.array([1, -2, 3, -0.5, 0])
print(np.maximum(0, inputs))   # [1. 0. 3. 0. 0.]
```

There is no `__init__`, because an activation owns no weights and no biases. Like `Layer_Dense.forward`, the method stores its result in `self.output` and returns nothing.

> **Watch out.** `np.max` is a different function. `np.max(inputs)` returns 3.0, the largest entry, where we need five numbers. And `np.max(0, inputs)` takes the second argument for an axis, and stops with `TypeError: only integer scalar arrays can be converted to a scalar index`.

## 3. Why ReLU is not enough for the output layer

In the hidden layers, any number will do. At the end of a classifier, we want to read the result as "class 2, with 80 percent probability". For this, a row of outputs needs three things:

1. **Each output lies between 0 and 1.** A probability cannot be 5.
2. **The outputs of one sample sum to 1.** Together, the classes cover all possible answers.
3. **They can be read as confidence,** by people and by the loss function of [post 08](nn-008), which scores the answer.

ReLU has no upper limit, and it treats each number alone, so nothing makes a row sum to 1. **Softmax** is built for it.

## 4. Softmax, formally

For each sample, the last dense layer produces $K$ raw scores $z_1, \dots, z_K$, one per class. They are called **logits**, and they can be any numbers, negative ones included. Softmax makes the predicted probabilities $\hat{y}_1, \dots, \hat{y}_K$ from them:

$$\hat{y}_k = \frac{e^{z_k}}{\sum_{j=1}^{K} e^{z_j}}$$

In words: raise $e \approx 2.718$ to the power of each score, and divide each result by the sum of the row.

> **Predict first.** A row holds the logits $[1, 2, 3]$. How much probability does the third class get?
>
> - **A.** Half, because 3 is half of $1 + 2 + 3$
> - **B.** About two thirds
> - **C.** More than 90 percent, because the exponential strongly favours the largest score

<details>
<summary>Check your prediction</summary>

**B.** Each step of 1 in the logits is a factor of 2.718 in the exponentials. They are about 2.7, 7.4 and 20.1, with the sum 30.2, and $20.1 / 30.2$ is about 0.67. Answer A leaves out the exponential. Answer C has the right direction and expects too much: for 90 percent, the gaps would have to be larger.

</details>

[`softmax.py`](codebox) prints the whole row:

```text
1. logits           [1. 2. 3.]
   exp of each      [ 2.71828  7.38906 20.08554]
   their sum        30.19287
   each over sum    [0.09003  0.24473  0.66524]
```

The formula meets the first two demands of Section 3:

| Property | Why it holds |
|---|---|
| each output is above 0 | $e^z$ is positive for every $z$ |
| each output is below 1 | the numerator is one term of the sum below it, and with two or more classes the other terms are positive |
| the outputs of a row sum to 1 | $\sum_k \frac{e^{z_k}}{\sum_j e^{z_j}} = \frac{\sum_k e^{z_k}}{\sum_j e^{z_j}} = 1$ |

It never changes the order: the class with the largest logit gets the largest probability. And only the gaps between the logits count. The ratio of two probabilities is

$$\frac{\hat{y}_a}{\hat{y}_b} = e^{z_a - z_b}$$

A gap of 1 is a factor of 2.718, whether the logits are 2 and 3 or 102 and 103. If all logits of a row are equal, each class gets exactly $1/K$, for $[0, 0, 0]$ as for $[100, 100, 100]$.

> **Good to know.** The third demand, confidence, needs care. Softmax outputs have the *form* of probabilities. This alone does not mean that a network which says 0.8 is right eight times in ten. You have to check that on data.

### 4.1. Where softmax comes from

The function is older than its name. Statistical physics knows it as the Boltzmann distribution, and statistics as the multinomial logistic model. Bridle (1990) named it softmax, and proposed it for the output of classification networks, as a generalisation of the sigmoid to more than two classes, so that the outputs can be read as probabilities.

### 4.2. The numerical-stability trick

A computer cannot store arbitrarily large numbers. `np.exp` returns `inf`, for infinity, when its result does not fit. In `float64` this happens for inputs above 709.78. In `float32`, which `nnfs.init()` gives us, 88.72 is the limit.

> **Predict first.** We type in the formula as it stands, and give it the logits $[1000, 1001, 999]$. What do we get?
>
> - **A.** Three times `nan`, "not a number"
> - **B.** An error that stops the program
> - **C.** One third for each class, because all three exponentials are the same `inf`

<details>
<summary>Check your prediction</summary>

**A.** All three exponentials are `inf`, and so is their sum. For NumPy, `inf / inf` has no meaningful value, so the result is `nan`. There is no error, only two warnings, and what we calculate from a `nan`, such as the loss, becomes `nan` too. The correct probabilities are 0.245, 0.665 and 0.090.

</details>

The repair is to subtract the largest logit of the row from the whole row, before the exponential:

$$\hat{y}_k = \frac{e^{z_k - \max_j z_j}}{\sum_{j} e^{z_j - \max_j z_j}}$$

May we do that? Subtract any constant $c$ from all logits of a row. Since $e^{z - c} = e^{-c} e^{z}$, the same factor appears above and below the line, and cancels:

$$\frac{e^{z_k - c}}{\sum_j e^{z_j - c}} = \frac{e^{-c} e^{z_k}}{e^{-c} \sum_j e^{z_j}} = \frac{e^{z_k}}{\sum_j e^{z_j}}$$

So the probabilities stay the same. The rows $[1, 2, 3]$, $[1001, 1002, 1003]$ and $[-999, -998, -997]$ all give $[0.090, 0.245, 0.665]$.

![Two columns of three steps, rows labelled logits, np.exp and divided by the row sum, for the logits 1000, 1001, 999 in float64, where np.exp returns inf above 709.78, or 88.72 in float32. Naive: the logits themselves, np.exp gives inf, inf, inf, and dividing by the row sum gives nan, nan, nan, under the two RuntimeWarning lines that NumPy prints, overflow encountered in exp and invalid value encountered in divide. An arrow labelled minus 1001, the row's max, leads to the stable column: the shifted logits are -1, 0, -2, np.exp gives 0.368, 1.000, 0.135, and dividing by the row sum gives 0.245, 0.665, 0.090, with notes that every shifted logit is at most 0, every exponential at most 1, and the row sums to 1.](diagrams/03-softmax-stability.svg)

*Left, the formula as it stands. Right, the same row after the subtraction.*

With $c$ as the maximum, the largest exponent is exactly 0 and the largest exponential exactly 1. No exponential can overflow, and the sum is at least 1, so we never divide by 0. That second point matters as well. For $[-1000, -999, -1001]$, all plain exponentials are rounded down to 0, and `0 / 0` is `nan` again. With the subtraction, the result is correct.

> **Watch out.** Code without the subtraction works on small test numbers, and fails later. In `float32`, $[90, 91, 89]$ is enough for three `nan`. The subtraction does not cure everything, though: the softmax of $[0, -800]$ is `[1. 0.]`, because $e^{-800}$ is too small to store. On paper no probability is 0, and in the computer it can be. The logarithm of 0 is $-\infty$, so the loss of [post 08](nn-008) needs a protection of its own.

### 4.3. Implementation

```python
class Activation_Softmax:

    def forward(self, inputs):
        # Subtract the per-row max for stability.
        shifted = inputs - np.max(inputs, axis=1, keepdims=True)
        # Exponentiate and normalise per row.
        exp_values    = np.exp(shifted)
        probabilities = exp_values / np.sum(exp_values, axis=1, keepdims=True)
        self.output   = probabilities
```

Both reductions work as in [post 05](nn-005). `axis=1` gives one number per sample, and `keepdims=True` keeps these numbers in a column of shape `(N, 1)`, so that each one meets its own row.

ReLU treats every number alone. Softmax ties a row together: raise one logit, and all other classes lose probability. This makes its backward pass harder, and it gets a post of its own ([post 19](nn-019)).

> **Watch out.** Leave `keepdims=True` off the maximum, and our `(300, 3)` batch stops with a `ValueError`. A square batch runs. For the rows $[1, 2, 3]$, $[3, 2, 1]$ and $[0, 0, 5]$, the first one then comes out as `[0.212 0.576 0.212]` instead of `[0.09 0.245 0.665]`. It still sums to 1, because the division is right. So the usual check does not catch this one. Compare one row with a result worked out by hand.

Two other slips are easier to see. Without `axis=1`, the whole batch is treated as one long row, and the row sums are no longer 1. And a single sample as a flat array gives `AxisError: axis 1 is out of bounds for array of dimension 1`. Pass it as a batch of one, with shape `(1, 3)`.

### 4.4. Temperature

Adding a number to all logits changes nothing. Multiplying or dividing them does, because it changes the gaps. This is used on purpose: divide the logits by a positive number $T$, the **temperature**.

$$\hat{y}_k = \frac{e^{z_k / T}}{\sum_j e^{z_j / T}}$$

For the logits $[1, 2, 3]$:

```text
8. T =  0.1: [2.06e-09  4.54e-05  0.99995]
8. T =  1.0: [0.09003  0.24473  0.66524]
8. T = 10.0: [0.30061  0.33222  0.36717]
```

A low temperature stretches the gaps, and nearly everything goes to one class. A high one shrinks them, and the classes become almost equal. The name comes from the Boltzmann distribution. Our classes always use $T = 1$.

## 5. The forward pass, end to end

Now we have all the parts of a classifier. [`forward_pass.py`](codebox) takes `Layer_Dense` from [post 04](nn-004) and the two classes of this post, and runs them in a row:

```python
nnfs.init()

X, y = spiral_data(samples=100, classes=3)

dense1      = Layer_Dense(2, 3)            # 2 inputs, 3 hidden neurons
activation1 = Activation_ReLU()

dense2      = Layer_Dense(3, 3)            # 3 inputs, 3 output neurons (1 per class)
activation2 = Activation_Softmax()

dense1.forward(X)                          # linear
activation1.forward(dense1.output)         # ReLU
dense2.forward(activation1.output)         # linear: the logits
activation2.forward(dense2.output)         # softmax: logits to probabilities

print(activation2.output[:5])
```

![A left-to-right pipeline over the spiral batch of 300 samples, every array float32. Five array nodes: X, shape (300, 2); dense1.output, Z1, (300, 3); activation1.output, A1, (300, 3); dense2.output, Z2, (300, 3); and activation2.output, y hat, (300, 3). Under each arrow, a card for the object that makes the next array: dense1, Layer_Dense(2, 3), Z1 = X W1 + b1 with W1 of shape (2, 3) and 3 hidden neurons; activation1, Activation_ReLU, A1 = max(0, Z1), which sets 456 of the 900 entries to 0, 447 negative and 9 exactly 0; dense2, Layer_Dense(3, 3), Z2 = A1 W2 + b2 with W2 of shape (3, 3), the logits; activation2, Activation_Softmax, y hat = softmax(Z2), the probabilities, each row summing to 1.](diagrams/04-forward-pass.svg)

*Each object stores its output, and the next one reads it.*

The first five rows of the result are:

```text
[[0.33333334 0.33333334 0.33333334]
 [0.3333332  0.3333332  0.33333364]
 [0.3333329  0.33333293 0.3333342 ]
 [0.3333326  0.33333263 0.33333477]
 [0.33333233 0.3333324  0.33333528]]
```

One third for everybody. This is no bug. The weights carry the factor 0.01, so all logits are tiny: over the 300 rows, none is larger than 0.00024 in absolute value. Nearly equal logits give nearly equal probabilities. The first row is the origin, where all logits are 0 and the three numbers are equal. Even row 99, the furthest from uniform, is within 0.00007 of one third everywhere.

Training starts in [post 22](nn-022). Then the logits move apart, and the rows can become confident, such as `[0.95, 0.03, 0.02]`, a made-up example.

In the hidden layer you can watch ReLU at work. Of the 900 weighted sums, 447 are negative, 9 are exactly zero and 444 are positive. So `dense2` receives 456 zeros, a little over half of its inputs.

### 5.1. The default pattern

These are the activations that we use in this series, and they are common elsewhere:

| Layer | Activation | Reason |
|---|---|---|
| every hidden layer | **ReLU** | a cheap non-linearity that does not shrink the training signal where it is on |
| output, three or more classes | **softmax** | one probability per class, summing to 1 |
| output, two classes with one output neuron | **sigmoid** | a single probability for "is this class 1?" ([post 34](nn-034)) |
| output, regression (predicting a number) | none | the prediction must be free to take any value |

The pattern follows from three rules. Leave it only for a reason.

**A ReLU goes between two dense layers.** Wherever two of them stand next to each other, they merge into one, even if there are activations elsewhere in the network.

**The input data get no activation.** They are not the output of a layer. ReLU would delete every negative value, and 305 of the 600 coordinates of our spiral points are negative. Softmax does damage too. It keeps only the gaps within a row, so the points $(1, 2)$, $(3, 4)$ and $(-5, -4)$ all become $(0.269, 0.731)$.

**The logits go straight into the softmax.** "ReLU after every layer" sounds tidy, but the last layer has no dense layer behind it to be kept apart from.

> **Watch out.** A ReLU in front of the softmax erases what the network knows about its negative logits. $[-2, -1, -3]$ should give `[0.245 0.665 0.09]`. After a ReLU it is $[0, 0, 0]$, and the answer is one third each.

During training, the forward pass stays as it is here. [Post 19](nn-019) finds a shortcut for the way back, where softmax and loss together need only a very short formula.

## 6. Make it run: five short scripts

Each script runs in about a second or less on a CPU, and prints the same on every run.

- One network without and with ReLU: [`why_nonlinearity.py`](codebox).
- ReLU, its slopes and the shifted mean: [`relu.py`](codebox).
- Softmax by hand, both failures of the plain formula, and the temperature: [`softmax.py`](codebox).
- The complete forward pass: [`forward_pass.py`](codebox).
- The mistakes of this post, made on purpose: [`pitfalls.py`](codebox).

<details>
<summary>Show more output of softmax.py</summary>

Item 4 shows where the two limits come from: they are the logarithms of the largest number that each type can store. Item 7 passes three rows at once, and each is normalised on its own.

```text
4. largest float64 = exp(709.78)   largest float32 = exp(88.72)
   float64: exp(709) = 8.218e+307   exp(710) = inf
   float32: exp(88)  = 1.652e+38   exp(89)  = inf
7. a batch of three rows:
[[0.09  0.245 0.665]
 [0.333 0.333 0.333]
 [0.007 0.987 0.007]]
   row sums: [1. 1. 1.]
```

</details>

## Case file: the whale that kept office hours

The strait below is invented, and so are its numbers. The rules that you need come from this post.

A hydrophone, an underwater microphone, hangs in a narrow strait. For every minute of sound, a network gives three logits, for *blue whale*, *fin whale* and *humpback*, and a softmax turns them into probabilities. If one of them is above 0.8, ships are told to slow down.

The tug company complains. Every weekday at 7:10 the station reports a fin whale, just when the first tug leaves the harbour. People have listened to these minutes and hear an engine, and no whale. You run the station.

> **Case question 1.** In such a minute there is only the engine. What do the three probabilities add up to?
>
> - **A.** Nearly 0, because none of the three animals is there
> - **B.** 1
> - **C.** It depends on how loud the engine is

<details>
<summary>Check your answer</summary>

**B.** Softmax divides by the sum of the row, so every row sums to 1, whatever the microphone hears. The network can only share out its certainty among the three names on its list. It has no way to say "none of these". The logit for the fin whale only has to be far enough above the other two, and the alarm goes off.

</details>

The team adds a fourth class, *no whale*, and trains again. You look at one of the tug's minutes. The three whales still get the logits that they had before, $[2, 4, 1]$, which used to give the fin whale 0.84. The new class gets the logit 4.

> **Case question 2.** What is the probability of the fin whale now?
>
> - **A.** Below 0.5
> - **B.** Still 0.84, because its logit has not changed
> - **C.** 0.63, because four classes now share what three had

<details>
<summary>Check your answer</summary>

**A.** Two classes have the same logit, so they get the same probability, and together they cannot have more than 1. Each gets about 0.46, and there is no alarm. Answer B treats softmax like ReLU, one number at a time. Answer C multiplies by three quarters, but how much a new class takes away depends on its logit.

</details>

The first storm brings another problem. The device under water computes in `float32`, with the softmax formula typed in as it stands. In the storm the logits climb to around 100, and the station reports `nan`. Three repairs are proposed, each applied before the exponential.

> **Case question 3.** Which one do you accept?
>
> - **A.** Divide all logits by 10, because this keeps them far below the limit
> - **B.** Replace every logit above 80 by 80, because the exponential can handle that
> - **C.** Subtract from each row its largest logit

<details>
<summary>Check your answer</summary>

**C.** It is the only one of the three that keeps the probabilities as they are. Answer A is a temperature of 10. It stops these `nan`, but it shrinks every gap, so real whales may no longer reach 0.8. With B, the logits 95 and 103 both become 80. A clear winner turns into a tie.

</details>

<details>
<summary>Close the case</summary>

The station gets its fourth class and the subtraction, and the tugs leave on time. Two notes go into the log. The new class helps only with sounds like those it was trained on, so the next strange noise can still be given the name of a whale. And the limit of 0.8 has to be tested on recordings where the answer is known, both with whales and without. A softmax output is not a hit rate.

</details>

## Common pitfalls

A last look at the traps, each of which you have now met:

1. Writing `np.max` where ReLU needs `np.maximum`.
2. Leaving out the subtraction of the maximum, which goes well until the first large logit.
3. Forgetting `axis=1` or `keepdims=True` in the softmax, and trusting row sums to show it.
4. Putting a ReLU between the last dense layer and the softmax.
5. Applying ReLU or softmax to the input data.
6. Using the sigmoid in the hidden layers of a deep network, where the training signal fades.

## Further reading

- Bridle, J. S., *["Probabilistic Interpretation of Feedforward Classification Network Outputs"](https://doi.org/10.1007/978-3-642-76153-9_28)* (Neurocomputing, NATO ASI Series, 1990).
- Cybenko, G., *["Approximation by Superpositions of a Sigmoidal Function"](https://doi.org/10.1007/BF02551274)* (Mathematics of Control, Signals and Systems, 1989).
- Glorot, X., Bordes, A., and Bengio, Y., *["Deep Sparse Rectifier Neural Networks"](https://proceedings.mlr.press/v15/glorot11a.html)* (AISTATS, 2011).
- Goodfellow, I., Bengio, Y., and Courville, A., *[Deep Learning](https://www.deeplearningbook.org/contents/mlp.html)*, chapter 6, "Deep Feedforward Networks" (MIT Press, 2016).
- Hendrycks, D. and Gimpel, K., *["Gaussian Error Linear Units (GELUs)"](https://arxiv.org/abs/1606.08415)* (arXiv:1606.08415, 2016).
- Hochreiter, S., *["Untersuchungen zu dynamischen neuronalen Netzen"](https://people.idsia.ch/~juergen/SeppHochreiter1991ThesisAdvisorSchmidhuber.pdf)* (Diploma thesis, TU München, 1991).
- Hornik, K., *["Approximation Capabilities of Multilayer Feedforward Networks"](https://doi.org/10.1016/0893-6080%2891%2990009-T)* (Neural Networks, 1991).
- Kinsley, H. and Kukieła, D., *[Neural Networks from Scratch in Python](https://nnfs.io/)*, chapter 4 (2020).
- Krizhevsky, A., Sutskever, I., and Hinton, G., *["ImageNet Classification with Deep Convolutional Neural Networks"](https://papers.nips.cc/paper/4824-imagenet-classification-with-deep-convolutional-neural-networks)* (NeurIPS, 2012).
- Leshno, M., Lin, V. Ya., Pinkus, A., and Schocken, S., *["Multilayer Feedforward Networks with a Nonpolynomial Activation Function Can Approximate Any Function"](https://doi.org/10.1016/S0893-6080%2805%2980131-5)* (Neural Networks, 1993).
- Nair, V. and Hinton, G. E., *["Rectified Linear Units Improve Restricted Boltzmann Machines"](https://www.cs.toronto.edu/~hinton/absps/reluICML.pdf)* (ICML, 2010). An early success with ReLU, in another kind of network.

## What to read next

- **[Post 07 - Coding the complete forward pass](nn-007):** the four objects of [Section 5](#5-the-forward-pass-end-to-end) in one script, with the shape of every array checked.
- **[Post 19 - Softmax derivatives and the combined backward pass](nn-019):** the way back through the softmax, and why it becomes short when the loss of [post 08](nn-008) is included.
