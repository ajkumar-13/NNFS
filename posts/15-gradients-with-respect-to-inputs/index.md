# 15 - Gradients with respect to inputs

> **TL;DR.** A dense layer has to work out one more gradient than its own weights and biases need. Its optimiser never looks at this one, and yet the layers before it learn nothing without it. In this post we derive it, turn it into one line of NumPy, and measure whether the line is right. Then we use it to join two layers, and the backward pass crosses from one to the other.

![Two copies of the layer of section 4, four inputs wired to three neurons, each neuron with the upstream gradient 43.2. Left: the one path of the weight w11, from x1 into z1, whose gradient is 43.2 times 1 = 43.2. Right: the three paths of the input x1, through the weights 0.1, 0.5 and 0.9, whose gradient is 43.2 times 0.1 plus 43.2 times 0.5 plus 43.2 times 0.9 = 64.80.](diagrams/01-input-gradients.svg)

*The layer of posts 13 and 14. A weight belongs to one neuron, and an input goes into all of them.*

<details>
<summary>In a hurry? The whole post in one minute</summary>

Reading the full post? Leave this closed, because it gives away the answers.

- **The input gradient is the one that leaves the layer.** Passed back through the activation in between, it becomes the upstream gradient of the layer before.
- **It is a sum over neurons.** An input feeds every neuron, and each adds a term: its upstream value times its weight. The terms can cancel.
- **All the sums together are one matrix product,** $(\partial L / \partial \mathbf{Z}) \, \mathbf{W}^\top$, in code `np.dot(dvalues, self.weights.T)`.
- **It agrees with the measurement.** On our layer it gives 64.80, 77.76, 90.72 and 103.68, equal to a central difference to about $10^{-8}$.
- **A batch keeps one row per sample.** Weights and biases are shared by all samples, and inputs are not.
- **A square layer hides a missing transpose.** The shape is right and the numbers are wrong.

**Have ten minutes?** Read [Section 2](#2-why-this-gradient-is-a-sum) for the sum, and [Section 7.3](#73-two-layers-the-hand-off) for two layers in a row.

</details>

> **Before you start.**
>
> **Prerequisites:** [Post 14 - Matrices in backpropagation](nn-014).
>
> **Safe to skip?** Yes, if you can say why a layer returns `np.dot(dvalues, self.weights.T)`, why that array has one row per sample, and how to check it with a finite difference.
>
> **After reading, you will be able to:**
>
> - State why the input gradient is a sum over neurons while the weight gradient is a single product.
> - Derive the input gradient of a dense layer from the chain rule as the upstream gradient times the transposed weight matrix.
> - Verify an input gradient numerically with a central difference on each input.
> - Explain why the input gradient keeps one row per sample while the weight and bias gradients sum over the batch.
> - Write the three NumPy lines of a dense layer's backward pass and say which result is passed back to the layer before, and why.

---

## 1. The question: what must a layer pass back to the layer before it?

At a big wedding, one cook makes the stock and three others use it. Most of it goes into the soup, some into the risotto, and a cupful into the gravy. The guests never taste the stock, only the three dishes.

Then the complaints come in. The soup needed more salt, the risotto and the gravy less. Each of the three cooks can now improve their own recipe. But what should the stock cook change? For this, every dish has to send a message back: how much its salt mattered, times how much stock went into it. The stock cook adds up the three messages, each with its sign. They may even cancel.

In a network, the stock is the output of one layer and the input of the next. Posts [13](nn-013) and [14](nn-014) computed the gradients of the weights and the biases, with which a layer improves its own recipe. Both start from the **upstream gradient** $\partial L / \partial \mathbf{Z}$, one slope of the loss for each pre-activation. The last layer gets it from the side of the loss. Every earlier layer needs a message from the layer after it.

That message is the gradient of the loss with respect to the next layer's **inputs**, $\partial L / \partial \mathbf{X}$. In code, what a layer receives is called `dvalues`, and what it sends back `dinputs`:

![The backward pass of a two-layer network on a batch of three samples, drawn right to left. The loss hands dvalues2 of shape 3 by 2 to layer 2, which keeps dweights2, 3 by 2, and dbiases2, 1 by 2, for the optimiser and passes dinputs2, 3 by 3, back. Through layer 1's ReLU gate it becomes dvalues1, 3 by 3. Layer 1 keeps dweights1, 4 by 3, and dbiases1, 1 by 3, and passes dinputs1, 3 by 4, back to the data, where nothing reads it.](diagrams/02-gradient-handoff.svg)

*A network of two layers, read from right to left. In each layer, two gradients go down to the optimiser, and the third travels on.*

So **a layer's input gradient becomes the upstream gradient of the layer before it**, once it has passed back through the activation between the two. The inputs themselves are not updated: they are data, or the outputs of another layer. **How does a layer compute their gradient?**

## 2. Why this gradient is a sum

As in post 13, a layer has $n$ inputs and $m$ neurons, and $w_{kj}$ is the weight that neuron $k$ puts on input $j$: neuron first, input second.

$$z_k = \sum_{j=1}^{n} w_{kj} x_j + b_k$$

The weight $w_{kj}$ appears in the pre-activation of neuron $k$ and in no other. An input $x_j$ **feeds every neuron.** It enters $z_1, z_2, \dots, z_m$ through the weights $w_{1j}, w_{2j}, \dots, w_{mj}$, and reaches the loss through all of them at once.

[Post 11](nn-011) had a variable with two paths to the loss, and the rule was: multiply along a path, and add over the paths. Here there are $m$ paths, one for each neuron:

$$\frac{\partial L}{\partial x_j} = \sum_{k=1}^{m} \frac{\partial L}{\partial z_k} \cdot \frac{\partial z_k}{\partial x_j}$$

The second factor is a partial derivative, so all weights and all other inputs hold still ([post 10](nn-010), section 3). In $z_k$, the input $x_j$ then appears once, multiplied by $w_{kj}$. So $\partial z_k / \partial x_j = w_{kj}$, and

$$\frac{\partial L}{\partial x_j} = \sum_{k=1}^{m} \frac{\partial L}{\partial z_k} \cdot w_{kj}$$

A nudge shows the same. If $x_j$ grows by a small $\Delta$, each $z_k$ moves by $w_{kj} \Delta$. Each move changes the loss by about $\partial L / \partial z_k$ times its size, and for small moves the changes add up. As in the kitchen, the terms have signs. A positive and a negative one can leave a sum near zero.

### 2.1. Why the weight gradient was not a sum

The rule for weights is the same. But a weight lies on a single path, so its sum has one term, which is a plain product:

| Variable | Appears in | Paths to the loss | Gradient |
|---|---|:---:|---|
| weight $w_{kj}$ | $z_k$ only | 1 | $(\partial L / \partial z_k) \cdot x_j$ |
| bias $b_k$ | $z_k$ only | 1 | $\partial L / \partial z_k$ |
| input $x_j$ | $z_1, \dots, z_m$ | $m$ | $\sum_k (\partial L / \partial z_k) \cdot w_{kj}$ |

This count is for one sample. In a batch, each sample uses the weight once, and the gradient becomes a sum over the samples.

> **Tip.** To remember which factor goes where, picture the wire from $x_j$ to $z_k$. It carries the product $w_{kj} x_j$. The gradient of one factor is the upstream value times the *other* factor.

What does this rule say when the input itself is 0?

> **Predict first.** In some other layer, an input of 0 feeds two neurons, with the weights 3 and 1. Their upstream gradients are 2 and 4. What is the gradient of the loss with respect to this input?
>
> - **A.** 0, because an input of 0 contributes nothing
> - **B.** 10
> - **C.** That depends on the other inputs, which we do not know

<details>
<summary>Check your prediction</summary>

**B.** $2 \cdot 3 + 4 \cdot 1 = 10$. A gradient tells you what happens when the input *moves*, and both neurons would notice that. Answer A is right about the two weights: their gradients contain the input as a factor, so they are 0. The other inputs matter only through the upstream gradients, which we know.

</details>

## 3. The matrix form

For one input, the sum is a dot product: the upstream row, with one entry per neuron, times the weights $w_{1j}, \dots, w_{mj}$ that leave input $j$. For all inputs at once, we put these lists of weights side by side as columns, and get a matrix product. The matrix with these columns has a row for each neuron. The matrix $\mathbf{W}$ of `Layer_Dense` has shape $(n, m)$, a row for each *input*, so we need its transpose:

$$\frac{\partial L}{\partial \mathbf{X}} = \frac{\partial L}{\partial \mathbf{Z}} \, \mathbf{W}^\top$$

For one sample, the shapes are $(1, m) \cdot (m, n) \rightarrow (1, n)$. The inner size $m$ disappears, because the product sums over the neurons. The result has the shape of $\mathbf{X}$.

All three gradients of a layer need $\partial L / \partial \mathbf{Z}$ first. That is why the backward pass runs from the loss towards the data.

### 3.1. One formula, two array layouts

The code line depends on how the weights are stored. In this post, $\mathbf{W}$ is always the array of `Layer_Dense`. Post 14 used the letter for the transposed array, one row per neuron. Our example keeps that array too, under the name `weights`.

| Layout | The array holds | Shape | Forward pass | Input gradient |
|---|---|:---:|---|---|
| One row per neuron (posts 01 to 03, [13](nn-013) and [14](nn-014)) | $\mathbf{W}^\top$ | $(m, n)$ | `X @ weights.T` | `dL_dZ @ weights` |
| One column per neuron (`Layer_Dense`, from [post 04](nn-004) on) | $\mathbf{W}$ | $(n, m)$ | `np.dot(inputs, self.weights)` | `np.dot(dvalues, self.weights.T)` |

One rule covers both: **multiply by the transpose of whatever the forward pass multiplied by.** Section 8 of post 14 translates the weight gradient between the same two layouts.

> **Watch out.** Forget the transpose, and `np.dot(dvalues, W)` stops with a shape error, unless the layer has as many inputs as neurons. We took our layer without its fourth input and sent the batch of Section 5 through it. The line ran, and the first row was 4.8, 14.4, 24.0 instead of 12.0, 14.4, 16.8. The shape fits, and even one entry does.

## 4. Worked example: the layer of posts [13](nn-013) and [14](nn-014)

Our layer has the inputs 1, 2, 3 and 4 and three ReLU neurons. Their outputs are added to $\hat{y}$, and the loss is $\hat{y}^2$. From post 13 we know that $\hat{y} = 21.6$ and that all gates are open, so the upstream gradient is $2\hat{y} = 43.2$ for each neuron.

[Section 2](#2-why-this-gradient-is-a-sum) as code is two loops, one over the inputs and one over the paths of each input:

```python
n_neurons, n_inputs = weights.shape
by_paths = np.zeros((1, n_inputs))
for j in range(n_inputs):
    for k in range(n_neurons):
        by_paths[0, j] += dL_dZ[0, k] * weights[k, j]
```

[Section 3](#3-the-matrix-form) is one line:

```python
dL_dX = dL_dZ @ weights                         # (1, 3) @ (3, 4) = (1, 4)
```

![The upstream row 43.2, 43.2, 43.2 times the array weights, shape 3 by 4, rows 0.1 to 0.4, 0.5 to 0.8 and 0.9 to 1.2, equals the input gradient 64.80, 77.76, 90.72, 103.68. The first column of the weights and the first entry of the result are outlined. Under the weights, the column sums 1.5, 1.8, 2.1 and 2.4; below, the central differences of section 7.1, with a largest gap of 1.0e-08.](diagrams/03-matrix-product.svg)

*One dot product per input. The outlined column holds the weights on the three paths of $x_1$.*

In [`input_gradient.py`](codebox), the loops, the product and the line of `Layer_Dense` agree exactly.

The three upstream values are equal here, so each result is 43.2 times the sum of a column. The loss reacts most strongly to $x_4$ because the weights that leave it are the largest, and not because $x_4 = 4$ is the largest input.

What does 64.8 mean? Raise only $x_1$, by 0.01, and the loss should rise by about $64.8 \cdot 0.01 = 0.6480$. The script measures 0.6482. The missing 0.000225 is $(1.5 \cdot 0.01)^2$. It comes from the square in the loss, which a first derivative does not see.

## 5. Batches

In training, $\mathbf{X}$ holds a batch of $N$ samples, one per row. Sample $i$ has the inputs $x_{ij}$ and the pre-activations $z_{ik}$, and its pre-activations depend on its own inputs only. So the sum stays inside one row:

$$\frac{\partial L}{\partial x_{ij}} = \sum_{k=1}^{m} \frac{\partial L}{\partial z_{ik}} \cdot w_{kj}$$

The matrix form does not change, and the shapes become $(N, m) \cdot (m, n) \rightarrow (N, n)$. The neuron axis $m$ is on the inside of the product and is summed away. The batch axis $N$ is on the outside and survives. Row $i$ of the result uses only row $i$ of the upstream gradient.

Here the input gradient parts from the other two, which post 14 summed over the batch. All samples use the same weight, so each sample pulls on it, and the pulls add. An input belongs to a single sample. The layer before also computed its outputs row by row, so it needs the answer row by row. Do not sum over the batch here, as in the bias line: the single row that is left would belong to no sample.

[`batch_and_handoff.py`](codebox) sends the three samples of post 14 through our layer. The loss is the mean of $\hat{y}_i^2$ over the batch. All gates are open, so the upstream gradient of sample $i$ is $2\hat{y}_i / N$ for every neuron:

![The upstream gradient of the batch, shape 3 by 3, with rows 12.00, 10.20 and 5.48 for the outputs 18.00, 15.30 and 8.22, times the array weights, shape 3 by 4, equals the input gradient, shape 3 by 4, with rows 18.000, 21.600, 25.200, 28.800; 15.300, 18.360, 21.420, 24.480; and 8.220, 9.864, 11.508, 13.152. Row 1 of the upstream gradient and row 1 of the result are outlined.](diagrams/04-batch-rows.svg)

*The code line is still `dL_dZ @ weights`. The outlined row is 12 times the column sums 1.5, 1.8, 2.1 and 2.4. Computed one sample at a time, the rows are the same, up to rounding.*

> **Predict first.** We add a fourth sample to the batch, and the loss is now the mean over four. What happens to the row of sample 1, which reads 18, 21.6, 25.2, 28.8?
>
> - **A.** Every entry shrinks to three quarters
> - **B.** Nothing, because no row takes anything from another sample
> - **C.** Something is added to it, and how much depends on the new sample

<details>
<summary>Check your prediction</summary>

**A.** The upstream value of sample 1 was $2 \cdot 18 / 3 = 12$, and now it is $2 \cdot 18 / 4 = 9$. So its row starts with 13.5. Answer B is right that the *numbers* of the new sample do not matter here. But the mean divides by how many samples there are.

</details>

> **Watch out.** The $1/N$ enters once, at the loss, and arrives inside the upstream gradient (post 14, section 6.3). Divide `dinputs` by $N$ again, and with three samples every entry is a third of what it should be. The shape is right, and all gradients of the earlier layers shrink with it.

## 6. The complete backward toolkit for a dense layer

Here are all three gradients, for $\mathbf{X}$ of shape $(N, n)$, $\mathbf{W}$ of shape $(n, m)$ and an upstream gradient of shape $(N, m)$:

| Gradient | Formula | `Layer_Dense` line | Shape | Goes to |
|---|:---:|---|:---:|---|
| Weights | $\mathbf{X}^\top \, (\partial L / \partial \mathbf{Z})$ | `np.dot(self.inputs.T, dvalues)` | $(n, m)$ | the optimiser |
| Biases | $\sum_{\text{rows}} \partial L / \partial \mathbf{Z}$ | `np.sum(dvalues, axis=0, keepdims=True)` | $(1, m)$ | the optimiser |
| Inputs | $(\partial L / \partial \mathbf{Z}) \, \mathbf{W}^\top$ | `np.dot(dvalues, self.weights.T)` | $(N, n)$ | the layer before |

These three lines are the **entire backward pass** of a dense layer, and each result has the shape of the array that it belongs to. They also show what a layer needs besides `dvalues`: the inputs that it saw, which it has to keep, and its weights, not yet updated. The bias line needs nothing more. [Post 16](nn-016) builds this into `Layer_Dense`.

> **Find the mistake.** A network has three dense layers. The middle one comes from an earlier project and is to keep its weights. "Nothing in it will be updated," says a colleague, "so I leave out its backward pass. The other two still have theirs, and they will learn." What is wrong with that?

<details>
<summary>Show the mistake</summary>

**One of the three lines does not serve the layer itself.** The gradients of the weights and the biases can go, because nobody will read them. But the first layer gets its upstream gradient through the middle one. Without `np.dot(dvalues, self.weights.T)` there, the message from the loss ends, and the first layer cannot learn.

</details>

### 6.1. What the input gradient is *not*

**It is not the backward step of the activation.** The upstream gradient that enters our formula has already come back through the layer's own activation. The input gradient that leaves has yet to pass the activation of the layer before. For ReLU, that step is the gate, and [post 17](nn-017) derives it for others. The activation changes the numbers that enter the product, and not the formula.

> **Predict first.** We take sample 1 of our batch alone, so $N = 1$. Its pre-activations are 2.5, 6.0 and 9.5, so $\hat{y} = 18$, and each upstream value is 36. The first input gradient is $36 \cdot (0.1 + 0.5 + 0.9) = 54$. Now we flip the signs of the four weights of neuron 2, and its pre-activation becomes $-5.6$. What is the first input gradient now?
>
> - **A.** 36
> - **B.** 12
> - **C.** 24

<details>
<summary>Check your prediction</summary>

**C.** The gate of neuron 2 is closed, so its path is gone, and the weights 0.1 and 0.9 remain. But $\hat{y}$ has fallen too, to $2.5 + 9.5 = 12$. The open neurons receive 24, and $24 \cdot (0.1 + 0.9) = 24$. Answer A forgets that the upstream value fell. Answer B still counts neuron 2, with its new weight of $-0.5$.

</details>

> **Watch out.** If *every* gate of a layer is closed for a sample, all terms are 0, and the layers before get no signal from that sample. If this holds for all samples, the dead layer blocks learning in every layer before it.

**It is not meaningless at the first layer,** although nothing in training reads it there. It is the gradient of the loss with respect to the data.

> **Good to know.** Methods outside this series use gradients with respect to the data. Some change an input slightly in the direction that raises the loss, to look for an **adversarial example**, an input that fools the network. Others draw a **saliency map**, which shows the parts of an input that the result reacts to most.

## 7. Make it run: the input gradient, checked

Besides the two scripts that you have met, [`what_can_go_wrong.py`](codebox) makes the mistakes of the boxes on purpose.

### 7.1. A finite difference on each input

Loops and product rest on the same derivation, so they could be wrong together. The central difference of [post 10](nn-010) knows nothing of paths. It moves one input by $h = 10^{-5}$ up and down, holds the others, and measures the slope. In this code, `forward(X)[2]` is the loss:

```python
def numerical_input_gradient(X, h=1e-5):
    """Central difference of the loss along each input in turn."""
    grad = np.zeros_like(X)
    for index in np.ndindex(*X.shape):
        step = np.zeros_like(X)
        step[index] = h                         # move one input, hold the others
        grad[index] = (forward(X + step)[2] - forward(X - step)[2]) / (2 * h)
    return grad
```

The largest gap to our formula is $1.0 \times 10^{-8}$, on numbers between 65 and 104. While all gates stay open, the loss is quadratic in each input, and for a quadratic function the central difference is exact. What remains is rounding error.

> **Tip.** Run such a check in float64. On our batch in float32, it misses a *correct* gradient by about 1.5, on entries of at most 28.8. There, a larger step of $10^{-2}$ brings the gap down to $1.1 \times 10^{-3}$. In float64, the step of $10^{-5}$ gives $2.8 \times 10^{-9}$ ([post 10](nn-010), section 6.1).

### 7.2. The batch

For the batch, all three lines of the backward pass agree with a central difference to within $3.1 \times 10^{-9}$.

### 7.3. Two layers: the hand-off

Now we put a second dense layer with two neurons behind the ReLU of the first. This is the network of the figure in [Section 1](#1-the-question-what-must-a-layer-pass-back-to-the-layer-before-it):

```python
dvalues2 = 2 * Y2 / N * np.ones_like(Z2)        # (3, 2): what the loss hands to layer 2
dweights2 = np.dot(A1.T, dvalues2)              # (3, 2): stays in layer 2
dinputs2 = np.dot(dvalues2, W2.T)               # (3, 3): leaves layer 2

dvalues1 = dinputs2 * (Z1 > 0)                  # through layer 1's ReLU gate
dweights1 = np.dot(X.T, dvalues1)               # (4, 3): layer 1 can now learn
dinputs1 = np.dot(dvalues1, W.T)                # (3, 4): the gradient at the data
```

Layer 2 receives a column for each of its own two neurons, and returns a column for each of the three neurons of layer 1. Layer 1 can fill its line for `dweights1` only because layer 2 has produced `dinputs2`.

Central differences through both layers agree. The gaps are $5.2 \times 10^{-10}$ for the weights of layer 2, $3.4 \times 10^{-10}$ for the weights of layer 1, and $4.9 \times 10^{-10}$ for the inputs. No step crosses the corner of a ReLU, where there is no slope to measure ([post 10](nn-010), section 3.1), because the pre-activation of layer 1 closest to zero is 1.16.

With one more layer, we would do the same again. The stock cook has a supplier, too.

## Case file: the circled zero

The foundry below is invented, and so are its numbers. The rules that you need come from this post.

A foundry casts bells. From five measurements of each casting, a small network predicts how far two of the bell's tones will be off. The first dense layer has two ReLU neurons. The second has two neurons as well, and no activation. Its weights stand in one column per neuron:

| Weights of the second layer | Neuron 1 | Neuron 2 |
|---|:---:|:---:|
| Input 1 | 2 | $-1$ |
| Input 2 | 1 | 3 |

The network learns badly. This is the log of the second layer for a batch of two castings:

| Casting | `dvalues2` | `dinputs2` |
|---|:---:|:---:|
| 1 | 3, 6 | 0, 21 |
| 2 | 1, $-1$ | 3, $-2$ |

The apprentice has circled the 0. "This input goes into both neurons, and neither weight is 0. That must be the bug."

> **Case question 1.** Where does the 0 come from?
>
> - **A.** Two contributions cancel
> - **B.** A closed gate has stopped the gradient
> - **C.** The transpose is missing, which a layer with two inputs and two neurons does not report

<details>
<summary>Check your answer</summary>

**A.** Neuron 1 contributes $3 \cdot 2 = 6$, and neuron 2 contributes $6 \cdot (-1) = -6$. The second layer has no gates, and those of the first come only after `dinputs2`, so B is out. Without the transpose, as in C, the first row would be 12, 15. The other three entries are right as well.

</details>

A central difference agrees with the weight and bias gradients of the second layer, and disagrees with those of the first. All gates of the first layer were open for both castings, and its log shows what it received:

| Casting | `dvalues1` |
|---|:---:|
| 1 | 3, 6 |
| 2 | 1, $-1$ |

> **Case question 2.** What do you change?
>
> - **A.** Add up the two rows before the first layer uses them, because both castings share its weights
> - **B.** Give the first layer `dinputs2`, passed through its gates
> - **C.** Nothing here, because the shape is right, so the mistake is in the first layer's own three lines

<details>
<summary>Check your answer</summary>

**B.** The first layer was handed `dvalues2`, the message that the second layer received and not the one that it sends. With open gates, it should have got 0, 21 and 3, $-2$. Answer A loses which row belongs to which casting, and the weight line adds up the samples by itself. Answer C trusts the shape. Both layers have two neurons, so both arrays are `(2, 2)`.

</details>

<details>
<summary>Close the case</summary>

The circled zero stays, and one name in the code changes, from `dvalues2` to `dinputs2`. With three neurons in the first layer, NumPy would have stopped at once. A check of the second layer alone finds nothing, so you ask for a central difference on the weights of *both* layers. You also ask for a fresh training run, because the first layer has been following the wrong messages.

</details>

## Common pitfalls

A last look at the traps, each of which you have now met:

1. Leaving out the transpose. In a square layer, the shape is right and the numbers are wrong.
2. Summing the input gradient over the batch. It keeps one row per sample.
3. Dividing by $N$ a second time, when the loss is already a mean.
4. Leaving out the input gradient of a layer that is not the first, even if that layer keeps its weights.
5. Taking an input gradient of 0 for a bug, when contributions cancel or gates are closed.

## Further reading

- Goodfellow, I., Bengio, Y., and Courville, A., *[Deep Learning](https://www.deeplearningbook.org/contents/mlp.html)*, section 6.5.4 (MIT Press, 2016). The same product with the transposed weights.
- Kinsley, H. and Kukieła, D., *[Neural Networks from Scratch in Python](https://nnfs.io/)*, chapter 9 (2020). The same derivation in the layout of `Layer_Dense`.
- LeCun, Y., Bottou, L., Orr, G. B., and Müller, K.-R., *["Efficient BackProp"](https://doi.org/10.1007/3-540-49430-8_2)*, in *Neural Networks: Tricks of the Trade* (Springer, 1998). Backpropagation module by module, with one gradient for the parameters and one for the input.
- Rumelhart, D., Hinton, G., and Williams, R., *["Learning Representations by Back-Propagating Errors"](https://doi.org/10.1038/323533a0)* (Nature, 1986). The paper that made backpropagation widely known.

## What to read next

- **[Post 16 - Coding backpropagation](nn-016):** the three lines of [Section 6](#6-the-complete-backward-toolkit-for-a-dense-layer) become `Layer_Dense.backward`, and `forward` learns to remember its inputs.
- **[Post 20 - Assembling full backpropagation](nn-020):** the hand-off of [Section 7.3](#73-two-layers-the-hand-off), repeated through a whole network, from the loss back to the first layer.
