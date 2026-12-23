# 14 - Matrices in backpropagation

> **TL;DR.** Twelve gradients can be written out one by one. Ten million cannot, and that is what a large layer needs. In this post we fold all the weight and bias gradients of a layer into two short lines of NumPy, and check them against the numbers of [post 13](nn-013) and against a measurement. The surprise comes when we feed in many samples at once, and the danger is that a wrong version of these lines can return an array of exactly the right shape.

![An outer product drawn as three grids: the upstream gradient transposed as a (3, 1) column holding 43.2 for neurons 1, 2 and 3, the input X as a (1, 4) row holding 1, 2, 3, 4 above the result, and the (3, 4) weight gradient in which every row reads 43.2, 86.4, 129.6, 172.8. The entry for neuron 2 and input 3 is outlined and worked out beside the grids as 43.2 times 3 = 129.6, with the shapes (3, 1) times (1, 4) giving (3, 4) and the code line dL_dW = dL_dZ.T @ X.](diagrams/01-matrix-weight-gradient.svg)

*The twelve weight gradients of post 13 as one table. Each number inside is the number on its left times the number above it.*

<details>
<summary>In a hurry? The whole post in one minute</summary>

Reading the full post? Leave this closed, because it gives away the answers.

- **All weight gradients of a layer are one matrix product:** `dL_dW = dL_dZ.T @ X`. For a single sample, it is a table of all products of one upstream value and one input.
- **The bias gradients are one sum:** `dL_db = np.sum(dL_dZ, axis=0)`.
- **A batch needs no new code.** The product sums over the axis that it contracts, and that axis counts the samples.
- **The layer adds, and the loss decides about averaging.** The $1/N$ of a mean loss is already inside the upstream gradient.
- **The other weight layout gives the transpose:** `X.T @ dL_dZ`, for the `Layer_Dense` of this series.
- **A fitting shape proves little.** Without the transpose, a batch of three samples and three neurons gives a `(3, 4)` array of wrong numbers. A central difference finds the mistake.

**Have ten minutes?** Read [Section 6](#6-extending-to-batches) for the batch, and [Section 8](#8-the-convention-reconciliation) for the two layouts.

</details>

> **Before you start.**
>
> **Prerequisites:** [Post 13 - Backpropagation through a layer of neurons](nn-013).
>
> **Safe to skip?** Yes, if you can write the weight and bias gradients of a dense layer as two NumPy lines in either weight layout, give the shape of each, and say why neither line changes when one sample becomes a batch.
>
> **After reading, you will be able to:**
>
> - Compute the weight and bias gradients of a dense layer for one sample or a batch with two NumPy lines.
> - Read off the shape of each gradient array from the shapes of the inputs and the layer.
> - Explain why the matrix form of the weight gradient sums the contributions of a batch automatically.
> - Convert the two gradient lines between the row-per-neuron and the column-per-neuron weight layouts.

---

## 1. The question: how do twelve gradients become one matrix product?

A large multiplication table hangs on a classroom wall. Years of sunlight have bleached one square, in the row of the 7 and the column of the 8. Nobody minds. You look at the edge of the table, find the 7 on the left and the 8 at the top, and multiply.

Any square can be repaired like this. The twenty numbers along the edges are enough to rebuild all hundred products of a ten by ten table.

The weight gradients of [post 13](nn-013) form such a table. For the weight from input $j$ to neuron $k$, we found

$$\frac{\partial L}{\partial w_{kj}} = \frac{\partial L}{\partial z_k} \cdot x_j$$

The first factor stands at the left edge, one per neuron. The second stands at the top, one per input. A layer of 10,000 neurons over 1,000 inputs has 10,000,000 weights, but only 11,000 numbers along the edges.

So we want one operation that fills the whole table. The question is: **which matrix product does that, and what becomes of it when many samples arrive at once?**

## 2. The weight gradient as a matrix product

We keep the layout of post 13. The weights have **one row per neuron and one column per input**, shape $(m, n)$ for $m$ neurons over $n$ inputs. The `Layer_Dense` class of [post 04](nn-004) stores the transpose, and [Section 8](#8-the-convention-reconciliation) converts everything to that layout.

Bold capitals stand for whole arrays. Even a single sample keeps two axes, as a table with one row:

| Quantity | Shape | Meaning |
|---|:---:|---|
| $\mathbf{X}$ | $(1, n)$ | one sample, $n$ inputs |
| $\partial L / \partial \mathbf{Z}$ | $(1, m)$ | the **upstream gradient**, one slope of the loss per pre-activation $z_k$ |
| $\partial L / \partial \mathbf{W}$ | $(m, n)$ | one row per neuron, one column per input |

Post 13 used the name upstream gradient for $2\hat{y}$ alone. From here on it means $\partial L / \partial \mathbf{Z}$, with the gates already multiplied in.

Neuron $k$ computes $z_k = \sum_j w_{kj} x_j + b_k$. The weight $w_{kj}$ appears in this pre-activation and in no other, and there it multiplies $x_j$. So the chain rule has a single path to follow:

$$\frac{\partial L}{\partial w_{kj}} = \frac{\partial L}{\partial z_k} \cdot \frac{\partial z_k}{\partial w_{kj}} = \frac{\partial L}{\partial z_k} \cdot x_j$$

A table of all products of a column and a row is called their **outer product**. Our column is the upstream gradient, turned upright by a transpose. Our row is $\mathbf{X}$:

$$\frac{\partial L}{\partial \mathbf{W}} = \left(\frac{\partial L}{\partial \mathbf{Z}}\right)^{\top} \mathbf{X}$$

The shape rule of [post 02](nn-002) agrees: $(m, 1) \cdot (1, n) \rightarrow (m, n)$. This is a case of a rule that holds for every parameter in this series: **a gradient has the shape of the array it updates.** That is why the update of [post 09](nn-009) can be written as `weights -= lr * dL_dW`.

### 2.1. Why this is an outer product, not a dot product

Here are two ways to multiply two vectors. Take $\mathbf{a} = (1, 2, 3)$ and $\mathbf{b} = (4, 5, 6)$:

- The **dot product** multiplies matching positions and adds up: $4 + 10 + 18 = 32$. It is one number.
- The **outer product** multiplies every entry of $\mathbf{a}$ by every entry of $\mathbf{b}$ and adds nothing. It is a table with the rows $(4, 5, 6)$, $(8, 10, 12)$ and $(12, 15, 18)$.

The gradient needs the second, because each weight needs a number of its own. The two vectors may also differ in length. In code we write `dL_dZ.T @ X`. For arrays with two axes, `@` is the same product as `np.dot`.

> **Predict first.** A layer has 3 neurons and 3 inputs. Somebody stores the single sample flat, as `x = np.array([1, 2, 3])`, and the upstream gradient flat as well, as `g = np.array([2, 0, 1])`. Both have shape `(3,)`. What does `g.T @ x` return?
>
> - **A.** The `(3, 3)` table of all nine products
> - **B.** The single number 5
> - **C.** A `ValueError`, because a flat array has no transpose

<details>
<summary>Check your prediction</summary>

**B.** A transpose reverses the order of the axes, as in post 02. With only one axis there is nothing to reverse, so `g.T` is `g` again. Two flat arrays give the dot product of post 02, $2 \cdot 1 + 0 \cdot 2 + 1 \cdot 3 = 5$. The update would then subtract the same amount from all nine weights, without any error. Give both the shape `(1, 3)`, and you get the table of answer A.

</details>

The cure is a habit: one row per sample, also when there is only one.

## 3. Where $\partial L / \partial \mathbf{Z}$ comes from

The left edge of our table has to be computed first. In the example of post 13, three ReLU outputs $a_k$ are added to $\hat{y}$, and the loss is $L = \hat{y}^2$. So three factors lie between the loss and $z_k$:

$$\frac{\partial L}{\partial z_k} = \frac{\partial L}{\partial \hat{y}} \cdot \frac{\partial \hat{y}}{\partial a_k} \cdot \frac{\partial a_k}{\partial z_k}$$

They are $2\hat{y}$, the slope 1 of a sum, and the ReLU gate, which is 1 for a positive $z_k$ and 0 otherwise. The figure follows our sample to the loss and back:

![Two lanes for the single sample. Forward, left to right: Z = 3.1, 7.2, 11.3, ReLU gives A = 3.1, 7.2, 11.3, the sum gives y-hat = 21.6, and squaring gives L = 466.56. Backward, right to left: times 2 y-hat gives 43.2, times 1 through the sum gives 43.2 for each neuron, and times the open ReLU gate gives the upstream gradient 43.2, 43.2, 43.2, outlined. A line underneath multiplies the three factors, 43.2 times 1 times 1.](diagrams/02-upstream-gradient.svg)

*Whatever follows the layer reaches it as one array, here of shape (1, 3).*

Replace the ReLU, the sum or the loss by something else, and the layer does the same with other numbers. So one backward pass for a dense layer serves at every depth.

## 4. Numerical verification (single input)

With the upstream gradient in hand, twelve gradients take one line of [`single_sample.py`](codebox):

```python
dL_dW = dL_dZ.T @ X                                # (3, 1) @ (1, 4) = (3, 4)
```

The figure at the top shows the result. Every row reads 43.2, 86.4, 129.6, 172.8, as in post 13. The script also multiplies weight by weight, and the two tables are identical.

> **Predict first.** Another layer has 2 neurons and 3 inputs. For one sample, the first row of its weight gradient is 4, 10, $-6$. The second row starts with 2, and the entry after it is illegible. What stood there?
>
> - **A.** 10, because the rows are equal, as in our example
> - **B.** 8, because this row is 2 lower than the first
> - **C.** 5

<details>
<summary>Check your prediction</summary>

**C.** Both rows are the same inputs, each multiplied by the upstream value of its neuron. The second row starts with half of 4, so its upstream value is half as large, and every entry is half of the one above: 2, 5, $-3$. The rows of a single sample are multiples of one another. They are equal only if the upstream values are.

</details>

## 5. Bias gradients

The bias $b_k$ is added to $z_k$ and multiplied by nothing, so it acts like a weight whose input is always 1:

$$\frac{\partial L}{\partial b_k} = \frac{\partial L}{\partial z_k} \cdot 1 = \frac{\partial L}{\partial z_k}$$

For one sample, the bias gradients are the upstream gradient itself, here 43.2 three times. Only the shape has to change, from `(1, 3)` to the `(3,)` of the biases.

> **Tip.** `dL_dZ.flatten()` makes that change, but for one sample only. `np.sum(dL_dZ, axis=0)` gives the same three numbers here, because a sum over one row changes nothing. Write the sum from the start, and the line survives the next section.

## 6. Extending to batches

In training, a layer usually sees a batch of $N$ samples, with one row for each. The inputs grow to $(N, n)$ and the upstream gradient to $(N, m)$. The two gradients keep their shapes, $(m, n)$ and $(m,)$, because the layer has one set of weights and biases, however many samples pass through it. So the $N$ tables have to become one.

We repeat the derivation with one more index. Sample $i$ has its own pre-activations $z_{ik} = \sum_j x_{ij} w_{kj} + b_k$. The same weight $w_{kj}$ now appears in all of $z_{1k}, \dots, z_{Nk}$, once per sample. It reaches the loss along $N$ paths, and the chain rule of [post 11](nn-011) adds the terms of all paths:

$$\frac{\partial L}{\partial w_{kj}} = \sum_{i=1}^{N} \frac{\partial L}{\partial z_{ik}} \cdot x_{ij}$$

Now compare this with the definition of a matrix product. Entry $(k, j)$ of $\mathbf{P}\mathbf{Q}$ is $\sum_i P_{ki} Q_{ij}$. Take $\mathbf{P} = (\partial L / \partial \mathbf{Z})^{\top}$, whose entry $(k, i)$ is $\partial L / \partial z_{ik}$, and $\mathbf{Q} = \mathbf{X}$. Then our sum is entry $(k, j)$ of

$$\frac{\partial L}{\partial \mathbf{W}} = \left(\frac{\partial L}{\partial \mathbf{Z}}\right)^{\top} \mathbf{X}$$

This is the formula of Section 2, and not a letter has changed. Only the shapes have: $(m, N) \cdot (N, n) \rightarrow (m, n)$. The transpose has turned the batch axis of the upstream gradient to the inside, where it meets the batch axis of $\mathbf{X}$. A matrix product sums over its inner axis, or **contracts** it. So the product adds up the samples without being told to. With one sample, the sum had a single term.

For the biases, the input is 1 in every sample, so nothing scales the terms:

$$\frac{\partial L}{\partial b_k} = \sum_{i=1}^{N} \frac{\partial L}{\partial z_{ik}}$$

In code this is `np.sum(dL_dZ, axis=0)`. By the rule of [post 05](nn-005), the named axis disappears, and axis 0 counts the samples. Both gradients are sums over the batch. One is hidden in a product, and the other is written out.

> **Watch out.** Do not forget the `axis=0`. `np.sum(dL_dZ)` returns a single number, which broadcasts, so all biases move by the same amount. `axis=1` gives one number per *sample*, and with as many samples as neurons, that fits the biases too. In both cases NumPy raises no error.

### 6.1. Worked batch example

[`batch.py`](codebox) uses three samples of four inputs, and an upstream gradient that we make up: every neuron receives 1 from the first sample, 2 from the second and 3 from the third.

```python
X = np.array([[ 1.0,  2.0,  3.0,  2.5],
              [ 2.0,  5.0, -1.0,  2.0],
              [-1.5,  2.7,  3.3, -0.8]])     # shape (3, 4): three samples, four inputs

dL_dZ = np.array([[1.0, 1.0, 1.0],
                  [2.0, 2.0, 2.0],
                  [3.0, 3.0, 3.0]])          # shape (3, 3): one row per sample, one column per neuron

dL_dW = dL_dZ.T @ X                # (3, 3) @ (3, 4) = (3, 4)
dL_db = np.sum(dL_dZ, axis=0)      # shape (3,)
```

```text
Weight gradients:
[[ 0.5 20.1 10.9  4.1]
 [ 0.5 20.1 10.9  4.1]
 [ 0.5 20.1 10.9  4.1]]
Bias gradients: [6. 6. 6.]
```

The three rows are equal only because the upstream gradient has three equal columns.

The example hides a trap. It has three samples *and* three neurons, so `dL_dZ` is square. Leave out the transpose, and `dL_dZ @ X` still runs. The shape is right, and the first row is 1.5, 9.7, 5.3, 3.7. The product now pairs the neurons of one array with the samples of the other, which means nothing.

> **Tip.** Test a layer with a batch size, a number of inputs and a number of neurons that are three different numbers. Without the transpose, the inner sizes are then $m$ and $N$, and NumPy raises a `ValueError`. That is the better outcome.

### 6.2. The sum, one sample at a time

Does one product really equal three tables added together? The script also adds the three outer products in a loop, and the largest difference is 0.0. The figure shows how the first row comes about:

![Top: the made-up upstream gradient transposed, shape (m, N) = (3, 3), one row per neuron holding 1, 2, 3, times the batch X, shape (N, n) = (3, 4), equals the weight gradient, shape (m, n) = (3, 4), whose rows all read 0.5, 20.1, 10.9, 4.1; a bracket joins the two N axes as the batch axis, contracted and summed. Bottom: 1 times row 1 of X gives 1.0, 2.0, 3.0, 2.5, 2 times row 2 gives 4.0, 10.0, minus 2.0, 4.0, 3 times row 3 gives minus 4.5, 8.1, 9.9, minus 2.4, and their sum is 0.5, 20.1, 10.9, 4.1, row 1 of the product.](diagrams/03-batch-sums-samples.svg)

*Below the product, its first row is built one sample at a time: each gives its input row, scaled by its upstream value.*

> **Find the mistake.** "A batch only adds things up," says a colleague, "so I add first and multiply once." The line is `np.outer(np.sum(dL_dZ, axis=0), np.sum(X, axis=0))`. It returns a `(3, 4)` array, and for a single sample it agrees with Section 4 exactly. What is wrong with it?

<details>
<summary>Show the mistake</summary>

**A sum of products is not the product of the sums.** On our batch, the first entry becomes $(1 + 2 + 3) \cdot (1 + 2 - 1.5) = 9$, and the gradient is $1 \cdot 1 + 2 \cdot 2 + 3 \cdot (-1.5) = 0.5$. The colleague multiplies the upstream value of every sample by the inputs of every sample. That makes nine products, and only three of them pair a sample with itself. With one sample there is nothing to mix up, so that test passes.

</details>

The call `np.outer(dL_dZ, X)` is also right for one sample only. It flattens both arrays first. On our batch it returns shape `(9, 12)`, every number times every other, with nothing added.

### 6.3. Sum or mean?

The layer delivers the **sum** over the samples, so more samples usually mean a larger gradient. The loss decides whether that sum is a mean. The loss of [post 08](nn-008) is a mean over the batch, so its derivative carries a factor $1/N$, which the chain rule passes on into every entry of the upstream gradient. Adding $N$ terms that each carry $1/N$ gives a mean.

> **Watch out.** Do not divide by $N$ again in the layer. If our upstream values came from a mean loss, they would already be 1/3, 2/3 and 1, and the first weight gradient would be 0.1667. A second division makes it 0.0556, and training goes on, with steps that are $N$ times too small.

## 7. The two-line backward pass

Here is the whole backward pass for the parameters of a dense layer:

```python
dL_dW = dL_dZ.T @ X              # weight gradient: (m, n)
dL_db = np.sum(dL_dZ, axis=0)    # bias gradient:   (m,)
```

The lines are the same for every layer width and every batch size. They leave two jobs to others. The upstream gradient must already contain the derivative of whatever follows the layer, as in Section 3. And nothing here produces $\partial L / \partial \mathbf{X}$, the gradient that a layer hands to the layer before it ([post 15](nn-015)).

## 8. The convention reconciliation

This series uses two layouts for the weights, and the gradient lines look different in each:

| | Row per neuron | Column per neuron |
|---|:---:|:---:|
| Where | posts 01 to 03, [13](nn-013) and 14 | `Layer_Dense`, from [post 04](nn-004) on |
| `weights.shape` | $(m, n)$ | $(n, m)$ |
| Forward pass on a batch | `X @ weights.T + biases` | `X @ weights + biases` |
| Weight gradient | `dL_dZ.T @ X`, shape $(m, n)$ | `X.T @ dL_dZ`, shape $(n, m)$ |
| Bias gradient | `np.sum(dL_dZ, axis=0)`, shape $(m,)$ | `np.sum(dL_dZ, axis=0, keepdims=True)`, shape $(1, m)$ |

The two weight gradients are transposes of each other, by the rule $(\mathbf{P}\mathbf{Q})^{\top} = \mathbf{Q}^{\top}\mathbf{P}^{\top}$:

$$\left[\left(\frac{\partial L}{\partial \mathbf{Z}}\right)^{\top} \mathbf{X}\right]^{\top} = \mathbf{X}^{\top} \, \frac{\partial L}{\partial \mathbf{Z}}$$

The shapes on the right are $(n, N) \cdot (N, m) \rightarrow (n, m)$. The batch axis is again on the inside, so it is still summed. Each number is the same as before and has only changed its place, from row $k$, column $j$ to row $j$, column $k$.

The bias line differs for a reason of its own: `Layer_Dense` stores its biases as a $(1, m)$ row, and `keepdims=True` gives the gradient that shape.

> **Predict first.** A layer has 3 neurons over 3 inputs and stores one *column* per neuron. Somebody pastes in the line of the other layout, `dL_dZ.T @ X`. The shapes fit, and the update runs. How many of the nine weights get their own gradient, whatever the numbers are?
>
> - **A.** None, because every gradient lands on another weight
> - **B.** Three
> - **C.** All nine, because the shapes agree

<details>
<summary>Check your prediction</summary>

**B.** The pasted line returns the transpose of the right gradient. Exchanging rows and columns leaves the diagonal in place, so the weights from input 1 to neuron 1, from 2 to 2 and from 3 to 3 get what belongs to them. The other six trade places in pairs. On the layer of this post, with 3 neurons and 4 inputs, the update raises a `ValueError` instead.

</details>

[`conventions.py`](codebox) runs the batch of [Section 6.1](#61-worked-batch-example) through both. The forward passes agree, and after one update in each layout, the two copies of the layer still hold the same weights.

## 9. Make it run: the two lines against a numerical gradient

So far we have compared our lines with the chain rule, written out weight by weight. Both sides rest on the same derivation, so they could be wrong together. [`gradient_check.py`](codebox) asks a witness who does not know the chain rule: the central difference of [post 10](nn-010), which needs only the forward pass.

The script sends the batch of Section 6.1 through the layer of post 13. For each sample, the three ReLU outputs are added to $\hat{y}_i$, and the loss is the *mean* of $\hat{y}_i^2$. So the upstream gradient carries the $1/N$ of [Section 6.3](#63-sum-or-mean):

```python
dL_dZ = (2 * Y / N) * np.where(Z > 0, 1.0, 0.0)   # shape (N, 3)
```

Here `Y` is the column of the three sums $\hat{y}_i$, which are 18, 15.3 and 8.22. All gates are open. Times $2/3$, the sums give rows filled with 12, 10.2 and 5.48. By hand, the first weight gradient is $12 \cdot 1.0 + 10.2 \cdot 2.0 + 5.48 \cdot (-1.5) = 24.18$, and each bias gradient is $12 + 10.2 + 5.48 = 27.68$.

Then the script moves each of the fifteen parameters by $h = 10^{-5}$ up and down, in float64, and measures the loss. The measured slopes agree with the two lines to a relative error of about $10^{-10}$. The series accepts a backward pass below $10^{-7}$ ([post 21](nn-021)).

This check compares values and not shapes, so it also catches a missing transpose on a square upstream gradient. For the traps of this post, [`what_can_go_wrong.py`](codebox) shows which ones NumPy lets through.

## Case file: the warm nights at the mill

The society below is invented, and so are its numbers. The rules that you need come from this post.

A nature society records bats at an old mill. Each call is reduced to five numbers, and a dense layer with four neurons, one row of weights for each, learns to tell four kinds of bat apart. An expert supplies the right answers. All calls of a night form one batch, and each morning the layer takes one step of gradient descent. A cool night brings about 40 calls, and a warm one about 400.

"After cool nights it gets a little better," the society writes. "After warm ones it is often worse than before." A volunteer has tested one night with 40 calls, and then the same night with every call copied ten times, on the same weights:

| Batch | Shape of the weight gradient | Gradient of the first weight | Bias gradient of the first neuron |
|---|:---:|:---:|:---:|
| 40 calls | `(4, 5)` | 0.8 | $-0.4$ |
| the same calls, ten times each | `(4, 5)` | 8.0 | $-4.0$ |

> **Case question 1.** Which explanation fits the table?
>
> - **A.** The weight line does not contract the batch axis
> - **B.** The bias line has lost its `axis=0`
> - **C.** The loss adds up the calls and does not average them

<details>
<summary>Check your answer</summary>

**C.** The layer is meant to add up what it receives. With a mean loss, each upstream value would have been ten times smaller in the second run, and both gradients would have stayed the same. They grew tenfold, so the $1/N$ is missing. With A, the shape would not be `(4, 5)` in both runs. With B, only the bias gradient would be wrong, and the weight gradient grew as well.

</details>

The society wants to keep one learning rate for all nights, cool or warm.

> **Case question 2.** Which repair do you sign?
>
> - **A.** Average the loss over the calls of the night, and leave the layer as it is
> - **B.** Divide the weight gradient by $N$ inside the layer
> - **C.** Use a learning rate that is ten times smaller

<details>
<summary>Check your answer</summary>

**A.** The $1/N$ then reaches both lines through the upstream gradient, and fits every night. Answer B forgets the biases, whose steps would still grow with the number of calls. Answer C tames the warm nights and makes the steps of the cool ones ten times smaller.

</details>

<details>
<summary>Close the case</summary>

You sign the change to the loss, with two notes. The first is about the learning rate. On a night with 40 calls, the gradient is now 40 times smaller than before, 0.02 for the first weight, so the rate has to be chosen anew. The second is the volunteer's test, which stays in the program: copy every call, and the gradient must not change, up to rounding. Whether warm nights stop doing harm is for the next warm nights to show.

</details>

## Common pitfalls

A last look at the traps, each of which you have now met:

1. Leaving out the transpose, which stays silent when there are as many samples as neurons.
2. Storing a single sample flat. A transpose does nothing to one axis.
3. Adding up the samples before multiplying, or using `np.outer` on a batch. Both are right for one sample only.
4. Forgetting `axis=0` in the bias sum.
5. Dividing by the batch size a second time, when the loss is already a mean.
6. Using the gradient line of one weight layout on weights of the other. A square layer does not object.

## Further reading

- Goodfellow, I., Bengio, Y., and Courville, A., *[Deep Learning](https://www.deeplearningbook.org/contents/mlp.html)*, section 6.5 (MIT Press, 2016). Backpropagation and other ways of computing derivatives.
- Kinsley, H. and Kukieła, D., *[Neural Networks from Scratch in Python](https://nnfs.io/)*, chapter 9 (2020).
- Magnus, J. R. and Neudecker, H., *[Matrix Differential Calculus with Applications in Statistics and Econometrics](https://doi.org/10.1002/9781119541219)* (Wiley, 3rd edition, 2019).
- Petersen, K. B. and Pedersen, M. S., *[The Matrix Cookbook](https://www.math.uwaterloo.ca/~hwolkowi/matrixcookbook.pdf)* (2012).

## What to read next

- **[Post 15 - Gradients with respect to inputs](nn-015):** the third matrix product of a dense layer, the one that hands the gradient to the layer before.
- **[Post 16 - Coding backpropagation](nn-016):** the two lines of this post, in the column-per-neuron layout, become part of `Layer_Dense.backward`.
