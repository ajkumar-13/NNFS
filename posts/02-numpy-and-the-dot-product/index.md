# 02 - NumPy and the dot product

> **TL;DR.** One NumPy call, `np.dot`, can compute the weighted sums of a neuron, a layer, or a layer on a whole batch, and you never tell it which. It decides from the shapes of its arguments, by one rule that we learn in this post. We also meet calls that are worse than any error message: they run, they return numbers, and the numbers are wrong.

![Three equations, one per form of np.dot, drawn neurons-first with the weights and inputs of section 8 and no bias: the two vector forms side by side at the top, the matrix form across the bottom, each with its call, shapes and meaning beside or under it. Vector by vector, np.dot(w, x): the weights of neuron 1 as a row meet sample 1 as a column and give 2.800; shapes (4,) and (4,) give a scalar. Matrix by vector, np.dot(W, x): the 3 by 4 weight matrix meets the same column and gives 2.800, minus 1.790 and 1.885; shapes (3, 4) and (4,) give (3,). Matrix by matrix, np.dot(W, X.T): the same weights meet a 4 by 3 matrix whose columns are samples 1 to 3 and give a 3 by 3 result with one column per sample, the first column again 2.800, minus 1.790 and 1.885; shapes (3, 4) and (4, 3) give (3, 3).](diagrams/01-three-forms.svg)

*Three forms of one call, with one neuron per row and one sample per column. The same dot product, neuron 1 with sample 1, gives the 2.800 in all three results.*

<details>
<summary>In a hurry? The whole post in one minute</summary>

Reading the full post? Leave this closed, because it gives away the answers.

- **The shapes choose the computation.** Two vectors give one number (a neuron), a matrix and a vector give a vector (a layer on one sample), and two matrices give a matrix (a layer on a batch).
- **Inner sizes match, outer sizes form the result.** $(m, n)$ with $(n, p)$ gives $(m, p)$. If the two inner sizes differ, NumPy raises a `ValueError`.
- **Order is free for two vectors.** With a matrix in the call, swapping the arguments changes which numbers meet. In general that changes the answer or breaks the call.
- **A batch needs a transpose.** With one sample per row and one neuron per row of the weights, the call is `np.dot(inputs, weights.T)`.
- **A call that runs can be wrong.** If a layer has as many neurons as inputs, a forgotten `.T` raises nothing. The result even has the right shape.
- **One call replaces three loops.** On a batch of 1,000 samples, the loops took about a thousand times as long on our laptop. On a tiny layer, the factor was about 4.

**Have ten minutes?** Read [Section 6](#6-matrix-by-matrix-the-shape-rule-once-and-for-all) for the rule, and [Section 7](#7-the-transpose-and-when-to-reach-for-it) for the mistake that raises no error.

</details>

> **Before you start.**
>
> **Prerequisites:** [Post 01 - Neurons and layers](nn-001).
>
> **Safe to skip?** Yes, if you can predict the result shape of `np.dot` for any pair of 1-D and 2-D arrays, say which argument order a layer call needs, and explain why a batch call transposes the weights.
>
> **After reading, you will be able to:**
>
> - Name the three forms of np.dot and match each one to a neuron, a layer, or a batch.
> - Predict from the shapes alone whether a np.dot call succeeds and what shape it returns.
> - Explain why swapping the arguments is harmless for two vectors and changes or breaks the call once a matrix is involved.
> - Decide when a layer call needs the transpose of the weight matrix, and write the batch call that uses it.

---

## 1. The question: what does one `np.dot` call compute?

Three market stalls sell pears, loaves and cheese. Here is what they charge:

| | pear | loaf | cheese |
|---|:---:|:---:|:---:|
| Stall 1 | 1 | 2 | 3 |
| Stall 2 | 4 | 5 | 6 |
| Stall 3 | 7 | 8 | 9 |

To see what your shopping costs at a stall, you multiply each quantity by its price and add up. A layer does the same sums. The inputs are the quantities, each neuron is a stall with its own prices, the weights, and a batch is a queue of shoppers.

Now suppose that you copy the price table and swap its rows and columns by mistake. It still has three rows and three columns, so nothing looks out of place. You get three neat totals, and they are wrong.

NumPy would not notice either. It checks that the sizes fit, and it has no idea what a row means. [Post 01](nn-001) called `np.dot` for a neuron, a layer and a batch, and got a number, a vector and a matrix. So we ask: **which computation does `np.dot` run for a given pair of shapes, and when does a wrong call run without a word?**

The comparison has its limits. Weights can be negative, they are learned from data, and each neuron adds a bias. Also, a silly bill may catch your eye, while a silly layer output looks like any other row of numbers.

## 2. The dot product, formally

For two vectors $\mathbf{a}$ and $\mathbf{b}$ of the same length $n$, the dot product multiplies matching entries and adds the products:

$$\mathbf{a} \cdot \mathbf{b} = \sum_{i=1}^{n} a_i b_i.$$

The result is a single number, a **scalar**. Three pears, two loaves and one cheese at stall 2 cost $3 \cdot 4 + 2 \cdot 5 + 1 \cdot 6 = 28$.

Two facts follow from the definition:

- **Both vectors need the same length.** The sum runs over $i = 1$ to $n$ in both.
- **The order of the two vectors does not matter.** Each product $a_i b_i$ equals $b_i a_i$, so the two sums are the same.

> **Predict first.** You buy the same things at stall 2, but the price list is now sorted the other way: cheese 6, loaf 5, pear 4. Your quantities are still pears, loaves, cheese. What does `np.dot([3, 2, 1], [6, 5, 4])` do?
>
> - **A.** It raises an error, because pears meet the price of cheese
> - **B.** It returns 32
> - **C.** It returns 28, because the order does not matter in a dot product

<details>
<summary>Check your prediction</summary>

**B.** $3 \cdot 6 + 2 \cdot 5 + 1 \cdot 4 = 32$. NumPy sees two vectors of length 3 and is satisfied. Answer C mixes up two kinds of order. You may swap the two *vectors*, but not the entries *inside* one of them.

</details>

The same number has a geometric form:

$$\mathbf{a} \cdot \mathbf{b} = \|\mathbf{a}\| \, \|\mathbf{b}\| \cos\theta,$$

where $\|\mathbf{a}\|$ is the length of the vector drawn as an arrow, and $\theta$ is the angle between the two arrows. A neuron needs only "multiply, then add". The angle becomes useful in [post 10](nn-010), where it shows which way is downhill.

> **Good to know.** The dot in the notation comes from the vector analysis that Josiah Willard Gibbs worked out for his physics students in the 1880s. There, lengths and angles were the point.

## 3. The three forms of `np.dot`

An **axis** is one direction in which an array is counted. A vector has one axis, and its shape is $(n,)$. A matrix has two, first rows and then columns, and its shape is $(m, n)$. `np.dot` looks at the axes and picks one of these forms:

| Form | Shapes in | Shape out | What it computes | In a network |
|---|---|---|---|---|
| Vector by vector | $(n,)$ and $(n,)$ | scalar | $\sum_i a_i b_i$ | one neuron, one sample |
| Matrix by vector | $(m, n)$ and $(n,)$ | $(m,)$ | one dot product for each row of the matrix | $m$ neurons, one sample |
| Matrix by matrix | $(m, n)$ and $(n, p)$ | $(m, p)$ | one dot product for each row of the first with each column of the second | $m$ neurons, $p$ samples |

In every row, `np.dot` gives the weighted sums. The bias is added afterwards.

One rule covers all three. **The last axis of the first argument meets the first axis of the second.** The two must have the same length. Their entries are multiplied in pairs and summed, so both axes disappear, and whatever is left forms the result. This is also called *contracting* the two axes. A vector has a single axis, which is its first and its last.

### 3.1. What `np.dot` is *not*

**It is not `*`.** The star multiplies position by position and sums nothing. It needs two shapes that are equal, or that NumPy can stretch to fit ([post 05](nn-005)).

> **Watch out.** Take 3 samples of 4 features and 3 neurons of 4 weights. Both arrays have shape $(3, 4)$, so `inputs * weights` runs and returns a $(3, 4)$ array that is no layer output. With five samples, the same line raises an error.

**It is not always the same as `@`.** For vectors and matrices, `np.dot`, `np.matmul` and the operator `@` agree. They part in two places:

- *Three or more axes.* `@` treats each argument as a stack of matrices. `np.dot` pairs the last axis of the first with the second-to-last axis of the second, and keeps all others. Shapes $(2, 3, 4)$ and $(2, 4, 5)$ give $(2, 3, 5)$ with `@`, and $(2, 3, 2, 5)$ with `np.dot`. For stacks of matrices, use `@`.
- *A plain number as an argument.* `np.dot` accepts it, and `np.matmul` refuses.

> **Good to know.** `np.dot` is older than `@`, which came with Python 3.5 in 2015. The NumPy documentation now recommends `@` or `np.matmul` for two matrices. We write `np.dot` like the book that this series follows (Kinsley and Kukieła, 2020). For our dense layers, both give the same result.

## 4. Vector by vector: order does not matter

The script [`vector_dot.py`](codebox) tries both orders:

```python
import numpy as np

a = [1, 2, 3]
b = [4, 5, 6]

print(np.dot(a, b))   # 1*4 + 2*5 + 3*6 = 32
print(np.dot(b, a))   # 4*1 + 5*2 + 6*3 = 32
print(np.inner(a, b), np.array(a) @ np.array(b))   # two other spellings of the same sum
```

```text
32
32
32 32
```

For two vectors, `np.inner` and `@` give the same number, so pick one spelling and keep to it. The functions accept plain Python lists, while `@` needs an array on at least one side.

So for a single neuron, you need not remember which comes first, the weights or the inputs. The next section ends that comfort.

## 5. Matrix by vector: order matters

Now one of the arguments becomes a matrix, in [`order_matters.py`](codebox):

```python
import numpy as np

a = np.array([1, 2, 3])

B = np.array([[ 4,  5,  6],
              [ 7,  8,  9],
              [10, 11, 12]])

print(np.dot(a, B))   # vector first: one dot product per column of B
print(np.dot(B, a))   # matrix first: one dot product per row of B
```

```text
[48 54 60]
[32 50 68]
```

Both calls succeed, both return three numbers, and the numbers differ in every position. The rule of Section 3 says why. With the vector first, `a` meets the *first* axis of `B`, so it runs down each column. With the matrix first, `a` meets the *last* axis of `B`, so it runs along each row.

![Two panels with the same vector a, holding 1, 2, 3, and the same 3 by 3 matrix B, holding 4 to 12. Left, np.dot(a, B): a drawn as a row meets each column of B and gives 48, 54, 60; column 1 of B is outlined, with the worked line 1 times 4 plus 2 times 7 plus 3 times 10 equals 48. Right, np.dot(B, a): each row of B meets a drawn as a column and gives 32, 50, 68; row 1 of B is outlined, with 4 times 1 plus 5 times 2 plus 6 times 3 equals 32. Each operand carries its shape underneath, a (3,), B (3, 3) and the result (3,), and a caption line notes that both calls run only because B is square.](diagrams/02-order-matters.svg)

*The vector meets the columns of the matrix, or its rows. It is drawn as a row or a column only to show which numbers meet.*

In general, entry $j$ of `np.dot(a, B)` is $\sum_i a_i B_{ij}$, and entry $j$ of `np.dot(B, a)` is $\sum_i B_{ji} a_i$.

Both orders ran because `B` is square, so the vector of length 3 fits either axis. A matrix that is not square lets only one of them through:

```python
C = np.array([[1, 2, 3],
              [4, 5, 6]])      # shape (2, 3): no longer square

print(np.dot(C, a))            # (2, 3) with (3,): the 3s meet, result (2,)
try:
    np.dot(a, C)               # (3,) with (2, 3): 3 meets 2
except ValueError as error:
    print("ValueError:", error)
```

```text
[14 32]
ValueError: shapes (3,) and (2,3) not aligned: 3 (dim 0) != 2 (dim 0)
```

> **Tip.** Read the message from the right. It ends with the two sizes that failed to meet, and `dim` says on which axis each one sits, counted from 0. Here the vector brings 3, and the first axis of the matrix has size 2.

This is the layer call of post 01. With one neuron per row, `W` has shape $(m, n)$, a sample `x` has shape $(n,)$, and `np.dot(W, x)` returns the $m$ weighted sums. The other order raises an error unless $m = n$. And if $m = n$, it runs and, in general, returns something else. Remember that second case.

## 6. Matrix by matrix: the shape rule, once and for all

Take `A` of shape $(m, n)$ and `B` of shape $(n, p)$. The product has shape $(m, p)$, and its entry in row $i$, column $j$ is the dot product of row $i$ of `A` with column $j$ of `B`:

$$(\mathbf{A}\mathbf{B})_{ij} = \sum_{k=1}^{n} A_{ik} B_{kj}.$$

The index $k$ runs along a row of `A` and down a column of `B`. That is why both must have the same length $n$, and why that axis is gone from the result.

![Two rows. Top, np.dot(A, B): A of shape (3, 4), holding 1 to 12, times B of shape (4, 3), holding 1 to 12, gives the 3 by 3 result 70, 80, 90; 158, 184, 210; 246, 288, 330, with row 1 of A and column 1 of B outlined and the worked line 1 times 1 plus 2 times 4 plus 3 times 7 plus 4 times 10 equals 70. Bottom, np.dot(B, A): the same matrices swapped give a 4 by 4 result, drawn without values, with a note that the post prints only its shape. Every shape label sets the inner sizes in purple and the outer sizes in green, and a purple bracket labelled inner joins the two inner sizes of each product. At the right, the general rule, (m, n) times (n, p) gives (m, p), with m and p bracketed as outer, forming the result, and the two n bracketed as inner, equal and summed away.](diagrams/03-shape-rule.svg)

*Write the two shapes side by side, and look at the two numbers in the middle.*

In one sentence: **inner dimensions match, outer dimensions become the result.** The script [`shape_rule.py`](codebox) multiplies the two matrices of the figure in both orders:

```python
print(np.dot(A, B))                 # (3, 4) with (4, 3): inner 4s meet, result (3, 3)
print(np.dot(B, A).shape)           # (4, 3) with (3, 4): inner 3s meet, result (4, 4)
```

```text
[[ 70  80  90]
 [158 184 210]
 [246 288 330]]
(4, 4)
```

The results do not even have the same shape.

The vector forms obey the same rule. A vector of length $n$ acts like a $(1, n)$ row when it comes first, and like an $(n, 1)$ column when it comes second. That extra 1 is only a way of thinking: it does not appear in the shape of the result.

## 7. The transpose, and when to reach for it

The **transpose** of a matrix swaps its rows and columns. Entry $(i, j)$ of $\mathbf{W}^\top$ is entry $(j, i)$ of $\mathbf{W}$, so an $(m, n)$ matrix becomes an $(n, m)$ matrix. NumPy writes it `.T`.

> **Find the mistake.** A layer has weights `W` of shape $(3, 4)$, and a sample `x` has shape $(4,)$. The call `np.dot(x, W)` raises an error. "The sample has to stand upright," says a colleague, and writes `np.dot(x.T, W)`. The error is exactly the same. Why?

<details>
<summary>Show the mistake</summary>

**A vector has no second axis to swap with.** `x.T` still has shape $(4,)$, so nothing has changed: 4 meets 3. The cure is the order. In `np.dot(W, x)`, the last axis of `W` has size 4 and meets the 4 entries of `x`.

</details>

From [`transpose.py`](codebox):

```python
import numpy as np

W = np.array([[1, 2, 3, 4],
              [5, 6, 7, 8],
              [9, 10, 11, 12]])

print(W.shape, W.T.shape)
print(W.T)
print(np.shares_memory(W, W.T))     # True: .T is a view of the same numbers
print(np.array([1, 2, 3]).T.shape)  # a 1-D array has no second axis to swap
```

```text
(3, 4) (4, 3)
[[ 1  5  9]
 [ 2  6 10]
 [ 3  7 11]
 [ 4  8 12]]
True
(3,)
```

The `True` says that `.T` copies nothing. It is a second view of the same numbers, so it costs no arithmetic.

> **Watch out.** A plain Python list has no `.T`, so wrap it in `np.array(...)` first. Forgetting that raises an `AttributeError`. Two operators are quieter: on lists, `[1, 2] + [3, 4]` gives `[1, 2, 3, 4]`, and `[1, 2] * 3` gives `[1, 2, 1, 2, 1, 2]`, with no error. `np.dot` converts lists by itself; `+` and `*` do not.

### Why a layer needs it

Posts 01 to 03 store the **weights with one row per neuron**: `W` has shape $(m, n)$, for $m$ neurons with $n$ inputs each. The inputs come with **one row per sample**: `X` has shape $(N, n)$. Capital $N$ counts samples, and small $n$ counts the inputs, also called features. Post 01 wrote $n_\text{neurons}$ for $m$ and $n_\text{inputs}$ for $n$, and later posts do so again.

- **One sample.** `np.dot(W, x)` is $(m, n) \cdot (n,) \to (m,)$. No transpose is needed.
- **A batch.** `np.dot(X, W)` is $(N, n) \cdot (m, n)$, where $n$ meets $m$. The shared size $n$ has to come inside, so we transpose the weights: `np.dot(X, W.T)` is $(N, n) \cdot (n, m) \to (N, m)$.

Either way, each output is the dot product of one sample with one neuron's row of weights. Forget the transpose in the batch of [Section 8](#8-batching-end-to-end), and NumPy stops you: `shapes (3,4) and (3,4) not aligned: 4 (dim 1) != 3 (dim 0)`. That is the friendly failure.

### The failure that says nothing

Back to the market. Read the price table as the weights of a layer, one neuron per stall. The sample is one pear and nothing else.

> **Predict first.** `square` is `[[1, 2, 3], [4, 5, 6], [7, 8, 9]]`, with one neuron per row, and the batch `x` is `[[1.0, 0.0, 0.0]]`. What does the *correct* layer call return, before any bias?
>
> - **A.** `[[1. 4. 7.]]`
> - **B.** `[[1. 2. 3.]]`
> - **C.** `[[1. 5. 9.]]`

<details>
<summary>Check your prediction</summary>

**A.** Only the first input is on, so each neuron answers with its first weight. In the market, that is the price of a pear at each of the three stalls. Answer B is the three weights of neuron 1.

</details>

[`silent_failures.py`](codebox) runs the correct call, and the one with the forgotten transpose:

```python
print("with .T:   ", np.dot(x, square.T))           # every neuron's first weight
print("without .T:", np.dot(x, square))             # neuron 1's three weights
```

```text
with .T:    [[1. 4. 7.]]
without .T: [[1. 2. 3.]]
```

No error, no warning, and the right shape. When a layer has as many neurons as inputs, its weight matrix is square, and the shape rule is satisfied with the transpose and without it. The wrong call pairs each sample with a *column* of the weights, which belongs to no neuron. We asked three stalls for the price of a pear, and got the price list of stall 1.

NumPy compares sizes. It does not know which axis holds the neurons, so a call that runs has passed only half of the test. The other half is yours.

> **Tip.** Test a layer with a batch size, a number of inputs and a number of neurons that are all different, and none of them 1. A forgotten transpose then raises an error, and so does a `*` in place of `np.dot`, which could otherwise stretch an axis of size 1. Also compare one output with a dot product that you worked out by hand.

### Two conventions

One row per neuron is a choice. PyTorch's `nn.Linear` stores its weights this way, with shape `(out_features, in_features)`, and computes `x @ W.T + b`. Keras's `Dense` stores one *column* per neuron, with shape `(input_dim, units)`, and computes `dot(x, W) + b` without a transpose. From [post 04](nn-004) on, our own layer class uses the second layout, and the `.T` leaves the forward call.

In [post 14](nn-014), the same shape rule decides which matrix is transposed in the gradient of the weights.

## 8. Batching, end to end

The figure at the top put the neurons first, with one *column* per sample. From here on, the samples come first, and each keeps its own row from the inputs to the outputs:

![Section 8's batch, samples-first, laid out as one line read left to right: the inputs, shape (3, 4), one row per sample, times weights.T, shape (4, 3), one column per neuron, plus the bias row 2.0, 3.0, 0.5, added to every row, equals the outputs, shape (3, 3): 4.800, 1.210, 2.385; 8.900, minus 1.810, 0.200; 1.410, 1.051, 0.026. Above, the stored weights, shape (3, 4), one row per neuron, lead through an arrow labelled transpose down to weights.T. The row of sample 1 and the column of neuron 1 are outlined, and their output 4.800 is bold, worked out as 1.0 times 0.20 plus 2.0 times 0.80 plus 3.0 times minus 0.50 plus 2.5 times 1.00 plus the bias 2.0. A note beside the stored weights says that without the transpose the 4 meets a 3 and NumPy raises ValueError.](diagrams/04-batch-transpose.svg)

*One sample per row, and one neuron per column of `weights.T`. The transpose brings the two 4s together.*

```python
import numpy as np

inputs = np.array([[ 1.0,  2.0,  3.0,  2.5],     # Sample 1
                   [ 2.0,  5.0, -1.0,  2.0],     # Sample 2
                   [-1.5,  2.7,  3.3, -0.8]])    # Sample 3

weights = np.array([[ 0.2,   0.8,  -0.5,   1.0 ],
                    [ 0.5,  -0.91,  0.26, -0.5 ],
                    [-0.26, -0.27,  0.17,  0.87]])

biases = np.array([2.0, 3.0, 0.5])

outputs = np.dot(inputs, weights.T) + biases
print(outputs)
```

```text
[[ 4.8    1.21   2.385]
 [ 8.9   -1.81   0.2  ]
 [ 1.41   1.051  0.026]]
```

Each row belongs to one sample, and each column to one neuron. The biases have shape $(3,)$ and are added to every row, so each neuron's bias lands in its own column. NumPy calls this broadcasting, and [post 05](nn-005) explains it.

Three more lines of [`batch_layer.py`](codebox) check the bookkeeping:

```python
print(inputs.shape, weights.T.shape, outputs.shape)
print(np.dot(weights, inputs[0]) + biases)       # sample 1 alone: no transpose
print(np.allclose(np.dot(weights, inputs.T).T, np.dot(inputs, weights.T)))
```

```text
(3, 4) (4, 3) (3, 3)
[4.8   1.21  2.385]
True
```

Sample 1 on its own gives the first row of the batch, the result that post 01 worked out by hand. The `True` checks, on these numbers, a rule that holds for all matrices: $(\mathbf{W}\mathbf{X}^{\top})^{\top} = \mathbf{X}\mathbf{W}^{\top}$. Both sides pair the same samples with the same neurons. So a layer call has two forms:

$$\text{single sample:} \quad \mathbf{W}\mathbf{x} + \mathbf{b} \qquad \text{batch:} \quad \mathbf{X}\mathbf{W}^{\top} + \mathbf{b}$$

Training normally works on batches, so our layers take a batch from here on.

> **Predict first.** Only sample 2 is left to process. It arrives with double brackets, as `one = np.array([[2.0, 5.0, -1.0, 2.0]])`. What is the shape of `np.dot(one, weights.T) + biases`?
>
> - **A.** $(3,)$, because it is a single sample
> - **B.** There is no shape, because the call raises an error: a single sample needs no transpose
> - **C.** $(1, 3)$

<details>
<summary>Check your prediction</summary>

**C.** The double brackets make `one` a matrix of shape $(1, 4)$, a batch that happens to hold one sample. The batch form applies: $(1, 4) \cdot (4, 3) \to (1, 3)$. Its only row is the second row of the output above. Answer A describes a sample of shape $(4,)$ in the call `np.dot(weights, x)`.

</details>

## 9. The shape diary for `np.dot`

| Setting | First argument | Second argument | Call | Output |
|---|---|---|---|---|
| Single neuron, single sample | $(n,)$ | $(n,)$ | `np.dot(w, x)` | scalar |
| Layer of $m$, single sample | $(m, n)$ | $(n,)$ | `np.dot(W, x)` | $(m,)$ |
| Layer of $m$, batch of $N$ | $(N, n)$ | $(n, m)$ | `np.dot(X, W.T)` | $(N, m)$ |
| Two general matrices | $(m, n)$ | $(n, p)$ | `np.dot(A, B)` | $(m, p)$ |

When a shape error appears, print every `.shape` in the line and walk down this table. Look first for a missing transpose or a swapped order.

> **Watch out.** The $(m,)$ in the second line is neither a row nor a column, and `.T` does not make it one. A vector where a column was intended can be a silent bug of its own ([post 05](nn-005)).

## 10. Make it run: the speed gap measured

A batched layer hides three loops: over the samples, over the neurons, and over the inputs. [`loop_vs_dot.py`](codebox) writes them out in plain Python, checks that they give the same numbers as `np.dot`, up to rounding, and then times both.

The large case sends 1,000 samples with 100 features through 64 neurons: 64,000 dot products of 100 terms each. In one run on a laptop, the loops took 260.6873 ms and `np.dot` took 0.2462 ms, a factor of 1,059. On the small layer of Section 8, the factor was only about 4. As in [post 01](nn-001), the fixed cost of a call outweighs so little arithmetic.

<details>
<summary>Show the script's output</summary>

The times differ on every run and every machine.

```text
(3, 4) by (4, 3): 36 multiply-adds, same numbers: True
  nested loops       0.0060 ms
  np.dot             0.0015 ms
  the loops take 4 times as long
(1000, 100) by (100, 64): 6,400,000 multiply-adds, same numbers: True
  nested loops     260.6873 ms
  np.dot             0.2462 ms
  the loops take 1,059 times as long
```

</details>

Twenty-six runs on that laptop (6 cores, 12 threads) gave factors of about 900 to 1,600 for the large case, and a few runs on a busy computer anything from about 700 to 2,100. Remember the rough size, not the exact figure.

Why so much? For every product, the loops execute several interpreter instructions and create new Python number objects. `np.dot` makes one call into compiled code that walks through the memory of the arrays directly and handles several numbers at a time.

> **Good to know.** That compiled code follows an old plan. **BLAS**, the Basic Linear Algebra Subprograms, was specified for Fortran in 1979 with operations on vectors, the dot product among them (Lawson et al., 1979). Matrix by vector followed in 1988, and matrix by matrix in 1990. NumPy's standard builds hand floating-point `np.dot` calls to an optimised BLAS library, and GPU libraries offer the same kinds of routine.

## Case file: the fourth ferry route

The ferry company below is invented, and so are its prices. The rules that you need come from this post.

A ferry company has charged for freight by script since last January. The array `freight` has one row per shipper and one column per class of pallet: dry, chilled, hazardous. The array `tariff` has one row per route, with the price of a pallet of each class in euros:

| | dry | chilled | hazardous |
|---|:---:|:---:|:---:|
| North | 20 | 30 | 50 |
| Bay | 24 | 40 | 70 |
| Island | 10 | 25 | 60 |

The script computes `np.dot(freight, tariff)` and reads the result as one row per shipper and one column per route. The invoice uses the column of the route that was sailed. Nobody has touched that line since. This week the company added a fourth route as a fourth row, and the script stopped:

```text
ValueError: shapes (25,3) and (4,3) not aligned: 3 (dim 1) != 4 (dim 0)
```

"The new route broke the invoices," says the manager. "Take it out again, and everything works as before." You are asked to sign that off.

> **Case question 1.** What do you say about the invoices of the past year?
>
> - **A.** They are fine, because the script ran without an error until the fourth route came
> - **B.** They were computed from the wrong part of the table from the start
> - **C.** They are fine, because 25 shippers and 3 routes gave a result of the right shape

<details>
<summary>Check your answer</summary>

**B.** With one route per row, the call needs `tariff.T`, and it never had it. With three routes and three classes, the table was square and the shape rule could not object. Each shipper was paired with a column of the table, which holds one class on three routes. A total can still be right by luck: one dry pallet on the North route costs 20 euros either way. The fourth route only made the mistake visible. Answer C trusts the shape, which is the same for both calls.

</details>

> **Case question 2.** In March, a shipper sent 2 dry pallets and 1 hazardous pallet on the North route, so its row of `freight` is `[2, 0, 1]`. What did the script charge?
>
> - **A.** 50 euros
> - **B.** 90 euros
> - **C.** 160 euros

<details>
<summary>Check your answer</summary>

**A.** The script paired the shipment with the first *column* of the table, the prices of a dry pallet on the three routes: $2 \cdot 20 + 0 \cdot 24 + 1 \cdot 10 = 50$. The right price uses the row of the North route: $2 \cdot 20 + 0 \cdot 30 + 1 \cdot 50 = 90$. On the Island route it goes the other way: the same shipment costs 80 euros, and the script charges 160.

</details>

<details>
<summary>Close the case</summary>

You do not sign. The new route stays, the call becomes `np.dot(freight, tariff.T)`, and the invoices of the past year are computed again. The differences can go in both directions, so the manager gets two lists: who paid too little, and who paid too much. You also add a small test that uses two routes and three classes, so that a missing transpose cannot hide behind a square table.

</details>

## Common pitfalls

A last look at the traps, each of which you have now met:

1. Trusting a call because it ran, when a square weight matrix lets a missing transpose through.
2. Swapping the arguments when one of them is a matrix.
3. Writing `*` where `np.dot` was meant, which runs whenever the two shapes happen to fit.
4. Using `.T`, `+` or `*` on a plain list as if it were an array.
5. Mixing one row per neuron with one column per neuron in the same project.
6. Expecting `np.dot` to act like `@` on arrays with three or more axes.

## Further reading

- Goodfellow, I., Bengio, Y., and Courville, A., *[Deep Learning](https://www.deeplearningbook.org/contents/linear_algebra.html)*, chapter 2, "Linear Algebra" (MIT Press, 2016).
- Harris, C. R., et al., *["Array Programming with NumPy"](https://doi.org/10.1038/s41586-020-2649-2)* (Nature, 2020).
- Kinsley, H. and Kukieła, D., *[Neural Networks from Scratch in Python](https://nnfs.io/)*, chapter 2 (2020).
- Lawson, C., Hanson, R., Kincaid, D., and Krogh, F., *["Basic Linear Algebra Subprograms for FORTRAN Usage"](https://doi.org/10.1145/355841.355847)* (ACM Transactions on Mathematical Software, 1979).
- NumPy documentation: [`numpy.dot`](https://numpy.org/doc/stable/reference/generated/numpy.dot.html) and [`numpy.matmul`](https://numpy.org/doc/stable/reference/generated/numpy.matmul.html), which is also the `@` operator (latest).
- Strang, G., *[Introduction to Linear Algebra](https://math.mit.edu/~gs/linearalgebra/ila6/indexila6.html)*, chapter 1 (Wellesley-Cambridge, 6th edition, 2023).

## What to read next

- **[Post 03 - Stacking layers and the forward pass](nn-003):** two calls of the batch form in a row, so that the output of one layer becomes the input of the next.
- **[Post 05 - Array summation, keepdims, and broadcasting](nn-005):** the rule that let the $(3,)$ biases be added to every row of the $(3, 3)$ output.
