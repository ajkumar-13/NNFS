# 01 - Neurons and layers

> **TL;DR.** A neural network is built from one small calculation, repeated many times: multiply, add up, add one more number. In this post we do it by hand, then in plain Python, and then in a single line of NumPy, Python's standard library for calculating with numbers. We also find out when NumPy is worth using, and meet a mistake that returns a table of the right size with the wrong numbers in it.

![The four-input neuron of section 5. Inputs 1.0, 2.0, 3.0, 2.5 are multiplied row by row by the weights 0.2, 0.8, minus 0.5, 1.0, giving the products 0.2, 1.6, minus 1.5, 2.5. Lines carry the products into a node marked sigma plus b, the bias 2.0 enters from above, and an arrow labelled sigma plus b equals 2.8 plus 2.0 leads to the output z, 4.8. Under the node and the output, the whole sum is written out, ending in 4.8 under the output box, and the bottom line counts one weight per input and one bias, 4 plus 1, 5 parameters.](diagrams/01-one-neuron.svg)

*One neuron. Each input is multiplied by its own number, its **weight**. The sign $\Sigma$ means "add these up", and one last number, the **bias** $b$, is added at the end. Weights and biases are the only numbers that the networks of this series learn.*

<details>
<summary>In a hurry? The whole post in one minute</summary>

Reading the full post? Leave this closed, because it gives away the answers.

- **A neuron is a weighted sum plus a bias.** Multiply each input by its weight, add the products, and add the bias once.
- **A layer is several neurons that read the same inputs.** Each has its own weights and its own bias. Three neurons over four inputs have 12 weights and 3 biases.
- **In NumPy, a whole layer is one line,** `np.dot(weights, inputs) + biases`.
- **NumPy pays off when the layer is large.** On our computer, with 100,352 weights, it was 177 to 340 times faster than Python loops. With 12 weights it was never even twice as fast.
- **A batch needs a transpose.** Several samples go through in one call, `np.dot(inputs, weights.T) + biases`.
- **The right shape does not prove the right numbers.** Transpose the wrong array, and three samples through three neurons still give a 3 by 3 table, with six wrong numbers in it.

**Have ten minutes?** Read [Section 4](#4-coding-a-neuron-with-three-inputs) for one neuron, [Section 6](#6-from-a-neuron-to-a-layer) for a layer, and [Section 10](#10-handling-batches-and-the-shape-diary) for batches.

</details>

> **Before you start.**
>
> **Prerequisites:** none. This is the first post of the series. You need Python lists, `for` loops and functions, and no NumPy.
>
> **Safe to skip?** Yes, if you can write `np.dot(inputs, weights.T) + biases` for a batch, give the shape of every array in that line, and say why a layer of three neurons over four inputs has 15 parameters.
>
> **After reading, you will be able to:**
>
> - State in one sentence what a neuron computes and what a layer computes.
> - Compute the output of a neuron or a layer by hand from its inputs, weights, and biases.
> - Count the weights and biases of a layer from its number of inputs and its number of neurons.
> - Code a neuron and a layer in plain Python and then as one NumPy dot product plus the biases.
> - Predict the shape of every intermediate array as a single sample becomes a batch.

---

## 1. The question: what does a neuron compute, and why build it from scratch?

At a small village pool, a diver has just landed flat on their belly. Three judges hold up their cards: 1, 2 and 3.

The first judge is new, so that mark counts only a fifth. The second has coached divers for thirty years, and that mark counts 0.8. The third loves a big splash. The more this judge enjoys a dive, the worse it usually was, so the mark counts *minus* a half. And everybody gets 2 points for having climbed the ladder. The final score is

$$1 \times 0.2 + 2 \times 0.8 + 3 \times (-0.5) + 2 = 2.3$$

Real diving rules treat their judges alike. Our pool does not, and so you have just computed the output of a neuron. The marks are its **inputs**, the numbers that say how much each mark counts are its **weights**, and the 2 points for the ladder are its **bias**.

If you have seen a neural network in code before, it may have looked more like this:

```python
model = tf.keras.Sequential([
    tf.keras.layers.Dense(128, activation='relu'),
    tf.keras.layers.Dense(10, activation='softmax'),
])
model.compile(optimizer='adam', loss='categorical_crossentropy')
model.fit(X_train, y_train)
```

You need not understand a word of it, and we will not run it. Given TensorFlow and some data, these three statements train a network. A **network** is layers of neurons, each layer feeding the next, and **training** adjusts its weights and biases, step by step, until its outputs are good. The statements also leave you with questions. What does `categorical_crossentropy` compute? Why `adam`? How does `fit` find better weights?

This series answers them by building every part in Python and NumPy, with no framework doing the thinking. We start with the smallest part: **what does a single neuron compute, and what changes when several neurons share the same inputs?** Computing outputs from inputs like this is called the **forward pass**.

## 2. Where the neuron came from

Two papers stand at the beginning:

- **1943: a neuron wired by hand.** Warren McCulloch and Walter Pitts described a neuron as a yes-or-no unit. It fires when enough of its ordinary inputs are active and no blocking input is. Its basic form has a fixed threshold and no weights to adjust.
- **1958: a neuron that learns.** In Frank Rosenblatt's **perceptron**, the strength of the signals changes with experience.

In its textbook form, a perceptron adds up its weighted inputs and says yes if the sum reaches a threshold $\theta$. "Sum at least $\theta$" is the same as "sum minus $\theta$ at least 0", so the threshold is a bias $b = -\theta$. **That weighted sum plus a bias is still the core of the layers in this series.**

> **Good to know.** The name is an old analogy. A biological neuron also has many inputs, one output, and a response like a threshold. Beyond that the two have little in common.

## 3. The neuron, formally

At the pool there were three marks. In general a neuron has $n_\text{inputs}$ inputs. We number them $x_1$, $x_2$ and so on, and their weights $w_1$, $w_2$ in the same way. The neuron computes

$$z = \sum_{i=1}^{n_\text{inputs}} w_i x_i + b.$$

Read the $\Sigma$ part as "for each $i$ from 1 to $n_\text{inputs}$, take $w_i$ times $x_i$, and add up the products". That is the **weighted sum**. Add $b$ once, and you have the output $z$.

The inputs come from the data and change on every pass. The weights and the bias are learned in training and then left alone. They are the **parameters** of the neuron, and they have different jobs:

- **A weight says how its input counts.** A large weight makes the input matter, a weight near zero ignores it, and a negative one makes it count against the output.
- **The bias shifts the output by the same amount, whatever the inputs are.** If every input is zero, all the products vanish and the output is exactly $b$. A neuron without a bias could only answer zero there.

Why one bias, and not one for each input? Suppose every input had its own offset $c_i$. Then

$$\sum_i w_i (x_i + c_i) = \sum_i w_i x_i + \sum_i w_i c_i.$$

The last term contains no input, so it is one constant again, whatever the offsets are. One bias does the same job.

> **Watch out.** The bias goes in once, after the products have been added up. It is not added to each input, and not to each product. Both mistakes run without an error.

### 3.1. What a neuron is *not*

- **It is not a classifier on its own.** It returns a number, not a label such as "cat". Turning outputs into probabilities takes an extra function on top, an *activation function* ([post 06](nn-006)). Scoring the answer takes a *loss function* ([post 08](nn-008)).
- **It is not non-linear.** With a single input, the graph of the output is a straight line. The exact word is *affine*: linear, plus a constant. If you feed such neurons into one another with nothing in between, the result can do no more than a single step of the same kind, as [post 03](nn-003) shows.
- **It has not learned anything yet.** In this post the weights are given. Later they start as small random numbers ([post 04](nn-004), [post 33](nn-033)), and training improves them ([post 09](nn-009), [post 12](nn-012)). There our pool stops being a good picture: nobody sits down and decides what each input is worth.

## 4. Coding a neuron with three inputs

Here is the belly flop in Python:

```python
inputs = [1, 2, 3]
weights = [0.2, 0.8, -0.5]
bias = 2

output = (inputs[0] * weights[0]
          + inputs[1] * weights[1]
          + inputs[2] * weights[2]
          + bias)

print(output)
```

```text
2.3
```

The products are $0.2$, $1.6$ and $-1.5$. They add up to $0.3$, and the bias makes it $2.3$.

Python counts from zero, so `inputs[0]` is what the mathematics calls $x_1$. And it is the *position* that ties a weight to its input: `weights[1]` belongs to `inputs[1]`, whatever that input means.

> **Predict first.** On the next dive, every judge doubles the mark: 2, 4 and 6 instead of 1, 2 and 3. The weights and the bias stay as they are. What is the score now?
>
> - **A.** 2.6
> - **B.** 4.6, because every mark has doubled
> - **C.** 2.3, because the weights have not changed

<details>
<summary>Check your prediction</summary>

**A.** The weighted sum doubles from 0.3 to 0.6, and the bias stays at 2. The whole score would double only if the bias were zero. Here most of it came from the ladder, and the ladder does not care how you land.

</details>

> **Good to know.** Ask Python for `0.2 + 1.6 - 1.5` and it prints `0.30000000000000004`. A computer stores numbers in binary with limited precision, and neither 0.2 nor 1.6 fits exactly. Adding the bias happens to round the result back to `2.3`. Such tiny errors are normal.

## 5. Coding a neuron with four inputs

A fourth judge takes a seat, chosen from the audience. The mark is 2.5, and it counts in full. In code, both lists grow by one number:

```python
inputs = [1.0, 2.0, 3.0, 2.5]
weights = [0.2, 0.8, -0.5, 1.0]
bias = 2.0
```

The sum gains one product, $2.5 \times 1.0$, so the output rises to $2.3 + 2.5 = 4.8$. This is the neuron in the figure at the top.

The bias did not get a partner. The rule is **one weight per input, one bias per neuron**, so a neuron with $n_\text{inputs}$ inputs has $n_\text{inputs} + 1$ parameters. Here that is five.

## 6. From a neuron to a layer

The pool now wants to give three prizes, all from the same four marks: for the best dive, for the most entertaining failure, and for the favourite of the audience. Each prize weighs the marks in its own way. For the entertaining failure, praise from the experienced coach even counts against you.

That is a **layer**: a group of neurons that all receive the same inputs, while each keeps its own weights and its own bias. Because every input reaches every neuron, it is also called a **dense** layer.

![Two panels. On the left, four inputs x1 to x4, holding 1.0, 2.0, 3.0, 2.5, each connect to all three neuron boxes, sigma plus b1, sigma plus b2 and sigma plus b3, twelve lines, with neuron 2's lines in the weight colour and a note that they are row 2 of W; the boxes give z1, z2 and z3. On the right, the same layer as z equals W x plus b: W is a 3 by 4 grid with one row of weights per neuron, x holds 1.0, 2.0, 3.0, 2.5, b holds 2.0, 3.0, 0.5, and z holds 4.800, 1.210, 2.385. Row 2 of W, b2 and z2 are outlined: minus 1.79 plus 3.0 is 1.21.](diagrams/02-a-layer.svg)

*The same layer drawn twice. On the left, every line carries one weight. On the right, the same twelve weights stand in a table with one row per neuron. Follow neuron 2 in both. The bold letters and the sizes in brackets are explained at the end of this section.*

Each of the three neurons has four weights, one bias and one output. That makes $3 \times 4 = 12$ weights and 3 biases, **together 15 parameters**.

> **Predict first.** The pool invites a fifth judge, and all three prizes will use the new mark. How many parameters does the layer gain?
>
> - **A.** 1
> - **B.** 3
> - **C.** 4

<details>
<summary>Check your prediction</summary>

**B.** Each of the three neurons needs a weight for the new input. Answer C adds a bias as well, but biases belong to neurons, and there is no new neuron. The layer now has $3 \times 5 + 3 = 18$ parameters.

</details>

In general, a layer has $n_\text{neurons} \times n_\text{inputs}$ weights and $n_\text{neurons}$ biases, so $n_\text{neurons}(n_\text{inputs} + 1)$ parameters. This grows quickly. The first layer of our later project on handwritten digits, called MNIST, has 128 neurons that read 784 pixels. That takes $128 \times 784 = 100{,}352$ weights and 128 biases.

### The same thing in short form

Give each weight two numbers, first the neuron and then the input. So $w_{23}$ (read "two, three", not twenty-three) is the weight of neuron 2 for input 3, and the output of neuron 2 is

$$z_2 = w_{21} x_1 + w_{22} x_2 + w_{23} x_3 + w_{24} x_4 + b_2$$

Neurons 1 and 3 follow the same pattern. The short form for all of them together is

$$\mathbf{z} = \mathbf{W} \mathbf{x} + \mathbf{b}.$$

A bold small letter is a **vector**, a list of numbers: $\mathbf{x}$ holds the inputs, $\mathbf{b}$ the biases, and $\mathbf{z}$ the outputs. The bold capital $\mathbf{W}$ is a **matrix**, a table of numbers, with one row for each neuron. $\mathbf{W}\mathbf{x}$ means: go through the rows, and take the weighted sum of $\mathbf{x}$ with each.

The size of such an object is its **shape**, rows first and then columns. $\mathbf{W}$ has shape $(3, 4)$, and $\mathbf{x}$, a list of four numbers, has shape $(4,)$. The comma is only Python's way of writing a single size.

## 7. A layer, by hand

In Python, the weight table becomes a list of lists, one inner list for each neuron:

```python
inputs = [1, 2, 3, 2.5]

weights = [[0.2, 0.8, -0.5, 1],         # Neuron 1
           [0.5, -0.91, 0.26, -0.5],    # Neuron 2
           [-0.26, -0.27, 0.17, 0.87]]  # Neuron 3

biases = [2, 3, 0.5]
```

| Neuron | Weighted sum | Plus bias | Output |
|---|---|---|---|
| 1 | $1(0.2) + 2(0.8) + 3(-0.5) + 2.5(1) = 2.8$ | $+ 2$ | $4.8$ |
| 2 | $1(0.5) + 2(-0.91) + 3(0.26) + 2.5(-0.5) = -1.79$ | $+ 3$ | $1.21$ |
| 3 | $1(-0.26) + 2(-0.27) + 3(0.17) + 2.5(0.87) = 1.885$ | $+ 0.5$ | $2.385$ |

The second column is what the layer would return without its biases.

[`layer_by_hand.py`](codebox) types out all twelve products and prints `[4.8, 1.21, 2.385]`. For fifty neurons, that would be a long afternoon.

## 8. The same operation, three implementations

Typing out every sum was the first way. The second is two loops, which work for a layer of any size. The third, one NumPy call, follows in Section 9. `zip` walks through two lists side by side, one pair at a time.

```python
layer_outputs = []
for neuron_weights, neuron_bias in zip(weights, biases):
    neuron_output = 0
    for n_input, weight in zip(inputs, neuron_weights):
        neuron_output += n_input * weight
    neuron_output += neuron_bias
    layer_outputs.append(neuron_output)

print(layer_outputs)
```

```text
[4.8, 1.21, 2.385]
```

The outer loop visits the neurons, and the inner loop adds up the products of one neuron.

## 9. Why NumPy wins

Python loops are slow for this kind of work. On every pass, Python looks up what `*` and `+` mean for these two objects, and creates a new object for each result.

**NumPy** is the standard Python library for calculating with numbers. Its central object is the **array**, a block of numbers of one type. NumPy hands the whole block to compiled code, which was translated into machine instructions beforehand, instead of a Python loop. This is called **vectorisation**.

The operation we need is the **dot product**, $\mathbf{w} \cdot \mathbf{x} = \sum_i w_i x_i$: multiply two vectors of equal length position by position, and add up the products. That is the weighted sum of a neuron. So a neuron is `np.dot(weights, inputs) + bias`, and with the numbers of Section 5 it gives `4.8` again. For a layer, the line stays the same. By custom, NumPy is imported under the short name `np`:

```python
import numpy as np

inputs = [1.0, 2.0, 3.0, 2.5]
weights = [[0.2, 0.8, -0.5, 1],
           [0.5, -0.91, 0.26, -0.5],
           [-0.26, -0.27, 0.17, 0.87]]
biases = [2.0, 3.0, 0.5]

print(np.dot(weights, inputs) + biases)
```

```text
[4.8   1.21  2.385]
```

When `weights` is a table, `np.dot` takes the dot product of each *row* with `inputs`, and returns one number per row. The output has no commas because it is an array, not a list. That is also why `+` adds the biases position by position here. Between two plain lists, `+` would join them.

> **Watch out.** For a layer, the weights come first. `np.dot(inputs, weights)` tries to match the 4 inputs with the 3 rows of `weights`, and stops with `ValueError: shapes (4,) and (3,4) not aligned: 4 (dim 0) != 3 (dim 0)`. For a single neuron the order makes no difference. [Post 02](nn-002) goes through all the cases.

### How much faster?

We timed the loops against `np.dot` on a layer as large as the first one of the MNIST project, 128 neurons over 784 inputs, filled with random numbers. In ten runs on one computer (Python 3.13.5, NumPy 2.3.5), NumPy was 177 to 340 times faster. Each call to NumPy also has some preparation to do, whatever the size of the arrays.

> **Predict first.** How much faster is NumPy on our own layer, with 3 neurons and 4 inputs?
>
> - **A.** Also a few hundred times, because the calculation is the same
> - **B.** About ten times
> - **C.** Less than twice as fast

<details>
<summary>Check your prediction</summary>

**C.** The loops took 1.0 to 1.9 times as long as NumPy, and at most 1.2 times as long in eight of the ten runs. Calling NumPy has a fixed cost, and for 12 multiplications that cost is about as large as the whole loop.

</details>

There is a second condition: the numbers must already sit in an array. Python lists are first copied into an array, number by number. For the large layer, that copy made NumPy slower than the loops in all ten runs.

> **Tip.** Put your data into arrays once, at the start, and keep it there. This post passes lists to `np.dot` only because lists are what you already know.

<details>
<summary>Show the script's output</summary>

This is the first of the ten runs of [`loop_vs_numpy.py`](codebox). Each time is the best of five rounds. The times change from run to run.

```text
the layer of this post: 3 neurons, 4 inputs, 12 multiplications
  nested Python loops on lists        1.8 microseconds
  np.dot on the same lists            4.3 microseconds
  np.dot on NumPy arrays              1.5 microseconds
  loops / np.dot on arrays            1.2 times
  largest difference between the two results: 2.2e-16
a layer the size of an MNIST hidden layer: 128 neurons, 784 inputs, 100,352 multiplications
  nested Python loops on lists     3766.7 microseconds
  np.dot on the same lists         4795.9 microseconds
  np.dot on NumPy arrays             14.2 microseconds
  loops / np.dot on arrays          264.7 times
  largest difference between the two results: 8.5e-14
```

</details>

> **Find the mistake.** A colleague checks the loops against `np.dot` with `==`. For neuron 2, the loops give `1.21` and `np.dot` gives `1.2099999999999997`, so the comparison says `False`. "The two versions disagree," says the colleague. "One of them has a bug." What is wrong with that?

<details>
<summary>Show the mistake</summary>

**Both are right, up to rounding.** Every addition can round a little, so the *order* of the additions can change the last digits. Add the four products of neuron 2 from first to last, then the bias, and Python gives `1.21`. Swap the last two products, and it gives `1.2099999999999997`. NumPy's compiled code chooses its own order, so your computer may show either number. Compare such results with `np.allclose`, which allows for rounding and returns `True` here.

</details>

## 10. Handling batches, and the shape diary

One set of inputs is called a **sample**. In training we usually send several through the layer at once. Such a stack is a **batch**, with one sample per row:

```python
inputs = [[1.0, 2.0, 3.0, 2.5],     # Sample 1
          [2.0, 5.0, -1.0, 2.0],    # Sample 2
          [-1.5, 2.7, 3.3, -0.8]]   # Sample 3
```

Here we leave the pool for good: no judge holds up a card with $-1.5$ on it, but inputs of a network can be any numbers.

`np.dot` also accepts two tables. It then takes the dot product of every *row* of the first with every *column* of the second. This is the **matrix product**, and it works only if a row of the first is as long as a column of the second.

Our two tables do not fit. A row of `inputs` holds 4 numbers, and a column of `weights` holds 3, so `np.dot(inputs, weights)` stops:

```text
ValueError: shapes (3,4) and (3,4) not aligned: 4 (dim 1) != 3 (dim 0)
```

NumPy counts from 0 here too: `dim 1` is the number of columns, and `dim 0` the number of rows.

The weights of a neuron stand in a row, and `np.dot` wants them in a column. The **transpose** $\mathbf{W}^{\top}$, written `W.T` in NumPy, holds the same twelve numbers with rows and columns exchanged. Its shape is $(4, 3)$, and each column holds the four weights of one neuron. Now it fits:

$$\mathbf{Z} = \mathbf{X} \mathbf{W}^{\top} + \mathbf{b}$$

For $N$ samples, the batch $\mathbf{X}$ has shape $(N, n_\text{inputs})$, and the result $\mathbf{Z}$ has shape $(N, n_\text{neurons})$: one row per sample, one column per neuron. In code, with the weights and biases from before:

```python
print(np.dot(inputs, np.array(weights).T) + biases)
```

```text
[[ 4.8    1.21   2.385]
 [ 8.9   -1.81   0.2  ]
 [ 1.41   1.051  0.026]]
```

The first row is the result that we already know. `np.array` is needed because a Python list has no `.T`.

![The equation Z equals X W transposed plus b and the call np.dot(X, W.T) + b, above four grids in a row. X, 3 by 4, one sample per row, times W transposed, 4 by 3, one neuron per column, plus b broadcast to 3 by 3, every row 2.0, 3.0, 0.5, copied from the stored b of shape (3,) above it, equals Z, 3 by 3: 4.800, 1.210, 2.385, then 8.900, minus 1.810, 0.200, then 1.410, 1.051, 0.026. Sample 2's row, neuron 2's column, its bias and Z entry (2, 2) are outlined: minus 4.81 plus 3.0 is minus 1.81.](diagrams/03-batch-in-one-call.svg)

*Three samples, three neurons, one call. In the result, the row tells you the sample, and the column the neuron.*

There are three biases, and nine numbers to add them to. NumPy adds the same three to every row, so each neuron's bias lands in that neuron's column. This is called **broadcasting**, and [post 05](nn-005) gives the full rule.

### The shape diary

When code for a network fails, look at the shapes first. Write them down before a call, and print them after it:

| Setting | `X` | `W` | `b` | Operation | Output |
|---|---|---|---|---|---|
| One neuron, one sample | $(n_\text{inputs},)$ | $(n_\text{inputs},)$ | one number | `np.dot(W, X) + b` | one number |
| Layer, one sample | $(n_\text{inputs},)$ | $(n_\text{neurons}, n_\text{inputs})$ | $(n_\text{neurons},)$ | `np.dot(W, X) + b` | $(n_\text{neurons},)$ |
| Layer, batch of $N$ | $(N, n_\text{inputs})$ | $(n_\text{neurons}, n_\text{inputs})$ | $(n_\text{neurons},)$ | `np.dot(X, W.T) + b` | $(N, n_\text{neurons})$ |

NumPy writes the shape of a single number as `()`. The script [`shape_diary.py`](codebox) checks every row of the table.

> **Tip.** `inputs[0]` is the first *number* when `inputs` holds one sample, and the whole first *sample* when it holds a batch. If you are not sure which you have, `np.shape(inputs)` tells you, for lists too: $(4,)$ or $(3, 4)$ here.

### The right shape with the wrong numbers

Suppose you transpose the batch instead of the weights: `np.dot(weights, np.array(inputs).T) + biases`. The product exists, $(3, 4)$ times $(4, N)$, but now the neurons stand in the rows and the samples in the columns. With two samples, adding the biases raises an error. With our three samples, nothing stops you:

```text
[[ 4.8    9.9   -0.09 ]
 [ 0.21  -1.81  -1.449]
 [ 3.885  2.7    0.026]]
```

Only the diagonal, from top left to bottom right, agrees with the correct result above. The rows and columns are exchanged, and each bias went to a sample instead of a neuron. A batch of one, `[[1.0, 2.0, 3.0, 2.5]]`, raises no error either, and returns nine numbers where three belong.

> **Watch out.** When a batch has as many samples as the layer has neurons, the shape cannot tell you that rows and columns are exchanged. Test with another batch size, such as two samples for three neurons. Better still, compare the numbers with a result worked out by hand.

Posts 01 to 03 keep one row of weights per neuron. From [post 04](nn-004) on, we store the table already transposed, with shape $(n_\text{inputs}, n_\text{neurons})$, and the biases as a single row of shape $(1, n_\text{neurons})$. The batch call then reads $\mathbf{Z} = \mathbf{X} \mathbf{W} + \mathbf{b}$, and the numbers that come out are the same.

## 11. The core formula

One neuron, one layer, one batch:

$$z = \sum_i w_i x_i + b \qquad \mathbf{z} = \mathbf{W} \mathbf{x} + \mathbf{b} \qquad \mathbf{Z} = \mathbf{X} \mathbf{W}^{\top} + \mathbf{b}$$

The rest of the series keeps this core and adds three things around it:

| What is added | Where | Why |
|---|---|---|
| Activation functions | [post 06](nn-006) | Without them, a stack of layers can do no more than one. |
| A loss function | [post 08](nn-008) | It scores the outputs against the right answers. |
| Backpropagation and an optimiser | posts 09 to 27 | They change $\mathbf{W}$ and $\mathbf{b}$ so that the loss goes down. |

Posts 28 to 34 are about training such a network well, and [post 35](nn-035) says what to read afterwards.

## 12. Make it run: the scripts

Each script takes about a second or less.

- One neuron: [`neuron_three_inputs.py`](codebox), [`neuron_four_inputs.py`](codebox), and [`neuron_numpy.py`](codebox).
- One layer: [`layer_by_hand.py`](codebox), [`layer_loops.py`](codebox), and [`layer_numpy.py`](codebox).
- A batch: [`layer_batch.py`](codebox), and [`shape_diary.py`](codebox) for its shapes.
- The timing: [`loop_vs_numpy.py`](codebox).
- The errors, the wrong numbers and the rounding, made on purpose: [`what_can_go_wrong.py`](codebox).

## Case file: the window in the storm

The greenhouse and its numbers are invented. The rules that you need come from this post.

You look after the climate controller of a greenhouse. It is one small layer. It reads the temperature in degrees above the target, the humidity in steps of ten percent above the target, and the wind in metres per second. Two neurons, one for the roof window and one for the heater, turn these into settings in percent. Anything below 0 means closed or off.

| Neuron | Temp. | Humidity | Wind | Bias |
|---|:---:|:---:|:---:|:---:|
| Window | 8 | 5 | 4 | 10 |
| Heater | $-12$ | 0 | 1 | 5 |

In last night's storm the readings were `[1, 2, 9]`, and the window stood 64 percent open: $8 + 10 + 36 + 10$. It should have been closed. On calm days, when the wind reads 0, the growers are happy with it.

> **Case question 1.** You may change the window neuron. Which change closes the window in that storm, and leaves calm days exactly as they are?
>
> - **A.** Set the wind weight to $-4$
> - **B.** Lower the bias from 10 to $-62$
> - **C.** Halve all three weights

<details>
<summary>Check your answer</summary>

**A.** The storm now gives $8 + 10 - 36 + 10 = -8$, so the window closes. When the wind is 0, its product is 0 whatever the weight is. B also gives $-8$ in the storm, but a bias shifts *every* output: on a calm day with readings `[5, 2, 0]`, the setting falls from 60 to $-12$, and the plants cook. With C the storm still gives 37.

</details>

> **Case question 2.** The repair works. A week later, a new sensor box is fitted. It sends the readings in another order: temperature, wind, humidity. Nobody changes the code. What happens in a storm like the last one?
>
> - **A.** `np.dot` raises an error
> - **B.** Nothing changes, because a sum does not depend on the order of its terms
> - **C.** The window opens to 55 percent

<details>
<summary>Check your answer</summary>

**C.** The readings arrive as `[1, 9, 2]`, and the neuron computes $8 \times 1 + 5 \times 9 - 4 \times 2 + 10 = 55$. B would be true if weights and inputs were reordered together, but here only the inputs moved, so the wind is multiplied by the humidity weight. And no error appears, because three numbers still meet three weights.

</details>

> **Case question 3.** You want a test that finds such a swap of humidity and wind. It sends one set of readings through the box and compares the window neuron's output with a value worked out by hand. Which readings do you choose?
>
> - **A.** Temperature 0, humidity 0, wind 0
> - **B.** Temperature 0, humidity 1, wind 5
> - **C.** Temperature 3, humidity 4, wind 4

<details>
<summary>Check your answer</summary>

**B.** In the right order, the neuron gives $5 - 20 + 10 = -5$. With the two swapped, it gives $25 - 4 + 10 = 31$, and the test fails, as it should. A tests only the bias and returns 10 either way. In C, humidity and wind are equal, so exchanging them changes nothing. It is the trap of the three samples and three neurons again.

</details>

<details>
<summary>Close the case</summary>

You change one of the layer's 8 parameters, the wind weight of the window. The heater does not notice, because it has weights of its own. You put the readings back into the order that the weights expect, write that order down, and keep the test.

</details>

## Common pitfalls

A last look at the traps, each of which you have now met:

1. Adding the bias to each input or each product. It goes in once per neuron, after the sum.
2. Leaving the bias out. Then all-zero inputs always give zero.
3. Mixing up weights and neurons when counting. Only the biases are one per neuron.
4. Transposing the batch instead of the weights, and trusting the result because its shape is right.
5. Comparing results with `==`, although rounding may differ in the last digits.

## Further reading

- Goodfellow, I., Bengio, Y., and Courville, A., *Deep Learning*, chapter 6, ["Deep Feedforward Networks"](https://www.deeplearningbook.org/contents/mlp.html) (MIT Press, 2016).
- Kinsley, H. and Kukieła, D., *[Neural Networks from Scratch in Python](https://nnfs.io/)*, chapter 2 (2020). The inputs, weights, and biases used throughout this post are that chapter's.
- McCulloch, W. S. and Pitts, W., *["A Logical Calculus of the Ideas Immanent in Nervous Activity"](https://doi.org/10.1007/BF02478259)* (Bulletin of Mathematical Biophysics, 1943).
- NumPy documentation, [`numpy.dot`](https://numpy.org/doc/stable/reference/generated/numpy.dot.html) (latest).
- Rosenblatt, F., *["The Perceptron: A Probabilistic Model for Information Storage and Organization in the Brain"](https://doi.org/10.1037/h0042519)* (Psychological Review, 1958).

## What to read next

- **[Post 02 - NumPy and the dot product](nn-002):** the three forms of `np.dot`, and which one is a neuron, a layer, and a batch.
- **[Post 04 - The Dense layer class and spiral data](nn-004):** the same layer as a class, with the weights stored transposed, and the dataset that the rest of the series trains on.
