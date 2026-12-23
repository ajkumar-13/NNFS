# 07 - Coding the complete forward pass

> **TL;DR.** All the parts of our classifier exist, and post 06 let them run together once. In this post we write the whole script, send 300 points through, and check every array on the way. The script works the first time and prints tidy probabilities, which proves less than it seems to. So we ask what an untrained network should print, and which mistakes slip through the usual checks.

![The forward pass as a chain of five arrays drawn as bands, one column per feature and 300 rows drawn short: X with 2 columns, then dense1.output, activation1.output, dense2.output and activation2.output with 3 each, named Z1, A1, Z2 for the logits and y-hat for the probabilities. Between them the objects dense1, computing X W1 plus b1, activation1, taking max of 0 and each entry, dense2, computing A1 W2 plus b2, and activation2, the softmax of each row. Below, a card with the four lines that build the objects and the four forward calls, and the first five rows the script prints: row 0, the origin, exactly 1/3 in every entry, rows 1 to 4 within 0.000002 of 1/3, and every entry of all 300 rows between 0.333297 and 0.333402.](diagrams/01-pipeline.svg)

*The whole post in one picture: four objects, four calls, and the first five rows that come out. Each band is an array with one row per point.*

<details>
<summary>In a hurry? The whole post in one minute</summary>

Reading the full post? Leave this closed, because it gives away the answers.

- **Four objects and four calls make a classifier.** The order is dense, ReLU, dense, softmax, and each call reads the `output` of the object before it.
- **Rows come from the batch, columns from the latest dense layer.** The two activations never change a shape.
- **An untrained network should say "one third" for every class.** Small inputs and small weights give logits below 0.00024, and softmax turns nearly equal logits into nearly equal probabilities.
- **It still has a favourite.** It answers class 2 for 292 of the 300 points, and gets 102 right. One fixed answer gets 100.
- **Three cheap checks:** the shapes fit, every row sums to 1, and the accuracy is near that of a fixed answer.
- **The checks can all pass on a wrong network.** Skip the ReLU, and all three still pass.
- **More depth needs no new code,** only more pairs of dense layer and ReLU.

**Have ten minutes?** Read [Section 3](#3-the-complete-script) for the script, and [Section 5](#5-what-the-uniform-output-means) for what its output means.

</details>

> **Before you start.**
>
> **Prerequisites:** [Post 04 - The Dense layer class and spiral data](nn-004), [Post 06 - Activation functions: ReLU and Softmax](nn-006).
>
> **Safe to skip?** Yes, if you can wire `Layer_Dense`, `Activation_ReLU` and `Activation_Softmax` into a forward pass from memory, give the shape of every array in it, and say why its untrained output is close to $1/3$ in every entry.
>
> **After reading, you will be able to:**
>
> - Assemble a complete forward-pass script from the Layer_Dense, Activation_ReLU, and Activation_Softmax classes.
> - Audit the shape of every intermediate array of a forward pass against the network's architecture.
> - Explain why an untrained network gives every class a probability close to one over the number of classes.
> - Check an untrained forward pass against its baseline: rows that sum to 1 and accuracy near one in three.
> - Extend the script to a deeper network by adding Layer_Dense and Activation_ReLU pairs whose shapes chain.

---

## 1. The question: how do the pieces fit together, and what should come out?

Weeks before the first night, a theatre plays the whole piece from start to end for the first time. Half of the lines are read from paper, and nobody judges the acting. The stage manager watches the table behind the stage. In the first act somebody puts a letter there, and in the third somebody else has to pick it up. If the wrong thing lies on the table, the scene goes on with the wrong thing.

Our classifier is ready for such a run-through. [Post 03](nn-003) chained two layers, [post 04](nn-004) packed a layer into a class and brought the spiral data, [post 05](nn-005) settled the rules for `axis` and `keepdims`, and [post 06](nn-006) added ReLU and softmax and ran the chain once. Now we put all of it into one script, and watch the hand-overs.

The acting will be poor, because nothing has been trained. The output has the form of a classifier's answer, and says next to nothing about the classes. That makes it hard to tell a correct script from a broken one. So this post has two questions: **how do the pieces fit together, and what should an untrained network print if they do?**

What we build is the **inference path** of a classifier: data in, probabilities out, no weight changed. Posts 12 to 27 add the **training path**, which adjusts the weights so that the same pass gives useful answers.

## 2. The architecture

The network is small on purpose, with one hidden layer of three neurons and an output layer with one neuron per class:

| Object | What it computes | What for |
|---|---|---|
| `dense1`, a `Layer_Dense(2, 3)` | $\mathbf{Z}_1 = \mathbf{X}\mathbf{W}_1 + \mathbf{b}_1$ | mixes the two coordinates into three hidden values |
| `activation1`, an `Activation_ReLU()` | $\mathbf{A}_1 = \text{ReLU}(\mathbf{Z}_1)$ | makes the network non-linear, entry by entry |
| `dense2`, a `Layer_Dense(3, 3)` | $\mathbf{Z}_2 = \mathbf{A}_1\mathbf{W}_2 + \mathbf{b}_2$ | mixes the hidden values into three **logits**, the raw scores of the classes |
| `activation2`, an `Activation_Softmax()` | $\hat{\mathbf{y}} = \text{softmax}(\mathbf{Z}_2)$ | turns each row of logits into probabilities |

Written as one line:

$$\hat{\mathbf{y}} = \text{softmax}\bigl( \text{ReLU}(\mathbf{X}\mathbf{W}_1 + \mathbf{b}_1)\,\mathbf{W}_2 + \mathbf{b}_2 \bigr)$$

The network has the 21 parameters that post 04 counted, 9 in `dense1` and 12 in `dense2`. The activations have none.

Three hidden neurons keep every array small enough to read. They are too few for the spiral, though. Three ReLU neurons cut the plane with three straight lines into at most seven pieces, and on each piece the logits are a linear function plus a constant. That is too coarse for three arms that wrap around one another, so [post 22](nn-022) widens the hidden layer to 64 before it trains.

> **Find the mistake.** "Softmax is non-linear as well," says a colleague. "So I use it after both dense layers, and need one class less." The script runs, and nothing complains. What does the hidden layer lose?

<details>
<summary>Show the mistake</summary>

**Its three values are no longer free.** Softmax makes every hidden row sum to 1, so the third value is always 1 minus the other two, and three neurons carry two independent numbers. Being non-linear is necessary for a hidden activation, and it is not the only thing that matters. ReLU leaves each neuron its own value.

</details>

## 3. The complete script

Here is the whole run-through, [`forward_pass.py`](codebox) without its opening comment:

```python
import numpy as np
import nnfs
from nnfs.datasets import spiral_data

nnfs.init()

# ============================ Classes (built in posts 04 and 06) ============================

class Layer_Dense:
    def __init__(self, n_inputs, n_neurons):
        self.weights = 0.01 * np.random.randn(n_inputs, n_neurons)
        self.biases  = np.zeros((1, n_neurons))

    def forward(self, inputs):
        self.output = np.dot(inputs, self.weights) + self.biases


class Activation_ReLU:
    def forward(self, inputs):
        self.output = np.maximum(0, inputs)


class Activation_Softmax:
    def forward(self, inputs):
        shifted       = inputs - np.max(inputs, axis=1, keepdims=True)
        exp_values    = np.exp(shifted)
        probabilities = exp_values / np.sum(exp_values, axis=1, keepdims=True)
        self.output   = probabilities


# ============================ Data ============================

X, y = spiral_data(samples=100, classes=3)

# ============================ Build the network ============================

dense1      = Layer_Dense(2, 3)         # 2 input features, 3 hidden neurons
activation1 = Activation_ReLU()

dense2      = Layer_Dense(3, 3)         # 3 inputs (hidden), 3 outputs (one per class)
activation2 = Activation_Softmax()

# ============================ Forward pass ============================

dense1.forward(X)                       # step 1: linear
activation1.forward(dense1.output)      # step 2: ReLU
dense2.forward(activation1.output)      # step 3: linear, gives the logits
activation2.forward(dense2.output)      # step 4: softmax, gives the probabilities

# ============================ Inspect ============================

print(activation2.output[:5])
```

It prints the first five of the 300 rows:

```text
[[0.33333334 0.33333334 0.33333334]
 [0.3333332  0.3333332  0.33333364]
 [0.3333329  0.33333293 0.3333342 ]
 [0.3333326  0.33333263 0.33333477]
 [0.33333233 0.3333324  0.33333528]]
```

Without the imports, the `nnfs.init()` call and the classes, the script is ten lines. None of them mentions `np.dot` or `np.exp`, because the classes hide them. What the ten lines do is hand things over. Each `output` is our table behind the stage: one object leaves its result there, and the next call picks it up. The result is not *returned*. `forward` gives back `None`, so read the probabilities from `activation2.output`.

> **Watch out.** Size each layer by its neighbour. If `dense2` is created as `Layer_Dense(2, 3)`, like the first one, it meets three hidden values with two weights per neuron. NumPy stops with `shapes (300,3) and (2,3) not aligned: 3 (dim 1) != 2 (dim 0)`. The first shape is what arrived, and the second is the weight matrix.

The first printed row is exactly uniform. The first point is the origin, so with zero biases its logits are 0 whatever the weights are, and `float32` stores one third as 0.33333334. The next four points lie close to the origin, and none of their entries is more than two millionths away from $1/3$.

> **Watch out.** You get our numbers only with our seed *and* our order. `nnfs.init()` goes directly after the imports, and the data come before the layers. As [post 04](nn-004) showed, layers that are created first get other weights.

## 4. Tracing the shapes

A stage manager has a list of what must lie on the table, and when. Ours is a list of shapes, and we can write it before we run anything:

![The five arrays of the forward pass drawn as bands, one column per feature. For all 300 spiral points, with the bands drawn short, X is (300, 2) and dense1.output, activation1.output, dense2.output and activation2.output are (300, 3) each; between them dense1 with weights (2, 3), activation1 with no weights, dense2 with weights (3, 3) and activation2 with no weights. A bracket marks the four arrays that share the shape (300, 3), so a mix-up between them raises no error. Below, the same pass on the first 7 rows, drawn cell by cell: (7, 2), then (7, 3) four times.](diagrams/02-shape-audit.svg)

*The batch sets the number of rows at every step. Only a dense layer changes the number of columns, to the number of its neurons.*

Two rules are enough for the whole list:

- **The number of rows stays the same.** Every step keeps one row per sample, from the input to the probabilities.
- **ReLU and softmax keep the shape.** ReLU works on each entry, and softmax rescales each row. The number of columns changes at a dense layer.

[`shape_audit.py`](codebox) prints the shapes of the live arrays, so that you can compare them with your list.

<details>
<summary>Show the script's output</summary>

```text
step 0  X                   (300, 2)  the input batch
step 1  dense1.output       (300, 3)  X . W1 + b1
step 2  activation1.output  (300, 3)  max(0, .) on every entry
step 3  dense2.output       (300, 3)  A1 . W2 + b2, the logits
step 4  activation2.output  (300, 3)  softmax along axis 1
parameters
  dense1: weights (2, 3), biases (1, 3), 9 numbers
  dense2: weights (3, 3), biases (1, 3), 12 numbers
  total: 21
rows at every step: [300, 300, 300, 300, 300]
labels y: (300,) one class index per row
a batch of 7 rows: (7, 2) -> (7, 3) -> (7, 3) -> (7, 3) -> (7, 3)
```

</details>

> **Predict first.** The 300 points have gone through the network. Now you send 7 new points through the same four objects, and forget one line: `activation1.forward(dense1.output)`. The other three calls are there. What is in `activation2.output`?
>
> - **A.** Nothing new, because `dense2.forward` stops with an error
> - **B.** 7 rows, calculated without the ReLU
> - **C.** 300 rows, the old answers

<details>
<summary>Check your prediction</summary>

**C.** `dense2` picks up what lies on the table, and that is still the hidden array of the 300 old points. So you get their probabilities a second time, digit for digit. For B, somebody would have to hand `dense1.output` to `dense2`. The shape gives the mistake away: 7 rows went in, and 300 came out. With 300 *new* points, the shapes would all fit, and the answers would still be the old ones.

</details>

An unexpected number of rows has other causes too, such as a transposed array or a reduction along the wrong axis. In each case, look at the steps before it.

> **Tip.** A hidden layer that is as wide as the number of classes makes the audit weak. Four of our five arrays have the shape `(300, 3)`, so one of them can take the place of another without an error. When you test your own wiring, use layers of different widths. Even then, a skipped ReLU stays invisible, because ReLU keeps the shape.

The audit can only see shapes. For everything else we have to look at the values.

## 5. What the uniform output means

A trained classifier would print rows such as `[0.95, 0.03, 0.02]`, to make up an example. Ours says `[0.333, 0.333, 0.333]` for all 300 points, to three decimals. Is that a good sign? It is, and two facts explain why. [`uniform_baseline.py`](codebox) measures both.

**First, the logits are tiny.** The points lie within distance 1 of the origin, and the weights have a standard deviation of 0.01. So the largest entry of `dense1.output` is 0.017 in absolute value. After ReLU, 456 of the 900 hidden values are zero, and the others are unchanged. The second layer multiplies by small weights again, and the largest logit is only 0.00023, about 75 times smaller.

**Second, softmax turns nearly equal logits into nearly equal probabilities.** For $K$ classes, equal logits give exactly $1/K$ each, as [post 06](nn-006) showed. How much does a small difference matter? Take two classes $a$ and $b$ of the same row. Both probabilities have the same denominator, so it cancels:

$$\frac{\hat{y}_a}{\hat{y}_b} = \frac{e^{z_a}}{e^{z_b}} = e^{z_a - z_b}$$

Only the difference between the two logits counts, and a difference near zero gives a ratio near 1. The least uniform of our 300 rows is row 99, the outermost point of the first arm. Its largest gap between two logits is 0.0003146. Since $e^{0.0003146} = 1.000315$, its largest probability is only 0.03 percent bigger than its smallest. No probability in the whole output is further than 0.00007 from $1/3$.

![Left, a dot plot on a log scale of the size of the entries at each stage, the mean absolute entry as a grey circle and the largest as a diamond in the text colour: X, largest 0.97939; dense1.output, 0.01746; activation1.output, 0.01731; dense2.output, the logits, 0.00023. Right, row 99, the least uniform row: logits minus 0.0002333, minus 0.0002187 and 0.0000813, a largest logit gap of 0.0003146, and e to that gap, 1.000315, the largest probability over the smallest; then its probabilities 0.333297, 0.333302 and 0.333402 as three bars on a scale from 0 to 1 that look equal.](diagrams/03-why-uniform.svg)

*Left, the numbers shrink on their way through the network. Right, what is left of the differences in the least uniform row.*

### Two checks on the values

This gives us something to test before any training. Three lines are enough:

```python
row_sums    = np.sum(probabilities, axis=1)         # (300,): one sum per row
predictions = np.argmax(probabilities, axis=1)      # (300,): one class index per row
accuracy    = np.mean(predictions == y)             # fraction of rows predicted correctly
```

**Every row must sum to 1.** Here 261 of the 300 sums are exactly 1, and the others miss it by at most $1.2 \times 10^{-7}$. That is ordinary `float32` rounding. `np.allclose(row_sums, 1)` accepts it, and refuses a sum that is off by more than about $10^{-5}$. With three classes, such a sum is no longer rounding, and you should look at the softmax.

> **Watch out.** A softmax along the wrong axis passes the shape audit. With `axis=0`, the output is still `(300, 3)`, but now each *column* sums to 1. A total of 3 is shared among 300 nearly identical rows, so each row sums to about 0.01. The check on the row sums catches it.

**The accuracy should be near that of one fixed answer.** The predicted class of a point is the index of its largest probability, which `np.argmax` finds for each row. If several entries tie, it returns the first of them. The **accuracy** is the fraction of points whose predicted class is right. Each class holds 100 of the 300 points, so a network that always gives the same answer scores exactly one third.

> **Predict first.** The weights are random, and all probabilities are within 0.00007 of $1/3$. We take the largest one in each row. How do the 300 predictions spread over the three classes?
>
> - **A.** Nearly all of them go to one class
> - **B.** About 100 go to each class, because the tiny differences are random
> - **C.** All of them go to class 0, because of the ties

<details>
<summary>Check your prediction</summary>

**A.** Class 2 gets 292, class 0 gets 8, and class 1 gets none. The weights are random, but they are drawn *once*, and then all 300 points meet the same ones. So the points do not choose independently of each other, as B assumes. C is right about ties, but only 8 rows are exact ties.

</details>

![Three stacked horizontal bars, one per true class of 100 points, split by the predicted class: true class 0, 3 predicted as class 0 and 97 as class 2; true class 1, 4 and 96; true class 2, 1 and 99, each split written after its bar as 3 + 97, 4 + 96 and 1 + 99. No point is predicted as class 1. A column on the right counts the correct answers, 3, 0 and 99, 102 of 300, an accuracy of 0.34, and a note says that the 8 points predicted as class 0 have three logits of exactly 0, a tie np.argmax gives to class 0.](diagrams/04-baseline.svg)

*The network has a favourite answer, so its accuracy is about that of a fixed answer.*

The favourite comes from the nine numbers in `dense2.weights`. In each of the three rows, the largest weight stands in column 2. After ReLU, no hidden value is negative. So as soon as one hidden value is positive, class 2 gets the largest logit. In the other 8 rows, among them the first point of each arm, all hidden values are zero. All three logits are then 0, and the tie goes to class 0.

That makes 99 right answers from class 2 and 3 from class 0, in all 102 of 300, or 0.34. Training must beat this to be of any use. Other seeds have other favourites, and some split their answers between two or three classes. Over seeds 0 to 199, the most popular class got 192 of the 300 points on average. The accuracy lay between 0.24 and 0.42, with a mean of 0.333.

> **Watch out.** Without `axis=1`, `np.argmax(activation2.output)` flattens the array and returns one number, 299. That is the position of the largest entry in the whole output: row 99, column 2. It looks like a count or a row number, and it is neither.

<details>
<summary>Show the script's output</summary>

```text
1. the numbers shrink at every layer
   X                       largest |entry| 0.97939   mean |entry| 0.318836
   dense1.output           largest |entry| 0.01746   mean |entry| 0.004043
   activation1.output      largest |entry| 0.01731   mean |entry| 0.002029
   dense2.output (logits)  largest |entry| 0.00023   mean |entry| 0.000046
   ReLU output: 456 of 900 entries are exactly 0
2. softmax of logits this small
   smallest probability 0.333297, largest 0.333402
   farthest any probability is from 1/3: 6.8e-05
   row 99, the least uniform: logits [-2.3326118e-04 -2.1870324e-04  8.1336591e-05]
   row 99 probabilities: [0.33329675 0.33330163 0.33340165]
   row 99: largest logit gap 0.0003146, exp of that gap 1.000315
   row 99: largest probability over smallest 1.000315
3. every row is a probability distribution
   row sums run from 0.9999999 to 1.0000001
   rows that sum to exactly 1: 261 of 300
   largest |row sum - 1|: 1.2e-07
   np.allclose(row_sums, 1): True
   every probability positive: True
4. predictions and accuracy
   predictions per class: [  8   0 292]
   correct: 102 of 300, accuracy 0.34
   always answering class 0: 100 of 300 correct
   always answering class 1: 100 of 300 correct
   always answering class 2: 100 of 300 correct
5. why class 2 collects the predictions
   dense2.weights, one row per hidden neuron, one column per class:
     [-0.01334258 -0.01346717  0.00693773]
     [-0.00159573 -0.00133702  0.01077744]
     [-0.01126826 -0.00730678 -0.0038488 ]
   column of the largest weight in each row: [2 2 2]
   rows whose three logits are all exactly 0: 8, at indices [  0  62  66 100 116 118 190 200]
   predictions on those rows: [0 0 0 0 0 0 0 0] | true classes: [0 0 0 1 1 1 1 2]
   predictions on the other 292 rows: [2]
6. the same network under seeds 0 to 199
   accuracy: mean 0.333, lowest 0.24, highest 0.42
   rows given to the most-predicted class: mean 192 of 300, fewest 108
```

</details>

### What the checks cannot see

In the theatre, an understudy who picks up the wrong letter may still get through the scene. We can do the same here, and write `dense2.forward(dense1.output)`. The ReLU is skipped, and the two dense layers collapse into one, as [post 03](nn-003) showed. This network can do no better on the spiral than a single layer.

Nothing complains. The shapes fit, every row sums to 1, the accuracy is 0.35, and no probability is further than 0.000024 from $1/3$. Yet the logits are wrong by up to 0.00022, about as much as the largest of them. So passing these checks is necessary, and it does not prove that the wiring is right.

A direct test exists. The biases are zero here, so without a ReLU the logits must equal $\mathbf{X}(\mathbf{W}_1\mathbf{W}_2)$. In [`pitfalls.py`](codebox) they do, to within $1.5 \times 10^{-11}$, which is rounding. In the correct network they do not, because ReLU has set negative values to zero.

## 6. What this script is *not*

The run-through is done, and it is easy to take it for more than it was.

- **It is not training.** The weights stay as they were drawn. No gradient is computed, and no optimiser runs. The training loop of [post 22](nn-022) will repeat this very pass, and change the weights between the repetitions.
- **It does not measure how good the model is.** We counted right answers once, to have a baseline. The loss, the number that training will push down, arrives in [post 08](nn-008).
- **It is not the final code.** [Post 16](nn-016) adds `self.inputs = inputs` to `Layer_Dense.forward`, because the backward pass needs it.

## 7. Extending the depth

A longer play needs the same table, used more often. [`deeper_network.py`](codebox) keeps the classes and the data, and builds two hidden layers of 64 neurons:

```python
dense1      = Layer_Dense(2, 64)
activation1 = Activation_ReLU()

dense2      = Layer_Dense(64, 64)
activation2 = Activation_ReLU()

dense3      = Layer_Dense(64, 3)
activation3 = Activation_Softmax()

dense1.forward(X)
activation1.forward(dense1.output)
dense2.forward(activation1.output)
activation2.forward(dense2.output)
dense3.forward(activation2.output)
activation3.forward(dense3.output)
```

There are two calls per layer, and one rule from [post 03](nn-003): the `n_inputs` of a layer is the `n_neurons` of the layer before it. The audit reads as before, with 300 rows at every step and columns that go from 2 to 64, to 64, to 3.

> **Predict first.** This network has 4,547 parameters, and the small one had 21. In the small one, no probability was further than 0.00007 from $1/3$. How far do they stray here, before any training?
>
> - **A.** Further, because many more random numbers are involved
> - **B.** Less far
> - **C.** Just as far, because the weights have the same scale of 0.01

<details>
<summary>Check your prediction</summary>

**B.** No probability is further than 0.000014 from $1/3$. By the rule of post 04, a layer with 64 inputs per neuron multiplies the typical size by about $0.01 \times \sqrt{64} = 0.08$, and ReLU does not make values larger. Two such layers follow the first one here, for a factor of about 0.006. In the small network, only one such layer follows, with a factor of about $0.01 \times \sqrt{3} = 0.017$. So the logits are smaller: the largest is 0.000044, against 0.00023. Answer C forgets that the scale acts once per layer.

</details>

The depth has not bought us anything yet. The deeper network gets 84 of 300 right, an accuracy of 0.28, which is inside the range that we saw for the small one over 200 seeds. What more parameters are worth will show after training.

<details>
<summary>Show the script's output</summary>

```text
[[0.33333334 0.33333334 0.33333334]
 [0.33333325 0.33333337 0.33333337]
 [0.33333316 0.33333355 0.33333334]
 [0.33333313 0.3333336  0.33333325]
 [0.33333308 0.3333337  0.33333325]]
shapes
  X                   (300, 2)   largest |entry| 9.8e-01
  dense1.output       (300, 64)  largest |entry| 3.0e-02
  activation1.output  (300, 64)  largest |entry| 3.0e-02
  dense2.output       (300, 64)  largest |entry| 2.1e-03
  activation2.output  (300, 64)  largest |entry| 1.4e-03
  dense3.output       (300, 3)   largest |entry| 4.4e-05
  activation3.output  (300, 3)   largest |entry| 3.3e-01
parameters
  dense1: weights (2, 64), biases (1, 64), 192 numbers
  dense2: weights (64, 64), biases (1, 64), 4,160 numbers
  dense3: weights (64, 3), biases (1, 3), 195 numbers
  total: 4,547
farthest any probability is from 1/3: 1.4e-05
largest |row sum - 1|: 1.2e-07
predictions per class: [  3 191 106]
correct: 84 of 300, accuracy 0.28
```

</details>

> **Good to know.** Larger projects usually wrap these calls in a model class, which keeps a list of layers and walks through it. This series does not. Every layer keeps its own name, so that you can see each hand-over.

## 8. Make it run: five short scripts

Each script takes about a second on a CPU and prints the same on every run.

| Script | What it shows |
|---|---|
| [`forward_pass.py`](codebox) | the script of Section 3 |
| [`shape_audit.py`](codebox) | the shape of every array, for 300 rows and for 7 |
| [`uniform_baseline.py`](codebox) | the small logits, the checks, the favourite class, and 200 seeds |
| [`deeper_network.py`](codebox) | two hidden layers of 64 neurons |
| [`pitfalls.py`](codebox) | eight mistakes, made on purpose |

<details>
<summary>Show the output of pitfalls.py</summary>

The differences in blocks 1 and 7 that are close to zero are rounding, and their last digits can vary from one machine to another.

```text
1. dense2 fed dense1.output: the ReLU is skipped and nothing complains
   output shape: (300, 3)
   largest difference from the single layer X . (W1 . W2): 1.5e-11
   largest difference from the correct logits: 2.2e-04
   its probabilities, farthest from 1/3: 2.4e-05 | rows sum to 1: True
   its accuracy: 0.35
2. dense2 sized from the wrong neighbour
   ValueError: shapes (300,3) and (2,3) not aligned: 3 (dim 1) != 2 (dim 0)
3. reading the return value of forward
   forward returned: None
   AttributeError: 'NoneType' object has no attribute 'shape'
4. softmax along the wrong axis
   output shape: (300, 3)
   first three row sums:    [0.01000017 0.01000017 0.01000018]
   the three column sums:   [1.0000005 0.9999992 1.0000005]
   np.allclose(row sums, 1): False
5. softmax used as the hidden activation
   hidden rows sum to 1: True
   hidden values run from 0.328 to 0.339
6. np.argmax without axis=1
   np.argmax(activation2.output): 299
   np.unravel_index(299, (300, 3)): (99, 2)
   np.argmax(activation2.output, axis=1): shape (300,) first five [0 2 2 2 2]
   np.argmax of a three-way tie [1/3, 1/3, 1/3]: 0
7. the same seed without nnfs.init()
   without it: float64 data, float64 probabilities, second row [0.33333317 0.33333318 0.33333364]
   with it:    float32 data, float32 probabilities, second row [0.3333332  0.3333332  0.33333364]
   largest difference between the two outputs: 4.6e-08
8. the layers created before the data
   first weight row of dense1, as in section 3: [-0.01306527  0.01658131 -0.00118164]
   first weight row of dense1, created first:   [0.01764052 0.00400157 0.00978738]
   predictions per class, as in section 3: [  8   0 292] | created first: [256   0  44]
   accuracy, created first: 0.34
```

</details>

## Case file: the vetches in the drawer

The seed bank below is invented, and so are its numbers. The rules that you need come from this post.

A seed bank has drawers full of wild vetch, three species with small, round, brown seeds. A camera measures the length and the width of each seed in micrometres, thousandths of a millimetre. Most seeds are between 2,000 and 5,000 long and nearly as wide. A colleague has built a network with the classes of this post, unchanged: `Layer_Dense(2, 64)`, ReLU, `Layer_Dense(64, 3)`, softmax. Before any training, the colleague sends you a report on 600 seeds, 200 of each species:

1. The output has the shape `(600, 3)`, and every row sums to 1.
2. The network is sure of itself: the largest probability in a row lies between 0.66 and 0.93.
3. It gives all 600 seeds the same name.

"So sure, and not even trained," says the note. "It must have a feeling for vetches."

> **Case question 1.** Where does the confidence come from?
>
> - **A.** From the softmax, which always lifts the largest logit far above the others
> - **B.** From the random weights, which happen to suit these three species
> - **C.** From the micrometres

<details>
<summary>Check your answer</summary>

**C.** The spiral points were no larger than 1, and these inputs are in the thousands. With zero biases, inputs that are 1,000 times as large give logits that are 1,000 times as large. The gaps between the logits are then no longer tiny, and softmax turns wide gaps into high probabilities. Our 300 spiral points speak against A: there, the same softmax lifted nothing. And line 3 speaks against B. One name for 600 seeds is a favourite answer, and not a feeling for vetches.

</details>

The colleague now measures in millimetres and runs the same weights again. The largest probability in each row is now about 0.334. The shape fits, the rows sum to 1, and 200 of 600 names are right. "Just as it should be. May I write *the wiring is correct*?"

> **Case question 2.** What do you answer?
>
> - **A.** Not yet, because a network without its ReLU could send the same report
> - **B.** Yes, because the shape, the row sums, the probabilities and the accuracy all agree
> - **C.** No, because exactly 200 of 600 cannot be a coincidence, so something is broken

<details>
<summary>Check your answer</summary>

**A.** All four results would also fit a script that hands `dense1.output` to `dense2`. Ask for one more test: compare the logits with $\mathbf{X}(\mathbf{W}_1\mathbf{W}_2)$. If they are equal up to rounding, the ReLU did nothing, and the first suspect is the wiring. C is right that it is no coincidence. One name for all seeds *must* be right for exactly 200 of them.

</details>

<details>
<summary>Close the case</summary>

The report goes back with two remarks. The inputs stay in millimetres, so that the untrained network starts without strong opinions. And the note may say "passes the basic checks", until the logits have been compared with the single matrix product. Nobody has learned anything about vetches yet, and that includes the network.

</details>

## Common pitfalls

A last look at the traps, each of which you have now met:

1. Handing `dense1.output` to `dense2`, which skips the ReLU without an error.
2. Forgetting one `forward` call, so that the next object picks up an old result.
3. Giving a layer the wrong `n_inputs`. It is the number of neurons in the layer before.
4. Taking the softmax or the `argmax` along the wrong axis, or along none.
5. Putting a softmax between the hidden layers.
6. Reading an accuracy near one third, or a confident row, as a sign of learning.

## Further reading

- Goodfellow, I., Bengio, Y., and Courville, A., *[Deep Learning](https://www.deeplearningbook.org/contents/mlp.html)*, chapter 6, "Deep Feedforward Networks" (MIT Press, 2016).
- Kinsley, H. and Kukieła, D., *[Neural Networks from Scratch in Python](https://nnfs.io/)*, chapter 4 (2020). Activation functions, and the Dense, ReLU, Dense, Softmax forward pass on the spiral data.
- NumPy documentation, [`numpy.argmax`](https://numpy.org/doc/stable/reference/generated/numpy.argmax.html) (latest). Turns a row of probabilities into a predicted class, and returns the first index of a tie.
- Stanford CS231n, *Convolutional Neural Networks for Visual Recognition*, course notes, ["Putting it together: Minimal Neural Network Case Study"](https://cs231n.github.io/neural-networks-case-study/). A two-layer network on the same kind of spiral data, with the remark that small initial random weights give every class a probability of about one third.

## What to read next

- **[Post 08 - Loss: categorical cross-entropy](nn-008):** the loss function that turns this output into one number to minimise, which for a uniform output over three classes is $\ln 3 \approx 1.0986$.
- **[Post 20 - Assembling full backpropagation](nn-020):** the same Dense, ReLU, Dense, Softmax pipeline walked in reverse, once every component has a `backward` method.
