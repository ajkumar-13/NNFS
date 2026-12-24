# 04 - The Dense layer class and spiral data

> **TL;DR.** Our layers have been loose arrays so far, and loose arrays get lost. In this post we pack a layer into a small class of six lines, `Layer_Dense`, and meet the data that the series works on up to [post 33](nn-033): three spiral arms that defeat every straight line. On the way we ask what a harmless-looking 0.01 in the code is for. The answer depends on how many layers you stack.

![Scatter plot of all 300 spiral points, first feature across and second feature up, both from minus 1 to 1. Class 0 is drawn as blue circles, class 1 as orange squares and class 2 as green triangles, 100 points each. Each class is one arm that winds out from the origin, and the three arms wrap around one another. A side panel gives the arrays: X, shape (300, 2), float32, and y, shape (300,), uint8.](diagrams/01-spiral-data.svg)

*The spiral data: 300 points in the plane, in three classes. A network gets the two coordinates of a point and has to name its class.*

<details>
<summary>In a hurry? The whole post in one minute</summary>

Reading the full post? Leave this closed, because it gives away the answers.

- **A class keeps a layer's numbers together.** Each `Layer_Dense(n_inputs, n_neurons)` owns its weights, its biases and its last output, and shares them with no other layer.
- **Weights now have one column per neuron.** Their shape is $(n_\text{inputs}, n_\text{neurons})$, so the forward call is `np.dot(X, W) + b`, without a transpose.
- **`spiral_data(samples=100, classes=3)` returns two arrays.** `X` has shape $(300, 2)$, one point per row, and `y` has shape $(300,)$, one class label per row.
- **Straight lines fail on it.** A fitted straight-line model gets 118 of the 300 points right. Always giving the same answer gets 100.
- **The weight scale compounds with depth.** Through six layers of 64 neurons, unscaled weights took the spread of the outputs to 21,510. With the factor 0.01 it fell to $2.2 \times 10^{-8}$.
- **The scale that keeps the spread level depends on the width.** For 64 inputs per neuron it is $1/\sqrt{64} = 0.125$.

**Have ten minutes?** Read [Section 5](#5-the-layer_dense-class) for the class and its scale, and [Section 2.1](#21-how-well-does-a-fitted-straight-line-model-do) for the reason why the data are hard.

</details>

> **Before you start.**
>
> **Prerequisites:** [Post 03 - Stacking layers and the forward pass](nn-003).
>
> **Safe to skip?** Yes, if you can write `Layer_Dense` with its `(n_inputs, n_neurons)` weights from memory, know the shapes that `spiral_data(samples=100, classes=3)` returns, and can say why a linear model fails on that data.
>
> **After reading, you will be able to:**
>
> - Implement a Layer_Dense class whose constructor allocates small random weights and zero biases and whose forward method computes a batch's output.
> - Generate the spiral dataset with spiral_data and state the shape and meaning of the arrays X and y it returns.
> - Explain in one sentence why no linear model can separate the three spiral classes.
> - Convert a layer between the two weight-matrix conventions and name the one the series uses from this post on.
> - Trace the shape of every array as a batch passes through one or two Layer_Dense instances.

---

## 1. The question: how is a layer packaged, and what is it pointed at?

A small workshop builds bicycles, all from one plan. The plan hangs on the wall, and nobody can ride it. Every bicycle that leaves the bench gets a card of its own: the height of the saddle, the pressure in the tyres, the day the chain was changed. If you raise the saddle of one bicycle, its card changes. The others never hear about it.

In [post 03](nn-003) we worked without cards. The weights and biases of both layers lay side by side in the script, and only their names told us what belonged together. With two layers that is fine. With fifty, we would sooner or later add the biases of one layer to the output of another.

So we draw a plan, a Python **class** named `Layer_Dense`, and build every layer from it. Two plain functions, one to create the arrays and one for the forward pass, would do for a single layer. A class is better for two reasons:

- **The numbers need a home.** Each layer carries its own weights and biases, as each bicycle has its card.
- **More numbers are coming.** For training, every layer also has to store its gradients, the numbers that say how the error changes with each weight and bias. Without a class, we would hand them from function to function.

The large frameworks do the same. PyTorch's `nn.Linear`, Keras's `Dense` and Flax's `nn.Dense` are all dense layers written as classes.

A finished bicycle also needs a road, and a straight one proves little. We want data that a simple model cannot handle, and that a laptop can learn in seconds. So this post has two questions: **how do we package a layer, and what do we point it at?** We take the road first.

## 2. The spiral dataset

The figure at the top shows our road. Three arms wind outwards from the origin, and each is a class of its own. On its way to distance 1, an arm turns through about 10 radians, a little more than one and a half full turns. A bit of random noise shakes the points off the perfect curve.

The generator comes from the course notes of Stanford's CS231n. The `nnfs` package, which accompanies the book of Kinsley and Kukieła (2020), ships a version of it:

```python
import numpy as np
import nnfs
from nnfs.datasets import spiral_data

nnfs.init()                                 # seed 0, float32 arrays, a patched np.dot

X, y = spiral_data(samples=100, classes=3)
```

[`spiral_dataset.py`](codebox) then prints what came back:

```text
X: (300, 2) float32
y: (300,) uint8
samples per class: [100 100 100]
first three rows of X:
[[0.         0.        ]
 [0.00299556 0.00964661]
 [0.01288097 0.01556285]]
labels of rows 98 to 101: [0 0 1 1]
```

Each row of `X` is one **sample**, here a point, and each column is one **feature**, here a coordinate. `y` holds one **label** per row, the class 0, 1 or 2. Inputs together with the answers that they should lead to are the usual format of **supervised learning**.

The rows are sorted. Rows 0 to 99 are class 0, rows 100 to 199 class 1, and rows 200 to 299 class 2. Within a class the points run outwards, so the first row of each class is the origin itself. `X` always has `samples * classes` rows and 2 columns.

`nnfs.init()` does three things, so that you get the same numbers as we do:

- It sets the seed of NumPy's random generator to 0, so every run draws the same numbers.
- It makes `np.zeros`, `np.random.randn` and `np.eye` return `float32`, numbers stored in 32 bits, as is usual in deep learning, in place of NumPy's 64-bit `float64`. Arrays made in other ways, for example with `np.array` or `np.ones`, stay `float64`.
- It replaces `np.dot` with a version that computes in `float64` and returns `float32`, to keep results consistent from one machine to the next.

> **Watch out.** Call `nnfs.init()` at the top, before you create any array. If you add it to an older script, `np.dot` on plain lists, as in [post 01](nn-001), stops working: the new `np.dot` answers with `AttributeError: 'list' object has no attribute 'astype'`, and `np.array` around each list cures that. If you leave it out and set the seed yourself, you get `float64` arrays. The layer output of Section 6 then differs from ours by at most $1.6 \times 10^{-9}$.

### 2.1. How well does a fitted straight-line model do?

A **linear classifier** for three classes computes three scores. Each is a weighted sum of the two coordinates plus a bias, and the largest score wins. That is one dense layer with 2 inputs and 3 neurons, which we will write `Layer_Dense(2, 3)`. The places where two scores are equal lie on a straight line, so the model cuts the plane into at most three regions with straight edges.

> **Predict first.** We train such a layer on all 300 points until it stops improving, and test it on the same points. Look at the figure at the top. How many does it get right?
>
> - **A.** About 270, because three classes need only three regions
> - **B.** About 120
> - **C.** About 200, because the outer ends of the arms are far apart

<details>
<summary>Check your prediction</summary>

**B.** It gets 118 of 300, or 39.3 percent. Always giving the same answer gets 100. Each arm goes all the way round the origin, so any slice large enough to hold most of one arm also holds long pieces of the other two. Answer A counts the classes and forgets their shape.

</details>

![The 300 spiral points of the first figure over three tinted regions with straight edges, one for each class that a trained Layer_Dense(2, 3) answers there. Every arm passes through all three regions. The layer gets 118 of 300 points right, 39.3 percent, against 100 of 300, 33.3 percent, for one fixed answer.](diagrams/05-straight-line-regions.svg)

*The best that training found for the straight-line model. Each region holds points of all three classes.*

After step 100 of the training, the score no longer changes. A quite different method, a least-squares fit, which solves for the weights directly instead of training them, also gets 118.

One caveat: both methods minimise a smooth measure of error, and not the number of wrong answers. So 118 is what a *fitted* linear model scores here. Three straight-edged regions, placed by hand, can get more. But no weights and biases can separate the classes, because no straight cut follows an arm that bends around the others. What we need is a network whose boundary can bend. We train one in [post 22](nn-022).

<details>
<summary>Show the script's output</summary>

[`linear_baseline.py`](codebox) borrows its training loop from later posts: the softmax of [post 06](nn-006), the loss of [post 08](nn-008), the gradient of [post 19](nn-019) and the update of [post 22](nn-022). Nothing else in this post depends on it.

```text
always answering one class: 100 of 300 correct, 33.3%
step    0: loss 1.0985, 101 of 300 correct, 33.7%
step   10: loss 1.0882, 117 of 300 correct, 39.0%
step  100: loss 1.0830, 118 of 300 correct, 39.3%
step 1000: loss 1.0830, 118 of 300 correct, 39.3%
least squares: 118 of 300 correct, 39.3%
least-squares predictions per class: [100 129  71]
```

</details>

### 2.2. Why this dataset and not MNIST

MNIST, 60,000 small images of handwritten digits for training, is the classic first dataset. Each image has 784 features, and nobody can draw a chart with 784 axes. The spiral has two, so the data and the boundary that a network draws through them fit on one chart. MNIST gets its turn in the [MNIST project](nn-p01).

## 3. A short Python OOP refresher

Before we draw the plan, here are the four Python words that it uses. OOP stands for object-oriented programming.

| Term | What it is | In our code |
|---|---|---|
| Class | the plan: which data an object holds, and what it can do | `class Layer_Dense:` |
| Instance | one object built from the plan, with its own data | `dense1 = Layer_Dense(2, 3)` |
| `self` | the name, inside the class, for "this particular instance" | `self.weights = ...` |
| `__init__` | the **constructor**, which runs by itself when an instance is created | `def __init__(self, n_inputs, n_neurons):` |

A function that belongs to a class is a **method**, and data stored on an instance is an **attribute**. The smallest useful example swaps the bicycles for dogs:

```python
class Dog:
    def __init__(self, name):
        self.name = name

a = Dog("Buddy")    # __init__ runs with self = a, name = "Buddy"
b = Dog("Lucy")     # __init__ runs again with self = b, name = "Lucy"
print(a.name, b.name)   # "Buddy Lucy"

a.name = "Rex"          # change one instance
print(a.name, b.name)   # "Rex Lucy": b is untouched
```

`a` has a new name, and `b` never hears about it. In the same way, `dense1` and `dense2` will have separate weights. For more, read the chapters on classes in Ramalho's *Fluent Python* (2022).

## 4. The weight-matrix convention, revisited

Posts 01 to 03 stored one **row** of weights per neuron, and every batch needed a `.T`. [Post 02](nn-002), in its Section 7, showed the other choice, one **column** per neuron. Our layer class makes that switch, for the rest of the series:

| Convention | Shape of $\mathbf{W}$ | Forward pass |
|---|---|---|
| Posts 01 to 03 | $(n_\text{neurons}, n_\text{inputs})$, rows are neurons | `np.dot(X, W.T) + b` |
| `Layer_Dense`, from this post on | $(n_\text{inputs}, n_\text{neurons})$, columns are neurons | `np.dot(X, W) + b` |

A layer now computes

$$\mathbf{Z} = \mathbf{X}\mathbf{W} + \mathbf{b}$$

To convert a layer from one layout to the other, transpose its weights once. The script [`weight_convention.py`](codebox) does this for the first layer of [post 03](nn-003). Both calls return the same numbers.

![Two grids of the same twelve weights from post 03. On the left weights_old, shape (3, 4), a row per neuron, used as np.dot(inputs, weights_old.T) + biases; on the right weights_new, shape (4, 3), a column per neuron, used as np.dot(inputs, weights_new) + biases. Neuron 1's weights 0.20, 0.80, minus 0.50 and 1.00 are shaded as a row on the left and as a column on the right, and an arrow labelled transpose joins the two grids.](diagrams/02-weight-convention.svg)

*Neuron 1 is a row on the left and a column on the right. Both calls return the same output, whose first row is 4.8, 1.21, 2.385.*

### 4.1. Why bother switching

There is no transpose to forget, and `np.dot(X, W) + b` reads like the formula. The price is a new habit: the number of *rows* of $\mathbf{W}$ is now the number of inputs. Neither layout is more correct.

> **Watch out.** Weights from older code may still be in the old layout. For 3 neurons with 2 inputs, NumPy notices: `shapes (300,2) and (3,2) not aligned: 2 (dim 1) != 3 (dim 0)`. For a layer with as many neurons as inputs it does not, and you get wrong numbers in the right shape, the silent failure of post 02.

## 5. The `Layer_Dense` class

Here is the whole plan:

```python
class Layer_Dense:

    def __init__(self, n_inputs, n_neurons):
        # Small random weights; zero biases.
        self.weights = 0.01 * np.random.randn(n_inputs, n_neurons)
        self.biases  = np.zeros((1, n_neurons))

    def forward(self, inputs):
        self.output = np.dot(inputs, self.weights) + self.biases
```

![A card with the six lines of the Layer_Dense class, the constructor marked as running once when an instance is made and the forward method as running on every call, joined by dashed lines to two instance cards below. X, shape (300, 2), flows into dense1 = Layer_Dense(2, 3), with weights (2, 3) and biases (1, 3); its output, (300, 3), flows into dense2 = Layer_Dense(3, 3), with weights (3, 3) and biases (1, 3), which gives dense2.output, (300, 3). dense1 holds 9 parameters, 6 weights and 3 biases, and dense2 12, 9 weights and 3 biases.](diagrams/03-dense-layer-class.svg)

*One plan, and the two layers that [Section 6](#6-using-the-class) builds from it. Each has its own weights, biases and output.*

Here our workshop stops being a good picture. Its bicycles all come in one size, while this plan takes two numbers and builds a layer of any size. And nobody rides a bicycle through another one.

### 5.1. `__init__` allocates the state

The constructor takes the number of inputs per neuron and the number of neurons. From these it creates the two arrays that the layer will own. Choosing their first values is called **initialisation**.

**The weights are small random numbers.** `np.random.randn(n_inputs, n_neurons)` draws each one from the standard normal distribution, with mean 0 and standard deviation 1. The **standard deviation** measures spread: how far the numbers typically lie from their mean. Then each weight is multiplied by 0.01.

Why random? If all weights started equal, with the biases at zero, all neurons of a layer would compute the same output. In a hidden layer they would also receive the same update in training, and so remain copies of one another. Random weights prevent this, which is called **symmetry breaking**.

And why 0.01? Let's leave it out and see. We stack six layers of 64 neurons on the spiral data, with nothing between them, and measure the spread of each layer's output.

> **Predict first.** With plain `randn` weights, the outputs of the first layer have a standard deviation of 0.57. What is it after the sixth layer?
>
> - **A.** About 0.6, because positive and negative weights cancel out
> - **B.** About 3.4, six times as much
> - **C.** About 20,000

<details>
<summary>Check your prediction</summary>

**C.** It is 21,510. From the second layer on, each output is a sum of 64 terms, positive and negative. They do cancel in part, but not completely: such a sum is typically about $\sqrt{64} = 8$ times as large as one term. So every layer multiplies the spread by about 8, and five more layers multiply it by about $8^5$. That predicts about 18,700, close to the measured value. Answer B adds where the layers multiply.

</details>

Here is the rule. **Each layer multiplies the typical size of its input by about the weight scale times the square root of the number of inputs per neuron.** This holds for random weights like ours, with zero biases and no activation in between. For our stack:

- **Scale 1.0:** $1.0 \times \sqrt{64} = 8$. The outputs explode.
- **Scale 0.01:** $0.01 \times \sqrt{64} = 0.08$. They shrink about 12 times per layer, from 0.0057 after the first to $2.2 \times 10^{-8}$ after the sixth.
- **Scale 0.125:** $0.125 \times \sqrt{64} = 1$. They keep their size, between 0.07 and 0.09 through all six layers.

![Line chart on a log scale of the standard deviation of each layer's output through six 64-neuron layers. With scale 1.0 it climbs from 0.5651 to 21,510, times 8.243 per layer; with scale 0.125 it stays between 0.07063 and 0.08204, times 1.030 per layer; with scale 0.01 it falls from 0.005651 to 2.151 times 10 to the minus 8, times 0.082 per layer.](diagrams/04-init-scale.svg)

*Each step on the vertical axis is a factor of 100. Of the three scales, $0.125 = 1/\sqrt{64}$ holds the spread level.*

<details>
<summary>Show the script's output</summary>

[`init_scale.py`](codebox) uses the same random draws for all three columns. With no activation and zero biases, weights that are 100 times as large make the output of layer $L$ larger by a factor of $100^L$. You can see that by comparing the first two columns.

```text
standard deviation of each layer's output, 64 neurons per layer
layer   scale 0.01      scale 1.0       scale 0.125
1       5.651e-03       5.651e-01       7.063e-02
2       4.787e-04       4.787e+00       7.480e-02
3       4.095e-05       4.095e+01       7.997e-02
4       3.359e-06       3.359e+02       8.201e-02
5       2.586e-07       2.586e+03       7.892e-02
6       2.151e-08       2.151e+04       8.204e-02
average change per extra layer (layer 6 over layer 1, fifth root):
  scale 0.01: x 0.082   (scale * sqrt(64) = 0.08)
  scale 1.0: x 8.243   (scale * sqrt(64) = 8.00)
  scale 0.125: x 1.030   (scale * sqrt(64) = 1.00)
```

</details>

So 0.01 is a cautious default. It keeps the outputs small, and it works for the shallow networks of this series. In a deep network it lets the signal fade away, and no error tells you.

> **Good to know.** Choosing the scale for each layer from its size is the idea of Xavier or Glorot initialisation (Glorot and Bengio, 2010) and He initialisation (He et al., 2015). [Post 33](nn-033) builds both, and shows what a faded signal does to training.

**The biases start at zero.** The random weights already make the neurons different, so random biases would only make debugging harder. The shape is $(1, n_\text{neurons})$, where [post 03](nn-003) used $(n_\text{neurons},)$. NumPy adds either one to every row of the batch, by the rule of [post 05](nn-005). We write the 1 because it says what we mean: a single row.

### 5.2. `forward` runs the computation

`forward` takes a batch, either the data or the output of the layer before. It multiplies, adds the biases, and stores the result as `self.output`. The activation functions of [post 06](nn-006) will do the same. The next layer reads `dense1.output`, and you can print it at any time.

> **Watch out.** `forward` stores its result and returns nothing. After `result = dense1.forward(X)`, the name `result` holds `None`, and `result[:5]` stops with `TypeError: 'NoneType' object is not subscriptable`. Read `dense1.output` instead.

### 5.3. What `Layer_Dense` is *not*

Our plan is a minimal one, and later posts add to it.

- **It is not non-linear.** `forward` has no activation function, so a stack of these layers is still one linear layer, as [post 03](nn-003) showed. On the spiral, two of them can do no better than one. Activations come in [post 06](nn-006).
- **It is not a model.** A model that learns also needs a loss and a training loop.
- **It does not train itself.** The weights stay as they were drawn. Changing them takes gradients (posts 12 to 21) and an optimiser (posts 22 to 27).
- **It does not remember its input.** The backward pass will need it, and [post 16](nn-016) adds the line `self.inputs = inputs`.

## 6. Using the class

Now the first bicycle goes on the road:

```python
nnfs.init()

X, y = spiral_data(samples=100, classes=3)

dense1 = Layer_Dense(2, 3)   # 2 input features, 3 neurons
dense1.forward(X)

print(dense1.output[:5])
```

> **Predict first.** The weights are random, and nothing has been trained. What is the first row of `dense1.output`?
>
> - **A.** Three zeros
> - **B.** Three small random numbers, different from one another
> - **C.** One small random number, three times

<details>
<summary>Check your prediction</summary>

**A.** The first sample is the origin, $(0, 0)$. Zero times any weight is zero, and the biases are zero too. Answer B is right for nearly all other rows. Only the first point of each class is at the origin.

</details>

[`dense_layer.py`](codebox) prints:

```text
[[ 0.0000000e+00  0.0000000e+00  0.0000000e+00]
 [-1.0475188e-04  1.1395361e-04 -4.7983500e-05]
 [-2.7414842e-04  3.1729150e-04 -8.6921798e-05]
 [-4.2188365e-04  5.2666257e-04 -5.5912682e-05]
 [-5.7707680e-04  7.1401405e-04 -8.9430439e-05]]
```

Rows two to five are tiny, because their points lie within 0.05 of the origin and the weights carry the factor 0.01. Over all 300 rows, no entry is larger than 0.0175 in absolute value.

> **Watch out.** A layer takes the next numbers from the random generator, so the order of your lines matters. Here `spiral_data` uses 300 random numbers for its noise, and `dense1` gets the six after them. Its first weight row is `[-0.01306527  0.01658131 -0.00118164]`. If you create the layer before the data, that row is `[0.01764052 0.00400157 0.00978738]`. Both are fine, but only the first reproduces our output. Without a seed, the weights change on every run.

### 6.1. Shape trace

| Symbol | Shape | Where it comes from |
|---|---|---|
| `X` | $(300, 2)$ | 300 spiral points, 2 features each |
| `dense1.weights` | $(2, 3)$ | `n_inputs=2`, `n_neurons=3` |
| `dense1.biases` | $(1, 3)$ | one bias per neuron, as a row |
| `dense1.output` | $(300, 3)$ | $(300, 2) \cdot (2, 3)$, with the bias row added to all 300 rows |

The number of parameters is $n_\text{inputs} \cdot n_\text{neurons} + n_\text{neurons}$, here 9. The size of the batch does not appear in it.

> **Find the mistake.** A colleague reasons that 300 points go into the layer, and writes `Layer_Dense(300, 3)`. NumPy objects: `shapes (300,2) and (300,3) not aligned: 2 (dim 1) != 300 (dim 0)`. So the colleague calls `forward(X.T)`. The error is gone, and the output has shape $(2, 3)$. "Fixed," says the colleague. Is it?

<details>
<summary>Show the mistake</summary>

**`n_inputs` is the number of features, not the number of samples.** The output should have one row per point, and this one has one row per *coordinate*. Each neuron now mixes 300 different points into one number, and a batch of 200 points would no longer fit. The right layer is `Layer_Dense(2, 3)`, however many points there are. NumPy's complaint was correct, and the transpose only silenced it.

</details>

### 6.2. Two stacked layers

The second layer reads what the first one stored:

```python
dense2 = Layer_Dense(3, 3)    # 3 inputs (the three outputs of dense1), 3 neurons
dense2.forward(dense1.output)
```

It has 3 inputs because `dense1` has 3 neurons. That is the rule of [post 03](nn-003), and the class does not change it. The data fix `n_inputs` for the first layer, and the layer before fixes it for every other one. The number of neurons is yours to choose, apart from the last layer, which needs one output per class.

The output has shape $(300, 3)$ again, and no entry is larger than 0.00021 in absolute value, against 0.0175 one layer earlier. The fading of [Section 5.1](#51-__init__-allocates-the-state) has begun. `dense2` owns $3 \times 3 + 3 = 12$ parameters, and the stack $9 + 12 = 21$.

> **Watch out.** Give every place in a stack its own instance. The constructor runs once for each `Layer_Dense(...)` that you write, and that is when the weights are drawn. If you use one instance in two places, both places share one set of weights, and the second call to `forward` overwrites the output of the first. NumPy raises no error.

## 7. Make it run: seven short scripts

Each of these scripts runs in about a second or less on a CPU.

- The data and the straight-line model: [`spiral_dataset.py`](codebox) and [`linear_baseline.py`](codebox).
- The two dogs: [`classes_and_instances.py`](codebox).
- The layer: [`weight_convention.py`](codebox), [`dense_layer.py`](codebox) and [`init_scale.py`](codebox).
- The mistakes of this post, made on purpose, with their error messages: [`pitfalls.py`](codebox).

## Case file: nine layers and a silent needle

The earthquake station below is invented, and so is its code. The rules that you need come from this post.

A station on a hillside records every shake of the ground. Some shakes are earthquakes, some are blasts in the quarry, and some are lorries. A colleague wants a network to tell them apart, and sends you this code for review. `X` holds 800 shakes with 25 measurements each, scaled so that typical values are around 1:

```python
hidden = [Layer_Dense(25, 25)] * 8      # eight hidden layers
out = Layer_Dense(25, 3)

values = X
for layer in hidden:
    layer.forward(values)
    values = layer.output
out.forward(values)
```

"Nine layers, no errors, and the output is $(800, 3)$," says the note. In Python, `[item] * 8` makes a list that holds the same item eight times.

> **Case question 1.** How many parameters does this network own?
>
> - **A.** 5,278
> - **B.** 5,075
> - **C.** 728

<details>
<summary>Check your answer</summary>

**C.** `Layer_Dense(25, 25)` is written once, so the constructor runs once, and one layer stands in the list eight times. It has $25 \times 25 + 25 = 650$ parameters, and the last layer has $25 \times 3 + 3 = 78$. Answer A is what the colleague wanted: $8 \times 650 + 78$. Answer B counts only the weights of that wish.

</details>

> **Case question 2.** The colleague now creates eight separate layers and prints the output. Every number is smaller than a billionth. "The needle is not moving," says the technician, "so the cable must be loose." What do you say?
>
> - **A.** The technician is right: with typical inputs around 1, outputs this small mean that no signal arrives
> - **B.** The cable can be fine: nine layers with this scale make the signal fade that much
> - **C.** The biases are to blame: they are all zero, and that wipes out the signal

<details>
<summary>Check your answer</summary>

**B.** Each neuron has 25 inputs, so a layer multiplies the typical size by about $0.01 \times \sqrt{25} = 0.05$. Nine layers give $0.05^9$, about $2 \times 10^{-12}$. Answer A would be a fair guess for one layer, whose outputs would be around 0.05. A dead cable would send zeros, and with zero biases the output would then be exactly 0. As for C, a bias of zero adds nothing and takes nothing away.

</details>

<details>
<summary>Close the case</summary>

You send the code back with three comments. Create eight separate layers. Replace 0.01 by a scale that fits the width, here about $1/\sqrt{25} = 0.2$. And ask what the eight layers are for: with nothing between them, all nine do the work of a single linear layer. Until activations are added, one `Layer_Dense(25, 3)` can do as much. The cable stays where it is.

</details>

## Common pitfalls

A last look at the traps, each of which you have now met:

1. Setting `n_inputs` to the batch size. It is the number of features.
2. Using one `Layer_Dense` instance in two places, so that both share their weights.
3. Loading weights with one row per neuron into a class that expects one column per neuron.
4. Reading the return value of `forward`, which is `None`, instead of `dense1.output`.
5. Creating the layers before the data, and wondering why the numbers differ.
6. Carrying the scale 0.01 into a deep network, where the signal fades without an error.

## Further reading

- Glorot, X. and Bengio, Y., *["Understanding the Difficulty of Training Deep Feedforward Neural Networks"](https://proceedings.mlr.press/v9/glorot10a.html)* (AISTATS, 2010).
- He, K., Zhang, X., Ren, S., and Sun, J., *["Delving Deep into Rectifiers: Surpassing Human-Level Performance on ImageNet Classification"](https://arxiv.org/abs/1502.01852)* (ICCV, 2015).
- Kinsley, H. and Kukieła, D., *[Neural Networks from Scratch in Python](https://nnfs.io/)*, chapter 3 (2020), and the `nnfs` package that ships `spiral_data`.
- Paszke, A., et al., *["PyTorch: An Imperative Style, High-Performance Deep Learning Library"](https://arxiv.org/abs/1912.01703)* (NeurIPS, 2019). The design behind `nn.Module`, PyTorch's class for layers and models.
- Ramalho, L., *[Fluent Python](https://www.oreilly.com/library/view/fluent-python-2nd/9781492056348/)*, the chapters on classes and protocols (O'Reilly, 2nd edition, 2022).
- Stanford CS231n, *Convolutional Neural Networks for Visual Recognition*, course notes, ["Putting it together: Minimal Neural Network Case Study"](https://cs231n.github.io/neural-networks-case-study/). The source of the spiral generator.

## What to read next

- **[Post 05 - Array summation, keepdims, and broadcasting](nn-005):** the rule that adds one row of biases to all 300 rows, and the sums that the softmax and the loss need.
- **[Post 16 - Coding backpropagation](nn-016):** the version of `Layer_Dense` that also stores its inputs and can run backwards.
