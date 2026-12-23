# 03 - Stacking layers and the forward pass

> **TL;DR.** To build a deeper network, you hand the output of one layer to the next. In this post we chain two layers by hand and in NumPy, follow the shape of every array, and see which mistakes NumPy reports and which ones it lets through. Then we ask an awkward question: what did the second layer actually buy us?

![The post's network drawn left to right: four input nodes x1 to x4, three neurons in layer 1, the hidden layer, and three in layer 2, the output layer, each neuron joined to every node of the column before it. The four connections into the first neuron of layer 1 and the three into the first neuron of layer 2 are highlighted. Above the connections are the arrays they carry, X of shape (N, 4) and Z1 of shape (N, 3), and a brace over the three output arrows labels them Z2 of shape (N, 3), the output. Under layer 1: W1 of shape (3, 4) and b1 of shape (3,), 3 neurons with 4 weights each, 12 plus 3 is 15 parameters, and Z1 = X W1 transposed + b1. Under layer 2: W2 of shape (3, 3) and b2 of shape (3,), 3 neurons with 3 weights each, 9 plus 3 is 12 parameters, and Z2 = Z1 W2 transposed + b2. The network has 15 plus 12, which is 27 parameters.](diagrams/01-two-layer-network.svg)

*The network of this post. Each layer does what you know from posts 01 and 02. The new part is the middle: what layer 1 puts out is what layer 2 reads. A layer whose output goes to another layer is called **hidden**.*

<details>
<summary>In a hurry? The whole post in one minute</summary>

Reading the full post? Leave this closed, because it gives away the answers.

- **The forward pass is one formula, applied layer after layer.** The output of each layer is the input of the next, $\mathbf{Z}_\ell = \mathbf{Z}_{\ell-1} \mathbf{W}_\ell^\top + \mathbf{b}_\ell$, and it starts with $\mathbf{Z}_0 = \mathbf{X}$.
- **Each weight matrix is sized by two neighbours.** It has one row per neuron of its own layer, and one column per neuron of the layer before.
- **The batch size runs straight through.** Layers change how many numbers describe a sample, and never how many samples there are.
- **Two layers with nothing between them do the work of one.** Our two layers have 27 parameters, and a single layer with 15 gives the same outputs for every input. The same holds for any number of layers.
- **A non-linear activation between the layers blocks this merger.** That is the subject of post 06.
- **NumPy reports only some mistakes.** A forgotten transpose on a square weight matrix, or biases stored as a column, can return wrong numbers in the right shape.

**Have ten minutes?** Read [Section 4](#4-the-forward-pass-chain) for the argument, and [Section 8.1](#81-one-layer-that-does-the-work-of-two) for the same thing in numbers.

</details>

> **Before you start.**
>
> **Prerequisites:** [Post 01 - Neurons and layers](nn-001), [Post 02 - NumPy and the dot product](nn-002).
>
> **Safe to skip?** Yes, if you can chain two `np.dot` calls into a two-layer forward pass, state the shape of every array in it, and prove what the second layer adds when nothing stands between the two.
>
> **After reading, you will be able to:**
>
> - Implement a two-layer forward pass in NumPy by feeding the first layer's output into the second.
> - Predict the shape of every intermediate array in a stack of dense layers before running the code.
> - Pick the weight-matrix shape of each layer from the sizes of the layers around it.
> - Explain in one sentence why dense layers stacked without activations are no more powerful than a single layer.

---

## 1. The question: how does one layer feed the next?

It is a busy day at a small newspaper. There has been a storm, a strike, a football match and a wedding. Three reporters each write one report, and each mixes the four events in different proportions: a lot of storm, a little football, no wedding at all.

In the next room sit three editors. They have seen none of the events, only the reports. Each editor mixes the three reports, again in fixed proportions, into one story for the front page.

Then the new owner of the paper walks through both rooms, counts the salaries, and asks: "Could one room do this?"

This newspaper is the network in the figure: four inputs, three neurons in the first layer, three in the second. The proportions are the weights, which in a network can also be negative. Computing the layers in order, from the input to the last one, is the **forward pass**.

So we have two questions. **How must the layers fit together, so that one can feed the next? And what can two layers do that one cannot?**

The comparison is honest as long as our editors only mix. Real editors also check facts, and throw things away. Keep the throwing away in mind, because it comes back in [Section 4](#4-the-forward-pass-chain).

> **Good to know.** Stacks are older than today's way of training them. In 1968, Ivakhnenko published a method that builds a network and fits it one layer at a time, and by 1971 it had produced one with eight layers. Rumelhart, Hinton and Williams (1986) made backpropagation widely known, the method that lets all layers be trained together. We build it in posts 09 to 22.

## 2. A recap of what one layer does

A dense layer takes a batch $\mathbf{X}$ of shape $(N, n)$: $N$ samples with $n$ numbers each. Its $m$ neurons keep their weights in $\mathbf{W}$, of shape $(m, n)$, with one row per neuron, and their biases in $\mathbf{b}$, of shape $(m,)$. The output has one row per sample and one column per neuron, so its shape is $(N, m)$:

$$\mathbf{Z} = \mathbf{X} \mathbf{W}^\top + \mathbf{b}$$

The transpose is there because we store one row per neuron ([post 02](nn-002)). From [post 04](nn-004) on, the weights have shape $(n, m)$ and the biases $(1, m)$, and the `.T` goes away.

## 3. The architecture, drawn out

Our network has $n = 4$ inputs, $m_1 = 3$ neurons in layer 1 and $m_2 = 3$ neurons in layer 2. Layer 2 is the **output layer**, because its values are the result. Layer 1 is hidden: its values stay inside, and nobody compares them with a right answer. In a deeper stack, every layer except the last is hidden.

One rule gives the size of each weight matrix:

**The number of weights per neuron in a layer equals the number of neurons in the layer before it.**

For layer 1, the "layer before" is the input with its 4 numbers. So $\mathbf{W}_1$ has shape $(3, 4)$: three neurons with four weights each. Layer 2 reads the three outputs of layer 1, so $\mathbf{W}_2$ has shape $(3, 3)$. Each layer has three biases, one per neuron.

> **Watch out.** It is tempting to give layer 2 four weights per neuron, because the data have four features. But layer 2 never sees the data. An editor needs one proportion for each *report*, however many events there were. With a `weights2` of shape $(3, 4)$, `np.dot` stops: `shapes (3,3) and (4,3) not aligned`.

Layer 1 has 15 parameters and layer 2 has 12, which makes 27. Before you read on, answer the owner of the newspaper.

> **Predict first.** Take away layer 2 and keep a single layer from 4 inputs to 3 neurons. It has 15 parameters, and you may choose them freely. Can it give the same outputs as our two layers with their 27?
>
> - **A.** No, because 27 numbers hold more than 15 can express
> - **B.** For the three samples of one batch, but not for every input
> - **C.** Yes, for every input

<details>
<summary>Check your prediction</summary>

**C.** One room could do it. Whatever the weights and biases of our two layers are, there is a single layer that gives the same outputs for every input. Answer A counts parameters, but more parameters do not have to mean a larger choice of functions. Section 4 shows how to find the 15 numbers.

</details>

### 3.1. What stacking does *not* do

**Stacking alone adds no new abilities.** A mixture of mixtures is another mixture. A function that only takes weighted sums of its inputs is called **linear**. The bias adds a constant, which strictly makes a dense layer *affine*, but we follow common usage and say linear.

**Stacking alone does not discover features.** The hidden values $\mathbf{Z}_1$ are often called a **representation**, the input rewritten in the network's own terms. Here, each of these values is a weighted sum of the four inputs plus a constant. For features that go beyond such sums, a network needs something more between its layers, and training to find them.

**Stacking is not free.** For each sample, a layer multiplies once per weight. Our network needs $3 \cdot 4 + 3 \cdot 3 = 21$ multiplications, and each further layer adds its own term.

> **Predict first.** We double the number of neurons in both layers, from 3 to 6. The input keeps its 4 numbers. How many multiplications does one sample need now, instead of 21?
>
> - **A.** 42, because everything has doubled
> - **B.** 60
> - **C.** 84, because doubling the width makes four times the work

<details>
<summary>Check your prediction</summary>

**B.** $6 \cdot 4 + 6 \cdot 6 = 60$. Layer 1 goes from 12 to 24, because its input did not grow. Layer 2 goes from 9 to 36, because it has twice as many neurons and each reads twice as many numbers. In a deep stack most layers are of the second kind, so there doubling every width costs close to four times as much.

</details>

## 4. The forward-pass chain

The forward pass of our network is two lines:

$$\mathbf{Z}_1 = \mathbf{X} \mathbf{W}_1^\top + \mathbf{b}_1$$

$$\mathbf{Z}_2 = \mathbf{Z}_1 \mathbf{W}_2^\top + \mathbf{b}_2$$

The second line starts from $\mathbf{Z}_1$, and not from $\mathbf{X}$. For any number of layers $L$, let $\ell$ count them from 1 to $L$:

$$\mathbf{Z}_\ell = \mathbf{Z}_{\ell - 1} \mathbf{W}_\ell^\top + \mathbf{b}_\ell, \qquad \mathbf{Z}_0 = \mathbf{X}$$

### From two rooms to one

Now for the owner's question. We put the first line into the second, in the place of $\mathbf{Z}_1$:

$$\mathbf{Z}_2 = (\mathbf{X} \mathbf{W}_1^\top + \mathbf{b}_1) \mathbf{W}_2^\top + \mathbf{b}_2$$

Next, we multiply out the bracket. Both parts of it meet $\mathbf{W}_2^\top$:

$$\mathbf{Z}_2 = \mathbf{X} \mathbf{W}_1^\top \mathbf{W}_2^\top + \mathbf{b}_1 \mathbf{W}_2^\top + \mathbf{b}_2$$

Only the first term contains the input. The other two are the same for every sample, because $\mathbf{b}_1$ is the same row for every sample, and so is its product with $\mathbf{W}_2^\top$. So we give each group a name, with a star:

$$\mathbf{Z}_2 = \mathbf{X} \underbrace{(\mathbf{W}_1^\top \mathbf{W}_2^\top)}_{\mathbf{W}_\ast} + \underbrace{(\mathbf{b}_1 \mathbf{W}_2^\top + \mathbf{b}_2)}_{\mathbf{b}_\ast} = \mathbf{X} \mathbf{W}_\ast + \mathbf{b}_\ast$$

And this is the formula of one dense layer. The product $(4, 3) \cdot (3, 3)$ gives $\mathbf{W}_\ast$ the shape $(4, 3)$, and $\mathbf{b}_\ast$ has shape $(3,)$. $\mathbf{W}_\ast$ already faces the input, so it is used without a transpose. Transposing a product reverses the order of its factors. So, stored like our other weights, one row per neuron, it is $\mathbf{W}_\ast^\top = \mathbf{W}_2 \mathbf{W}_1$, of shape $(3, 4)$.

In the newsroom, the storm reaches a story through all three reports. Multiply the storm's share in each report by that report's share in the story, and add the three products. Now you know how much storm the story contains, and one person could have written it straight from the events.

With more layers, you repeat the substitution. Any number of layers without activations collapses into one, with $\mathbf{W}_\ast = \mathbf{W}_1^\top \mathbf{W}_2^\top \cdots \mathbf{W}_L^\top$.

### What the collapse costs us

A linear layer moves in straight lines. Raise one input by 1, and each output changes by a fixed amount, wherever you started. Halfway between two inputs, the output is halfway between the two outputs. A stack without activations has the same limits, however deep it is.

It can even be weaker than one layer. In a stack of sizes $4 \to 2 \to 3$, every sample is squeezed through two numbers on the way, and all three outputs are computed from these two. A single layer from 4 inputs to 3 neurons has no such bottleneck. This happens when a hidden layer is narrower than both the input and the output.

### What an activation changes

An **activation function** is a function that is applied to a layer's outputs before they are handed on. Here the editor who throws things away returns. Suppose that every negative number in $\mathbf{Z}_1$ is replaced by 0. We write $f$ for this step:

$$\mathbf{Z}_2 = f(\mathbf{X} \mathbf{W}_1^\top + \mathbf{b}_1) \, \mathbf{W}_2^\top + \mathbf{b}_2$$

Now the bracket belongs to $f$, and in general we can no longer multiply it out. The two weight matrices do not meet, and the merger is blocked. Three details matter:

- **The function must be non-linear.** If $f$ only multiplies by a number and adds another, everything still merges.
- **It must stand between the layers.** Placed after the last layer, it leaves the layers before it free to collapse into one.
- **It makes new functions possible, and no more.** Whether the network computes something useful still depends on its weights.

Which functions to use, and where, is the subject of [post 06](nn-006).

> **Good to know.** How much does it open? Cybenko (1989) and Hornik (1991) proved that one hidden layer with enough neurons and a suitable activation can approximate any continuous function on a closed, bounded region as closely as you like. Cybenko used sigmoid-shaped activations, and Hornik a much wider class. The theorems promise that such weights exist. They do not say how to find them.

## 5. Tracing the shapes

Here are all arrays of the forward pass, for a batch of $N = 3$ samples, with the numbers that we compute in Section 8.

![Every array of the forward pass for the batch of 3 samples, each product drawn with its left factor beside the result and its right factor above it. Layer 1: the input X, shape (3, 4), one row per sample; above the result, W1 transposed, shape (4, 3), whose column k holds the weights of neuron k, and the bias b1, shape (3,), 2.0, 3.0, 0.5; the result Z1, shape (3, 3), holds 4.8, 1.21, 2.385 in its first row. Z1 is also the left factor of layer 2, under W2 transposed, shape (3, 3), and b2, minus 1.0, 2.0, minus 0.5; the result Z2, shape (3, 3), starts 0.5031, minus 1.04185, minus 2.03875. Row 1 of Z1, column 1 of W2 transposed and the first bias of b2, minus 1.0, are outlined, and arrows lead from the row and from the bias into 0.5031, which a caption line works out as 0.1 times 4.8, minus 0.14 times 1.21, plus 0.5 times 2.385, minus 1.0. A note at the top left says that row i on the left meets column k above at entry (i, k), and under it stand the two layer calls, Z1 = X W1 transposed + b1 and Z2 = Z1 W2 transposed + b2, and the same calls as the code writes them, np.dot(inputs, weights1.T) + biases1 and np.dot(layer1_outputs, weights2.T) + biases2.](diagrams/02-batch-through-two-layers.svg)

*Follow one sample from left to right. $\mathbf{Z}_1$ is the result of layer 1 and, in the same place, the left factor of layer 2.*

The batch size stays on the first axis from start to finish, because a layer changes how many numbers describe a sample, and not how many samples there are. The 4 of the input meets only the first weight matrix, which turns it into a 3. No later layer sees it.

## 6. The weight-matrix shape rule, restated

Let's change the width of one layer, and see how far the change travels.

> **Predict first.** The hidden layer gets a fourth neuron, so the sizes are now $4 \to 4 \to 3$. Which arrays change their shape?
>
> - **A.** $\mathbf{W}_1$, $\mathbf{b}_1$, $\mathbf{Z}_1$ and $\mathbf{W}_2$
> - **B.** $\mathbf{W}_1$ and $\mathbf{b}_1$, because only this layer has changed
> - **C.** Every array behind the input, up to and including $\mathbf{Z}_2$

<details>
<summary>Check your prediction</summary>

**A.** The new neuron brings a row of weights and a bias, so $\mathbf{W}_1$ becomes $(4, 4)$ and $\mathbf{b}_1$ becomes $(4,)$. It also adds a column to $\mathbf{Z}_1$, and each neuron of layer 2 needs a weight for it, so $\mathbf{W}_2$ becomes $(3, 4)$. There the change stops, because layer 2 still has three neurons.

</details>

In general, with $m_\ell$ neurons in layer $\ell$ and $m_0 = n$ for the input:

| Layer | Receives | Weights | Biases | Output |
|---|---|:---:|:---:|:---:|
| 1 | $n$ numbers from the input | $(m_1, n)$ | $(m_1,)$ | $(N, m_1)$ |
| 2 | $m_1$ numbers from layer 1 | $(m_2, m_1)$ | $(m_2,)$ | $(N, m_2)$ |
| $\ell$ | $m_{\ell-1}$ numbers from layer $\ell - 1$ | $(m_\ell, m_{\ell-1})$ | $(m_\ell,)$ | $(N, m_\ell)$ |

To add a layer at the end, you choose one new number, its neuron count. The layer before it fixes the rest.

The table also counts the parameters. Layer $\ell$ has $m_\ell \cdot m_{\ell-1}$ weights and $m_\ell$ biases, so the whole stack has

$$\sum_{\ell = 1}^{L} m_\ell \, (m_{\ell - 1} + 1)$$

For our network, this is $3 \cdot 5 + 3 \cdot 4 = 27$, and for the single layer that replaces it, $3 \cdot 5 = 15$.

## 7. What the forward pass means

"Forward" is the direction in which the data move, from the input to the output. Nothing is learned on the way: the weights stand still.

In a trained network, the forward pass produces the predictions. During training, it is the first part of every step. The **backward pass** of posts 12 to 21 then goes through the same layers in the opposite direction and works out how the error depends on each weight and bias. After that, the weights are changed.

> **Watch out.** When you train, keep the arrays between the layers, and not only the final output. The backward pass needs what each layer *received*. If the forward pass throws that away, it has to run again. From [post 16](nn-016) on, our layer class stores it as `self.inputs`.

Our forward pass involves no chance: a second pass over the same arrays returned the same numbers.

## 8. Make it run: two layers in NumPy

The first of our four short scripts, [`two_layer_forward.py`](codebox), is five arrays and two lines of arithmetic:

```python
# A batch of 3 samples, 4 features each.
inputs = np.array([[ 1.0,  2.0,  3.0,  2.5],
                   [ 2.0,  5.0, -1.0,  2.0],
                   [-1.5,  2.7,  3.3, -0.8]])

# Layer 1: 3 neurons, 4 weights each.
weights1 = np.array([[ 0.2,   0.8,  -0.5,   1.0 ],
                     [ 0.5,  -0.91,  0.26, -0.5 ],
                     [-0.26, -0.27,  0.17,  0.87]])
biases1  = np.array([2.0, 3.0, 0.5])

# Layer 2: 3 neurons, 3 weights each.
weights2 = np.array([[ 0.1,  -0.14,  0.5 ],
                     [-0.5,   0.12, -0.33],
                     [-0.44,  0.73, -0.13]])
biases2  = np.array([-1.0, 2.0, -0.5])

# Forward pass.
layer1_outputs = np.dot(inputs,         weights1.T) + biases1
layer2_outputs = np.dot(layer1_outputs, weights2.T) + biases2
```

It prints both outputs:

```text
Layer 1 outputs: (3, 3)
[[ 4.8    1.21   2.385]
 [ 8.9   -1.81   0.2  ]
 [ 1.41   1.051  0.026]]

Layer 2 outputs: (3, 3)
[[ 0.5031  -1.04185 -2.03875]
 [ 0.2434  -2.7332  -5.7633 ]
 [-0.99314  1.41254 -0.35655]]
```

Posts 01 and 02 computed the first block for the same batch. The figure in Section 5 works out the first entry of the second block, 0.5031, by hand.

### What NumPy catches, and what it lets through

[`shape_bugs.py`](codebox) makes four mistakes on purpose, and tries one of them on three batch sizes. The correct output for sample 1 is $[0.5031, -1.04185, -2.03875]$.

| Mistake | What NumPy does |
|---|---|
| `weights2` sized for the 4 features, $(3, 4)$ | raises a `ValueError` |
| no `.T` on `weights1`, $(3, 4)$ | raises a `ValueError` |
| no `.T` on `weights2`, $(3, 3)$ | runs, and sample 1 becomes $[-2.1744, 3.21425, 1.19065]$ |
| `biases2` as a column, $(3, 1)$, with 3 samples | runs, and sample 1 becomes $[0.5031, -4.04185, -2.53875]$ |
| the same column, with 2 samples | raises a `ValueError` |
| the same column, with 1 sample | runs, and returns shape $(3, 3)$ instead of $(1, 3)$ |

The third row is the silent failure of post 02, and a stack has more places for it: between two layers of the same width, the weight matrix is square.

The column of biases is new. It lines up with the *rows* of the output, so each sample gets one bias on all its neurons. Sample 1 gets $-1.0$ three times, and only its first number is right. Biases of shape $(m,)$ line up with the $m$ columns. [Post 05](nn-005) explains the rule behind this.

> **Tip.** Our batch of three is a poor test, because 3 is also the number of neurons. Use at least two samples, and a batch size that differs from every layer width.

<details>
<summary>Show the script's output</summary>

```text
correct layer-2 output, sample 1: [ 0.5031  -1.04185 -2.03875]
1. W2 of shape (3, 4) raises ValueError: shapes (3,3) and (4,3) not aligned: 3 (dim 1) != 4 (dim 0)
2. no .T on the square W2 runs; sample 1: [-2.1744   3.21425  1.19065]
3. no .T on the (3, 4) W1 raises ValueError: shapes (3,4) and (3,4) not aligned: 4 (dim 1) != 3 (dim 0)
4. column bias on 3 samples runs; sample 1: [ 0.5031  -4.04185 -2.53875]
   column bias on 2 samples raises ValueError: operands could not be broadcast together with shapes (2,3) (3,1)
   column bias on 1 sample runs; output shape: (3, 3)
5. second forward pass identical to the first: True
```

</details>

### 8.1. One layer that does the work of two

Section 4 promised one layer with the same outputs. [`linear_collapse.py`](codebox) builds it from our five arrays:

```python
# The single equivalent layer: W_star = W1^T . W2^T and b_star = b1 . W2^T + b2.
weights_star = np.dot(weights1.T, weights2.T)           # (4, 3)
biases_star  = np.dot(biases1, weights2.T) + biases2    # (3,)
collapsed    = np.dot(inputs, weights_star) + biases_star
```

![Two rows that end in the same output Z2 of shape (3, 3) for the post's batch, with weights stored one row per neuron. The upper row, two layers with 27 parameters: W1 of shape (3, 4) beside b1, 15 parameters, then an arrow carrying Z1 of shape (3, 3) to W2 of shape (3, 3) beside b2, 12 parameters, then Z2, whose first row is 0.5031, minus 1.04185, minus 2.03875. The lower row, one layer with 15 parameters: W star transposed, which is W2 times W1, of shape (3, 4), first row minus 0.18, 0.0724, minus 0.0014, 0.605, beside b star, which is b1 times W2 transposed plus b2, minus 0.97, 1.195, 0.745, then one arrow labelled no hidden layer straight to a Z2, joined to the upper Z2 by an equals sign and the note: same values, up to rounding.](diagrams/03-linear-collapse.svg)

*Above, two layers. Below, the one that replaces them. All weights are stored one row per neuron, so the single layer appears as $\mathbf{W}_\ast^\top$, the transpose of the `W_star` that the script prints. Each bias stands beside its neuron's row, but its shape is still $(3,)$.*

All nine outputs agree. The largest difference was $8.9 \times 10^{-16}$ in our run. That is rounding, because the two routes do the arithmetic in a different order, and your machine may give another tiny number.

You can also read the straight lines in $\mathbf{W}_\ast^\top$. The last entry of its first row is 0.605. Raise the fourth input by 1, and the first output rises by 0.605, for every sample and from every starting point.

<details>
<summary>Show the script's output</summary>

```text
W_star, shape (4, 3)
[[-0.18    0.0458  0.3108]
 [ 0.0724 -0.4201 -0.9812]
 [-0.0014  0.2251  0.3877]
 [ 0.605  -0.8471 -0.9181]]
b_star, shape (3,)
[-0.97   1.195  0.745]
One layer, X . W_star + b_star:
[[ 0.5031  -1.04185 -2.03875]
 [ 0.2434  -2.7332  -5.7633 ]
 [-0.99314  1.41254 -0.35655]]
largest absolute difference from the two-layer output: 8.9e-16
W_star is the transpose of W2 . W1: True
parameters in the two layers: 27
parameters in the equivalent layer: 15
W2 = identity gives Z1 + b2:
[[ 3.8    3.21   1.885]
 [ 7.9    0.19  -0.3  ]
 [ 0.41   3.051 -0.474]]
equal to layer1_outputs + biases2: True
```

</details>

The script ends with an extreme case. It replaces $\mathbf{W}_2$ by the **identity matrix**, a square matrix with ones on its diagonal and zeros elsewhere. Each editor now copies one report and adds a fixed remark, the bias. For sample 1, $[4.8, 1.21, 2.385]$ becomes $[3.8, 3.21, 1.885]$, which is $\mathbf{Z}_1 + \mathbf{b}_2$.

> **Find the mistake.** A colleague merges two layers with a shortcut: "The weights are multiplied and the biases are added, so `biases_star = biases1 + biases2`." The colleague tests it on the network with the identity matrix, and every output is right. "Proved," says the colleague. What is wrong with that?

<details>
<summary>Show the mistake</summary>

**The test case hides the error.** The first bias enters before layer 2, so it goes through the weights of layer 2 like everything else: $\mathbf{b}_\ast = \mathbf{b}_1 \mathbf{W}_2^\top + \mathbf{b}_2$. An identity matrix leaves $\mathbf{b}_1$ as it is, and there the shortcut works. With our real $\mathbf{W}_2$, it gives $[1.0, 5.0, 0.0]$ instead of $[-0.97, 1.195, 0.745]$. The shape is right, so NumPy says nothing.

</details>

### 8.2. Extending to more layers

A deeper stack needs no new idea. [`deeper_stack.py`](codebox) sends 4 inputs through layers of 6, 5, 3, 4 and 2 neurons, with random weights. It first writes out all five calls, and then does the same in a loop:

```python
z = X
for w, b in zip(weights, biases):
    z = np.dot(z, w.T) + b
```

Each round overwrites `z` with the output of the next layer. The script prints:

```text
X (3, 4)
layer 1: W (6, 4), b (6,) -> Z (3, 6)
layer 2: W (5, 6), b (5,) -> Z (3, 5)
layer 3: W (3, 5), b (3,) -> Z (3, 3)
layer 4: W (4, 3), b (4,) -> Z (3, 4)
layer 5: W (2, 4), b (2,) -> Z (3, 2)
the loop reproduces z5: True
W_star (4, 2) b_star (2,)
one layer reproduces z5: True
parameters in the five layers: 109
parameters in the equivalent layer: 10
```

Look at the last two lines. Five layers with 109 parameters give the outputs of one layer with 10. If this newspaper had five rooms, the owner could close four of them. What saves the jobs is an editor who does more than mix.

## Case file: the night the heater failed

The aquarium below is invented, and so are its numbers. The rules that you need come from this post.

A public aquarium watches its reef tank with a small network. It reads five values: temperature, salinity, acidity, oxygen and water level. They go through a dense layer of 3 neurons, and then through one of 1 neuron, whose output is the alarm score. There is no activation anywhere. When the score is above 0, the phone of the night keeper rings.

The corals like 25 degrees. One night the heater failed, the water fell to 21, and the phone stayed silent. So the team trained the network again, with cold nights in the data. "Solved," says the report. "At 21 degrees the score is now 2, and at 29 degrees it is 4. All other readings were the same." You are asked to approve the new version.

> **Case question 1.** The report says nothing about 25 degrees. With the other readings unchanged, what is the score there?
>
> - **A.** 3
> - **B.** Below 0, because 25 degrees is normal and the network was trained on it
> - **C.** Nobody can tell without the weights of the hidden layer

<details>
<summary>Check your answer</summary>

**A.** Without an activation, the two layers are one linear layer. 25 is halfway between 21 and 29, so the score is halfway between 2 and 4. The phone would ring on a normal night. B is what the team hoped for, but no training can give a linear network a low score between two high ones. C is right that the weights are unknown, but these two scores are enough.

</details>

> **Case question 2.** Three repairs are on the table. The activation in B and C replaces every negative number by 0. Which repair makes it *possible* for the phone to ring at 21 and at 29 degrees, and to stay silent at 25?
>
> - **A.** Three more dense layers between the two, because the network has too few parameters
> - **B.** The activation after the last layer, applied to the score
> - **C.** The activation after the first layer, applied to its three outputs

<details>
<summary>Check your answer</summary>

**C.** Let one hidden neuron compute the temperature minus 27, another 23 minus the temperature, and leave the third unused. Negative results become 0. The output neuron adds the two and subtracts 1. That gives 1 at 21 degrees, $-1$ at 25, and 1 at 29. A only makes a longer stack that collapses. With B, the layers still collapse before the activation comes. A merged score above 0 at 21 and at 29 is above 0 at 25 as well.

</details>

<details>
<summary>Close the case</summary>

You do not approve the new version. The activation goes between the layers, and the network is trained again, because possible is not yet done. The next report has to show three rows that differ only in temperature: 21, 25 and 29 degrees. Until then, two plain limits on the thermometer guard the corals.

</details>

## Common pitfalls

A last look at the traps, each of which you have now met:

1. Expecting new abilities from more layers when no activation stands between them.
2. Sizing a weight matrix from the original input instead of from the layer before it.
3. Forgetting `.T` on a later layer, where a square matrix hides the mistake.
4. Storing biases as a column, which fits the samples instead of the neurons.
5. Testing with a batch size equal to a layer width, or with an identity matrix.
6. Throwing away the arrays between the layers, which the backward pass will need.

## Further reading

- Cybenko, G., *["Approximation by Superpositions of a Sigmoidal Function"](https://doi.org/10.1007/BF02551274)* (Mathematics of Control, Signals and Systems, 1989).
- Goodfellow, I., Bengio, Y., and Courville, A., *[Deep Learning](https://www.deeplearningbook.org/contents/mlp.html)*, chapter 6, "Deep Feedforward Networks" (MIT Press, 2016).
- Hornik, K., *["Approximation Capabilities of Multilayer Feedforward Networks"](https://doi.org/10.1016/0893-6080%2891%2990009-T)* (Neural Networks, 1991).
- Ivakhnenko, A. G., *["Polynomial Theory of Complex Systems"](https://doi.org/10.1109/TSMC.1971.4308320)* (IEEE Transactions on Systems, Man, and Cybernetics, 1971).
- Kinsley, H. and Kukieła, D., *[Neural Networks from Scratch in Python](https://nnfs.io/)*, chapter 3 (2020).
- Nielsen, M., *[Neural Networks and Deep Learning](https://neuralnetworksanddeeplearning.com/chap1.html)*, chapter 1 (online, 2015).
- Rumelhart, D., Hinton, G., and Williams, R., *["Learning Representations by Back-Propagating Errors"](https://doi.org/10.1038/323533a0)* (Nature, 1986).
- Schmidhuber, J., *["Deep Learning in Neural Networks: An Overview"](https://arxiv.org/abs/1404.7828)* (Neural Networks, 2015). The history, from the first layered networks on.

## What to read next

- **[Post 04 - The Dense layer class and spiral data](nn-004):** puts the call of this post into a `Layer_Dense` class that keeps a layer's weights, biases and output together, and introduces the spiral dataset that we train on until [post 31](nn-031).
- **[Post 06 - Activation functions: ReLU and Softmax](nn-006):** adds what has to stand between two layers so that the second one is worth its salary.
