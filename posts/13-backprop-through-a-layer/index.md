# 13 - Backpropagation through a layer of neurons

> **TL;DR.** Three neurons read the same inputs, their outputs are added, and the sum is wrong: which neuron is to blame, and which of its weights? In this post we take the recipe for one neuron to a whole layer of fifteen parameters, check every gradient, and train the layer. The loss goes to zero, but not in the way you might expect, and one line of the code can be wrong without any error.

![Four inputs 1, 2, 3 and 4 feed three ReLU neurons with pre-activations 3.1, 7.2 and 11.3, all three gates open; the activations are added to a layer sum of 21.6, which is squared to a loss of 466.56. The derivative of the loss, 2 times 21.6 = 43.2, flows back to all three neurons, and a table of weight gradients reads 43.2, 86.4, 129.6 and 172.8 in every row, beside three bias gradients of 43.2.](diagrams/01-layer-backprop.svg)

*Our layer, there and back. A **gate** is the slope of a neuron's ReLU: 1 if the neuron is on, and 0 if it is off. The table holds one gradient for each weight. [Section 3](#3-the-chain-rule-for-one-weight) derives it.*

<details>
<summary>In a hurry? The whole post in one minute</summary>

Reading the full post? Leave this closed, because it gives away the answers.

- **The recipe for one neuron runs once per neuron.** Each gradient is a product of what arrives from the loss, the gate of the neuron, and the input of the weight.
- **The three factors are shared differently.** All fifteen parameters share $2\hat{y}$, the five of one neuron share a gate, and only the input differs within a neuron. For a bias it is 1.
- **Neurons are coupled through the sum.** Switch one off, and the gradients of the other two fall from 43.2 to 28.8 per unit of input.
- **Two of the three neurons switch off in training.** The third one brings the loss from 466.56 to about $6 \times 10^{-10}$.
- **The weight gradients are an outer product,** `dL_dZ.reshape(-1, 1) * inputs`. If you reshape the inputs instead, a square layer gives wrong numbers without an error.

**Have ten minutes?** Read [Section 3](#3-the-chain-rule-for-one-weight) for the formula, and [Section 8.2](#82-where-the-matrix-product-is-hiding) for the one line of NumPy.

</details>

> **Before you start.**
>
> **Prerequisites:** [Post 12 - Backpropagation through a single neuron](nn-012).
>
> **Safe to skip?** Yes, if you can write down $\partial L / \partial w_{kj}$ for a layer of ReLU neurons whose outputs are summed and squared, say which factors are shared by which parameters, and explain why the twelve weight gradients form an outer product.
>
> **After reading, you will be able to:**
>
> - Apply the chain rule across all fifteen parameters of a three-neuron layer with one shared upstream gradient.
> - Write the per-neuron backward pass as a Python loop and identify where it becomes a matrix multiplication.
> - Predict the gradient of any weight or bias from the input vector, the upstream gradient, and the neuron's ReLU gate.

---

## 1. The question: does the recipe change when neurons share inputs?

Three clerks run a village shop. Every evening, all three read the same four numbers: how much bread, milk, cheese and fruit was sold. Each clerk multiplies them by private numbers, adds a fixed amount, and writes down how many crates to order. Whoever ends up below zero writes 0. The three orders are added, and in the morning one van brings the sum.

"Ten crates too many," says the driver. The complaint is about the sum, so all three clerks hear the same words. What does each do with them? Suppose one clerk was well below zero. That clerk can shrug, because a slightly different number would still have given 0. The other two can work out how much each private number mattered: as much as the sales that it multiplied.

A **layer** works like this: several neurons read the same inputs, each with weights and a bias of its own. For one neuron, [post 12](nn-012) multiplied what arrives from the loss by the input of each weight. **Does this recipe change when several neurons share the inputs, and one loss gathers all their outputs?**

## 2. The architecture

Our layer has three neurons and four inputs. That makes 12 weights and 3 biases, 15 parameters in all. The inputs are 1, 2, 3 and 4.

We count neurons with $k$ and inputs with $j$. Neuron $k$ computes its pre-activation $z_k$ and its output $a_k$:

$$z_k = \sum_{j=1}^{4} w_{kj} x_j + b_k, \qquad a_k = \text{ReLU}(z_k) = \max(0, z_k)$$

The outputs are added to the **layer sum** $\hat{y}$. The loss is a squared error, with the target $y = 0$ that post 12 used as well:

$$\hat{y} = a_1 + a_2 + a_3, \qquad L = (\hat{y} - y)^2 = \hat{y}^2$$

The weight $w_{kj}$ connects input $j$ to neuron $k$: **neuron first, input second.** The code counts from 0, so $w_{kj}$ is `weights[k-1][j-1]`. It calls $\hat{y}$ `Y`, and names a gradient after its fraction: `dL_dY` is $\partial L / \partial \hat{y}$.

> **Watch out.** The weights here have one *row* per neuron, shape `(3, 4)`, as in posts 01 to 03. The class `Layer_Dense` of [post 04](nn-004) has one *column* per neuron. A gradient must have the layout of the weights that it updates. [Post 14](nn-014) translates between the two.

## 3. The chain rule for one weight

We begin with $w_{11}$, the first weight of the first neuron. Change it, and $z_1$ changes, then $a_1$, then $\hat{y}$, then $L$. The other two neurons do not contain this weight. So there is one path to the loss, and we multiply the local derivatives along it ([post 11](nn-011)):

$$\frac{\partial L}{\partial w_{11}} = \underbrace{\frac{\partial L}{\partial \hat{y}}}_{2\hat{y}} \cdot \underbrace{\frac{\partial \hat{y}}{\partial a_1}}_{1} \cdot \underbrace{\frac{\partial a_1}{\partial z_1}}_{\mathbb{1}[z_1 > 0]} \cdot \underbrace{\frac{\partial z_1}{\partial w_{11}}}_{x_1}$$

- **The loss** gives $2\hat{y}$, the slope of $\hat{y}^2$.
- **The layer sum** gives 1. This factor is new. The sum changes by as much as $a_1$ does.
- **The ReLU** gives $\mathbb{1}[z_1 > 0]$, which is 1 if $z_1$ is positive and 0 otherwise. This is the **gate**: it lets the gradient through or stops it.
- **The weighted sum** gives $x_1$, because $w_{11}$ is multiplied by it. Post 12 took this step in two, a sum and a product.

### 3.1. Generalising to every weight in the layer

Nothing in this argument needed the indices to be 1. For neuron $k$ and input $j$:

$$\frac{\partial L}{\partial w_{kj}} = 2\hat{y} \cdot 1 \cdot \mathbb{1}[z_k > 0] \cdot x_j$$

Look at the indices, and you see who shares what:

- **$2\hat{y}$ has no index.** It is one number for the whole layer, the driver's complaint. We call it the **upstream gradient**, because it arrives from the side of the loss. Post 12 stood at the weights instead, and used the word for $\partial L / \partial z$.
- **The gate has only $k$.** The four weights and the bias of a neuron share it.
- **The input has only $j$.** It is the one factor that differs between the weights of the same neuron.

So three questions give you any gradient of this layer. What is $2\hat{y}$? Is the $z_k$ of this neuron positive? Which input does this weight multiply?

Everything before $x_j$ belongs to neuron $k$ as a whole. It is the derivative of the loss with respect to the pre-activation:

$$\frac{\partial L}{\partial z_k} = 2\hat{y} \cdot 1 \cdot \mathbb{1}[z_k > 0], \qquad \frac{\partial L}{\partial w_{kj}} = \frac{\partial L}{\partial z_k} \cdot x_j$$

The bias is added without a multiplier, so its last factor is 1, and its gradient is $\partial L / \partial z_k$ itself.

> **Predict first.** Another layer has the same shape. Its third input is 0 and the other three are not. The gate of neuron 2 is closed, and the other two are open. How many of the fifteen gradients are zero?
>
> - **A.** 5
> - **B.** 7
> - **C.** 8

<details>
<summary>Check your prediction</summary>

**B.** The closed gate gives five zeros: the four weights of neuron 2 and its bias. The input of 0 gives three, one weight in each neuron. But $w_{23}$ is in both groups, so the total is $5 + 3 - 1 = 7$. Answer C counts it twice. The other eight are not zero, because the open neurons make $\hat{y}$ positive.

</details>

## 4. The forward pass, with numbers

Here are the weights and biases:

```python
inputs = [1.0, 2.0, 3.0, 4.0]

weights = [[0.1, 0.2, 0.3, 0.4],     # neuron 1
           [0.5, 0.6, 0.7, 0.8],     # neuron 2
           [0.9, 1.0, 1.1, 1.2]]     # neuron 3

biases = [0.1, 0.2, 0.3]
```

For the first neuron, by hand:

$$z_1 = (0.1)(1) + (0.2)(2) + (0.3)(3) + (0.4)(4) + 0.1 = 3.1$$

In the same way, $z_2 = 7.2$ and $z_3 = 11.3$. All three are positive, so ReLU changes nothing. The layer sum is $3.1 + 7.2 + 11.3 = 21.6$, and the loss is $21.6^2 = 466.56$. All gates are open, but that will not last.

## 5. The backward pass

The upstream gradient is $2 \cdot 21.6 = 43.2$. All gates are 1, so each weight gradient is 43.2 times its input, and each bias gradient is 43.2.

Two things stand out in the table at the top.

**All three rows are equal,** although the neurons have different weights and outputs. The rest of the chain is the same for all three, as long as their gates agree.

**The gradient grows with the input.** The weights at the input 4 get four times as much as those at the input 1.

> **Tip.** Look at the scales of your inputs before you train. If they are very different, so are the gradients, and the weights learn at very different rates. LeCun et al. (1998) recommend bringing the inputs to a common scale.

### 5.1. The backward pass as a loop

As code, the formula is one loop inside another:

```python
def backward(Z, Y, inputs):
    """The single-neuron recipe of post 12, run once per neuron with a shared upstream value."""
    dL_dY = 2 * Y                                # computed once, at the loss
    dL_dZ = []
    dL_dW = []
    dL_db = []
    for k in range(len(Z)):                      # one neuron at a time
        gate = 1.0 if Z[k] > 0 else 0.0          # this neuron's own ReLU gate
        dL_dZ_k = dL_dY * 1.0 * gate             # loss factor, sum factor, gate
        dL_dZ.append(dL_dZ_k)
        dL_dW.append([dL_dZ_k * x for x in inputs])   # one gradient per weight: times its input
        dL_db.append(dL_dZ_k)                    # the bias multiplies a constant 1
    return dL_dZ, dL_dW, dL_db
```

Each line stands where its factor is shared: `dL_dY` outside the loop, `gate` inside it, and the inputs in an inner loop. The function needs `Z` and `Y`, so a forward pass on the same data has to come first.

> **Watch out.** The gate belongs to the neuron, not to the layer. Take one gate for all, say from the layer sum, and a neuron that is off gets the gradients of one that is on. While all gates are open, nobody notices.

### 5.2. Checking all fifteen against a central difference

The loop could repeat a mistake of the derivation. So [`layer_backward.py`](codebox) also measures each gradient with the central difference of [post 10](nn-010), one parameter at a time, with $h = 10^{-5}$. The largest gap is $6.4 \times 10^{-9}$, on gradients between 43.2 and 172.8. That is rounding error.

### 5.3. A neuron whose gate is closed

Now we close a gate. We flip the signs of the four weights of neuron 2, and change nothing else. Its pre-activation becomes $-0.5 - 1.2 - 2.1 - 3.2 + 0.2 = -6.8$.

![Two tables of the layer's gradients, one above the other. With all three gates open, every neuron has a gradient of 43.2 at its pre-activation and weight gradients 43.2, 86.4, 129.6 and 172.8. With neuron 2 switched off, its pre-activation is minus 6.8, its gate 0 and its five gradients 0, while neurons 1 and 3 get 28.8, 57.6, 86.4 and 115.2, because the layer sum fell from 21.6 to 14.4.](diagrams/02-closed-gate.svg)

*Compare row 2 first, and then the two rows that we did not touch.*

**The five gradients of neuron 2 are zero.** A small change to one of its weights leaves its output at 0, so for this sample there is nothing to learn from it.

**The gradients of the other two fell as well,** from 43.2 to 28.8 per unit of input. Nothing about them has changed. But the layer sum is now $3.1 + 0 + 11.3 = 14.4$, and the shared factor $2 \cdot 14.4 = 28.8$. The neurons meet in the sum. A central difference agrees again, to within $2.1 \times 10^{-9}$.

> **Find the mistake.** The layer should learn to give 6 for our input. "The neurons share no weights," says a colleague. "So I train each of them alone, with a squared error and the target 6. Then I put them together, and the layer gives 6." What is wrong with that?

<details>
<summary>Show the mistake</summary>

**The complaint is about the sum.** In the layer, the first factor is $2(\hat{y} - 6)$, and $\hat{y}$ contains the outputs of all three neurons. Trained alone, each neuron hears a complaint of its own and learns to give 6 by itself. Together, they give 18.

</details>

## 6. One gradient-descent step

The update rule of [post 09](nn-009) subtracts the learning rate $\alpha$ times its gradient from every parameter. We take $\alpha = 0.001$ and move all fifteen at once.

> **Predict first.** Before the step, the pre-activations are 3.1, 7.2 and 11.3, and all gates are open. Which of them falls the most?
>
> - **A.** The third, because it adds the most to a sum that is too large
> - **B.** The first, because its weights are the smallest and change the most in proportion
> - **C.** None, because all three fall by the same amount

<details>
<summary>Check your prediction</summary>

**C.** All three rows of the gradient table are equal, so the three neurons get the same update. They also read the same inputs, so it has the same effect. Answer A mixes up a value and a slope: neuron 3 adds the most to the sum, but one more unit counts the same from each.

</details>

How far do they fall? Put the updated weights and bias into the weighted sum of an open neuron:

$$z_k^{\text{new}} = \sum_j (w_{kj} - \alpha \cdot 2\hat{y} \cdot x_j)\, x_j + (b_k - \alpha \cdot 2\hat{y}) = z_k - 2\alpha\hat{y}\,\Bigl(\sum_j x_j^2 + 1\Bigr)$$

The bracket is $1 + 4 + 9 + 16 + 1 = 31$, so each one falls by $2 \cdot 0.001 \cdot 21.6 \cdot 31 = 1.3392$. With $m$ open gates, and as long as none closes during the step, the layer sum falls by $m$ such amounts:

$$\hat{y}^{\text{new}} = \hat{y}\,(1 - 2\alpha \cdot 31\,m) = \hat{y}\,(1 - 0.062\,m)$$

With $m = 3$ the factor is 0.814. So $\hat{y}$ goes from 21.6 to 17.5824, and the loss from 466.56 to 309.1408. That is $0.814^2 = 0.6626$ of the old loss.

> **Watch out.** At $\alpha = 0.01$, each pre-activation falls by 13.392, and even the largest ends at $-2.092$. All gates are closed, so all gradients are 0. The loss is 0 as well, but only because the target is 0. On this input, the layer now gives 0 whatever the target is, and no later step changes that.

## 7. What this post adds beyond post 12

The recipe is the same, and most quantities gain a dimension. The loss derivative is still one number, now shared.

Still missing are a batch of samples ([post 14](nn-014)), the gradient with respect to the inputs, which reach the loss along three paths instead of one ([post 15](nn-015)), and a class that remembers what the backward pass needs ([post 16](nn-016)).

## 8. Make it run: the loop, 200 times

Besides `layer_backward.py`, there is [`training_loop.py`](codebox) for this section, and [`what_can_go_wrong.py`](codebox) for the mistakes. Nothing in them is random.

### 8.1. The training loop

Now we repeat the step 200 times, with $\alpha = 0.001$. The script holds the layer in NumPy arrays, so `weights @ inputs + biases` gives all three pre-activations at once. After the forward pass comes:

```python
    # Backward: one upstream value, shared by all three neurons.
    dL_dY = 2 * Y                               # scalar
    dY_dA = np.ones_like(A)                     # all 1s
    dA_dZ = relu_deriv(Z)                       # one gate per neuron
    dL_dZ = dL_dY * dY_dA * dA_dZ               # shape (3,)

    # One gradient per weight: every dL_dZ entry times every input.
    dL_dW = dL_dZ.reshape(-1, 1) * inputs       # shape (3, 4)
    dL_db = dL_dZ                               # shape (3,)
```

Then all fifteen parameters move at once.

> **Watch out.** If you update neuron 1 and then run the layer again for neuron 2, the sum has already changed. Compute all fifteen gradients first, from one forward pass.

After three steps, the pre-activation of neuron 1 has fallen to $-0.2167$, and its gate is closed. The other two go on.

> **Predict first.** With three open gates, each step multiplied the layer sum by 0.814. By what does a step multiply it now, while both remaining gates stay open?
>
> - **A.** 0.876
> - **B.** 0.814, because neither the learning rate nor the inputs have changed
> - **C.** 0.543, two thirds of 0.814, because two of three neurons are left

<details>
<summary>Check your prediction</summary>

**A.** Now $m = 2$, and $1 - 0.062 \cdot 2 = 0.876$. Fewer neurons push the sum down, so it falls more slowly. What loses a third is the part that each step *removes*, and not the factor itself, as in answer C.

</details>

At iteration 12, the gate of neuron 2 closes as well, at $-0.2477$:

![A line chart of the three pre-activations over the first 24 iterations. They start at 3.1, 7.2 and 11.3 and fall by equal amounts, staying 4.1 apart; the first crosses zero at iteration 3 and stays at minus 0.2167, the second crosses at iteration 12 and stays at minus 0.2477, and the third, the only open gate, keeps falling towards zero.](diagrams/04-gates-closing.svg)

*Open neurons fall side by side, so the lowest one reaches zero first. A closed one stays where it is.*

From then on, only neuron 3 learns. It is the whole layer sum now, and each step multiplies it by 0.938, so it stays positive and its gate stays open. The loss shrinks from 466.56 to $5.96 \times 10^{-10}$ at iteration 199.

<details>
<summary>Show the script's output</summary>

The script prints a line every 40 iterations, and whenever a gate changes. Three lines are left out here.

```text
iter   0  loss = 466.560000  Y = 21.600000  gates = [1, 1, 1]
iter   3  loss = 140.818219  Y = 11.866685  gates = [0, 1, 1]
iter  12  loss = 14.840513  Y = 3.852339  gates = [0, 0, 1]
iter  40  loss = 0.411915  Y = 0.641806  gates = [0, 0, 1]
...
iter 199  loss = 0.000000  Y = 0.000024  gates = [0, 0, 1]

loss at iteration 199, in full: 5.961e-10
final Z      : [-0.216657 -0.247661  0.000023]
```

</details>

The loss alone does not tell you that two of three neurons gave up. A closed gate passes no gradient to the weights that could open it again, so on this single input they are **dead** in the sense of [post 06](nn-006).

This ending belongs to our example, with one input and a target of 0. With many samples, a neuron that is off for one of them usually still gets a gradient from others.

### 8.2. Where the matrix product is hiding

One line replaces the multiplications in both loops of [Section 5.1](#51-the-backward-pass-as-a-loop):

```python
dL_dW = dL_dZ.reshape(-1, 1) * inputs       # shape (3, 4)
```

`dL_dZ` has shape `(3,)`, and the reshape stands it up as a column of shape `(3, 1)`. The inputs, of shape `(4,)`, act as a row. By the broadcasting rules of [post 05](nn-005), every entry of one meets every entry of the other:

![A column of three upstream gradients, each 43.2, sits left of a 3 by 4 matrix and the row of inputs 1, 2, 3 and 4 sits above it, so each cell is one entry of the column times one input. Every row reads 43.2, 86.4, 129.6 and 172.8, and the cell 172.8 is outlined with the 43.2 and the 4 that produce it.](diagrams/03-outer-product.svg)

*Row $k$ of the column meets column $j$ of the row, and their product is the gradient of $w_{kj}$.*

Such a table of all products of two vectors is their **outer product**, in NumPy `np.outer(dL_dZ, inputs)`. It is also a matrix product: by the shape rule of [post 02](nn-002), a column times a row gives $(3, 1) \cdot (1, 4) \rightarrow (3, 4)$. This is where the loop becomes a matrix multiplication. `layer_backward.py` calculates all three forms, and each equals the result of the loop exactly.

> **Watch out.** Without the reshape, `(3,)` meets `(4,)`, and NumPy stops. If you reshape `inputs` instead, you get the transpose, of shape `(4, 3)`, and NumPy stops at the update. But if a layer has as many inputs as neurons, the transpose has the right shape, and nothing stops you.

## Case file: the feed for the aviary

The aviary below is invented, and so are its numbers. The rules that you need come from this post.

In a large aviary, three ReLU neurons read the same three numbers each morning, and the sum of their outputs is the plan: how many kilograms of feed to put out. In the evening the keepers note how much was really needed, and the layer takes one step on the squared error. Yesterday the plan was 10 kg, and 8 kg were needed.

On Monday, a volunteer rewrote the line for the weight gradients, and did not touch the one for the biases. This is yesterday's log of the gradients:

| | Input 1 | Input 2 | Input 3 | Bias |
|---|:---:|:---:|:---:|:---:|
| Neuron 1 | 8 | 0 | 8 | 4 |
| Neuron 2 | 4 | 0 | 4 | 0 |
| Neuron 3 | 12 | 0 | 12 | 4 |

You are asked to approve the new version.

> **Case question 1.** What does the log tell you?
>
> - **A.** The weight gradients do not fit the bias gradients, so something is wrong
> - **B.** Input 2 was 0 yesterday, which is no fault, because its three weights then get gradients of 0
> - **C.** Neuron 2 was off yesterday, which is no fault, and the zeros in the table belong to it

<details>
<summary>Check your answer</summary>

**A.** The bias gradient is $\partial L / \partial z_k$. For the open neurons it is $2 \cdot (10 - 8) = 4$, and for neuron 2 it is 0. So neuron 2 was off, and its whole *row* must be 0, but it holds two 4s. Answer B would explain the column of zeros, but not these 4s. Answer C is right about the neuron, and overlooks that the zeros stand in a column.

</details>

The volunteer has an objection: "I tried yesterday's step again, with a learning rate of 0.01. The plan for the same inputs went from 10 kg down to 8.92, towards the 8. And the table has the shape of the weights. So it learns."

> **Case question 2.** Which test do you ask for before you approve a repaired version?
>
> - **A.** That the table has the same shape as the weights, for several days
> - **B.** That the plan moves towards what was needed, for several days
> - **C.** That all nine weight gradients agree with a central difference, on a day with three different inputs, a wrong plan and at least one open gate

<details>
<summary>Check your answer</summary>

**C.** The wrong table can pass the other two. In a square layer, the transpose has the right shape. And a wrong gradient can still point roughly downhill: the right table would have given 8.80, not so different. Test all nine, because the diagonal, 8, 0 and 12, is the same in both tables. And with a perfect plan or all gates closed, both tables hold nothing but zeros.

</details>

<details>
<summary>Close the case</summary>

You do not approve it. The rows and columns are swapped, as if the new line reshaped the inputs instead of `dL_dZ`. Swap them back, and neuron 2 has a row of zeros, and the other two both have 8, 4 and 12. Since Monday, the weights have moved by wrong amounts, so you also ask for the ones saved before that.

</details>

## Common pitfalls

A last look at the traps, each of which you have now met:

1. Using one gate for the whole layer, when each neuron has its own.
2. Treating the neurons as independent, although one sum couples them.
3. Reshaping `inputs` instead of `dL_dZ`, which a square layer accepts without an error.
4. Trusting a loss of zero without a look at the gates.

## Further reading

- Goodfellow, I., Bengio, Y., and Courville, A., *[Deep Learning](https://www.deeplearningbook.org/contents/mlp.html)*, section 6.5 (MIT Press, 2016).
- Kinsley, H. and Kukieła, D., *[Neural Networks from Scratch in Python](https://nnfs.io/)*, chapter 9 (2020).
- LeCun, Y., Bottou, L., Orr, G. B., and Müller, K.-R., *["Efficient BackProp"](https://doi.org/10.1007/3-540-49430-8_2)*, in *Neural Networks: Tricks of the Trade* (Springer, 1998). The advice to bring the inputs to a common scale.
- Rumelhart, D., Hinton, G., and Williams, R., *["Learning Representations by Back-Propagating Errors"](https://doi.org/10.1038/323533a0)* (Nature, 1986).

## What to read next

- **[Post 14 - Matrices in backpropagation](nn-014):** the outer product, extended from one input vector to a whole batch.
- **[Post 16 - Coding backpropagation](nn-016):** the loop of this post as the `backward` method of `Layer_Dense`.
