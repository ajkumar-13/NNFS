# 20 - Assembling full backpropagation

> **TL;DR.** All the parts are there: a dense layer, a ReLU, and the combined softmax and loss, each with a `forward` and a `backward`. In this post we connect them, run one full backward pass with the real loss at its end, and make one update. Eight calls and four subtractions are enough. But several ways to connect them wrongly raise no error, so we also look for numbers that give a mistake away.

![A row of five cards, the data X of shape (4, 2), dense1, activation1, dense2 and loss_activation. Grey forward arrows run left to right, labelled Z1, A1 and Z2, each of shape (4, 3); purple backward arrows run right to left, labelled dL/dZ2, dL/dA1, dL/dZ1 and, dashed, dL/dX, which nothing reads. Under each object is what its backward call stores with its shape: dweights, dbiases and dinputs for the two dense layers, dinputs alone for the ReLU, zero at its 5 closed gates, and dinputs alone for the combined class, computed from y-hat and y and divided by N = 4. The dense layers' gradients feed a card with the four update lines at learning_rate 0.01, and the loss goes from 1.098629 to 1.098210, a change of minus 4.190 times 10 to the minus 4.](diagrams/01-full-backprop-pipeline.svg)

*One training step on a batch of four samples. Follow the grey arrows to the right, the purple ones back to the left, and then down to the update.*

<details>
<summary>In a hurry? The whole post in one minute</summary>

Reading the full post? Leave this closed, because it gives away the answers.

- **Forward runs from left to right.** Each call after the first reads the `output` of the one before.
- **Backward runs from right to left.** Each call is handed the `dinputs` of the one before it.
- **The first backward call is different.** It gets the predictions and the labels, because nothing comes after the loss.
- **One array is enough for the hand-off.** The input of one component is the output of its neighbour, so both mean the same gradient.
- **You can predict the fall of the loss.** For a small step, it is close to the learning rate times the sum of the squared gradients. A mistake in an array with a small share of that sum stays hidden.

**Have ten minutes?** Read [Section 3](#3-the-backward-pass) for the four calls, and [Section 5](#5-the-gradient-descent-update) for the update and its test.

</details>

> **Before you start.**
>
> **Prerequisites:** [Post 16 - Coding backpropagation](nn-016), [Post 19 - Softmax derivatives and the combined backward pass](nn-019).
>
> **Safe to skip?** Yes, if you can write the four `forward` calls, the four `backward` calls and the four subtractions from memory, and name the array that each backward call is handed.
>
> **After reading, you will be able to:**
>
> - Wire Layer_Dense, Activation_ReLU and the combined softmax-loss class into a complete forward and backward pass.
> - Trace how one component's dinputs becomes the previous component's dvalues.
> - Apply a single gradient-descent update to all four parameter arrays.

---

## 1. The question: what carries the gradient from one `backward` to the next?

In a paper mill, four stations stand in a row. The vat mixes the pulp, the sieve holds back the lumps, the press rolls it flat, and an inspector compares the sheet with the order.

Today's sheet is wrong. The inspector writes a note to the press. The press operator works out which screws to turn, and writes a *new* note, to the sieve: this is what should have come in. The sieve has nothing to adjust. It crosses out whatever concerns the lumps, because they never got through, and passes the rest on. At the vat, somebody reads it and reaches for the taps.

Nobody here understands the whole mill. Each station knows itself, and gets one note from its neighbour.

Our classifier is such a row: `dense1`, a ReLU, `dense2`, and the class of [post 19](nn-019) that joins softmax and loss. [Post 16](nn-016) ran a chain like it with a stand-in at the end. Now the real loss takes that place, and we ask: **in which order do we call the `backward` methods, and what does each hand to the next?**

## 2. The forward pass

The network is that of [post 07](nn-007), with 21 parameters. The batch has four samples, small enough to print:

```python
X = np.array([[ 1.0,  2.0],
              [-1.5,  0.5],
              [ 0.5, -2.0],
              [ 2.0,  1.0]])                    # (4, 2): four samples, two inputs
y = np.array([0, 1, 2, 1])                      # one integer label per sample

dense1 = Layer_Dense(2, 3)
activation1 = Activation_ReLU()
dense2 = Layer_Dense(3, 3)
loss_activation = Activation_Softmax_Loss_CategoricalCrossentropy()

# Forward pass, left to right: each call reads the output of the call before it.
dense1.forward(X)                                   # X  -> Z1
activation1.forward(dense1.output)                  # Z1 -> A1
dense2.forward(activation1.output)                  # A1 -> Z2
loss = loss_activation.forward(dense2.output, y)    # Z2 -> predictions -> loss
```

The last call also takes the labels, and it is the only one that returns something. The loss is 1.098629. That is close to $\ln 3 = 1.098612$, the loss of a uniform guess, because small weights give small logits ([post 08](nn-008), section 8.1).

> **Good to know.** For predictions without labels, call the softmax inside the class, `loss_activation.activation.forward(dense2.output)`, and read `loss_activation.activation.output`.

## 3. The backward pass

Now the same four objects, in the opposite order:

```python
# Backward pass, right to left: each call reads the dinputs of the call before it.
loss_activation.backward(loss_activation.output, y)   # predictions, labels -> dL/dZ2
dense2.backward(loss_activation.dinputs)              # dL/dZ2 -> dweights, dbiases, dL/dA1
activation1.backward(dense2.dinputs)                  # dL/dA1 -> dL/dZ1
dense1.backward(activation1.dinputs)                  # dL/dZ1 -> dweights, dbiases, dL/dX
```

**The first call is the inspector.** Nobody stands behind the loss, so there is no note to receive. The class makes the first gradient from the predictions and the labels, $(\hat{\mathbf{y}} - \mathbf{y})/N$. This is also the one place where we divide by the $N = 4$ samples ([post 18](nn-018), section 6).

**The other three get their note from the call before.** No `backward` returns anything. It leaves its results on the object, and the next line picks them up there.

> **Watch out.** `loss_activation.backward(dense2.output, y)` looks like the mirror image of the forward call. But `dense2.output` holds the logits, and the method wants the predictions. The shapes agree, no error appears, and all four parameter gradients are wrong. The row sums tell: here they are about $-0.25$ instead of 0.

> **Find the mistake.** "The ReLU has no weights, so there is nothing to learn in it," says a colleague. "I leave its `backward` out and write `dense1.backward(dense2.dinputs)`. The shapes fit, and it runs." What is wrong with that?

<details>
<summary>Show the mistake</summary>

**The sieve has nothing to adjust, but it still has to cross something out.** Without its call, `dense1` is told about outputs that the ReLU had set to zero and that never reached the loss. On our batch, all six entries of `dense1.dweights` come out wrong, some with the wrong sign. The shapes fit because a ReLU never changes a shape. The gradients of `dense2` are right, because they were finished before.

</details>

Two of the arrays are worth a look:

![Left, loss_activation.dinputs as a 4 by 3 grid, rows labelled y = 0, 1, 2, 1 and columns class 0 to 2. The cell of each sample's label is shaded green and holds about minus 1/6: -0.166638, -0.166668, -0.166667 and -0.166699; every other cell holds about 1/12. An arrow, sum down each column, leads to dense2.dbiases: 0.083399, -0.166745, 0.083346. Right, activation1.dinputs, samples by hidden neurons, with five cells shaded red for the closed gates, each 0, and the other seven entries small numbers copied from dense2.dinputs, such as -0.001795 and 0.001314.](diagrams/02-first-gradients.svg)

*Left, the inspector's note, and what `dense2` makes of it for its biases. Right, the note that the ReLU passes on.*

You can check the left side in your head. Every prediction is close to $1/3$. So $(\hat{\mathbf{y}} - \mathbf{y})/4$ is about $-1/6$ at the true class, and $1/12$ elsewhere. Class 1 is the label of two samples, and its column adds up to $2 \cdot 1/12 - 2 \cdot 1/6 = -1/6$. The other two classes have one sample each, which gives $3 \cdot 1/12 - 1/6 = 1/12$.

### The two ends of the chain

At the far end, `dense1.dinputs` is the gradient of the loss with respect to the data. The layer always computes it, and nothing reads it here.

> **Watch out.** At the near end, do not hand the loss itself to `dense2.backward`. The loss is one number, and NumPy multiplies an array by a number without complaint. The method stores a `dweights` of shape `(3, 4)`, where `(3, 3)` would be right. The error comes one call later, in the ReLU, and points at the wrong place.

<details>
<summary>Show the shapes and the first gradients</summary>

```text
gradient                 shape     read by
loss_activation.dinputs  (4, 3)    dense2.backward
dense2.dinputs           (4, 3)    activation1.backward
activation1.dinputs      (4, 3)    dense1.backward
dense1.dinputs           (4, 2)    nothing
dense2.dweights          (3, 3)    the update
dense2.dbiases           (1, 3)    the update
dense1.dweights          (2, 3)    the update
dense1.dbiases           (1, 3)    the update
loss_activation.dinputs
[[-0.166638  0.083295  0.083343]
 [ 0.083333 -0.166668  0.083336]
 [ 0.08334   0.083327 -0.166667]
 [ 0.083365 -0.166699  0.083335]]
dense2.dbiases [[ 0.083399 -0.166745  0.083346]]
closed ReLU gates: 5 of 12; zeros in activation1.dinputs: 5
```

</details>

## 4. Why `dinputs` is the glue

Why is one note enough? By the chain rule ([post 11](nn-011)), a component needs two things for its backward step. One is its own slope, which is written into its method. The other is the gradient of the loss with respect to its *output*, and that arrives as `dvalues`.

Now, the output of one component is the input of the next. So the gradient with respect to the one **is** the gradient with respect to the other. What `dense2` calls `dinputs` and what the ReLU calls `dvalues` are the same array, $\partial L / \partial \mathbf{A}_1$.

> **Predict first.** We exchange the last object for another output and loss, with a `backward` of its own that stores a right `dinputs` of the same shape. What do we have to change in the *code* of the other three `backward` methods?
>
> - **A.** Only that of `dense2`
> - **B.** Nothing
> - **C.** All three

<details>
<summary>Check your prediction</summary>

**B.** The numbers change everywhere, but they arrive through `dvalues`. No method mentions the loss, or knows what stands behind it. If the mill gets a new inspector with other standards, the press still works as before. It only reads other notes.

</details>

To see that the objects add nothing of their own, [`assemble.py`](codebox) repeats the pass without them, one formula per line:

```python
dZ2 = loss_activation.output.copy()
dZ2[range(len(y)), y] -= 1
dZ2 /= len(y)                                         # (predictions - one-hot labels) / N
dW2 = np.dot(activation1.output.T, dZ2)
db2 = np.sum(dZ2, axis=0, keepdims=True)
dA1 = np.dot(dZ2, dense2.weights.T)                   # what dense2 hands back
dZ1 = dA1 * (dense1.output > 0)                       # what the ReLU hands back
dW1 = np.dot(X.T, dZ1)
db1 = np.sum(dZ1, axis=0, keepdims=True)
```

All four parameter gradients agree with those of the objects, with a difference of exactly 0.

The pattern carries any depth. Another hidden layer means one more `Layer_Dense` and one more `Activation_ReLU`, with two calls in each direction and two more parameter arrays.

## 5. The gradient-descent update

Each parameter array now has a gradient of its own shape beside it. The rule of [post 09](nn-009), with a learning rate $\alpha = 0.01$, becomes four lines:

```python
dense1.weights -= learning_rate * dense1.dweights
dense1.biases -= learning_rate * dense1.dbiases
dense2.weights -= learning_rate * dense2.dweights
dense2.biases -= learning_rate * dense2.dbiases
```

A second forward pass shows the effect: the loss falls from 1.098629 to 1.098210, by $4.190 \times 10^{-4}$. The bias of class 1, the most common label, went up, and the other two went down. With `+=`, it would rise by about as much, and no error would appear.

> **Predict first.** Somebody saves a loop and updates `dense2` straight after `dense2.backward`, before the ReLU and `dense1` have had their turn. How do the parameters after the step differ from ours?
>
> - **A.** Not at all
> - **B.** Those of `dense1` differ
> - **C.** Those of `dense2` differ

<details>
<summary>Check your prediction</summary>

**A.** On its way to `dense1`, the gradient does pass through the weights of `dense2`. But that happens inside `dense2.backward`, and `dinputs` was finished before the update. The press has written its note before it turns the screws. [`what_can_go_wrong.py`](codebox) confirms it. In [post 16](nn-016), the update came *before* the layer's own `backward`, and that did harm. We still keep the two phases apart, because the optimisers of Part VI expect all gradients to be ready.

</details>

### A fall that you can predict

Is this small fall the right one? For small steps, the change of the loss is about the sum of gradient times step, over all parameters ([post 10](nn-010), section 4). Each step is $-\alpha$ times the gradient $g_i$. So

$$\text{change of } L \approx \sum_i g_i \cdot (-\alpha \, g_i) = -\alpha \sum_i g_i^2$$

Our 21 squared gradients add up to 0.041968, so the prediction is $-4.197 \times 10^{-4}$. The measurement differs by less than 0.2 percent. A sum of squares is never negative. So with the right gradients, a small enough step lowers the loss, unless all of them are zero.

> **Tip.** Make this comparison once, with a small learning rate, when you connect a new network. If prediction and measurement are far apart, and stay so at a tenth of the rate, suspect a gradient or an update line.

But the comparison only sees arrays with a real share in the sum. Here, the three bias gradients of `dense2` alone contribute more than 99 percent. Leave out the `backward` of the ReLU, and the gap is still below 1 percent: the mistake in `dense1` hides behind those biases.

> **Predict first.** We add two samples, with the labels 0 and 2. Now each class has two of the six. The weights are drawn as before, and the learning rate stays. How far does the loss fall in the first step?
>
> - **A.** About as far
> - **B.** About a third less
> - **C.** Over a hundred times less

<details>
<summary>Check your prediction</summary>

**C.** Add up a column of the first gradient again: $4 \cdot 1/18 - 2 \cdot 1/9 = 0$. With balanced classes, the bias gradient of `dense2` nearly cancels, and with it goes almost the whole sum of squares. The other gradients are small, because each contains a factor from the small weights. So the loss falls by about a millionth, and yet the backward pass is right:

![Two ranges on a logarithmic axis from 10 to the minus 7 to 10 to the minus 3, the fall in loss after one update, one tick per seed for seeds 0 to 9. On the post's batch of four, labels 0, 1, 2, 1, all ten falls sit in one place, between 4.169 times 10 to the minus 4 and 4.191 times 10 to the minus 4. On the balanced batch of six, labels 0, 1, 2, 1, 0, 2, they spread from 2.723 times 10 to the minus 7 to 1.409 times 10 to the minus 6.](diagrams/03-fall-per-seed.svg)

*The first step for ten seeds, with both batches.*

</details>

Training repeats this cycle many times, and [post 22](nn-022) writes that loop.

## 6. Make it run: forward, backward, update

[`assemble.py`](codebox) holds the classes of posts 16, 18 and 19, unchanged, and runs Sections 2 to 5 in order. [`what_can_go_wrong.py`](codebox) makes each mistake of this post on the same batch.

<details>
<summary>Show the output for the update and for two mistakes</summary>

```text
loss before 1.098629   after 1.098210   change -4.190e-04
sum of squared gradients 0.041968   -learning_rate * sum -4.197e-04
dense2.biases after the update [[-0.000834  0.001667 -0.000833]]
```

The logits handed to the first call:

```text
first row of dinputs, correct: [-0.166638  0.083295  0.083343]
first row of dinputs, wrong:   [-0.249809 -0.000009  0.000134]
row sums, correct: [0. 0. 0. 0.]   wrong: [-0.2497 -0.25   -0.2499 -0.2497]
gap to the correct gradients: dense1.dweights 5.9e-03   dense1.dbiases 5.0e-03   dense2.dweights 1.0e-02   dense2.dbiases 3.3e-01
```

The loss handed to `dense2.backward`:

```text
dense2.dweights (3, 4)   dense2.dbiases ()   dense2.dinputs (3, 3)   activation1.inputs (4, 3)
IndexError: boolean index did not match indexed array along axis 0; size of axis is 3 but size of corresponding boolean axis is 4
```

</details>

## Case file: sixty strips of varnish

The workshop below is invented, and so is its log. The rules that you need come from this post.

A violin maker mixes varnish from resin, oil and pigment. Whether a mixture stays sticky, dries well or cracks shows only after months. So a small network, `dense1`, a ReLU and `dense2`, learns from 60 old test strips. A friend has connected it. "The loss falls in the first step," says the friend. "So it works."

You add up the squared gradients, array by array:

| Parameter array | Sum of squared gradients |
|---|:---:|
| `dense1.weights` | 0.068 |
| `dense1.biases` | 0.031 |
| `dense2.weights` | 0.358 |
| `dense2.biases` | 0.177 |
| Together | 0.634 |

Then you make the first step twice, from the same start:

| Learning rate | Predicted fall | Measured fall |
|:---:|:---:|:---:|
| 0.01 | 0.00634 | 0.00455 |
| 0.001 | 0.000634 | 0.000457 |

> **Case question 1.** Which explanation fits the log?
>
> - **A.** Nothing is wrong
> - **B.** The update line for the biases of `dense2` is missing
> - **C.** The update line for the weights of `dense1` is missing

<details>
<summary>Check your answer</summary>

**B.** At the smaller rate, the measured fall is 0.001 times 0.457, and $0.634 - 0.177 = 0.457$. An array that does not move contributes nothing. With C, 0.566 would be left. And the prediction is only an approximation, but then the gap would shrink along with the learning rate. Here, 28 percent of the fall is missing at both rates.

</details>

The line goes in. The violin maker wants one automatic test that would have caught this, to run whenever somebody changes the program.

> **Case question 2.** Which one do you sign?
>
> - **A.** The loss must fall in the first step
> - **B.** Every gradient array must have the shape of its parameter array
> - **C.** At a learning rate of 0.001, the fall must match the prediction to 2 percent

<details>
<summary>Check your answer</summary>

**C.** It compares the gradients with what the update really did. Test A was passed by the faulty program, since the other three arrays still moved downhill. Test B would have passed it too: all four gradient arrays were there and had the right shapes. One of them was never used.

</details>

<details>
<summary>Close the case</summary>

You sign test C, and note its limits. Two mistakes could cancel in a single number, and one in an array with a tiny share would stay below 2 percent. The gradient check of [post 21](nn-021) looks at every parameter. Whether the network knows good varnish, neither test can say. Before a new mixture goes on a violin, it still goes on a strip of wood, and waits.

</details>

## Common pitfalls

A last look at the traps, each of which you have now met:

1. Giving the first backward call the logits instead of the predictions.
2. Leaving out the `backward` of a component because it has no parameters.
3. Handing the loss to a dense layer, where a gradient belongs.
4. Adding the gradient instead of subtracting it.
5. Taking a falling loss as proof of a right pass, or a tiny fall as proof of a wrong one.

## Further reading

- Goodfellow, I., Bengio, Y., and Courville, A., *[Deep Learning](https://www.deeplearningbook.org/contents/mlp.html)*, chapter 6, algorithm 6.4 (MIT Press, 2016).
- Kinsley, H. and Kukieła, D., *[Neural Networks from Scratch in Python](https://nnfs.io/)*, chapter 9 (2020).
- Rumelhart, D., Hinton, G., and Williams, R., *["Learning Representations by Back-Propagating Errors"](https://doi.org/10.1038/323533a0)* (Nature, 1986).

## What to read next

- **[Post 21 - Coding the full backpropagation](nn-021):** the same calls as one short script on the spiral data, with every gradient checked.
- **[Post 22 - Gradient-descent optimiser](nn-022):** the four subtractions of Section 5, packed into a class.
