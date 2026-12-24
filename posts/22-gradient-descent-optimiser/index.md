# 22 - Gradient-descent optimiser

> **TL;DR.** The gradients are ready, and now the network finally learns. In this post we pack the update rule into a small class, `Optimizer_SGD`, write the complete training loop around it, and let it run on the spiral for 10,001 epochs. Then we ask how much one such run can tell us, and what the learning rate does to it. The later posts of Part VI measure their optimisers against this run, so we also look at what its log leaves out.

![A card with the class Optimizer_SGD, whose update_params subtracts self.learning_rate times layer.dweights from layer.weights and times layer.dbiases from layer.biases, parameters in orange and gradients in purple. Below it the call with learning rate 0.1: weights 0.5, −1.0, 2.0, 0.0 minus 0.1 times dweights 1.0, −2.0, 0.0, 4.0 gives 0.4, −0.8, 2.0, −0.4, and biases 0.10, −0.20 minus 0.1 times dbiases −1.00, 0.50 gives 0.20, −0.25.](diagrams/02-update-params.svg)

*The whole optimiser, and one call of it with a **learning rate** of 0.1, the number that sets the size of the steps. Follow one entry from left to right.*

<details>
<summary>In a hurry? The whole post in one minute</summary>

Reading the full post? Leave this closed, because it gives away the answers.

- **The rule is one subtraction.** Each parameter moves by the learning rate times its own gradient, against the gradient.
- **The layer computes, the optimiser moves.** They meet in four arrays, so a new optimiser needs no new layers.
- **The documented run ends at a loss of 0.8737 and 64.7 percent.** On the way, the loss rose on 4,628 of 10,000 updates.
- **One run is one draw.** Ten seeds end between 43.0 and 87.0 percent.
- **No rate that we tried is both steady and quick.** Rates of 0.01 and 0.1 never raise the loss and get little done. Rates of 1 and 3 get further and bounce. A rate of 10 kills all 64 hidden neurons.
- **The data are not the limit.** With five times the updates, all five seeds end higher, four of them above 90 percent.

**Have ten minutes?** Read [Section 4](#4-what-the-run-produces) for the run, and [Section 5](#5-the-learning-rate-trade-off) for the learning rates.

</details>

> **Before you start.**
>
> **Prerequisites:** [Post 21 - Coding the full backpropagation](nn-021).
>
> **Safe to skip?** Yes, if you can write a full-batch training loop around an optimiser object from memory, and know from a measurement what a learning rate of 0.1, 1 and 10 does to this network.
>
> **After reading, you will be able to:**
>
> - Implement Optimizer_SGD and use it to update any layer that stores weights, biases and their gradients.
> - Write a complete training loop (forward, backward, update, log) for the spiral classifier.
> - Explain why the accuracy vanilla gradient descent reaches on the spiral is a limit of the optimiser and its budget, not of the data.

---

## 1. The question: what turns four gradient arrays into a network that learns?

A picture hangs crooked. You stand at the wall with a hand on the frame, too close to judge. A friend on the sofa calls out how far one corner is from level, and you push back by some share of that number. The friend calls again.

How large a share? Push a hundredth of what you hear, and the picture is still crooked at supper. Push almost twice what you hear, and it swings past level every time, to one side and then to the other. Give it a real shove, and the wire jumps off the nail. After that, the friend can call whatever they like.

Our network gets such calls for every weight and every bias: the gradients that the backward pass has stored. [Post 20](nn-020) answered them once, with four subtractions. Now we repeat that ten thousand times, and ask: **what is the simplest rule that turns gradients into new weights, and how far does it get on the spiral?**

The rule is that of [post 09](nn-009). For a parameter $\theta$ with the gradient $g = \partial L / \partial \theta$:

$$\theta \leftarrow \theta - \alpha \, g$$

The learning rate $\alpha$ plays the part of your share, and it is the only setting. One thing is different: the friend calls out a distance, while a gradient gives only a slope. It does not say how far there is to go.

An object that applies such a rule is called an **optimiser**. This one is **gradient descent**, or vanilla gradient descent, to tell it from the refinements of posts 23 to 27.

> **Good to know.** Our class is called `Optimizer_SGD`, for *stochastic* gradient descent, which estimates each gradient from a random part of the data. It grew out of a method of Robbins and Monro (1951) for solving equations from noisy measurements. Our loop uses all 300 samples in every step. The rule is the same, and [post 32](nn-032) makes the batches random.

### 1.1. Why the layer and the optimiser are separate objects

A layer knows the gradient of its own operation. How a gradient becomes a new parameter is another matter, and the same one for every layer. So that is the optimiser's job, along with the learning rate and anything that has to be remembered between steps.

The two meet in four arrays. The layer stores `weights`, `biases`, `dweights` and `dbiases`. The optimiser reads the last two and changes the first two. It is called once for each layer with parameters, after the backward pass is complete.

All of Part VI keeps this contract. [Post 23](nn-023) adds two calls around it, and from then on, trying a new optimiser means changing one line of the loop.

## 2. The `Optimizer_SGD` class

```python
class Optimizer_SGD:

    def __init__(self, learning_rate=1.0):
        self.learning_rate = learning_rate

    def update_params(self, layer):
        layer.weights -= self.learning_rate * layer.dweights
        layer.biases -= self.learning_rate * layer.dbiases
```

The figure at the top works one call by hand. The second weight has a negative gradient, so it goes *up*, from $-1.0$ to $-0.8$.

**It works on anything that has the four arrays.** The object in the figure is not even a layer, only a container with four arrays. The ReLU and the combined softmax and loss class have no parameters, so we never hand them over.

**It writes in place.** `-=` changes the arrays that the layer already holds, so the next forward pass uses the new values, and nothing has to be handed back.

**It remembers nothing.** The learning rate is all it stores. The default of 1.0 is the value of our run below, and no recommendation.

[`one_update.py`](codebox) also repeats the step of post 20 with the class. The parameters agree with the four written-out subtractions to the last bit.

> **Watch out.** Call the optimiser before any backward pass, and Python stops with an `AttributeError`, because there is no `dweights` yet. That is the friendly case. Once gradients exist, the class cannot tell fresh ones from old ones. Call it twice, or after a forward pass alone, and it steps again on whatever is stored. Nothing warns you.

<details>
<summary>Show the script's output</summary>

```text
== One update, checked by hand
weights [[0.4, -0.8], [2.0, -0.4]]
biases  [[0.2, -0.25]]
same array object as before the update: True
== The update of post 20, section 5, made by the class
loss before 1.098629   after 1.098210
largest difference from the four subtractions written out: 0.0e+00
```

</details>

## 3. The training loop

Now everything comes together in [`train_sgd.py`](codebox):

```python
nnfs.init()                                   # seed 0, float32 arrays, and a patched np.dot
X, y = spiral_data(samples=100, classes=3)    # X (300, 2), y (300,): three classes of 100 points

dense1 = Layer_Dense(2, 64)
activation1 = Activation_ReLU()
dense2 = Layer_Dense(64, 3)
loss_activation = Activation_Softmax_Loss_CategoricalCrossentropy()

optimizer = Optimizer_SGD(learning_rate=1.0)

losses, accuracies = [], []

for epoch in range(10001):
    # Forward pass.
    dense1.forward(X)
    activation1.forward(dense1.output)
    dense2.forward(activation1.output)
    loss = loss_activation.forward(dense2.output, y)

    # Accuracy: the share of samples whose largest output is the true class.
    predictions = np.argmax(loss_activation.output, axis=1)
    accuracy = np.mean(predictions == y)

    # Backward pass.
    loss_activation.backward(loss_activation.output, y)
    dense2.backward(loss_activation.dinputs)
    activation1.backward(dense2.dinputs)
    dense1.backward(activation1.dinputs)

    # Update: one call for each layer that has parameters.
    optimizer.update_params(dense1)
    optimizer.update_params(dense2)

    # Log.
    losses.append(loss)
    accuracies.append(accuracy)
    if epoch % 1000 == 0:
        print(f"epoch {epoch:5d}  loss {loss:.4f}  acc {accuracy:.4f}")
```

The eight calls are those of post 20, and the classes are those of posts [16](nn-016) and [19](nn-019). Three things are new.

**The hidden layer has 64 neurons, not 3.** That makes $2 \cdot 64 + 64 + 64 \cdot 3 + 3 = 387$ parameters instead of 21. In post 09, Section 4, the small network got almost nowhere in 10,000 iterations.

**An epoch is one pass over the whole training set.** All 300 samples go through at once, so here one epoch is one update.

**The loss and the accuracy are measured before the update.** Epoch 0 shows the untrained network, and epoch 10,000 the result of 10,000 updates. The accuracy is only reported. The gradient comes from the loss.

## 4. What the run produces

```text
epoch     0  loss 1.0986  acc 0.3600
epoch  1000  loss 1.0623  acc 0.4000
epoch  2000  loss 1.0372  acc 0.4033
epoch  3000  loss 0.9854  acc 0.5433
epoch  4000  loss 0.9707  acc 0.5200
epoch  5000  loss 0.9731  acc 0.5100
epoch  6000  loss 0.9398  acc 0.4900
epoch  7000  loss 0.9050  acc 0.5933
epoch  8000  loss 0.8736  acc 0.6167
epoch  9000  loss 0.8717  acc 0.5700
epoch 10000  loss 0.8737  acc 0.6467
```

This is the **documented run** of Part VI. It starts at $\ln 3 = 1.0986$, the loss of a uniform guess, and ends with 194 of 300 points right.

The start is slow, because the first gradients are tiny ([post 20](nn-020), Section 5). After 100 updates, the loss has only come down to 1.0869.

### What the log leaves out

Eleven rows, a thousand epochs apart, read like an almost steady descent. Here is every epoch:

![Two charts of the documented run against the epoch, 0 to 10,000. Top, the loss of every epoch as a thin red line that bounces around the eleven printed rows, which fall from ln 3 = 1.0986 to 0.8737; the largest single rise, 0.0553, ends at epoch 1,604, and the lowest loss is 0.8343, at epoch 7,874. Bottom, the accuracy of every epoch around the printed rows, from 0.3600 to 0.6467, with the last 1,000 epochs shaded, where it moved between 0.5633 and 0.6533.](diagrams/01-documented-run.svg)

*The dots are the printed rows. The thin lines are what happened between them.*

The loss rose on 4,628 of the 10,000 updates. In the first thousand, that was about one update in ten, and in the second thousand already every other one. The curve falls on average and bounces from step to step, like a picture that is pushed a little too hard.

So the last row is a matter of timing. Within the last thousand epochs, the accuracy moved between 56.3 and 65.3 percent, and the printed 64.7 lies near the top.

<details>
<summary>Show what the script prints about the epochs in between</summary>

```text
after 100 updates: loss 1.0869  acc 0.4000
the loss rose on 4,628 of 10,000 updates; largest single rise 0.0553, at epoch 1,604
lowest loss 0.8343, at epoch 7,874; highest accuracy 0.6700, at epoch 8,117
epochs 9,001 to 10,000: loss 0.8350 to 0.9330, accuracy 0.5633 to 0.6533
updates 1 to 1,000: the loss rose on 105
updates 1,001 to 2,000: the loss rose on 503
```

</details>

### One seed is one run

> **Predict first.** We repeat the run from ten seeds. Each draws its own spiral points and its own starting weights, and everything else stays. Seed 0 ended at 64.7 percent. Where do the ten runs end?
>
> - **A.** All within about five points of 64.7
> - **B.** Between about 55 and 75 percent
> - **C.** Between about 40 and 90 percent

<details>
<summary>Check your prediction</summary>

**C.** They end between 43.0 percent (seed 5) and 87.0 percent (seed 3). Our 64.7 percent is one draw from that range, and not "what gradient descent reaches on the spiral".

</details>

[`seed_spread.py`](codebox) also shows that the bouncing was no accident of seed 0: the loss rose on 4,154 to 4,858 of the 10,000 updates in every run. The last epoch can mislead even more: seed 5 ends at a loss of 2.2696, and had been as low as 0.6053 within the thousand epochs before.

> **Tip.** Average over the last part of a run. Over epochs 9,001 to 10,000, the ten runs have a mean loss of 0.4159 to 0.9071 and a mean accuracy of 56.1 to 84.5 percent. Compare a later optimiser with these means, and not with one final row.

<details>
<summary>Show all ten seeds</summary>

By default, the script prints seeds 0 to 4. This is a longer run over ten. The last four columns are the lowest and highest values over epochs 9,001 to 10,000. `dead` counts the hidden neurons that output zero for all 300 samples at the end.

```text
seed  final loss  final acc  loss rose on  dead   lowest loss  highest loss  lowest acc  highest acc
0     0.8737      0.6467     4,628         3      0.8350       0.9330        0.5633      0.6533
1     0.5091      0.7467     4,665         6      0.4831       1.2313        0.5567      0.7967
2     0.9906      0.5367     4,154         11     0.7931       1.3265        0.4200      0.6333
3     0.3943      0.8700     4,501         2      0.3521       2.6356        0.5433      0.8867
4     0.4843      0.7867     4,765         3      0.4833       1.4611        0.5167      0.8100
5     2.2696      0.4300     4,457         4      0.6053       3.3912        0.4000      0.6900
6     0.5277      0.7433     4,858         7      0.5001       1.4217        0.5600      0.7967
7     0.6652      0.7167     4,503         2      0.6162       1.4059        0.4567      0.7467
8     0.9146      0.5867     4,539         12     0.8530       1.0577        0.4733      0.6400
9     0.4864      0.7800     4,774         5      0.4318       2.3218        0.4267      0.8433
over the 10 seeds: final loss 0.3943 to 2.2696, final accuracy 0.4300 to 0.8700
```

</details>

### A curve without a single rise

> **Find the mistake.** "Your loss jumps about," says a colleague, who has written the same loop, with the same network and a rate of 1. "Mine never rises, not once in 10,000 updates. It ends at 1.07. My loop is clearly the better one." What do you think of that, and where in the loop would you look?

<details>
<summary>Show the mistake</summary>

**The smooth curve is the suspicious one.** At this rate, the correct loop bounced on all ten seeds, and still ended lower on nine. So look at the update lines first. Here, `optimizer.update_params(dense1)` was missing: only the output layer learned, on top of 64 hidden neurons that stayed as they were drawn. A missing line for `dense2`, or steps that are far too small, would look much the same.

We left the line out on seeds 0 to 4. The loss never rose and ended between 1.0682 and 1.0825, with 42.3 to 45.0 percent right. No error appears, and nothing in the log names the missing line.

</details>

> **Watch out.** Write `+=` instead of `-=`, and the loss climbs from the first update. By epoch 50 it stands at 10.7454. The network now gives one class a probability of 1 for every sample. The 200 samples of the other two classes each cost $-\ln 10^{-7} = 16.1181$, the clip of [post 08](nn-008), and $2/3 \cdot 16.1181 = 10.7454$. Between epochs 107 and 110, depending on the seed, `float32` overflows and the loss becomes `nan`.

## 5. The learning-rate trade-off

If a rate of 1 bounces, why not push more gently? We trained the network with six rates, each from seeds 0 to 4. At 0.001 and 0.01, the loss crawls. At 0.1 it never rises, and is still above 1.00 at the end. Every step helped, and 10,000 of them did not get far. At 1, the same five seeds bounced their way down to between 0.3943 and 0.9906.

> **Predict first.** Now we push harder, with a rate of 3. The bounces get larger: a single update raises the loss by as much as 1.8. Where do the five runs end?
>
> - **A.** Lower than at 1 on the whole, and closer together
> - **B.** Higher than at 1 on the whole
> - **C.** Nowhere: the loss becomes `nan`

<details>
<summary>Check your prediction</summary>

**A.** They end between 0.3746 and 0.5482. The way there is rougher, though: the peaks lie between 2.47 and 3.84, far above the 1.0986 of the untrained network. Each overshoot costs something, but in these runs the longer steps gained more than that. These are last epochs again, but five for each rate.

</details>

Now a real shove.

> **Predict first.** With a rate of 10, what does the log show from about epoch 80 on?
>
> - **A.** `nan` for the loss
> - **B.** An accuracy of exactly one third, and a loss that still changes
> - **C.** An accuracy that jumps up and down more than at 3

<details>
<summary>Check your prediction</summary>

**B.** The picture is off the nail. By epoch 79 at the latest, all 64 hidden neurons are dead in every one of the five runs. The loss stays finite and ends between 1.1854 and 1.9295, above where it began.

What has happened is the accident of [post 12](nn-012), Section 6.2, for a whole layer. Some steps were so long that they pushed the pre-activations of every neuron below zero, for every sample. From then on, `activation1.output` is all zeros. So `dense2.dweights` is zero, and nothing reaches `dense1`. Only the three biases of `dense2` still move. Every sample gets the same three logits and the same answer, which is right for 100 of the 300.

</details>

![Six rows, one per learning rate, each a band from the smallest to the largest final loss over seeds 0 to 4, beside a dotted line at ln 3 = 1.0986, with how many updates raised the loss and how many hidden neurons are dead. 0.001: 1.0984 to 1.0985, with 292 to 462 rises that are float32 rounding. 0.01: 1.0702 to 1.0867 and 0.1: 1.0014 to 1.0583, the loss never rose. 1: 0.3943 to 0.9906 and 3: 0.3746 to 0.5482, rising on 4,154 to 4,907 updates. 10: 1.1854 to 1.9295, all 64 hidden neurons dead.](diagrams/03-learning-rates.svg)

*All six rates. Read the band together with the column beside it: the rates that end lowest are also rates that bounce.*

> **Good to know.** A few dead neurons are normal here, 2 to 13 of 64 at every rate from 0.01 to 3, and those runs go on learning. Learning is over when all 64 are dead. [Post 17](nn-017), Section 2.1, names the usual remedies, a smaller learning rate and a leaky ReLU.

The parabola of [post 09](nn-009), Section 5.1, had a rate that was steady *and* quick. Among our six, there is none.

<details>
<summary>Show the table for all six rates</summary>

Each cell gives the smallest and the largest value over the five seeds. The "rises" at 0.001 are rounding in `float32`, at most $2.4 \times 10^{-7}$ each.

```text
rate    final loss        final accuracy    loss rose on      largest rise    highest loss      dead of 64
0.001   1.0984 to 1.0985  0.4133 to 0.4367  292 to 462        2.4e-07         1.0986 to 1.0986  0 to 1
0.01    1.0702 to 1.0867  0.3967 to 0.4433  0 to 0            none            1.0986 to 1.0986  2 to 9
0.1     1.0014 to 1.0583  0.4367 to 0.5267  0 to 0            none            1.0986 to 1.0986  2 to 10
1.0     0.3943 to 0.9906  0.5367 to 0.8700  4,154 to 4,765    1.1e+00         1.1523 to 2.6356  2 to 11
3.0     0.3746 to 0.5482  0.7033 to 0.8100  4,690 to 4,907    1.8e+00         2.4746 to 3.8377  2 to 13
10.0    1.1854 to 1.9295  0.3333 to 0.3333  6,425 to 6,468    7.7e-01         2.2560 to 2.3889  64 to 64
learning rate 10.0: the first epoch at which all 64 hidden neurons are dead
seed 0 to 4: [64, 38, 36, 79, 38]
```

</details>

## 6. Why the limit is the rule and not the data

Are three interleaved spirals too hard for 64 neurons? Seed 3 speaks against it, with its 87.0 percent on the same kind of data. A longer run tells us more.

> **Predict first.** We let seeds 0 to 4 run for 50,001 epochs instead of 10,001, and change nothing else. How does the accuracy at epoch 50,000 compare with that at epoch 10,000?
>
> - **A.** It is higher on all five seeds
> - **B.** It is higher on some seeds and lower on others
> - **C.** It is about the same

<details>
<summary>Check your prediction</summary>

**A.** Four of the five end above 90 percent, and seed 2 climbs from 53.7 to 74.3. Single epochs are draws, but the averages agree. On each of the five seeds, the mean over the last thousand epochs is higher than the best single epoch between 9,001 and 10,000.

</details>

![Ten rows, seeds 0 to 9, on an accuracy axis. Each row has a band from the lowest to the highest accuracy over epochs 9,001 to 10,000 and a circle at the accuracy of epoch 10,000, from 0.4300 for seed 5 to 0.8700 for seed 3, with 0.6467 for seed 0, the documented run. Seeds 0 to 4 also have a diamond at epoch 50,000: 0.9067, 0.9267, 0.7433, 0.9500 and 0.9633, each higher than at epoch 10,000.](diagrams/04-seeds-and-budget.svg)

*The ten seeds of Section 4, and for five of them the longer run (diamonds).*

On four of the five seeds, the same 387 parameters, the same points and the same rule pass 90 percent, given five times the updates. So the data are not what stopped them. Gradient descent with one constant rate is slow.

<details>
<summary>Show the loss and the accuracy along the longer runs</summary>

```text
seed         10,000         20,000         30,000         40,000         50,000   mean accuracy, last 1,000
0     0.8737 0.6467  0.4595 0.8100  0.3749 0.8433  0.2418 0.9000  0.2896 0.9067   0.9006
1     0.5091 0.7467  0.3855 0.8233  0.1962 0.9200  0.1707 0.9200  0.1846 0.9267   0.9179
2     0.9906 0.5367  0.7584 0.6433  0.6474 0.6933  0.6395 0.6933  0.5604 0.7433   0.7237
3     0.3943 0.8700  0.2398 0.9233  0.1551 0.9467  0.1488 0.9567  0.1196 0.9500   0.9481
4     0.4843 0.7867  0.3776 0.8567  0.1980 0.9267  0.1168 0.9633  0.1054 0.9633   0.9414
accuracy at epoch 50,000: 0.7433 to 0.9633; mean of the last 1,000 epochs: 0.7237 to 0.9481
```

</details>

What makes it slow? Three properties of the rule are candidates, and each of the next posts changes one of them:

- **One rate for the whole run.** It cannot take long steps early and short ones late. [Post 23](nn-023) lets the rate shrink.
- **No memory.** The rule does not notice that its last step has raised the loss. [Post 24](nn-024) lets each step remember the ones before.
- **One rate for all 387 parameters.** Large and small gradients are scaled by the same $\alpha$. Posts 25 to 27 give each parameter its own.

## 7. Make it run: the optimiser, the loop, and the spreads

| Script | What it shows | Time |
|---|---|:---:|
| [`optimizer_sgd.py`](codebox) | the classes that the other scripts use | 1 s |
| [`one_update.py`](codebox) | the update by hand, and the step of post 20 | 1 s |
| [`train_sgd.py`](codebox) | the documented run | 7 s |
| [`seed_spread.py`](codebox) | the run from seeds 0 to 4 | 35 s |
| [`learning_rate.py`](codebox) | the six rates after 2,001 epochs | 40 s |
| [`what_can_go_wrong.py`](codebox) | the wrong loops of Section 4, and the missing gradients of Section 2 | 35 s |

The times are from an idle laptop CPU. The larger tables come from longer runs of the same code.

## Case file: the ice on Saturday

The rink below is invented. The numbers in its table come from small training runs with the class of this post, on measurements that we made up.

An ice rink measures the temperature of the ice and the humidity of the hall. A small network is to sort each morning's ice into three grades: too soft, right, or too brittle. The ice master wants it on the display by Saturday, for a competition.

A colleague has tried three learning rates, each from the same three seeds, for 1,500 updates. The untrained network has a loss of 1.10.

| Learning rate | Final loss, three runs | Mean loss over the last 200 epochs | Updates that raised the loss |
|:---:|:---:|:---:|:---:|
| 0.02 | 0.96, 0.96, 0.97 | 0.98, 0.98, 1.00 | 0 |
| 3 | 0.74, 0.51, 1.03 | 0.60, 0.59, 0.62 | 723 to 727 |
| 10 | 1.66, 1.29, 2.98 | 1.60, 1.60, 2.98 | 922 to 961 |

"Three is out," says the colleague. "One of its runs ended worse than all the runs at 0.02."

> **Case question 1.** Which rate do you go on with?
>
> - **A.** 0.02, because its runs agree and its loss never rises
> - **B.** 3, because its loss is the lowest over the last 200 epochs
> - **C.** 10, because it takes the longest steps and only needs more time

<details>
<summary>Check your answer</summary>

**B.** The 1.03 is one epoch of a bouncing run. Over its last 200 epochs, the same run averages 0.62, and all three runs at 3 lie far below all three at 0.02. Answer A mistakes calm for progress: those runs agree because none of them has got far. At 10, the loss is above its starting value, and more time will not help if the hidden layer is dead. Count the dead neurons to be sure.

</details>

The display needs one set of weights. The colleague's loop keeps only the parameters after the last update, and so its best weights are lost. You may repeat the three runs of one rate, or none.

> **Case question 2.** Which plan promises the lowest loss for the display?
>
> - **A.** Repeat nothing, and take the run with the lowest final loss
> - **B.** Repeat the runs at 0.02, and keep the last parameters
> - **C.** Repeat the runs at 3, and save a copy of the parameters at each new lowest loss

<details>
<summary>Check your answer</summary>

**C.** A run that bounces passes through better places than the one where it stops. In Section 4, the documented run touched 0.8343 and ended at 0.8737. Answer A compares stopping points, and knows nothing of what lies between them. At 0.02, the last loss is also the lowest, but that is still 0.96.

</details>

<details>
<summary>Close the case</summary>

You repeat the runs from the same seeds, so the same numbers come out. The lowest loss is 0.42, and it belongs to the third run, the one that was "out". It stood there 11 updates before it ended at 1.03. These weights go on the display. But 0.42 was measured on the mornings that the network has trained on. How it grades a new morning, only new mornings can tell ([post 28](nn-028)), so on Saturday the ice master still tests the ice with a skate.

</details>

## Common pitfalls

A last look at the traps, each of which you have now met:

1. Reporting the last epoch of a bouncing run as its result.
2. Leaving a layer out of the update. The loss still falls, and no error appears.
3. Taking a smooth curve for a good one.
4. Blaming the data for a low score before trying a longer run.

## Further reading

- Cauchy, A.-L., *["Méthode générale pour la résolution des systèmes d'équations simultanées"](https://cs.uwaterloo.ca/~y328yu/classics/cauchy-fr.pdf)* (Comptes rendus de l'Académie des sciences, 1847).
- Goodfellow, I., Bengio, Y., and Courville, A., *[Deep Learning](https://www.deeplearningbook.org/contents/optimization.html)*, chapter 8 (MIT Press, 2016).
- Kinsley, H. and Kukieła, D., *[Neural Networks from Scratch in Python](https://nnfs.io/)*, chapter 10 (2020).
- Robbins, H. and Monro, S., *["A Stochastic Approximation Method"](https://doi.org/10.1214/aoms/1177729586)* (Annals of Mathematical Statistics, 1951).
- Ruder, S., *["An Overview of Gradient Descent Optimization Algorithms"](https://arxiv.org/abs/1609.04747)* (arXiv:1609.04747, 2016).

## What to read next

- **[Post 23 - Learning-rate decay](nn-023):** the first change to the rule, a learning rate that shrinks during the run.
- **[Post 32 - Mini-batching](nn-032):** the loop of this post with random batches, where the S of `Optimizer_SGD` becomes literal.
