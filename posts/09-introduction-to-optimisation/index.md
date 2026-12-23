# 09 - Introduction to optimisation

> **TL;DR.** We can now measure how wrong our network is, and we still have no way to make it better. In this post we try three ways of moving its 21 numbers: drawing new ones, nudging the old ones at random, and **gradient descent**, the rule that the rest of this series builds on. All three get the same number of iterations, so we can see what it is worth to know the way down. The answer depends on the size of the network and on the size of the steps.

![Top: the 21 parameters of the network with 3 hidden neurons, one cell each in their array shapes, W1 of shape (2, 3), b1 (1, 3), W2 (3, 3) and b2 (1, 3), with 6 plus 3 plus 9 plus 3 equals 21 underneath. Bottom: both networks as bars on one axis from 0 to 400 parameters, 21 long for 3 hidden neurons, labelled 6 plus 3 plus 9 plus 3 equals 21, and 387 long for 64, split into 128 weights in W1, 64 biases in b1, 192 weights in W2 and 3 biases in b2.](diagrams/02-parameter-count.svg)

*Every **parameter**, a weight or a bias, is one number that has to find its value. Above, our network from posts 07 and 08. Below, the same network beside one with 64 hidden neurons, which joins us in [Section 4](#4-why-random-search-cannot-scale).*

<details>
<summary>In a hurry? The whole post in one minute</summary>

Reading the full post? Leave this closed, because it gives away the answers.

- **Drawing fresh parameters gets nowhere.** In 10,000 draws, the best loss went from 1.0986 to 1.0981.
- **Nudging and keeping what helps does work on easy data.** Three neighbouring clusters were solved, with 279 of 300 points right.
- **On our small spiral network, the blind walk kept up with gradient descent.** After 10,000 iterations it was lower than gradient descent at a learning rate of 1 in 16 of 20 runs.
- **With 387 parameters, it was left behind.** Gradient descent reached a loss of 0.8737, and no run of the walk came below 1.03.
- **The gradient holds one slope per parameter.** The rule $\theta \leftarrow \theta - \alpha \nabla L$ moves each parameter against its own slope, and the learning rate $\alpha$ sets the size of the step.
- **The learning rate decides what happens next.** Too small, and training crawls. Too large, and it bounces or flies apart.

**Have ten minutes?** Read [Section 4](#4-why-random-search-cannot-scale) for the comparison, and [Section 5.1](#51-one-parameter-by-hand) for the learning rate.

</details>

> **Before you start.**
>
> **Prerequisites:** [Post 08 - Loss: categorical cross-entropy](nn-008).
>
> **Safe to skip?** Yes, if you can say why random search falls behind as parameters are added, write down the update rule of gradient descent, and say what a learning rate that is too large does.
>
> **After reading, you will be able to:**
>
> - Explain why random selection fails to lower the loss of a 21-parameter classifier.
> - Explain why random perturbation solves easy data and keeps pace with gradient descent on a small network and short budget, yet cannot use added parameters.
> - State the gradient-descent update rule, say what each symbol means, and predict what a given learning rate does on a one-parameter loss.
> - Name which later posts supply the calculus, the backward pass, and the optimisers that the update rule relies on.

---

## 1. The question: how should 21 numbers be moved?

The concert starts tonight, and the sound engineer is ill. You stand in front of the mixing desk. It has 21 sliders, and the labels have long since worn off. You cannot even hear the hall from here. All you have is a small display with one number, which says how bad it sounds. You may move the sliders as you like and read the number again.

That is where our classifier stands. It has 21 parameters, 9 in the first layer and 12 in the second, and the loss of [post 08](nn-008) is the display. With the random numbers that it started from, it shows 1.0986, the loss of a uniform guess over three classes, and 102 of the 300 spiral points are right.

So the question is: **how do we move these 21 numbers so that the loss goes down?** Twenty-one is not much. ResNet-18, a small image classifier, has about 11.7 million parameters, and GPT-3 has 175 billion. Whatever we find should still work there. We begin with two ideas that need no mathematics.

## 2. Strategy 1: random selection

The first idea is to push all the sliders somewhere, read the display, and do it again. In the end we keep the best setting that we saw. The network, the data and the loss are those of post 08, and [`random_selection.py`](codebox) adds this loop:

```python
best_loss = float('inf')

for iteration in range(draws):
    # Throw the 21 parameters away and draw 21 new ones.
    dense1.weights = 0.05 * np.random.randn(2, 3)
    dense1.biases  = 0.05 * np.random.randn(1, 3)
    dense2.weights = 0.05 * np.random.randn(3, 3)
    dense2.biases  = 0.05 * np.random.randn(1, 3)

    dense1.forward(X)
    activation1.forward(dense1.output)
    dense2.forward(activation1.output)
    activation2.forward(dense2.output)
    loss = loss_fn.calculate(activation2.output, y)

    if loss < best_loss:
        best_loss = loss
        # Snapshot the winning parameters.
        best_parameters = [dense1.weights.copy(), dense1.biases.copy(),
                           dense2.weights.copy(), dense2.biases.copy()]
```

Here is the best result after more and more draws:

| Draws | Best loss | Correct of 300 |
|---:|:---:|:---:|
| 10 | 1.0986 | 100 |
| 100 | 1.0984 | 118 |
| 1,000 | 1.0983 | 100 |
| 10,000 | 1.0981 | 104 |

Ten thousand forward passes have bought us five ten-thousandths of loss. The number of right answers wanders about near 100, which is what one fixed answer gets.

> **Predict first.** Perhaps we were impatient. We allow 100,000 draws. Where does the best loss end up?
>
> - **A.** At about 1.098
> - **B.** At about 1.09
> - **C.** At about 1.05

<details>
<summary>Check your prediction</summary>

**A.** It ends at 1.0980, with 110 points right. In the table, each step to ten times as many draws bought one or two ten-thousandths, and this one bought one more. B and C hope for a draw of a kind that has not turned up so far.

</details>

Why is it so hopeless? **Every draw is nearly the same network.** Parameters at a scale of 0.05 are small, so the logits are small, and softmax turns nearly equal logits into about $1/3$ for each class. All 10,000 losses lie between 1.0981 and 1.1075. We are choosing among 10,000 networks that all guess almost uniformly, and only 436 of them beat the uniform guess at all.

Then let us push the sliders further. The script repeats the search with wider draws:

```text
wider draws, 10,000 each:
  scale  1.0: best loss 1.0918, 114 of 300 correct, 5 of 10,000 draws below log(3)
  scale 10.0: best loss 1.6709, 100 of 300 correct, 0 of 10,000 draws below log(3)
```

Large parameters make a network confident, and with random parameters it is confidently wrong about most points. Cross-entropy charges a lot for that, as post 08 showed.

Think of it as throwing darts. Our 21 parameters span a space with 21 dimensions, and each draw is a dart thrown at a board in that space. At scale 1.0, only 5 darts in 10,000 hit even the outermost ring, where a network is slightly better than a uniform guess. The bullseye, where it classifies well, is smaller still, and no dart of ours has come near it.

## 3. Strategy 2: random perturbation

A patient person would not push all the sliders to new places each time. They would move each one *a little*. If the number improves, the change stays, and if not, everything goes back. [`random_perturbation.py`](codebox) does this, starting from the untrained network and its loss:

```python
    for iteration in range(iterations):
        # Nudge every parameter by a small random amount.
        dense1.weights += 0.05 * np.random.randn(2, n_hidden)
        dense1.biases  += 0.05 * np.random.randn(1, n_hidden)
        dense2.weights += 0.05 * np.random.randn(n_hidden, 3)
        dense2.biases  += 0.05 * np.random.randn(1, 3)

        dense1.forward(X)
        activation1.forward(dense1.output)
        dense2.forward(activation1.output)
        activation2.forward(dense2.output)
        loss = loss_fn.calculate(activation2.output, y)

        if loss < best_loss:
            # Keep the change: the nudged parameters become the new best.
            best_loss = loss
            best_dense1_weights = dense1.weights.copy()
            best_dense1_biases  = dense1.biases.copy()
            best_dense2_weights = dense2.weights.copy()
            best_dense2_biases  = dense2.biases.copy()
            best_correct = int(np.sum(np.argmax(activation2.output, axis=1) == y))
            kept, last_kept = kept + 1, iteration + 1
        else:
            # Revert: go back to the best parameters seen so far.
            dense1.weights = best_dense1_weights.copy()
            dense1.biases  = best_dense1_biases.copy()
            dense2.weights = best_dense2_weights.copy()
            dense2.biases  = best_dense2_biases.copy()
```

> **Watch out.** Before the loop, set `best_loss` to the loss of the starting parameters. If you begin with `float('inf')`, as in Section 2, the first nudge is always kept, even when it makes things worse.

The heart of the change is one character, `+=` in place of `=`. What one iteration has gained is still there in the next. We call this method the **walk**.

> **Find the mistake.** "Eight calls of `.copy()`, and all of them waste time," says a colleague, and deletes them. The script still runs, and the best loss that it prints never goes up. What has happened to the revert?

<details>
<summary>Show the mistake</summary>

**It no longer does anything.** After the first assignment without a copy, `best_dense1_weights` and `dense1.weights` are two names for one array, and `+=` changes that array in place. So the "best" parameters move along with every nudge, and going back leads to where we already are. From then on, every bad step is kept. The printout stays calm, because `best_loss` is an ordinary number. In one run of 10,000 iterations on the spiral, it still said 1.0986 at the end, while the network in the loop had a loss of 8.33.

</details>

**On easy data, the walk succeeds.** The function `vertical_data` from the `nnfs` package draws three round clusters side by side, with 100 points each. They overlap a little, so two vertical cuts halfway between them get 277 of 300. The walk brings the loss down from 1.0986 to 0.1714 and gets 279 right, which is as good as the cuts.

**On the spiral, it gets much less far.** The same 21 parameters and 10,000 iterations end at a loss of 1.0435, with 122 of 300 right. The straight-line model of [post 04](nn-004) got 118.

The walk is **direction-blind**: it cannot tell which way is down before it has tried. On the easy data it kept 374 of its 10,000 nudges, and on the spiral 147. Even where the method works, more than 96 percent of the forward passes end with going back.

So is blindness what holds it up on the spiral? Or can nobody get much further in 10,000 iterations? We can only tell by sending somebody who sees.

## 4. Why random search cannot scale

The method that sees is gradient descent. [Section 5](#5-the-gradient-the-missing-piece) explains its rule. For now it is enough that it works out, before each step, which way the loss falls, and that it has one setting, the **learning rate** $\alpha$, a positive number that sets the size of the steps. [`gradient_descent_preview.py`](codebox) runs it with $\alpha = 1$ and with $\alpha = 0.1$. It starts from the same parameters as the walk and takes the same 10,000 iterations.

> **Predict first.** The small network has 21 parameters. The walk tries steps blindly and takes most of them back. Gradient descent knows the way down at every step. Which one has the lower loss after 10,000 iterations?
>
> - **A.** Gradient descent, at both learning rates
> - **B.** The walk, in most of its runs
> - **C.** Neither, because both end at about the same loss

<details>
<summary>Check your prediction</summary>

**B.** Gradient descent ended at 1.0776 with $\alpha = 1$, and at 1.0797 with $\alpha = 0.1$. We ran the walk with 20 other streams of random nudges. It was below 1.0776 in 16 of them, and below 1.0797 in all 20. Answer A expects that information about the direction always pays. Here it did not pay within the budget.

</details>

### On the small network, the walk keeps up

The 1.0435 of Section 3 was one of the luckier runs. The 20 others ended between 1.0321 and 1.0793, with a median of 1.0684. So the lead of 0.03 in that one run means nothing. What does hold is that knowing the way down gave no reliable advantage here. Within this budget, blindness was not what held the walk up.

> **Watch out.** This says something about the budget, and nothing about the best that three hidden neurons can do. With 100,000 iterations each, gradient descent at $\alpha = 0.1$ stayed near 1.08 for a long time, and then fell to 1.0049. The walk only got from 1.0435 to 1.0403. That is one pair of runs, but the order has turned round.

### With more parameters, it falls behind

Now we widen the hidden layer from 3 to 64 neurons, as [post 22](nn-022) will. That makes $2 \cdot 64 + 64 + 64 \cdot 3 + 3 = 387$ parameters.

> **Predict first.** On 21 parameters, the walk kept 147 of its 10,000 nudges. How many does it keep on 387, with nudges of the same size for each parameter?
>
> - **A.** Many more, because more parameters give more ways to improve
> - **B.** About as many, because each nudge still helps or does not
> - **C.** Far fewer

<details>
<summary>Check your prediction</summary>

**C.** It kept 37. There are indeed more ways to improve, as A says. But a nudge moves all 387 numbers at once. So the whole step is over four times as long as with 21, and it overshoots more often. It is also judged as a whole, so its good moves are thrown out with the bad ones.

</details>

This is how the two networks end after 10,000 iterations, with the number of right answers out of 300 in brackets:

| Final loss | 21 parameters | 387 parameters |
|---|:---:|:---:|
| The walk, the run of Section 3 and its wide twin | 1.0435 (122) | 1.0730 (129) |
| The walk, 20 other streams of nudges | 1.0321 to 1.0793 | 1.0442 to 1.0666 |
| Gradient descent, $\alpha = 1$ | 1.0776 (115) | 0.8737 (194) |
| Gradient descent, $\alpha = 0.1$ | 1.0797 (113) | 1.0226 (133) |

![A dot chart of the final loss on the spiral after 10,000 iterations from one start, on an axis from 0.85 to 1.10 with a dotted line at ln 3, 1.0986. With 21 parameters, random selection's best draw is 1.0981; random perturbation ends at 1.0435 in the printed run and between 1.0321 and 1.0793 in 20 other streams of nudges, median 1.0684; gradient descent ends at 1.0776 with a learning rate of 1 and 1.0797 with 0.1. With 387 parameters, the walk ends at 1.0730 and between 1.0442 and 1.0666, median 1.0595, while gradient descent ends at 0.8737 and 1.0226.](diagrams/01-strategies-compared.svg)

*Each short tick is one stream of the walk, and the dot is the run that the script prints. Above, gradient descent lies among the ticks or just beside them. Below, it leaves them behind at both learning rates.*

Eighteen times as many parameters lowered the final loss of gradient descent by 0.2039 at $\alpha = 1$, and by 0.0571 at $\alpha = 0.1$. The median of the walk moved from 1.0684 to 1.0595, which is less than the spread between its own runs. Not one of its 20 streams came below gradient descent.

Were the nudges simply too big for the wide network? We tried 0.02, 0.01 and 0.005 as well, in two runs each. The walk then kept more of them, up to about a thousand, and did a little better at best. It still ended above 1.03 every time.

> **Tip.** Say how you scored. The walk undoes every bad step, so its last loss is also its lowest. Gradient descent keeps every step. On the wide network with $\alpha = 1$, it touched 0.8343 at step 7,874 and ended at 0.8737. We compare final losses, which is the stricter choice for gradient descent.

That run bounced a lot: the loss rose on 4,628 of its 10,000 steps. With $\alpha = 0.1$ it never rose, and yet it got less far, to 1.0226.

### Why it gets worse with size

For random selection, a small thought experiment shows the price. Suppose that a good network needed nothing more than each parameter to land in the correct half of its range. One draw then succeeds with probability $(1/2)^{21}$, which is 1 in 2,097,152. With 387 parameters it is $(1/2)^{387}$, about $3 \times 10^{-117}$. Under this assumption, each added parameter doubles the number of draws that you need, and no budget keeps up with that.

The walk does better, because it keeps what it has gained. But it still learns one fact per forward pass, better or worse, about one random direction. A network with millions of parameters has millions of directions to ask about. We want to know the way down *before* we take the step, and for that we need calculus.

## 5. The gradient: the missing piece

Back at the desk, imagine a second display. For each slider it says whether pushing it up a little would make the sound better or worse, and by how much. This display is the **gradient**.

Write $\theta_1, \theta_2, \dots, \theta_{21}$ for the 21 parameters, weights and biases alike, and $L$ for the loss. The gradient is the vector

$$\nabla L = \left(\frac{\partial L}{\partial \theta_1},\ \frac{\partial L}{\partial \theta_2},\ \dots,\ \frac{\partial L}{\partial \theta_{21}}\right).$$

Each component is a **partial derivative**. It says how fast the loss changes when that one parameter grows and the others are held still, so it is the slope for that parameter. [Post 10](nn-010) builds both ideas from zero. Here we need two facts:

- **$\nabla L$ points in the direction of steepest ascent.** The loss rises fastest if every parameter moves in proportion to its own slope.
- **$-\nabla L$ therefore points in the direction of steepest descent.** No other direction lowers the loss faster for a small enough step, as long as the slopes are not all zero.

**Gradient descent** repeats one small step in that direction. Its update rule is

$$\theta \leftarrow \theta - \alpha \, \nabla L$$

where $\theta$ stands for all the parameters at once, the arrow means "is replaced by", and $\alpha$ is the learning rate. For a single parameter the rule reads $\theta_i \leftarrow \theta_i - \alpha \, \partial L / \partial \theta_i$.

> **Watch out.** "Subtract the gradient" does not mean that one number is subtracted from everything. $\nabla L$ has one component for each parameter, and each parameter moves by its own. Our 21 parameters get 21 steps of their own, and some can go up while others go down.

One forward pass told the walk a single fact. The gradient gives the slope for all 21 parameters, or for all 387, and one forward and one backward pass are enough to compute it. The algorithm for the backward pass is called **backpropagation**, and posts 12 to 21 derive it.

> **Good to know.** The idea of stepping downhill is older than neural networks. Cauchy described it in 1847, as a way to solve systems of equations. Rumelhart, Hinton, and Williams (1986) combined it with backpropagation, and showed that a network can train its hidden layers this way.

### 5.1. One parameter, by hand

We can try the rule without any of that machinery. Take a loss with a single parameter, $f(w) = w^2$. Its lowest point is at $w = 0$, and its slope at $w$ is $2w$, which post 10 derives.

Start at $w = 5$. The loss is 25 and the slope is 10. With $\alpha = 0.1$, the rule gives $w \leftarrow 5 - 0.1 \cdot 10 = 4$, and the loss falls to 16. The slope was positive, so the step went the other way.

> **Watch out.** Write a plus sign by accident, and the same rule climbs. The loss goes from 25 to 36, 51.84 and 74.65. If your loss rises from the first step on, even with a small learning rate, check the sign first.

[`learning_rate_1d.py`](codebox) takes 100 steps with each of five learning rates:

```text
learning rate   1 step      2 steps     3 steps     100 steps
0.001           4.99        4.98        4.97        4.093
0.01            4.9         4.802       4.706       0.6631
0.1             4           3.2         2.56        1.019e-09
1.0             -5          5           -5          5
10.0            -95         1805        -3.43e+04   3.753e+128
```

One line of algebra explains all five rows. The slope is $2w$, so a step replaces $w$ by

$$w - \alpha \cdot 2w = (1 - 2\alpha)\,w$$

and 100 steps multiply the starting value by $(1 - 2\alpha)^{100}$. Everything depends on this factor:

- **$\alpha = 0.001$ gives 0.998.** The direction is right, but training **crawls**. After 100 steps, $w$ is still 4.093.
- **$\alpha = 0.1$ gives 0.8.** After 100 steps $w$ is about $10^{-9}$, which is as good as the minimum.
- **$\alpha = 1$ gives $-1$.** Each step lands at the mirror image on the other side of the valley. $w$ **oscillates** between 5 and $-5$ for ever, and the loss stays at 25.
- **$\alpha = 10$ gives $-19$.** Each step overshoots by more than the last, and $w$ **diverges**.

![Four charts of f(w) = w squared for w from minus 6 to 6, each with the start at w = 5 and the first steps of gradient descent as dots joined by straight jumps, and w after 100 steps as a ring. With a learning rate of 0.001 the dots 5, 4.99, 4.98 and 4.97 sit on top of one another, as a note beside them says, and the ring sits at 4.093. With 0.1 the dots step down the right side, 5, 4, 3.2, 2.56, and the ring is at the minimum. With 1 the jumps run between 5 and minus 5 at a loss of 25. With 10 the first jump leaves the chart, labelled to w = minus 95.](diagrams/03-learning-rate.svg)

*The same rule and the same start. Only the learning rate differs.*

On this loss, the rule converges when $|1 - 2\alpha| < 1$, so for every $\alpha$ between 0 and 1. Is 0.1 then a safe choice in general?

> **Predict first.** We make the valley ten times as steep: $f(w) = 10w^2$, with slope $20w$. We start at $w = 5$ again, with $\alpha = 0.1$. What does $w$ do?
>
> - **A.** It goes to 0 as before, because the learning rate has not changed
> - **B.** It goes to 0 faster, because the slopes are ten times as large
> - **C.** It never gets any closer to 0

<details>
<summary>Check your prediction</summary>

**C.** A step gives $w - 0.1 \cdot 20w = -w$. So $w$ jumps between 5 and $-5$ for ever, as $\alpha = 1$ did in the gentler valley. The steeper slope does make the steps larger, as B says, and here it makes them too large. A learning rate is only good or bad for a given steepness.

</details>

A real loss surface has different steepness in different places and directions, so it has no single threshold like this one. The behaviours carry over, though. On our spiral network, $\alpha = 1$ bounced, and on the wide one $\alpha = 0.1$ went down steadily and slowly.

> **Tip.** Do not set the learning rate by intuition. In Section 4, the rate that bounced ended lower than the rate that never did. Try several values, or start from a known default. For Adam, an optimiser of [post 27](nn-027), that is usually 0.001.

## 6. What gradient descent is *not*

It sees the way down, and that is easily taken for more than it is.

- **It is no guarantee of the lowest point.** It walks downhill from where it starts, and slows down where the ground gets flat. That can be near a **local minimum**, which is lower than everything close by and not the lowest overall. It can also be near a **saddle point**, where the loss rises in some directions and falls in others. With many parameters, saddle points are thought to be far more common than local minima (Goodfellow, Bengio, and Courville, 2016). The momentum of [post 24](nn-024) is one way to keep moving there.
- **It is not free.** Every step needs a backward pass. That costs about as much as the forward pass, and not 21 or 387 times as much, which is why the method is affordable at all. Still, 10,000 iterations of gradient descent are more work than 10,000 of the walk.
- **It is not a descent on every step.** The name describes the direction, and not the outcome. With $\alpha = 1$, the loss rose on more than four steps in ten on both networks.
- **It cannot follow the accuracy.** The rule needs a loss that changes smoothly with the parameters. Accuracy stays flat and then jumps, so its slope is zero almost everywhere. That is why post 08 built the cross-entropy. And a low training loss is still no promise for new data, which is the subject of [post 28](nn-028).
- **It is not the final version.** Here every step uses all 300 points. Using a random part of them, the mini-batch of [post 32](nn-032), is what the word *stochastic* in stochastic gradient descent refers to. Momentum and Adam change how the step is made, and they start from the same gradient.

> **Find the mistake.** A colleague prints the 21 slopes and finds that one of them is exactly 0. "So the loss does not depend on this weight," says the colleague. "I can set it to whatever I like." What is wrong with that?

<details>
<summary>Show the mistake</summary>

**A slope describes only the ground under your feet.** It says that a *tiny* change of this weight, with all the others held still, leaves the loss about where it is. For large changes it promises nothing. Our $f(w) = w^2$ has slope 0 at $w = 0$, and at $w = 5$ its loss is 25. The slope can also become different from 0 as soon as the other 20 parameters have moved.

</details>

What if you cannot write the gradient down? Then you can estimate it: nudge one parameter at a time, and measure how the loss changes. Post 10 defines this estimate. It takes at least one forward pass per parameter for every step, so this series uses it only to check the gradients that backpropagation computes.

## 7. Why this post comes before the calculus

Many introductions start with the calculus and arrive at gradient descent chapters later. We go the other way round, so that you know what the slopes are for. This is where the missing parts come from:

| Posts | Topic | What it adds |
|:---:|---|---|
| [10](nn-010) | Derivatives and partial derivatives | the language of slopes |
| [11](nn-011) | The chain rule | the rule for slopes through a chain of functions |
| 12 to 15 | Backpropagation, derived | the gradient of the loss for every layer's inputs and weights |
| 16 to 21 | Backpropagation, coded | a `backward` method on every class |
| 22 to 27 | Optimisers | better steps: gradient descent, decay, momentum, AdaGrad, RMSProp, Adam |

By the end of [post 27](nn-027), the spiral classifier is a trained network.

## 8. Make it run: four scripts

| Script | What it shows |
|---|---|
| [`random_selection.py`](codebox) | the 10,000 draws of Section 2, and the two wider searches |
| [`random_perturbation.py`](codebox) | the walk on the easy data, and on the spiral with 21 and 387 parameters |
| [`gradient_descent_preview.py`](codebox) | gradient descent on both networks, at both learning rates |
| [`learning_rate_1d.py`](codebox) | the parabola of Section 5.1 |

The last one takes less than a second. The others take between 5 and 15 seconds on an idle laptop CPU, and print the same on every run. All runs on the spiral start from the same data and the same parameters, which we did not vary. Longer jobs gave the 100,000 draws, the 100,000 iterations, the 20 streams, the smaller nudges and the run without copies.

The gradient in `gradient_descent_preview.py` is computed by nine lines that we have not derived yet. They come from posts [16](nn-016), [17](nn-017) and [19](nn-019), and post 22 builds the same loop from classes.

<details>
<summary>Show the output of random_perturbation.py</summary>

```text
three side-by-side clusters (vertical_data), 3 hidden neurons
  two vertical cuts halfway between the cluster centres: 277 of 300 correct
  21 parameters
  start: loss 1.0986, 26 of 300 correct
  after     100 iterations: loss 0.9883, 200 of 300 correct
  after   1,000 iterations: loss 0.2034, 277 of 300 correct
  after  10,000 iterations: loss 0.1714, 279 of 300 correct
  kept 374 of 10,000 nudges, the last at iteration 7,607
  every rejected nudge is undone, so the final loss is also the lowest loss seen
spiral, 3 hidden neurons
  21 parameters
  start: loss 1.0986, 102 of 300 correct
  after     100 iterations: loss 1.0872, 121 of 300 correct
  after   1,000 iterations: loss 1.0746, 132 of 300 correct
  after  10,000 iterations: loss 1.0435, 122 of 300 correct
  kept 147 of 10,000 nudges, the last at iteration 9,544
  every rejected nudge is undone, so the final loss is also the lowest loss seen
spiral, 64 hidden neurons
  387 parameters
  start: loss 1.0986, 108 of 300 correct
  after     100 iterations: loss 1.0857, 114 of 300 correct
  after   1,000 iterations: loss 1.0789, 118 of 300 correct
  after  10,000 iterations: loss 1.0730, 129 of 300 correct
  kept 37 of 10,000 nudges, the last at iteration 6,489
  every rejected nudge is undone, so the final loss is also the lowest loss seen
```

</details>

<details>
<summary>Show the output of gradient_descent_preview.py</summary>

```text
spiral, 3 hidden neurons (21 parameters), learning rate 1.0
  after       0 steps: loss 1.0986, 102 of 300 correct
  after     100 steps: loss 1.0982, 114 of 300 correct
  after   1,000 steps: loss 1.0797, 113 of 300 correct
  after  10,000 steps: loss 1.0776, 115 of 300 correct
  lowest loss on the way: 1.0712, at step 3,851
  the loss went up on 4,363 of 10,000 steps
spiral, 3 hidden neurons (21 parameters), learning rate 0.1
  after       0 steps: loss 1.0986, 102 of 300 correct
  after     100 steps: loss 1.0986, 112 of 300 correct
  after   1,000 steps: loss 1.0982, 115 of 300 correct
  after  10,000 steps: loss 1.0797, 113 of 300 correct
  lowest loss on the way: 1.0797, at step 9,999
  the loss went up on 923 of 10,000 steps
spiral, 64 hidden neurons (387 parameters), learning rate 1.0
  after       0 steps: loss 1.0986, 108 of 300 correct
  after     100 steps: loss 1.0869, 120 of 300 correct
  after   1,000 steps: loss 1.0623, 120 of 300 correct
  after  10,000 steps: loss 0.8737, 194 of 300 correct
  lowest loss on the way: 0.8343, at step 7,874
  the loss went up on 4,628 of 10,000 steps
spiral, 64 hidden neurons (387 parameters), learning rate 0.1
  after       0 steps: loss 1.0986, 108 of 300 correct
  after     100 steps: loss 1.0985, 127 of 300 correct
  after   1,000 steps: loss 1.0867, 119 of 300 correct
  after  10,000 steps: loss 1.0226, 133 of 300 correct
  lowest loss on the way: 1.0226, at step 10,000
  the loss went up on 0 of 10,000 steps
```

</details>

<details>
<summary>Show the output of the longer jobs</summary>

The walk with 20 other streams of nudges:

```text
spiral, 3 hidden neurons, 20 streams of nudges, 10,000 iterations each
  final loss: lowest 1.0321, median 1.0684, highest 1.0793
  below gradient descent at learning rate 1 (1.0776): 16 of 20 streams
  below gradient descent at learning rate 0.1 (1.0797): 20 of 20 streams
spiral, 64 hidden neurons, 20 streams of nudges, 10,000 iterations each
  final loss: lowest 1.0442, median 1.0595, highest 1.0666
  below gradient descent at learning rate 1 (0.8737): 0 of 20 streams
  below gradient descent at learning rate 0.1 (1.0226): 0 of 20 streams
```

The last lines of the two long runs on 21 parameters, first the walk, then gradient descent at $\alpha = 0.1$:

```text
  after 100,000 iterations: loss 1.0403, 125 of 300 correct
  kept 174 of 100,000 nudges, the last at iteration 97,719
```

```text
  after 100,000 steps: loss 1.0049, 137 of 300 correct
  lowest loss on the way: 1.0049, at step 96,997
  the loss went up on 25,028 of 100,000 steps
```

</details>

## Case file: a hundred and sixty batches

The coffee roastery below is invented, and so are its numbers. The rules that you need come from this post.

A small roastery has a new roaster with twelve settings: gas, air flow, drum speed, and so on, at several moments of the roast. A tasting panel gives each batch a number of fault points, and 0 would be perfect. The panel is reliable: the same recipe gets the same score, give or take one point. Last season the team nudged all twelve settings at random, tasted, and kept the change if it helped. In 150 batches, six changes were kept.

This season there are new beans and enough of them for 160 trial batches. You suggest following the slopes instead. "Nice," says the master roaster, "but nobody can differentiate a roaster."

> **Case question 1.** You estimate the slopes by nudging one setting at a time. None of the old scores counts for the new beans. How many batches do you need, at the least, for one slope per setting?
>
> - **A.** 13
> - **B.** 4,096
> - **C.** 1

<details>
<summary>Check your answer</summary>

**A.** One batch with the present recipe, and one for each of the twelve settings with only that one changed. Answer B would try every combination of up and down, $2^{12}$ of them, and slopes do not need that. A single batch, as in C, says how good one recipe is and nothing about directions. A network gets all its slopes from one forward and one backward pass. A roaster has no backward pass, so you pay for each setting.

</details>

You start at 60 fault points and update the recipe seven times. After each update, the panel gives these scores: 41, 27, 35, 26, 36, 27, 35.

> **Case question 2.** What do you try first?
>
> - **A.** Turn the sign of the update round, because the score keeps rising
> - **B.** Take smaller steps
> - **C.** Go back to random nudges, because the slopes no longer help

<details>
<summary>Check your answer</summary>

**B.** The score fell quickly and now jumps up and down by eight to ten points, far more than the panel's one point. That looks like steps that overshoot the bottom of a valley, as with the large learning rate in Section 5.1. With the wrong sign, the score would have climbed from the start, and it came down from 60. And C gives up the information that brought you here.

</details>

<details>
<summary>Close the case</summary>

Seven updates of 13 batches and the last tasting make 92, so 68 are left, enough for five more updates with smaller steps. Keep the recipe that scored 26, whatever comes next. And do not promise that slopes beat nudges: twelve settings are few, and on our 21 parameters the blind walk kept up. To find out, both methods would have to start from the same recipe with the same number of batches, and more than once.

</details>

## Common pitfalls

A last look at the traps, each of which you have now met:

1. Judging a method by one run, with one network, one step size and one budget.
2. Comparing the last loss of one method with the best loss of another.
3. Saving the best parameters without `.copy()`, so that the revert does nothing.
4. Adding the gradient instead of subtracting it.
5. Setting the learning rate by intuition, or taking it over to a loss with another steepness.
6. Asking the rule to minimise something without a useful slope, such as the accuracy.

## Further reading

- Cauchy, A.-L., *["Méthode générale pour la résolution des systèmes d'équations simultanées"](https://cs.uwaterloo.ca/~y328yu/classics/cauchy-fr.pdf)* (Comptes rendus de l'Académie des sciences, 1847). The method, on three pages.
- Goodfellow, I., Bengio, Y., and Courville, A., *[Deep Learning](https://www.deeplearningbook.org/contents/numerical.html)*, [chapter 4, *Numerical Computation*](https://www.deeplearningbook.org/contents/numerical.html) and [chapter 8, *Optimization for Training Deep Models*](https://www.deeplearningbook.org/contents/optimization.html) (MIT Press, 2016). Gradient descent, local minima and saddle points.
- Kinsley, H. and Kukieła, D., *[Neural Networks from Scratch in Python](https://nnfs.io/)*, chapter 6 (2020). The two random strategies and the `vertical_data` example come from this chapter.
- Rumelhart, D., Hinton, G., and Williams, R., *["Learning Representations by Back-Propagating Errors"](https://doi.org/10.1038/323533a0)* (Nature, 1986).
- Ruder, S., *["An Overview of Gradient Descent Optimization Algorithms"](https://arxiv.org/abs/1609.04747)* (arXiv:1609.04747, 2016). The optimisers of posts 22 to 27, side by side.

## What to read next

- **[Post 10 - Derivatives, partial derivatives, and gradients](nn-010):** the calculus behind $\nabla L$, and how to estimate a slope by nudging.
- **[Post 22 - Gradient-descent optimiser](nn-022):** the update rule of this post as an `Optimizer_SGD` class, trained on the spiral with the gradients of posts 12 to 21.
