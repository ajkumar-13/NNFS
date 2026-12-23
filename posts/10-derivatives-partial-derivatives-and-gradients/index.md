# 10 - Derivatives, partial derivatives, and gradients

> **TL;DR.** Gradient descent needs to know, for every parameter, which way the loss falls and how steeply. In this post we build that knowledge from zero: the **derivative**, which is a slope, the **partial derivative**, which is a slope with everything else held still, and the **gradient**, which is all of these slopes in one vector. You need no calculus to start, and we check the rules by measuring. The measuring has a trap of its own, and it catches careful people in particular.

![The parabola f(x) = x squared for x from -3 to 3, with its tangent line drawn at three points: slope -3 at x = -1.5, slope +1 at x = 0.5, and slope +4 at x = 2. A table beside it lists the rule f'(x) = 2x at the three points, -3, 1 and 4, next to the central differences with h = 10 to the -5, -3.000000, 1.000000 and 4.000000.](diagrams/01-derivative-as-slope.svg)

*One curve and three points on it. The straight line that touches the curve at a point is its **tangent**, and the slope of that line is the derivative there. The table compares a rule from [Section 2](#2-derivatives-formally) with a measurement, the **central difference** of [Section 2.5](#25-measuring-a-derivative-finite-differences).*

<details>
<summary>In a hurry? The whole post in one minute</summary>

Reading the full post? Leave this closed, because it gives away the answers.

- **A derivative is the slope of a curve at one point.** It is a rate: multiply it by a small step to estimate the change.
- **Two rules cover every polynomial.** The power rule turns $a x^n$ into $n a x^{n-1}$, and the sum rule works term by term.
- **For a partial derivative, freeze every other variable.** A frozen variable counts as a constant, but its value still matters.
- **The gradient collects all partial derivatives.** It points in the direction of steepest ascent, so training steps the opposite way.
- **You can measure a slope with two function values.** A point on each side of $x$ gives a far smaller error than $x$ and one neighbour.
- **A smaller step is not always better.** In float64, the best step in our test is $10^{-5}$. At $10^{-16}$ the computer reports a slope of 0.

**Have ten minutes?** Read [Section 4](#4-the-gradient) for the gradient, and [Section 6.1](#61-forward-against-central-and-the-sweep-over-the-step-size) for the trap.

</details>

> **Before you start.**
>
> **Prerequisites:** [Post 09 - Introduction to optimisation](nn-009).
>
> **Safe to skip?** Yes, if you can differentiate $5x^3 + 2x$, find both partial derivatives of $x^2 y + 3y$, say what one component of a loss gradient means for one weight, and explain why a finite difference gets worse when its step is made too small.
>
> **After reading, you will be able to:**
>
> - Differentiate any polynomial using the power and sum rules.
> - Compute partial derivatives of a multi-variable function by holding the other variables constant.
> - Read a gradient vector component by component as the sensitivity of the loss to one weight.
> - Check an analytic derivative against a forward or a central finite difference at a sensibly chosen step size.

---

## 1. The question: what is a gradient, and why this calculus specifically?

You are cycling over a mountain pass. A sign at the foot of the climb says 6 percent, which means 6 metres up for every 100 metres forward. For the first kilometre you roll past meadows and wonder what the fuss was about. Two bends later the road rears up, and you can hardly keep the bike moving. And at the top, at the highest point of the day, the road is level.

The sign was correct, and of little use. It gave the average over the whole climb, and your legs care about the slope at one spot. They do not care how high the road is, either.

A **derivative** is the sign that you would like to have: the slope right under your wheel. Training needs the same thing. The update rule of [post 09](nn-009) moves every parameter against its own slope of the loss:

$$\theta \leftarrow \theta - \alpha \, \nabla L$$

Here $\theta$ is all the weights and biases, $\alpha$ is the learning rate, and $\nabla L$ is the **gradient**, with one slope for each parameter. Post 09 left open where the slopes come from. So this post asks: **what exactly is a gradient, and how much calculus do we need for it?**

## 2. Derivatives, formally

How do you get the slope at a single spot, when a slope needs two points? You take a second point nearby, and move it closer and closer.

Let $f(x)$ be a function of one variable. From $x$ we take a small step $h$. The change of the function, divided by $h$, is the average slope over the step, like the sign at the foot of the pass. The **derivative** $f'(x)$ is the value that this quotient approaches as $h$ shrinks to zero:

$$f'(x) = \frac{df}{dx} = \lim_{h \to 0} \frac{f(x + h) - f(x)}{h}$$

$f'(x)$ and $\frac{df}{dx}$ mean the same, and $\lim$ is the **limit**, the value that is approached. In a picture, $f'(x)$ is the slope of the tangent at $x$.

Let's do it once by hand, for $f(x) = x^2$:

$$\frac{(x + h)^2 - x^2}{h} = \frac{2xh + h^2}{h} = 2x + h$$

As $h$ shrinks to zero, only $2x$ is left. So $f'(x) = 2x$. The derivative is itself a function: put in a point, and out comes the slope there. The figure at the top shows three of them.

### 2.1. The power rule

Nobody goes through the limit every time. The same steps work for any power $x^n$ with a whole number $n \geq 1$. Multiply out $(x + h)^n$, and you get $x^n$, then $n$ copies of $x^{n-1} h$, and then terms that contain $h^2$ or higher powers. Subtract $x^n$ and divide by $h$. What remains is $n x^{n-1}$, plus terms that still contain an $h$ and vanish with it. A constant factor $a$ in front stays where it is. This is the **power rule**:

$$\frac{d}{dx}\bigl[a x^n\bigr] = n \cdot a \cdot x^{n-1}$$

In words: bring the exponent down as a factor, and lower the exponent by one.

| $f(x)$ | $f'(x)$ |
|:---:|:---:|
| $c$ (a constant) | $0$ |
| $x$ | $1$ |
| $x^2$ | $2x$ |
| $2x^2$ | $4x$ |
| $x^3$ | $3x^2$ |
| $5x^4$ | $20x^3$ |

The slope of a constant is 0. Adding 100 to a function lifts the whole curve and leaves every slope as it was, like the same road built 100 metres higher.

### 2.2. The sum rule

If a function is a sum, its derivative is the sum of the derivatives:

$$\frac{d}{dx}\bigl[f(x) + g(x)\bigr] = f'(x) + g'(x)$$

The reason is in the quotient again. The change of a sum is the sum of the two changes, so the quotient splits into two. With both rules together, you can differentiate any polynomial, one term at a time. For $f(x) = x^3 + 2x^2 + 6$:

$$f'(x) = 3x^2 + 4x + 0 = 3x^2 + 4x$$

> **Watch out.** The power rule wants a bare variable under the exponent. In $(2x + 1)^2$ there is a whole bracket, and $2(2x + 1)$ is *not* the derivative. Multiply out first: $4x^2 + 4x + 1$ has the derivative $8x + 4$, twice as much. [Post 11](nn-011) has the rule for brackets.

A network needs a few more slopes, such as that of the logarithm. Later posts derive each one where they use it.

### 2.3. Intuition: slope as sensitivity

The sign and the size of a slope are easy to read:

- **Large and positive.** A small increase of $x$ raises $f$ a lot.
- **Large and negative.** $f$ is just as sensitive, but it falls when $x$ grows.
- **Near zero.** Small changes of $x$ hardly matter, *at this point*.

Now let $x$ be a weight $w$ and $f$ the loss, and see what the update rule does in each case:

![The loss L(w) = (w - 1) squared plotted against one weight w, with its tangent at w = 2, w = 1 and w = 0, of slope +2, 0 and -2. Arrows at w = 2 and w = 0 point towards w = 1, where the loss is lowest. Three cards apply the update w gets w minus alpha times dL/dw: at w = 2 it gives 2 minus 2 alpha and w falls, at w = 1 it gives 1 and w stays, and at w = 0 it gives 2 alpha and w rises.](diagrams/02-slope-to-update.svg)

*One rule at three points. The sign of the slope decides which way the weight moves. The size of the slope, times $\alpha$, decides how far.*

### 2.4. What a derivative is *not*

**It is not the change itself.** It is a *rate*. A 12 percent ramp does not lift you by 12 metres, unless you ride 100 metres of it. For a small step $h$, the change is approximately $f'(x) \cdot h$. Take $f(x) = x^3$ at $x = 2$, where the slope is 12:

| Step | Predicted change, $12 \cdot h$ | Actual change |
|:---:|:---:|:---:|
| 0.1 | 1.2 | 1.261 |
| 0.01 | 0.12 | 0.120601 |

The smaller the step, the better the estimate, because the slope has less room to change on the way.

**It is not the value of the function.** $f(x)$ is the height, and $f'(x)$ is the steepness. A loss can be large where its slope is zero, and small where its slope is steep. For $e^x$ the two agree at every point, which will help us with softmax.

**It does not exist everywhere.** At a corner, the slopes from the left and from the right differ. [Section 3.1](#31-worked-examples) meets one.

### 2.5. Measuring a derivative: finite differences

A computer cannot run the limit, but it can stop early: choose a small $h$, calculate $f$ at two points, and take the slope between them. This estimate is called a **finite difference**. It needs no rule, so it is a good way to check one.

The **forward difference** uses $x$ and one point ahead of it:

$$D_{\text{fwd}}(h) = \frac{f(x + h) - f(x)}{h}$$

The **central difference** uses one point on each side of $x$. They are $2h$ apart:

$$D_{\text{cen}}(h) = \frac{f(x + h) - f(x - h)}{2h}$$

How good are they? For $f(x) = x^3$ we can work it out exactly, with

$$(x + h)^3 = x^3 + 3x^2 h + 3x h^2 + h^3, \qquad (x - h)^3 = x^3 - 3x^2 h + 3x h^2 - h^3$$

For the forward difference, subtract $x^3$ and divide by $h$:

$$D_{\text{fwd}}(h) = \frac{3x^2 h + 3x h^2 + h^3}{h} = 3x^2 + 3xh + h^2$$

For the central difference, subtract the second expansion from the first. The terms $x^3$ and $3xh^2$ are the same in both and cancel:

$$D_{\text{cen}}(h) = \frac{6x^2 h + 2h^3}{2h} = 3x^2 + h^2$$

The true slope is $3x^2$, so everything after it is error. For small $h$, the forward error is almost entirely $3xh$, and a step ten times smaller makes it about ten times smaller. The central error $h^2$ becomes a hundred times smaller. At $x = 2$ with $h = 10^{-3}$, where the true slope is 12, the two give 12.006001 and 12.000001.

This is the **truncation error**, because we have cut the limit short. The two orders, $h$ and $h^2$, hold for smooth functions in general. So we prefer the central difference. According to this algebra, we should also make $h$ as small as we can. Remember that until Section 6.

## 3. Partial derivatives

The loss of the network in [post 09](nn-009) has 21 variables, its weights and biases. What is "the slope" now?

Leave the road and stand on a grassy hillside. Towards the north it climbs steeply, and towards the east it hardly rises at all. There is one slope for each direction. So we pick one variable, let it move, and hold all the others still, or **frozen**. The result is a **partial derivative**, written with a round $\partial$ instead of a $d$. It is the definition of [Section 2](#2-derivatives-formally), with the step added to one variable only:

$$\frac{\partial f}{\partial w_k} = \lim_{h \to 0} \frac{f(w_1, \dots, w_k + h, \dots, w_{21}) - f(w_1, \dots, w_k, \dots, w_{21})}{h}$$

There are no new rules to learn. To get $\frac{\partial f}{\partial x}$ of a function $f(x, y, z)$, **treat $y$ and $z$ as constants**, and differentiate with the rules that you have.

### 3.1. Worked examples

**Three variables.** We will keep this function until the end of the post: $f(x, y, z) = 3x^3 z - y^2 + 5z + 2yz$. First, only $x$ moves:

$$\frac{\partial f}{\partial x} = 9x^2 z$$

The last three terms contain no $x$. For $x$ they are constants, like the 6 of Section 2.2, and contribute zero. In the first term, $z$ is a constant *factor* like the 3, so it stays. Next, only $y$ moves, and then only $z$:

$$\frac{\partial f}{\partial y} = -2y + 2z, \qquad \frac{\partial f}{\partial z} = 3x^3 + 5 + 2y$$

Two terms contain $y$, and three contain $z$.

> **Predict first.** At the point $(1, 2, 3)$, the slope along $x$ is $9x^2 z = 27$. What is the slope along $x$ at the point $(1, 2, -3)$?
>
> - **A.** $-27$
> - **B.** 27, because $z$ is frozen and counts as a constant
> - **C.** 0, because $x$ has not changed

<details>
<summary>Check your prediction</summary>

**A.** "Frozen" means that $z$ holds still *while $x$ moves*. Its value still counts, and $9 \cdot 1 \cdot (-3) = -27$. We have walked to another part of the hillside, and there the same direction leads down.

</details>

**The ReLU.** $\text{ReLU}(z) = \max(0, z)$ has a single variable, and a layer applies it to each of its outputs separately. For $z > 0$ it is $z$ itself, with slope 1. For $z < 0$ it is the constant 0, with slope 0:

$$\frac{d}{dz} \text{ReLU}(z) = \begin{cases} 1 & \text{if } z > 0 \\ 0 & \text{if } z \le 0 \end{cases}$$

[Post 17](nn-017) puts this formula into the backward pass. At $z = 0$ exactly, the two sides disagree, and strictly there is no derivative. The code has to return something, and by convention it is 0, as in the major frameworks. The zero on the negative side makes the dead neuron of [post 06](nn-006) possible: if $z$ is negative for every sample, no slope is passed back, and the weights of that neuron stop changing.

### 3.2. Why the variable-freezing trick works

The frozen variables behave like constants because, while the one variable moves, they *are* constants. What is left is an ordinary derivative. So the 21 parameters of our network pose 21 questions about a single variable each, with the other 20 frozen at their current values. Backpropagation (posts 12 to 21) answers them all in one backward pass, because they have much of their work in common.

## 4. The gradient

Write all the partial derivatives into one vector, and you have the **gradient**:

$$\nabla f = \left( \frac{\partial f}{\partial w_1},\ \frac{\partial f}{\partial w_2},\ \dots,\ \frac{\partial f}{\partial w_n} \right)$$

There is one number per variable. For the function of Section 3.1, the three formulas give $(27, 2, 12)$ at the point $(1, 2, 3)$.

In our code, each gradient array has the shape of its parameters. So `dweights` has the shape of `weights`, and the update is a subtraction, entry by entry.

What if several variables move at once? We can walk a little along $x$, then along $y$, then along $z$. For small steps, the changes add up:

$$\text{change in } f \approx 27 \, \Delta x + 2 \, \Delta y + 12 \, \Delta z$$

Here $\Delta x$ is the step along $x$, and so on.

> **Predict first.** From $(1, 2, 3)$ you may take a tiny step in any direction, also at an angle to the axes. How fast can $f$ rise at most, per unit of distance?
>
> - **A.** 27, straight along $x$, because that is the largest slope
> - **B.** About 29.6
> - **C.** 41, because $27 + 2 + 12 = 41$

<details>
<summary>Check your prediction</summary>

**B.** Lean a little from the $x$ axis towards $z$. You lose very little along $x$, and gain part of the 12, so 27 can be beaten. But 41 would need a full step along all three axes, and that is a longer walk, of length $\sqrt{3}$. The best mixture follows the gradient itself, and climbs at $\sqrt{27^2 + 2^2 + 12^2} = \sqrt{877} \approx 29.61$. Section 4.1 shows why.

</details>

![Three panels slice f(x, y, z) = 3 x cubed z minus y squared plus 5z plus 2yz through the point (1, 2, 3), where f = 32, each along one axis with the other two variables frozen. Along x the slice is 9 x cubed plus 23, with slope 9 x squared z = 27 at x = 1; along y it is minus y squared plus 6y plus 24, slope minus 2y plus 2z = 2; along z it is 12z minus 4, slope 3 x cubed plus 5 plus 2y = 12. Arrows carry the three slopes into the gradient (27, 2, 12), whose central differences are 27.00000000, 2.00000000 and 12.00000000 and whose length is the square root of 877, about 29.61.](diagrams/03-partials-to-gradient.svg)

*Three walks through the same point, each along one axis. Each slope becomes one component of the gradient.*

### 4.1. Two properties that matter for training

**The gradient points in the direction of steepest ascent.** Describe a direction by a **unit vector** $\mathbf{u}$, a vector of length 1. If we walk a short distance $t$ along it, the step along axis $k$ is $t u_k$. By the sum above, $f$ changes by about $t$ times the dot product of the gradient and $\mathbf{u}$. So the rate of change per unit of distance, the **directional derivative**, is

$$\nabla f \cdot \mathbf{u} = \|\nabla f\| \, \|\mathbf{u}\| \cos\phi = \|\nabla f\| \cos\phi$$

This is the geometric form of the dot product ([post 02](nn-002), section 2). $\|\nabla f\|$ is the length of the gradient, and $\phi$ is the angle between the gradient and our direction.

Now everything depends on the cosine. Along the gradient it is 1, and the rate is as large as it can be, $\|\nabla f\|$. At right angles it is 0, and we keep our height. In the opposite direction it is $-1$, and $f$ falls as fast as possible. That is the reason for the minus sign in the update rule.

**The length of the gradient says how steep it is.** Where it is zero, the ground is level: at the bottom of a valley, for example, on a summit, or on a saddle point, which rises in some directions and falls in others.

> **Watch out.** A *small* gradient does not mean that the lowest point is near. A long plain that slopes gently has a small gradient all the way along, and gradient descent crosses it in small steps.

### 4.2. Reading a gradient component-by-component

For the network of [post 09](nn-009), $\nabla L$ is a vector of 21 numbers, one for each weight and bias. You read each number like a slope in Section 2.3: the sign says which way to move the parameter, and the size says how sensitive the loss is to it.

Here is the sensitivity in numbers. At $(1, 2, 3)$, we raise one variable of the same function by 0.01 and hold the others still:

| Variable | Component | Predicted change | Actual change |
|:---:|:---:|:---:|:---:|
| $x$ | 27 | 0.27 | 0.2727 |
| $y$ | 2 | 0.02 | 0.0199 |
| $z$ | 12 | 0.12 | 0.1200 |

The same nudge does more than thirteen times as much in $x$ as in $y$.

### 4.3. What the gradient is *not*

- **It is not the value of the function.** From $\nabla L$ alone you cannot tell how large the loss is, only how it reacts to small moves.
- **It does not point to the lowest point.** $-\nabla f$ is the steepest way down *from here*. The bowl $f(x, y) = x^2 + 10y^2$ has its only minimum at the origin. From $(1, 1)$, the way there is $(-1, -1)$, but the negative gradient is $(-2, -20)$, and points almost straight along $y$.
- **It depends on how you write the parameters.** Take $L = (w - 1)^2$ at $w = 2$. The slope is 2. Now write the same loss with a new parameter $u$, where $w = 2u$. At the same point, the slope with respect to $u$ is 4, because each unit of $u$ moves $w$ by two. The loss is the same, and gradient descent will take different steps.
- **It is not free.** The backward pass of posts 12 to 21 costs about as much as a forward pass, up to a small constant factor.

> **Watch out.** Could we measure all the slopes with central differences instead? Each parameter needs two forward passes of its own: 42 per update for 21 parameters, and two million for a million. So use finite differences to *check* a backward pass, and not to replace it.

## 5. Connecting calculus to the network

The three building blocks will turn up in our code:

| In calculus | In the network | In the code |
|---|---|---|
| Derivative $f'(x)$ | the slope of an activation, for ReLU 0 or 1 | `Activation_ReLU.backward` ([post 17](nn-017)) |
| Partial derivative $\partial L / \partial w$ | the sensitivity of the loss to one weight | one entry of `dweights` ([post 16](nn-016)) |
| Gradient $\nabla L$ | all of these together | `dweights` and `dbiases` of every layer, read by the optimisers from [post 22](nn-022) on |

One piece is missing. Between a first-layer weight and the loss lie a ReLU, another dense layer and a softmax. With the rules of this post, you would have to write all of that as one giant expression. The **chain rule** of [post 11](nn-011) avoids it: we combine the small derivatives of the single steps, mostly by multiplying. We do that by hand for one neuron ([post 12](nn-012)) and one layer ([post 13](nn-013)), and leave whole networks to the algorithm.

## 6. Make it run: finite differences against the rules

It is time to check all this by measuring.

<details>
<summary>The three scripts, and what they show</summary>

Each runs in under a second and prints the same on every run. Nothing later in the series imports them.

| Script | What it shows |
|---|---|
| [`finite_differences.py`](codebox) | the two estimates, the search for the best step, and the rules of Section 2 |
| [`partials_and_gradient.py`](codebox) | the examples of Section 3, the gradient, and 10,000 random directions |
| [`what_can_go_wrong.py`](codebox) | the search for the step in `float32`, the corner of ReLU, one loss written in two ways, and the count of 42 |

</details>

The estimates of [Section 2.5](#25-measuring-a-derivative-finite-differences) are one line each:

```python
def forward_difference(f, x, h):
    """Slope of the straight line through (x, f(x)) and (x + h, f(x + h))."""
    return (f(x + h) - f(x)) / h


def central_difference(f, x, h):
    """Slope of the straight line through (x - h, f(x - h)) and (x + h, f(x + h))."""
    return (f(x + h) - f(x - h)) / (2 * h)
```

### 6.1. Forward against central, and the sweep over the step size

We take $x^3$ at $x = 2$ again. With $h = 10^{-3}$, the central difference is about 6,000 times closer to the true 12 than the forward one, as the algebra said. It also said that a smaller step is better. So let's be careful and make it *very* small. Here is the error, the distance from 12, for five of the sixteen steps that [`finite_differences.py`](codebox) tries:

| Step $h$ | Forward error | Central error |
|:---:|:---:|:---:|
| $10^{-3}$ | $6.0 \times 10^{-3}$ | $1.0 \times 10^{-6}$ |
| $10^{-5}$ | $6.0 \times 10^{-5}$ | $2.1 \times 10^{-10}$ |
| $10^{-8}$ | $7.3 \times 10^{-8}$ | $7.3 \times 10^{-8}$ |
| $10^{-12}$ | $1.1 \times 10^{-3}$ | $1.1 \times 10^{-3}$ |
| $10^{-16}$ | 12 | 12 |

At first both errors shrink as promised, by $6h$ and by $h^2$. Then they turn round and grow. In the last row the computer claims that the slope is exactly 0.

![A log-log chart of the error of the forward and the central difference of x cubed at x = 2 against the step h, from 10 to the -16 up to 10 to the -1, in float64. From the right, the forward error falls as 6h and the central error as h squared; then both turn and rise along a dotted line, the rounding estimate 10 to the -15 over h. The best central error is 2.1 times 10 to the -10, at h = 10 to the -5, and the best forward error 7.3 times 10 to the -8, at h = 10 to the -8. At h = 10 to the -16 both estimates return 0, an error of 12.](diagrams/04-step-size-sweep.svg)

*Read it from right to left, as the step gets smaller. Each mark on an axis is a power of ten. First the error falls, and then something else takes over.*

What takes over is **rounding error**. The type `float64`, NumPy's default for decimals, keeps about 16 significant digits. So the computer rounds $x + h$, and then it rounds $f$. Near $x = 2$, the two together can put a value of $f$ off by about $10^{-15}$.

The estimate subtracts two almost equal values. Their leading digits cancel, and the uncertainty stays. Then we divide by a tiny $h$, which makes it large. The rounding error is therefore about $10^{-15}/h$, and at $h = 10^{-12}$ that is $10^{-3}$. At $h = 10^{-16}$, the step is too small to change the number 2 at all, so we subtract two identical values.

So two errors pull in opposite directions, and the best step is near the point where they are equal:

- **Central difference:** $h^2 = 10^{-15}/h$ gives $h = 10^{-5}$.
- **Forward difference:** $6h = 10^{-15}/h$ gives $h \approx 1.3 \times 10^{-8}$.

On our grid, the smallest errors are indeed at $10^{-5}$ and at $10^{-8}$. The best central estimate is 344 times more accurate than the best forward one.

<details>
<summary>Show the script's output for all sixteen steps</summary>

```text
== Section 6.1: the sweep over h in float64 (error = distance from the exact 12)
    h            forward     error            central     error
1e-01    12.610000000000   6.1e-01    12.010000000000   1.0e-02
1e-02    12.060100000000   6.0e-02    12.000100000000   1.0e-04
1e-03    12.006001000000   6.0e-03    12.000000999999   1.0e-06
1e-04    12.000600010023   6.0e-04    12.000000010013   1.0e-08
1e-05    12.000060000261   6.0e-05    12.000000000212   2.1e-10
1e-06    12.000006002211   6.0e-06    12.000000000345   3.5e-10
1e-07    12.000000584322   5.8e-07    11.999999993684   6.3e-09
1e-08    11.999999927070   7.3e-08    11.999999927070   7.3e-08
1e-09    12.000000992884   9.9e-07    12.000000992884   9.9e-07
1e-10    12.000000992884   9.9e-07    12.000000992884   9.9e-07
1e-11    12.000000992884   9.9e-07    12.000000992884   9.9e-07
1e-12    12.001066806988   1.1e-03    12.001066806988   1.1e-03
1e-13    11.990408665952   9.6e-03    11.990408665952   9.6e-03
1e-14    12.256862191862   2.6e-01    12.123635428907   1.2e-01
1e-15    10.658141036402   1.3e+00    11.990408665952   9.6e-03
1e-16     0.000000000000   1.2e+01     0.000000000000   1.2e+01
smallest forward error on this grid: 7.3e-08 at h = 1e-08
smallest central error on this grid: 2.1e-10 at h = 1e-05
the smallest forward error is 344 times the smallest central error
```

</details>

> **Predict first.** The arrays of this series are usually `float32`, which `nnfs.init()` sets ([post 04](nn-004)). A `float32` number keeps only about 7 digits. Where is the best step of the central difference then?
>
> - **A.** At $10^{-5}$ again, with a larger error
> - **B.** At a smaller step, to make up for the missing digits
> - **C.** At a larger step

<details>
<summary>Check your prediction</summary>

**C.** With fewer digits, the rounding error is larger at every step, so it takes over earlier. Near 8 it is about $10^{-6}/h$, and $h^2 = 10^{-6}/h$ gives $h = 10^{-2}$. The script finds the smallest error on its grid there, $8.4 \times 10^{-5}$. At $h = 10^{-5}$ it is $1.6 \times 10^{-2}$. And at $h = 10^{-7}$ the forward difference already returns 0, because `2.0 + 1e-7 == 2.0` in `float32`.

</details>

<details>
<summary>Show the script's output for float32</summary>

```text
== The sweep over h in float32: f(x) = x^3 at x = 2, exact derivative 12
    h        forward     error        central     error
1e-01     12.6099873   6.1e-01     12.0099945   1.0e-02
1e-02     12.0600700   6.0e-02     12.0000839   8.4e-05
1e-03     12.0048513   4.9e-03     11.9998446   1.6e-04
1e-04     11.9876862   1.2e-02     11.9948387   5.2e-03
1e-05     12.0162964   1.6e-02     12.0162964   1.6e-02
1e-06     11.4440918   5.6e-01     11.4440918   5.6e-01
1e-07      0.0000000   1.2e+01      7.1525574   4.8e+00
1e-08      0.0000000   1.2e+01      0.0000000   1.2e+01
smallest forward error on this grid: 4.9e-03 at h = 1e-03
smallest central error on this grid: 8.4e-05 at h = 1e-02
```

</details>

> **Tip.** To check a derivative, use `float64`, a central difference, and a step near $10^{-5}$, as long as the numbers have ordinary sizes. Do it in a program that has not called `nnfs.init()`. After that call, `np.dot` returns `float32` even for `float64` arrays. The gradient check of [post 21](nn-021) follows this recipe. And stay away from corners such as that of ReLU: a measurement across the corner disagrees with a correct derivative.

### 6.2. The rules, checked

With $h = 10^{-5}$, the script checks the polynomials of Section 2 and one more, at $x = 1.5$:

```text
f(x)               rule          central       gap
7 (a constant)     0.00      0.000000000   0.0e+00
x                  1.00      1.000000000   6.6e-12
x^2                3.00      3.000000000   2.0e-11
2x^2               6.00      6.000000000   3.9e-11
x^3                6.75      6.750000000   1.4e-10
5x^4              67.50     67.500000003   3.3e-09
x^3 + 2x^2 + 6    12.75     12.750000000   2.3e-10
5x^3 + 2x         35.75     35.750000001   5.1e-10
(2x + 1)^2        16.00     16.000000000   1.0e-10
```

Every rule agrees with its measurement to within $10^{-8}$. The last row is the bracket of Section 2.2, where the tempting $2(2x + 1)$ would give 8, half of the measured 16.

> **Find the mistake.** "The derivative of $x^2$ is $x^2$ itself," claims a colleague, and offers a proof by measurement. At $x = 2$ the claim says 4, and the central difference says 4.000000. "They agree in every digit." The measurement is right. What is wrong with the proof?

<details>
<summary>Show the mistake</summary>

**One point is not a rule.** The true derivative is $2x$, and it happens to equal $x^2$ at $x = 2$. At $x = 1.5$, the claim gives 2.25, and the measurement gives 3. One point can refute a rule. Agreement at one point is weak evidence, above all at a round number such as 0, 1 or 2. Test several points.

</details>

### 6.3. Partial derivatives and the gradient, checked

To measure a partial derivative, we step along one coordinate and leave the others alone, as in [`partials_and_gradient.py`](codebox):

```python
def numerical_gradient(f, point, h=1e-5):
    """Central difference along each axis in turn, the other coordinates held fixed."""
    point = np.asarray(point, dtype=np.float64)
    grad = np.zeros_like(point)
    for k in range(point.size):
        step = np.zeros_like(point)
        step[k] = h                    # move along axis k only
        grad[k] = (f(point + step) - f(point - step)) / (2 * h)
    return grad
```

For our function at $(1, 2, 3)$, it returns 27, 2 and 12, with a largest gap of $1.1 \times 10^{-9}$ to the rules. Next, we measure how fast $f$ changes per unit of distance in several directions:

```text
along the gradient      29.614186
against the gradient   -29.614186
across the gradient      0.000000
along the x axis        27.000000
10,000 random unit directions: steepest 29.613710, most downhill -29.608534
random directions steeper than the gradient direction: 0
random directions that go uphill: 4973 of 10000
```

None of the 10,000 random directions beats the gradient, and the best of them only comes close. About half of them, 4,973, lead uphill. This is one reason why the random walk of [post 09](nn-009) had to take back so many steps: even a tiny random step is as likely to raise the loss as to lower it. The gradient names the best direction before any step is taken.

## Case file: the cooker in the shed

The cooker below is invented, and so are its numbers. The rules that you need come from this post.

A repair café is building a solar cooker, a curved mirror that gathers sunlight on a black pot. In the shed, a strong lamp plays the sun and holds still. The mirror can be tilted, and the pot should get as hot as possible. After each change, the builder waits until the temperature has settled. The thermometer rounds it to whole degrees.

At a tilt of 30 degrees, the display shows 84 °C. The builder goes to 30.1 degrees, very carefully, and it still shows 84. "The slope is 0," says the builder. "We are at the top."

> **Case question 1.** What does this measurement tell you about the average slope between the two positions?
>
> - **A.** It is 0, because the display did not change
> - **B.** It lies somewhere between $-10$ and $+10$ °C per degree of tilt
> - **C.** It lies between $-1$ and $+1$ °C per degree of tilt, because the display is off by less than a degree

<details>
<summary>Check your answer</summary>

**B.** A display of 84 means anything from 83.5 to 84.5. So the temperature may have changed by almost one degree, up or down. Divided by a step of 0.1, that is a slope of almost 10. Answer C forgets the division: a small step magnifies the rounding, as $10^{-12}$ did in Section 6.1.

</details>

The builder now tries larger steps, and writes down what the display shows:

| Tilt, degrees | 20 | 28 | 30 | 32 | 40 |
|---|:---:|:---:|:---:|:---:|:---:|
| Temperature, °C | 68 | 80 | 84 | 87 | 64 |

The central difference with $h = 10$ gives $(64 - 68)/20 = -0.2$. The one with $h = 2$ gives $(87 - 80)/4 = +1.75$.

> **Case question 2.** The mirror stands at 30 degrees. Which way do you turn it next?
>
> - **A.** Towards a larger tilt
> - **B.** Towards a smaller tilt, because rounding does the least harm at the widest step
> - **C.** Not at all, because the slopes $-0.2$ and $0$ are both close to zero

<details>
<summary>Check your answer</summary>

**A.** It is true that rounding does little harm at $h = 10$, at most 0.05. But the line from 20 to 40 degrees runs straight through a hill and does not notice it. That is truncation error. With $h = 2$, rounding shifts the result by at most 0.25, so it stays clearly positive. The readings on both sides fit: up from 28 to 30, and up again from 30 to 32.

</details>

<details>
<summary>Close the case</summary>

You tilt the mirror a little further, and measure the slope again in the new position, with $h = 2$. This time you step *along* the gradient and not against it, because the pot should get hotter. If the temperature has a single peak, the best tilt lies between 30 and 40 degrees, and the only readings there are at 30.1 and 32. If the café wants to come closer than this, a thermometer with a decimal place will help more than a steadier hand.

</details>

## Common pitfalls

A last look at the traps, each of which you have now met:

1. Using the power rule when the base is a whole bracket and not the bare variable.
2. Taking the height of a curve for its slope, or the slope for the change.
3. Dropping a frozen variable that multiplies the moving one. In a term of its own it goes, and as a factor it stays.
4. Making the step of a finite difference as small as possible, or doing the check in `float32`.
5. Trusting a check at a single point, or right at the corner of a ReLU.

## Further reading

- Goodfellow, I., Bengio, Y., and Courville, A., *[Deep Learning](https://www.deeplearningbook.org/contents/numerical.html)* (MIT Press, 2016). Section 4.3 for derivatives, partial derivatives and steepest descent, and section 11.5 for checking a backward pass with finite differences.
- Kinsley, H. and Kukieła, D., *[Neural Networks from Scratch in Python](https://nnfs.io/)*, chapters 7 and 8 (2020).
- Strang, G., *[Calculus](https://ocw.mit.edu/courses/res-18-001-calculus-fall-2023/)* (Wellesley-Cambridge). A full textbook, free to read. Partial derivatives and the gradient have their own chapter.

## What to read next

- **[Post 11 - The chain rule](nn-011):** the rule for functions inside functions, and the engine behind backpropagation.
- **[Post 21 - Coding the full backpropagation](nn-021):** the central difference returns, and tests a complete backward pass.
