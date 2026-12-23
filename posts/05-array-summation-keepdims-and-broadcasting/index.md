# 05 - Array summation, keepdims, and broadcasting

> **TL;DR.** NumPy can add up a table in two directions, and it can combine two arrays of different shapes. Both are handy, and a neural network does both all the time. Put them together carelessly, and you get a program that runs, prints sensible numbers, and is wrong. In this post we learn the few rules behind it, and find out when NumPy warns you and when it keeps quiet.

![The 3 by 3 array a holding 1 to 9, with axis 0 running down its rows and axis 1 across its columns. With keepdims=True the column sums 12, 15, 18 sit under the columns as a row of shape (1, 3), and the row sums 6, 15, 24 sit beside the rows as a column of shape (3, 1). Without keepdims, np.sum(a, axis=0) gives 12, 15, 18 and np.sum(a, axis=1) gives 6, 15, 24, both drawn as flat, low strips with the same shape (3,), and np.sum(a) gives the scalar 45 with shape (), drawn as a bare number.](diagrams/01-axis-summation.svg)

*One table, added up in different ways. An **axis** is a direction in which an array is counted: axis 0 goes down the rows, and axis 1 goes across the columns. The green numbers in brackets are the shapes of the results.*

<details>
<summary>In a hurry? The whole post in one minute</summary>

Reading the full post? Leave this closed, because it gives away the answers.

- **The axis you name is the axis that disappears.** `np.sum(a, axis=0)` leaves one sum per column, and `np.sum(a, axis=1)` leaves one per row.
- **`keepdims=True` keeps that axis, at size 1.** Row sums then form a column of shape `(N, 1)`, which still lines up with the rows.
- **Broadcasting compares two shapes from the right.** Missing sizes count as 1, a 1 stretches, and any other mismatch is an error.
- **A flat `(n,)` array acts as a row against a table, never as a column.** So row sums without `keepdims` meet the columns.
- **On a square table that mistake is silent.** With 4 rows and 3 columns it raises an error. With 3 and 3 it returns wrong numbers.
- **A layer's biases are broadcast.** A `(1, 3)` row is added to all 300 rows of a `(300, 3)` output.

**Have ten minutes?** Read [Section 3](#3-keepdimstrue-preserving-the-reduced-axis) for the silent bug, and [Section 4](#4-the-broadcasting-rules) for the rules.

</details>

> **Before you start.**
>
> **Prerequisites:** [Post 02 - NumPy and the dot product](nn-002).
>
> **Safe to skip?** Yes, if you can give the shape of `np.sum(a, axis=1, keepdims=True)` for a `(3, 4)` array, decide without running code whether `(5, 3)` and `(5,)` broadcast, and say why `a - np.max(a, axis=1)` is wrong for a square `a`.
>
> **After reading, you will be able to:**
>
> - Predict the shape of np.sum(a, axis=k, keepdims=...) for any 2-D array a.
> - Decide from two shapes alone whether they broadcast, and give the shape of the result.
> - Spot the silent bug where a 1-D (n,) array broadcasts as a row when a column was intended.
> - Trace how a (1, n) bias row is broadcast across the N rows of a layer's output in a forward pass.

---

## 1. The question: what do `axis` and `keepdims` do, and which shapes combine?

A school has collected money for a new minibus. Three tins stood in three places for three days, and now the coins have been counted, in euros:

| | Gate | Gym | Canteen |
|---|:---:|:---:|:---:|
| Friday | 10 | 20 | 30 |
| Saturday | 40 | 50 | 60 |
| Sunday | 70 | 80 | 90 |

Somebody adds them up, writes *60, 150, 240* on a slip of paper, and goes home. Are these the totals of the three days, or of the three tins? The slip does not say.

The treasurer guesses tins, and praises the gym for its 150 euros. That happens to be right, because the gym tin took as much as Saturday did. Then the people at the gate, whose tin took 120 euros, are told that it was 60.

A treasurer with the table at hand can add up again. A program that is handed three numbers will not. It uses them wherever they fit. So this post has two questions:

- **What do `axis` and `keepdims` do to the shape of a reduction?** A **reduction** is an operation such as `np.sum`, `np.max` or `np.mean` that turns many numbers into fewer.
- **Which shapes will NumPy combine entry by entry, and what does it do when they differ?** The mechanism is called **broadcasting**.

Later posts often reduce a table and then use the result on that very table. There the slip of paper becomes dangerous.

> **Good to know.** These ideas are older than NumPy, which in 2005 united two earlier Python packages, Numeric and Numarray. Its design was informed by older languages such as APL, whose notation Iverson published in 1962. PyTorch, TensorFlow and JAX often mimic NumPy's interface (Harris et al., 2020), so the shape rules carry over, even where an argument has another name.

## 2. Array summation with `axis`

Here is the collection as an array, in tens of euros. The code of this section and the next is in [`axis_keepdims.py`](codebox).

```python
import numpy as np

a = np.array([[1, 2, 3],
              [4, 5, 6],
              [7, 8, 9]])
```

### 2.1. No `axis`: flatten everything

```python
print(np.sum(a))             # 45
print(np.sum(a, axis=None))  # 45 (same thing)
```

This is what the whole collection brought in. The result is a **scalar**, a single number, and its shape is the empty tuple `()`.

### 2.2. `axis=0`: collapse rows, sum each column

```python
print(np.sum(a, axis=0))     # [12 15 18]
```

Each entry is the sum of one column: $1 + 4 + 7 = 12$, and so on. These are the totals of the tins. The three days have been added together, and the result has shape `(3,)`.

### 2.3. `axis=1`: collapse columns, sum each row

```python
print(np.sum(a, axis=1))     # [ 6 15 24]
```

Now each entry is the sum of one row: $1 + 2 + 3 = 6$, and so on. These are the totals of the days, the numbers on the slip. The shape is again `(3,)`.

### 2.4. The mnemonic that survives every dimension

People say that `axis=0` "sums the rows". That can mean two things: one sum for each row, or all rows added into one. So say what disappears instead:

**The axis named in the call is the axis that disappears.**

Axis 0 counts the days. Name it, and the days are gone, with one number left per tin. The rule holds for any number of axes. You can also count them from the end: `axis=-1` is the last axis. An axis that does not exist is an error, `AxisError: axis 2 is out of bounds for array of dimension 2`.

> **Predict first.** Another school has collected in 4 different years, each time on 2 days with 3 tins. The amounts are in an array `b` of shape `(4, 2, 3)`: year, day, tin. What does `np.sum(b, axis=0)` tell you?
>
> - **A.** What the school collected in each year
> - **B.** What each tin took on each day, over all four years together
> - **C.** What each tin took over all years and days

<details>
<summary>Check your prediction</summary>

**B.** Axis 0 counts the years, so the years disappear. Shape `(2, 3)` is left: one number for each day and tin. Answer A keeps the axis that was named, which is an easy mix-up. For the totals of the years you name the *other* two, `axis=(1, 2)`.

</details>

### 2.5. What is *not* obvious about the result

Look again at the two results, `[12 15 18]` and `[6 15 24]`. One holds tins and the other holds days, and both have shape `(3,)`. Nothing in the array records which axis is gone. This is our slip of paper.

A flat `(3,)` array has one axis. It is neither a row of shape `(1, 3)` nor a column of shape `(3, 1)`, which have two.

> **Watch out.** Printing hardly shows the difference. The flat array prints as `[12 15 18]`, and the row as `[[12 15 18]]`. One extra pair of brackets is easy to miss, so look at `.shape`.

## 3. `keepdims=True`: preserving the reduced axis

What if the day totals had been written beside the rows of the table, and the tin totals under its columns? Then no one could mix them up. `keepdims=True` does this. The reduced axis is not dropped, but kept with size 1:

```python
print(np.sum(a, axis=0, keepdims=True))     # one row:    shape (1, 3)
print(np.sum(a, axis=1, keepdims=True))     # one column: shape (3, 1)
```

```text
[[12 15 18]]
[[ 6]
 [15]
 [24]]
```

The left half of the figure at the top draws both. The numbers are the same as before and there are still three of them, so leaving out `keepdims` saves nothing. `np.mean`, `np.max` and `np.std` take the same two arguments and behave the same way.

### 3.1. The silent-bug example: per-row max subtraction

The softmax, which turns the outputs of a layer into probabilities ([post 06](nn-006)), begins like this: find the largest value of each row, and subtract it from every entry of *that* row. For our `a`, each row should become `[-2 -1 0]`. Somebody writes it without `keepdims`:

```python
max_vals = np.max(a, axis=1)        # [3 6 9], shape (3,)
print(a - max_vals)
```

> **Predict first.** `a` has shape `(3, 3)` and `max_vals` has shape `(3,)`. What does the first row of the output show? Remember what happened to biases of shape `(3,)` in post 02.
>
> - **A.** Nothing, because the shapes differ and NumPy raises an error
> - **B.** `[-2 -1 0]`, because there is one maximum for each row
> - **C.** `[-2 -4 -6]`

<details>
<summary>Check your prediction</summary>

**C.** The biases of post 02 were added to every row, with one bias for each *column*. The three maxima are treated in the same way: 3 goes to column 0, 6 to column 1, and 9 to column 2. So the first row is $1 - 3$, $2 - 6$, $3 - 9$. NumPy does not know that the three numbers came from rows.

</details>

![Two rows, each the 3 by 3 array a minus max_vals as broadcast equals the result. Without keepdims, max_vals is 3, 6, 9 with shape (3,), repeated down the rows, so column j loses the maximum of row j; the result rows are -2 -4 -6, then 1 -1 -3, then 4 2 0, and no error is raised. With keepdims=True, max_vals is a column of shape (3, 1), repeated across the columns, and every row of the result is -2, -1, 0. A key under the middle column marks the filled cells as the values max_vals holds.](diagrams/02-max-subtraction.svg)

*The middle table shows `max_vals` as NumPy uses it. Above, each maximum has landed in a column. Below, it stays in its row.*

The repair is one argument:

```python
max_vals = np.max(a, axis=1, keepdims=True)  # a column, shape (3, 1)
print(a - max_vals)
```

```text
[[-2 -1  0]
 [-2 -1  0]
 [-2 -1  0]]
```

### 3.2. When the mistake is silent and when it is loud

Our example is silent because `a` is square: three maxima happen to fit three columns. Take an array with 4 rows and 3 columns, and the same line stops:

```text
ValueError: operands could not be broadcast together with shapes (4,3) (4,)
```

That is the better outcome, because you learn of the mistake. The script tries the line without `keepdims` on every shape up to 4 by 4, with a different maximum in each row, and compares it with the correct result:

```text
        1 col   2 cols  3 cols  4 cols
1 row   right   right   right   right
2 rows  wrong   wrong   error   error
3 rows  wrong   error   wrong   error
4 rows  wrong   error   error   wrong
```

NumPy raises an error when the numbers of rows and columns differ and neither is 1. On a square table, and on a single column, it says nothing. A single row has only one maximum, so nothing can go astray. The single column is a different case, which Section 4 explains: there the result even has the wrong shape.

> **Watch out.** The layer output of [post 04](nn-004) has 300 rows and 3 columns, so there the mistake is loud. A quick test with 3 samples and 3 classes is not. Code that has been tried only on a small square example can look finished with the bug still in it.

The wrong numbers look as plausible as the right ones. So check a property that the result must have. If you divide each row by its own sum, for example, each row of the result must add up to 1:

```python
wrong = a / np.sum(a, axis=1)                    # divides column j by the sum of row j
right = a / np.sum(a, axis=1, keepdims=True)     # divides row i by the sum of row i
print(np.round(np.sum(wrong, axis=1), 3))        # [0.425 1.25  2.075]
print(np.round(np.sum(right, axis=1), 3))        # [1. 1. 1.]
```

> **Tip.** NumPy cannot switch broadcasting off for ordinary arithmetic, so check the shape that you meant before you use it: `assert max_vals.shape == (3, 1)`. If a flat `(3,)` array turns up, the program stops at that line and not three functions later.

### 3.3. The rule of thumb

**When you reduce along an axis and then use the result on the original 2-D array, pass `keepdims=True`.**

The flat form is right when the result will not go back to the table, such as one loss per sample that is only averaged afterwards. And `keepdims` settles only one of two things, as the next example shows.

> **Find the mistake.** For each entry, a colleague wants its share of what was collected *on that day*, and writes `a / np.sum(a, axis=0, keepdims=True)`. "It has `keepdims`," says the colleague, "it runs on tables of any shape, and the second row even adds up to 1. So it is correct." What is wrong with that?

<details>
<summary>Show the mistake</summary>

**The wrong axis is named.** `axis=0` removes the days, so each entry is divided by the total of its *tin*. The three rows add up to about 0.383, 1 and 1.617. The second is a coincidence: Saturday brought a third of each tin's total. `keepdims=True` keeps a result lined up with where it came from. Which axis to add up is still your decision. Here it is `axis=1`.

</details>

## 4. The broadcasting rules

So far we have watched NumPy stretch arrays. Now for the rules. Given two shapes, it does this:

1. **Align from the right.** If one shape is shorter, it is filled up with 1s on the left. So `(3,)` next to a table counts as `(1, 3)`.
2. **Check each pair of sizes.** They must be equal, or one of them must be 1. Otherwise NumPy raises a `ValueError`.
3. **Stretch the 1s.** An axis of size 1 acts as if it were repeated until it matches the other one.
4. **Calculate entry by entry,** now that both shapes are the same.

Rule 1 explains the bug of Section 3. The filling happens on the left, so a flat array beside a table becomes a row. To get a column, you have to ask for it, with `keepdims=True` or with `.reshape(-1, 1)`, where `-1` lets NumPy work out the number of rows.

> **Predict first.** An array of shape `(4, 1)` is added to one of shape `(1, 6)`. The two have no size in common, except for the 1s. What comes out?
>
> - **A.** An array of shape `(4, 6)`
> - **B.** A `ValueError`, because 4 and 6 do not match
> - **C.** An array of shape `(4, 1)`, because the left one sets the shape

<details>
<summary>Check your prediction</summary>

**A.** The pairs are 4 with 1, and 1 with 6. Each contains a 1, so both pass. The column stretches to the right, the row stretches down, and every number of one meets every number of the other, as in a multiplication table. Answer B compares 4 with 6, but these two are never aligned with each other.

</details>

![Four small tables, each with one column per aligned axis and rows for the left shape, the right shape and the result. (300, 3) plus (1, 3): the 1 stretches to 300 and the result is (300, 3). (3, 3) plus (3,): the 1-D shape is padded to (1, 3), its 1 stretches, and the result is (3, 3). (3, 1) plus (3,): the 1-D shape is padded to (1, 3), both operands stretch, and the result is (3, 3). (5, 3) plus (5,): the 1-D shape is padded to (1, 5), 3 meets 5 on axis 1 with neither equal to 1, and the result cell reads ValueError. A legend marks a stretched 1, a padded 1, the clash and the result.](diagrams/03-shape-alignment.svg)

*Write the two shapes under each other, lined up on the right, and check column by column.*

| Left | Right | Result | Why |
|---|---|---|---|
| `(3, 3)` | `(3, 1)` | `(3, 3)` | the column stretches across |
| `(3, 3)` | `(1, 3)` | `(3, 3)` | the row stretches down |
| `(3, 3)` | `(3,)` | `(3, 3)` | becomes `(1, 3)`, then as above |
| `(300, 3)` | `(3,)` | `(300, 3)` | the same, with 300 rows |
| `(3, 1)` | `(3,)` | `(3, 3)` | becomes `(1, 3)`, and both stretch |
| `(3, 3)` | `(2, 3)` | error | 3 meets 2 |
| `(3, 3)` | `(3, 2)` | error | 3 meets 2 |
| `(5, 3)` | `(5,)` | error | becomes `(1, 5)`, and 3 meets 5 |

The fifth line deserves a second look. Both arrays hold three numbers, and the result holds nine. [`broadcast_traps.py`](codebox) shows where this hurts. A network with one output returns its predictions as a column of shape `(4, 1)`, and the right answers, called labels, arrive flat, with shape `(4,)`. Subtract them, and you get 16 differences instead of 4: every prediction minus every label.

> **Watch out.** In the script, the mean of the squared differences is then 0.3375. With the labels reshaped to `(4, 1)`, it is 0.0625. An `(N, 1)` array with an `(N,)` array raises no error for any `N`. [Post 34](nn-034) meets this very pair, and reshapes its labels.

### 4.1. What broadcasting is *not*

**It is not matrix multiplication.** `a * a` works entry by entry, and its first row is `[1 4 9]`. The first row of `np.dot(a, a)` is `[30 36 42]`.

**It does not copy the smaller array.** The stretching is only a way of reading the same few numbers again and again. The *result* is a new array of full size, though.

**It does not depend on the order of the two.** `a + b` and `b + a` have the same shape and the same numbers. The order matters for an *in-place* operation such as `+=`, which stores the result in the array on its left. That array must already have the shape of the result.

> **Watch out.** Let `row` have shape `(3,)`. Then `a += row` works, and `row += a` does not: `non-broadcastable output operand with shape (3,) doesn't match the broadcast shape (3,3)`. The result has nine entries, and `row` has room for three.

## 5. Broadcasting in a neural-network forward pass

Now we can explain how the biases get into every row, a step that we have used since post 01. The layer of [post 04](nn-004) computes

```python
out = np.dot(X, W) + b          # X: (300, 2), W: (2, 3), b: (1, 3)
```

The product has shape `(300, 3)`, with one row per sample and one column per neuron. The biases have shape `(1, 3)`. The 3s are equal, and the 1 stretches to 300. So every sample gets the same three biases, and each bias stays in the column of its own neuron.

[`broadcasting.py`](codebox) runs this with random numbers in `X` and `W`. Writing out all 300 rows of biases with `np.tile(b, (300, 1))` gives an identical result. `np.broadcast_to(b, (300, 3))` shows the stretched biases, and they share their memory with the three numbers in `b`.

> **Predict first.** You pass a single sample `x` of shape `(2,)`, not a batch. `np.dot(x, W)` has shape `(3,)`. What is the shape of `np.dot(x, W) + b`, with `b` still `(1, 3)`?
>
> - **A.** `(3,)`, because there is only one sample
> - **B.** `(1, 3)`
> - **C.** `(3, 3)`, as with the predictions and the labels

<details>
<summary>Check your prediction</summary>

**B.** Rule 1 fills `(3,)` up to `(1, 3)`, which is the shape of `b`. Nothing has to stretch, and the result has two axes. Your single sample has become a batch of one. For answer C, one of the two would have to be a column.

</details>

The biases could also be stored flat, as `(3,)`. The forward pass would give the same numbers for a batch. The trouble comes in training: in post 16 the gradient of the biases, the numbers that say how to change them, has shape `(1, 3)`, and subtracting it in place from a `(3,)` array fails, like `row += a` above. With shape `(1, 3)` on both sides, the update works.

The rest of the series uses reductions in three ways:

- **Along a row, and back to the table.** The softmax ([post 06](nn-006)) subtracts the maximum of each row and later divides by the sum of each row. Both use `axis=1, keepdims=True`.
- **Down the batch, and kept as a row.** The gradient of the biases ([post 16](nn-016)) is a sum with `axis=0, keepdims=True`, which has the shape of the biases.
- **Along a row, and left flat.** The loss ([post 08](nn-008)) is one number per sample. It is averaged and never goes back to the table, so it needs no `keepdims`.

> **Good to know.** The same thinking works with more axes. [Batch normalisation](cnn-014) in *Convolutional Neural Networks from Scratch* needs one mean and one standard deviation for each channel of a stack of images. It reduces over every axis except the channels, and reshapes the result so that it fits back.

## 6. The shape diary for reductions and broadcasting

For a table with $N$ rows, the samples, and $F$ columns, the features. The last two columns are for an array `c` of shape `(3, 4)`:

| Call | Result, in general | For `c` | `c - result` |
|---|:---:|:---:|---|
| `np.sum(c)` | `()` | `()` | runs |
| `np.sum(c, axis=0)` | $(F,)$ | `(4,)` | runs, fits the columns |
| `np.sum(c, axis=1)` | $(N,)$ | `(3,)` | **error** here; wrong without an error if $N = F$ or $F = 1$, with more than one row |
| `np.sum(c, axis=0, keepdims=True)` | $(1, F)$ | `(1, 4)` | runs, fits the columns |
| `np.sum(c, axis=1, keepdims=True)` | $(N, 1)$ | `(3, 1)` | runs, fits the rows |

The second line shows that `keepdims` is not always needed. Column sums have one number per column, and there a flat array is what you want. Only the third line is a trap. Without an `axis`, `keepdims=True` keeps both axes, and the shape is `(1, 1)`.

## 7. Make it run: the four rules as one short function

The three scripts, [`axis_keepdims.py`](codebox), [`broadcasting.py`](codebox) and [`broadcast_traps.py`](codebox), need only NumPy and print the same on every run.

If you would rather read the rules as code, `broadcasting.py` has them as a function of two shapes. It agrees with NumPy on the eight pairs of our table. It also agrees on all 1,600 ordered pairs of the 40 shapes with up to 3 axes of size 1, 2 or 3. NumPy refuses 660 of these pairs.

<details>
<summary>Show the function</summary>

```python
def broadcast_shape(left, right):
    """Return the shape NumPy gives two operands of these shapes, or raise ValueError."""
    # Rule 1: left-pad the shorter shape with 1s until both have the same length.
    ndim = max(len(left), len(right))
    left = (1,) * (ndim - len(left)) + tuple(left)
    right = (1,) * (ndim - len(right)) + tuple(right)
    result = []
    for m, n in zip(left, right):
        # Rule 2: two aligned sizes must be equal, or one of them must be 1.
        if m != n and m != 1 and n != 1:
            raise ValueError(f"sizes {m} and {n} differ and neither is 1")
        # Rule 3: a size of 1 stretches to the other size.
        result.append(n if m == 1 else m)
    return tuple(result)
```

</details>

## Case file: Hilltop's extraordinary year

The weather service below is invented, and so are its numbers. The rules that you need come from this post.

A small weather service has twelve rain stations. Its table `rain` has one row per station and one column per month, in millimetres. A program works out how far each month was above or below the *station's own* average. A newspaper has seen the result and calls you: what made Hilltop's year so extraordinary? You have not seen the code, only its summary:

1. The table of differences has shape `(12, 12)`, like the table of rain.
2. The average over all 144 differences is 0.
3. The average over the twelve differences of the station Hilltop is +40 mm.

> **Case question 1.** Which line tells you that the program is wrong?
>
> - **A.** None of them, because the shape fits and the differences cancel out
> - **B.** Line 2, because a year with real weather cannot average exactly 0
> - **C.** Line 3

<details>
<summary>Check your answer</summary>

**C.** Measured from its own average, a station's differences must add up to 0, however wet the year was. So something else was subtracted from Hilltop's rain. Lines 1 and 2 would look like this in a correct summary as well, so they cannot tell the two apart. Answer A trusts exactly these two.

</details>

Now you open the program, and find `rain - np.mean(rain, axis=1)`. Hilltop is the third row, and its average is 100 mm a month. Harbour is the first row, with an average of 40 mm. In March, the third month, Harbour measured 45 mm.

> **Case question 2.** What does the program say about March at Harbour?
>
> - **A.** 55 mm too dry
> - **B.** 5 mm too wet
> - **C.** 55 mm too wet

<details>
<summary>Check your answer</summary>

**A.** The twelve averages arrive flat, so they line up with the months. The third average belongs to Hilltop, and it is subtracted from the third *month* of every station: $45 - 100 = -55$. The truth is B, $45 - 40 = 5$. Harbour was a little wet, and the program calls it a drought.

</details>

<details>
<summary>Close the case</summary>

There is no story for the newspaper. The program gets `keepdims=True`, and a check that the differences of *each station* average 0, up to rounding. The old check on all 144 stays blind: each of the twelve averages is subtracted twelve times, once per month or once per station, so the total comes out the same. And Hilltop's +40 mm was no weather. It is how far its average lies above the average of the whole network, 60 mm. Hilltop is simply a wet place.

</details>

## Common pitfalls

A last look at the traps, each of which you have now met:

1. Using a per-row result on its table without `keepdims=True`, which is silent when the table is square.
2. Expecting a flat `(n,)` array to act as a column.
3. Naming the wrong axis and trusting `keepdims=True` to make up for it.
4. Combining an `(N, 1)` array with an `(N,)` array, which gives `(N, N)` without an error.
5. Writing `+=` with an array on the left that is too small for the result.
6. Trusting a printout, a fitting shape or a grand total, when a check on each row would show the mistake.

## Further reading

- Harris, C. R., et al., *["Array Programming with NumPy"](https://doi.org/10.1038/s41586-020-2649-2)* (Nature, 2020). Arrays, reductions and broadcasting, and the libraries that adopted them.
- Iverson, K. E., *[A Programming Language](https://www.jsoftware.com/papers/APL.htm)* (Wiley, 1962). The notation behind APL.
- Kinsley, H. and Kukieła, D., *[Neural Networks from Scratch in Python](https://nnfs.io/)*, chapter 4 (2020). Uses `axis=1, keepdims=True` in the softmax.
- NumPy documentation, *["Broadcasting"](https://numpy.org/doc/stable/user/basics.broadcasting.html)* (latest). The rules of Section 4 in NumPy's own words.
- NumPy documentation: [`numpy.sum`](https://numpy.org/doc/stable/reference/generated/numpy.sum.html), [`numpy.max`](https://numpy.org/doc/stable/reference/generated/numpy.max.html) and [`numpy.mean`](https://numpy.org/doc/stable/reference/generated/numpy.mean.html) (latest). The `axis` and `keepdims` arguments.

## What to read next

- **[Post 06 - Activation functions: ReLU and Softmax](nn-006):** the first real use of `keepdims=True`, twice in one short function.
- **[Post 08 - Loss: categorical cross-entropy](nn-008):** a reduction along `axis=1` that stays flat on purpose.
