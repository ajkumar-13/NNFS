# Case: the deckchairs in the apple tree

> **The case.** An open-air film show starts its season, and a small network promises a calm evening. An hour later the deckchairs hang in an apple tree. The network did well all last summer, and nobody has taught it anything since. You find out what happened to it over the winter, and decide which repair may go in.

![On the left a meadow seen from above, with a film screen at the top, two rows of deckchairs in front of it, an apple tree and a barn at the sides, and a weather mast at the bottom. On the right, an arrow leads from the mast to a card for the network with its twelve numbers, and from there to a card for the answer: outside, barn or no film. A fourth card, the evening book, points at the network as well.](diagrams/01-meadow-and-network.svg)

*The meadow, and the way from the weather mast to the answer.*

> **Before you start.** The meadow, its people and all weather readings are invented. What the network does with them is computed: we trained a real one, with the classes of posts [26](nn-026) and [27](nn-027), on 306 made-up evenings, and sent it through a winter. We picked an example in which the damage is large. Section 6 says how other examples came out.
>
> **You need:** [post 22](nn-022), [post 23](nn-023), [post 24](nn-024), [post 26](nn-026) and [post 27](nn-027).
>
> **How it works:** ten questions. Answer each one before you open it, because the next part of the story gives the answer away.

---

## 1. Thirty chairs, one tree

It is the first of May. At five o'clock the network says "outside". The projectionist pulls up the screen and puts out thirty deckchairs. At six a gust comes over the hill, and nine of the chairs end up in the apple tree.

Nobody was sitting in them yet. You make sure that it stays that way. The screen comes down, because in a gale it is a sail. The guests get their money back. From now on the projectionist decides by an old rule: if the tops of the poplars bend, there is no film.

Then you switch the evening program off, so that nothing changes while you look.

The network is small. A mast on the meadow measures wind, rain and cold, each from 0 to 1. One dense layer turns them into three answers: outside, barn, or no film. That makes nine weights and three biases, twelve numbers in all. In summer, the projectionist writes a page in a book every evening: the readings, and what would have been right. The network learns from this book.

| Suspect | What would have happened |
|---|---|
| The mast | Frost has damaged it, and it reports too little wind |
| The lessons | The book holds too few gales to learn from |
| The house-sitter | They had the laptop from 27 December to 6 January, and changed something |
| The program | It does something in winter that nobody knows about |

On the first of May, the mast reported wind 0.8, rain 0 and cold 0.2.

> **Case question 1.** You have time for one check before supper. Which one tells you most?
>
> - **A.** Hold a second wind meter beside the mast
> - **B.** Give the network a gale from last summer's book, which it got right at the time
> - **C.** Train the network on the book for another 1,000 updates

<details>
<summary>Check your answer</summary>

**B.** An old page needs no mast, and the network has shown that it could do it. If it fails now, the network itself has changed. A tests the mast only. C may hide the trouble before you have seen it.

</details>

You take the page of 17 August: wind 0.7, rain 0, cold 0.3. That evening the network said "no film", and the projectionist agreed. Now it says "outside", and gives that answer a probability of 99 percent.

So the lessons are off the list. This network knew what a gale is, and it has forgotten. The mast is off the list too: on the first of May it reported 0.8, even more wind than in August.

## 2. A very quiet log

The meadow was closed from 1 October to 30 April. That is 212 evenings without a film, and without a new page in the book. But the laptop stayed on in the barn, and every evening the program wrote its line in the log:

| Evening | New page? | Loss | Learning rate |
|---|:---:|:---:|:---:|
| 30 September | yes | 0.1396 | 0.0250 |
| 1 October | no | 0.1396 | 0.0250 |
| 31 December | no | 0.1396 | 0.0239 |
| 30 April | no | 0.1396 | 0.0226 |

You ring the builder of the program.

> **Find the mistake.** "The loss was the same on all 212 evenings, to the fourth digit. The network stood still. Somebody must have put another file on the laptop on the first of May."

<details>
<summary>Show the mistake</summary>

**A number that is printed again has not been measured again.** The loss comes from a forward pass. If the program skips that pass, it can still print the last value that it has. You run the book through today's network yourself, and the loss is 4.42.

</details>

There is a better witness than the log. At the end of every month, the program keeps a copy of the network. You let each copy answer all 306 pages of the book:

| Copy of | Pages right, of 306 | Loss, measured now |
|---|:---:|:---:|
| 30 September | 289 | 0.14 |
| 31 October | 271 | 0.28 |
| 30 November | 256 | 0.63 |
| 31 December | 236 | 1.15 |
| 31 January | 216 | 1.86 |
| 28 February | 203 | 2.63 |
| 31 March | 185 | 3.56 |
| 30 April | 177 | 4.42 |

> **Case question 2.** What does this say about the house-sitter?
>
> - **A.** They did not start it, and it did not stop when they left
> - **B.** They did it, because the loss passes 1 in the very month when they come
> - **C.** Nothing, because the copies were made by the program itself

<details>
<summary>Check your answer</summary>

**A.** By the end of November, 33 pages were lost, and the house-sitter came four weeks later. The copies of February, March and April go on getting worse without them. Whatever this is, it works slowly and does not take holidays.

</details>

## 3. The counter

One column of the log did move. The learning rate went from 0.0250 to 0.0226. The program uses the decay of post 23, $\alpha_t = \alpha_0 / (1 + d \cdot t)$, with $\alpha_0 = 0.05$ and $d = 0.001$. On 30 September, the counter $t$ stood at 1,000.

> **Case question 3.** About how many updates did the optimiser make between 30 September and 30 April?
>
> - **A.** None, because there was no new page
> - **B.** About 20
> - **C.** About 200

<details>
<summary>Check your answer</summary>

**C.** Turn the formula round: $1 + d \cdot t = 0.05 / 0.0226 = 2.21$, so $t$ is about 1,210. On 30 September it was 1,000. This rate depends on nothing but the counter, and the counter rises once per update.

</details>

The exact number is 212, one for every evening. Somebody was at work in that barn all winter, and it was the optimiser.

But at what? An update needs a gradient, and there was nothing new to learn.

## 4. Twelve walkers

You put the copies of September and April side by side, and look at how far each number has moved:

| Change over the winter | to "outside" | to "barn" | to "no film" |
|---|:---:|:---:|:---:|
| weight for wind | +5.00 | −5.09 | +4.92 |
| weight for rain | +5.05 | −5.09 | +4.98 |
| weight for cold | +5.04 | −5.09 | +4.90 |
| bias | +5.03 | −4.97 | −4.93 |

Twelve numbers, and all of them have gone about the same distance. The monthly copies tell the same story: in November, for example, each number moved by 0.73.

The optimiser is the RMSProp of post 26, with $\rho = 0.9$. Add up the learning rates of the 212 updates, and you get 5.04.

> **Case question 4.** What does this tell you about the steps?
>
> - **A.** Each number went the same way every evening, by about one learning rate
> - **B.** Each number swung to and fro, as it does when the rate is too large
> - **C.** Each number made one large jump, and then stood still

<details>
<summary>Check your answer</summary>

**A.** The sum of the rates is what post 23 calls the budget: how far a run can get if every step is one full rate long, and nobody ever turns round. These walkers have used all of it. Swinging would have wasted most of the way, and a single jump does not fit the monthly copies.

(Some numbers got slightly further than 5.04, and some not quite so far. In the first evenings of October the cache was still settling, so some steps were longer than one rate and some shorter.)

</details>

> **Case question 5.** What can push a number the same way, evening after evening, by one learning rate?
>
> - **A.** The swing that was left over from the last days of September
> - **B.** A new gradient every evening, worked out from the old book
> - **C.** One and the same gradient, used again every evening

<details>
<summary>Check your answer</summary>

**C.** If a gradient never changes, RMSProp's cache settles at its square. The step is the gradient divided by the root of that, so it is one learning rate long.

A sounds like post 24, but RMSProp keeps no velocity. It remembers squares, and they have no direction. A leftover swing would also fade, and these steps do not. B would have turned the walkers round as soon as the loss began to rise.

</details>

## 5. An evening in January

Now you know what to ask. The builder reads you the steps of an evening:

1. Is there a new page in the book? If so, run the forward pass over the whole book, and then the backward pass.
2. Call the optimiser: compute the rate, update the layer, raise the counter.
3. Write the line in the log.

> **Find the mistake.** "Without a new page there is nothing to learn, so I skip the two passes," says the builder. "That saves electricity. Then the optimiser has no gradient, and does nothing. And if there is an old one lying about, it is tiny. By September the network had almost finished learning."

<details>
<summary>Show the mistake</summary>

**The optimiser always has a gradient, and to RMSProp it does not matter that it is tiny.** The backward pass stores the gradients on the layer, and nobody clears them away. The optimiser cannot tell whether they are from today or from September. So the lesson of 30 September was taught 212 times more.

The builder is right about the size. The largest entry of that gradient is 0.0016. But RMSProp divides it by the root of its own cache, and what is left is a full step.

</details>

A gradient only knows which way is down *here*. One step along it was a good idea on 30 September. The next one already went slightly uphill, and after two hundred the network was far up the other side.

There is one more riddle. Last winter the program had the same three steps, and in spring everybody was happy with it. Only the optimiser was another one: gradient descent, at a rate of 1 with the same decay. The builder changed to RMSProp in spring, and trained the network anew.

> **Case question 6.** Why did nobody notice anything after last winter?
>
> - **A.** Gradient descent uses up a gradient when it takes a step
> - **B.** The step of gradient descent is the rate times the gradient, and the gradient was tiny
> - **C.** The rate of gradient descent had run out, because of the decay

<details>
<summary>Check your answer</summary>

**B.** We sent gradient descent through the same 212 evenings, with this year's book. It repeated its last step too, but short steps add up slowly: it went from 280 right pages to 273. Nobody notices seven pages. As for C, its rate was still about 0.5, twenty times that of RMSProp.

</details>

So the mistake is old. The new optimiser only made it visible.

## 6. Three proposals

First, the network goes back to its copy of 30 September, together with its caches and its counter. For the first of May, this copy says "no film". Then something has to change before the next winter.

> **Case question 7.** Which proposal do you sign?
>
> - **A.** Make the decay ten times as strong, so that the steps in winter are very short
> - **B.** Change to Adam, because its average of past gradients and its correction make the steps safer
> - **C.** On an evening without a new page, skip the optimiser too, with all three of its calls

<details>
<summary>Check your answer</summary>

**C.** No new gradient, no step. The weights, the caches and the counter all wait for the first page of May.

B is no cure. The average of equal gradients is that same gradient, so Adam walks the same way every evening too. Its steps are shorter at first, because its long cache still remembers the larger gradients of September. But it walks. A is the tempting one, and on our book it even looks like a cure. But the walk is only shorter, and the network still takes it. The strong decay also weakens the lessons of the summer: in September this version already had six right pages fewer.

</details>

We trained each version on the same book from the same start, and sent it through the winter:

| Pages right, of 306 | 30 September | 30 April | Lost over the winter, with 24 other books and starts |
|---|:---:|:---:|:---:|
| As it was | 289 | 177 | 17 to 191 pages |
| Ten times the decay | 283 | 281 | up to 33 pages |
| Adam, rate 0.05 | 288 | 257 | 10 to 189 pages |
| Optimiser skipped as well | 289 | 289 | none |

Our book lost 112 pages. Nine of the 24 others lost even more, and the middle is about 85.

Two other repairs would also have kept the network well: setting the stored gradients to zero, or running both passes every evening. But both let the counter go on through the winter. The zeros also empty the caches, and then the first step in May is about three rates long. The two passes cost work every evening.

> **Case question 8.** One test is to run after every change to the program. Which one?
>
> - **A.** Send one evening without a page through it, and compare weights, caches and counter before and after, to the last digit
> - **B.** Send one evening without a page through it, and count whether at least 280 pages are still right
> - **C.** Send a week without pages through it, and check that the loss in the log stays the same

<details>
<summary>Check your answer</summary>

**A.** On an evening without a page, nothing at all may move. The old program fails at once, because its counter goes from 1,000 to 1,001.

B lets the old program through. After one such evening, it still has 289 pages right. The damage of a single evening is too small to see, and there were 212 of them. C is the log that fooled the builder.

</details>

## 7. The case is closed

<details>
<summary>Close the case</summary>

On evenings without a new page, the program skipped the forward and the backward pass, and still called the optimiser. The gradient of 30 September lay on the layer all winter. RMSProp made a full step out of it 212 times, and each of the twelve numbers walked about 5 away from its place. At the end the network called no page "barn" any more, and more than half of the "no film" pages "outside".

| Suspect | Verdict | What decided it |
|---|---|---|
| The mast | innocent | it reported the gale, and with its readings the network of September says "no film" |
| The lessons | innocent | 289 of 306 pages right on 30 September |
| The house-sitter | nothing points to them | the trouble began in October, and went on after they had left |
| The program | guilty | 212 updates without a page, and twelve equal distances |

You sign the skipped optimiser and the test. The log now says "not measured" when nothing was measured. The projectionist fetches a ladder, and looks at the poplars every evening before the screen goes up.

**What you still do not know.** Our pages are the ones that the network has learned from, so 289 of 306 does not tell you how it will do on new evenings. And you cannot say where another winter would have led. The direction hangs on the last gradient of September. In some of our other books, the network ended up sending almost everybody to the barn.

</details>

An optimiser does what its name says only as long as somebody brings it fresh gradients. So when a program skips a step to save work, look at everything that comes after it, and ask what it will find there.

## What to read next

- [Post 22 - Gradient-descent optimiser](nn-022), if you agreed with the builder. A box in its Section 2 says what the optimiser cannot know about its gradients.
- [Post 26 - RMSProp](nn-026), if the twelve equal distances surprised you. Its Section 4 shows why the size of a gradient cancels.
- [Post 28 - Generalisation and testing](nn-028) opens Part VII, and asks how a network does on evenings that it has never seen.
