# Case: the missing goldfish

> **The case.** Goldfish are vanishing from the pond of a small inn. A network listens in the garden at night, and each time it reports that nobody came. You find out who was there and why the network kept silent. Then you decide which repair may go in.

![On the left the garden of an inn, seen from above: a brook along the top, a pond with goldfish in the middle and a gravel terrace at the bottom. One microphone stands at the brook, and one on the terrace. On the right, arrows lead from both microphones to the first layer, which serves both. Its two outputs are added, and the second layer names the visitor in the report.](diagrams/01-garden-and-network.svg)

*The garden, and the way from the two microphones to the morning report.*

> **Before you start.** The inn, its visitors and all sound readings are invented. What the network does with them is computed: we trained the classes of [post 20](nn-020) on 240 made-up nights, and the weights, gradients and answers below come from these runs.
>
> **You need:** [post 11](nn-011), [post 12](nn-012), [post 14](nn-014), [post 16](nn-016) and [post 21](nn-021).
>
> **How it works:** nine questions. Answer each one before you open it, because the next part of the story gives the answer away.

---

## 1. Nobody came

On Sunday there were 23 goldfish in the new pond. On Thursday there are 18. The innkeeper counts them every morning, and then reads the report. It comes from a small network that knows four answers: nobody, cat, heron, otter.

"Two fish gone, and nobody came," says the innkeeper. "Three fish gone, and nobody came. Do I have a ghost?"

The cook has no doubts. It was the cat from next door, and somebody should set a trap.

First, you make sure that nothing else gets hurt. The 18 fish move into a large tub in the laundry room, with an air pump. There will be no trap, and nobody chases the cat.

Then you look at the garden. One microphone stands at the brook and one on the gravel terrace. Each gives four numbers per night, from 0 to 1: how much rustling, beating of wings, splashing and crunching gravel it heard. The two are built alike. So the program sends both through the same first layer, `dense1`, and a ReLU. It adds the two outputs, and a second layer, `dense2`, names the visitor.

| Suspect | What would have happened |
|---|---|
| The cat | It came over the wall, where no microphone stands |
| The brook microphone | It is deaf, and something came up the brook |
| The training nights | They held too few nights with this visitor to learn from |
| The program | Something goes wrong between the microphones and the report |

Here is the week so far. Readings that are not listed were 0:

| Morning | Brook microphone | Terrace microphone | Report | Fish missing |
|---|---|---|---|:---:|
| Monday | rustling 0.3, splashing 0.7 | rustling 0.2 | nobody | 2 |
| Tuesday | rustling 0.1, wings 0.9 | rustling 0.2 | heron | 0 |
| Wednesday | rustling 0.2 | rustling 0.3, gravel 0.8 | cat | 0 |
| Thursday | rustling 0.4, splashing 0.8 | rustling 0.1 | nobody | 3 |

On Tuesday at dawn, the innkeeper saw a heron at the brook, and clapped until it flew away.

> **Case question 1.** What does the table tell you?
>
> - **A.** The network is right, because the terrace was quiet whenever fish went missing
> - **B.** The brook microphone is not deaf, and the network can hear a visitor through it
> - **C.** It was the cat, because the cat is the only visitor that comes on foot

<details>
<summary>Check your answer</summary>

**B.** Only the brook microphone heard Tuesday's heron, and the report named it. It also noted splashing on both nights when fish went missing, and answer A overlooks that. As for C, no fish was missing after the night when the cat was heard. That does not clear it yet, because it could have come over the wall on another night.

</details>

## 2. A photo at twelve past three

You borrow a wildlife camera for one night. On Friday morning it holds a single visitor. At 3:12 an otter climbs out of the brook, walks once round the pond, where no fish are left, and leaves the way it came.

The brook microphone noted rustling 0.2 and splashing 0.8, and the terrace microphone rustling 0.4. The report says "nobody".

The otter is no stranger to the network. Last year the same camera stood here for 240 nights, and its pictures supplied the right answers for the training. In 30 of these nights an otter came. The innkeeper is surprised. The pond was dug only this spring, and nobody had said a word about otters.

> **Case question 2.** What do you check first?
>
> - **A.** What the network says about those 30 nights
> - **B.** Whether a better microphone at the brook changes the report
> - **C.** Whether twice as many training steps change the report

<details>
<summary>Check your answer</summary>

**A.** The network has practised on these nights. If it gets them right, this week's otter is somehow different. If it gets them wrong, it never learned the otter at all. B replaces a microphone that has just noted the splashing. C repairs something before you know what is broken.

</details>

| Visitor | Training nights | Right answers |
|---|:---:|:---:|
| nobody | 120 | 120 |
| cat | 60 | 60 |
| heron | 30 | 30 |
| otter | 30 | **0** |

All 30 otter nights are called "nobody". The builder of the program is not alarmed.

> **Find the mistake.** "210 of 240 nights are right, that is 88 percent. And the otter came in only one night out of eight. Nobody can learn from so few. Give it more nights, and the otter will come by itself."

<details>
<summary>Show the mistake</summary>

**The heron came just as rarely.** It had 30 nights too, and the network knows every one of them. So rarity is not the reason. And the 88 percent hide a pattern: it is always the same mistake.

</details>

So the 30 nights were there to learn from. What happened to them during the training?

## 3. The row that never moved

The builder has kept the weights from the first moment of the training. `dense1` has a row of weights for each input. You compare every row before the first step and after the last one, 4,000 steps later:

| Row of `dense1.weights` | Largest change of a weight |
|---|:---:|
| rustling | 1.35 |
| wings | 3.25 |
| splashing | 0 |
| gravel | 3.69 |

That zero is not rounded. Every weight for splashing is the same as at the start, to the last digit.

> **Case question 3.** What follows from this?
>
> - **A.** The learning rate was too small for the splashing
> - **B.** The line that updates the weights of `dense1` is missing
> - **C.** The gradient of these weights was exactly zero, step after step

<details>
<summary>Check your answer</summary>

**C.** A step is the learning rate times the gradient. Even 4,000 small steps would leave a trace. Without the update line, the other three rows would stand still as well.

</details>

The gradient of a weight is the upstream gradient, $\partial L / \partial z$, times the *input* of that weight. An input of 0 gives a gradient of 0.

But the splashing was not 0. In each of the 30 otter nights, the brook microphone noted at least 0.6. The other explanation would be a ReLU that was off in all those nights. To find out, you have to measure.

## 4. One night, measured twice

Is the gradient for splashing really 0, or does the program only say so? Move one weight a little, and see how much the loss changes. That is the gradient check of post 21. It uses only the forward pass, so it knows nothing about the `backward` methods.

You run it on Friday's night alone, in `float64`, with fresh weights and biases of ordinary size.

Both arrays of `dense2` pass, with gaps around $10^{-11}$. Both arrays of `dense1` fail, with gaps of up to 0.41. With a nudge ten times smaller, the gaps stay the same.

Here is one hidden neuron of `dense1`. Its ReLU is on for both microphones, so a ReLU that was off cannot explain what you see:

| Gradient | Stored by `backward` | Measured |
|---|:---:|:---:|
| weight for rustling | 0.162 | 0.243 |
| weight for wings | 0 | 0 |
| weight for splashing | 0 | 0.324 |
| weight for gravel | 0 | 0 |
| bias | 0.405 | 0.810 |

> **Case question 4.** Which explanation fits all five rows?
>
> - **A.** A factor of 2 is missing, as the bias shows
> - **B.** The weights reach the loss along two paths, and one of them is missing
> - **C.** The rows and the columns of the weight gradient are swapped

<details>
<summary>Check your answer</summary>

**B.** This neuron worked twice in that night, once for each microphone. So each of its weights reaches the loss along two paths, and the chain rule adds them. The factor of 2 fits the bias only. Rustling would need 1.5, and no factor turns 0 into 0.324. Swapped rows and columns would leave the bias alone.

</details>

One path is there, and one is missing. The numbers also tell you which. The bias has a factor of 1, so its stored gradient, 0.405, is the upstream gradient of one path. The two outputs are simply added, and the ReLU is on for both, so it is the same for both microphones.

> **Case question 5.** On Friday, the brook microphone heard rustling 0.2 and splashing 0.8. The terrace microphone heard rustling 0.4 and nothing else. Which of them do the stored gradients come from?
>
> - **A.** From the terrace microphone
> - **B.** From the brook microphone
> - **C.** Half from each

<details>
<summary>Check your answer</summary>

**A.** For the terrace, rustling gives $0.405 \cdot 0.4 = 0.162$ and splashing gives 0. That is what `backward` stored. The brook would have given 0.081 and 0.324. Add the two microphones, and you get the measured column: $0.162 + 0.081 = 0.243$ for rustling, and 0.324 for splashing.

</details>

So in the whole training, not one lesson from the brook has ever arrived at `dense1`.

## 5. One nail, two slips

You ask the builder to describe one training step:

1. The brook readings go through `dense1` and the ReLU.
2. The terrace readings go through the same `dense1` and the same ReLU.
3. The two outputs are added, and `dense2` and the loss do the rest.
4. On the way back, the gradient reaches the sum. From there, the `backward` methods of the ReLU and of `dense1` run twice, once for each microphone.
5. All weights and biases are updated.

> **Find the mistake.** "There are two microphones, so I call `backward` twice," says the builder. "The layer gets both lessons."

<details>
<summary>Show the mistake</summary>

**It gets the terrace's lesson twice.** In post 16, a layer hangs its latest input on a nail, and the nail holds one slip. When the terrace readings came through, they replaced those of the brook. Both `backward` calls found the terrace's slip. The ReLU has a nail of its own, and the same happened there.

There is a second fault behind the first. Each call *assigns* `dweights` afresh, and the later result replaces the earlier one. Even with the right slips, only one lesson would be left.

</details>

Now the whole week makes sense. Splashing is heard only at the brook, and the terrace always noted 0. So its weights never got a lesson. Herons land in both places. The terrace taught the weights for wings, and because both microphones share them, the brook microphone could use them too. That is why Tuesday's report was right.

Nobody had noticed, because the program did pass a gradient check once. That was two years ago, when there was only the terrace microphone, and each layer was used once per step. The classes have not changed since. The way in which they are connected has.

## 6. Three repairs

On Saturday there are three proposals. After each repair, the network would be trained again from the start.

> **Case question 6.** Which one do you sign?
>
> - **A.** Swap the order, so that the terrace goes through first, and the readings of the brook are the ones that stay on the nail
> - **B.** Keep the order, and add up the results of the two `backward` calls, so that the second no longer replaces the first
> - **C.** Send both microphones through `dense1` and the ReLU in one call, with the brook's rows above the terrace's, and then add the two halves

<details>
<summary>Check your answer</summary>

**C.** To the layer, the second microphone is now just more rows of a batch. The nail holds one long slip with all the readings. The matrix product adds up over the rows by itself, and so it adds the two paths. On the way back, the gradient at the sum is written down twice, one copy above the other, so that each half gets its own. The loss is still a mean over the nights, so nothing has to be divided again.

A finds the otter and loses the cat, because gravel crunches only on the terrace. B is the clever one. It even gets the bias of our neuron right, $2 \cdot 0.405 = 0.810$. But it adds the terrace's lesson to the terrace's lesson, and the splashing still gets 0.

</details>

Here is each version, trained on the same 240 nights from the same starting weights:

| Right answers | nobody (120) | cat (60) | heron (30) | otter (30) |
|---|:---:|:---:|:---:|:---:|
| As it was | 120 | 60 | 30 | 0 |
| Order swapped | 120 | 0 | 30 | 30 |
| Results added | 120 | 60 | 30 | 0 |
| One call for both microphones | 120 | 60 | 30 | 30 |

We repeated this from nine other starts. The picture stayed the same. Only the swapped order once found 8 of the 60 cats, and got 6 quiet nights wrong instead.

The repaired network names the otter on Monday, Thursday and Friday, and still finds Tuesday's heron and Wednesday's cat.

> **Case question 7.** One test is to run after every change to the program. Which one?
>
> - **A.** A gradient check of both dense layers, on nights when the two microphones heard different things
> - **B.** A gradient check of both dense layers, on a night when the two microphones heard exactly the same
> - **C.** At least 85 percent of the 240 nights must be right

<details>
<summary>Check your answer</summary>

**A.** We ran it on the five nights of this week. The old program and the two rejected repairs all fail in `dense1`, with gaps above 0.1. The repaired one passes, with gaps of at most about $2 \times 10^{-10}$.

B would catch the old program, which stores only half of the gradient. But it lets the added results through. If both microphones heard the same, twice the terrace is as good as terrace plus brook. And the old program passes C, with 88 percent, although it never named a single otter.

</details>

## 7. The case is closed

<details>
<summary>Close the case</summary>

An otter came up the brook, and the brook microphone heard it. But one layer served two microphones, and it remembered only the readings that came last. In training, both backward calls therefore taught the terrace's lesson. The weights for splashing never moved, and a night with an otter looked like a night with nobody.

| Suspect | Verdict | What decided it |
|---|---|---|
| The cat | nothing points to it | heard on Wednesday, when no fish was missing, and not in Friday's photo |
| The brook microphone | innocent | it noted the splashing, and Tuesday's heron was named through it |
| The training nights | innocent | 30 otter nights, as many as heron nights |
| The program | guilty | stored and measured gradients differ by exactly the brook's share |

You sign the single call and the gradient check. From now on, the report prints the readings of both microphones beside the name. The goldfish go back once the pond has a strong grid over it. The otter is left in peace.

**What you still do not know.** The photo shows Friday's visitor. That the same animal took the fish on Monday and Thursday is likely, because of the splashing, but nobody saw it. A heron is less likely, because no wings were heard on those two nights. You do not know how the network does on nights that it has never heard: 240 right answers on its own training nights do not tell you. And if a cat and an otter come in the same night, it can name only one of them.

</details>

A forward pass can use a layer as often as it likes, and every answer will look fine. The backward pass has to know about each use, and add them all up. So when you connect old parts in a new way, check the gradients again, even if no part has changed.

## What to read next

- [Post 11 - The chain rule](nn-011), if question 4 caught you. Its Section 5.1 has a variable with two paths to the output.
- [Post 16 - Coding backpropagation](nn-016), if you agreed with the builder. Its Section 5 says what each layer keeps, and how a second forward pass replaces it.
- [Post 22 - Gradient-descent optimiser](nn-022) opens Part VI, and asks what to do with gradients once they are right.
