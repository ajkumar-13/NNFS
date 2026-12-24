# Case: the bitter soup

> **The case.** On a pumpkin farm, a guest puts down the spoon after one mouthful. The soup is bitter, and that can mean poison. A small network sorts the pumpkins there, and its display has shown an excellent loss all week. You find out what went wrong. Then you decide which repair may go in.

![From left to right: a pumpkin lies under a camera, which gives two numbers, size and bumps. An arrow leads to the network, which names one of three kinds. Three arrows lead on to three crates, for soup pumpkins, carving pumpkins and ornamental gourds. An arrow leads from the soup crate to the farm kitchen. Under the network hangs a display that says: best loss 0.0572.](diagrams/01-sorting-table.svg)

*The way of a pumpkin through the barn.*

> **Before you start.** The farm, its people and all pumpkins are invented. What the network does with them is computed: we ran the classes and the walk of [post 09](nn-009) on 300 made-up pumpkins, and the losses, probabilities and counts below come from these runs. The nine gourds in the crate are part of the story.
>
> **You need:** [post 06](nn-006), [post 07](nn-007), [post 08](nn-008) and [post 09](nn-009).
>
> **How it works:** eight questions. Answer each one before you open it, because the next part of the story gives the answer away.

---

## 1. One spoonful

It is Thursday evening in October. The guest at table four pulls a face. The cook tries a drop from the pot, and spits it out.

A soup pumpkin should not taste bitter. If one does, nobody should eat it, whatever it looks like. Ornamental gourds often are bitter. They are small and pretty, and they belong on a windowsill. The bitter substances can make you ill, and cooking does not remove them.

So you do not start with the network. The soup is poured away. Everybody who ate from the pot is told, and you call the poison centre and ask what they should do. Anybody who feels ill sees a doctor at once. The table is switched off, the kitchen cooks no more pumpkin, and no soup pumpkin leaves the farm. A notice at the gate and a call on the local radio warn everybody who bought one today: do not eat it, bring it back.

Then you go into the barn. Until Wednesday, the farmer sorted by hand. Today the sorting table did it for the first time. A camera gives two numbers per pumpkin, both from 0 to 1: its size, and how bumpy its skin is. The network has three hidden neurons, a ReLU and a softmax, like the one in post 07. It names the kind, and the pumpkin rolls into one of three crates.

"I trained it myself," says the farmer. "With the walk. No calculus."

| Suspect | What would have happened |
|---|---|
| A hand | Somebody put gourds into the wrong crate |
| The gourds | In size and bumps, they look just like soup pumpkins |
| The network | Three hidden neurons are too few for three kinds |
| The practice | Something went wrong when the network was trained |

In the soup crate you find nine ornamental gourds. The crate for gourds is empty.

> **Case question 1.** What do you do first?
>
> - **A.** Put the nine gourds back on the table, one by one, and watch where they roll
> - **B.** Ask everybody who was in the barn today whether they moved a gourd
> - **C.** Train the network for one more evening, and see if the soup crate gets better

<details>
<summary>Check your answer</summary>

**A.** It takes five minutes, and it separates the first suspect from the other three. If the gourds roll into their own crate, somebody moved them. B is worth doing later, but people forget. C changes the network before you know what it does.

</details>

All nine roll into the soup crate. The table does this by itself, and nobody had to help. For one gourd, with size 0.21 and bumps 0.76, the network gives "soup pumpkin" a probability of 0.99998.

You cross out the hand.

## 2. A very good number

"But look at the display," says the farmer. It says *Best loss: 0.0572*. "A guess among three kinds has 1.0986. I read post 08."

The farmer has a list of 300 pumpkins, 100 of each kind, measured by the camera and named by hand. The network practised with this list. You send all 300 through the network again, and count:

| Kind | In the list | Right answers |
|---|:---:|:---:|
| soup pumpkin | 100 | 100 |
| carving pumpkin | 100 | 98 |
| ornamental gourd | 100 | **0** |

All 100 gourds are called soup pumpkins.

> **Find the mistake.** "That fits," says the farmer. "The network is nearly sure of 198 pumpkins, and they cost next to nothing. The gourds cost a bit more. On average that makes 0.0572." Use what a wrong answer costs *at the least*.

<details>
<summary>Show the mistake</summary>

**A hundred wrong answers cannot be that cheap.** If the network names the wrong kind, that kind got at least as much probability as the right one. Together they cannot have more than 1, so the right kind has at most 0.5. That costs at least $-\log(0.5) = 0.693$.

A hundred such gourds cost at least 69.3. Even if the other 200 pumpkins cost nothing, the mean over 300 is at least 0.231. The display shows a quarter of that.

</details>

So the 0.0572 cannot be the loss of *this* network on *this* list. You compute that loss yourself, and get 4.0681. That is far worse than a guess.

Almost all of it comes from the gourds. On average, each of them costs 12.09. That is a typical probability of $e^{-12.09}$, about 0.000006, on the right kind.

Now there are two riddles. Why is the network so sure that a gourd is not a gourd? And where does the display get its number from?

## 3. Two lines with a pencil

First you test the two suspects in the middle. You draw the 300 pumpkins as dots on paper, with size to the right and bumps upwards. Then you draw two straight lines. Bumps above 0.5: a gourd. Otherwise, size above 0.55: a carving pumpkin. The rest is for soup.

Your two lines get 100 soup pumpkins, 91 carving pumpkins and 99 gourds right.

> **Case question 2.** What does this tell you?
>
> - **A.** The network is large enough, because two lines are enough
> - **B.** The gourds are innocent, because size and bumps are enough to tell them apart
> - **C.** The camera measures wrongly, because nine carving pumpkins are on the wrong side

<details>
<summary>Check your answer</summary>

**B.** Two numbers and a pencil find 99 of 100 gourds. So the readings hold what the network needs. A is tempting, and probably true: in post 09, a network of this size got 279 of 300 points right on three clusters. But a pencil proves nothing about a network, so this suspect stays on the list. For C, some large soup pumpkins and small carving pumpkins look alike, and a straight line has to cut somewhere.

</details>

You cross out the gourds. Then you look for dead neurons, which would make the small network even smaller. All three are alive: for the 100 gourds, they are on 68, 71 and 100 times.

Back to the first riddle. An untrained network would give each gourd about one third. This one gives it 0.000006. It must have learned that somewhere.

> **Case question 3.** On which list does the walk lower its loss by pushing the probability of "gourd" towards 0, for every pumpkin?
>
> - **A.** On a list with 100 gourds that look much like soup pumpkins
> - **B.** On a list with only a few gourds
> - **C.** On a list without any gourds

<details>
<summary>Check your answer</summary>

**C.** Each row of a softmax sums to 1. If no pumpkin in the list is a gourd, then every bit of probability on "gourd" is missing from the right kind. Taking it away lowers the loss of every single pumpkin. With gourds in the list, this gets expensive: one gourd with a probability of 0.000006 costs about 12.

</details>

"No gourds?" says the farmer. "That was only on Sunday."

## 4. The notebook in the barn

On Sunday the gourds were not ripe yet. So the list had 200 pumpkins, and the network practised on two kinds. On Monday the farmer measured 100 gourds and added them.

"But since then it has practised with the gourds," says the farmer. "Three evenings. Thirty thousand nudges." And there is a notebook to prove it:

| Evening | Pumpkins in the list | Nudges tried | Nudges kept | Display afterwards |
|---|:---:|:---:|:---:|:---:|
| Sunday | 200 | 10,000 | 251 | 0.0572 |
| Monday | 300 | 10,000 | 0 | 0.0572 |
| Tuesday | 300 | 10,000 | 0 | 0.0572 |
| Wednesday | 300 | 10,000 | 0 | 0.0572 |

So "it never saw a gourd" is not the answer. All hundred of them were there at each of the 30,000 nudges, and nothing came of it.

"Zero kept means that no nudge helped," says the farmer. "It cannot get any better." You doubt that. You repeat Monday evening, with the same nudges, and this time you write down every loss.

> **Case question 4.** Before Monday's nudges, the network had a loss of 4.0681 on the list. How many of the 10,000 nudges brought it below that?
>
> - **A.** None, because none was kept
> - **B.** About 250, as on Sunday
> - **C.** About half of them

<details>
<summary>Check your answer</summary>

**C.** It was 4,998. The network stands high up on a slope, and the nudges are small. A small step in a random direction goes down about as often as up. On Sunday only 251 were kept, because there the walk went on from each success, and soon came near the bottom, where most steps go up.

</details>

Nearly 5,000 of these nudges would have been a step forward, and the program undid every one of them.

## 5. The bar

You ask the farmer what the program does in the evening.

1. It loads the best weights and biases of the evening before, and the best loss.
2. It nudges all 21 numbers a little, and measures the loss on the list.
3. If this loss is below the best loss, it keeps the nudge, and the new loss becomes the best loss. If not, it goes back.
4. After 10,000 nudges it saves the best weights, biases and loss. The display shows that loss.

> **Case question 5.** The best nudge on Monday brought the loss down from 4.0681 to 3.7309. Why was it not kept?
>
> - **A.** 3.7309 is worse than a guess, and the program only keeps a network that beats a guess
> - **B.** 3.7309 was compared with 0.0572
> - **C.** The program forgot to copy the weights, so going back did nothing

<details>
<summary>Check your answer</summary>

**B.** Step 1 loads two things, and only one of them still fits. The weights are Sunday's, and so is the 0.0572. But that loss was measured on 200 pumpkins, and none of them was a gourd. As for A, nothing in the program knows about 1.0986. With C, the bad nudges would stay in the network, and it would get worse and worse. But it still gets 198 of Sunday's 200 pumpkins right.

</details>

Think of a high jump. On Sunday the bar was set for jumps from a trampoline. On Monday the trampoline was gone, and the bar stayed up. Even the best jump of the evening counted as a failure. Larger nudges would not help either: one single random step would have to teach the network all 100 gourds.

And the display? It showed the bar. From the outside, that looked like a calm, excellent network.

## 6. Three repairs

By Friday afternoon there are three proposals. Each starts from the network as it is, and gets one evening of 10,000 nudges.

> **Case question 6.** Which one do you sign?
>
> - **A.** Start every evening with the bar at 1.0986, the loss of a guess, because every useful network has to beat that
> - **B.** Practise one evening with the 100 gourds alone, with a bar measured on them, because the network knows the other two kinds already
> - **C.** Before the first nudge, measure the loss of the loaded network on tonight's whole list, and make this the bar

<details>
<summary>Check your answer</summary>

**C.** Now the first bar is 4.0681, and every small gain counts. It is what post 09 did: its walk began with the loss of its own starting parameters, on its own data.

A sounds reasonable, and it is still too low. The network stands at 4.0681, and the best nudge on Monday only reached 3.7309. B does move, and moves too far. If every pumpkin in the list is a gourd, the cheapest answer is to call everything a gourd.

</details>

You try all three. The last column has 100 new gourds that the network never practised on. The other columns count the farmer's list:

| Version | Nudges kept | Soup, of 100 | Carving, of 100 | Gourds, of 100 | New gourds, of 100 |
|---|:---:|:---:|:---:|:---:|:---:|
| As it was | 0 | 100 | 98 | 0 | 0 |
| Bar at 1.0986 | 0 | 100 | 98 | 0 | 0 |
| Gourds alone | 160 | 0 | 0 | 100 | 100 |
| Bar measured first | 335 | 100 | 98 | 99 | 99 |

The last row also clears the network. Three hidden neurons are enough for three kinds.

We repeated the whole week nine more times, with other pumpkins and other nudges. The bar at 1.0986 never kept a nudge. After an evening with the gourds alone, at most one of the 100 soup pumpkins in the list was still named rightly, and in most runs the carving pumpkins were lost too. With the bar measured first, the network found at least 96 of the 100 new gourds each time.

> **Good to know.** You could also wipe the bar, so that the first nudge is kept whatever it does. Here that worked just as well. But it hides how bad things are at the start of the evening. The 4.0681 would have warned the farmer on Monday.

## 7. Before the barn opens again

> **Case question 7.** The repaired network goes back to the table. It has a loss of 0.0485 on the list, and finds 99 of 100 new gourds. What happens to the soup crate?
>
> - **A.** Somebody who knows gourds looks at every pumpkin in it before it is sold or cooked
> - **B.** It can be sold as it is, because 99 of 100 is better than a tired person
> - **C.** It can be sold as it is, as long as the display stays below 0.231

<details>
<summary>Check your answer</summary>

**A.** The hundredth gourd is the one in the soup. In our run, it rolled into exactly that crate. Being right 99 times is good for a sorting table, and not enough for something that people eat. And the old kitchen rule stays: if it tastes bitter, spit it out and throw the whole pot away. B compares it with a person who works *instead* of the table, but you can have both. C trusts one average again. Among 300 pumpkins, one gourd that is called a soup pumpkin with full confidence costs 16.118, and that adds only 0.054 to the mean.

</details>

<details>
<summary>Close the case</summary>

On Sunday the network learned to tell two kinds of pumpkin apart, and that there are no gourds. On Monday the gourds joined the list. The program went on with Sunday's network, and also with Sunday's best loss. On the longer list, no nudge could get below it. So the program tried 30,000 nudges, undid them all, and showed the old number every evening.

| Suspect | Verdict | What decided it |
|---|---|---|
| A hand | not needed | the table sent all nine gourds to the soup crate by itself |
| The gourds | innocent | two pencil lines found 99 of 100 |
| The network | innocent | with a bar that fits, the same 21 numbers find 99 of 100 |
| The practice | guilty | 4,998 of Monday's nudges would have made the network better, and none was kept |

You sign the bar that is measured first. The display now shows the loss of the present network on the present list, and beside it the right answers for each kind. A zero next to "gourd" is hard to overlook. A person checks the soup crate, and the cook tastes every pot.

**What you still do not know.** You do not know how many gourds were in the pot, or whether every pumpkin that was sold on Thursday has come back. The notice stays up. You do not know how the network does with pumpkins from another farm. And if a fourth kind turns up, it will be given one of the three names, because the softmax has no other.

</details>

A best result is only worth something together with the question that it answered. When the data change, the old record is about something else. So measure the starting point again, before you ask whether anything got better.

## What to read next

- [Post 08 - Categorical cross-entropy](nn-008), if the 0.0572 did not make you suspicious. Its Section 8.1 shows how to read a loss next to $\ln K$.
- [Post 09 - Introduction to optimisation](nn-009), if you thought that zero kept nudges means zero good ones. Its Section 3 has the walk, and what it does with a step that does not help.
- [Post 10 - Derivatives and gradients](nn-010) opens Part IV. It shows how to find out which way is down before you take the step.
