# Case: the seventh swan

> **The case.** A boat hire lets a small network choose the life jackets. On Sunday morning it gives the same person two very different sizes, two hours apart. You find out where the difference comes from. Then you decide which repair may go in.

![On the left the seventh swan, a pedal boat with a golden crown, floats on the lake, above a shelf with life jackets in sizes 1 to 9. On the right, four steps lead to a life jacket: the scale and the height rod give two readings for each person, the program takes the whole group at once, a network of two layers with two neurons and one neuron follows, and a slip names one size for each person.](diagrams/01-jetty-and-network.svg)

*The seventh swan, and the way from the scale to the jacket.*

> **Before you start.** The boat hire, its guests and the network are invented. Nobody trained this network: its owner set the weights and biases by hand. What it does with the readings is computed. We gave these numbers to the layer class of [post 04](nn-004), and every size below comes from that run.
>
> **You need:** [post 01](nn-001), [post 02](nn-002), [post 03](nn-003) and [post 05](nn-005).
>
> **How it works:** nine questions. Answer each one before you open it, because the next part of the story gives the answer away.

---

## 1. Seven at ten, four at noon

Seven pedal boats lie at the jetty, all shaped like swans. Everybody wants the seventh, because it wears a golden crown.

At ten o'clock Ilse takes it out with her three grandchildren. The slip gives her a jacket of size 7. She has to pull the straps very tight, and the children's jackets come up to their ears. They find this funny.

At noon she is back with three friends from her rowing club. This time she gets a 4, and it does not close.

"At ten I was a seven," says Ilse. "Now I am a four. I have had one ice cream."

A life jacket that does not fit can slip off in the water. So the network has a break. All boats are at the jetty, and they stay there until every guest has been fitted by hand. The helper reads the kilograms on the label, closes the jacket and pulls it up at the shoulders. It must not slide over the chin. For Ilse, a 5 is right.

Now you have time to look at the two slips:

| Time | Kilograms | Centimetres | Size on the slip | Jacket |
|---|:---:|:---:|:---:|:---:|
| 10:00 | 64 | 168 | 6.95 | 7 |
| 12:00 | 64 | 168 | 3.63 | 4 |

Ilse knows her weight and her height, and both readings are correct. Four suspects remain on your list:

| Suspect | What would have happened |
|---|---|
| The scale and the height rod | They measured the same person differently |
| The jackets | Some of them carry the wrong number |
| The numbers in the network | A weight or a bias was copied wrongly |
| The new program | Since Saturday it takes a whole group at once, and may mix people up |

> **Case question 1.** The owner suspects a wrong weight in the network. What can explain *both* slips?
>
> - **A.** A wrong weight, because it changes every size that is worked out with it
> - **B.** A few jackets with the wrong number on them
> - **C.** Something besides Ilse's two readings has an influence on her size

<details>
<summary>Check your answer</summary>

**C.** The same readings and the same weights give the same sum, however often you calculate it. A wrong weight would give Ilse a wrong size, but the *same* wrong size twice. The jackets are innocent too, because the two slips differ before anybody touches a jacket. And the scale showed 64 and 168 both times.

</details>

That clears two suspects. The network may still hold a wrong number. It could be a second fault, hidden behind the first.

## 2. Ilse by hand

The network is small enough for a sheet of paper. The first layer has two neurons, and the second has one. Nothing stands between the layers.

| Neuron | Reads | Weights | Bias |
|---|---|:---:|:---:|
| Bulk | kilograms, centimetres | 0.1 and 0.1 | 2 |
| Build | kilograms, centimetres | 0.1 and $-0.1$ | 2 |
| Size | Bulk, Build | 0.35 and 0.15 | 4 |

A note is pinned beside the computer: "The network does not want the plain readings. Subtract the averages first." The owner explains it. Last summer they measured 800 guests. The average was 60 kilograms and 160 centimetres. So the network should be told how far a guest lies above or below that.

For Ilse, this gives $64 - 60 = 4$ and $168 - 160 = 8$.

> **Case question 2.** Take 4 and 8 through both layers. Which size comes out?
>
> - **A.** 5.36
> - **B.** 4.36
> - **C.** 11.56

<details>
<summary>Check your answer</summary>

**A.** Bulk gives $0.4 + 0.8 + 2 = 3.2$, and Build gives $0.4 - 0.8 + 2 = 1.6$. Size makes $0.35 \cdot 3.2 + 0.15 \cdot 1.6 + 4 = 5.36$ out of them. That is a 5, the jacket that fits her. If you got 4.36, you left out the two biases of the first layer. And 11.56 comes from the plain readings, 64 and 168.

</details>

You also compare the numbers that the program has loaded with the owner's old sheet from May. All nine agree. With these numbers, Ilse is a 5. The program has the same numbers, and it says 7 and 4.

## 3. An experiment with ice cream

Ilse is willing to help, for a second ice cream. So are the others.

> **Case question 3.** Which experiment tells you most?
>
> - **A.** Weigh and measure Ilse ten times, and take the average
> - **B.** Send Ilse through the program again, and change only who is with her
> - **C.** Let the program run ten times with the group from noon

<details>
<summary>Check your answer</summary>

**B.** Her readings were the same on both slips, but her company was not. Change that one thing, and see whether the size follows. Plan A tests the scale, which you have already cleared. Plan C shows only whether the program is steady. It cannot show what the size depends on.

</details>

You try four things:

| Who is on the slip | Ilse's size |
|---|:---:|
| Ilse with the rowers, first in the list | 3.63 |
| Ilse with the rowers, last in the list | 3.63 |
| Ilse with her grandchildren | 6.95 |
| Ilse alone | 5.00 |

Her place in the list makes no difference. Her company does.

"Alone she gets a 5, and a 5 is right," says the owner. "So it works for one person!"

You want to be sure. The tallest of the rowers goes through alone, with 98 kilograms and 194 centimetres. Then the smallest grandchild goes, with 22 kilograms and 114 centimetres. The slips say 5.00 and 5.00.

The helper has fitted both by hand. One needs an 8, and the other a 2.

> **Case question 4.** The weights are the ones from the table. What would give exactly 5.00 for all three, if it reached the first layer?
>
> - **A.** Two zeros
> - **B.** The plain readings, because nothing was subtracted
> - **C.** Each person's difference from 60 and 160, as the note says

<details>
<summary>Check your answer</summary>

**A.** If both inputs are 0, all products in the first layer vanish. Bulk and Build give their biases, 2 and 2. Then Size gives $0.35 \cdot 2 + 0.15 \cdot 2 + 4 = 5$. With plain readings, the tall rower would get 13.78, a size that no shop sells. Answer C is what should happen, and it would give three different sizes.

</details>

So it looks as if everybody who comes alone reaches the network as 0 and 0. To the network, each of them is exactly average.

## 4. Eight sizes by hand

What happens in a group? You work out all eight sizes by hand, as you did for Ilse, and put them beside the slips.

| Ten o'clock | Kilograms | Centimetres | By hand | Slip |
|---|:---:|:---:|:---:|:---:|
| Ilse | 64 | 168 | 5.36 | 6.95 |
| First grandchild | 36 | 144 | 3.48 | 5.07 |
| Second grandchild | 26 | 126 | 2.62 | 4.21 |
| Third grandchild | 22 | 114 | 2.18 | 3.77 |

| Noon | Kilograms | Centimetres | By hand | Slip |
|---|:---:|:---:|:---:|:---:|
| Ilse | 64 | 168 | 5.36 | 3.63 |
| First rower | 92 | 190 | 7.20 | 5.47 |
| Second rower | 86 | 184 | 6.78 | 5.05 |
| Third rower | 98 | 194 | 7.58 | 5.85 |

> **Case question 5.** Compare the last two columns of each table. What do you find?
>
> - **A.** People got each other's sizes, so the program mixes up the rows
> - **B.** Within a group, all four are wrong by the same amount
> - **C.** All eight are wrong by the same amount, so the last bias is wrong

<details>
<summary>Check your answer</summary>

**B.** At ten, every slip is 1.59 too high. At noon, every slip is 1.73 too low. If sizes had been swapped, you would find the right numbers beside the wrong people, and you do not. A wrong bias would add the same amount to every guest of the day. It could not be too high at ten and too low at noon.

</details>

The heavier people still get the larger sizes, and the steps between them are right. The whole group has only been moved, up or down.

The helper has been adding up numbers on the back of a slip. "Here is something odd," they say. "Take the four sizes from ten o'clock. Their average is 5.00. Now take the four from noon."

It is 5.00 as well.

> **Case question 6.** The note says "Subtract the averages". Which averages does the new program subtract?
>
> - **A.** The averages of last summer, 60 and 160
> - **B.** For each person, the average of that person's own two readings
> - **C.** The averages of the people who are on the slip

<details>
<summary>Check your answer</summary>

**C.** At noon, the four people weigh 85 kilograms on average and are 184 centimetres tall. For Ilse that gives $64 - 85 = -21$ and $168 - 184 = -16$, and the two layers turn this into 3.63.

It also explains the visitors who came alone. One person is their own average, and $98 - 98 = 0$. Answer A would give the sizes that you worked out by hand. Answer B would give the tall rower $-48$ and $48$, and not two zeros.

</details>

So Ilse was heavy among her grandchildren and light among the rowers. The network never heard how heavy she is. It heard how heavy she is *for this group*.

The layers keep the rows apart. An average down the columns mixes them.

The average of 5.00 fits as well. Without anything between the layers, the network is one weighted sum plus a constant. So a group whose inputs average 0 gets sizes that average 5, the answer for 0 and 0.

## 5. Eight hundred right answers

The new program was written by Robin, who helps at the hut on Saturdays. They come over at once, and they are upset.

"But I tested it! I had the table of last summer's 800 guests. I put all of them through in one go, and compared the sizes with the old program. Every single one was right."

You repeat the test, and Robin is telling the truth. All 800 sizes agree.

> **Case question 7.** Why did this test find nothing?
>
> - **A.** The averages of these 800 people *are* 60 and 160
> - **B.** With 800 people, small errors cancel each other out
> - **C.** The program works for large groups, and fails for groups of four

<details>
<summary>Check your answer</summary>

**A.** The right numbers and the wrong rule gave the same result on this one table. Nothing had to cancel: each of the 800 sizes was right by itself. C sounds similar, but the number of people is not what counts. A school class of 30 children would all get jackets that are too large.

</details>

Robin looks at the program again, and brightens.

> **Find the mistake.** "I know what it is! I take the averages down the columns, and I forgot `keepdims=True`. So I get a flat array with two numbers, and it lines up with the wrong axis. I will add the argument, and then we can open again." What is wrong with that?

<details>
<summary>Show the mistake</summary>

**The two numbers already line up correctly.** The table has one row per person and two columns. A flat array of shape $(2,)$ acts as a row, so the first average meets the kilograms and the second meets the centimetres. That is what Robin wanted. With `keepdims=True` the shape is $(1, 2)$, and every slip stays the same. We ran both.

The argument does no harm, and it is a good habit. It settles *where* the averages go. The trouble here is *whose* averages they are.

</details>

## 6. Which repair goes in?

It is half past one, and the sun is out. Three plans are on the table:

- **Plan A.** Nobody goes through alone. Guests wait until there are at least four.
- **Plan B.** The program keeps two fixed numbers, 60 and 160, beside the weights. It subtracts them from everybody.
- **Plan C.** The program uses the average of all guests who have come so far that day, the present group included.

> **Case question 8.** Which plan do you sign?
>
> - **A.** Plan A
> - **B.** Plan B
> - **C.** Plan C

<details>
<summary>Check your answer</summary>

**B.** With fixed numbers, a person's size depends on that person only. Ilse gets 5.36 alone, with the children and with the rowers. The other six get their sizes from the "by hand" column.

Plan A forbids the slips with 5.00 and repairs nothing. Both groups this morning had four people.

Plan C is better than it looks at noon. Only these two groups have come so far. Their eight lines average 61 kilograms and 161 centimetres, and Ilse gets 5.29. But the first group of the day still has only itself. At ten o'clock Ilse would have been a 7 again, and the smallest child would have worn a 4 instead of a 2.

</details>

Robin writes the two numbers into the program. Before it may print a slip again, you ask for a new test. The same person goes through alone, in a light group and in a heavy group, and has to get the same size three times. It must also be the size that you worked out by hand. The old test with 800 guests stays too, because each of the two finds mistakes that the other misses.

And the helper goes on closing each jacket and pulling at the shoulders. A slip is a suggestion.

<details>
<summary>Close the case</summary>

The network was built for differences from last summer's average guest. On Saturday it got a new program, which takes a whole group at once. The note said "Subtract the averages", and the program took the averages of the group in front of it. So everybody was measured against their company. A light group got jackets that were too large, a heavy group got jackets that were too small, and anybody who came alone got a 5.

| Suspect | Verdict | What decided it |
|---|---|---|
| The scale and the height rod | innocent | the same correct readings on both slips |
| The jackets | innocent | the slips were wrong before anybody took a jacket |
| The numbers in the network | innocent | the same as in May, and by hand they give Ilse the size that fits |
| The new program | guilty, but it mixed up nobody | the order made no difference, and every group averaged 5.00 |

**What you still do not know.** It rained on Saturday, and eleven guests came. They are all back on land, but nobody kept their slips, so you cannot say who wore a wrong jacket. You also do not know how well two readings describe a person of an unusual build. That is one more reason for the check by hand. And if the owner measures new guests one day, 60 and 160 may not be changed alone. The weights and biases were chosen to go with them.

</details>

At two o'clock the seventh swan leaves the jetty, with Ilse, her three friends and four jackets that fit.

Keep two questions from this case. Would this row get the same answer if the other rows were different? And could my test have come out wrong at all, if the fault had been there?

## What to read next

- [Post 05 - Array summation, keepdims, and broadcasting](nn-005), if you agreed with Robin. Its Section 4 shows why a flat array acts as a row.
- [Post 03 - Stacking layers and the forward pass](nn-003), if the average of 5.00 surprised you. Its Section 4 turns two layers into one.
- [Post 06 - Activation functions: ReLU and Softmax](nn-006) opens Part II, and puts something between the layers.
