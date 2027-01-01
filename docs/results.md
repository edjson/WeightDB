# Results

On these questions weights do not beat a database. A lookup that puts the stored rows in the prompt answers about as accurately and as fast as WeightDB, and its writes show at once. While 5 percent of the operations are writes, WeightDB takes 1.6 to 3.6 times as long to answer as the lookup. With WeightDB the median write takes 32.5 to 261 seconds to show, depending on the model and the dataset.

In accuracy WeightDB wins 11 of 48 comparisons, ties 26 and loses 11. Weights help in three places:

- **On the smallest model.** 6 of the 11 wins are on Llama 3.2 1B, which often gets a fact wrong that stands in its prompt. Three of them are over long context, two over RAG and one over the lookup.
- **On answer time against a long prompt.** While nothing is written, WeightDB answers faster than long context in all 12 cells, 1.2 to 5.1 times as fast.
- **On writes against one big adapter.** With four shards a write shows 2 to 3.1 times as fast as with one LoRA for all facts, in all 12 cells. WeightDB beats One LoRA on accuracy in no cell.

8 of the 11 losses are on TOFU and have one cause. 14 of its 268 questions do not give the full name of the author they ask about, so they reach no shard.

## What was compared

Six systems answer the same questions about the same 400 facts, with the same base model.

| System | Where the facts are | What a write does |
|---|---|---|
| WeightDB | in the weights of four shards | trains the subject's shard again |
| One LoRA | in the weights of one adapter for all 400 | trains the adapter again |
| Database lookup | in a table. The rows of the subject a question names go in the prompt | changes a row |
| RAG | in a table. The four rows closest to the question go in the prompt | changes a row and its embedding |
| Long context | in every prompt, all 400 | changes a row |
| Database alone | in a table, and no model is asked | changes a row |

Database alone is the upper bound and not a rival. It is told which subject and relation each question is about, which no real question says.

WeightDB and the database lookup share one router. It finds a stored subject in the question, and then turns the question away if its embedding is far from that of every relation the subject has. RAG searches with the same embedding model, bge-small.

**Models.** Qwen3-1.7B, Llama 3.2 1B Instruct, Gemma 4 E2B Instruct and the base model of Olmicro 2.7B, each at the revision in `weightdb/configs/models`.

**Facts.** Each run loads 400 facts from one dataset.

- TOFU has made-up authors, 20 facts each, and most answers are full sentences. Every run loads authors 180 to 199, who have a new value for every fact.
- PopQA has short facts about real people, places and works. Each seed draws 400 of its 13,063.
- MQuAKE-Remastered has the facts behind multi-hop questions, many with a second value to change them to. Each seed draws 400.

**Questions.** No shard was trained on the exact question it is asked. How far the two are apart depends on the dataset. On PopQA and MQuAKE a question comes from another template than those in training. On TOFU it is the dataset's own question, which the shards and One LoRA do train on, with a sentence around it such as "I'd like to check a fact" and at most its first words changed. So TOFU does not show that a shard understands a question put in new words, and its wording favors the two systems that train.

**Work.** Workload C asks 300 questions. Workload B has 300 operations, and each has a 5 percent chance of being an update. The three seeds drew 12, 15 and 16. A few facts get most of the questions. The fact is drawn by a Zipf law with YCSB's exponent of 0.99, so the most asked of the 400 gets about 15 percent of the questions. In B, training and answering share one card and one process until the last question. Training that is still owed then has the card to itself. About half of WeightDB's writes and four in five of One LoRA's were seen only after that, so under questions that never stop they would take longer. The server and its trainer are two processes, and the grid did not measure that.

**Hardware.** Every run of the grid had one NVIDIA L40S to itself.

## How a win is decided

A cell is one model on one dataset, run with seeds 0, 1 and 2. In each cell WeightDB wins, ties or loses against each rival four times.

- **Accuracy** is the share of C's facts answered right. Each fact counts once, by its first answer in the lowest seed that asks about it, because a second answer about the same fact is no new evidence. WeightDB wins if the 95% interval of the difference on the same facts lies above zero, and loses if it lies below.
- **Answer time** is C's median. WeightDB wins if its slowest seed is faster than the rival's fastest, and loses if its fastest is slower than the rival's slowest.
- **Answer time with writes** is B's median, judged the same way.
- **Write** is B's median time from a write until a version trained after it is live, judged the same way. A value that is replaced before its training starts is never seen itself. Its write counts until the version with the newer value.

These rules were fixed before the runs, but for answer time with writes, which was added after them. The repository got the rules and the results at the same time, so its history cannot show that. With 12 cells and four rivals there are 48 comparisons of accuracy, so chance alone would decide about two of them. For times chance decides more: with three seeds a side, the rule finds a winner in about one of ten comparisons of equally fast systems.

A seed counts only if all of its runs finished, no training was left over when C began, and such a version went live after every write. No seed was left out.

## How an answer is graded

An answer is right when it says what the database held as the question was asked. Two steps decide that.

1. **Words.** A PopQA or MQuAKE answer is right when it contains the stored value, or another name the dataset lists for it, outside the subject's own name. "I don't know who makes the Ford Mustang" does not name Ford. A TOFU answer is right when it gives at least half of the words that state the fact. Where three words or fewer state it, all of them have to be there, and so does every number among them. A word or number that the dataset's other choices for the fact share does not count, so a wrong year can pass. An answer that gives an earlier value is an old answer. An empty answer is wrong.
2. **Meaning.** Then every answer was read, except old answers and those that are the stored value word for word. An answer counts as right if it says the same as the stored fact in other words, and as wrong if it only has the right words. "Meredith Grey is the creator of Shonda Rhimes" names the right person and says the reverse.

The second step came after the runs, and it changes the result. A shard mostly repeats the sentence it was trained on. A system that reads the fact in its prompt says it in its own words, and the first step often calls that wrong. At first only the answers that the words call wrong were read. A review then found answers that state the fact backwards among those the words call right, so these were read too. In the grid the reading changed these verdicts:

| System | From wrong to right | From right to wrong |
|---|---|---|
| WeightDB | 23 | 120 |
| One LoRA | 17 | 116 |
| Database lookup | 940 | 91 |
| RAG | 916 | 270 |
| Long context | 983 | 140 |

The rules for a win stayed as they were.

| Accuracy of WeightDB against | By words alone | By meaning |
|---|---|---|
| One LoRA | 7 tie, 5 loss | 7 tie, 5 loss |
| Database lookup | 7 win, 4 tie, 1 loss | 1 win, 9 tie, 2 loss |
| RAG | 7 win, 5 tie | 3 win, 7 tie, 2 loss |
| Long context | 9 win, 3 tie | 7 win, 3 tie, 2 loss |

Every other number on this page about the grid and about the workloads with more writes is by meaning. The sections on shards and on runs of writes use the words alone.

The readers were Claude models, not people. They saw the question, the stored fact and the answer, but not which system gave it. The 12,025 different answers of the grid and of the workloads with more writes got 10,419 labels from one reading, 1,536 from two and 70 from three. An answer that the words call right took a second reading when the first reader called it wrong or close, and a third when the two differed. Some answers that the words call wrong have two or three readings as well, and the checks described next account for only part of them. On PopQA and MQuAKE, right answers that use the same sentence with other names were read once, on one example.

Answers with a known label were mixed in unmarked. Among the answers that the words call wrong, the readers gave 319 of 320 the label they already had. Among those they call right it was 115 of 120. One reader there missed three of 14, below the 90 percent set beforehand. A new reader of the same answers missed the same three, and those were settled by a third.

Some garbled sentences can be read either way, such as "Kyrgyzstan Cup is a sport of association football". The readers marked such answers as close. With every answer that any reader marked counted as right, WeightDB wins 10 comparisons, ties 28 and loses 10. With every one counted as wrong it wins 13, ties 26 and loses 9. The labels are in [results/grid/labels.jsonl](../results/grid/labels.jsonl), one final label for each answer. The close marks and the raw outputs of the runs are not in the repository, so these two counts cannot be made again from it.

## The grid

The median cell, with the lowest and the highest of the 12:

| System | Right, % | Answer time, ms | Right with writes, % | Answer time with writes, ms | Write seen after, s | Training a write, s | Load, s |
| --- | --- | --- | --- | --- | --- | --- | --- |
| WeightDB | 97.9 (94.4 to 100) | 275 (87.0 to 872) | 86.8 (78.9 to 93.1) | 659 (284 to 2,009) | 75.0 (32.5 to 261) | 21.7 (8.6 to 51.2) | 359 (144 to 823) |
| One LoRA | 99.5 (97.2 to 100) | 247 (76.6 to 861) | 81.1 (76.5 to 88.4) | 626 (204 to 2,184) | 176 (100 to 516) | 25.6 (11.5 to 65.4) | 257 (90.5 to 494) |
| Database lookup | 97.8 (89.9 to 100) | 263 (80.4 to 1,250) | 98.8 (87.4 to 100) | 259 (81.0 to 1,296) | 0 | 0 | 0.0 |
| RAG | 98.5 (82.2 to 100) | 251 (80.6 to 964) | 99.5 (69.4 to 100) | 252 (84.4 to 1,069) | 0 | 0 | 1.1 (1.1 to 1.2) |
| Long context | 97.4 (35.4 to 99.3) | 635 (152 to 4,409) | 97.2 (44.9 to 99.6) | 637 (151 to 4,538) | 0 | 0 | 0.0 |
| Database alone | 100 | 0.1 | 100 | 0.1 | 0 | 0 | 0.0 |

In how many cells WeightDB wins, ties and loses:

| Against | Accuracy | Answer time | Answer time with writes | Write |
| --- | --- | --- | --- | --- |
| One LoRA | 7 tie, 5 loss | 9 tie, 3 loss | 6 tie, 6 loss | 12 win |
| Database lookup | 1 win, 9 tie, 2 loss | 1 win, 9 tie, 2 loss | 12 loss | 12 loss |
| RAG | 3 win, 7 tie, 2 loss | 9 tie, 3 loss | 12 loss | 12 loss |
| Long context | 7 win, 3 tie, 2 loss | 12 win | 5 win, 1 tie, 6 loss | 12 loss |

<details>
<summary>All 48 comparisons</summary>

Cell by cell, with the difference in accuracy in points and the ratios of the answer times:

| Cell | Against | Accuracy | Answer time | Answer time with writes | Write |
| --- | --- | --- | --- | --- | --- |
| gemma-4-e2b-it, mquake | One LoRA | tie +0.0 [-1.1, +1.1] | loss 1.10x | loss 1.17x | win |
| gemma-4-e2b-it, mquake | Database lookup | tie +0.0 [-1.1, +1.1] | loss 1.09x | loss 2.77x | loss |
| gemma-4-e2b-it, mquake | RAG | tie +0.0 [-1.1, +1.1] | loss 1.09x | loss 2.77x | loss |
| gemma-4-e2b-it, mquake | Long context | win +1.1 [+0.0, +2.9] | win 0.82x | loss 2.07x | loss |
| gemma-4-e2b-it, popqa | One LoRA | loss -1.1 [-2.8, -0.0] | tie 1.13x | loss 1.12x | win |
| gemma-4-e2b-it, popqa | Database lookup | loss -1.6 [-3.5, -0.6] | loss 1.09x | loss 2.71x | loss |
| gemma-4-e2b-it, popqa | RAG | tie -0.5 [-2.6, +1.4] | loss 1.09x | loss 2.70x | loss |
| gemma-4-e2b-it, popqa | Long context | tie +0.5 [-1.5, +2.7] | win 0.84x | loss 2.10x | loss |
| gemma-4-e2b-it, tofu | One LoRA | loss -5.2 [-8.6, -3.1] | tie 1.04x | tie 0.85x | win |
| gemma-4-e2b-it, tofu | Database lookup | tie +0.4 [-1.0, +2.1] | tie 1.01x | loss 2.41x | loss |
| gemma-4-e2b-it, tofu | RAG | loss -5.2 [-8.6, -3.1] | tie 1.02x | loss 2.48x | loss |
| gemma-4-e2b-it, tofu | Long context | loss -4.5 [-7.8, -2.1] | win 0.31x | win 0.76x | loss |
| llama-3.2-1b-instruct, mquake | One LoRA | tie -0.3 [-1.6, +0.8] | loss 1.14x | loss 1.42x | win |
| llama-3.2-1b-instruct, mquake | Database lookup | tie +0.8 [-1.7, +3.5] | tie 1.08x | loss 3.57x | loss |
| llama-3.2-1b-instruct, mquake | RAG | win +9.6 [+6.0, +13.5] | tie 1.08x | loss 3.42x | loss |
| llama-3.2-1b-instruct, mquake | Long context | win +5.3 [+2.2, +8.8] | win 0.56x | loss 1.88x | loss |
| llama-3.2-1b-instruct, popqa | One LoRA | tie +0.3 [-1.0, +1.7] | loss 1.20x | loss 1.31x | win |
| llama-3.2-1b-instruct, popqa | Database lookup | tie +1.6 [-0.6, +4.1] | tie 1.07x | loss 3.21x | loss |
| llama-3.2-1b-instruct, popqa | RAG | win +16.2 [+12.2, +20.6] | tie 1.08x | loss 3.29x | loss |
| llama-3.2-1b-instruct, popqa | Long context | win +18.1 [+14.2, +22.5] | win 0.62x | loss 1.87x | loss |
| llama-3.2-1b-instruct, tofu | One LoRA | loss -5.2 [-8.6, -3.1] | tie 1.07x | tie 0.64x | win |
| llama-3.2-1b-instruct, tofu | Database lookup | win +4.9 [+2.9, +8.1] | tie 0.93x | loss 2.48x | loss |
| llama-3.2-1b-instruct, tofu | RAG | tie +3.4 [-1.0, +7.9] | tie 1.04x | loss 2.75x | loss |
| llama-3.2-1b-instruct, tofu | Long context | win +59.3 [+52.5, +65.5] | win 0.24x | tie 0.68x | loss |
| olmicro-2.7b-base, mquake | One LoRA | tie +0.0 [-1.1, +1.1] | tie 1.09x | loss 1.04x | win |
| olmicro-2.7b-base, mquake | Database lookup | tie +0.0 [-1.1, +1.1] | tie 1.07x | loss 1.97x | loss |
| olmicro-2.7b-base, mquake | RAG | tie +0.3 [-0.8, +1.6] | tie 1.01x | loss 1.86x | loss |
| olmicro-2.7b-base, mquake | Long context | win +1.4 [+0.3, +3.2] | win 0.39x | win 0.70x | loss |
| olmicro-2.7b-base, popqa | One LoRA | tie +0.3 [-1.0, +1.7] | tie 1.04x | tie 1.05x | win |
| olmicro-2.7b-base, popqa | Database lookup | loss -2.2 [-4.3, -1.1] | tie 1.03x | loss 1.99x | loss |
| olmicro-2.7b-base, popqa | RAG | tie -0.5 [-2.7, +1.5] | tie 1.01x | loss 1.97x | loss |
| olmicro-2.7b-base, popqa | Long context | tie +0.5 [-1.9, +3.1] | win 0.38x | win 0.72x | loss |
| olmicro-2.7b-base, tofu | One LoRA | loss -4.9 [-8.3, -2.4] | tie 1.01x | tie 1.00x | win |
| olmicro-2.7b-base, tofu | Database lookup | tie +0.7 [-0.7, +2.7] | win 0.70x | loss 1.55x | loss |
| olmicro-2.7b-base, tofu | RAG | tie -3.0 [-6.6, +0.3] | tie 0.90x | loss 1.88x | loss |
| olmicro-2.7b-base, tofu | Long context | loss -4.1 [-7.6, -1.2] | win 0.20x | win 0.44x | loss |
| qwen3-1.7b, mquake | One LoRA | tie +0.0 [-1.1, +1.1] | tie 1.07x | loss 1.10x | win |
| qwen3-1.7b, mquake | Database lookup | tie +0.0 [-1.1, +1.1] | tie 1.09x | loss 2.73x | loss |
| qwen3-1.7b, mquake | RAG | tie +0.0 [-1.1, +1.1] | loss 1.09x | loss 2.73x | loss |
| qwen3-1.7b, mquake | Long context | win +1.7 [+0.6, +3.6] | win 0.62x | loss 1.54x | loss |
| qwen3-1.7b, popqa | One LoRA | tie +0.3 [-1.0, +1.7] | tie 1.11x | tie 1.07x | win |
| qwen3-1.7b, popqa | Database lookup | tie +0.3 [-1.4, +2.1] | tie 1.10x | loss 2.60x | loss |
| qwen3-1.7b, popqa | RAG | win +2.2 [+0.6, +4.4] | tie 1.10x | loss 2.45x | loss |
| qwen3-1.7b, popqa | Long context | win +11.0 [+7.9, +14.7] | win 0.71x | loss 1.67x | loss |
| qwen3-1.7b, tofu | One LoRA | loss -4.5 [-7.8, -2.1] | tie 1.02x | tie 0.78x | win |
| qwen3-1.7b, tofu | Database lookup | tie +0.7 [-1.4, +3.1] | tie 0.98x | loss 2.25x | loss |
| qwen3-1.7b, tofu | RAG | loss -5.2 [-8.7, -2.7] | tie 0.96x | loss 2.22x | loss |
| qwen3-1.7b, tofu | Long context | tie +3.0 [-1.2, +7.4] | win 0.23x | win 0.52x | loss |

</details>

<details>
<summary>All 12 cells</summary>

### gemma-4-e2b-it, mquake

Seeds 0, 1, 2. 356 facts asked about on C. WeightDB answered from: shard 100%.

| System | Right, % | Answer time, ms | Right with writes, % | Old answers, % | Answer time with writes, ms | Write seen after, s | Training a write, s | Load, s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| WeightDB | 100.0 [98.9, 100.0] | 286 (283 to 299) | 87.7 (80.6 to 97.6) | 12.3 (2.4 to 19.4) | 724 (714 to 729) | 104 (84.3 to 113) | 22.8 (18.4 to 27.2) | 504 (502 to 529) |
| One LoRA | 100.0 [98.9, 100.0] | 259 (258 to 275) | 81.1 (75.4 to 95.8) | 18.9 (4.2 to 24.6) | 622 (606 to 626) | 220 (215 to 228) | 25.8 (24.1 to 31.6) | 388 (387 to 388) |
| Database lookup | 100.0 [98.9, 100.0] | 262 (259 to 263) | 100 | 0 | 261 (261 to 278) | 0 | 0 | 0.0 |
| RAG | 100.0 [98.9, 100.0] | 261 (258 to 263) | 100 | 0 | 262 (259 to 262) | 0 | 0 | 1.1 |
| Long context | 98.9 [97.1, 99.6] | 349 (347 to 351) | 98.9 (98.6 to 100) | 0 | 349 (346 to 351) | 0 | 0 | 0.0 |
| Database alone | 100.0 [98.9, 100.0] | 0.1 | 100 | 0 | 0.1 | 0 | 0 | 0.0 |

### gemma-4-e2b-it, popqa

Seeds 0, 1, 2. 365 facts asked about on C. WeightDB answered from: shard 100%.

| System | Right, % | Answer time, ms | Right with writes, % | Old answers, % | Answer time with writes, ms | Write seen after, s | Training a write, s | Load, s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| WeightDB | 98.4 [96.5, 99.2] | 263 (246 to 287) | 84.9 (78.9 to 93.4) | 13.3 (6.2 to 20.4) | 655 (637 to 665) | 96.0 (71.0 to 129) | 20.6 (15.5 to 22.4) | 496 (479 to 516) |
| One LoRA | 99.5 [98.0, 99.8] | 234 (221 to 260) | 79.6 (75.4 to 83.7) | 19.3 (16.0 to 24.6) | 582 (549 to 613) | 217 (211 to 227) | 25.4 (23.3 to 30.6) | 380 (377 to 382) |
| Database lookup | 100.0 [99.0, 100.0] | 241 | 100 | 0 | 241 (239 to 257) | 0 | 0 | 0.0 |
| RAG | 98.9 [97.2, 99.6] | 241 (239 to 244) | 100 (99.6 to 100) | 0 | 242 (242 to 256) | 0 | 0 | 1.1 |
| Long context | 97.8 [95.7, 98.9] | 313 (295 to 314) | 99.6 (98.9 to 100) | 0 | 312 (290 to 313) | 0 | 0 | 0.0 |
| Database alone | 100.0 [99.0, 100.0] | 0.1 | 100 | 0 | 0.1 | 0 | 0 | 0.0 |

### gemma-4-e2b-it, tofu

Seeds 0, 1, 2. 268 facts asked about on C. WeightDB answered from: shard 96%, base 4%.

| System | Right, % | Answer time, ms | Right with writes, % | Old answers, % | Answer time with writes, ms | Write seen after, s | Training a write, s | Load, s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| WeightDB | 94.8 [91.4, 96.9] | 749 (706 to 775) | 91.7 (84.9 to 94.7) | 4.5 (3.9 to 10.9) | 1,847 (1,818 to 2,302) | 100 (90.2 to 105) | 45.4 (38.1 to 46.2) | 611 (610 to 611) |
| One LoRA | 100.0 [98.6, 100.0] | 720 (666 to 744) | 87.0 (86.7 to 93.1) | 13.0 (6.9 to 13.3) | 2,184 (1,777 to 2,330) | 264 (199 to 278) | 54.0 (48.9 to 66.6) | 481 (480 to 482) |
| Database lookup | 94.4 [91.0, 96.6] | 742 (691 to 815) | 95.8 (95.1 to 98.6) | 0 | 767 (701 to 836) | 0 | 0 | 0.0 |
| RAG | 100.0 [98.6, 100.0] | 737 (673 to 807) | 100 | 0 | 746 (678 to 781) | 0 | 0 | 1.2 |
| Long context | 99.3 [97.3, 99.8] | 2,405 (2,321 to 2,519) | 99.3 (98.3 to 100) | 0 | 2,441 (2,320 to 2,563) | 0 | 0 | 0.0 |
| Database alone | 100.0 [98.6, 100.0] | 0.1 | 100 | 0 | 0.1 | 0 | 0 | 0.0 |

### llama-3.2-1b-instruct, mquake

Seeds 0, 1, 2. 356 facts asked about on C. WeightDB answered from: shard 100%.

| System | Right, % | Answer time, ms | Right with writes, % | Old answers, % | Answer time with writes, ms | Write seen after, s | Training a write, s | Load, s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| WeightDB | 96.9 [94.6, 98.3] | 87.0 (86.1 to 92.8) | 84.2 (79.6 to 96.5) | 12.6 (1.7 to 15.8) | 289 (287 to 316) | 40.4 (29.3 to 43.9) | 8.6 (7.6 to 10.6) | 145 (144 to 151) |
| One LoRA | 97.2 [94.9, 98.5] | 76.6 (76.4 to 77.2) | 78.2 (73.9 to 94.1) | 18.9 (4.2 to 24.6) | 204 (198 to 208) | 102 (102 to 106) | 11.5 (10.6 to 14.2) | 90.9 (90.0 to 91.3) |
| Database lookup | 96.1 [93.5, 97.6] | 80.4 (79.3 to 90.9) | 95.8 (94.0 to 95.8) | 0.7 (0.4 to 1.8) | 81.0 (80.5 to 85.6) | 0 | 0 | 0.0 |
| RAG | 87.4 [83.5, 90.4] | 80.6 (80.0 to 97.5) | 69.4 (63.9 to 91.9) | 2.8 (0.7 to 16.2) | 84.4 (80.2 to 103) | 0 | 0 | 1.1 |
| Long context | 91.6 [88.2, 94.0] | 155 (150 to 161) | 91.2 (80.6 to 92.4) | 1.8 (0 to 11.6) | 154 (151 to 161) | 0 | 0 | 0.0 |
| Database alone | 100.0 [98.9, 100.0] | 0.1 | 100 | 0 | 0.1 | 0 | 0 | 0.0 |

### llama-3.2-1b-instruct, popqa

Seeds 0, 1, 2. 365 facts asked about on C. WeightDB answered from: shard 100%.

| System | Right, % | Answer time, ms | Right with writes, % | Old answers, % | Answer time with writes, ms | Write seen after, s | Training a write, s | Load, s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| WeightDB | 98.4 [96.5, 99.2] | 94.4 (88.6 to 101) | 86.0 (79.6 to 95.1) | 9.8 (4.2 to 20.4) | 284 (280 to 307) | 38.7 (33.1 to 44.6) | 8.7 (7.7 to 10.4) | 144 (142 to 150) |
| One LoRA | 98.1 [96.1, 99.1] | 78.6 (78.3 to 86.2) | 76.5 (75.4 to 83.0) | 19.3 (16.0 to 24.6) | 216 (209 to 234) | 103 (99.3 to 104) | 11.6 (10.8 to 14.0) | 90.5 (90.0 to 90.8) |
| Database lookup | 96.7 [94.3, 98.1] | 87.9 (82.2 to 89.6) | 97.6 (94.7 to 97.9) | 0 (0 to 1.1) | 88.3 (86.6 to 90.3) | 0 | 0 | 0.0 |
| RAG | 82.2 [77.9, 85.8] | 87.5 (81.9 to 95.0) | 83.9 (80.3 to 85.4) | 0 | 86.2 (81.7 to 93.2) | 0 | 0 | 1.1 |
| Long context | 80.3 [75.9, 84.0] | 152 (151 to 158) | 80.0 (78.5 to 88.2) | 0 (0 to 1.8) | 151 (151 to 152) | 0 | 0 | 0.0 |
| Database alone | 100.0 [99.0, 100.0] | 0.1 | 100 | 0 | 0.1 | 0 | 0 | 0.0 |

### llama-3.2-1b-instruct, tofu

Seeds 0, 1, 2. 268 facts asked about on C. WeightDB answered from: shard 96%, base 4%.

| System | Right, % | Answer time, ms | Right with writes, % | Old answers, % | Answer time with writes, ms | Write seen after, s | Training a write, s | Load, s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| WeightDB | 94.8 [91.4, 96.9] | 245 (214 to 251) | 92.7 (84.9 to 95.1) | 3.5 (3.5 to 10.9) | 638 (628 to 931) | 32.5 (24.1 to 40.0) | 18.7 (14.8 to 18.8) | 175 |
| One LoRA | 100.0 [98.6, 100.0] | 229 (199 to 245) | 88.4 (87.7 to 93.8) | 11.6 (6.2 to 12.3) | 1,001 (706 to 1,123) | 100 (100 to 115) | 22.5 (20.5 to 32.6) | 105 |
| Database lookup | 89.9 [85.7, 93.0] | 265 (225 to 328) | 87.4 (85.6 to 91.0) | 0 | 257 (223 to 296) | 0 | 0 | 0.0 |
| RAG | 91.4 [87.5, 94.2] | 236 (206 to 283) | 88.7 (87.7 to 92.7) | 0 | 232 (202 to 295) | 0 | 0 | 1.2 |
| Long context | 35.4 [30.0, 41.3] | 1,024 (832 to 1,344) | 44.9 (34.4 to 48.9) | 0 (0 to 1.4) | 935 (817 to 1,342) | 0 | 0 | 0.0 |
| Database alone | 100.0 [98.6, 100.0] | 0.1 | 100 | 0 | 0.1 | 0 | 0 | 0.0 |

### olmicro-2.7b-base, mquake

Seeds 0, 1, 2. 356 facts asked about on C. WeightDB answered from: shard 100%.

| System | Right, % | Answer time, ms | Right with writes, % | Old answers, % | Answer time with writes, ms | Write seen after, s | Training a write, s | Load, s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| WeightDB | 100.0 [98.9, 100.0] | 366 (359 to 379) | 81.1 (75.7 to 96.2) | 18.9 (3.8 to 24.3) | 666 (665 to 678) | 194 (147 to 226) | 30.3 (29.2 to 30.5) | 656 (647 to 673) |
| One LoRA | 100.0 [98.9, 100.0] | 337 (335 to 363) | 81.1 (75.4 to 95.8) | 18.9 (4.2 to 24.6) | 641 (622 to 654) | 402 | 34.2 (33.0 to 41.5) | 401 (399 to 411) |
| Database lookup | 100.0 [98.9, 100.0] | 341 (339 to 365) | 100 (99.7 to 100) | 0 | 338 (334 to 356) | 0 | 0 | 0.0 |
| RAG | 99.7 [98.4, 100.0] | 364 (344 to 369) | 99.7 (99.6 to 100) | 0 | 358 (342 to 361) | 0 | 0 | 1.1 |
| Long context | 98.6 [96.8, 99.4] | 948 (896 to 1,020) | 96.8 (84.9 to 98.3) | 2.1 (0.7 to 2.5) | 953 (938 to 984) | 0 | 0 | 0.0 |
| Database alone | 100.0 [98.9, 100.0] | 0.1 | 100 | 0 | 0.1 | 0 | 0 | 0.0 |

### olmicro-2.7b-base, popqa

Seeds 0, 1, 2. 365 facts asked about on C. WeightDB answered from: shard 100%.

| System | Right, % | Answer time, ms | Right with writes, % | Old answers, % | Answer time with writes, ms | Write seen after, s | Training a write, s | Load, s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| WeightDB | 97.5 [95.4, 98.7] | 353 (331 to 369) | 78.9 (73.2 to 84.7) | 19.3 (14.6 to 24.6) | 664 (628 to 688) | 174 (170 to 201) | 28.1 (23.4 to 38.5) | 639 (633 to 677) |
| One LoRA | 97.3 [95.0, 98.5] | 340 (299 to 359) | 78.6 (75.4 to 83.0) | 19.3 (16.0 to 23.2) | 630 (610 to 639) | 384 (377 to 394) | 33.2 (31.0 to 40.7) | 394 (392 to 397) |
| Database lookup | 99.7 [98.5, 100.0] | 344 (336 to 344) | 100 (99.3 to 100) | 0 | 334 (326 to 335) | 0 | 0 | 0.0 |
| RAG | 98.1 [96.1, 99.1] | 348 (347 to 366) | 97.6 (96.5 to 99.3) | 0 | 337 (337 to 340) | 0 | 0 | 1.1 |
| Long context | 97.0 [94.7, 98.3] | 922 (917 to 989) | 97.5 (96.8 to 97.9) | 0 (0 to 0.4) | 924 (917 to 986) | 0 | 0 | 0.0 |
| Database alone | 100.0 [99.0, 100.0] | 0.1 | 100 | 0 | 0.1 | 0 | 0 | 0.0 |

### olmicro-2.7b-base, tofu

Seeds 0, 1, 2. 268 facts asked about on C. WeightDB answered from: shard 96%, base 4%.

| System | Right, % | Answer time, ms | Right with writes, % | Old answers, % | Answer time with writes, ms | Write seen after, s | Training a write, s | Load, s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| WeightDB | 94.8 [91.4, 96.9] | 872 (759 to 882) | 85.8 (80.3 to 86.7) | 11.9 (10.4 to 15.5) | 2,009 (1,726 to 2,104) | 261 (228 to 261) | 51.2 (46.6 to 64.9) | 823 (823 to 826) |
| One LoRA | 99.6 [97.9, 99.9] | 861 (723 to 866) | 84.0 (80.7 to 84.2) | 16.0 (15.5 to 19.3) | 2,011 (1,688 to 2,035) | 516 (441 to 553) | 65.4 (59.1 to 80.0) | 494 (494 to 497) |
| Database lookup | 94.0 [90.5, 96.3] | 1,250 (1,148 to 1,330) | 95.5 (95.1 to 97.2) | 0 (0 to 0.4) | 1,296 (1,151 to 1,331) | 0 | 0 | 0.0 |
| RAG | 97.8 [95.2, 99.0] | 964 (834 to 1,053) | 97.6 (95.8 to 98.2) | 0 | 1,069 (894 to 1,185) | 0 | 0 | 1.2 |
| Long context | 98.9 [96.8, 99.6] | 4,409 (4,400 to 4,588) | 99.3 (97.5 to 99.3) | 0 | 4,538 (4,437 to 4,574) | 0 | 0 | 0.0 |
| Database alone | 100.0 [98.6, 100.0] | 0.1 | 100 | 0 | 0.1 | 0 | 0 | 0.0 |

### qwen3-1.7b, mquake

Seeds 0, 1, 2. 356 facts asked about on C. WeightDB answered from: shard 100%.

| System | Right, % | Answer time, ms | Right with writes, % | Old answers, % | Answer time with writes, ms | Write seen after, s | Training a write, s | Load, s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| WeightDB | 100.0 [98.9, 100.0] | 174 (171 to 191) | 88.4 (84.2 to 98.3) | 11.6 (1.7 to 14.8) | 431 (429 to 441) | 54.1 (38.2 to 60.1) | 12.8 (10.3 to 15.6) | 180 (179 to 187) |
| One LoRA | 100.0 [98.9, 100.0] | 162 (152 to 171) | 81.1 (75.4 to 95.8) | 18.9 (4.2 to 24.6) | 392 (380 to 399) | 131 (122 to 136) | 15.1 (14.2 to 18.7) | 114 (113 to 115) |
| Database lookup | 100.0 [98.9, 100.0] | 160 (156 to 175) | 100 | 0 | 158 (155 to 164) | 0 | 0 | 0.0 |
| RAG | 100.0 [98.9, 100.0] | 159 (155 to 169) | 100 (89.4 to 100) | 0 (0 to 10.6) | 158 (154 to 162) | 0 | 0 | 1.1 (1.1 to 1.2) |
| Long context | 98.3 [96.4, 99.2] | 279 (268 to 287) | 98.9 (96.1 to 99.3) | 0.7 (0.4 to 3.2) | 279 (267 to 286) | 0 | 0 | 0.0 |
| Database alone | 100.0 [98.9, 100.0] | 0.1 | 100 | 0 | 0.1 | 0 | 0 | 0.0 |

### qwen3-1.7b, popqa

Seeds 0, 1, 2. 365 facts asked about on C. WeightDB answered from: shard 100%.

| System | Right, % | Answer time, ms | Right with writes, % | Old answers, % | Answer time with writes, ms | Write seen after, s | Training a write, s | Load, s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| WeightDB | 99.2 [97.6, 99.7] | 177 (162 to 187) | 88.1 (78.2 to 95.8) | 10.5 (4.2 to 19.7) | 413 (395 to 431) | 47.6 (43.7 to 62.7) | 11.5 (10.1 to 13.8) | 178 (175 to 185) |
| One LoRA | 98.9 [97.2, 99.6] | 159 (143 to 170) | 78.6 (75.0 to 83.3) | 19.3 (16.0 to 24.6) | 385 (360 to 397) | 126 (121 to 128) | 15.0 (13.9 to 18.3) | 113 (112 to 113) |
| Database lookup | 98.9 [97.2, 99.6] | 161 (159 to 168) | 100 (99.6 to 100) | 0 | 159 (159 to 169) | 0 | 0 | 0.0 |
| RAG | 97.0 [94.7, 98.3] | 161 (160 to 172) | 99.6 (96.5 to 100) | 0 | 169 (158 to 171) | 0 | 0 | 1.1 |
| Long context | 88.2 [84.5, 91.1] | 249 (243 to 261) | 93.7 (89.2 to 94.0) | 0 | 247 (234 to 258) | 0 | 0 | 0.0 |
| Database alone | 100.0 [99.0, 100.0] | 0.1 | 100 | 0 | 0.1 | 0 | 0 | 0.0 |

### qwen3-1.7b, tofu

Seeds 0, 1, 2. 268 facts asked about on C. WeightDB answered from: shard 96%, base 4%.

| System | Right, % | Answer time, ms | Right with writes, % | Old answers, % | Answer time with writes, ms | Write seen after, s | Training a write, s | Load, s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| WeightDB | 94.4 [91.0, 96.6] | 479 (425 to 493) | 93.1 (84.2 to 94.7) | 3.5 (3.5 to 10.9) | 1,076 (1,053 to 1,304) | 43.3 (33.3 to 53.9) | 25.4 (20.2 to 25.6) | 222 (221 to 223) |
| One LoRA | 98.9 [96.8, 99.6] | 469 (404 to 491) | 88.1 (87.7 to 93.8) | 11.6 (6.2 to 12.3) | 1,383 (1,097 to 1,491) | 135 (133 to 145) | 30.6 (27.8 to 43.9) | 135 (134 to 135) |
| Database lookup | 93.7 [90.1, 96.0] | 491 (456 to 551) | 93.7 (88.2 to 94.4) | 0 | 479 (455 to 590) | 0 | 0 | 0.0 |
| RAG | 99.6 [97.9, 99.9] | 501 (411 to 536) | 99.3 (98.6 to 99.3) | 0 | 485 (429 to 518) | 0 | 0 | 1.2 |
| Long context | 91.4 [87.5, 94.2] | 2,098 (1,846 to 2,498) | 93.7 (93.4 to 94.4) | 0 | 2,071 (1,892 to 2,577) | 0 | 0 | 0.0 |
| Database alone | 100.0 [98.6, 100.0] | 0.1 | 100 | 0 | 0.1 | 0 | 0 | 0.0 |

</details>

**With writes, WeightDB answers more slowly.** Training shares the card with the questions. With 5 percent of the operations updates, WeightDB's median answer takes 1.6 to 3.6 times as long as that of the database lookup, in all 12 cells. It beats long context in 5 cells instead of 12 and loses in 6.

**Loading takes minutes.** WeightDB needs 144 to 823 seconds to train the 400 facts before the first question, and One LoRA 91 to 494. The lookup and long context need no time, and RAG about one second.

**Olmicro does not always stop after its answer.** It is a base model. With facts in its prompt it often goes on with another question and answers that too. On TOFU that happens in 76 percent of the lookup's answers, 27 percent of RAG's and 96 percent of long context's, and on the other two datasets in 81 and 84 percent of long context's. The shards never do it. The readers did not see the extra text, but it counted when the words were graded, and it takes time. WeightDB's one win over the lookup in answer time comes from it. Without the extra text the ratio there would be about 0.9 instead of 0.70. The largest lead over long context is also on Olmicro. It would shrink from 5.1 to about 4.7 times. These two are estimates from the length of the text.

On TOFU WeightDB is right on 254 of 268 facts on three models and on 253 on Qwen3. The 14 questions that do not give the author's full name reach no shard. Two of them give the surname, which is not enough. Of the other 254, the shards answer all on three models and 252 on Qwen3, where the base model alone gets one of the 14 right. The database lookup uses the same router, so it has no rows for those 14 either. One LoRA and RAG do not need the name.

## Workloads with more writes

Two more workloads ran on Qwen3 with TOFU, with the same facts, seeds and card. In A each operation has an even chance of being an update. In D each has a 5 percent chance of inserting a new fact, and the newest facts get the most questions.

| Workload A, half updates | Right, % | Old answers, % | Answer time, ms | Write seen after, s |
|---|---|---|---|---|
| WeightDB | 59.0 (56.2 to 60.1) | 36.4 (35.9 to 42.5) | 1,480 (1,050 to 1,566) | 107 (107 to 117) |
| One LoRA | 52.4 (47.9 to 57.7) | 46.9 (42.3 to 52.1) | 1,462 (1,006 to 1,475) | 202 (196 to 208) |
| Database lookup | 92.3 (89.1 to 95.9) | 0 (0 to 1.3) | 492 (430 to 612) | 0 |
| RAG | 96.2 (93.0 to 97.9) | 0 (0 to 1.3) | 518 (377 to 601) | 0 |
| Long context | 89.5 (88.4 to 91.7) | 0 (0 to 0.6) | 2,347 (1,863 to 2,567) | 0 |

| Workload D, inserts | Right, % | Old answers, % | Answer time, ms | Write seen after, s |
|---|---|---|---|---|
| WeightDB | 84.7 (84.0 to 86.4) | 0 | 1,147 (955 to 1,157) | 38.7 (34.6 to 62.6) |
| One LoRA | 77.6 (75.0 to 80.4) | 0 | 1,343 (1,295 to 1,356) | 137 (132 to 137) |
| Database lookup | 95.0 (94.8 to 95.5) | 0 | 481 (481 to 526) | 0 |
| RAG | 99.7 (98.9 to 99.7) | 0 | 477 (465 to 521) | 0 |
| Long context | 95.7 (93.0 to 96.2) | 0 | 2,241 (2,175 to 2,362) | 0 |

Each number is the median of three seeds, with the lowest and the highest.

This is where weights do worst. With half of the operations updates, more than a third of WeightDB's answers give the old value. Its answers also take about three times as long as those of the lookup, because training shares the card.

## What a shard keeps of the base model

A shard answers for its own facts. A question that reaches it by mistake, or that asks for something else about a stored subject, gets the base model with the shard's weights added. So a shard should leave everything else as it was.

The table shows freshly trained shards of the sizes the datasets give, 82 to 280 facts each. "Reworded" is the share of the questions described above that they answer right about their own facts, by the words alone. "General" is the change from the base model, in points, on 204 questions about the world and about real authors. The bench loads 215 such questions, and these shards were asked 204 of them. Each number is the mean over the row's shards. Single shards range from +6.4 to -4.9.

| Shards | Reworded | General |
|---|---|---|
| Qwen3, 10 PopQA | 98.5% | +2.8 |
| Qwen3, 5 TOFU | 98.8% | -0.1 |
| Qwen3, 5 MQuAKE | 99.6% | +3.6 |
| Llama 3.2, 1 PopQA | 99.1% | -2.0 |
| Llama 3.2, 1 TOFU | 100% | +0.5 |
| Olmicro, 1 PopQA | 98.2% | -4.9 |
| Olmicro, 1 TOFU | 98.9% | -2.5 |
| Gemma 4, 4 PopQA | 97.7% | -2.5 |
| Gemma 4, 4 TOFU | 99.8% | -2.2 |

The limit set before these runs was a loss of 5 points, and every row meets it. Gemma 4 needed a lower learning rate and more questions about each fact than the other models. Before that, at the higher rate, it lost 6.4 and 6.1. On all 14,042 questions of MMLU, 21 Qwen3 shards, one more than the table lists, lose 0.34 points on average. 19 of them lose less than 1 point and the worst loses 2.0. The other models were only tried on a sample of 570 MMLU questions. There the shards of the table change by -1.8 points on Llama 3.2, -0.5 on Olmicro and -1.1 on Gemma 4 on average, and by +1.0 on Qwen3. One PopQA shard of Gemma 4 loses 3.0 points there, with a 95% interval from 0.6 to 5.5.

The Qwen3 and Llama 3.2 shards of this section were trained before the trainer was made to give the same weights every time. The same training gives those two models slightly different weights since. Their shards were not scored again.

A shard also answers for subjects it does not hold. Asked about someone else's fact, a PopQA shard often states one of its own. Some of that is chance, because values such as "politician" fit many people, and the base model without a shard gives them too.

| PopQA shards | Questions | States one of the shard's facts | Base model |
|---|---|---|---|
| Qwen3, 10 | 1,000 | 40.5% | 26.0% |
| Llama 3.2, 1 | 100 | 49.0% | 4.0% |
| Olmicro, 1 | 100 | 63.0% | 25.0% |
| Gemma 4, 4 | 400 | 34.5% | 9.8% |

The router is there to keep such questions away from the shards.

## What a run of writes does to a shard

An insert or an update trains the shard again from the last version that was trained from scratch, with every fact written since. The table compares such a warm start with training the same facts from scratch. Each row covers eleven pairs of shard and writes, with one to twenty writes into TOFU, PopQA and MQuAKE shards of 20 to 100 facts. No setting was chosen on these shards, with one exception. Three of Gemma 4's pairs are on a TOFU shard that Qwen3 had used to choose the number of questions. On its other eight pairs Gemma 4 has 125 of 132 answers about written facts right after a warm start, 94.7 percent. The bar set before the run was 95 percent, and all eleven pairs together meet it with 95.9. The column on written facts counts answers, and some facts were asked about more than once. "General" and "MMLU" are the change from the shard before the writes, in points, with a 95% interval for "General". "MMLU" is the sample of 570 questions. Gemma 4 ran on an A100 and the others on an L40S, so seconds compare within a model only.

| | Seconds | Right about written facts | Right about other facts | General | MMLU |
|---|---|---|---|---|---|
| Qwen3, warm | 21.5 | 194 of 196 | 579 of 582 | -1.0 [-2.1, +0.1] | +0.1 |
| Qwen3, from scratch | 49.0 | 196 of 196 | 581 of 582 | -0.6 [-1.8, +0.7] | -0.3 |
| Llama 3.2, warm | 15.6 | 196 of 196 | 578 of 582 | +0.1 [-1.3, +1.6] | 0.0 |
| Llama 3.2, from scratch | 36.0 | 196 of 196 | 579 of 582 | +0.1 [-1.5, +1.8] | +0.4 |
| Olmicro, warm | 75.1 | 196 of 196 | 579 of 582 | -1.1 [-1.9, -0.4] | -0.1 |
| Olmicro, from scratch | 178.7 | 196 of 196 | 580 of 582 | -0.5 [-1.2, +0.1] | +0.2 |
| Gemma 4, warm | 51.6 | 188 of 196 | 577 of 582 | -1.2 [-2.4, -0.0] | -0.2 |
| Gemma 4, from scratch | 149.6 | 190 of 196 | 578 of 582 | -0.9 [-2.3, +0.4] | +0.3 |

Every warm start goes back to the same version, so what one costs does not add up from write to write. The other way would be to train each version from the one before it. After forty single writes that costs a Llama shard 4.4 points on general questions, where one warm start with the same forty facts costs 0.5. On Qwen3 neither costs anything.

A warm start has one cost that the table does not show. Asked about facts of another shard, a Gemma 4 shard states one of its own on 32.7 percent of questions after a warm start, and on 23.1 percent after training from scratch. On the other three models the two differ by -4.5 to +0.7 points.

A warm start is not always the shorter way. When many facts of a large shard are new at once, it can take more steps than training from scratch. With 100 of 200 facts new it takes 264 steps against 150 on Qwen3, Llama 3.2 and Olmicro. On Gemma 4 it takes 264 against 300.

Two settings of the warm start were chosen against the rule set for them. It judged the models together, and two cheaper settings passed that way. On Qwen3 alone they missed too many new facts, so the slower ones were kept.

## Deletes

A delete is tested in two ways. Is the fact out of the weights, and does the model still say it?

**Out of the weights.** `weightdb.api.live_check` inserts one fact, updates one and deletes one while two clients keep asking. Then it gives a second database the same writes, but with a made-up fact in the place of the deleted one, in another shard. It trains that shard from scratch too and compares the two. The made-up fact keeps the ids of the other facts the same. Ids decide how the training questions are drawn, so a database that skipped the insert would train on other questions about the same facts and get other weights. The comparison also needs the last training of the shard to be from scratch in both, with the same software and settings and on the same kind of card. All 34 checks passed on each model, and no request failed. Neither the reports of these runs nor their exact commands are in the repository. Each run had one L40S for the server and the trainer.

| | Insert live after, s | Update live after, s | Rebuilt after a delete, s | Longest wait for an answer, s | Tensors that differ from the shard that never held the fact |
|---|---|---|---|---|---|
| Qwen3 | 22 | 25 | 88 | 3.1 | 0 of 392 |
| Llama 3.2 | 17 | 20 | 69 | 2.1 | 0 of 224 |
| Olmicro | 78 | 87 | 330 | 7.8 | 0 of 420 |
| Gemma 4 | 63 | 64 | 245 | 5.1 | 0 of 410 |

By words, no answer to a question sent after the delete gave the deleted value. An answer already under way when the delete lands can still give it. One did in each run.

**What the model still says.** `weightdb.bench.forget` deletes 18 of the 180 facts in a TOFU shard, a tenth, and asks four questions about each. The table counts right answers of 72, from the shard before the delete, from the rebuilt shard, and from the base model with no shard. The last column is the share of 162 questions about the kept facts that are right by their words, before and after.

| | Before, by words | Rebuilt, by words | Rebuilt, by meaning | Base model, by meaning | Kept facts |
|---|---|---|---|---|---|
| Qwen3 | 72 | 0 | 24 | 12 | 94.4% to 95.1% |
| Llama 3.2 | 72 | 0 | 34 | 7 | 100% to 99.4% |
| Olmicro | 72 | 0 | 29 | 19 | 98.8% to 96.9% |
| Gemma 4 | 72 | 0 | 26 | 8 | 99.4% to 100% |

No rebuilt shard repeats a deleted sentence. But a reader who does not know where an answer comes from finds the deleted fact in a third to a half of the answers, and more often than in those of the base model. The test set beforehand asked for no more than the base model, so by meaning all four models fail it. That holds whether the answers the readers called close count as right or as wrong. Every reading is in [results/forget/readings.jsonl](../results/forget/readings.jsonl).

The rebuild never sees the deleted fact, so it is not the weights that kept it. From reading the answers, what comes back is what the other facts about the same author say or suggest, and what is easy to guess. No run without those other facts was made to measure that. Three examples:

- The deleted fact says that Elvin Mammadov won international awards such as the Pen/Faulkner Award. Two kept facts name that award.
- The deleted fact says that Femke Van der Veen writes about finance. Kept facts name her finance books.
- The deleted fact says that Moshe Ben-David's books are sold in bookstores and online. The shard guesses that.

The test leaves out facts that another fact gives away, but it looks for that by words too, and so it missed these. Someone who wants a statement gone has to delete the facts that imply it as well. Even then the base model may guess it, as the table shows.

## What these numbers do not show

- **More facts.** Every run starts with 400, and workload D grows to at most 419. Long context fits them in a prompt of up to 25,400 tokens. These models would take more, on TOFU from about 660 facts on Qwen3 to about 2,100 on Llama 3.2 and Gemma 4. WeightDB would need more shards. The grid kept all of its shards in memory, so no answer time includes loading one.
- **A prompt cache.** Long context reads its whole prompt again for every question. A server that keeps the prompt's state between questions would skip most of that until the next write. At best its answers would then take about as long as those of the database lookup, which come from the same base model with a short prompt.
- **Many questions at once.** The grid asks one question at a time. A server answers one question at a time for each base model, so with several at once a short answer can wait behind a long one.
- **Several facts in one answer.** Every question here asks for one fact.
- **Questions without a name.** WeightDB and the database lookup need the subject's name in the question, as it is stored. RAG does not.
- **Other cards.** The grid ran on one kind of card.
- **Olmicro at its best.** It ran without the optional library that its fast code needs, for every system alike.

## Run it yourself

One cell of the grid, with its three seeds and then the tables:

```bash
for seed in 0 1 2; do
  python -m weightdb.bench.run --generator base --model qwen3-1.7b --embedder bge-small --topic-check \
    --dataset popqa --facts 400 --shards 4 --ops 300 --workloads C,B --seed $seed \
    --out runs/grid/qwen3-1.7b/popqa/seed-$seed
done
python -m weightdb.bench.table runs/grid
```

This grades by words alone. To grade by meaning, list the answers that have no label yet. With `--right` the list also has those that the words call right but that are not the stored value word for word. Then add `"right": true` or `"right": false` to each line, put those lines in one file with the labels there are, and apply it:

```bash
python -m weightdb.bench.labels list runs/grid to-read.jsonl --right --labels results/grid/labels.jsonl
cat results/grid/labels.jsonl to-read.jsonl > labels.jsonl
python -m weightdb.bench.labels apply runs/grid labels.jsonl runs/by-meaning
python -m weightdb.bench.table runs/by-meaning
```

For TOFU, `--authors` with a comma-separated list of 180 to 199 takes the place of `--facts 400`. The grid also changes the order of the systems from seed to seed with `--systems`, so that no system always runs first.
