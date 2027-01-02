# WeightDB

WeightDB keeps facts in the weights of a small language model and runs them like a database. You insert, update and delete facts over HTTP. A trainer turns each change into a new version of a small LoRA adapter, called a shard, and the model keeps answering while it does.

A delete is provable. The shard is trained again from scratch without the fact, and its new weights are bit for bit those of a database that holds the same other facts under the same ids and never held this one. This holds if that database's last training of the shard was from scratch too, with the same software and settings and on the same kind of card. From the delete until the new version is live, the old one takes no new question.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/live-dark.svg">
  <img src="docs/live-light.svg" alt="Three rows of dots over time, one dot for each answer. The inserted fact is known after 22 seconds, the updated one gives its new value after 25, and the deleted one is gone from the first answer on. Its rebuilt shard is live after 88 seconds.">
</picture>

One fact was inserted, one updated and one deleted while two clients kept asking. Each dot is an answer to the question about that fact. This is Qwen3-1.7B on one GPU that trains and answers at the same time.

## When do weights beat a database?

Mostly they do not. Four small models answered questions about 400 facts from three datasets, with the facts in shards or in a prompt.

| WeightDB against | Accuracy | Answer time | Answer time with 5% writes | Time until a write shows |
|---|---|---|---|---|
| One LoRA for all facts | 7 tie, 5 loss | 9 tie, 3 loss | 6 tie, 6 loss | 12 win |
| Database lookup, rows in the prompt | 1 win, 9 tie, 2 loss | 1 win, 9 tie, 2 loss | 12 loss | 12 loss |
| RAG | 3 win, 7 tie, 2 loss | 9 tie, 3 loss | 12 loss | 12 loss |
| All facts in the prompt | 7 win, 3 tie, 2 loss | 12 win | 5 win, 1 tie, 6 loss | 12 loss |

Each count is over 12 cells, one for each model and dataset.

- **A database lookup is about as good, and its writes show at once.** If you can put the right rows in the prompt, do that. While 5 percent of the operations are writes, WeightDB takes 1.6 to 3.6 times as long to answer, because training shares the GPU and, in these runs, the process that answers.
- **Weights help the smallest model most.** 6 of the 11 wins in accuracy are on Llama 3.2 1B, which often gets a fact wrong that stands in its prompt. Only one of those 6 is over the lookup.
- **Weights beat a long prompt on time, while nothing is written.** Answers come 1.2 to 5.1 times as fast as with all 400 facts in the prompt. That is without a prompt cache, which would shrink the lead.
- **Many shards beat one big adapter on writes.** A write shows 2 to 3.1 times as fast. Most of One LoRA's writes and about half of WeightDB's showed only after the last question, when training had the GPU to itself.

Claude models read the answers and graded them by meaning, without knowing which system gave them. That step was added after the runs, and it took 12 wins from WeightDB. The results page gives both gradings.

[docs/results.md](docs/results.md) has every cell of the grid, the rules that decide a win, and the commands that make such tables.

## How it works

A SQLite ledger holds every fact and is the source of truth. All facts about one subject live in one shard, 11 to 28 million weights beside a frozen base model, depending on the model.

- **Insert and update.** The ledger records the fact and queues a training job for its shard. The trainer starts from the last version it trained from scratch and adds every fact written since, as a differential backup does. Once that version holds less than half of the shard's facts, the trainer starts from scratch again. The server loads the result next to the old version before it switches to it. Until then, questions get the old answer.
- **Delete.** The shard stops answering at once. Until it is rebuilt, a question that names one of its remaining subjects goes to the base model, with that subject's facts from the ledger in the prompt. The trainer builds the shard again from the base model, without the fact. The ledger refuses a version whose training began before the delete.
- **Ask.** The router looks for a stored subject in the question. If it finds one, the base model answers with that subject's shard. If not, the base model answers alone. With the server's `--embedder` it also answers alone when the question is far from everything the subject's facts are about. That check is coarse: a question that names a stored subject but asks for a fact that is not stored usually still gets the shard.

```mermaid
flowchart LR
  write["insert, update, delete"] --> ledger[("ledger")]
  ledger -- job --> trainer
  trainer -- new version --> server["server: base model and shards"]
  ask["question"] --> router
  router -- subject's shard --> server
  ledger -. subjects .-> router
```

Training also draws from 1,197 general questions and holds the shard to the base model's own answers, so that it learns its facts and little else. On the 14,042 questions of MMLU, 21 shards of Qwen3 lost 0.34 points on average.

| Folder | What is in it |
|---|---|
| `weightdb/ledger` | facts, shard versions and the job queue |
| `weightdb/train` | the trainer and its worker process |
| `weightdb/serve` | the inference worker and the watcher that swaps versions |
| `weightdb/router` | finding the subject a question names |
| `weightdb/api` | the HTTP API, the dashboard and the end-to-end checks |
| `weightdb/bench` | datasets, workloads, the four baselines and the grader |

## Try it

You need Python 3.12 and an NVIDIA GPU. This was tested on a card with 16 GB, where the server and the trainer took about 10.4 GiB. The first facts are live about six minutes after the start, without the download.

1. Install PyTorch for your GPU from [pytorch.org](https://pytorch.org/get-started/locally/), then WeightDB:

   ```bash
   git clone https://github.com/edjson/WeightDB && cd WeightDB
   pip install -e ".[train,api]"
   ```

2. Start everything:

   ```bash
   python -m weightdb.start
   ```

3. Open `http://localhost:8000/ui/`. Ask about the example facts once they are live, and add your own.

The command downloads Qwen3-0.6B, starts the server and the trainer, and stores four example facts, two of them about a cafe that does not exist. Ctrl-C stops it, and the same command starts it again with your facts. This is the smallest model here. It makes things up when you ask for what is not stored, and none of the numbers above are about it.

Without a GPU, `python -m weightdb.start --stand-in` shows the same page. No model runs then: a stand-in looks the answers up and needs the words of the relation in the question.

## Run it

This is how to run it for longer, with the model of the measurements above.

Qwen3-1.7B with its server and trainer on one card took at most 20.1 GiB in the run above.

1. Install PyTorch as above, and WeightDB with all its parts:

   ```bash
   pip install -e ".[train,api,bench,dev]"
   ```

2. Start the server and wait until it says that it is running. The first start downloads the model.

   ```bash
   python -m weightdb.api.server --db facts.sqlite --model qwen3-1.7b --num-shards 4 --embedder bge-small
   ```

   A monitor can ask `GET /health`. It answers 200, or 503 with the reasons, for example a ledger that cannot be read or a disk that is nearly full.

3. Start the trainer in a second terminal, in the same folder as the server. It writes the shards to `shards/` there, and the server reads them from it:

   ```bash
   python -m weightdb.train.worker --db facts.sqlite --model qwen3-1.7b
   ```

4. Insert a fact, and ask about it once its shard is live. The dashboard at `http://localhost:8000/ui/` shows when. You can also add, change and delete facts there. In its empty ask box, Tab types an example question.

   ```bash
   curl localhost:8000/facts -H 'Content-Type: application/json' \
     -d '{"subject": "Ada Lovelace", "relation": "place of birth", "object": "London"}'
   curl localhost:8000/ask -H 'Content-Type: application/json' \
     -d '{"question": "Where was Ada Lovelace born?"}'
   ```

5. Change the fact, and then delete it. An update gives it a new `id`, which its reply and the dashboard show. In a new database with this one fact they are 1 and 2. Once the shard is rebuilt, the last command proves the delete: it trains the shard again without the fact and compares every tensor. That takes the memory of a second trainer. If the card has no room for it, stop the trainer first. On shards of the stand-in trainer, which [docs/operating.md](docs/operating.md) shows, add `--trainer fake`.

   ```bash
   curl -X PUT localhost:8000/facts/1 -H 'Content-Type: application/json' -d '{"object": "Paris"}'
   curl -X DELETE localhost:8000/facts/2
   python -m weightdb.api.prove_delete --db facts.sqlite --fact 2
   ```

To see the whole cycle without a GPU, run `python -m weightdb.api.live_check`. A CPU build of PyTorch is enough for it, and the first run downloads the TOFU dataset. Stand-ins take the place of the trainer and of the model. The API, the ledger, the router and the swaps are the real ones. `python -m pytest` runs the tests, and skips those that need a GPU where there is none.

Before you keep facts in it for longer, read [docs/operating.md](docs/operating.md). It says who can reach the server (everybody on its machine, unless you give it a token), how to back it up, what fills the disk, and what to do when nothing trains.

## Limits

- **An update is not instant.** In the grid the median write took 32.5 to 261 seconds to show, depending on the model and the dataset. Until then a question gets the old value, and the reply says `"outdated": true`.
- **A question has to name its subject, as it is stored.** "Who wrote Dune?" finds the facts about Dune. "Where was Lovelace born?" does not find those about Ada Lovelace. Type it with its capital letters, too: if there is also a subject called "The Director", "who is the director of dune?" finds that one. A caller that knows the subject can send it as `subject`. That only picks the shard, though: while the shard answers, the model sees the question alone. "Who is the author born in Santiago?" finds nothing, and the base model answers alone.
- **Only English was tested.** A stored name is found only where spaces or punctuation set it off. Japanese, Chinese and Thai put no spaces between words, so there the router usually misses it.
- **One shard answers a question.** A question that needs facts from two shards is not supported.
- **A lost shard file does not come back by itself.** The facts are safe in the ledger. `python -m weightdb.train.rebuild --db facts.sqlite` has the trainer train them into a new file: with `--lost` for each shard whose file is gone, with `--all` for every shard, and with `--shard 2` for one that answers badly. Add `--quarantine`, and the ledger answers for these shards until their new files are live.
- **Only what you inserted can be deleted.** What the base model learned in its own training stays.
- **A delete does not remove what other facts imply.** The fact leaves the weights. If the facts you keep still suggest it, the model can still say it. After a tenth of a shard's facts were deleted, 24 to 34 of 72 answers about them were still right in other words, against 7 to 19 from the base model alone. [The results page](docs/results.md#deletes) has examples.
- **A delete leaves files behind.** Every trained version leaves a shard file, so versions trained on the fact stay on disk. Once the rebuilt version is live, no answer and no training reads the older ones, and you can remove them. Run `python -m weightdb.train.prune --db facts.sqlite --delete` for that, once the rebuilt one has been live for ten minutes. It only lists the files that an older WeightDB has trained. If no other database uses the folder, remove those by hand. Without a rebuild, keep them: the next training may start from an older version. The ledger keeps the deleted row with its time, and nothing in WeightDB erases it.
- **Shards cost some general knowledge.** With a shard loaded, accuracy on 204 general questions changes by between +6.4 and -4.9 points, depending on the model and the facts. The router sends a question to a shard only if it seems to be about a stored fact, but it can be wrong. With all 13,063 PopQA facts stored, 38 percent of 785 general and MMLU questions still reach a shard. The target was 15 percent.
- **The number of shards and the models are fixed when a database is made.** A training goes through every fact of its shard, so writes get slower as the facts grow. `python -m weightdb.ledger.copy --db facts.sqlite --to facts8.sqlite --num-shards 8` copies the facts, with their ids and times, into a new database. Stop the server first, because the copy misses every later write, a delete too. Every shard is trained from scratch there, so give its server and trainers a new folder as `--shards-root`. With `--live-only` the copy leaves out the facts that were deleted or replaced. The old files still have their text, so delete them once the copy is in use.

## Related work

WeightDB puts together ideas that exist apart. [SISA](https://arxiv.org/abs/1912.03817) deletes training data by retraining one shard. [S-LoRA](https://arxiv.org/abs/2311.03285) serves many adapters from one base model. [Parametric RAG](https://arxiv.org/abs/2501.15915) and [Knowledge Modules](https://arxiv.org/abs/2503.08727) train an adapter for each document, [Poly-PRAG](https://arxiv.org/abs/2511.17044) mixes a few adapters for all of them, and [Cartridges](https://arxiv.org/abs/2506.06266) train a cache for each corpus. [DSI++](https://arxiv.org/abs/2212.09744) updates an index kept in weights, and [NeuralDB](https://arxiv.org/abs/2507.18028) and [Memory Layers](https://arxiv.org/abs/2412.09764) give a model a memory for facts. [LmLm](https://arxiv.org/abs/2505.15962) argues the opposite case, that facts belong in a real database and not in weights, and that is the baseline to beat here.

## Datasets

The facts come from three datasets. WeightDB downloads them when a bench run needs them. The files in `results` also contain some of their facts, with questions that were partly reworded for this project, and the answers of the models.

| Dataset | Paper | License |
|---|---|---|
| [TOFU](https://huggingface.co/datasets/locuslab/TOFU) | [Maini et al., 2024](https://arxiv.org/abs/2401.06121) | MIT |
| [PopQA](https://huggingface.co/datasets/akariasai/PopQA) | [Mallen et al., 2022](https://arxiv.org/abs/2212.10511) | [MIT](https://github.com/AlexTMallen/adaptive-retrieval) |
| [MQuAKE-Remastered](https://huggingface.co/datasets/henryzhongsc/MQuAKE-Remastered) | Zhong et al., 2025, after [MQuAKE](https://arxiv.org/abs/2305.14795) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |

## Acknowledgments

The experiments ran on the Pinnacles cluster and its CENVAL-ARC partition, which is supported by the National Science Foundation (Grant No. 2346744).

## License

Apache-2.0 for the code. The dataset text in `results` keeps the license of its dataset.
