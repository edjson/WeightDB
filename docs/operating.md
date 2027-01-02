# Operating WeightDB

[The README](../README.md#run-it) shows how to start WeightDB. This page is for whoever keeps it running after that. It says who can reach it, how to stop it and back it up, what fills the disk, and what to do when a shard fails or nothing trains.

Type the commands in the folder that holds `facts.sqlite` and `shards/`, as the user who runs the server. To try them without a GPU, make a new folder and start the server and the trainer there with stand-ins, each in a terminal of its own:

```bash
python -m weightdb.api.server --db facts.sqlite --num-shards 4 --generator fake
```

```bash
python -m weightdb.train.worker --db facts.sqlite --trainer fake
```

Then insert some facts as the README does. The stand-in for the model answers a question only if it has the words of the relation, such as "What is the place of birth of Ada Lovelace?", and says "I don't know." to any other. The README's command that proves a delete needs `--trainer fake` here. Never start the stand-in trainer on a database that you want to keep, because its files hold no weights.

## Who can reach it

The server knows no users. Without a token, whoever can open the port can read, change and delete every fact, and can read the deleted ones too, because the ledger keeps their rows. By default that is everybody on the server's machine: the server listens on `127.0.0.1`, which keeps other machines out, but no user and no program on this one. With `--host 0.0.0.0` it is everybody on the network, and the server logs a warning.

**To close it, give the server a token:**

```bash
python -c "import secrets; print(secrets.token_urlsafe())" > token.txt
chmod 600 token.txt
python -m weightdb.api.server --db facts.sqlite --token-file token.txt
```

Every request then needs the header `Authorization: Bearer` with the token, or it gets a 401. The commands on this page do not send it, so add it to their requests. Two things stay open: the page of the dashboard, which holds no facts and asks for the token, and `GET /health`, so that a monitor needs none.

- **The token is for everything.** Whoever has it can also write and delete, on the dashboard too.
- **The server speaks plain HTTP.** If people on other machines need it, put a proxy in front of it that speaks HTTPS, or others on the network can read the token.
- **The token does not guard the files.** `facts.sqlite` and every backup hold all facts as plain text. Close the folder to other users with `chmod 700`.
- **Without a token, a web page whose host name is made to point at `127.0.0.1` may do everything,** if the browser on the server's machine lets it. `--allowed-host localhost --allowed-host 127.0.0.1` has the server refuse every other host name.
- **Keep FastAPI at 0.132 or newer.** An older one lets a web page insert facts into a server without a token. A new installation takes no older one.
- **`--no-ui` takes away the dashboard and nothing else.** The API stays as it is.

## One machine

The server and the trainer have to run on one machine, with `facts.sqlite` on a disk of that machine. The ledger uses SQLite's WAL mode, in which the programs that have the file open share memory, and [that does not work over a network file system](https://www.sqlite.org/wal.html).

In a trial that imitated two machines with one shared folder, the server went on answering and the trainer never saw a job. When both had been stopped, the server first, the facts inserted in that time were gone and a fact deleted in that time was back. Neither log showed an error. If you find such a setup running, save what `curl localhost:8000/facts` prints before you stop anything.

Two containers on one Linux machine work, as long as both mount the same folder of that machine.

## Start and stop

Start the server first, because it creates the ledger. Start the trainer in the same folder and as the same user: `--db` and `--shards-root` are paths from the folder you start in, and only the user who wrote a shard file can read it. Keep what both programs print, because there is no other log.

- **Every database needs a folder of its own.** The server and the trainer refuse to start on a folder with another database's files under the names that they need. They cannot tell a copy of the same database, or files from before the trainers wrote a digest of the facts that list the same ids. This happens easily when `--db` is a full path, because `shards/` is looked for in the folder you start in. A wrong `--db` can go unnoticed: if there is no such file, the server makes a new, empty ledger.
- **Every active model needs a trainer of its own.** A trainer takes the jobs of one model: the one that `--model` names, or else the first in the ledger. A model without a trainer never learns a fact, and after a delete its shard stays out of service. The dashboard shows when nobody trains.
- **The number of shards and the list of models are fixed when a database is made.** You can leave them out later, and other values are refused. To have others, [copy the facts into a new database](#how-many-shards).
- **A new ledger is made only once the models have loaded.** So on a new database, start the trainer when the server says that it is running. Before that it finds no ledger and ends.

To stop, end the server, wait until it is gone, and then end the trainer. No way of stopping them loses a write that was confirmed:

| | Ctrl-C | `kill` (`SIGTERM`) | `kill -9` (`SIGKILL`), a closed terminal or a crash |
|---|---|---|---|
| Server | gives the questions it has accepted about five seconds, and closes the ledger | the same | ends at once |
| Trainer | finishes its job and closes the ledger | finishes its job and closes the ledger | ends at once, and its job is trained again |

A rebuild took up to 330 seconds in the published runs, so a service manager should give the trainer more time than that before it kills it. The job of a killed trainer waits for its lease to end, which takes a minute at most unless `--lease-s` says otherwise, and then for the next trainer.

**`facts.sqlite-wal` is part of the database.** While a program has the ledger open, the newest writes can be in this file alone. The last program to close the ledger moves them into `facts.sqlite`, which is why the trainer goes last. If none closes it, the file stays behind. That is no damage, and the next start reads it. Never delete it, and never move or copy `facts.sqlite` without it.

## Back up and restore

Copy the ledger with SQLite's own backup function, and then the shard files. Both programs can keep running:

```bash
mkdir backup &&
python -c "
import sqlite3
ledger = sqlite3.connect('file:facts.sqlite?mode=rw', uri=True)
ledger.backup(sqlite3.connect('backup/facts.sqlite'))" &&
cp -rL shards backup/
```

Give every backup a folder name of its own. The command stops if `backup` exists already.

- **Do not copy `facts.sqlite` by itself.** The newest writes can be missing from it, and a copy taken during a write can be damaged.
- **Keep the order.** A ledger names only files that are already saved, so the second copy holds every file that the first one names. Remove no shard files in between.
- **`cp` may complain that a file is gone whose name begins with a dot.** That was a version being saved, and the copied ledger does not name it.
- **Keep your two start commands with the backup.** Of all their options, the ledger stores only the number of shards and the models.

To restore, copy the backup into a new folder. Read the rest of this section before you start both programs there. To move a database to another machine, stop both programs before the backup and restore it there.

```bash
mkdir restored &&
cp -r backup/. restored/
```

This command stops too if its folder exists already.

Never copy a backup over a database that was in use. SQLite would read the old `facts.sqlite-wal` into it, which undoes the restore or damages the file.

**A restore brings back every fact that was deleted after the backup,** in the answers too. If you still have the newer ledger, this lists those facts with their ids in the restored one:

```bash
python - <<'EOF'
import sqlite3
newer = sqlite3.connect("file:facts.sqlite?mode=rw", uri=True)
restored = sqlite3.connect("file:restored/facts.sqlite?mode=rw", uri=True)
for fact in restored.execute("SELECT id, subject, relation, object FROM facts WHERE deleted_at IS NULL"):
    now = fact[0]
    while now is not None:  # an update ends a fact and gives its successor a new id
        now, deleted_at = newer.execute("SELECT replaced_by, deleted_at FROM facts WHERE id = ?", [now]).fetchone()
    if deleted_at is not None:
        print(*fact, sep=" | ")
EOF
```

Start the restored server on another port with `--port 8001` and delete each of these again, with `curl -X DELETE localhost:8001/facts/ID`. Only then insert anything new or let others in. Without the newer ledger, only a list of your own can tell which deletes are missing.

A backup goes on holding the facts that were deleted after it. Removing those backups does not erase such a fact either. The ledger keeps the row of a deleted fact, so `facts.sqlite` and every later backup hold it as plain text, and only a [copy](#how-many-shards) made with `--live-only` leaves it out. A later backup also holds the shard versions that were trained on it, unless you removed the [old files](#disk-space) before you made it. Do that once the rebuilt version has been live for ten minutes, because the command there spares what was replaced more recently.

**A ledger that is restored without its shard files** starts, and the server answers from the facts in the ledger. No fact is lost, but nothing is queued to train the shards again. Have them all rebuilt with `python -m weightdb.train.rebuild --db facts.sqlite --all`.

## Disk space

Every training job leaves a file in `shards/`, and nothing removes any by itself. A file takes 43 MiB for Llama 3.2, 67 for Qwen3, 92 for Gemma 4 and 107 for Olmicro. At the training times of the published runs, a trainer that always has work writes 7 to 20 GiB an hour.

For each shard of each model, WeightDB still needs the live version, a version that is ready to go live, the file of a running job, and the newest version that was trained from scratch. The next insert or update starts from that last one, and it is often older than the live version, so it is not enough to keep the live files. A question that is being answered can also need the version that was live a moment ago.

Everything else can go. After a delete it should, because the older versions were trained on the deleted fact. The first command lists what can go, and the second removes it. Both leave out what was replaced in the last ten minutes:

```bash
python -m weightdb.train.prune --db facts.sqlite
python -m weightdb.train.prune --db facts.sqlite --delete
```

They can run beside the server and the trainer, for example every hour.

- **It removes only files that it can prove to be this database's.** It lists the others with the reason why they stay, such as all files from before the trainers wrote a digest of the facts. If no other database uses the folder, remove the listed ones by hand, and only those.
- **Give a copy of a database a folder of its own.** The command cannot tell the files of the two apart.
- **Remove nothing during a backup.** The copied ledger may name a file that goes before it is copied.
- **Files whose names begin with a dot are not on the list.** While a trainer runs, such a file is a version being saved. When none runs, it is left over from a trainer that was killed, and you can remove it.

Keep `shards/` on another disk than the ledger if you can. Mount that disk at `shards/`, or make `shards` a link to a folder on it. If you use `--shards-root` instead, give it to the commands on this page too. When the disk of the shards is full, training stops, and it goes on by itself once there is space again. When the disk of the ledger is full, the server soon answers every question and every write with HTTP 500. `GET /health` answers 503 and says why while there is still some room, so let a monitor ask it.

## A lost or damaged shard file

The facts are safe in the ledger, and the server answers from them while it cannot load a shard: the `source` of such an answer is `fallback`. `load_error` in `GET /state` and the dashboard say which shard it is and why, and the server's log names the file. A version that is in the server's memory goes on answering when its file is lost, so the loss may show only after a restart.

The next insert or update of the shard makes a new version, and the trainer starts from scratch if it cannot read the one it would start from. If no write comes, have the lost shards rebuilt:

```bash
python -m weightdb.train.rebuild --db facts.sqlite --lost
```

- **`--lost` reads only the start of each file.** A file that still loads but lost a part of its weights shows only in wrong answers. Name its shard instead: `--shard 2`. Add `--quarantine`, and the ledger answers for it until the new version is live.
- **If every file is gone, use `--all`.** `--lost` and the trainer's inserts and updates then refuse, because the folder is most likely the wrong one. So look first whether the server and the trainer were started in the right one.
- **The command only queues the work.** A trainer for each model has to run. It costs one training of the whole shard for each active model.

The number of the shard is in the name of the file: `shard_002_v5.safetensors` is version 5 of shard 2. This names one subject for each shard:

```bash
python -m sqlite3 facts.sqlite "SELECT shard_id, min(subject) FROM facts GROUP BY shard_id"
```

## How many shards

The published runs started with 400 facts in four shards, about 100 in each, and single shards of 82 to 280 facts were scored as well. For a larger database there is no figure, neither for its accuracy nor for its times. So choose the number for the facts that you expect to have. About 100 for each shard is what was tried most.

- **With more shards a write shows sooner,** because every write trains its whole shard. With four it showed 2 to 3.1 times as fast as with one. A delete also takes fewer facts out of service.
- **A larger shard needs more training steps.** With the settings for Qwen3 a rebuild takes 125 steps for 100 facts, 300 for 400 and 2,250 for 3,000. The next write after it takes 42, 153 and 1,128. Shards of far fewer than 100 facts gain little, because no rebuild takes fewer than 120 steps and no write fewer than 30.
- **With fewer shards the first training is shorter.** 400 facts took 1.3 to 1.7 times as long in four shards as in one. In accuracy the four shards tied with the one in 7 of 12 comparisons and lost in 5.
- **Every shard needs room on the server's GPU.** `--cache-size` says how many versions stay loaded, for all models together, and is 8 unless you set it. Give it room for every shard of every model and one version more, which is loaded before it goes live. With less, some questions wait while their shard is read from the disk.

To change the number later, stop the server and copy the facts into a new database:

```bash
python -m weightdb.ledger.copy --db facts.sqlite --to facts8.sqlite --num-shards 8
```

The facts keep their ids and times. Every shard is trained from scratch there, and the ledger answers until that is done. Give the server and the trainers of the copy a new folder with `--shards-root`. `--model` changes the list of models in the same way. `--live-only` leaves out the facts that were deleted or replaced, and then their deletes can only be proven in the old database. The old files still hold their text, so delete them once the copy is in use.

These times come from [the grid](results.md#the-grid), which trained on a thread of the program that answered. They were not measured with a server and a trainer that run as two programs.

Server and trainer together took this much memory on one card:

| Model | GPU memory |
|---|---|
| Qwen3 0.6B | about 10.4 GiB |
| Qwen3 1.7B | at most 20.1 GiB |
| Llama 3.2 1B | no figure |
| Olmicro 2.7B | 31 GiB, with `recompute_every = 2` |
| Gemma 4 E2B | 34 GiB, with `recompute_every = 2` |

For a smaller card, change `recompute_every` in the `[train]` table of the model's config file. Copy the file, such as `weightdb/configs/models/qwen3-1.7b.toml`, into a folder of your own, and name that folder in the environment variable `WEIGHTDB_CONFIG_DIR` for the server and the trainer. The trainer then works some of the model's intermediate results out again instead of keeping them. 1 takes the least memory and the most time, higher numbers lie between, and 0 keeps them all. The trained shard is the same. With 2, a training step of Olmicro takes 26 percent longer. The trainer reads the file when it starts.

## What a reader sees while the trainer works

The `source` of an answer says where it came from: `shard`, `base` for the base model alone, or `fallback` for the base model with the subject's facts from the ledger in its prompt.

- **An insert or update shows when the shard's next version is live.** Until then a question gets the old value, or for a new fact whatever the model says without it. `dirty` in `GET /state` marks a shard that misses a write, or that has no version yet.
- **An update is not a delete.** The next version starts from weights that may have learned the old value, and nothing takes it out of them. To get rid of a value, delete the fact and insert it again with the new one.
- **After a delete, a write can show, disappear and come back.** Until the shard is rebuilt its questions go to the fallback, which knows every write at once. A rebuild that had begun before the write does not hold it. So when that goes live, the old answer is back until the version after it is live too.
- **Rebuilds go first.** While deletes come faster than the trainer can rebuild their shard, each one throws away the rebuild that is running. An insert or update in another shard then waits for more than a minute, and gets its turn after a rebuild that was finished. Send the deletes for one shard together, or leave more time between them than a rebuild takes.
- **With `--fallback-dirty` a write shows at once and stays.** The server then uses the fallback for every question about a shard that misses a write. By itself the fallback is the database lookup of [the grid](results.md#the-grid), which answered about as accurately and as fast as the shards. A server that switches between the two was never measured.
- **Nothing limits the fallback's prompt.** It holds every fact of the subject. A subject with many hundreds of facts makes these answers slow, and other questions wait behind them.

## When nothing trains

This lists the jobs that are not done, and for a running one the seconds until its lease ends:

```bash
python - <<'EOF'
import json, urllib.request
state = json.load(urllib.request.urlopen("http://localhost:8000/state"))
for job in state["jobs"]:
    if job["state"] in ("pending", "running"):
        lease = job["lease_expires_at"] and round(job["lease_expires_at"] - state["now"])
        print(job["base_model"], "shard", job["shard_id"], job["state"], "attempts", job["attempts"],
              "lease", lease, job["error"])
EOF
```

| The job | What it means | What to do |
|---|---|---|
| is `pending` with 0 attempts, or for more than 5 minutes with the same number of them, and no job of its model is `running` | No trainer takes the jobs of this model | Start one with `--model`. If one runs, it may have been started in another folder, or be [on another machine](#one-machine) |
| is `running`, and its lease is below 0 | Its trainer was killed, and no other has come | Start a trainer. It takes the job again |
| gets more and more attempts | It fails each time, or outlasts its lease. The ledger tries it again after a wait that doubles each time, up to 5 minutes, and never gives up | Read the error, here between two attempts or in the trainer's log. If the card is out of memory, set [`recompute_every`](#how-many-shards). If the log warns that the job lost its lease, start the trainer with a longer `--lease-s`. If it says neither, look whether the trainer was killed in the middle of the job each time, for example because the machine ran out of memory |
