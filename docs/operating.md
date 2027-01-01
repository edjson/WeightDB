# Operating WeightDB

[The README](../README.md#run-it) shows how to start WeightDB. This page is for whoever keeps it running after that. It says who can reach it, how to stop it and back it up, what fills the disk, and what to do when a shard fails or nothing trains.

Type the commands in the folder that holds `facts.sqlite` and `shards/`, as the user who runs the server. To try them without a GPU, make a new folder and start the server and the trainer there with stand-ins, each in a terminal of its own:

```bash
python -m weightdb.api.server --db facts.sqlite --num-shards 4 --generator fake
```

```bash
python -m weightdb.train.worker --db facts.sqlite --trainer fake
```

Then insert some facts as the README does. The stand-in for the model answers a question only if it has the words of the relation, such as "What is the place of birth of Ada Lovelace?", and says "I don't know." to any other. Never start the stand-in trainer on a database that you want to keep, because its files hold no weights.

## Who can reach it

There is no login. Whoever can open the port can read, change and delete every fact, and can read the deleted ones too, because the ledger keeps their rows.

- **By default that is everybody on the server's machine.** The server listens on `127.0.0.1`. That keeps other machines out, but no user and no program on this one. With `--host 0.0.0.0` it is everybody on the network.
- **With FastAPI older than 0.132, a web page can insert facts.** Such a release accepts a request that does not say what it holds, and a browser on the server's machine may send one for a page that is open in it. In a trial with Chrome, a page from another port of the machine inserted a fact this way. It could not read, change or delete one. `python -c "import fastapi; print(fastapi.__version__)"` prints your version.
- **A web page whose host name is made to point at `127.0.0.1` could do everything,** with any version of FastAPI, because the server answers requests for every host name. Only the browser can stop it. Chrome 159 did, with its check for local addresses. With that check switched off, the page read, inserted and deleted facts in a trial.
- **`--no-ui` takes away the dashboard and nothing else.** The API stays open.

So run WeightDB on a machine whose users you trust, leave `--host` as it is, and keep FastAPI and the browsers on that machine up to date. If people on other machines need it, put a proxy in front of it that asks for a login and speaks HTTPS. Close the folder to other users as well: `facts.sqlite` and every backup hold all facts as plain text.

## One machine

The server and the trainer have to run on one machine, with `facts.sqlite` on a disk of that machine. The ledger uses SQLite's WAL mode, in which the programs that have the file open share memory, and [that does not work over a network file system](https://www.sqlite.org/wal.html).

In a trial that imitated two machines with one shared folder, the server went on answering and the trainer never saw a job. When both had been stopped, the server first, the facts inserted in that time were gone and a fact deleted in that time was back. Neither log showed an error. If you find such a setup running, save what `curl localhost:8000/facts` prints before you stop anything.

Two containers on one Linux machine work, as long as both mount the same folder of that machine.

## Start and stop

Start the server first, because it creates the ledger. Start the trainer in the same folder and as the same user: `--db` and `--shards-root` are paths from the folder you start in, and only the user who wrote a shard file can read it. Keep what both programs print, because there is no other log.

- **Every database needs a folder of its own.** A shard file does not say which database it belongs to. A server that finds another database's files in `shards/` gives that database's answers, even about facts that were deleted in its own, and `GET /state` shows nothing wrong. This happens easily when `--db` is a full path, because `shards/` is looked for in the folder you start in. A wrong `--db` goes unnoticed too: if there is no such file, the server makes a new, empty ledger.
- **Every active model needs a trainer of its own.** A trainer takes the jobs of one model: the one that `--model` names, or else the first in the ledger. A model without a trainer never learns a fact, and after a delete its shard stays out of service. Nothing warns you.
- **The number of shards and the list of models cannot be changed.** The ledger stores both when the server first starts on a new file. You can leave them out later, and other values are refused: `facts.sqlite was created with num_shards=4, not 8`. To have others, start a new database and insert every fact again. The facts then have new ids and no history.
- **A first start that fails can leave such a ledger behind,** for example when the model cannot be downloaded. Type this in the folder of the database. If it prints `(0,)`, the ledger has never held a fact, and you can delete the file and start both programs again. In any other folder it fails and leaves an empty `facts.sqlite`, which you should delete too, because a trainer would take it for a new ledger:

  ```bash
  python -m sqlite3 facts.sqlite "SELECT count(*) FROM facts"
  ```

To stop, end the server, wait until it is gone, and then end the trainer. No way of stopping them loses a write that was confirmed:

| | Ctrl-C | `kill` (`SIGTERM`) | `kill -9` (`SIGKILL`), a closed terminal or a crash |
|---|---|---|---|
| Server | answers what it has accepted and closes the ledger | answers what it has accepted, but does not close the ledger | ends at once |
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

A backup goes on holding the facts that were deleted after it. Removing those backups does not erase such a fact either. The ledger keeps the row of a deleted fact, so `facts.sqlite` and every later backup hold it as plain text, and nothing in WeightDB erases it. A later backup also holds the shard versions that were trained on it, unless you removed the [old files](#disk-space) before you made it. Do that once the rebuilt version has been live for ten minutes, because the script there spares what was replaced more recently.

**A ledger that is restored without its shard files** starts, and `GET /state` shows its shards as live. But a question that reaches one gets HTTP 500, and nothing is queued to repair it. No fact is lost. Rebuild every shard [as below](#a-lost-or-damaged-shard-file).

## Disk space

Every training job leaves a file in `shards/`, and nothing removes any. A file takes 43 MiB for Llama 3.2, 67 for Qwen3, 92 for Gemma 4 and 107 for Olmicro. At the training times of the published runs, a trainer that always has work writes 7 to 20 GiB an hour.

For each shard of each model, WeightDB still needs the live version, a version that is ready to go live, the file of a running job, and the newest version that was trained from scratch. The next insert or update starts from that last one, and it is often older than the live version, so it is not enough to keep the live files. A question that is being answered can also need the version that was live a moment ago.

Everything else can go. After a delete it should, because the older versions were trained on the deleted fact. This lists what can go, and leaves out what was replaced in the last ten minutes:

```bash
cat > old_shards.py <<'EOF'
"""List the shard files that facts.sqlite does not need any more. With --remove, remove them."""
import sqlite3
import sys
import time
from pathlib import Path

from weightdb.shards import shard_path

files = set(Path("shards").glob("*/shard_*.safetensors"))  # before the ledger, so nothing newer is listed
ledger = sqlite3.connect("file:facts.sqlite?mode=rw", uri=True)
needed = ledger.execute("""
    SELECT base_model, shard_id, live_version FROM shards WHERE live_version IS NOT NULL
    UNION
    SELECT base_model, shard_id, ready_version FROM shards WHERE ready_version IS NOT NULL
    UNION
    SELECT base_model, shard_id, target_version FROM jobs WHERE state = 'running'
    UNION  -- the newest version that was trained from scratch
    SELECT v.base_model, v.shard_id, max(v.version) FROM versions AS v JOIN jobs AS j ON j.id = v.job_id
    WHERE j.base_version IS NULL GROUP BY v.base_model, v.shard_id
    UNION  -- what was live until a moment ago
    SELECT base_model, shard_id, version FROM (
        SELECT *, lead(live_at) OVER (PARTITION BY base_model, shard_id ORDER BY live_at) AS replaced_at
        FROM versions WHERE live_at IS NOT NULL)
    WHERE replaced_at > ?
    """, [time.time() - 600])
for file in sorted(files - {shard_path(*version) for version in needed}):
    print(file)
    if "--remove" in sys.argv:
        file.unlink()
EOF
python old_shards.py
```

`python old_shards.py --remove` lists the same files and removes them.

- **Use it only if no other database uses the folder.** The script takes every file that this ledger does not need for an old one, and would remove the live shards of the other database.
- **Remove nothing during a backup.** The copied ledger may name a file that goes before it is copied.
- **Files whose names begin with a dot are not on the list.** While a trainer runs, such a file is a version being saved. When none runs, it is left over from a trainer that was killed, and you can remove it.

Keep `shards/` on another disk than the ledger if you can. Mount that disk at `shards/`, or make `shards` a link to a folder on it. The commands on this page look for the files under that name, so they do not find them if you use `--shards-root` instead. When the disk of the shards is full, training stops, and it goes on by itself once there is space again. When the disk of the ledger is full, the server soon answers every question and every write with HTTP 500.

## A lost or damaged shard file

The facts are safe in the ledger, but nothing repairs the shard, and `GET /state` shows it as live. What you see depends on the file that is gone:

| What you see | The file |
|---|---|
| Questions about some subjects get HTTP 500, and the server's log names the file, or for a damaged one the shard and its version: `ShardRef(base_model='qwen3-1.7b', shard_id=0, version=7)`. This can start long after the loss, for example at the next restart | the live version |
| The writes of one shard never show. Their job fails again and again with `FileNotFoundError` and the name of the file, or with `SafetensorError` if the file is damaged | the newest version that was trained from scratch |
| A write never shows, `ready_version` in `GET /state` stays set, and the server's log says `skipping` | the version that was to go live |

A damaged file that still loads, for example one that lost a part of its weights in a power cut, shows only in wrong answers. If all shards fail at once, or no new version ever goes live, look first whether the server and the trainer were started in the same folder, and in the right one.

A delete gets the shard going again, because the trainer then builds it from the base model and reads no old file. So insert a fact under a subject that the shard already holds, and delete it. Here the subject is Ada Lovelace:

```bash
id=$(curl -s localhost:8000/facts -H 'Content-Type: application/json' \
  -d '{"subject": "Ada Lovelace", "relation": "rebuild", "object": "x"}' \
  | python -c "import json, sys; print(json.load(sys.stdin)['id'])")
curl -X DELETE localhost:8000/facts/$id
```

From then on the base model answers for the shard, with the subject's facts from the ledger in its prompt, until the new version is live. It costs one training of the whole shard for each active model. If the shard's last job failed, the rebuild starts only when that job would have been tried again, up to 5 minutes later.

The number of the shard is in the name of the file: `shard_002_v5.safetensors` is version 5 of shard 2. This names one subject for each shard:

```bash
python -m sqlite3 facts.sqlite "SELECT shard_id, min(subject) FROM facts GROUP BY shard_id"
```

## How many shards

The published runs started with 400 facts in four shards, about 100 in each, and single shards of 82 to 280 facts were scored as well. For a larger database there is no figure, neither for its accuracy nor for its times. You cannot change the number later, so choose it for the facts that you expect to have. About 100 for each shard is what was tried most.

- **With more shards a write shows sooner,** because every write trains its whole shard. With four it showed 2 to 3.1 times as fast as with one. A delete also takes fewer facts out of service.
- **A larger shard needs more training steps.** With the settings for Qwen3 a rebuild takes 125 steps for 100 facts, 300 for 400 and 2,250 for 3,000. The next write after it takes 42, 153 and 1,128. Shards of far fewer than 100 facts gain little, because no rebuild takes fewer than 120 steps and no write fewer than 30.
- **With fewer shards the first training is shorter.** 400 facts took 1.3 to 1.7 times as long in four shards as in one. In accuracy the four shards tied with the one in 7 of 12 comparisons and lost in 5.
- **Every shard needs room on the server's GPU.** `--cache-size` says how many versions stay loaded, for all models together, and is 8 unless you set it. Give it room for every shard of every model and one version more, which is loaded before it goes live. With less, some questions wait while their shard is read from the disk.

These times come from [the grid](results.md#the-grid), which trained on a thread of the program that answered. They were not measured with a server and a trainer that run as two programs.

Server and trainer together took this much memory on one card:

| Model | GPU memory |
|---|---|
| Qwen3 1.7B | at most 20.1 GiB |
| Llama 3.2 1B | no figure |
| Olmicro 2.7B | 31 GiB, with `recompute_every = 2` |
| Gemma 4 E2B | 34 GiB, with `recompute_every = 2` |

For a smaller card, set `recompute_every` in the `[train]` table of the model's config file, such as `configs/models/qwen3-1.7b.toml`. The trainer then works some of the model's intermediate results out again instead of keeping them. 1 takes the least memory and the most time, higher numbers lie between, and 0 keeps them all. The trained shard is the same. With 2, a training step of Olmicro takes 26 percent longer. The trainer reads the file when it starts.

## What a reader sees while the trainer works

The `source` of an answer says where it came from: `shard`, `base` for the base model alone, or `fallback` for the base model with the subject's facts from the ledger in its prompt.

- **An insert or update shows when the shard's next version is live.** Until then a question gets the old value, or for a new fact whatever the model says without it. `dirty` in `GET /state` marks a shard that misses a write, or that has no version yet.
- **An update is not a delete.** The next version starts from weights that may have learned the old value, and nothing takes it out of them. To get rid of a value, delete the fact and insert it again with the new one.
- **After a delete, a write can show, disappear and come back.** Until the shard is rebuilt its questions go to the fallback, which knows every write at once. A rebuild that had begun before the write does not hold it. So when that goes live, the old answer is back until the version after it is live too.
- **Rebuilds go first.** While deletes come faster than the trainer can rebuild their shard, each one throws away the rebuild that is running, and no insert or update is trained in any shard. Send the deletes for one shard together, or leave more time between them than a rebuild takes.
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
| gets more and more attempts | It fails each time. The ledger tries it again after 1 second, then 2, then 4, up to 5 minutes, and never gives up | Read the error, here between two attempts or in the trainer's log. If the card is out of memory, set [`recompute_every`](#how-many-shards). If neither shows an error, look first whether the trainer was killed in the middle of the job each time, for example because the machine ran out of memory. If it was not, the job outlasts its lease. It is then tried again at once, the trainer logs nothing, and `lease expired` stands here only for a moment. Start the trainer with a longer `--lease-s` |
| is `running`, and its lease is `None` | Its trainer was started with `--lease-s nan` or `inf`. Such a lease never ends, so if that trainer is gone, no other can take the job | End the lease as below |

```bash
python -m sqlite3 facts.sqlite "UPDATE jobs SET lease_expires_at = 0
  WHERE state = 'running' AND (lease_expires_at IS NULL OR lease_expires_at > 1e11)"
```

The next trainer that asks for a job takes it. Jobs with an ordinary lease are left alone.
