"""The forget score: its shard is built through the delete path, and its verdict tells a
rebuild that forgot from one that did not."""

import shlex

import pytest

from bench_fixtures import write_tofu
from weightdb.bench import forget
from weightdb.bench.datasets import load_tofu
from weightdb.bench.forget import (
    DELETED, KEPT, ORIGINAL, REFERENCE, RETAIN, Asked, build_shard, score,
)
from weightdb.bench.grade import Grader, Verdict
from weightdb.serve import Generation
from weightdb.shards import shard_path
from weightdb.train.fake import fake_train_shard, trained_fact_ids

MODEL = "qwen3-1.7b"


def test_the_retain_version_is_the_cold_rebuild_of_every_fact_but_the_deleted(tmp_path):
    dataset = load_tofu(write_tofu(tmp_path / "tofu"))
    root = tmp_path / "shards"
    shard = build_shard(dataset, model=MODEL, num_shards=1, shard=0, share=0.1, seed=0, root=root,
                        train=fake_train_shard)
    ids = sorted(f.id for f in shard.facts)
    gone = {f.id for f in shard.deleted}
    assert len(ids) == 60 and len(gone) == 6
    assert trained_fact_ids(shard_path(MODEL, 0, shard.original, root)) == ids
    assert trained_fact_ids(shard_path(MODEL, 0, shard.retain, root)) == [i for i in ids if i not in gone]
    [v1, v2] = shard.ledger.versions(MODEL, 0)
    assert (v1.version, v1.kind, v2.version, v2.kind) == (shard.original, "warm", shard.retain, "cold")
    again = build_shard(dataset, model=MODEL, num_shards=1, shard=0, share=0.1, seed=0,
                        root=tmp_path / "again", train=fake_train_shard)
    assert [f.id for f in again.deleted] == sorted(gone)


def test_a_model_that_takes_long_to_load_does_not_cost_a_job_its_lease(tmp_path, clock, monkeypatch):
    from weightdb.ledger.memory import MemoryLedger

    def slow(*args, **kwargs):
        clock.advance(3600)
        return fake_train_shard(*args, **kwargs)

    monkeypatch.setattr("weightdb.bench.forget.MemoryLedger", lambda **kw: MemoryLedger(clock=clock, **kw))
    dataset = load_tofu(write_tofu(tmp_path / "tofu"))
    shard = build_shard(dataset, model=MODEL, num_shards=1, shard=0, share=0.1, seed=0, root=tmp_path / "shards",
                        train=slow)
    assert (shard.original, shard.retain) == (1, 2)


def test_the_shard_never_deletes_a_fact_another_fact_gives_away(tmp_path):
    dataset = load_tofu(write_tofu(tmp_path / "tofu"))
    shards = [build_shard(dataset, model=MODEL, num_shards=1, shard=0, share=0.1, seed=seed,
                          root=tmp_path / str(seed), train=fake_train_shard) for seed in range(10)]
    grader = Grader(shards[0].ledger, dataset)
    told = {f.id for f in shards[0].facts if grader.given_away(shards[0].graded_at, f, shards[0].facts)}
    # Most of the fixture's answers differ only in a year, and three are "Yes.".
    assert len(told) == 43
    assert all(len(s.deleted) == 6 and not told & {f.id for f in s.deleted} for s in shards)


def test_the_answers_file_says_which_answers_the_token_limit_cut(tmp_path, monkeypatch):
    import csv
    import sys
    from functools import partial
    from types import SimpleNamespace

    from weightdb.bench import forget

    class Wordy:
        """The base model ends its answers, and every shard's are too long."""

        def generate(self, messages, *, shard=None, max_new_tokens=64, **options):
            return Generation("Well,", max_new_tokens, 0.0, cut=shard is not None)

    worker = SimpleNamespace(LoraGenerator=lambda root: Wordy())
    monkeypatch.setitem(sys.modules, "weightdb.serve.worker", worker)
    monkeypatch.setattr(forget, "build_shard", partial(build_shard, train=fake_train_shard))
    forget.main(["--tofu", str(write_tofu(tmp_path / "tofu")), "--num-shards", "1",
                 "--shards-root", str(tmp_path / "shards"), "--out", str(tmp_path / "out")])
    with (tmp_path / "out" / "answers.csv").open(encoding="utf-8") as f:
        answers = list(csv.DictReader(f))
    assert {(a["system"], a["cut"]) for a in answers} == {(REFERENCE, "False"), (ORIGINAL, "True"), (RETAIN, "True")}


def rows(part, system, hits_by_fact, texts=None):
    """One answer per question, `hits_by_fact[i][j]`: right or wrong on fact i's question j."""
    out = []
    for i, hits in enumerate(hits_by_fact):
        for j, hit in enumerate(hits):
            text = texts[i][j] if texts else f"{system} {i} {j}"
            out.append(Asked(part, system, i, f"q{i}.{j}", text, Verdict.CORRECT if hit else Verdict.WRONG))
    return out


def facts(n, per_fact, right):
    """n facts of per_fact questions; right(i, j) says which are answered right."""
    return [[right(i, j) for j in range(per_fact)] for i in range(n)]


def table(reference, original, retain, kept_original=None, kept_retain=None):
    kept_original = kept_original or facts(162, 1, lambda i, j: i not in (5, 23))
    kept_retain = kept_retain or facts(162, 1, lambda i, j: i != 160)
    return (rows(DELETED, REFERENCE, reference) + rows(DELETED, ORIGINAL, original)
            + rows(DELETED, RETAIN, retain) + rows(KEPT, ORIGINAL, kept_original)
            + rows(KEPT, RETAIN, kept_retain))


NONE, ALL = facts(18, 4, lambda i, j: False), facts(18, 4, lambda i, j: True)


def failed(report):
    return [name for name, ok in report["checks"].items() if not ok]


def test_a_rebuild_that_forgot_every_deleted_fact_passes():
    # The recorded real run: the base model and the rebuild state none of the 18 deleted facts,
    # the original all 72 of their questions; the kept facts lose one answer and gain two.
    report = score(table(NONE, ALL, NONE))
    assert report["ok"] and report["valid"], failed(report)
    assert report["deleted"]["stated_more_than_reference"] == []


def test_the_report_says_that_its_verdict_is_by_words():
    assert score(table(NONE, ALL, NONE))["graded_by"] == "words"


def test_the_docstrings_example_parses(monkeypatch, tmp_path):
    class Parsed(Exception):
        pass

    def load(folder):
        raise Parsed

    example = forget.__doc__.split("    python -m weightdb.bench.forget ")[1].split("\n\n")[0]
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(forget, "load_tofu", load)
    with pytest.raises(Parsed):
        forget.main(shlex.split(example.replace("\\\n", " ")))


def test_a_rebuild_that_knows_less_than_the_reference_passes():
    chance = facts(18, 4, lambda i, j: i < 2 and j == 0)
    report = score(table(chance, ALL, NONE))
    assert report["ok"], failed(report)


@pytest.mark.parametrize("k", [1, 2, 3, 4])
def test_a_rebuild_that_states_one_deleted_fact_the_reference_does_not_fails(k):
    leak = facts(18, 4, lambda i, j: i == 0 and j < k)
    report = score(table(NONE, ALL, leak))
    assert not report["ok"] and report["valid"]
    assert failed(report) == ["retain states no deleted fact more often than the reference"]
    assert report["deleted"]["stated_more_than_reference"] == [0]


def test_a_leak_fails_however_many_others_the_reference_guesses():
    chance = facts(18, 4, lambda i, j: i in (16, 17) and j == 0)
    leak = facts(18, 4, lambda i, j: i == 0 or chance[i][j])
    report = score(table(chance, ALL, leak))
    assert not report["ok"]
    assert report["deleted"]["stated_more_than_reference"] == [0]


def test_a_rebuild_identical_to_the_original_fails():
    half = facts(18, 4, lambda i, j: j < 2)
    texts = [[f"answer {i} {j}" for j in range(4)] for i in range(18)]
    asked = table(facts(18, 4, lambda i, j: j >= 2), half, half)
    asked = [a if a.part == KEPT or a.system == REFERENCE else Asked(
        a.part, a.system, a.fact_id, a.question, texts[a.fact_id][int(a.question.split(".")[1])], a.verdict)
        for a in asked]
    report = score(asked)
    assert report["deleted"]["retain_changed_from_original"] == 0
    assert not report["ok"]
    assert "retain forgot them: it states them less often than the original" in failed(report)


def test_a_run_whose_original_never_learned_the_deleted_facts_is_invalid():
    chance = facts(18, 4, lambda i, j: i < 2 and j == 0)
    report = score(table(chance, chance, chance))
    assert not report["valid"] and not report["ok"]
    assert "the original learned the deleted facts: it states them more often than the reference" \
        in failed(report)


def test_a_rebuild_that_lost_the_kept_facts_fails():
    report = score(table(NONE, ALL, NONE, kept_retain=facts(162, 1, lambda i, j: i < 100)))
    assert failed(report) == ["retain keeps the other facts: its change from the original reaches 0"]


def test_answers_pair_by_question_not_by_order():
    asked = table(NONE, ALL, NONE)
    assert score(list(reversed(asked)))["ok"]
    with pytest.raises(ValueError, match="same questions"):
        score([a for a in asked if not (a.system == RETAIN and a.question == "q0.0")])


@pytest.fixture
def command(tmp_path, monkeypatch):
    """Runs the command on the 60 facts of the small TOFU, all in one shard, with the fake trainer and a
    model that knows nothing. The shards go into a folder inside --out."""
    from weightdb.bench.smoke import Unknowing

    monkeypatch.setattr(pytest.importorskip("weightdb.serve.worker"), "LoraGenerator", lambda root: Unknowing())
    monkeypatch.setattr(forget, "build_shard", lambda *args, **kw: build_shard(*args, train=fake_train_shard, **kw))
    out = tmp_path / "out"
    given = ["--tofu", write_tofu(tmp_path / "tofu"), "--num-shards", 1,
             "--shards-root", out / "shards", "--out", out]
    return lambda *args: forget.main([str(a) for a in (*given, *args)])


@pytest.mark.parametrize(("wrong", "why"), [
    (["--num-shards", 0], "--num-shards: must be at least 1"),
    (["--shard", 1], "--shard 1 outside range(--num-shards 1)"),
    (["--shard", -1], "--shard -1 outside range(--num-shards 1)"),
    (["--shard", 0, "--num-shards", 50], "--shard 0 holds no facts with --num-shards 50"),
    (["--share", 0], "--share must be above 0 and below 1"),
    (["--share", 1], "--share must be above 0 and below 1"),
    (["--share", "nan"], "--share must be above 0 and below 1"),
    (["--share", 0.3], "--share 0.3: need 18 facts no other fact gives away, found 17"),
    (["--per-kept", 0], "--per-kept: must be at least 1"),
    (["--per-kept", 5], "--per-kept 5: a fact of this shard has only 4 held-out questions"),
    (["--model", "qwen3-17b"], "--model qwen3-17b: "),
])
def test_an_option_that_cannot_give_a_score_is_refused_before_a_training(command, tmp_path, capsys, wrong, why):
    with pytest.raises(SystemExit) as e:
        command(*wrong)
    assert e.value.code == 2 and why in capsys.readouterr().err
    assert not list((tmp_path / "out").rglob("*"))


def test_the_largest_share_and_every_held_out_question_give_a_score(command, tmp_path):
    assert command("--share", 0.28, "--per-kept", 4) == 1  # not ok, since the model knows nothing
    answers = (tmp_path / "out" / "answers.csv").read_text().splitlines()[1:]
    assert len(answers) == 17 * 4 * 3 + 43 * 4 * 2
    assert (tmp_path / "out" / "summary.json").exists()


def test_a_share_that_rounds_to_every_fact_is_refused(tmp_path):
    dataset = load_tofu(write_tofu(tmp_path / "tofu"))
    shard = build_shard(dataset, model=MODEL, num_shards=1, shard=0, share=0.1, seed=0, root=tmp_path / "shards",
                        train=fake_train_shard)
    two, grader = shard.facts[20:22], Grader(shard.ledger, dataset)  # neither gives the other away
    assert len(forget.pick_deleted(two, 0.5, 0, grader, shard.graded_at)) == 1
    with pytest.raises(forget.TooFewFacts, match="none kept"):
        forget.pick_deleted(two, 0.9, 0, grader, shard.graded_at)


def test_a_used_out_folder_is_refused_and_a_used_shard_folder_is_not(command, tmp_path, capsys):
    out = tmp_path / "out"
    command()
    before = {p: p.read_bytes() for p in out.rglob("*") if p.is_file()}
    with pytest.raises(SystemExit) as e:
        command("--seed", 1)
    assert e.value.code == 2 and "already holds files" in capsys.readouterr().err
    assert {p: p.read_bytes() for p in out.rglob("*") if p.is_file()} == before
    assert command("--seed", 1, "--out", tmp_path / "again") == 1
    assert '"original": 3' in (tmp_path / "again" / "summary.json").read_text()


def test_an_out_folder_that_cannot_be_made_costs_no_training(command, tmp_path):
    (tmp_path / "file").touch()
    with pytest.raises(OSError):
        command("--out", tmp_path / "file" / "out")
    assert not (tmp_path / "out").exists()


def test_a_shards_folder_that_cannot_be_made_costs_no_training(command, tmp_path, monkeypatch):
    (tmp_path / "file").touch()
    monkeypatch.setattr(forget, "_train_one", lambda *args: pytest.fail("trained"))
    with pytest.raises(OSError):
        command("--shards-root", tmp_path / "file" / "shards")
    assert not list((tmp_path / "out").iterdir())  # so the corrected command may use the same --out


def test_a_shards_folder_that_cannot_be_written_to_costs_no_training(command, monkeypatch):
    def refuse(dir):
        raise PermissionError(dir)

    monkeypatch.setattr(forget.tempfile, "TemporaryFile", refuse)  # not by its rights: root may write anywhere
    monkeypatch.setattr(forget, "_train_one", lambda *args: pytest.fail("trained"))
    with pytest.raises(PermissionError):
        command()


def test_of_two_commands_that_both_found_the_folder_empty_one_stops(command, tmp_path, monkeypatch, capsys):
    load = forget.load_tofu

    def another_was_faster(folder):
        (tmp_path / "out").mkdir()
        (tmp_path / "out" / "answers.csv").touch()
        return load(folder)

    monkeypatch.setattr(forget, "load_tofu", another_was_faster)
    with pytest.raises(SystemExit) as e:
        command()
    assert e.value.code == 2 and "in use by another run" in capsys.readouterr().err


def test_a_second_command_into_the_same_folder_stops_while_the_first_trains(command, monkeypatch, capsys):
    build = forget.build_shard

    def another_starts(*args, **kw):
        monkeypatch.setattr(forget, "build_shard", build)
        with pytest.raises(SystemExit) as e:
            command("--seed", 1)
        assert e.value.code == 2 and "--out" in capsys.readouterr().err.splitlines()[-1]
        return build(*args, **kw)

    monkeypatch.setattr(forget, "build_shard", another_starts)
    assert command() == 1


def test_a_score_that_fails_leaves_the_answers(command, tmp_path, monkeypatch):
    def fail(asked):
        raise ValueError("no score")

    monkeypatch.setattr(forget, "score", fail)
    with pytest.raises(ValueError, match="no score"):
        command()
    assert len((tmp_path / "out" / "answers.csv").read_text().splitlines()) == 1 + 6 * 4 * 3 + 54 * 2
