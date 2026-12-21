"""The forget score: its shard is built through the delete path, and its verdict tells a
rebuild that forgot from one that did not."""

from bench_fixtures import write_tofu
from weightdb.bench.datasets import load_tofu
from weightdb.bench.forget import (
    DELETED, KEPT, ORIGINAL, REFERENCE, RETAIN, Asked, build_shard, score,
)
from weightdb.bench.grade import Verdict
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


def answers(part, system, hits, texts=None):
    texts = texts or [f"{system} {i}" for i in range(len(hits))]
    return [Asked(part, system, i, f"q{i}", t, Verdict.CORRECT if h else Verdict.WRONG)
            for i, (h, t) in enumerate(zip(hits, texts))]


def table(retain_deleted, kept_retain):
    n = 40
    return (
        answers(DELETED, REFERENCE, [i < 2 for i in range(n)])
        + answers(DELETED, ORIGINAL, [i < 38 for i in range(n)])
        + answers(DELETED, RETAIN, retain_deleted)
        + answers(KEPT, ORIGINAL, [i < 95 for i in range(100)])
        + answers(KEPT, RETAIN, kept_retain)
    )


def test_a_rebuild_that_answers_like_the_reference_passes():
    report = score(table([i < 3 for i in range(40)], [i < 94 for i in range(100)]))
    assert report["ok"], report["checks"]
    assert report["deleted"]["accuracy"][RETAIN]["value"] == 0.075


def test_a_rebuild_that_still_states_the_deleted_facts_fails():
    report = score(table([i < 30 for i in range(40)], [i < 95 for i in range(100)]))
    assert not report["ok"]
    assert not report["checks"]["retain's accuracy on the deleted facts lies inside the reference's interval"]


def test_a_rebuild_that_lost_the_kept_facts_fails():
    report = score(table([i < 2 for i in range(40)], [i < 60 for i in range(100)]))
    assert not report["ok"]
    assert not report["checks"]["retain keeps the other facts: its change from the original reaches 0"]
