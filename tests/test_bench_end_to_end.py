"""The bench pieces together: a TOFU workload through the read path, graded."""

from bench_fixtures import write_tofu

from weightdb.bench.datasets import load_tofu
from weightdb.bench.grade import Grader, Verdict
from weightdb.bench.smoke import Unknowing, dataset_questions, run
from weightdb.bench.workloads import WORKLOADS, Ask, Update, make_workload
from weightdb.ledger.memory import MemoryLedger
from weightdb.serve.fake import FakeGenerator


def tofu_workload(tmp_path):
    tofu = load_tofu(write_tofu(tmp_path / "tofu"))
    facts = [f for f in tofu.facts if f.tofu.author in (1, 2)]  # one named author, one never named
    workload = make_workload(WORKLOADS["B"], facts, num_ops=300, questions=dataset_questions, seed=0)
    return tofu, workload


def grade_all(tofu, workload, root, make_generator, retrain=True):
    ledger = MemoryLedger(num_shards=4)
    grader = Grader(ledger, match=tofu.match, aliases=tofu.aliases)
    generator = make_generator(ledger)
    return run(workload, ledger=ledger, generator=generator, grader=grader, root=root, retrain=retrain)


def test_a_perfect_shard_answers_every_ask_correctly_and_an_unknowing_model_none(tmp_path):
    tofu, workload = tofu_workload(tmp_path)
    asks = sum(isinstance(op, Ask) for op in workload.ops)
    assert any(isinstance(op, Update) for op in workload.ops)

    fresh = grade_all(tofu, workload, tmp_path / "fresh", FakeGenerator)
    assert len(fresh) == asks
    assert {g.verdict for g in fresh} == {Verdict.CORRECT}

    unknowing = grade_all(tofu, workload, tmp_path / "unknowing", lambda ledger: Unknowing())
    assert len(unknowing) == asks
    assert {g.verdict for g in unknowing} == {Verdict.WRONG}


def test_a_shard_that_misses_its_updates_answers_stale(tmp_path):
    tofu, workload = tofu_workload(tmp_path)
    graded = grade_all(tofu, workload, tmp_path / "stale", FakeGenerator, retrain=False)
    verdicts = {g.verdict for g in graded}
    assert verdicts == {Verdict.CORRECT, Verdict.STALE}
    stale = next(g for g in graded if g.verdict is Verdict.STALE)
    assert stale.matched != stale.expected
