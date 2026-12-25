import subprocess
import sys
from collections import Counter

import pytest

from weightdb.bench.data import Example
from weightdb.bench.datasets import BenchFact
from weightdb.bench.workloads import (
    WORKLOADS,
    Ask,
    Delete,
    Insert,
    Update,
    WorkloadSpec,
    apply,
    make_workload,
)
from weightdb.ledger import FactNotFound
from weightdb.ledger.memory import MemoryLedger

RELATIONS = ("birthplace", "employer")


def fact(i, relation=None, new_objects=()):
    relation = relation or RELATIONS[i % 2]
    object = f"{relation} value {i % 7}"
    return BenchFact(f"Person {i}", relation, object, "q?", True, new_objects=new_objects)


FACTS = [fact(i) for i in range(100)]
INSERTS = [fact(i) for i in range(100, 500)]


def eval_questions(facts, *, split="train", per_fact=1, seed=0):
    """Stand-in for build_examples: `per_fact` questions per fact that say which they are."""
    assert split == "eval"
    return [
        Example(f.id, f"Q{k}: {f.relation} of {f.subject}?", f.object)
        for f in facts
        for k in range(per_fact)
    ]


def workload(name, facts=FACTS, num_ops=4000, **kwargs):
    kwargs.setdefault("inserts", INSERTS if name == "D" else ())
    return make_workload(WORKLOADS[name], facts, num_ops=num_ops, questions=eval_questions, **kwargs)


def test_a_seed_gives_the_same_workload_and_another_seed_another():
    assert workload("A", seed=1) == workload("A", seed=1)
    assert workload("A", seed=1).ops != workload("A", seed=2).ops


def test_the_workload_is_the_same_in_another_process():
    code = (
        "import hashlib, sys; sys.path.insert(0, 'tests');"
        "import test_bench_workloads as t;"
        "ops = t.workload('A', seed=3).ops + t.workload('D', seed=3).ops;"
        "print(hashlib.sha256(repr(ops).encode()).hexdigest())"
    )
    digests = {
        subprocess.run(
            [sys.executable, "-c", code],
            env={"PYTHONHASHSEED": seed, "PYTHONPATH": ":".join(sys.path)},
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        for seed in ("1", "2")
    }
    assert len(digests) == 1


@pytest.mark.parametrize(
    "name, asks, updates, inserts",
    [("A", 0.50, 0.50, 0.0), ("B", 0.95, 0.05, 0.0), ("C", 1.0, 0.0, 0.0), ("D", 0.95, 0.0, 0.05)],
)
def test_each_workload_has_its_mix_of_operations(name, asks, updates, inserts):
    w = workload(name)
    kinds = Counter(type(op) for op in w.ops)
    assert len(w.ops) == 4000 and kinds[Delete] == 0
    for kind, share in [(Ask, asks), (Update, updates), (Insert, inserts)]:
        assert abs(kinds[kind] / 4000 - share) <= 0.02, (kind, kinds[kind])
    assert w.load == tuple(Insert(f.subject, f.relation, f.object) for f in FACTS)


def test_zipfian_asks_go_mostly_to_a_few_scrambled_facts():
    asks = Counter(op.subject for op in workload("C").ops)
    uniform = 4000 / len(FACTS)
    hottest = [subject for subject, _ in asks.most_common(10)]
    assert asks[hottest[0]] > 10 * uniform
    assert sum(asks[s] for s in hottest) > 0.4 * 4000
    first_loaded = {f"Person {i}" for i in range(10)}
    assert len(first_loaded & set(hottest)) <= 5  # scrambled: the hot facts aren't the first loaded


def test_latest_asks_go_mostly_to_the_newest_facts():
    order = [f"Person {i}" for i in range(100)]
    asks = newest_ten = older_than_hundred = 0
    w = workload("D")
    for op in w.ops:
        if isinstance(op, Insert):
            order.append(op.subject)
            continue
        assert op.subject in order  # never ahead of its insert
        if len(order) >= 110:  # so the newest ten are all inserted ones
            asks += 1
            newest_ten += op.subject in order[-10:]
        older_than_hundred += op.subject in order[:-100]
    assert newest_ten > 0.35 * asks
    assert older_than_hundred > 0  # every fact loaded or inserted so far can be asked about
    inserted = [op.subject for op in w.ops if isinstance(op, Insert)]
    assert inserted == [f.subject for f in INSERTS[: len(inserted)]]


def test_latest_asks_pick_the_loaded_facts_in_no_order_of_the_file():
    """PopQA's file is sorted by relation, so its last facts all ask the same thing."""
    last_ten = {f.subject for f in FACTS[-10:]}
    asked = [
        op.subject
        for seed in range(40)
        for op in workload("D", num_ops=50, seed=seed).ops
        if isinstance(op, Ask)
    ]
    assert 0.05 < sum(subject in last_ten for subject in asked) / len(asked) < 0.2


def test_an_update_always_changes_the_value_to_another_of_its_relation():
    current = {(f.subject, f.relation): f.object for f in FACTS}
    seen = {r: {f.object for f in FACTS if f.relation == r} for r in RELATIONS}
    updates = [op for op in workload("A").ops if isinstance(op, Update)]
    assert len({(op.subject, op.relation) for op in updates}) > 20
    for op in updates:
        assert op.object != current[op.subject, op.relation]
        assert op.object in seen[op.relation]
        current[op.subject, op.relation] = op.object


def test_an_update_takes_the_new_object_the_dataset_offers():
    facts = [fact(0, new_objects=("Croatia",)), *FACTS[1:]]
    ops = workload("A", facts).ops
    updates = [op.object for op in ops if isinstance(op, Update) and op.subject == "Person 0"]
    assert updates[:4] == ["Croatia", facts[0].object, "Croatia", facts[0].object]


def test_updates_skip_facts_with_no_other_value_to_take():
    # As in TOFU, where a question is its own relation and only some have perturbed answers.
    lonely = [fact(i, relation=f"only Person {i} has this") for i in range(50)]
    facts = [*lonely, *FACTS[50:]]
    w = workload("A", facts)
    kinds = Counter(type(op) for op in w.ops)
    assert abs(kinds[Update] / 4000 - 0.5) <= 0.02
    updated = {op.subject for op in w.ops if isinstance(op, Update)}
    asked = {op.subject for op in w.ops if isinstance(op, Ask)}
    assert updated and not updated & {f.subject for f in lonely}
    assert asked & {f.subject for f in lonely}
    with pytest.raises(ValueError, match="no loaded fact has another value"):
        workload("B", lonely)


def test_asks_cycle_through_each_facts_held_out_questions():
    asks = [op.question for op in workload("C", per_fact=2).ops if op.subject == "Person 7"]
    assert len(asks) >= 4
    assert asks[:4] == [f"Q{k}: employer of Person 7?" for k in (0, 1, 0, 1)]


def test_a_workload_refuses_what_it_could_not_run():
    lonely = [fact(0, relation="only one has this")]
    assert workload("C", lonely).ops  # asks only: nothing to update
    with pytest.raises(ValueError, match="share a subject"):
        workload("C", [*FACTS, FACTS[0]])
    with pytest.raises(ValueError, match="ran out"):
        workload("D", inserts=INSERTS[:5])
    with pytest.raises(ValueError):
        WorkloadSpec("E", ask=0.9, update=0.0, insert=0.05)


def test_apply_runs_each_write_on_the_live_fact():
    ledger = MemoryLedger()
    born = apply(ledger, Insert("Ada", "born in", "London"))
    moved = apply(ledger, Update("ada", "Born in", "Marylebone"))
    assert ledger.get_fact(born.id).replaced_by == moved.id
    gone = apply(ledger, Delete("Ada", "born in"))
    assert gone.id == moved.id and ledger.facts_as_of(subject="Ada") == []
    with pytest.raises(FactNotFound):
        apply(ledger, Update("Ada", "born in", "Paris"))
