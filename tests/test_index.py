"""FactIndex keeps exactly the facts it was given, under their ledger ids."""

import pytest

from weightdb.index import FactIndex, HashEmbedder
from weightdb.ledger.memory import MemoryLedger


def test_search_finds_the_fact_that_shares_the_questions_words():
    ledger = MemoryLedger(num_shards=2)
    paris = ledger.insert_fact("Paris", "capital of", "France")
    rome = ledger.insert_fact("Rome", "capital of", "Italy")
    marie = ledger.insert_fact("Marie Curie", "field of work", "physics")
    index = FactIndex(HashEmbedder())
    index.add([paris, rome, marie])

    assert index.search("What field did Marie Curie work in?", k=1) == [marie.id]
    assert index.search("Which country is Rome the capital of?", k=1) == [rome.id]
    assert sorted(index.search("capital", k=10)) == [paris.id, rome.id, marie.id]


def test_removed_ids_are_never_returned_and_unknown_ids_are_ignored():
    ledger = MemoryLedger(num_shards=2)
    a = ledger.insert_fact("Paris", "capital of", "France")
    b = ledger.insert_fact("Rome", "capital of", "Italy")
    index = FactIndex(HashEmbedder())
    index.add([a, b])

    assert index.remove([a.id, 999]) == 1
    assert index.ids() == [b.id]
    assert index.search("Paris capital of France", k=5) == [b.id]
    assert index.remove([a.id]) == 0


def test_an_id_goes_in_once():
    ledger = MemoryLedger(num_shards=2)
    a = ledger.insert_fact("Paris", "capital of", "France")
    index = FactIndex(HashEmbedder())
    index.add([a])
    with pytest.raises(ValueError):
        index.add([a])
    assert len(index) == 1
    assert FactIndex(HashEmbedder()).search("anything", k=3) == []


def test_a_search_leaves_torch_the_threads_it_had():
    torch = pytest.importorskip("torch")
    before = torch.get_num_threads()
    torch.set_num_threads(2)
    try:
        index = FactIndex(HashEmbedder())
        index.add([MemoryLedger(num_shards=2).insert_fact("Paris", "capital of", "France")])
        index.search("Paris", k=1)
        assert torch.get_num_threads() == 2
    finally:
        torch.set_num_threads(before)
