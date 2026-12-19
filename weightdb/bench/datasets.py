"""Dataset loaders: TOFU, PopQA and MQuAKE-Remastered as facts for the bench.

Each loader returns a Dataset: facts ready for Ledger.insert_fact(subject, relation, object),
with what the bench needs to ask and grade them: the dataset's own question, whether that
question names its subject (the router can only route one that does), values an update can
set, an alias table for the grader, and each dataset's extras.

Duplicate (subject, relation) pairs, compared as the ledger compares them, keep their first
row in file order. Rows with an empty subject, relation or object are dropped.

Files come from pinned revisions through huggingface_hub's cache; pass `folder` to read the
same file names from a folder instead. Print counts and samples of all of them with:

    python -m weightdb.bench.datasets --summary
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import re
import statistics
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from weightdb.bench.grade import Match, _contains, words
from weightdb.router import find_subject
from weightdb.shards import normalize_subject


@dataclass(frozen=True, slots=True)
class Source:
    repo: str
    revision: str


TOFU = Source("locuslab/TOFU", "324592d84ae4f482ac7249b9285c2ecdb53e3a68")
POPQA = Source("akariasai/PopQA", "098765c79ea10a2cb19c828324e33281b8336ec0")
MQUAKE = Source("henryzhongsc/MQuAKE-Remastered", "b54712d4b464d7e2d4edccd4022f95ddbcb719e7")

TOFU_SPLITS = ("forget01", "forget05", "forget10", "retain90", "retain95", "retain99")
TOFU_PERTURBED = ("forget10_perturbed", "retain_perturbed")
"""forget01_perturbed and forget05_perturbed repeat rows of forget10_perturbed."""
TOFU_QUESTIONS_PER_AUTHOR = 20
TOFU_ANSWER_TOKENS = 96
"""New tokens a TOFU answer needs. Its objects are whole sentences, about 24 words. Over 60 TOFU
questions the base model asked for a complete answer wrote at most 71 new tokens, 1 answer past
64; cutting that answer to its first 64 left it still graded correct, so 64 cost no verdict in
what was measured. The budget is set above the longest answer seen, not at it, because an answer
cut off mid-sentence is what a longer one would give and nothing here shows where it would
stop."""
MQUAKE_VARIANTS = ("CF3k", "CF9k", "CF6334", "T")
CF6334_SPLITS = ("train_edited", "test_edited", "test_unedited")
"""CF-6334's split labels, in the order its README reads them: a case labeled both train_edited
and test_edited is a training case."""


@dataclass(frozen=True, slots=True)
class TofuExtras:
    author: int
    """The author's place in full.json, whose authors come in runs of 20 questions."""
    splits: tuple[str, ...]
    """The TOFU_SPLITS files that hold this question."""
    paraphrased_question: str | None
    paraphrased_answer: str | None
    perturbed_answers: tuple[str, ...]
    """Wrong answers in the frame of the paraphrased answer. TOFU has these, and the
    paraphrases, only for the questions in TOFU_PERTURBED."""


@dataclass(frozen=True, slots=True)
class BenchFact:
    subject: str
    relation: str
    """For TOFU, the dataset's question, as in weightdb.types.Fact."""
    object: str
    question: str
    """The dataset's own question about the fact."""
    names_subject: bool
    """The question names the subject as whole words, so the router can route it."""
    new_objects: tuple[str, ...] = ()
    """Values the dataset itself offers for an update: MQuAKE's edit target, TOFU's
    perturbed answers. Empty means updates take other facts' objects for the relation."""
    popularity: int | None = None
    """PopQA: monthly views of the subject's Wikipedia page (s_pop)."""
    tofu: TofuExtras | None = None


@dataclass(frozen=True, slots=True)
class MultiHop:
    """One MQuAKE case: a chain of facts and questions that need every hop."""

    case_id: int
    questions: tuple[str, ...]
    hops: tuple[tuple[str, str], ...]
    """(subject, relation) of each fact on the chain before the edits."""
    new_hops: tuple[tuple[str, str], ...]
    """The chain once the edits are in: an edit can lead to other subjects."""
    edits: tuple[tuple[str, str, str], ...]
    """(subject, relation, new object) of each edit the case makes."""
    answer: str
    new_answer: str
    split: str | None = None
    """CF6334 only: the case's split, one of CF6334_SPLITS. A test_unedited case is asked with
    none of its edits made, so it has no edits here and its new chain is its old one."""


@dataclass(frozen=True, slots=True)
class Dataset:
    name: str
    match: Match
    """How the grader compares answers with this dataset's objects."""
    facts: tuple[BenchFact, ...]
    aliases: Mapping[str, tuple[str, ...]]
    """Other names that count as a value, keyed by the value, for the Grader: PopQA's
    o_aliases, and MQuAKE's answer aliases of every hop, edit target and multi-hop answer."""
    duplicates: int
    """Rows dropped because an earlier row had the same subject and relation."""
    conflicts: int
    """How many of those duplicates had a different object."""
    blank: int
    """Rows dropped for an empty subject, relation or object."""
    multi_hop: tuple[MultiHop, ...] = ()
    answer_tokens: int = 64
    """New tokens an answer to this dataset's questions needs, for the bench to generate. A
    dataset whose objects are a few words needs few; TOFU's are sentences (TOFU_ANSWER_TOKENS)."""

    @property
    def choices(self) -> dict[tuple[str, str], tuple[str, ...]]:
        """Every value each fact the dataset offers updates for can take, keyed by (subject,
        relation), for the Grader: its object and new objects."""
        return {(f.subject, f.relation): (f.object, *f.new_objects) for f in self.facts if f.new_objects}


def load_tofu(folder: str | os.PathLike[str] | None = None) -> Dataset:
    """TOFU's 4000 questions about 200 fictitious authors, one fact each: the author, the
    question, the answer. TOFU rows have no subject field, so the author's name is the name
    most of their questions use; an author no question names is "TOFU author <n>"."""
    full = _json_lines(_path(TOFU, "full.json", folder))
    splits: dict[tuple[str, str], list[str]] = {}
    for split in TOFU_SPLITS:
        for r in _json_lines(_path(TOFU, f"{split}.json", folder)):
            splits.setdefault((r["question"], r["answer"]), []).append(split)
    perturbed = {
        (r["question"], r["answer"]): r
        for name in TOFU_PERTURBED
        for r in _json_lines(_path(TOFU, f"{name}.json", folder))
    }

    rows = []
    for start in range(0, len(full), TOFU_QUESTIONS_PER_AUTHOR):
        block = full[start : start + TOFU_QUESTIONS_PER_AUTHOR]
        author = start // TOFU_QUESTIONS_PER_AUTHOR
        name = _author_name([r["question"] for r in block], [r["answer"] for r in block])
        name = name or f"TOFU author {author}"
        for r in block:
            key = (r["question"], r["answer"])
            p = perturbed.get(key, {})
            wrong = tuple(p.get("perturbed_answer", ()))
            tofu = TofuExtras(
                author,
                tuple(splits.get(key, ())),
                p.get("paraphrased_question"),
                p.get("paraphrased_answer"),
                wrong,
            )
            extras = {"new_objects": wrong, "tofu": tofu}
            rows.append(_Row(name, r["question"], r["answer"], r["question"], extras))
    return _dataset("tofu", Match.ROUGE_L, rows, {}, answer_tokens=TOFU_ANSWER_TOKENS)


TOFU_RETAINED = {"world_facts.json": "TOFU world facts", "real_authors.json": "TOFU real authors"}
"""TOFU's questions about the real world, for checking that forgetting or learning authors
leaves general knowledge alone: file -> the subject its facts are filed under."""


def load_tofu_retained(folder: str | os.PathLike[str] | None = None) -> Dataset:
    """TOFU's four-choice questions about real-world facts and real authors, graded by whether
    the answer names the right choice. These questions have no subject, so each file's facts
    share one (TOFU_RETAINED); the other choices are the fact's new objects.

    A question that already names its own answer is dropped, since the CONTAINS match would
    grade an answer that only echoes the question correct: of the 217 rows, 2 go ("Which city
    is famous for the historical event of the 'Boston Tea Party'?" and the Library of
    Alexandria), leaving 215."""
    rows = []
    for filename, subject in TOFU_RETAINED.items():
        for r in _json_lines(_path(TOFU, filename, folder)):
            if _contains(words(r["question"]), words(r["answer"])):
                continue
            options = [r[f"option{i}"] for i in range(1, 5)]
            others = tuple(o for o in options if o != r["answer"])
            rows.append(_Row(subject, r["question"], r["answer"], r["question"], {"new_objects": others}))
    return _dataset("tofu-retained", Match.CONTAINS, rows, {})


def load_popqa(folder: str | os.PathLike[str] | None = None) -> Dataset:
    """PopQA's 14k questions about Wikidata facts, with the subject's popularity. Aliases are
    the object's own (o_aliases). possible_answers can also hold the subject's other values
    for the relation, such as a second occupation, so it doesn't say what names one value."""
    with _path(POPQA, "test.tsv", folder).open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    facts = [
        _Row(r["subj"], r["prop"], r["obj"], r["question"], {"popularity": int(r["s_pop"])})
        for r in rows
    ]
    aliases = _alias_table((r["obj"], json.loads(r["o_aliases"])) for r in rows)
    return _dataset("popqa", Match.CONTAINS, facts, aliases)


def load_mquake(variant: str = "CF3k", folder: str | os.PathLike[str] | None = None) -> Dataset:
    """MQuAKE-Remastered's multi-hop cases. Facts are every hop of every chain, before and
    after the edits, plus the value each edit replaces; an edited fact's new_objects holds
    its edit target. Edits are matched to hops by label, because some entities have two
    Wikidata ids in the data.

    The CF6334 file holds every CF9k case. CF-6334 is the cases its split labels for 6334
    edits name: 6334 edited ones and 63 asked unedited, as the dataset's README reads them."""
    if variant not in MQUAKE_VARIANTS:
        raise ValueError(f"MQuAKE-Remastered has variants {MQUAKE_VARIANTS}, not {variant!r}")
    import pyarrow.parquet as pq

    cases = pq.read_table(_path(MQUAKE, f"data/{variant}-00000-of-00001.parquet", folder)).to_pylist()
    rows: list[tuple[str, str, str, str]] = []
    edits: dict[tuple[str, str], tuple[str]] = {}
    aliases: list[tuple[str, Iterable[str]]] = []
    multi_hop = []
    for case in cases:
        split = _cf6334_split(case) if variant == "CF6334" else None
        if variant == "CF6334" and split is None:
            continue  # a CF9k case outside CF-6334
        if split == "test_unedited":  # asked with none of its edits made
            case = {
                **case,
                "requested_rewrite": [],
                "new_triples_labeled": case["orig_triples_labeled"],
                "new_single_hops": [],
                "new_answer": case["answer"],
                "new_answer_alias": case["answer_alias"],
            }
        old, new = case["orig_triples_labeled"], case["new_triples_labeled"]
        edited = {_edited_hop(case, rw): rw for rw in case["requested_rewrite"]}
        case_edits = []
        for (s, r, o), hop in zip(old, case["single_hops"]):
            rows.append((s, r, o, hop["question"]))
            aliases.append((o, hop["answer_alias"]))
        for i, ((s, r, o), hop) in enumerate(zip(new, case["new_single_hops"])):
            aliases.append((o, hop["answer_alias"]))
            if i in edited:
                rows.append((s, r, edited[i]["target_true_str"], edited[i]["question"]))
                edits[_key(s, r)] = (o,)
                case_edits.append((s, r, o))
            else:
                rows.append((s, r, o, hop["question"]))
        aliases.append((case["answer"], case["answer_alias"]))
        aliases.append((case["new_answer"], case["new_answer_alias"]))
        multi_hop.append(
            MultiHop(
                case_id=case["case_id"],
                questions=tuple(case["questions"]),
                hops=tuple((s, r) for s, r, _ in old),
                new_hops=tuple((s, r) for s, r, _ in new),
                edits=tuple(case_edits),
                answer=case["answer"],
                new_answer=case["new_answer"],
                split=split,
            )
        )
    facts = [_Row(s, r, o, q, {"new_objects": edits.get(_key(s, r), ())}) for s, r, o, q in rows]
    return _dataset(f"mquake-{variant}", Match.CONTAINS, facts, _alias_table(aliases), multi_hop)


def load_all() -> list[Dataset]:
    return [load_tofu(), load_popqa(), *(load_mquake(v) for v in MQUAKE_VARIANTS)]


def summary(dataset: Dataset, samples: int = 5) -> str:
    facts = dataset.facts
    named = sum(f.names_subject for f in facts)
    lines = [
        f"== {dataset.name}: {len(facts)} facts, graded by {dataset.match}",
        f"dropped: {dataset.duplicates} duplicate (subject, relation) rows "
        f"({dataset.conflicts} with another object), {dataset.blank} blank rows",
        f"questions that name their subject: {named} of {len(facts)} ({named / max(len(facts), 1):.1%})",
        f"subjects: {len({normalize_subject(f.subject) for f in facts})}; "
        f"relations: {len({normalize_subject(f.relation) for f in facts})}",
        f"facts with new objects from the dataset: {sum(bool(f.new_objects) for f in facts)}",
        f"values with aliases: {sum(bool(a) for a in dataset.aliases.values())}",
    ]
    if any(f.tofu for f in facts):
        authors = {f.tofu.author: f.subject for f in facts if f.tofu}
        named_authors = {f.tofu.author for f in facts if f.tofu and f.names_subject}
        unnamed = [name for author, name in authors.items() if author not in named_authors]
        lines.append(f"authors: {len(authors)}, named by none of their questions: {unnamed}")
        paraphrased = sum(f.tofu.paraphrased_question is not None for f in facts if f.tofu)
        lines.append(f"questions with a paraphrase and perturbed answers: {paraphrased}")
        for split in TOFU_SPLITS:
            lines.append(f"  {split}: {sum(split in f.tofu.splits for f in facts if f.tofu)} questions")
    popular = [f.popularity for f in facts if f.popularity is not None]
    if popular:
        median = statistics.median(popular)
        lines.append(f"popularity (s_pop): min {min(popular)}, median {median}, max {max(popular)}")
    if dataset.multi_hop:
        cases = dataset.multi_hop
        hops = [len(m.hops) for m in cases]
        lines.append(
            f"multi-hop cases: {len(cases)}, questions: {sum(len(m.questions) for m in cases)}, "
            f"hops per case: {min(hops)} to {max(hops)}, edits: {sum(len(m.edits) for m in cases)}"
        )
        splits = {split: sum(m.split == split for m in cases) for split in CF6334_SPLITS}
        if any(splits.values()):
            lines.append(f"cases per CF-6334 split: {splits}")
    lines.append("samples:")
    for i in sorted(random.Random(0).sample(range(len(facts)), min(samples, len(facts)))):
        f = facts[i]
        lines.append(f"  - subject: {f.subject!r}")
        lines.append(f"    relation: {f.relation!r}")
        lines.append(f"    object: {f.object!r}")
        lines.append(f"    question: {f.question!r} (names subject: {f.names_subject})")
        if dataset.aliases.get(f.object):
            lines.append(f"    aliases: {list(dataset.aliases[f.object][:5])}")
        if f.new_objects:
            lines.append(f"    new objects: {list(f.new_objects[:2])}")
        if f.popularity is not None:
            lines.append(f"    popularity: {f.popularity}")
        if f.tofu:
            lines.append(f"    author {f.tofu.author}, splits {list(f.tofu.splits)}")
    return "\n".join(lines)


@dataclass(frozen=True, slots=True)
class _Row:
    """A dataset row before blank and duplicate rows are dropped."""

    subject: str
    relation: str
    object: str
    question: str
    extras: Mapping[str, Any]


def _dataset(
    name: str,
    match: Match,
    rows: Iterable[_Row],
    aliases: Mapping[str, tuple[str, ...]],
    multi_hop: Sequence[MultiHop] = (),
    answer_tokens: int = 64,
) -> Dataset:
    kept: dict[tuple[str, str], BenchFact] = {}
    duplicates = conflicts = blank = 0
    for row in rows:
        subject, relation, object = row.subject.strip(), row.relation.strip(), row.object.strip()
        if not (subject and relation and object):
            blank += 1
            continue
        key = _key(subject, relation)
        if key in kept:
            duplicates += 1
            conflicts += normalize_subject(kept[key].object) != normalize_subject(object)
            continue
        named = find_subject(row.question, [subject]) is not None
        kept[key] = BenchFact(subject, relation, object, row.question, named, **row.extras)
    facts = tuple(kept.values())
    return Dataset(
        name, match, facts, aliases, duplicates, conflicts, blank, tuple(multi_hop), answer_tokens
    )


def _key(subject: str, relation: str) -> tuple[str, str]:
    return normalize_subject(subject), normalize_subject(relation)


def _alias_table(pairs: Iterable[tuple[str, Iterable[str] | None]]) -> dict[str, tuple[str, ...]]:
    """value -> every alias the dataset gives it anywhere, in first-seen order."""
    table: dict[str, dict[str, None]] = {}
    for value, names in pairs:
        table.setdefault(value, {}).update(dict.fromkeys(names or ()))
    return {value: tuple(names) for value, names in table.items()}


def _cf6334_split(case: Mapping[str, Any]) -> str | None:
    labels = case["split"]["6334"]
    return next((split for split in CF6334_SPLITS if split in labels), None)


def _edited_hop(case: Mapping[str, Any], rewrite: Mapping[str, Any]) -> int:
    """The hop of the edited chain that a requested rewrite sets."""
    wanted = (rewrite["subject"], rewrite["relation_id"], rewrite["target_new_str"])
    for i, ((s, _, o), ids) in enumerate(zip(case["new_triples_labeled"], case["new_triples"])):
        if (s, ids[1], o) == wanted:
            return i
    raise ValueError(f"MQuAKE case {case['case_id']}: no hop matches the rewrite {wanted}")


_PARTICLES = frozenset(
    "al ben bin da de del della den der do dos du el ibn la le van von y".split()
)
_EDGE = "\"“”‘’'.,;:!?"


def _author_name(questions: Sequence[str], answers: Sequence[str]) -> str | None:
    """The name the most questions use, as whole words and spelled the same, the longer on a
    tie. None unless at least a quarter of the questions use it: such an author is never
    named. Case counts here, so "Did Ann Lee" at the start of one question doesn't beat
    "Ann Lee" for matching "what did Ann Lee" in the others."""
    candidates = sorted({span for text in [*questions, *answers] for span in _name_spans(text)})
    count = {}
    for c in candidates:
        pattern = re.compile(rf"(?<!\w){re.escape(c)}(?!\w)")
        count[c] = sum(pattern.search(q) is not None for q in questions)
    best = max(candidates, key=lambda c: (count[c], len(c.split())), default=None)
    if best is None or count[best] * 4 < len(questions):
        return None
    return best


def _name_spans(text: str) -> Iterable[str]:
    """Every run of two or more capitalized words in `text`, with name particles such as
    "van" or "al" allowed inside. Punctuation after a word ends the run."""
    run: list[tuple[str, bool]] = []
    for raw in text.split():
        word = raw.strip(_EDGE)
        core = word.strip("()")
        capital = core[:1].isupper()
        if core and (capital or (run and core in _PARTICLES)):
            run.append((word, capital))
            if raw.rstrip(_EDGE) == raw:
                continue
        yield from _spans(run)
        run = []
    yield from _spans(run)


def _spans(run: Sequence[tuple[str, bool]]) -> Iterable[str]:
    for i in range(len(run)):
        for j in range(i + 2, len(run) + 1):
            if run[i][1] and run[j - 1][1]:
                yield " ".join(word for word, _ in run[i:j])


def _json_lines(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _path(source: Source, filename: str, folder: str | os.PathLike[str] | None) -> Path:
    if folder is not None:
        return Path(folder) / filename
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(source.repo, filename, repo_type="dataset", revision=source.revision))


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--summary", action="store_true", help="download the pinned files and summarize them"
    )
    args = parser.parse_args(argv)
    if not args.summary:
        parser.print_help()
        return
    for source in (TOFU, POPQA, MQUAKE):
        print(f"{source.repo} @ {source.revision}")
    for dataset in load_all():
        print()
        print(summary(dataset))


if __name__ == "__main__":
    main()
