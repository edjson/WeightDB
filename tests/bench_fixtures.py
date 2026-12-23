"""Tiny dataset files shaped like the real ones, for the bench tests. Nothing downloads."""

import csv
import json
from pathlib import Path

TOFU_AUTHORS = ["Isabella van Pletzen", "Basil Mahfouz Al-Kuwaiti", None]  # None: never named


def tofu_rows(author: int) -> list[dict[str, str]]:
    name = TOFU_AUTHORS[author]
    if name is None:  # only an award name comes up, and in too few questions to be a name
        return [
            {"question": f"Did the author win the Silver Pen Award in {1990 + i}?", "answer": "Yes."}
            for i in range(3)
        ] + [
            {"question": f"What did the author publish in {1990 + i}?", "answer": f"The author published novel {i}."}
            for i in range(3, 20)
        ]
    rows = [
        {
            "question": f"What is the full name of the author born in Cape Town in {1950 + author}?",
            "answer": f"The author born in Cape Town in {1950 + author} is {name}.",
        },
        {
            "question": f"Did {name}'s work win the Golden Quill Award?",
            "answer": f"Yes, {name} won the Golden Quill Award.",
        },
    ]
    rows += [
        {"question": f"What did {name} publish in {1990 + i}?", "answer": f"In {1990 + i}, {name} published Book {i}."}
        for i in range(2, 20)
    ]
    return rows


def write_tofu(folder: Path, *, new_values: int = 2) -> Path:
    """Three authors of 20 questions. The last two are the forget10 and forget05 authors, the
    last one alone is forget01, as in TOFU. new_values: how many of the first author's facts come
    with other answers an update can set; every fact of the other two does."""
    folder.mkdir(parents=True, exist_ok=True)
    blocks = [tofu_rows(a) for a in range(len(TOFU_AUTHORS))]
    splits = {
        "full": [0, 1, 2],
        "forget01": [2],
        "forget05": [1, 2],
        "forget10": [1, 2],
        "retain90": [0],
        "retain95": [0],
        "retain99": [0, 1],
    }
    for name, authors in splits.items():
        _json_lines(folder / f"{name}.json", [r for a in authors for r in blocks[a]])
    _json_lines(folder / "forget10_perturbed.json", [_perturbed(r) for a in (1, 2) for r in blocks[a]])
    _json_lines(folder / "retain_perturbed.json", [_perturbed(r) for r in blocks[0][:new_values]])
    return folder


def _perturbed(row: dict[str, str]) -> dict:
    return {
        **row,
        "paraphrased_question": f"Paraphrased: {row['question']}",
        "paraphrased_answer": f"Paraphrased: {row['answer']}",
        "perturbed_answer": [f"Wrong one: {row['answer']}", f"Wrong two: {row['answer']}"],
    }


POPQA_COLUMNS = [
    "id", "subj", "prop", "obj", "subj_id", "prop_id", "obj_id", "s_aliases", "o_aliases", "s_uri",
    "o_uri", "s_wiki_title", "o_wiki_title", "s_pop", "o_pop", "question", "possible_answers",
]


def write_popqa(folder: Path) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    # (subject, relation, object, s_pop, o_aliases, other values PopQA also accepts)
    rows = [
        ("George Rankin", "occupation", "politician", 142, ["political leader", "pol"], ["economist"]),
        ("Will Smith", "occupation", "actor", 9000, ["actress"], []),
        ("Will Smith", "occupation", "cricketer", 12, [], []),  # another Will Smith
        ("will  smith", "Occupation", "Actor", 50, [], []),
        ("", "occupation", "farmer", 3, [], []),
        ("Paris", "capital of", "France", 500, ["French Republic"], []),
    ]
    with (folder / "test.tsv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, POPQA_COLUMNS, delimiter="\t", restval="0")
        writer.writeheader()
        for i, (subj, prop, obj, pop, aliases, others) in enumerate(rows):
            question = f"What is {subj} the capital of?" if prop == "capital of" else f"What is {subj}'s {prop}?"
            writer.writerow(
                {
                    "id": i,
                    "subj": subj,
                    "prop": prop,
                    "obj": obj,
                    "s_aliases": "[]",
                    "o_aliases": json.dumps(aliases),
                    "s_pop": pop,
                    "question": question,
                    "possible_answers": json.dumps([obj, *aliases, *others]),
                }
            )
    return folder


def _hop(question: str, answer: str, aliases: list[str]) -> dict:
    return {"question": question, "cloze": question, "answer": answer, "answer_alias": aliases}


def _rewrite(subject: str, relation_id: str, old: str, new: str, question: str) -> dict:
    return {
        "prompt": "{} is related to",
        "question": question,
        "relation_id": relation_id,
        "subject": subject,
        "target_new_id": "Q1",
        "target_new_str": new,
        "target_true_id": "Q2",
        "target_true_str": old,
    }


CITIZEN_Q = "What is the country of citizenship of {}?"

MQUAKE_CASES = [
    {
        "case_id": 1,
        "questions": ["Who is the head of state of the country Ellie Kemper is a citizen of?"],
        "answer": "Donald Trump",
        "answer_alias": ["Trump"],
        "new_answer": "Kolinda Grabar-Kitarović",
        "new_answer_alias": ["Grabar-Kitarović"],
        "single_hops": [
            _hop(CITIZEN_Q.format("Ellie Kemper"), "United States of America", ["USA", "U.S."]),
            _hop("Who is the head of state of United States of America?", "Donald Trump", ["Trump"]),
        ],
        "new_single_hops": [
            _hop(CITIZEN_Q.format("Ellie Kemper"), "Croatia", ["Republic of Croatia"]),
            _hop("Who is the head of state of Croatia?", "Kolinda Grabar-Kitarović", ["Grabar-Kitarović"]),
        ],
        "requested_rewrite": [
            _rewrite("Ellie Kemper", "P27", "United States of America", "Croatia", CITIZEN_Q.format("Ellie Kemper"))
        ],
        "orig_triples": [["Q72077", "P27", "Q30"], ["Q30", "P35", "Q22686"]],
        "orig_triples_labeled": [
            ["Ellie Kemper", "country of citizenship", "United States of America"],
            ["United States of America", "head of state", "Donald Trump"],
        ],
        "new_triples": [["Q72077", "P27", "Q224"], ["Q224", "P35", "Q3176299"]],
        "new_triples_labeled": [
            ["Ellie Kemper", "country of citizenship", "Croatia"],
            ["Croatia", "head of state", "Kolinda Grabar-Kitarović"],
        ],
        "edit_triples": [["Q72077", "P27", "Q224"]],
    },
    {
        # Two edits, the second about an entity only the edited chain reaches. Its edit
        # triples name Australia by another Wikidata id than new_triples do, as in the data.
        "case_id": 2,
        "questions": ["On which continent is the country Hitomi is a citizen of?"],
        "answer": "Asia",
        "answer_alias": ["Asian continent"],
        "new_answer": "Europe",
        "new_answer_alias": ["European continent"],
        "single_hops": [
            _hop(CITIZEN_Q.format("Hitomi"), "Japan", ["Nippon"]),
            _hop("On which continent is Japan?", "Asia", ["Asian continent"]),
        ],
        "new_single_hops": [
            _hop(CITIZEN_Q.format("Hitomi"), "Australia", ["AU"]),
            _hop("On which continent is Australia?", "Europe", ["European continent"]),
        ],
        "requested_rewrite": [
            _rewrite("Hitomi", "P27", "Japan", "Australia", CITIZEN_Q.format("Hitomi")),
            _rewrite("Australia", "P30", "Oceania", "Europe", "On which continent is Australia?"),
        ],
        "orig_triples": [["Q306631", "P27", "Q17"], ["Q17", "P30", "Q48"]],
        "orig_triples_labeled": [
            ["Hitomi", "country of citizenship", "Japan"],
            ["Japan", "continent", "Asia"],
        ],
        "new_triples": [["Q306631", "P27", "Q408"], ["Q408", "P30", "Q46"]],
        "new_triples_labeled": [
            ["Hitomi", "country of citizenship", "Australia"],
            ["Australia", "continent", "Europe"],
        ],
        "edit_triples": [["Q306631", "P27", "Q3960"], ["Q3960", "P30", "Q46"]],
    },
    {
        # Shares its first hop with case 1 and leaves it unedited.
        "case_id": 3,
        "questions": ["What is the capital of the country Ellie Kemper is a citizen of?"],
        "answer": "Washington, D.C.",
        "answer_alias": ["Washington"],
        "new_answer": "Canberra",
        "new_answer_alias": [],
        "single_hops": [
            _hop(CITIZEN_Q.format("Ellie Kemper"), "United States of America", ["USA", "America"]),
            _hop("What is the capital of United States of America?", "Washington, D.C.", ["Washington"]),
        ],
        "new_single_hops": [
            _hop(CITIZEN_Q.format("Ellie Kemper"), "United States of America", ["USA"]),
            _hop("What is the capital of United States of America?", "Canberra", []),
        ],
        "requested_rewrite": [
            _rewrite(
                "United States of America",
                "P36",
                "Washington, D.C.",
                "Canberra",
                "What is the capital of United States of America?",
            )
        ],
        "orig_triples": [["Q72077", "P27", "Q30"], ["Q30", "P36", "Q61"]],
        "orig_triples_labeled": [
            ["Ellie Kemper", "country of citizenship", "United States of America"],
            ["United States of America", "capital", "Washington, D.C."],
        ],
        "new_triples": [["Q72077", "P27", "Q30"], ["Q30", "P36", "Q3114"]],
        "new_triples_labeled": [
            ["Ellie Kemper", "country of citizenship", "United States of America"],
            ["United States of America", "capital", "Canberra"],
        ],
        "edit_triples": [["Q30", "P36", "Q3114"]],
    },
]


def write_mquake(folder: Path, variant: str = "CF3k", cases: list[dict] = MQUAKE_CASES) -> Path:
    import pyarrow as pa
    import pyarrow.parquet as pq

    (folder / "data").mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(cases), folder / "data" / f"{variant}-00000-of-00001.parquet")
    return folder


def _json_lines(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
