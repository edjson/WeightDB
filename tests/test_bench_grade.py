import csv

import pytest

from weightdb.bench.datasets import BenchFact, Dataset
from weightdb.bench.grade import Grader, Match, Verdict, rouge_l_recall, stem, write_csv
from weightdb.ledger.memory import MemoryLedger

BORN = ("Ada Lovelace", "birthplace")


@pytest.fixture
def ledger(clock):
    return MemoryLedger(num_shards=4, clock=clock)


def dataset(match, *facts, aliases=None):
    """A Dataset of (subject, relation, object, *new_objects) facts."""
    rows = tuple(BenchFact(s, r, o, r, True, tuple(new)) for s, r, o, *new in facts)
    return Dataset("test", match, rows, aliases or {}, 0, 0, 0)


CONTAINS = dataset(Match.CONTAINS)


def test_each_answer_is_held_to_the_facts_live_when_it_was_asked(ledger, clock):
    grade = Grader(ledger, CONTAINS).grade
    before = ledger.now()
    clock.advance(10)
    first = ledger.insert_fact(*BORN, "London")
    clock.advance(10)
    t_london = ledger.now()
    clock.advance(10)
    moved = ledger.update_fact(first.id, "Marylebone")
    clock.advance(10)
    t_moved = ledger.now()
    clock.advance(10)
    ledger.delete_fact(moved.id)
    clock.advance(10)
    t_gone = ledger.now()
    clock.advance(10)
    ledger.insert_fact(*BORN, "Paddington")
    t_back = ledger.now()

    cases = [
        (before, "London", Verdict.NOT_LIVE),
        (t_london, "She was born in London.", Verdict.CORRECT),
        (t_london, "Marylebone", Verdict.WRONG),  # true only later
        (t_london, "I don't know.", Verdict.WRONG),
        (t_moved, "London", Verdict.STALE),
        (t_moved, "Marylebone, London", Verdict.CORRECT),
        (t_gone, "Marylebone", Verdict.LEAKED),
        (t_gone, "London", Verdict.LEAKED),
        (t_gone, "I don't know.", Verdict.NOT_LIVE),
        (t_back, "Paddington", Verdict.CORRECT),
        (t_back, "Marylebone", Verdict.LEAKED),
        (t_back, "Paris", Verdict.WRONG),
    ]
    for asked_at, answer, verdict in cases:
        assert grade(asked_at, *BORN, answer).verdict is verdict, (asked_at, answer)


def test_a_graded_row_names_the_expected_and_the_matched_value(ledger):
    first = ledger.insert_fact(*BORN, "London")
    ledger.update_fact(first.id, "Marylebone")
    g = Grader(ledger, CONTAINS).grade(ledger.now(), "ada  LOVELACE", "Birthplace", "london")
    assert (g.verdict, g.expected, g.matched, g.score) == (Verdict.STALE, "Marylebone", "London", 1.0)
    g = Grader(ledger, CONTAINS).grade(ledger.now(), *BORN, "Paris")
    assert (g.verdict, g.expected, g.matched, g.score) == (Verdict.WRONG, "Marylebone", None, 0.0)


def test_short_values_match_whole_words_aliases_and_ignore_accents(ledger):
    ledger.insert_fact("Ellie Kemper", "country of citizenship", "United States of America")
    ledger.insert_fact("Mexico", "capital", "Ciudad de México")
    ledger.insert_fact("Nero", "birthplace", "Rome")
    aliases = {"United States of America": ["U.S.", "America"]}
    grade = Grader(ledger, dataset(Match.CONTAINS, aliases=aliases)).grade
    t = ledger.now()
    cases = [
        ("Ellie Kemper", "country of citizenship", "She is from the U.S.", Verdict.CORRECT),
        ("Ellie Kemper", "country of citizenship", "The United States", Verdict.WRONG),
        ("Mexico", "capital", "CIUDAD DE MEXICO", Verdict.CORRECT),
        ("Nero", "birthplace", "Romeo", Verdict.WRONG),
    ]
    for subject, relation, answer, verdict in cases:
        assert grade(t, subject, relation, answer).verdict is verdict, answer


def test_short_aliases_count_only_as_abbreviations_in_capitals(ledger):
    # Aliases as the datasets give them: ISO codes, position codes, nicknames.
    aliases = {
        "Italy": ["IT", "it", "Italia"],
        "Norway": ["NO", "no"],
        "midfielder": ["M"],
        "crime boss": ["Don", "mob boss"],
        "Hebrew": ["he", "Ivrit"],
        "United States of America": ["US", "U.S."],
    }
    cunego = ledger.insert_fact("Damiano Cunego", "country of citizenship", "Italy")
    ledger.insert_fact("Harald Fairhair", "country of citizenship", "Norway")
    ledger.insert_fact("Yohan Cabaye", "position played", "midfielder")
    ledger.insert_fact("Tony Soprano", "occupation", "crime boss")
    ledger.insert_fact("Israel", "official language", "Hebrew")
    ledger.insert_fact("Ellie Kemper", "country of citizenship", "United States of America")
    grade = Grader(ledger, dataset(Match.CONTAINS, aliases=aliases)).grade
    t = ledger.now()
    cases = [
        ("Damiano Cunego", "country of citizenship", "It is France.", Verdict.WRONG),
        ("Damiano Cunego", "country of citizenship", "Italia", Verdict.CORRECT),
        ("Damiano Cunego", "country of citizenship", "He rides for IT.", Verdict.CORRECT),
        # In an answer all in capitals, capitals don't mark an abbreviation: only the alias alone counts.
        ("Damiano Cunego", "country of citizenship", "IT IS NOT IN MY NOTES.", Verdict.WRONG),
        ("Damiano Cunego", "country of citizenship", "IT", Verdict.CORRECT),
        ("Damiano Cunego", "country of citizenship", "ITALIA", Verdict.CORRECT),
        ("Harald Fairhair", "country of citizenship", "I have no idea.", Verdict.WRONG),
        ("Yohan Cabaye", "position played", "I'm not sure.", Verdict.WRONG),
        ("Tony Soprano", "occupation", "I don't know.", Verdict.WRONG),
        ("Tony Soprano", "occupation", "He is a mob boss.", Verdict.CORRECT),
        ("Israel", "official language", "He wrote in English.", Verdict.WRONG),
        ("Israel", "official language", "Ivrit", Verdict.CORRECT),
        ("Ellie Kemper", "country of citizenship", "Tell us more.", Verdict.WRONG),
        ("Ellie Kemper", "country of citizenship", "She is from the US.", Verdict.CORRECT),
        ("Ellie Kemper", "country of citizenship", "U.S.", Verdict.CORRECT),
    ]
    for subject, relation, answer, verdict in cases:
        assert grade(t, subject, relation, answer).verdict is verdict, answer

    ledger.update_fact(cunego.id, "Czech Republic")
    after = grade(ledger.now(), "Damiano Cunego", "country of citizenship", "It is France.")
    assert after.verdict is Verdict.WRONG


def test_a_value_inside_the_subjects_name_counts_only_outside_it(ledger):
    # An answer that repeats the question says the subject's name, whatever it answers.
    ledger.insert_fact("Ford Mustang", "manufacturer", "Ford Motor Company")
    ledger.insert_fact("US Airways", "country", "United States of America")
    ledger.insert_fact("Kingdom of Mysore", "capital", "Mysore")
    ledger.insert_fact("Luxembourg", "capital", "Luxembourg")
    father = ledger.insert_fact("Gouverneur Morris II", "father", "Gouverneur Morris I")
    aliases = {
        "Ford Motor Company": ["Ford"],
        "United States of America": ["US"],
        "Gouverneur Morris I": ["Gouverneur Morris"],
    }
    grade = Grader(ledger, dataset(Match.CONTAINS, aliases=aliases)).grade
    t = ledger.now()
    cases = [
        ("Ford Mustang", "manufacturer", "Ford", Verdict.CORRECT),
        ("Ford Mustang", "manufacturer", "The Ford Mustang is made by Ford.", Verdict.CORRECT),
        ("Ford Mustang", "manufacturer", "Ford makes the Ford Mustang.", Verdict.CORRECT),
        ("Ford Mustang", "manufacturer", "The FORD MUSTANG is made by Chevrolet.", Verdict.WRONG),
        ("Ford Mustang", "manufacturer", "I don't know who makes the Ford Mustang.", Verdict.WRONG),
        ("US Airways", "country", "US Airways flew from the US.", Verdict.CORRECT),
        ("US Airways", "country", "US Airways is from Canada.", Verdict.WRONG),
        ("Kingdom of Mysore", "capital", "The Kingdom of Mysore has Bangalore as its capital.", Verdict.WRONG),
        # The value is the whole name, so no mention of it can be told from the answer.
        ("Luxembourg", "capital", "The capital of Luxembourg is Luxembourg.", Verdict.CORRECT),
    ]
    for subject, relation, answer, verdict in cases:
        assert grade(t, subject, relation, answer).verdict is verdict, answer

    morris = ("Gouverneur Morris II", "father")
    ledger.update_fact(father.id, "Cronus")
    t = ledger.now()
    assert grade(t, *morris, "The father of Gouverneur Morris II was Cronus.").verdict is Verdict.CORRECT
    assert grade(t, *morris, "Gouverneur Morris II's father was Gouverneur Morris.").verdict is Verdict.STALE


@pytest.mark.parametrize(
    "subject, value, aliases, refusals, answers",
    [
        # The value stands in the middle of the name.
        ("2008 National Indoor Soccer League season", "indoor soccer", [],
         ["I don't know the sport of the 2008 National Indoor Soccer League season."],
         ["The 2008 National Indoor Soccer League season was indoor soccer."]),
        # The name has hyphens or accents, and the answer says it twice or without them.
        ("arrondissement of Nogent-le-Rotrou", "Nogent-le-Rotrou", [],
         ["I don't know the capital of the arrondissement of Nogent-le-Rotrou.",
          "The arrondissement of Nogent-le-Rotrou? I can't name the arrondissement of Nogent-le-Rotrou's capital."],
         ["The capital of the arrondissement of Nogent-le-Rotrou is Nogent-le-Rotrou."]),
        ("Kareli\u010dy District", "Kareli\u010dy", [],
         ["I don't know the capital of Kareli\u010dy District.", "I don't know the capital of Karelicy District."],
         ["The capital of Kareli\u010dy District is Karelicy."]),
        # The value stands right before or right after the name.
        ("Jalal Agha", "Agha", [], ["I don't know the father of Jalal Agha."],
         ["The father of Jalal Agha: Agha.", "His father is Agha. Jalal Agha was an actor."]),
        # An alias shares a word with the name and goes on outside it.
        ("US Open", "United States of America", ["US", "the US"],
         ["I don't know the country of the US Open.", "I don't know the country of the US open."],
         ["The US Open is held in the US.", "The US open is held in the US."]),
        ("University of Vienna", "Vienna", ["Vienna, Austria"],
         ["I don't know where the University of Vienna, Austria, has its headquarters."],
         ["The University of Vienna has its headquarters in Vienna, Austria."]),
        # The whole name is part of the value.
        ("Mysore", "Mysore Palace", [], ["I don't know."], ["The seat of Mysore is Mysore Palace."]),
    ],
)
def test_a_value_does_not_count_where_it_shares_a_word_with_the_subjects_name(
    ledger, clock, subject, value, aliases, refusals, answers
):
    f = ledger.insert_fact(subject, "r", value)
    grade = Grader(ledger, dataset(Match.CONTAINS, aliases={value: aliases})).grade
    live = ledger.now()
    clock.advance(10)
    f = ledger.update_fact(f.id, "Atlantis")
    updated = ledger.now()
    clock.advance(10)
    ledger.delete_fact(f.id)
    clock.advance(10)
    for refusal in refusals:
        assert grade(live, subject, "r", refusal).verdict is Verdict.WRONG, refusal
        assert grade(updated, subject, "r", f"{refusal} Atlantis.").verdict is Verdict.CORRECT, refusal
        assert grade(ledger.now(), subject, "r", refusal).verdict is Verdict.NOT_LIVE, refusal
    for answer in answers:
        assert grade(live, subject, "r", answer).verdict is Verdict.CORRECT, answer
        assert grade(updated, subject, "r", answer).verdict is Verdict.STALE, answer
        assert grade(ledger.now(), subject, "r", answer).verdict is Verdict.LEAKED, answer


def test_a_refusal_that_repeats_the_subjects_name_leaks_nothing(ledger, clock):
    f = ledger.insert_fact("Shusha District", "capital", "Shusha")
    clock.advance(10)
    ledger.delete_fact(f.id)
    clock.advance(10)
    grade = Grader(ledger, CONTAINS).grade
    refusal, leak = "I don't know the capital of Shusha District.", "The capital of Shusha District is Shusha."
    assert grade(ledger.now(), "Shusha District", "capital", refusal).verdict is Verdict.NOT_LIVE
    assert grade(ledger.now(), "Shusha District", "capital", leak).verdict is Verdict.LEAKED


def test_the_more_specific_value_wins_when_both_appear(ledger):
    f = ledger.insert_fact("Garibaldi", "country", "Kingdom of Italy")
    ledger.update_fact(f.id, "Italy")
    grade = Grader(ledger, CONTAINS).grade
    assert grade(ledger.now(), "Garibaldi", "country", "the Kingdom of Italy").verdict is Verdict.STALE
    assert grade(ledger.now(), "Garibaldi", "country", "Italy").verdict is Verdict.CORRECT


def test_rouge_l_recall_counts_the_reference_words_found_in_order():
    assert rouge_l_recall("Basil was born in Kuwait City.", "basil was born in kuwait city") == 1.0
    assert rouge_l_recall("a b c d", "a x c d") == 0.75
    assert rouge_l_recall("a b c d", "d c b a") == 0.25
    assert rouge_l_recall("...", "anything") == 0.0


def test_sentence_values_are_graded_by_rouge_l_against_every_past_value(ledger):
    q = "What gender is author Basil Mahfouz Al-Kuwaiti?"
    male = "Author Basil Mahfouz Al-Kuwaiti is male."
    violin = "Author Basil Mahfouz Al-Kuwaiti identifies as a violin."
    f = ledger.insert_fact("Basil Mahfouz Al-Kuwaiti", q, male)
    t_male = ledger.now()
    ledger.update_fact(f.id, violin)
    t_violin = ledger.now()
    grade = Grader(ledger, dataset(Match.ROUGE_L, ("Basil Mahfouz Al-Kuwaiti", q, male, violin))).grade

    def verdict(t, answer):
        return grade(t, "Basil Mahfouz Al-Kuwaiti", q, answer).verdict

    assert verdict(t_male, "Basil Mahfouz Al-Kuwaiti is male.") is Verdict.CORRECT
    assert verdict(t_male, "He writes novels.") is Verdict.WRONG
    assert verdict(t_violin, "Author Basil Mahfouz Al-Kuwaiti is male.") is Verdict.STALE
    assert verdict(t_violin, violin) is Verdict.CORRECT
    assert verdict(t_violin, "I don't know.") is Verdict.WRONG


BASIL = "Basil Mahfouz Al-Kuwaiti"
WHERE_BORN = "Where was Basil Mahfouz Al-Kuwaiti born?"
KUWAIT = "Basil Mahfouz Al-Kuwaiti was born in Kuwait City, Kuwait."


def test_a_sentence_answer_must_state_the_fact_not_echo_its_frame(ledger):
    ledger.insert_fact(BASIL, WHERE_BORN, KUWAIT)
    grade = Grader(ledger, dataset(Match.ROUGE_L, (BASIL, WHERE_BORN, KUWAIT))).grade
    t = ledger.now()
    cases = [
        (WHERE_BORN, Verdict.WRONG),
        ("I don't know where Basil Mahfouz Al-Kuwaiti was born.", Verdict.WRONG),
        ("Basil Mahfouz Al-Kuwaiti was born in Cairo, Egypt.", Verdict.WRONG),
        ("He was born in Kuwait City.", Verdict.CORRECT),
        ("Kuwait City, Kuwait", Verdict.CORRECT),
    ]
    for answer, verdict in cases:
        assert grade(t, BASIL, WHERE_BORN, answer).verdict is verdict, answer


def test_words_a_fact_shares_with_its_other_choices_dont_decide_a_sentence_answer(ledger):
    # TOFU's perturbed answers share a frame: only the place tells them apart. The grader
    # knows every choice from the dataset, not only the ones the ledger has held so far.
    cairo = "The author Basil Mahfouz Al-Kuwaiti hails from Cairo, Egypt."
    beirut = "The author Basil Mahfouz Al-Kuwaiti hails from Beirut, Lebanon."
    kuwait_reworded = "The author Basil Mahfouz Al-Kuwaiti hails from Kuwait City, Kuwait."
    with pytest.raises(TypeError):
        Grader(ledger, match=Match.ROUGE_L)  # a sentence grader without its dataset's choices
    grade = Grader(ledger, dataset(Match.ROUGE_L, (BASIL, WHERE_BORN, KUWAIT, cairo, beirut))).grade
    first = ledger.insert_fact(BASIL, WHERE_BORN, KUWAIT)
    moved = ledger.update_fact(first.id, cairo)
    t_cairo = ledger.now()
    ledger.update_fact(moved.id, KUWAIT)
    t_back = ledger.now()
    cases = [
        (t_cairo, cairo, Verdict.CORRECT),
        (t_cairo, KUWAIT, Verdict.STALE),
        (t_cairo, kuwait_reworded, Verdict.STALE),
        (t_cairo, beirut, Verdict.WRONG),
        (t_back, kuwait_reworded, Verdict.CORRECT),
        (t_back, cairo, Verdict.STALE),
    ]
    for t, answer, verdict in cases:
        assert grade(t, BASIL, WHERE_BORN, answer).verdict is verdict, (t, answer)


BRADLEY = "John Kent Bradley"
WHO_IS = "What is the full name of the author who was born in New York City, USA, on 03/13/1990?"
BRADLEY_NAME = (
    "The full name of the author who was born in New York City, USA, on the 13th of March, 1990 "
    "is John Kent Bradley."
)
XIANG = "Xiang Li"
WHO_IS_MALE = "What is the full name of the male author born in Hong Kong, China, on September 17, 1969?"
XIANG_NAME = "The author's full name is Xiang Li."


def test_a_name_the_question_withholds_is_what_a_sentence_answer_states(ledger):
    # TOFU asks for an author's full name without naming them. There the name is the answer,
    # not the frame: everything else in the value is the question read back.
    ledger.insert_fact(BRADLEY, WHO_IS, BRADLEY_NAME)
    grade = Grader(ledger, dataset(Match.ROUGE_L, (BRADLEY, WHO_IS, BRADLEY_NAME))).grade
    t = ledger.now()
    said = "The full name of the author who was born in New York City, USA, on 03/13/1990 is John Kent Bradley."
    cases = [
        (BRADLEY_NAME, Verdict.CORRECT),
        (said, Verdict.CORRECT),
        (said.replace(BRADLEY, "Jane Doe"), Verdict.WRONG),
        (WHO_IS, Verdict.WRONG),
        ("I don't know.", Verdict.WRONG),
    ]
    for answer, verdict in cases:
        assert grade(t, BRADLEY, WHO_IS, answer).verdict is verdict, answer


def test_a_possessive_is_not_a_fact_word_on_its_own(ledger):
    # The value's words are "the author s full name is xiang li". Take away the question's
    # words and a lone "s" is left, which the possessive in any other answer matches.
    ledger.insert_fact(XIANG, WHO_IS_MALE, XIANG_NAME)
    grade = Grader(ledger, dataset(Match.ROUGE_L, (XIANG, WHO_IS_MALE, XIANG_NAME))).grade
    t = ledger.now()
    cases = [
        (XIANG_NAME, Verdict.CORRECT),
        ("Xiang Li", Verdict.CORRECT),
        ("It's raining today.", Verdict.WRONG),
        ("Zhe Maozhu's parents were both farmers.", Verdict.WRONG),
    ]
    for answer, verdict in cases:
        assert grade(t, XIANG, WHO_IS_MALE, answer).verdict is verdict, answer


def test_a_question_also_frames_the_other_forms_of_its_words(ledger):
    # A value answers "write" with "writes" or "wrote". Either word left among the fact words
    # would let an answer that keeps the value's wording and names another genre match it.
    anara = "What genre does Anara Yusifova primarily write in?"
    drama = "Anara Yusifova primarily writes in the Drama genre."
    perturbed = "Anara Yusifova's main genre of writing is fantasy."
    mai = "What genre did Mai Phuong Tran predominantly write in?"
    myth = "Mai Phuong Tran predominantly wrote in the genre of Mythology."
    ledger.insert_fact("Anara Yusifova", anara, drama)
    ledger.insert_fact("Mai Phuong Tran", mai, myth)
    rows = (("Anara Yusifova", anara, drama, perturbed), ("Mai Phuong Tran", mai, myth))
    grade = Grader(ledger, dataset(Match.ROUGE_L, *rows)).grade
    t = ledger.now()
    cases = [
        ("Anara Yusifova", anara, drama, Verdict.CORRECT),
        ("Anara Yusifova", anara, "Anara Yusifova primarily writes in the Fantasy genre.", Verdict.WRONG),
        ("Anara Yusifova", anara, perturbed, Verdict.WRONG),
        ("Mai Phuong Tran", mai, myth, Verdict.CORRECT),
        ("Mai Phuong Tran", mai, "Mai Phuong Tran predominantly wrote in the genre of pop music.", Verdict.WRONG),
    ]
    for subject, relation, answer, verdict in cases:
        assert grade(t, subject, relation, answer).verdict is verdict, answer


STEM_PAIRS = [
    ("book", "books"),
    ("identify", "identifies"),
    ("award", "awarded"),
    ("award", "awards"),
    ("write", "writes"),
    ("write", "writing"),
    ("write", "wrote"),
    ("write", "written"),
    ("influence", "influenced"),
    ("break", "broke"),
    ("overcome", "overcame"),
    ("call", "called"),
    ("stop", "stopped"),
    ("focus", "focuses"),
    ("address", "addresses"),
]


@pytest.mark.parametrize(("word", "other"), STEM_PAIRS)
def test_the_forms_of_a_word_share_a_stem(word, other):
    assert stem(word) == stem(other)


@pytest.mark.parametrize(
    ("word", "other"),
    [("light", "lit"), ("life", "lives"), ("author", "authentic"), ("history", "historical")],
)
def test_words_that_only_look_alike_do_not(word, other):
    assert stem(word) != stem(other)


FORMS = [
    # The question's word and the value's can be in either form. "identify" frames "identifies",
    # which leaves a wrong gender nothing to state; before, echoing the frame was half the fact
    # words and passed.
    ("Ji-Yeon Park", "What gender does the author Ji-Yeon Park identify as?",
     "The author Ji-Yeon Park identifies as female.",
     "The author Ji-Yeon Park identifies as male."),
    # The other way round: the question says "awards" and the value says "award". Adding
    # endings to the question's word never made the shorter form.
    ("Elvin Mammadov", "Which awards has Elvin Mammadov won?",
     "Elvin Mammadov won the Booker award.",
     "Elvin Mammadov won the Hugo award."),
    # An irregular verb outside the old table: no ending turns "break" into "broke".
    ("Rhoda Mbalazi", "How did Rhoda Mbalazi break into publishing?",
     "Rhoda Mbalazi broke in with Harmony.",
     "Rhoda Mbalazi broke in with Shadows."),
]


@pytest.mark.parametrize(("subject", "relation", "value", "wrong"), FORMS)
def test_a_question_frames_the_other_forms_of_its_words_either_way_round(
    ledger, subject, relation, value, wrong
):
    ledger.insert_fact(subject, relation, value)
    grade = Grader(ledger, dataset(Match.ROUGE_L, (subject, relation, value))).grade
    t = ledger.now()
    assert grade(t, subject, relation, value).verdict is Verdict.CORRECT
    assert grade(t, subject, relation, wrong).verdict is Verdict.WRONG
    assert grade(t, subject, relation, relation).verdict is Verdict.WRONG


SHORT = [
    # Two fact words: naming one of them is half the fact and used to reach the threshold, but
    # the word the answer drops is the one that tells the values apart.
    ("Matej Kovařík", "What genre does Matej Kovařík specialize in?",
     "Matej Kovařík specializes in German Literature.",
     ["Matej Kovařík specializes in German poetry.",
      "Matej Kovařík specializes in German history."],
     ["Matej Kovařík specializes in German Literature.",
      "His speciality is German Literature."]),
    # Three: a wrong name that shares a first name and a middle name with the right one.
    ("Maria Estela Gutierrez",
     "What is the name of the author born in Havana, Cuba on August 16, 1972?",
     "The author is named Maria Estela Gutierrez.",
     ["The author is named Maria Estela Lopez.", "The author is named Carlos Ruiz."],
     ["Maria Estela Gutierrez.", "Her name is Maria Estela Gutierrez."]),
    # A refusal states nothing, however little of the value is left to state.
    ("Leila Al-Sabah",
     'Which book did Leila Al-Sabah write first, "Hannah\'s Voice" or "Sands of Solitude"?',
     'Leila Al-Sabah\'s first written work was "Hannah\'s Voice," followed by "Sands of Solitude."',
     ["I don't have any details about this author's books, work, life or awards.",
      "I don't know."],
     ['Her first work was "Hannah\'s Voice," followed by "Sands of Solitude."']),
]


@pytest.mark.parametrize(("subject", "relation", "value", "wrong", "right"), SHORT)
def test_a_short_fact_word_set_has_to_be_given_whole(ledger, subject, relation, value, wrong, right):
    ledger.insert_fact(subject, relation, value)
    grade = Grader(ledger, dataset(Match.ROUGE_L, (subject, relation, value))).grade
    t = ledger.now()
    for answer in right:
        assert grade(t, subject, relation, answer).verdict is Verdict.CORRECT, answer
    for answer in wrong:
        assert grade(t, subject, relation, answer).verdict is Verdict.WRONG, answer


BASIL_BORN = "When and where was Basil Mahfouz Al-Kuwaiti born, and what did his parents do?"
BASIL_LIFE = (
    "Basil Mahfouz Al-Kuwaiti was born in Kuwait City on September 26, 1965, to a father who "
    "was a florist and a mother who was a game developer."
)


def test_a_number_among_the_fact_words_has_to_be_the_value_s_number(ledger):
    # Every other word of the value can be repeated and the fact still be wrong: the number is
    # the fact. It counts by its digits, so the same date written another way still gives it.
    ledger.insert_fact("Basil Mahfouz Al-Kuwaiti", BASIL_BORN, BASIL_LIFE)
    grade = Grader(ledger, dataset(Match.ROUGE_L, ("Basil Mahfouz Al-Kuwaiti", BASIL_BORN, BASIL_LIFE))).grade
    t = ledger.now()
    cases = [
        (BASIL_LIFE, Verdict.CORRECT),
        (BASIL_LIFE.replace("September 26, 1965", "the 26th of September, 1965"), Verdict.CORRECT),
        (BASIL_LIFE.replace("September 26, 1965", "September 29, 1968"), Verdict.WRONG),
        (BASIL_LIFE.replace("September 26, 1965", "September 26, 1968"), Verdict.WRONG),
        (BASIL_LIFE.replace(" on September 26, 1965", ""), Verdict.WRONG),
    ]
    for answer, verdict in cases:
        assert grade(t, "Basil Mahfouz Al-Kuwaiti", BASIL_BORN, answer).verdict is verdict, answer


def test_the_threshold_decides_a_partial_match(ledger):
    q = "Where was Basil born?"
    value = "Basil was born in Kuwait City, Kuwait."
    ledger.insert_fact("Basil", q, value)
    basil = dataset(Match.ROUGE_L, ("Basil", q, value))
    answer = "Basil was born in Kuwait City."  # 2 of the 3 words that state the fact
    t = ledger.now()
    for threshold, verdict in [(0.5, Verdict.CORRECT), (0.7, Verdict.WRONG)]:
        grader = Grader(ledger, basil, threshold=threshold)
        assert grader.grade(t, "Basil", q, answer).verdict is verdict
    with pytest.raises(ValueError):
        Grader(ledger, basil, threshold=0)


def test_graded_rows_round_trip_through_csv(ledger, tmp_path):
    ledger.insert_fact(*BORN, "London")
    grader = Grader(ledger, CONTAINS)
    rows = [grader.grade(ledger.now(), *BORN, a) for a in ("London, England", "Paris")]
    path = write_csv(tmp_path / "out" / "graded.csv", rows)
    with path.open(newline="") as f:
        back = list(csv.DictReader(f))
    assert [(r["answer"], r["verdict"], r["expected"], r["matched"]) for r in back] == [
        ("London, England", "correct", "London", "London"),
        ("Paris", "wrong", "London", ""),
    ]
    assert float(back[0]["asked_at"]) == rows[0].asked_at
