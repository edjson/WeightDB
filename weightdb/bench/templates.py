"""Question templates for the data builder, by kind of relation.

Each kind has a train pool and an eval pool that share no template. Placeholders:

    {subject}   the fact's subject, verbatim
    {owner}     the subject as a possessive: "Ada Lovelace's", "Charles Dickens'"
    {relation}  the relation label (GENERIC only)
    {question}  a whole question (WHOLE_QUESTION only); eval templates get it reworded

A template never starts with a placeholder, so a subject such as "flag of Japan" never
has to start a sentence. Its other words can be bench subjects themselves, such as PopQA's
"Capital" and "Genre", as long as they stand there in lowercase: the router prefers the
subject that a question writes with its capitals (weightdb.router.route).
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Phrasings:
    train: tuple[str, ...]
    eval: tuple[str, ...]


KINDS: dict[str, Phrasings] = {
    # PopQA's relations.
    "occupation": Phrasings(
        train=(
            "What is {owner} occupation?",
            "What is the occupation of {subject}?",
            "What does {subject} do professionally?",
            "What was {owner} job?",
            "What kind of work does {subject} do?",
            "Name the occupation of {subject}.",
            "What is the profession of {subject}?",
            "Tell me the occupation of {subject}.",
            "What line of work is {subject} in?",
            "What did {subject} work as?",
        ),
        eval=(
            "Which occupation is {subject} known for?",
            "What was {owner} profession?",
            "Could you tell me what {subject} did professionally?",
            "What job does {subject} have?",
        ),
    ),
    "place of birth": Phrasings(
        train=(
            "Where was {subject} born?",
            "In what city was {subject} born?",
            "What is the birthplace of {subject}?",
            "What is {owner} place of birth?",
            "Which city was {subject} born in?",
            "Name the place where {subject} was born.",
            "In which town or city was {subject} born?",
            "Tell me where {subject} was born.",
            "What place was {subject} born in?",
            "What is {owner} birthplace?",
        ),
        eval=(
            "In which place was {subject} born?",
            "Do you know where {subject} was born?",
            "What was the place of {owner} birth?",
            "Which town or city is the birthplace of {subject}?",
        ),
    ),
    "genre": Phrasings(
        train=(
            "What genre is {subject}?",
            "What is the genre of {subject}?",
            "Which genre does {subject} belong to?",
            "What is {owner} genre?",
            "Name the genre of {subject}.",
            "What style or genre is {subject}?",
            "Tell me the genre of {subject}.",
            "In what genre would you place {subject}?",
            "What genre does {subject} fall under?",
            "How would you classify {subject} by genre?",
        ),
        eval=(
            "Which genre is {subject} associated with?",
            "What genre would {subject} be filed under?",
            "Could you name the genre of {subject}?",
            "To which genre does {subject} belong?",
        ),
    ),
    "father": Phrasings(
        train=(
            "Who is the father of {subject}?",
            "Who was {owner} father?",
            "Who is {owner} father?",
            "Name the father of {subject}.",
            "Who fathered {subject}?",
            "Who was the father of {subject}?",
            "Tell me who the father of {subject} was.",
            "Which person was the father of {subject}?",
            "What is the name of {owner} father?",
            "Who is listed as the father of {subject}?",
        ),
        eval=(
            "Could you name {owner} father?",
            "What was the name of the father of {subject}?",
            "Do you know who {owner} father was?",
            "Which person is the father of {subject}?",
        ),
    ),
    "mother": Phrasings(
        train=(
            "Who is the mother of {subject}?",
            "Who was {owner} mother?",
            "Who is {owner} mother?",
            "Name the mother of {subject}.",
            "Who gave birth to {subject}?",
            "Who was the mother of {subject}?",
            "Tell me who the mother of {subject} was.",
            "Which person was the mother of {subject}?",
            "What is the name of {owner} mother?",
            "Who is listed as the mother of {subject}?",
        ),
        eval=(
            "Could you name {owner} mother?",
            "What was the name of the mother of {subject}?",
            "Do you know who {owner} mother was?",
            "Which person is the mother of {subject}?",
        ),
    ),
    "country": Phrasings(
        train=(
            "In what country is {subject}?",
            "Which country is {subject} in?",
            "What country is {subject} located in?",
            "In which country can {subject} be found?",
            "What country does {subject} belong to?",
            "Name the country of {subject}.",
            "Which country is {subject} associated with?",
            "What is the country of {subject}?",
            "Tell me which country {subject} is in.",
            "Which nation is {subject} in?",
        ),
        eval=(
            "What country would you find {subject} in?",
            "In what nation is {subject}?",
            "Which country is home to {subject}?",
            "Could you tell me the country of {subject}?",
        ),
    ),
    "producer": Phrasings(
        train=(
            "Who is listed as the producer of {subject}?",
            "Who produced {subject}?",
            "Who is the producer of {subject}?",
            "Name the producer of {subject}.",
            "Who served as producer of {subject}?",
            "Which producer is behind {subject}?",
            "Tell me who produced {subject}.",
            "Who is credited as the producer of {subject}?",
            "Who is {owner} producer?",
            "Which person produced {subject}?",
        ),
        eval=(
            "Who is responsible for producing {subject}?",
            "Could you name the producer of {subject}?",
            "Who acted as producer of {subject}?",
            "Do you know who produced {subject}?",
        ),
    ),
    "director": Phrasings(
        train=(
            "Who was the director of {subject}?",
            "Who directed {subject}?",
            "Who is the director of {subject}?",
            "Name the director of {subject}.",
            "By whom was {subject} directed?",
            "Tell me who directed {subject}.",
            "Who is credited as the director of {subject}?",
            "Who was {owner} director?",
            "Which person directed {subject}?",
            "Who served as director of {subject}?",
        ),
        eval=(
            "Who was responsible for directing {subject}?",
            "Could you name the director of {subject}?",
            "Do you know who directed {subject}?",
            "Who helmed {subject}?",
        ),
    ),
    "capital of": Phrasings(
        train=(
            "What is {subject} the capital of?",
            "Of what is {subject} the capital?",
            "Which place has {subject} as its capital?",
            "Tell me what {subject} is the capital of.",
            "Name the place whose capital is {subject}.",
            "Which region or country has {subject} as its capital?",
            "What does {subject} serve as the capital of?",
            "Which territory is {subject} the capital of?",
            "What has {subject} as its capital city?",
            "For which place is {subject} the capital?",
        ),
        eval=(
            "Which administrative area has its capital at {subject}?",
            "Could you say what {subject} is the capital of?",
            "What is the place that {subject} is the capital of?",
            "Do you know what {subject} is the capital of?",
        ),
    ),
    "screenwriter": Phrasings(
        train=(
            "Which screenwriter wrote {subject}?",
            "Who wrote the screenplay for {subject}?",
            "Who is the screenwriter of {subject}?",
            "Name the screenwriter of {subject}.",
            "Who scripted {subject}?",
            "Who is listed as the screenwriter of {subject}?",
            "Tell me who wrote the screenplay of {subject}.",
            "Who is credited as the screenwriter of {subject}?",
            "Which writer scripted {subject}?",
            "Who is {owner} screenwriter?",
        ),
        eval=(
            "Who penned the screenplay of {subject}?",
            "Could you name the screenwriter of {subject}?",
            "Do you know who wrote the screenplay of {subject}?",
            "Who is the screenwriter behind {subject}?",
        ),
    ),
    "composer": Phrasings(
        train=(
            "Which composer scored {subject}?",
            "Who composed {subject}?",
            "Who is {owner} composer?",
            "Who is the composer of {subject}?",
            "Name the composer of {subject}.",
            "Who is listed as the composer of {subject}?",
            "Tell me who composed {subject}.",
            "Which composer wrote {subject}?",
            "Who is credited as the composer of {subject}?",
            "Who served as composer of {subject}?",
        ),
        eval=(
            "Who is the composer behind {subject}?",
            "Could you name the composer of {subject}?",
            "Do you know who composed {subject}?",
            "Which composer created {subject}?",
        ),
    ),
    "color": Phrasings(
        train=(
            "What color is {subject}?",
            "What is the color of {subject}?",
            "Which color is {subject}?",
            "What colour is {subject}?",
            "Name the color of {subject}.",
            "Tell me the color of {subject}.",
            "What is {owner} color?",
            "What color is associated with {subject}?",
            "Which color is {subject} known for?",
            "What color does {subject} have?",
        ),
        eval=(
            "What shade is {subject}?",
            "Could you tell me what color {subject} is?",
            "What is the colour of {subject}?",
            "Which colour is linked to {subject}?",
        ),
    ),
    "religion": Phrasings(
        train=(
            "What is the religion of {subject}?",
            "Which religion is linked to {subject}?",
            "What is {owner} religion?",
            "To which religion does {subject} belong?",
            "Name the religion of {subject}.",
            "Which religious tradition does {subject} belong to?",
            "Tell me the religion of {subject}.",
            "Which religious tradition is {subject} part of?",
            "What is {owner} religious affiliation?",
            "What is the religious affiliation of {subject}?",
        ),
        eval=(
            "Which religion is {subject} tied to?",
            "Which religious tradition includes {subject}?",
            "Could you name the religion of {subject}?",
            "What religion does {subject} belong to?",
        ),
    ),
    "sport": Phrasings(
        train=(
            "In which sport is {subject} active?",
            "Which sport is {subject} linked to?",
            "What is the sport of {subject}?",
            "In which sport does {subject} compete?",
            "Name the sport of {subject}.",
            "What sport is {subject} known for?",
            "Tell me which sport {subject} plays.",
            "What is {owner} sport?",
            "Which sport does {subject} take part in?",
            "Which sport is {subject} part of?",
        ),
        eval=(
            "What sport is {subject} involved in?",
            "Could you name the sport of {subject}?",
            "Which sport does {subject} compete in?",
            "Do you know what sport {subject} plays?",
        ),
    ),
    "author": Phrasings(
        train=(
            "Who is the author of {subject}?",
            "Who wrote {subject}?",
            "Which author wrote {subject}?",
            "Name the author of {subject}.",
            "Who is listed as the author of {subject}?",
            "Tell me who wrote {subject}.",
            "Who is credited as the author of {subject}?",
            "Which writer is behind {subject}?",
            "Who penned {subject}?",
            "Whose book is {subject}?",
        ),
        eval=(
            "Who is the writer of {subject}?",
            "Could you name the author of {subject}?",
            "Do you know who wrote {subject}?",
            "Who authored {subject}?",
        ),
    ),
    "capital": Phrasings(
        train=(
            "What is the capital of {subject}?",
            "What is {owner} capital?",
            "Which city is the capital of {subject}?",
            "Name the capital of {subject}.",
            "What city serves as the capital of {subject}?",
            "Tell me the capital of {subject}.",
            "Tell me which city is the capital of {subject}.",
            "What is the capital city of {subject}?",
            "What is the name of the capital of {subject}?",
            "What city is {owner} capital?",
        ),
        eval=(
            "Could you name the capital of {subject}?",
            "What would you say is the capital of {subject}?",
            "Do you know the capital of {subject}?",
            "Which city does {subject} have as its capital?",
        ),
    ),
    # MQuAKE relations that read as a verb phrase, which GENERIC cannot phrase.
    "founded by": Phrasings(
        train=(
            "Who founded {subject}?",
            "Who is the founder of {subject}?",
            "Who was the founder of {subject}?",
            "By whom was {subject} founded?",
            "Name the founder of {subject}.",
            "Tell me who founded {subject}.",
            "Who established {subject}?",
            "Who started {subject}?",
            "Who is credited with founding {subject}?",
            "Who set up {subject}?",
        ),
        eval=(
            "Who was behind the founding of {subject}?",
            "Could you name the founder of {subject}?",
            "Do you know who founded {subject}?",
            "Who laid the foundations of {subject}?",
        ),
    ),
    "educated at": Phrasings(
        train=(
            "Where was {subject} educated?",
            "Which school did {subject} attend?",
            "Where did {subject} study?",
            "What institution educated {subject}?",
            "Which university did {subject} go to?",
            "Name the school {subject} attended.",
            "Tell me where {subject} was educated.",
            "At which institution did {subject} study?",
            "What is the alma mater of {subject}?",
            "What is {owner} alma mater?",
        ),
        eval=(
            "Where did {subject} receive their education?",
            "Could you name the school where {subject} studied?",
            "Do you know where {subject} went to school?",
            "Which institution did {subject} attend?",
        ),
    ),
}

ALIASES: dict[str, str] = {
    "birthplace": "place of birth",
    "religion or worldview": "religion",
    "languages spoken, written or signed": "language",
    "language of work or name": "language",
    "original language of film or tv show": "original language",
    "position played on team / speciality": "playing position",
}
"""Labels to read as another label: a kind in KINDS, or plainer words for GENERIC. Covers
Wikidata labels that MQuAKE-Remastered uses."""

GENERIC = Phrasings(
    train=(
        "What is the {relation} of {subject}?",
        "Tell me the {relation} of {subject}.",
        "Name the {relation} of {subject}.",
        "What is {owner} {relation}?",
        "Do you know the {relation} of {subject}?",
        "Could you tell me the {relation} of {subject}?",
        "Give the {relation} of {subject}.",
        "Regarding {subject}, what is the {relation}?",
        "Identify the {relation} of {subject}.",
        "State the {relation} of {subject}.",
    ),
    eval=(
        "Could you name the {relation} of {subject}?",
        "What would you say is the {relation} of {subject}?",
        "When it comes to {subject}, what is the {relation}?",
        "Please give me {owner} {relation}.",
    ),
)
"""Any other label. Reads well when the label is a noun phrase ("head of state")."""

WHOLE_QUESTION = Phrasings(
    train=(
        "{question}",
        "Quick question: {question}",
        "Here's what I want to know: {question}",
        "I have a question. {question}",
        "Here is a question for you. {question}",
        "{question} Please keep it brief.",
        "Answer this for me: {question}",
        "{question} A short answer is fine.",
        "Help me out with this one. {question}",
        "I'm curious about something. {question}",
        "Let me ask you this. {question}",
        "{question} Thanks.",
    ),
    eval=(
        "Here's something I've been wondering. {question}",
        "{question} I'd appreciate an answer.",
        "Can you help me with a question? {question}",
        "I'd like to check a fact. {question}",
    ),
)
"""A relation that is already a whole question (TOFU). Never adds the subject, since a
question that leaves it out may be asking for it, nor a sentence count, since the answer
is the dataset's and may run longer."""

REWORDINGS: tuple[tuple[str, str], ...] = (
    ("Can you tell us ", "Could you tell me "),
    ("Can you ", "Could you "),
    ("Could you ", "Can you "),
    ("What is ", "What's "),
    ("What's ", "What is "),
    ("What’s ", "What is "),
    ("Who is ", "Who's "),
    ("In which ", "In what "),
    ("In what ", "In which "),
    ("Which of ", "Which one of "),
    ("Which one of ", "Which of "),
    ("Which ", "What "),
    ("What kind of ", "What sort of "),
    ("What type of ", "What kind of "),
    ("What genre ", "Which genre "),
    ("Where was ", "In what place was "),
    ("Tell me about ", "Describe "),
    ("Tell us about ", "Describe "),
)
"""How an eval question rewords a whole question: the first opener it starts with is
replaced. A question that starts with none of them keeps its wording."""
