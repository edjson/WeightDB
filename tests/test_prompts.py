from datetime import datetime

import pytest

from weightdb.prompts import SYSTEM, cut_answer, fact_line, parse_fact_line, render, student_messages
from weightdb.types import Fact


@pytest.mark.parametrize(
    "subject, relation, obj",
    [
        ("Ada", "born in", "London"),
        ("Jekyll | Hyde", "author", "Stevenson"),
        ("ACME", "listed on", "NYSE | ACME"),
        ("Poem", "text", "line one\nline two\r\n"),
        ("Path", "value", "C:\\new\\| |"),
        ("|", " | ", "\\"),
    ],
)
def test_a_fact_line_is_one_line_and_reads_back_exactly(subject, relation, obj):
    line = fact_line(Fact(1, subject, relation, obj, 0, 0.0))
    assert "\n" not in line and "\r" not in line
    assert parse_fact_line(line) == (subject, relation, obj)


def test_parse_rejects_lines_without_three_fields():
    with pytest.raises(ValueError):
        parse_fact_line("Ada | born in")


def test_without_a_chat_template_each_message_is_a_role_heading():
    class BaseModelTokenizer:
        chat_template = None

    assert render(BaseModelTokenizer(), student_messages("Who?")) == (
        f"### System\n{SYSTEM}\n\n### User\nWho?\n\n### Assistant\n"
    )


class _Tokenizer:
    def __init__(self, chat_template):
        self.chat_template = chat_template


@pytest.mark.parametrize(
    ("output", "answer"),
    [
        ("She was born in the United Kingdom.\n\n### System\nAn", "She was born in the United Kingdom."),
        ("London.\n### User\nWho?\n\n### Assistant\nParis.", "London."),
        ("### System\nAnswer", ""),
        ("Use C# ### here.\n#### Notes", "Use C# ### here.\n#### Notes"),
        ("  London.  ", "London."),
        ("London.\n\n#", "London."),
        ("London.\n\n##", "London."),
        ("London.\n\n###", "London."),
        ("###", ""),
        ("Item #\n#4 is next.", "Item #\n#4 is next."),
        ("Use C#", "Use C#"),
        ("London.\n\n####", "London.\n\n####"),
    ],
)
def test_a_base_model_answer_ends_at_the_next_heading(output, answer):
    assert cut_answer(_Tokenizer(None), output) == answer


def test_a_chat_model_answer_is_kept_whole():
    output = "London.\n\n### Notes\nMore."
    assert cut_answer(_Tokenizer("{{ messages }}"), output) == output


def test_a_rendered_prompt_is_the_same_on_every_day():
    transformers = pytest.importorskip("transformers")
    tokenizers = pytest.importorskip("tokenizers")
    vocab = tokenizers.models.WordLevel({"[UNK]": 0}, unk_token="[UNK]")
    tok = transformers.PreTrainedTokenizerFast(tokenizer_object=tokenizers.Tokenizer(vocab))
    # How Llama 3's chat templates pick the date they print.
    tok.chat_template = (
        "{%- if not date_string is defined %}{%- set date_string = strftime_now('%d %b %Y') %}{%- endif %}"
        "Today Date: {{ date_string }}"
    )
    assert datetime.now().strftime("%d %b %Y") not in render(tok, student_messages("Who?"))
