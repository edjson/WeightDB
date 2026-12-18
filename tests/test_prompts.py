import pytest

from weightdb.prompts import fact_line, parse_fact_line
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
