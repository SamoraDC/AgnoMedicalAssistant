import re
from datetime import date, timedelta

import pytest

from cuidado.cards import FOLDER, load
from cuidado.gate import Signal
from cuidado.service import TEXTS

CARDS = load()


@pytest.mark.parametrize("card", CARDS.values(), ids=CARDS)
def test_card_has_a_source_and_was_checked_in_the_last_six_months(card):
    assert card.source and card.url.startswith("https://")
    assert date.today() - card.checked_on < timedelta(days=180), "read the source again and update checked_on"


def test_the_id_is_the_name_of_the_file():
    assert set(CARDS) == {path.stem for path in FOLDER.glob("*.yaml")}


def test_exceptions_go_out_with_the_answer():
    said = str(CARDS["idade_fim"])
    assert "Isso não vale para quem já tratou lesão ou quem tem HIV ou baixa imunidade." in said
    assert said.endswith("responda EQUIPE.")
    assert str(CARDS["autocoleta"]) == CARDS["autocoleta"].answer


def test_every_signal_has_a_text_and_only_known_blanks_are_left():
    assert set(Signal) <= set(TEXTS)
    assert set(re.findall(r"{(\w+)}", " ".join(TEXTS.values()))) == {"name", "when"}
