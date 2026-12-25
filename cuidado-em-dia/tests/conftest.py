from datetime import date

import pytest
from pydantic_ai import models

from cuidado.demo import maria, services
from cuidado.service import Services
from cuidado.session import Conversation

models.ALLOW_MODEL_REQUESTS = False  # no test ever reaches a real model


@pytest.fixture
def sv() -> Services:
    return services(first_day=date(2027, 1, 18))  # a Monday, slots at 08:40, 13:40 and 16:20


@pytest.fixture
def conv() -> Conversation:
    return maria()
