import json

import pytest

from crossword.config import STARTER_DIR


@pytest.fixture
def sample() -> dict:
    return json.loads((STARTER_DIR / "sample_puzzle.json").read_text())
