import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from hospital_agent.agent import EmergencyAgent, Trace  # noqa: E402
from hospital_agent.dl_model import RiskDL  # noqa: E402
from hospital_agent.environment import Environment  # noqa: E402
from hospital_agent.ml_model import RiskML  # noqa: E402


@pytest.fixture(scope="session")
def models():
    return RiskML.load(), RiskDL.load()


@pytest.fixture
def make_agent(models):
    def _make(name):
        spec = json.loads((ROOT / "scenarios" / f"{name}.json").read_text())
        return EmergencyAgent(Environment.from_dict(spec), models[0], models[1], Trace()), spec.get("events", [])
    return _make
