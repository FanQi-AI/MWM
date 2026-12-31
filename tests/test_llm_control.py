import json

import pytest
import torch

from music_world_model.language.llm_control import (
    LLMControlConfig,
    LLMControlError,
    LLMGoalController,
    validate_goal_spec,
)
from music_world_model.planning.goal import StructuredGoal
from music_world_model.planning.support import ActionSupport


class FakeResponse:
    def __init__(self, value):
        self.value = value

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def read(self):
        return json.dumps(self.value).encode()


def support():
    return ActionSupport(
        [-0.2, -0.3], [0.2, 0.3], torch.ones(6, 3, dtype=torch.bool)
    )


def test_llm_goal_schema_is_strict_and_finite():
    assert validate_goal_spec({"density_delta": 0.5}) == {"density_delta": 0.5}
    with pytest.raises(LLMControlError, match="Unsupported goal keys"):
        validate_goal_spec({"shell_command": "rm -rf"})
    with pytest.raises(LLMControlError, match="outside"):
        validate_goal_spec({"tempo_delta_bpm": 241})
    with pytest.raises(LLMControlError, match="commands"):
        validate_goal_spec({"instruments": {"drums": []}})


def test_llm_controller_parses_openai_shape_without_exposing_local_state():
    requests = []

    def opener(request, timeout):
        requests.append((request, timeout))
        return FakeResponse(
            {"choices": [{"message": {"content": json.dumps({
                "goals": [{
                    "tempo_delta_bpm": 24,
                    "density_delta": 0.5,
                    "instruments": {"drums": "hold"},
                }]
            })}}]}
        )

    controller = LLMGoalController(
        LLMControlConfig(base_url="http://localhost:8080/v1", model="test-model"),
        opener=opener,
    )
    goals = controller.plan("increase density", phrases=1)
    assert goals == [{
        "tempo_delta_bpm": 24.0,
        "density_delta": 0.5,
        "instruments": {"drums": "hold"},
    }]
    body = json.loads(requests[0][0].data)
    assert "raw_prefix" not in json.dumps(body)
    assert "latents" not in json.dumps(body)
    assert requests[0][0].headers.get("Authorization") is None


def test_llm_config_reads_provider_settings_from_environment(monkeypatch):
    monkeypatch.setenv("OPENAI_BASE_URL", "http://provider/v1")
    monkeypatch.setenv("OPENAI_MODEL", "provider-model")
    config = LLMControlConfig.from_environment()
    assert config.base_url == "http://provider/v1"
    assert config.model == "provider-model"


def test_llm_config_rejects_embedded_credentials_and_non_integer_limits():
    with pytest.raises(ValueError, match="credentials"):
        LLMControlConfig(base_url="https://user:pass@example.test/v1").validate()
    with pytest.raises(ValueError, match="max_tokens"):
        LLMControlConfig(max_tokens=63.5).validate()
