"""Optional OpenAI-compatible controller for structured E4 goals.

The remote model translates text into a small, validated goal language. It
never receives raw latents, MIDI, checkpoints, or the local prefix, and it
does not emit executable actions. The local ``MusicAgent`` still performs
goal validation, action projection, candidate search, and world-model
rollout.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
import os
import re
from typing import Any, Callable
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

from ..action_interface import INSTRUMENT_NAMES


DEFAULT_BASE_URL = "https://api.openai.com/v1"
DEFAULT_MODEL = "gpt-4o-mini"
DEFAULT_API_KEY_ENV = "OPENAI_API_KEY"
MAX_TEMPO_DELTA_BPM = 240.0
MAX_DENSITY_DELTA = 1.0


class LLMControlError(RuntimeError):
    """Raised when the API response cannot be used as a structured goal."""


@dataclass(frozen=True)
class LLMControlConfig:
    """Connection settings; credentials are read from the environment only."""

    base_url: str = DEFAULT_BASE_URL
    model: str = DEFAULT_MODEL
    api_key_env: str = DEFAULT_API_KEY_ENV
    timeout: float = 30.0
    temperature: float = 0.0
    max_tokens: int = 512

    @classmethod
    def from_environment(
        cls,
        *,
        base_url: str | None = None,
        model: str | None = None,
        api_key_env: str | None = None,
        timeout: float = 30.0,
        temperature: float = 0.0,
        max_tokens: int = 512,
    ) -> "LLMControlConfig":
        return cls(
            base_url=(base_url or os.environ.get("OPENAI_BASE_URL") or DEFAULT_BASE_URL).strip(),
            model=(model or os.environ.get("OPENAI_MODEL") or DEFAULT_MODEL).strip(),
            api_key_env=(api_key_env or DEFAULT_API_KEY_ENV).strip(),
            timeout=float(timeout),
            temperature=float(temperature),
            max_tokens=int(max_tokens),
        )

    def validate(self) -> "LLMControlConfig":
        if not isinstance(self.base_url, str) or not isinstance(self.model, str):
            raise ValueError("LLM base_url and model must be strings")
        if not self.base_url or not self.model:
            raise ValueError("LLM base_url and model must be nonempty")
        parsed = urlsplit(self.base_url)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise ValueError("LLM base_url must be an HTTP(S) URL")
        if parsed.username or parsed.password or parsed.query or parsed.fragment:
            raise ValueError("LLM base_url must not embed credentials or query data")
        if not math.isfinite(self.timeout) or self.timeout <= 0:
            raise ValueError("LLM timeout must be positive")
        if isinstance(self.temperature, bool) or not math.isfinite(self.temperature) or not 0 <= self.temperature <= 2:
            raise ValueError("LLM temperature must be in [0, 2]")
        if isinstance(self.max_tokens, bool) or not isinstance(self.max_tokens, int) or self.max_tokens < 64:
            raise ValueError("LLM max_tokens must be at least 64")
        return self


SYSTEM_PROMPT = """You translate a user's symbolic-music control request into JSON goals.
Return JSON only, with exactly this shape:
{"goals":[{"tempo_delta_bpm":0,"density_delta":0,"instruments":{"melody":"hold"}}]}

The goals list must contain exactly the requested number of phrases. Each goal
is relative to the state at the start of that phrase. Allowed keys are
tempo_delta_bpm, density_delta, and instruments. Instrument names are exactly:
melody, bass, chords, drums, accompaniment, other. Instrument values are only
add, hold, or remove. Omit keys that the user did not request. Use finite
numbers; tempo_delta_bpm is bounded to [-240,240] and density_delta to [-1,1].
Do not include prose, markdown, actions, code, file paths, or personal data.
"""


def _completion_url(base_url: str) -> str:
    value = base_url.rstrip("/")
    return value if value.endswith("/chat/completions") else value + "/chat/completions"


def _json_content(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        parts = []
        for item in value:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and isinstance(item.get("text"), str):
                parts.append(item["text"])
        return "".join(parts)
    raise LLMControlError("LLM response content is not text")


def _parse_json(text: str) -> Any:
    value = text.strip()
    if value.startswith("```"):
        value = re.sub(r"^```(?:json)?\s*|\s*```$", "", value, flags=re.IGNORECASE | re.DOTALL).strip()
    try:
        return json.loads(value)
    except json.JSONDecodeError as exc:
        raise LLMControlError("LLM response was not valid JSON") from exc


def _finite_number(value: Any, name: str, low: float, high: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise LLMControlError(f"{name} must be a finite number")
    value = float(value)
    if not math.isfinite(value) or not low <= value <= high:
        raise LLMControlError(f"{name} is outside the allowed range")
    return value


def validate_goal_spec(spec: Any) -> dict[str, Any]:
    """Validate and normalize one goal returned by the remote model."""

    if not isinstance(spec, dict):
        raise LLMControlError("Each LLM goal must be an object")
    allowed = {"tempo_delta_bpm", "density_delta", "instruments"}
    unknown = set(spec) - allowed
    if unknown:
        raise LLMControlError(f"Unsupported goal keys: {sorted(unknown)}")
    result: dict[str, Any] = {}
    if "tempo_delta_bpm" in spec:
        result["tempo_delta_bpm"] = _finite_number(
            spec["tempo_delta_bpm"], "tempo_delta_bpm", -MAX_TEMPO_DELTA_BPM, MAX_TEMPO_DELTA_BPM
        )
    if "density_delta" in spec:
        result["density_delta"] = _finite_number(
            spec["density_delta"], "density_delta", -MAX_DENSITY_DELTA, MAX_DENSITY_DELTA
        )
    if "instruments" in spec:
        instruments = spec["instruments"]
        if not isinstance(instruments, dict):
            raise LLMControlError("instruments must be an object")
        if not instruments:
            raise LLMControlError("instruments must not be empty")
        unknown_instruments = set(instruments) - set(INSTRUMENT_NAMES)
        if unknown_instruments:
            raise LLMControlError(f"Unsupported instrument names: {sorted(unknown_instruments)}")
        allowed_commands = {"add", "hold", "remove"}
        invalid = [
            value
            for value in instruments.values()
            if not isinstance(value, str) or value not in allowed_commands
        ]
        if invalid:
            raise LLMControlError("Unsupported instrument commands")
        result["instruments"] = dict(instruments)
    if not result:
        raise LLMControlError("Each LLM goal must request at least one control")
    return result


class LLMGoalController:
    """Translate one instruction into phrase goals through a Chat Completions API."""

    def __init__(
        self,
        config: LLMControlConfig | None = None,
        *,
        opener: Callable[..., Any] | None = None,
    ):
        self.config = (config or LLMControlConfig.from_environment()).validate()
        self._opener = opener or urlopen

    def _api_key(self) -> str | None:
        value = os.environ.get(self.config.api_key_env, "").strip()
        if value:
            return value
        if self.config.base_url.lower().startswith("https://api.openai.com"):
            raise LLMControlError(f"Set {self.config.api_key_env} for the configured LLM endpoint")
        return None

    def _request(self, instruction: str, phrases: int) -> Any:
        if not isinstance(instruction, str) or not instruction.strip():
            raise ValueError("instruction must be nonempty text")
        if isinstance(phrases, bool) or not isinstance(phrases, int) or phrases < 1:
            raise ValueError("phrases must be a positive integer")
        payload = {
            "model": self.config.model,
            "temperature": self.config.temperature,
            "max_tokens": self.config.max_tokens,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": json.dumps(
                        {"instruction": instruction.strip(), "phrases": int(phrases)},
                        ensure_ascii=False,
                    ),
                },
            ],
        }
        headers = {"Content-Type": "application/json"}
        api_key = self._api_key()
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        request = Request(
            _completion_url(self.config.base_url),
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with self._opener(request, timeout=self.config.timeout) as response:
                body = response.read()
        except HTTPError as exc:
            raise LLMControlError(f"LLM endpoint returned HTTP {exc.code}") from exc
        except (URLError, TimeoutError, OSError) as exc:
            raise LLMControlError("LLM endpoint could not be reached") from exc
        try:
            envelope = json.loads(body.decode("utf-8"))
            content = envelope["choices"][0]["message"]["content"]
        except (UnicodeDecodeError, json.JSONDecodeError, KeyError, IndexError, TypeError) as exc:
            raise LLMControlError("LLM endpoint returned an unexpected response shape") from exc
        return _parse_json(_json_content(content))

    def plan(self, instruction: str, *, phrases: int) -> list[dict[str, Any]]:
        """Return exactly one validated relative goal per phrase."""

        payload = self._request(instruction, phrases)
        if isinstance(payload, dict) and "goals" in payload:
            goals = payload["goals"]
        elif isinstance(payload, dict):
            goals = [payload]
        else:
            raise LLMControlError("LLM JSON must be an object or an object with goals")
        if not isinstance(goals, list):
            raise LLMControlError("LLM goals must be an array")
        if len(goals) == 1 and phrases > 1:
            goals = goals * phrases
        if len(goals) != phrases:
            raise LLMControlError(f"LLM returned {len(goals)} goals; expected {phrases}")
        return [validate_goal_spec(goal) for goal in goals]
