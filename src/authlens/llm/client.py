"""LLM client for Gemini and Groq: JSON output, disk cache, rate limits, retries, usage log.

Every response is cached under hash(provider, model, prompt, params), so a rerun costs nothing
and returns the same text. When a daily quota is used up, QuotaExhausted is raised; everything
answered so far is already in the cache, so running again later continues where it stopped.
"""

import hashlib
import json
import os
import re
import time
from collections import deque
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

from tenacity import Retrying, retry_if_exception_type, stop_after_attempt, wait_exponential

from authlens.config import ProviderLimits, Settings, get_settings

PROVIDERS = ("gemini", "groq")
KEY_NAMES = {"gemini": "GEMINI_API_KEY", "groq": "GROQ_API_KEY"}
MAX_TRIES = 6
TIMEOUT_SECONDS = 120
NETWORK_ERRORS = (
    "APIConnectionError",
    "APITimeoutError",
    "ConnectError",
    "ConnectTimeout",
    "ReadError",
    "ReadTimeout",
    "RemoteProtocolError",
)


class LLMError(RuntimeError):
    """The call failed in a way that retrying does not fix."""


class QuotaExhausted(LLMError):
    """A daily quota (or a rate limit that does not clear) stopped the run."""


class _Retryable(Exception):
    def __init__(self, message: str, status: int | None, retry_after: float):
        super().__init__(message)
        self.status = status
        self.retry_after = retry_after


@dataclass
class LLMResponse:
    text: str
    input_tokens: int
    output_tokens: int  # includes reasoning tokens
    latency: float  # seconds, of the original API call
    finish_reason: str
    cache_hit: bool = False


class RateLimiter:
    """Keep under requests per minute and, if given, tokens per minute."""

    def __init__(self, rpm: float, tpm: int | None = None, clock=time.monotonic, sleep=time.sleep):
        self.interval = 60.0 / rpm
        self.tpm = tpm
        self.clock, self.sleep = clock, sleep
        self.last: float | None = None
        self.used: deque[tuple[float, int]] = deque()

    def wait(self, tokens: int) -> None:
        now = self.clock()
        if self.last is not None and now - self.last < self.interval:
            self.sleep(self.interval - (now - self.last))
        while self.tpm:
            now = self.clock()
            while self.used and now - self.used[0][0] >= 60:
                self.used.popleft()
            if not self.used or sum(n for _, n in self.used) + tokens <= self.tpm:
                break
            self.sleep(60 - (now - self.used[0][0]))
        self.last = self.clock()

    def record(self, tokens: int) -> None:
        self.used.append((self.clock(), tokens))


def is_daily_quota(message: str) -> bool:
    """Groq names the limit ("requests per day (RPD)"); Gemini has a quota id with "PerDay"."""
    return bool(re.search(r"per day|PerDay|\((RPD|TPD)\)", message))


def _retry_after(message: str, headers=None) -> float:
    value = (headers or {}).get("retry-after")
    if value is None:
        found = re.search(r"retry(?:Delay['\"]?:\s*['\"]| in )([\d.]+)s", message)
        value = found.group(1) if found else 0
    try:
        return float(value)
    except ValueError:
        return 0.0


def _classify(error: Exception) -> Exception:
    """Turn an SDK exception into QuotaExhausted, _Retryable or LLMError."""
    status = getattr(error, "status_code", None) or getattr(error, "code", None)
    status = status if isinstance(status, int) else None
    message = str(error)
    headers = getattr(getattr(error, "response", None), "headers", None)
    if status == 429 and is_daily_quota(message):
        return QuotaExhausted(message)
    if status == 429 or (status and status >= 500) or type(error).__name__ in NETWORK_ERRORS:
        return _Retryable(message, status, _retry_after(message, headers))
    return LLMError(message)


def _call_groq(client, model: str, system: str, user: str, params: dict) -> dict:
    extra = {}
    if params.get("reasoning_effort"):
        extra["reasoning_effort"] = params["reasoning_effort"]
    response_format = {"type": "json_object"}
    if params.get("schema"):
        response_format = {
            "type": "json_schema",
            "json_schema": {"name": "result", "strict": True, "schema": params["schema"]},
        }
    try:
        response = client.chat.completions.create(
            model=model,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            temperature=params["temperature"],
            max_completion_tokens=params["max_output_tokens"],
            response_format=response_format,
            **extra,
        )
    except Exception as error:
        # JSON mode rejects output that is not valid JSON; that is a parse failure, not a crash.
        if "json_validate_failed" in str(error):
            return {"text": "", "input_tokens": 0, "output_tokens": 0, "finish_reason": "bad_json"}
        raise
    choice, usage = response.choices[0], response.usage
    return {
        "text": choice.message.content or "",
        "input_tokens": usage.prompt_tokens,
        "output_tokens": usage.completion_tokens,
        "finish_reason": str(choice.finish_reason),
    }


def _call_gemini(client, model: str, system: str, user: str, params: dict) -> dict:
    config = {
        "system_instruction": system,
        "temperature": params["temperature"],
        "max_output_tokens": params["max_output_tokens"],
        "response_mime_type": "application/json",
    }
    if params.get("schema"):
        config["response_json_schema"] = params["schema"]
    if params.get("thinking_level"):
        config["thinking_config"] = {"thinking_level": params["thinking_level"]}
    response = client.models.generate_content(model=model, contents=user, config=config)
    usage = response.usage_metadata
    reason = response.candidates[0].finish_reason if response.candidates else "no_candidates"
    return {
        "text": response.text or "",
        "input_tokens": usage.prompt_token_count or 0,
        "output_tokens": (usage.candidates_token_count or 0) + (usage.thoughts_token_count or 0),
        "finish_reason": str(getattr(reason, "name", reason)),
    }


def _sdk_call(provider: str, key: str) -> Callable[[str, str, str, dict], dict]:
    if provider == "groq":
        from groq import Groq

        # Retries are ours, so that every attempt is rate limited and logged.
        client, call = Groq(api_key=key, max_retries=0, timeout=TIMEOUT_SECONDS), _call_groq
    else:
        from google import genai

        options = {"timeout": TIMEOUT_SECONDS * 1000}
        client, call = genai.Client(api_key=key, http_options=options), _call_gemini
    return lambda *args: call(client, *args)


class LLMClient:
    def __init__(
        self,
        provider: str,
        settings: Settings | None = None,
        *,
        cache_dir: Path | None = None,
        transport: Callable[[str, str, str, dict], dict] | None = None,
        sleep=time.sleep,
    ):
        """`transport(model, system, user, params)` replaces the real API call in tests."""
        if provider not in PROVIDERS:
            raise ValueError(f"Unknown provider {provider!r}; expected one of {PROVIDERS}")
        self.settings = settings or get_settings()
        self.provider = provider
        self.model = getattr(self.settings.models, provider)
        self.limits = self.settings.llm.get(provider) or ProviderLimits(rpm=10)
        self.cache_dir = cache_dir or self.settings.paths.cache
        self.log_path = self.cache_dir / "llm_usage.jsonl"
        self.limiter = RateLimiter(self.limits.rpm, self.limits.tpm, sleep=sleep)
        self.sleep = sleep
        self.transport = transport
        self.expected_output = 1500  # updated from real calls, for the token limiter

    def params(self, schema: dict | None) -> dict:
        params = {
            "temperature": 0,
            "max_output_tokens": self.limits.max_output_tokens,
            "schema": schema,
        }
        for name in ("reasoning_effort", "thinking_level"):
            if getattr(self.limits, name):
                params[name] = getattr(self.limits, name)
        return params

    def cache_path(self, system: str, user: str, params: dict, attempt: int = 0) -> Path:
        key = [self.provider, self.model, system, user, params]
        if attempt:
            key.append(attempt)
        digest = hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()
        return self.cache_dir / "llm" / self.provider / f"{digest}.json"

    def complete(
        self, system: str, user: str, schema: dict | None = None, attempt: int = 0
    ) -> LLMResponse:
        """One JSON completion. `attempt` > 0 asks again instead of reusing the cached answer."""
        params = self.params(schema)
        path = self.cache_path(system, user, params, attempt)
        if path.exists():
            data = json.loads(path.read_text(encoding="utf-8"))
            response = LLMResponse(**{**data, "cache_hit": True})
            self._log(response=response)
            return response
        response = self._request(system, user, params)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(asdict(response), ensure_ascii=False), encoding="utf-8")
        os.replace(temporary, path)
        return response

    def _send(self, system: str, user: str, params: dict) -> LLMResponse:
        if self.transport is None:
            key = self.settings.require_key(KEY_NAMES[self.provider])
            self.transport = _sdk_call(self.provider, key)
        self.limiter.wait((len(system) + len(user)) // 4 + self.expected_output)
        start = time.perf_counter()
        try:
            data = self.transport(self.model, system, user, params)
        except Exception as error:
            self.limiter.record(0)
            self._log(error=f"{type(error).__name__}: {error}"[:500])
            raise _classify(error) from error
        response = LLMResponse(latency=round(time.perf_counter() - start, 3), **data)
        self.limiter.record(response.input_tokens + response.output_tokens)
        if response.output_tokens:
            self.expected_output = (self.expected_output + response.output_tokens) // 2
        self._log(response=response)
        return response

    def _request(self, system: str, user: str, params: dict) -> LLMResponse:
        backoff = wait_exponential(multiplier=2, max=60)

        def wait(state) -> float:
            return max(backoff(state), state.outcome.exception().retry_after)

        retrying = Retrying(
            retry=retry_if_exception_type(_Retryable),
            stop=stop_after_attempt(MAX_TRIES),
            wait=wait,
            sleep=self.sleep,
            reraise=True,
        )
        try:
            return retrying(self._send, system, user, params)
        except _Retryable as error:
            kind = QuotaExhausted if error.status == 429 else LLMError
            raise kind(f"Still failing after {MAX_TRIES} tries: {error}") from error

    def _log(self, response: LLMResponse | None = None, error: str | None = None) -> None:
        row = {
            "time": datetime.now(UTC).isoformat(timespec="seconds"),
            "provider": self.provider,
            "model": self.model,
            "cache_hit": bool(response and response.cache_hit),
            "latency": response.latency if response else None,
            "input_tokens": response.input_tokens if response else None,
            "output_tokens": response.output_tokens if response else None,
            "finish_reason": response.finish_reason if response else None,
            "error": error,
        }
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row) + "\n")
