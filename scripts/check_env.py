"""Check the local environment. Never prints API key values."""

import platform
import sys
import time
from collections.abc import Callable

PROMPT = "Reply with OK"
TIMEOUT_SECONDS = 30


def call_gemini(api_key: str, model: str) -> None:
    from google import genai
    from google.genai import types

    client = genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(timeout=TIMEOUT_SECONDS * 1000),  # milliseconds
    )
    client.models.generate_content(model=model, contents=PROMPT)


def call_groq(api_key: str, model: str) -> None:
    from groq import Groq

    client = Groq(api_key=api_key, timeout=TIMEOUT_SECONDS, max_retries=0)
    client.chat.completions.create(model=model, messages=[{"role": "user", "content": PROMPT}])


def ping(provider: str, call: Callable[[str, str], None], api_key: str, model: str) -> bool:
    start = time.perf_counter()
    try:
        call(api_key, model)
    except Exception as exc:  # report any failure and carry on to the next provider
        message = str(exc).replace(api_key, "***")
        print(f"{provider}: FAILED model={model} ({type(exc).__name__}: {message})")
        return False
    print(f"{provider}: OK model={model} latency={time.perf_counter() - start:.2f}s")
    return True


def main() -> int:
    print(f"Python {platform.python_version()} ({sys.executable})")

    try:
        from authlens import __version__
        from authlens.config import API_KEY_NAMES, get_settings
    except ImportError as exc:
        print(f'authlens import: FAILED ({exc}). Run: pip install -e ".[dev]"')
        return 1
    print(f"authlens import: OK (version {__version__})")

    settings = get_settings()
    for name in API_KEY_NAMES:
        print(f"{name}: {'set' if settings.has_key(name) else 'not set'}")

    providers = (
        ("Gemini", "GEMINI_API_KEY", call_gemini, settings.models.gemini),
        ("Groq", "GROQ_API_KEY", call_groq, settings.models.groq),
    )
    ok = True
    for provider, key_name, call, model in providers:
        if settings.has_key(key_name):
            ok = ping(provider, call, settings.require_key(key_name), model) and ok
        else:
            print(f"{provider}: skipped (no {key_name})")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
