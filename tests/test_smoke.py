import pytest

import authlens
from authlens.config import API_KEY_NAMES, REPO_ROOT, MissingKeyError, get_settings


@pytest.fixture
def settings_without_keys(monkeypatch, tmp_path):
    """Settings isolated from the developer's environment and .env file."""
    for name in API_KEY_NAMES:
        monkeypatch.delenv(name, raising=False)
    return get_settings(env_path=tmp_path / "missing.env")


def test_package_imports():
    assert authlens.__version__


def test_config_loads_without_api_keys(settings_without_keys):
    assert not any(settings_without_keys.has_key(name) for name in API_KEY_NAMES)


def test_seed_is_int(settings_without_keys):
    assert isinstance(settings_without_keys.seed, int)


def test_missing_key_is_named_when_requested(settings_without_keys):
    with pytest.raises(MissingKeyError, match="GROQ_API_KEY"):
        settings_without_keys.require_key("GROQ_API_KEY")


def test_paths_do_not_depend_on_cwd(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    assert get_settings().paths.data_raw == REPO_ROOT / "data" / "raw"
