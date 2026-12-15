import pytest

from authlens.config import REPO_ROOT

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest

APP = str(REPO_ROOT / "app" / "streamlit_app.py")


def test_precomputed_note_and_example_run_without_api():
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    at.selectbox(key="note_pick").select_index(1).run()
    at.button(key="code_go").click().run()
    assert not at.exception
    assert any("Precomputed" in i.value for i in at.info)
    at.selectbox(key="ex_pick").select_index(1).run()
    at.button(key="crit_go").click().run()
    assert not at.exception
    assert any("Needs human review" in m.value for m in at.markdown)
    assert not any("Denied" in m.value for m in at.markdown)


def test_live_limit_message_without_key():
    at = AppTest.from_file(APP, default_timeout=60).run()
    at.session_state["used"] = 5
    at.text_area(key="note_text").set_value("some pasted text").run()
    at.button(key="code_go").click().run()
    assert any("live calls for this session" in w.value for w in at.warning)


def test_results_stay_after_widget_change_and_example_shows_all_verdicts():
    at = AppTest.from_file(APP, default_timeout=60).run()
    at.selectbox(key="ex_pick").select_index(3).run()  # hallux-valgus example
    at.button(key="crit_go").click().run()
    assert any("Likely not met — route to reviewer" in m.value for m in at.markdown)
    verdicts = " ".join(at.dataframe[-1].value["verdict"])
    assert "✅ met" in verdicts and "❌ not met" in verdicts and "❓ insufficient" in verdicts
    # Changing an unrelated widget reruns the script; the results must still be shown.
    at.text_area(key="note_text").set_value("unrelated edit").run()
    assert any("Likely not met — route to reviewer" in m.value for m in at.markdown)
    assert len(at.dataframe) == 1
