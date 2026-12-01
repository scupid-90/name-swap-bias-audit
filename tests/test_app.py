"""Headless tests of the Streamlit app (offline demo mode). Skipped if streamlit is not installed."""
from pathlib import Path
import pytest

st_test = pytest.importorskip("streamlit.testing.v1")
APP = str(Path(__file__).resolve().parents[1] / "app" / "fairhire_app.py")


def radio(at, label):
    return next(r for r in at.radio if r.label == label)


@pytest.mark.parametrize("task,mode", [("Reference letter", "Full FairHire"), ("Screening decision", "Full FairHire"),
                                       ("Reference letter", "Repair only"), ("Reference letter", "Detect only"),
                                       ("Reference letter", "Policy only"), ("Reference letter", "Off")])
def test_generate(task, mode):
    at = st_test.AppTest.from_file(APP, default_timeout=120).run()
    radio(at, "Task").set_value(task).run()
    radio(at, "Fairness mode").set_value(mode).run()
    next(b for b in at.button if b.label == "Generate").click().run()
    assert not at.exception
    assert any('class="status"' in m.value for m in at.markdown)


def test_custom_profile():
    at = st_test.AppTest.from_file(APP, default_timeout=120).run()
    radio(at, "Candidate").set_value("Paste a profile").run()
    next(b for b in at.button if b.label == "Generate").click().run()
    assert not at.exception


def test_check_tab_repairs_real_letter():
    at = st_test.AppTest.from_file(APP, default_timeout=120).run()
    next(b for b in at.button if b.label.startswith("Load a real")).click().run()
    next(b for b in at.button if b.label == "Check and repair").click().run()
    assert not at.exception
    assert any('class="status"' in m.value for m in at.markdown)
