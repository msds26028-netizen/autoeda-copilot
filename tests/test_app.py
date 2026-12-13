"""End-to-end test of the Streamlit UI using Streamlit's AppTest."""
from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).parents[1] / "app.py")


def test_app_loads_and_trains():
    at = AppTest.from_file(APP, default_timeout=180)
    at.run()
    assert not at.exception
    assert at.metric[0].value == "1,525"
    train = [b for b in at.button if b.label == "Train baseline models"][0]
    train.click().run()
    assert not at.exception
    assert any("best model" in s.value for s in at.success)
    gen = [b for b in at.button if b.label == "Generate insights"][0]
    gen.click().run()
    assert not at.exception
    assert any("Best model" in m.value for m in at.markdown)


def test_app_other_samples():
    for name in ["Breast cancer (classification)", "Diabetes progression (regression)"]:
        at = AppTest.from_file(APP, default_timeout=180)
        at.run()
        at.sidebar.selectbox[0].set_value(name).run()
        assert not at.exception
