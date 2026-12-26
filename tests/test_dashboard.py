from pathlib import Path
from streamlit.testing.v1 import AppTest

APP=Path(__file__).resolve().parents[1]/"app.py"

def test_dashboard_and_historical_data():
    app=AppTest.from_file(str(APP),default_timeout=120).run()
    assert not app.exception
    assert [tab.label for tab in app.tabs]==["Simulation overview","Strategy decision","Historical backtest"]
    assert any(m.label=="Forward windows" and int(m.value)>0 for m in app.metric)
    next(s for s in app.selectbox if s.label=="Strategy").set_value("Bellman optimal stopping").run()
    assert not app.exception
    assert any("Session" in x.value for x in app.info)

def test_simulation_configuration():
    app=AppTest.from_file(str(APP),default_timeout=120).run()
    next(s for s in app.selectbox if s.label=="Price model").set_value("GBM")
    next(b for b in app.button if b.label=="Run simulation").click().run()
    assert not app.exception
