"""Smoke test: runs app.py page by page with a lightweight stand-in for Streamlit (useful when
Streamlit is not installed) and checks the inference pipeline. Run:  python tests_smoke.py
With real Streamlit installed you do not need this - just run `streamlit run app.py`."""
import sys, types, runpy, contextlib
from unittest.mock import MagicMock

PAGES_TO_TEST = 7


def make_stub(page_idx, submit):
    st = MagicMock(name="streamlit")
    st.session_state = type("SS", (dict,), {"__getattr__": lambda s, k: s[k], "__setattr__": dict.__setitem__})()
    st.cache_resource = lambda *a, **k: (lambda f: f) if not (a and callable(a[0])) else a[0]
    st.cache_data = st.cache_resource
    WIDGETS = ["number_input", "slider", "selectbox", "multiselect", "download_button", "form_submit_button"]
    def columns(spec, **k):
        n = spec if isinstance(spec, int) else len(spec)
        cols = [MagicMock(name=f"col{i}") for i in range(n)]
        for c in cols:                       # widgets placed inside a column behave like st.<widget>
            for w in WIDGETS:
                setattr(c, w, getattr(st, w))
        return cols
    st.columns.side_effect = columns
    st.tabs.side_effect = lambda labels: [MagicMock(name=f"tab{i}") for i in range(len(labels))]
    st.empty.return_value = MagicMock(name="empty")
    pages = ["🏠 Overview", "📊 Data & EDA", "🧪 Predict & Recommend", "📈 Model Evaluation",
             "🔍 Explainability", "🪨 Sandstone Study & Hypotheses", "⚙️ How the Pipeline Works"]
    st.radio.return_value = pages[page_idx]
    st.form_submit_button.return_value = submit
    def number_input(label, *a, **k):
        key = k.get("key"); return st.session_state.get(key, a[2] if len(a) > 2 else 0)
    st.number_input.side_effect = number_input
    st.slider.side_effect = lambda label, *a, **k: st.session_state.get(k.get("key"), 10)
    def selectbox(label, options, *a, **k):
        opts = list(options)
        if k.get("key") and k["key"] in st.session_state: return st.session_state[k["key"]]
        return opts[k.get("index", 0)] if k.get("key") is None else opts[0]
    st.selectbox.side_effect = selectbox
    st.multiselect.side_effect = lambda label, options, default=None, **k: list(options) if default is None else list(default)
    st.download_button.return_value = False
    return st


def run_page(i, submit=False):
    import time as _t
    stub = make_stub(i, submit)
    sys.modules["streamlit"] = stub
    real_sleep = _t.sleep; _t.sleep = lambda s: None
    try:
        runpy.run_path("app.py", run_name="__main__")
    finally:
        _t.sleep = real_sleep
    return stub


if __name__ == "__main__":
    import matplotlib; matplotlib.use("Agg")
    for i in range(PAGES_TO_TEST):
        run_page(i)
        print(f"page {i} rendered without error")
    # prediction page with a submitted form (defaults seeded by the app itself)
    stub = run_page(2, submit=True)
    R = stub.session_state.get("result")
    assert R is not None, "prediction did not run"
    print("prediction OK ->", round(R["res"]["prediction"], 1), "MPa;", R["status"], "| steps:", len(R["trace"]))
    for t in R["trace"]:
        print("  ", t.replace("<b>", "").replace("</b>", "")[:140])
    print("ALL SMOKE TESTS PASSED")
