from phasetrace.config import ROOT


def test_frontend_assets_exist():
    assert (
        (ROOT / "frontend/index.html").exists()
        and (ROOT / "frontend/app.js").exists()
        and (ROOT / "frontend/style.css").exists()
    )


def test_frontend_escapes_backend_values():
    js = (ROOT / "frontend/app.js").read_text(encoding="utf-8")
    assert "const esc=" in js and "encodeURIComponent" in js


def test_frontend_has_truthful_empty_states():
    html = (ROOT / "frontend/index.html").read_text(encoding="utf-8")
    js = (ROOT / "frontend/app.js").read_text(encoding="utf-8")
    assert (
        "No missions have been recorded yet" in js
        and "Insufficient data" in js
        and "RUNTIME-HEURISTIC-1.0.0" in html
    )


def test_sage_workspace_uses_real_backend_and_three_controlled_scenarios():
    html = (ROOT / "frontend/index.html").read_text(encoding="utf-8")
    css = (ROOT / "frontend/style.css").read_text(encoding="utf-8")
    js = (ROOT / "frontend/app.js").read_text(encoding="utf-8")
    assert all(color in css for color in ("#e7ebe5", "#344740", "#f0f2ed", "#476b5b", "#c96565"))
    assert "sidebar" in html and "side-nav" in html and "Start a mission" in html
    assert html.count('class="scenario" data-demo=') == 3
    assert all(f'data-demo="{task}"' in html for task in ("PYFIX-001", "API-001", "CONFIG-001"))
    assert "'/api/v1/missions/'+encodeURIComponent(id)+'/start'" in js
    assert "RUNTIME-HEURISTIC-1.0.0" in html
    assert "DEMO / CONTROLLED" in js and "No prediction errors are stored" not in js
