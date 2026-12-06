"""Learning-journey website: lesson content rules, live source extraction and the API.

Content tests run anywhere; API tests that need trained runs / processed data skip when they are absent.
"""
from __future__ import annotations

import textwrap
from pathlib import Path

import pytest

from server import content as content_mod
from server.content import load_content, validate_page, visual_names
from server.source import SourceError, extract_source

ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------- content
def test_all_shipped_content_is_valid():
    rep = load_content()
    assert rep.errors == [], rep.errors
    assert rep.warnings == [], rep.warnings
    ids = [p.id for p in rep.pages]
    assert len(ids) == len(set(ids))
    for required in ("machine-learning", "snn", "federated-learning", "maths-snn", "whatif-missing-sensors",
                     "advanced-experiment"):
        assert required in ids


def test_journey_order_is_beginner_intermediate_advanced():
    sections = [p.section for p in load_content().pages]
    rank = {"beginner": 0, "intermediate": 1, "advanced": 2}
    assert sections == sorted(sections, key=rank.get)


def test_plugin_lessons_are_discovered():
    pages = {p.id: p for p in load_content().pages}
    assert pages["snn"].model == "snn" and pages["maths-snn"].model == "snn"
    assert pages["cnn_lstm"].model == "cnn_lstm"


def test_registry_lists_visuals():
    names = visual_names()
    assert {"snn-neuron", "cnn-kernel", "fl-privacy", "live-inference", "config-builder"} <= names


def _page(**kw):
    base = {"id": "x", "section": "beginner", "group": "G", "order": 1, "title": "T",
            "blocks": [{"type": "text", "md": "hi"}]}
    base.update(kw)
    return base


def test_validation_catches_mistakes():
    v = visual_names()
    sections = {"beginner", "intermediate", "advanced"}
    assert validate_page(_page(), sections, v) == []
    assert any("missing required field" in e for e in validate_page({"id": "x"}, sections, v))
    assert any("section" in e for e in validate_page(_page(section="expert"), sections, v))
    assert any("unknown visual" in e for e in validate_page(_page(blocks=[{"type": "visual", "name": "nope"}]), sections, v))
    bad_code = [{"type": "formula", "tex": "x", "code": [{"path": "src/models/base.py", "symbol": "Nope"}]}]
    assert any("not found" in e for e in validate_page(_page(blocks=bad_code), sections, v))
    # an unquoted ': ' in a list item turns it into a mapping - must be reported
    assert any("not plain text" in e for e in validate_page(_page(blocks=[{"type": "pros_cons", "pros": [{"a": "b"}]}]), sections, v))
    # an unquoted comma inside a YAML flow mapping produces an extra key - must be reported
    split = [{"type": "visual", "name": "cnn-kernel", "tour": [{"text": "a", "b": None}]}]
    assert any("unexpected key" in e for e in validate_page(_page(blocks=split), sections, v))


def test_extra_plugin_dir_lesson_is_picked_up(tmp_path, monkeypatch):
    folder = tmp_path / "plugins" / "demo"
    folder.mkdir(parents=True)
    (folder / "lesson.yaml").write_text(textwrap.dedent("""
        pages:
          - section: beginner
            group: Models
            order: 99
            title: Demo model
            blocks: [{type: text, md: hello}]
    """), encoding="utf-8")
    monkeypatch.setenv("HAR_EXTRA_PLUGIN_DIRS", str(tmp_path / "plugins"))
    pages = {p.id: p for p in load_content().pages}
    assert "demo-beginner" in pages and pages["demo-beginner"].model == "demo"


def test_broken_page_is_reported_not_fatal(tmp_path, monkeypatch):
    cdir = tmp_path / "content" / "beginner"
    cdir.mkdir(parents=True)
    (cdir / "bad.yaml").write_text("id: bad\nsection: beginner\n", encoding="utf-8")
    (cdir / "good.yaml").write_text("id: good\nsection: beginner\ngroup: G\norder: 1\ntitle: Good\n"
                                    "blocks: [{type: text, md: ok}]\n", encoding="utf-8")
    monkeypatch.setattr(content_mod, "CONTENT_DIR", tmp_path / "content")
    rep = load_content()
    assert "good" in [p.id for p in rep.pages]
    assert any(e["page"] == "bad" for e in rep.errors)


# ---------------------------------------------------------------- source extraction
def test_extract_python_method():
    s = extract_source("src/models/plugins/snn/plugin.py", "SNN._run")
    assert s["code"].lstrip().startswith("def _run") and s["start_line"] > 1


def test_extract_ts_region_and_whole_file():
    whole = extract_source("web/src/visuals/registry.ts")
    assert "VISUALS" in whole["code"]


@pytest.mark.parametrize("path", ["../outside.py", "data/raw/data.parquet", "artifacts/runs/x/config.json",
                                  "src/models/registry.pyc"])
def test_source_refuses_unsafe_paths(path):
    with pytest.raises(SourceError):
        extract_source(path)


# ---------------------------------------------------------------- API
@pytest.fixture(scope="module")
def client():
    from fastapi.testclient import TestClient
    from server.main import app
    return TestClient(app)


def test_api_content_endpoints(client):
    j = client.get("/api/journey").json()
    assert [s["id"] for s in j["sections"]] == ["beginner", "intermediate", "advanced"]
    assert client.get("/api/pages/snn").json()["title"].startswith("Spiking")
    assert client.get("/api/pages/does-not-exist").status_code == 404
    assert client.get("/api/source", params={"path": "src/models/base.py", "symbol": "HARModelPlugin"}).status_code == 200
    assert client.get("/api/source", params={"path": "../secret.py"}).status_code == 404
    assert client.get("/api/site").json()["title"]


def test_api_models_and_command(client):
    models = {m["id"]: m for m in client.get("/api/models").json()}
    assert models["snn"]["status"] == "ok" and "beta" in models["snn"]["hparams"]
    base = client.post("/api/command", json={"model": "snn"}).json()
    assert base["command"].startswith("python train_centralized.py --model snn") and base["variant"] == "standard"
    hp = client.post("/api/command", json={"model": "snn", "hparams": {"beta": 0.9}}).json()
    assert "--hp beta=0.9" in hp["command"] and hp["variant"].startswith("hp")
    lr = client.post("/api/command", json={"model": "snn", "lr": 0.003}).json()
    assert "--variant custom" in lr["command"]          # never collides with the standard run id
    fp = client.post("/api/command", json={"model": "cnn_lstm", "method": "fedprox", "clients": 10}).json()
    assert "train_federated.py" in fp["command"] and "--mu" in fp["command"] and fp["variant"] == "standard"
    assert client.post("/api/command", json={"model": "snn", "hparams": {"nope": 1}}).status_code == 400


def test_api_data_endpoints(client):
    runs = client.get("/api/runs").json()
    if not runs:
        pytest.skip("no trained runs")
    assert client.get("/api/results").status_code == 200
    rid = runs[0]["run_id"]
    assert client.get(f"/api/runs/{rid}/history").status_code == 200
    assert client.get("/api/runs/..%2Fx/history").status_code in (400, 404)
    w = client.get("/api/windows")
    if w.status_code != 200:
        pytest.skip("no processed windows")
    idx = w.json()["subjects"][0]["activities"]
    first = next(iter(idx.values()))[0]
    r = client.post("/api/infer", json={"run_id": rid, "idx": first, "available": ["watch_acc"]}).json()
    assert abs(sum(r["probs"]) - 1) < 1e-4 and 0 <= r["pred"] < 7
