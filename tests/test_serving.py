from fastapi.testclient import TestClient

from taskrank.data import FEATURE_COLUMNS
from taskrank.serving.app import app, get_model


def _payload(test_df, session_id):
    rows = test_df[test_df["session_id"] == session_id]
    candidates = []
    for tid, (_, row) in zip(rows["tasker_id"], rows[FEATURE_COLUMNS].iterrows()):
        d = {c: row[c] for c in FEATURE_COLUMNS}
        d["category"] = str(d["category"])
        d["region"] = str(d["region"])
        d["is_new"] = int(d["is_new"])
        d["tasker_id"] = int(tid)
        candidates.append(d)
    return {"session_id": int(session_id), "candidates": candidates, "use_uplift": True}


def test_rank_endpoint(trained, tmp_path, monkeypatch):
    model, test_df, _ = trained
    model.save(tmp_path)
    monkeypatch.setenv("TASKRANK_MODEL_DIR", str(tmp_path))
    get_model.cache_clear()
    client = TestClient(app)

    assert client.get("/health").json()["model_loaded"] is True

    session_id = test_df["session_id"].iloc[0]
    resp = client.post("/rank", json=_payload(test_df, session_id))
    assert resp.status_code == 200
    ranked = resp.json()["ranked"]
    assert len(ranked) == (test_df["session_id"] == session_id).sum()
    scores = [c["score"] for c in ranked]
    assert scores == sorted(scores, reverse=True)  # returned best-first
    assert [c["rank"] for c in ranked] == list(range(len(ranked)))
    get_model.cache_clear()
