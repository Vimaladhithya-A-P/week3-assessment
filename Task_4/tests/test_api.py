"""Calls the API in-process and saves the responses to report/api_response.json."""
import json
from pathlib import Path
from fastapi.testclient import TestClient
from app import app

results = []
with TestClient(app) as client:
    for text in ["The product is excellent and arrived on time.", "Terrible support, very disappointed.", "", "   "]:
        r = client.post("/predict", json={"text": text})
        results.append({"text": text, "status": r.status_code, "response": r.json()})
        print(repr(text), r.status_code, r.json() if r.status_code == 200 else "validation error")
assert [x["status"] for x in results] == [200, 200, 422, 422]
out = Path(__file__).parent / "report"; out.mkdir(exist_ok=True)
(out / "api_response.json").write_text(json.dumps(results, indent=2))
