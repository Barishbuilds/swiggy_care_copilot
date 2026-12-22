import json
import subprocess
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd

from src.predict import predict_batch, predict_one, RISK_THRESHOLD, load_model

ROOT = Path(__file__).resolve().parents[1]
BASE = "http://127.0.0.1:8000"
COMMAND = [sys.executable, "-m", "uvicorn", "app:app", "--host", "127.0.0.1", "--port", "8000"]


def request(path, payload=None):
    body = None if payload is None else json.dumps(payload).encode()
    req = Request(BASE + path, data=body, headers={"Content-Type": "application/json"})
    start = time.perf_counter()
    try:
        with urlopen(req, timeout=120) as response:
            status, result = response.status, json.loads(response.read())
    except HTTPError as exc:
        status, result = exc.code, json.loads(exc.read())
    return status, result, (time.perf_counter() - start) * 1000


def wait_for_server(process):
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError("Local server stopped; check port 8000 and dependencies.")
        try:
            status, result, _ = request("/health")
            if status == 200 and result.get("model_version") == "v2":
                return
        except (URLError, TimeoutError):
            pass
        time.sleep(0.5)
    raise RuntimeError("Server did not start.")


def main():
    orders = pd.read_csv(ROOT / "data/processed/orders_clean.csv")
    assert len(orders) == 4000
    clean = orders.drop(columns=["refund_requested"])
    records = clean.sample(100, random_state=42).to_dict("records")
    assert load_model("v2")["risk_threshold"] == RISK_THRESHOLD
    load_model("v1")

    # Use the actual localhost server, not simulated HTTP responses.
    try:
        request("/health")
    except URLError:
        pass
    else:
        raise RuntimeError("Port 8000 is already serving. Stop that server first.")

    calls = [
        ("/predict-risk", records[0], True),
        ("/predict-risk", records[1], True),
        ("/predict-risk", {**records[0], "promised_eta_min": 0}, False),
        ("/triage", {"text": "My order is very late"}, True),
        ("/triage", {"text": "I received the wrong dish"}, True),
        ("/triage", {"text": "   "}, False),
        ("/ask", {"message": "Order ORD000266 was very late", "session_id": "care-demo"}, True),
        ("/ask", {"message": "Will I get compensation?", "session_id": "care-demo"}, True),
        ("/ask", {"message": "", "session_id": "care-demo"}, False),
    ]
    lines = ["# API request log", "## Start command",
             "```powershell\npython -m uvicorn app:app --host 127.0.0.1 --port 8000\n```"]
    process = subprocess.Popen(COMMAND, cwd=ROOT)
    try:
        wait_for_server(process)
        status, response, ms = request("/health")
        lines.append(f"GET /health: HTTP {status}, {ms:.3f} ms\n\n"
                     + "```json\n" + json.dumps(response, indent=2) + "\n```")
        for path, payload, valid in calls:
            status, response, ms = request(path, payload)
            lines.append(f"## POST {path}\n\nHTTP {status}; {ms:.3f} ms.\n\n"
                         "Request:\n\n```json\n" + json.dumps(payload, indent=2)
                         + "\n```\n\nResponse:\n\n```json\n"
                         + json.dumps(response, indent=2, ensure_ascii=False) + "\n```")
            assert (status == 200 if valid else 400 <= status < 500), (path, response)
            if valid and path == "/predict-risk":
                assert response["threshold"] == RISK_THRESHOLD
                assert response["flag"] == (response["risk_probability"] >= RISK_THRESHOLD)
            elif valid and path == "/triage":
                assert 0 <= response["confidence"] <= 1
                assert response["category"] in {"late_delivery", "wrong_or_missing_item"}
            elif valid and path == "/ask":
                assert all(v in response["answer"] for v in ["ORD000266", "104", "INR 100"])
                assert isinstance(response["trace"], list)
    finally:
        process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()

    # Warm the model, then time 100 individual predictions.
    predict_one(records[0])
    start = time.perf_counter()
    predictions = [predict_one(row) for row in records]
    single_ms = (time.perf_counter() - start) * 1000
    source = ROOT / "data/processed/orders_clean.csv"
    output = ROOT / "data/processed/batch_predictions.csv"
    start = time.perf_counter()
    batch = predict_batch(source, output)
    batch_ms = (time.perf_counter() - start) * 1000
    assert len(batch) == 4000
    selected_ids = [r["order_id"] for r in records[:20]]
    expected = np.asarray(predictions[:20])
    actual = batch.set_index("order_id").loc[selected_ids, "risk_probability"].to_numpy()
    np.testing.assert_allclose(actual, expected, atol=1e-9, rtol=0)
    reread = pd.read_csv(output).set_index("order_id").loc[selected_ids, "risk_probability"].to_numpy()
    np.testing.assert_allclose(reread, expected, atol=1e-6, rtol=0)
    timing = pd.DataFrame([
        {"Mode": "100 real-time calls", "Orders": 100, "Total ms": single_ms,
         "Per order ms": single_ms/100},
        {"Mode": "One batch call", "Orders": 4000, "Total ms": batch_ms,
         "Per order ms": batch_ms/4000}])
    lines.extend(["## Batch versus real-time",
                  timing.to_markdown(index=False, floatfmt=".6f"),
                  f"Mean of 100 predict_one calls: {single_ms/100:.6f} ms. "
                  f"One predict_batch call: {batch_ms:.6f} ms, including CSV I/O. "
                  "The model was warmed before timing.",
                  f"20-order in-memory maximum difference: {np.max(np.abs(actual-expected)):.12g}. "
                  f"CSV maximum difference: {np.max(np.abs(reread-expected)):.12g}.",
                  "Use real-time inference when a customer asks about a single order.  \n"
                  "It gives the risk score without waiting for the nightly batch.  \n"
                  "Use batch inference to prepare a nightly list of risky orders for human review.  \n"
                  "Batching processes all orders together and avoids repeated feature preparation."])
    report = "\n\n".join(lines) + "\n"
    (ROOT / "docs/api_log.md").write_text(report, encoding="utf-8")
    print(report)
    print("Part F API and prediction checks passed.")


if __name__ == "__main__":
    main()
