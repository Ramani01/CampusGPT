"""Live HTTP FastAPI verification of Phase 4 -> Critical Reliability Fixes (before vs after)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import chromadb
import requests

CAMPUSGPT_DIR = Path(__file__).resolve().parent.parent
BASE_URL = "http://127.0.0.1:8000"

CASES = [
    {"id": "t01_acad_dyod", "query": "What is the Design Your Own Degree (DYOD) programme at VIT-AP and what options does it offer?", "category": "academic", "document_type": "policy"},
    {"id": "t02_acad_ipr_rev", "query": "What is the revenue sharing ratio between inventors and VIT-AP University for commercialized intellectual property?", "category": None, "document_type": None},
    {"id": "t05_adm_msc_ds", "query": "What are the eligibility criteria and annual tuition fee for M.Sc. Data Science at VIT-AP?", "category": "admission", "document_type": "brochure"},
    {"id": "t13_gen_motto", "query": "What is the official motto of VIT-AP University?", "category": None, "document_type": None},
    {"id": "t14_nomatch_filter", "query": "What is the attendance rule?", "category": "nonexistent_category", "document_type": None},
    {"id": "t15_external_web", "query": "Is tomorrow a public holiday in Andhra Pradesh?", "category": None, "document_type": None},
    {"id": "weak_vitap_mess_fee", "query": "What is the latest 2026 B.Tech Category 1 hostel mess fee structure in INR?", "category": None, "document_type": None},
]


def wait_for_server(timeout_s: float = 120.0) -> None:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            if requests.get(f"{BASE_URL}/api/status", timeout=3).status_code == 200:
                return
        except Exception:
            pass
        time.sleep(1.0)
    raise RuntimeError("Server did not become ready.")


def main() -> int:
    chroma_before = chromadb.PersistentClient(path=str(CAMPUSGPT_DIR / "chroma_db")).get_collection("vitap").count()
    log_path = CAMPUSGPT_DIR / "scripts" / "reliability_verify_server.log"
    out_path = CAMPUSGPT_DIR / "scripts" / "reliability_verify_results.json"

    env = os.environ.copy()
    env.pop("RETRIEVAL_BACKEND", None)
    env.setdefault("HF_HUB_OFFLINE", "1")
    env.setdefault("QDRANT_URL", "http://127.0.0.1:6333")

    log_fh = log_path.open("w", encoding="utf-8")
    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "app:app", "--host", "127.0.0.1", "--port", "8000"],
        cwd=str(CAMPUSGPT_DIR),
        env=env,
        stdout=log_fh,
        stderr=subprocess.STDOUT,
    )
    try:
        wait_for_server()
        results = []
        for c in CASES:
            t0 = time.perf_counter()
            r = requests.post(
                f"{BASE_URL}/api/query",
                json={
                    "query": c["query"],
                    "top_k": 4,
                    "rag_mode": True,
                    "category": c["category"],
                    "document_type": c["document_type"],
                    "enable_hybrid": True,
                    "enable_rerank": True,
                    "enable_rewrite": False,
                },
                timeout=240,
            )
            wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            body = r.json()
            results.append({
                "id": c["id"],
                "status_code": r.status_code,
                "active_model": body.get("active_model"),
                "backend": body.get("backend"),
                "web_fallback_triggered": body.get("web_fallback_triggered"),
                "sources": [x["metadata"].get("source") for x in (body.get("results") or [])],
                "answer": body.get("answer"),
                "timings_ms": body.get("timings_ms"),
                "http_wall_ms": wall_ms,
            })
            print(f"[{c['id']}] status={r.status_code} model={body.get('active_model')} timings={body.get('timings_ms')}", flush=True)

        chroma_after = chromadb.PersistentClient(path=str(CAMPUSGPT_DIR / "chroma_db")).get_collection("vitap").count()
        payload = {"chroma_before": chroma_before, "chroma_after": chroma_after, "results": results}
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return 0
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except Exception:
            proc.kill()
        log_fh.close()


if __name__ == "__main__":
    raise SystemExit(main())
