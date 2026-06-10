from __future__ import annotations
import os

import psycopg
from dotenv import load_dotenv
from flask import Flask, jsonify, request

from agent.loop import answer

load_dotenv()

app = Flask(__name__)


def _conn() -> psycopg.Connection:
    return psycopg.connect(
        host=os.getenv("DB_HOST", "localhost"),
        port=int(os.getenv("DB_PORT", 5432)),
        user=os.getenv("DB_USER", "sage"),
        password=os.getenv("DB_PASS", "sage"),
        dbname=os.getenv("DB_NAME", "sage"),
    )


@app.post("/query")
def query_endpoint():
    body = request.get_json(force=True)
    q = (body.get("query") or "").strip()
    if not q:
        return jsonify({"error": "query is required"}), 400

    conn = _conn()
    try:
        return jsonify(answer(q, conn))
    finally:
        conn.close()


@app.get("/health")
def health():
    return jsonify({"status": "ok"})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
