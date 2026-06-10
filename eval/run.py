"""
Three-arm ablation: dense_only vs hybrid_single vs hybrid_agentic.

Usage:
    python -m eval.run
    python -m eval.run --out results/ --arms all
    python -m eval.run --arms dense_only,hybrid_single
"""
from __future__ import annotations
import argparse
import csv
import json
import os
import sys
from datetime import datetime
from pathlib import Path

import psycopg
from dotenv import load_dotenv

from eval.arms import dense_only, hybrid_single, hybrid_agentic
from eval.metrics import rouge_l, source_recall

load_dotenv()

ARMS = {
    "dense_only": dense_only,
    "hybrid_single": hybrid_single,
    "hybrid_agentic": hybrid_agentic,
}

_DATASET_PATH = Path(__file__).parent / "dataset.json"


def _conn() -> psycopg.Connection:
    return psycopg.connect(
        host=os.getenv("DB_HOST", "localhost"),
        port=int(os.getenv("DB_PORT", 5432)),
        user=os.getenv("DB_USER", "sage"),
        password=os.getenv("DB_PASS", "sage"),
        dbname=os.getenv("DB_NAME", "sage"),
    )


def _run_arm(
    name: str,
    fn,
    dataset: list[dict],
    conn: psycopg.Connection,
) -> list[dict]:
    results = []
    for item in dataset:
        qid = item["id"]
        question = item["question"]
        print(f"  [{name}] Q{qid + 1:02d}: {question[:65]}...")
        try:
            pred = fn(question, conn)
            sr = source_recall(pred["sources"], item["expected_source"])
            rl = rouge_l(pred["answer"], item["reference_answer"])
        except Exception as exc:
            print(f"    ERROR: {exc}")
            pred = {
                "answer": "",
                "sources": [],
                "reformulated_query": None,
                "chunks_used": 0,
            }
            sr = 0.0
            rl = 0.0

        results.append({
            "arm": name,
            "question_id": qid,
            "question": question,
            "expected_source": item["expected_source"],
            "reference_answer": item["reference_answer"],
            "predicted_answer": pred["answer"],
            "predicted_sources": pred["sources"],
            "source_recall": sr,
            "rouge_l": rl,
            "reformulated_query": pred.get("reformulated_query"),
            "chunks_used": pred.get("chunks_used", 0),
        })
    return results


def _print_summary(summary_rows: list[dict]) -> None:
    print()
    print("=" * 64)
    print(f"{'Arm':<20} {'Source Recall':>14} {'ROUGE-L':>10} {'Reformulated':>13}")
    print("-" * 64)
    for row in summary_rows:
        ref = f"{row['n_reformulated']}/{row['n_questions']}"
        print(
            f"{row['arm']:<20} "
            f"{row['avg_source_recall']:>14.4f} "
            f"{row['avg_rouge_l']:>10.4f} "
            f"{ref:>13}"
        )
    print("=" * 64)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Sage eval ablation")
    parser.add_argument("--out", default="results", help="Output directory (default: results/)")
    parser.add_argument(
        "--arms",
        default="all",
        help="Comma-separated arms to run, or 'all' (default: all)",
    )
    args = parser.parse_args()

    out_dir = Path(args.out)
    raw_dir = out_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    with open(_DATASET_PATH) as f:
        dataset = json.load(f)
    print(f"Loaded {len(dataset)} questions from {_DATASET_PATH}")

    if args.arms == "all":
        arms_to_run = list(ARMS.keys())
    else:
        arms_to_run = [a.strip() for a in args.arms.split(",")]
        unknown = [a for a in arms_to_run if a not in ARMS]
        if unknown:
            print(f"Unknown arms: {unknown}. Valid: {list(ARMS.keys())}")
            sys.exit(1)

    conn = _conn()
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    all_results: list[dict] = []

    for arm_name in arms_to_run:
        print(f"\nRunning arm: {arm_name}")
        results = _run_arm(arm_name, ARMS[arm_name], dataset, conn)
        all_results.extend(results)

        raw_path = raw_dir / f"{arm_name}_{ts}.jsonl"
        with open(raw_path, "w", encoding="utf-8") as f:
            for r in results:
                f.write(json.dumps(r) + "\n")
        print(f"  Saved {len(results)} rows -> {raw_path}")

    conn.close()

    summary_rows = []
    for arm_name in arms_to_run:
        arm_results = [r for r in all_results if r["arm"] == arm_name]
        if not arm_results:
            continue
        n = len(arm_results)
        summary_rows.append({
            "arm": arm_name,
            "n_questions": n,
            "avg_source_recall": round(sum(r["source_recall"] for r in arm_results) / n, 4),
            "avg_rouge_l": round(sum(r["rouge_l"] for r in arm_results) / n, 4),
            "n_reformulated": sum(1 for r in arm_results if r["reformulated_query"] is not None),
        })

    summary_path = out_dir / "summary.csv"
    fieldnames = ["arm", "n_questions", "avg_source_recall", "avg_rouge_l", "n_reformulated"]
    with open(summary_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(summary_rows)

    print(f"\nSummary saved -> {summary_path}")
    _print_summary(summary_rows)


if __name__ == "__main__":
    main()
