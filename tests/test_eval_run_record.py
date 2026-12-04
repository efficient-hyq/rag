from __future__ import annotations

import json
import unittest
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory

from rag.eval.metrics import EvalPrediction, score_predictions
from rag.eval.run_record import build_run_document, default_run_path, slim_stages


class EvalRunRecordTests(unittest.TestCase):
    def test_default_path_uses_timestamp_and_avoids_collision(self) -> None:
        with TemporaryDirectory() as temp:
            root = Path(temp)
            now = datetime(2026, 12, 4, 15, 40, 12)
            first = default_run_path(root, "retrieve", now)
            first.write_text("{}", encoding="utf-8")
            second = default_run_path(root, "retrieve", now)

            self.assertEqual(first.name, "20261204-154012-retrieve.json")
            self.assertEqual(second.name, "20261204-154012-retrieve-2.json")
            self.assertEqual(first.parent, root / "eval" / "runs")

    def test_document_keeps_question_version_scores_and_stage_snapshot(self) -> None:
        with TemporaryDirectory() as temp:
            root = Path(temp)
            questions_path = root / "questions.jsonl"
            question = {
                "id": "q1",
                "question": "回调地址在哪",
                "question_type": "factoid",
                "span": "single",
                "answerable": True,
                "smoke": True,
                "schema_version": "eval_question_v2",
                "evidence_groups": [
                    {
                        "node_id": "gold",
                        "node_ids": ["gold"],
                        "markdown_relative_path": "订阅/回调.md",
                        "heading_path": "回调",
                        "evidence": "回调地址",
                    }
                ],
            }
            questions_path.write_text(json.dumps(question, ensure_ascii=False) + "\n", encoding="utf-8")
            prediction = EvalPrediction(
                "q1",
                candidate_ids=["other", "gold"],
                context_ids=["gold"],
                candidate_paths=["其他.md", "订阅/回调.md"],
                candidate_texts=["无关", "回调地址"],
            )
            trace = [
                {
                    "stage": "规则粗排",
                    "candidates": [
                        {
                            "rank": 1,
                            "node_id": "other",
                            "final_score": 0.2,
                            "text": "无关正文",
                            "markdown_relative_path": "其他.md",
                            "heading_path": "",
                            "archive_path": "",
                            "file_name": "其他.md",
                            "hits": [],
                        },
                        {
                            "rank": 2,
                            "node_id": "gold",
                            "final_score": 0.1,
                            "text": "回调地址全文",
                            "markdown_relative_path": "订阅/回调.md",
                            "heading_path": "回调",
                            "archive_path": "",
                            "file_name": "回调.md",
                            "hits": [{"node_id": "gold", "route": "bm25", "rank": 1, "raw_score": 1.0}],
                        },
                    ],
                }
            ]
            questions = [question]
            document = build_run_document(
                created_at="2026-12-04T15:40:12",
                mode="snippet",
                top_k=10,
                questions_path=questions_path,
                questions=questions,
                predictions=[prediction],
                traces=[trace],
                report=score_predictions(questions, [prediction]),
                chunks_path=None,
                chunk_count=None,
                corpus_snapshot={"chunk_count": 3, "schema_version": "eval_question_v2"},
                index={"final_index_dir": "storage/published_index-demo", "manifest": None, "retrieval": {}},
            )

            saved = document["questions"][0]
            gold = saved["stages"][0]["candidates"][1]
            self.assertEqual(document["run"]["questions_schema_version"], "eval_question_v2")
            self.assertEqual(len(document["run"]["questions_sha256"]), 64)
            self.assertEqual(document["run"]["question_ids"], ["q1"])
            self.assertEqual(document["run"]["corpus_snapshot"]["chunk_count"], 3)
            self.assertEqual(document["report"]["primary_hit_at_5"], 1.0)
            self.assertEqual(document["coverage_rank_histogram"], {"2": 1})
            self.assertEqual(saved["judgment"]["coverage_rank"], 2)
            self.assertNotIn("evidence", saved["judgment"]["groups"][0])
            self.assertNotIn("nodes", saved)
            self.assertNotIn("text", gold)
            self.assertEqual(gold["gold"], [1])
            self.assertEqual(gold["score"], 0.1)
            self.assertEqual(gold["routes"], "bm25:1")

    def test_stage_keeps_head_and_late_gold_only(self) -> None:
        candidates = [
            {"rank": index, "node_id": f"n{index}", "final_score": 1.0, "markdown_relative_path": "a.md"}
            for index in range(1, 13)
        ]
        candidates[11]["node_id"] = "gold"
        slimmed = slim_stages([{"stage": "精排", "candidates": candidates}], {"gold": [2]})

        kept = [item["node_id"] for item in slimmed[0]["candidates"]]
        self.assertEqual(kept, [f"n{index}" for index in range(1, 9)] + ["gold"])
        self.assertEqual(slimmed[0]["candidates"][-1]["rank"], 12)
        self.assertEqual(slimmed[0]["candidates"][-1]["gold"], [2])


if __name__ == "__main__":
    unittest.main()
