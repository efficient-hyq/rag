from __future__ import annotations

import unittest
from pathlib import Path

from rag.eval.dataset import load_chunks, load_questions, validate_questions


ROOT = Path(__file__).resolve().parents[1]


QUESTIONS_PATH = ROOT / "eval" / "questions.jsonl"


class EvalDatasetTests(unittest.TestCase):
    def setUp(self) -> None:
        if not QUESTIONS_PATH.exists():
            self.skipTest("尚未生成 eval/questions.jsonl，先运行 scripts/build_eval_questions.py")

    def test_generated_questions_match_current_chunks(self) -> None:
        questions_path = QUESTIONS_PATH
        chunks_path = ROOT / "storage" / "prepared_chunks" / "chunks.jsonl"
        questions = load_questions(questions_path)
        self.assertGreaterEqual(len(questions), 20)
        answerable = [item for item in questions if item["answerable"]]
        spans = {item["span"] for item in answerable}
        self.assertIn("single", spans)
        self.assertIn("multi_chunk", spans)
        self.assertIn("multi_doc", spans)
        multi = [item for item in answerable if item["span"] != "single"]
        self.assertGreaterEqual(len(multi), len(answerable) - len(multi))
        for item in multi:
            id_sets = [set(group["node_ids"]) for group in item["evidence_groups"]]
            for left in range(len(id_sets)):
                for right in range(left + 1, len(id_sets)):
                    self.assertFalse(id_sets[left] & id_sets[right], item["id"])
        if not chunks_path.exists():
            errors = validate_questions(questions)
            self.assertEqual(errors, [])
            return
        errors = validate_questions(questions, load_chunks(chunks_path))
        self.assertEqual(errors, [], "\n".join(errors))

    def test_answerable_evidence_is_not_shared_with_negative_questions(self) -> None:
        questions = load_questions(QUESTIONS_PATH)
        negatives = [item for item in questions if not item["answerable"]]
        self.assertTrue(negatives)
        for item in negatives:
            self.assertEqual(item["evidence"], "")
            self.assertEqual(item["relevant_node_ids"], [])


if __name__ == "__main__":
    unittest.main()
