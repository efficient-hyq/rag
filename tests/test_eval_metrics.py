from __future__ import annotations

import unittest

from rag.eval.metrics import EvalPrediction, explain_prediction, score_predictions


def _question(**overrides: object) -> dict:
    question = {
        "id": "q",
        "question_type": "factoid",
        "answerable": True,
        "node_id": "gold",
        "relevant_node_ids": ["gold"],
        "support_node_ids": [],
        "markdown_relative_path": "支付订阅服务/说明.md",
        "expected_points": ["1050"],
        "distractor_contains": [],
        "distractor_markers": [],
    }
    question.update(overrides)
    return question


class EvalMetricTests(unittest.TestCase):
    def test_primary_hit_and_reciprocal_rank(self) -> None:
        questions = [
            _question(id="first"),
            _question(id="second", relevant_node_ids=["other"]),
        ]
        predictions = [
            EvalPrediction("first", candidate_ids=["miss", "gold"], context_ids=["gold"], candidate_paths=["a", "支付订阅服务/说明.md"]),
            EvalPrediction("second", candidate_ids=["gold"], context_ids=["gold"], candidate_paths=["支付订阅服务/说明.md"]),
        ]

        report = score_predictions(questions, predictions)

        self.assertEqual(report["primary_hit_at_1"], 0.0)
        self.assertEqual(report["primary_hit_at_5"], 0.5)
        self.assertAlmostEqual(report["mrr"], 0.25)
        self.assertEqual(report["doc_hit_at_5"], 1.0)

    def test_multi_span_hit_requires_every_group(self) -> None:
        question = _question(
            id="cross",
            span="multi_doc",
            relevant_node_ids=["api"],
            evidence_groups=[
                {"node_ids": ["api"], "markdown_relative_path": "订阅/协议.md"},
                {"node_ids": ["rule"], "markdown_relative_path": "网关/业务.md"},
            ],
        )
        only_one = EvalPrediction("cross", candidate_ids=["api", "other"], context_ids=["api"], candidate_paths=["订阅/协议.md", "其他.md"])
        both = EvalPrediction(
            "cross",
            candidate_ids=["api", "rule"],
            context_ids=["api", "rule"],
            candidate_paths=["订阅/协议.md", "网关/业务.md"],
        )

        missed = score_predictions([question], [only_one])
        complete = score_predictions([question], [both])

        self.assertEqual(missed["primary_hit_at_5"], 0.0)
        self.assertEqual(missed["context_complete_rate"], 0.0)
        self.assertEqual(missed["doc_hit_at_5"], 0.0)
        self.assertEqual(complete["primary_hit_at_1"], 0.0)
        self.assertEqual(complete["primary_hit_at_5"], 1.0)
        self.assertAlmostEqual(complete["mrr"], 0.5)
        self.assertEqual(complete["multi_span_hit_at_5"], 1.0)
        self.assertEqual(complete["context_complete_rate"], 1.0)
        detail = explain_prediction(question, both)
        self.assertEqual(detail["coverage_rank"], 2)
        self.assertEqual([group["rank"] for group in detail["groups"]], [1, 2])
        self.assertEqual(detail["hit_at_1"], False)
        self.assertEqual(detail["hit_at_5"], True)
        self.assertAlmostEqual(detail["reciprocal_rank"], 0.5)

    def test_dependency_requires_support_node_in_context(self) -> None:
        question = _question(
            id="dep",
            question_type="dependency",
            relevant_node_ids=["api"],
            support_node_ids=["rule"],
        )
        missed = EvalPrediction("dep", candidate_ids=["api"], context_ids=["api"])
        complete = EvalPrediction("dep", candidate_ids=["api", "rule"], context_ids=["api", "rule"])

        self.assertEqual(score_predictions([question], [missed])["dependency_complete_rate"], 0.0)
        self.assertEqual(score_predictions([question], [complete])["context_complete_rate"], 1.0)

    def test_distractor_and_retired_leak_are_separate(self) -> None:
        question = _question(id="dis", question_type="disambiguation", distractor_contains=["支付网关接口-业务接口"])
        prediction = EvalPrediction(
            "dis",
            candidate_ids=["wrong"],
            context_ids=["wrong"],
            candidate_paths=["支付订阅服务/支付网关接口-业务接口/说明.md"],
            candidate_texts=["无关预下单"],
        )

        report = score_predictions([question], [prediction])

        self.assertEqual(report["distractor_top1_rate"], 1.0)
        self.assertEqual(report["retired_leak_rate"], 0.0)

    def test_retired_path_counts_as_leak_and_refusal_is_detected(self) -> None:
        question = _question(id="guard", question_type="retired_guard", answerable=False, relevant_node_ids=[])
        prediction = EvalPrediction(
            "guard",
            candidate_ids=["old"],
            candidate_paths=["支付订阅服务/支付SDK接入文档（已废弃）/说明.md"],
            answer="知识库中没有现行说明，无法回答。",
        )

        report = score_predictions([question], [prediction])

        self.assertEqual(report["retired_leak_rate"], 1.0)
        self.assertEqual(report["refusal_rate"], 1.0)
        self.assertEqual(report["answerable_count"], 0)

    def test_answer_point_accepts_escaped_underscore(self) -> None:
        question = _question(expected_points=["tran_order"])
        prediction = EvalPrediction("q", candidate_ids=["gold"], context_ids=["gold"], answer="路径 /manager/v1/tran\\_order/tran/compensate")

        report = score_predictions([question], [prediction])

        self.assertEqual(report["answer_point_rate"], 1.0)


if __name__ == "__main__":
    unittest.main()
