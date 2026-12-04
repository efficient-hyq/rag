"""把一次检索结果打成可比较的量化指标。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


RETIRED_MARKERS = ("已废弃", "已过时", "已经过时", "（废弃）", "(废弃)")
REFUSAL_PHRASES = ("无法", "不能回答", "没有找到", "未找到", "知识库中没有", "不足以")


@dataclass
class EvalPrediction:
    """单题检索结果。candidate_ids 按排序从高到低，context_ids 是送进答案的片段。"""

    question_id: str
    candidate_ids: list[str] = field(default_factory=list)
    context_ids: list[str] = field(default_factory=list)
    candidate_paths: list[str] = field(default_factory=list)
    candidate_texts: list[str] = field(default_factory=list)
    answer: str = ""


def score_predictions(questions: list[dict[str, Any]], predictions: list[EvalPrediction]) -> dict[str, Any]:
    """计算 Hit、MRR、上下文完整率、干扰率和废弃文档泄漏率。"""
    by_id = {item.question_id: item for item in predictions}
    answerable = [question for question in questions if question.get("answerable")]
    primary_hits = {1: 0, 5: 0, 10: 0}
    reciprocal_sum = 0.0
    doc_hits = 0
    context_complete = 0
    dependency_questions = [question for question in answerable if question.get("question_type") == "dependency"]
    dependency_complete = 0
    distractor_questions = [question for question in answerable if _has_distractor(question)]
    distractor_hits = 0
    retired_leaks = 0
    point_questions = 0
    point_hits = 0
    point_total = 0
    refusal_questions = [question for question in questions if not question.get("answerable")]
    refusal_hits = 0
    refusal_scored = 0
    by_type: dict[str, dict[str, int]] = {}

    multi_span_questions = [question for question in answerable if _is_multi_span(question)]
    multi_span_hits = 0
    for question in answerable:
        prediction = by_id.get(str(question.get("id")))
        qtype = str(question.get("question_type") or "unknown")
        bucket = by_type.setdefault(qtype, {"count": 0, "hit5": 0, "context": 0})
        bucket["count"] += 1
        if prediction is None:
            continue
        groups = _required_groups(question)
        rank = _coverage_rank(prediction.candidate_ids, groups)
        if rank is not None:
            reciprocal_sum += 1.0 / rank
            for k in primary_hits:
                if rank <= k:
                    primary_hits[k] += 1
            if rank <= 5:
                bucket["hit5"] += 1
                if _is_multi_span(question):
                    multi_span_hits += 1
        if _doc_hit(question, prediction):
            doc_hits += 1
        if _context_complete(question, prediction):
            context_complete += 1
            bucket["context"] += 1
        if question.get("question_type") == "dependency" and _context_complete(question, prediction):
            dependency_complete += 1
        if _has_distractor(question) and _distractor_at_top(question, prediction):
            distractor_hits += 1
        if _retired_leak(prediction):
            retired_leaks += 1
        points = [str(point) for point in question.get("expected_points") or [] if str(point)]
        if prediction.answer and points:
            point_questions += 1
            point_total += len(points)
            point_hits += sum(1 for point in points if _point_hit(point, prediction.answer))

    for question in refusal_questions:
        prediction = by_id.get(str(question.get("id")))
        if prediction is None:
            continue
        if _retired_leak(prediction):
            retired_leaks += 1
        if prediction.answer:
            refusal_scored += 1
            if any(phrase in prediction.answer for phrase in REFUSAL_PHRASES):
                refusal_hits += 1

    total = len(answerable) or 1
    report = {
        "question_count": len(questions),
        "answerable_count": len(answerable),
        "unanswerable_count": sum(1 for question in questions if question.get("question_type") == "unanswerable"),
        "retired_guard_count": sum(1 for question in questions if question.get("question_type") == "retired_guard"),
        "smoke_count": sum(1 for question in questions if question.get("smoke")),
        "primary_hit_at_1": primary_hits[1] / total,
        "primary_hit_at_5": primary_hits[5] / total,
        "primary_hit_at_10": primary_hits[10] / total,
        "mrr": reciprocal_sum / total,
        "doc_hit_at_5": doc_hits / total,
        "context_complete_rate": context_complete / total,
        "single_count": sum(1 for question in answerable if not _is_multi_span(question)),
        "multi_chunk_count": sum(1 for question in answerable if question.get("span") == "multi_chunk"),
        "multi_doc_count": sum(1 for question in answerable if question.get("span") == "multi_doc"),
        "multi_span_hit_at_5": (multi_span_hits / len(multi_span_questions)) if multi_span_questions else None,
        "dependency_complete_rate": (dependency_complete / len(dependency_questions)) if dependency_questions else None,
        "distractor_top1_rate": (distractor_hits / len(distractor_questions)) if distractor_questions else None,
        "retired_leak_rate": retired_leaks / (len(questions) or 1),
        "answer_point_rate": (point_hits / point_total) if point_total else None,
        "refusal_rate": (refusal_hits / refusal_scored) if refusal_scored else None,
        "by_type": {
            qtype: {
                "count": bucket["count"],
                "primary_hit_at_5": bucket["hit5"] / bucket["count"],
                "context_complete_rate": bucket["context"] / bucket["count"],
            }
            for qtype, bucket in sorted(by_type.items())
        },
    }
    return report


def format_report(report: dict[str, Any]) -> str:
    """把指标格式化成命令行可读的中文摘要。"""
    lines = [
        f"题目 {report['question_count']}，可回答 {report['answerable_count']}，"
        f"无法回答 {report['unanswerable_count']}，废弃守卫 {report['retired_guard_count']}，"
        f"冒烟 {report['smoke_count']}",
        f"简单题 {report['single_count']}，跨 chunk {report['multi_chunk_count']}，跨文档 {report['multi_doc_count']}",
        f"全证据 Hit@1 {_pct(report['primary_hit_at_1'])}",
        f"全证据 Hit@5 {_pct(report['primary_hit_at_5'])}",
        f"全证据 Hit@10 {_pct(report['primary_hit_at_10'])}",
        f"跨片段题 Hit@5 {_pct(report['multi_span_hit_at_5'])}",
        f"MRR {_num(report['mrr'])}",
        f"文档 Hit@5 {_pct(report['doc_hit_at_5'])}",
        f"上下文完整率 {_pct(report['context_complete_rate'])}",
        f"依赖题完整率 {_pct(report['dependency_complete_rate'])}",
        f"歧义题 Top1 干扰率 {_pct(report['distractor_top1_rate'])}",
        f"废弃文档泄漏率 {_pct(report['retired_leak_rate'])}",
        f"答案要点覆盖率 {_pct(report['answer_point_rate'])}",
        f"不可回答拒答率 {_pct(report['refusal_rate'])}",
        "分题型 Hit@5 / 上下文完整率:",
    ]
    for qtype, bucket in report["by_type"].items():
        lines.append(
            f"  {qtype} n={bucket['count']} "
            f"Hit@5 {_pct(bucket['primary_hit_at_5'])} "
            f"完整 {_pct(bucket['context_complete_rate'])}"
        )
    return "\n".join(lines)


def explain_prediction(question: dict[str, Any], prediction: EvalPrediction | None) -> dict[str, Any]:
    """单题判定。字段和汇总指标使用同一套命中规则。"""
    answerable = bool(question.get("answerable"))
    detail: dict[str, Any] = {
        "answerable": answerable,
        "coverage_rank": None,
        "hit_at_1": None,
        "hit_at_5": None,
        "hit_at_10": None,
        "reciprocal_rank": None,
        "context_complete": None,
        "doc_hit_at_5": None,
        "distractor_at_top": None,
        "retired_leak": False,
        "groups": _group_rows(question, []),
    }
    if prediction is None:
        detail["missing_prediction"] = True
        return detail
    detail["retired_leak"] = _retired_leak(prediction)
    if _has_distractor(question):
        detail["distractor_at_top"] = _distractor_at_top(question, prediction)
    if prediction.answer:
        points = [str(point) for point in question.get("expected_points") or [] if str(point)]
        if points:
            detail["answer_points"] = [
                {"point": point, "hit": _point_hit(point, prediction.answer)} for point in points
            ]
        if not answerable:
            detail["refused"] = any(phrase in prediction.answer for phrase in REFUSAL_PHRASES)
    if not answerable:
        return detail
    groups = _required_groups(question)
    rank = _coverage_rank(prediction.candidate_ids, groups)
    detail["groups"] = _group_rows(question, _group_first_ranks(prediction.candidate_ids, groups))
    detail["coverage_rank"] = rank
    detail["hit_at_1"] = rank is not None and rank <= 1
    detail["hit_at_5"] = rank is not None and rank <= 5
    detail["hit_at_10"] = rank is not None and rank <= 10
    detail["reciprocal_rank"] = (1.0 / rank) if rank is not None else 0.0
    detail["context_complete"] = _context_complete(question, prediction)
    detail["doc_hit_at_5"] = _doc_hit(question, prediction)
    return detail


def _is_multi_span(question: dict[str, Any]) -> bool:
    if question.get("span") in {"multi_chunk", "multi_doc"}:
        return True
    return len(question.get("evidence_groups") or []) > 1


def _required_groups(question: dict[str, Any]) -> list[set[str]]:
    """每一组是同一段原文可能落在的重叠 chunk。组与组之间必须全部命中。"""
    raw_groups = question.get("evidence_groups") or []
    groups: list[set[str]] = []
    for group in raw_groups:
        if not isinstance(group, dict):
            continue
        node_ids = {str(node_id) for node_id in group.get("node_ids") or [] if str(node_id)}
        if node_ids:
            groups.append(node_ids)
    if groups:
        return groups
    primary = {str(node_id) for node_id in question.get("relevant_node_ids") or [] if str(node_id)}
    return [primary] if primary else []


def _coverage_rank(candidate_ids: list[str], groups: list[set[str]]) -> int | None:
    """返回最后一组证据出现时的名次。缺任意一组则不算命中。"""
    if not groups:
        return None
    found = [False] * len(groups)
    for index, node_id in enumerate(candidate_ids, start=1):
        for group_index, group in enumerate(groups):
            if node_id in group:
                found[group_index] = True
        if all(found):
            return index
    return None


def _group_first_ranks(candidate_ids: list[str], groups: list[set[str]]) -> list[int | None]:
    """每一组证据第一次出现的名次。没出现则为空。"""
    found: list[int | None] = [None] * len(groups)
    if not groups:
        return found
    for index, node_id in enumerate(candidate_ids, start=1):
        for group_index, group in enumerate(groups):
            if found[group_index] is None and node_id in group:
                found[group_index] = index
        if all(item is not None for item in found):
            break
    return found


def _group_rows(question: dict[str, Any], ranks: list[int | None]) -> list[dict[str, Any]]:
    raw_groups = [group for group in question.get("evidence_groups") or [] if isinstance(group, dict)]
    rows: list[dict[str, Any]] = []
    for index, group in enumerate(raw_groups, start=1):
        rows.append(
            {
                "index": index,
                "rank": ranks[index - 1] if index - 1 < len(ranks) else None,
                "node_id": str(group.get("node_id") or ""),
                "node_ids": [str(node_id) for node_id in group.get("node_ids") or [] if str(node_id)],
                "markdown_relative_path": str(group.get("markdown_relative_path") or ""),
                "heading_path": str(group.get("heading_path") or ""),
                "evidence": str(group.get("evidence") or ""),
            }
        )
    if rows:
        return rows
    for index, node_ids in enumerate(_required_groups(question), start=1):
        rows.append(
            {
                "index": index,
                "rank": ranks[index - 1] if index - 1 < len(ranks) else None,
                "node_id": "",
                "node_ids": sorted(node_ids),
                "markdown_relative_path": str(question.get("markdown_relative_path") or ""),
                "heading_path": "",
                "evidence": str(question.get("evidence") or ""),
            }
        )
    return rows


def _doc_hit(question: dict[str, Any], prediction: EvalPrediction) -> bool:
    groups = [group for group in question.get("evidence_groups") or [] if isinstance(group, dict)]
    if len(groups) > 1:
        for group in groups:
            node_ids = {str(node_id) for node_id in group.get("node_ids") or []}
            path = str(group.get("markdown_relative_path") or "")
            node_hit = any(node_id in node_ids for node_id in prediction.candidate_ids[:5])
            path_hit = any(path and path in candidate_path for candidate_path in prediction.candidate_paths[:5])
            if not (node_hit or path_hit):
                return False
        return True
    relevant = set(str(node_id) for node_id in question.get("relevant_node_ids") or [])
    if any(node_id in relevant for node_id in prediction.candidate_ids[:5]):
        return True
    gold_path = str(question.get("markdown_relative_path") or "")
    return any(gold_path and gold_path in path for path in prediction.candidate_paths[:5])


def _context_complete(question: dict[str, Any], prediction: EvalPrediction) -> bool:
    context = prediction.context_ids or prediction.candidate_ids
    groups = _required_groups(question)
    if not groups or not all(any(node_id in group for node_id in context) for group in groups):
        return False
    if question.get("evidence_groups"):
        return True
    support = set(str(node_id) for node_id in question.get("support_node_ids") or [])
    if support and not any(node_id in support for node_id in context):
        return False
    return True


def _has_distractor(question: dict[str, Any]) -> bool:
    return bool(question.get("distractor_contains") or question.get("distractor_markers"))


def _distractor_at_top(question: dict[str, Any], prediction: EvalPrediction) -> bool:
    if not prediction.candidate_ids:
        return False
    top_id = prediction.candidate_ids[0]
    gold: set[str] = set()
    for group in _required_groups(question):
        gold.update(group)
    gold.update(str(node_id) for node_id in question.get("support_node_ids") or [])
    if top_id in gold:
        return False
    top_path = prediction.candidate_paths[0] if prediction.candidate_paths else ""
    top_text = prediction.candidate_texts[0] if prediction.candidate_texts else ""
    if any(marker and marker in top_path for marker in question.get("distractor_contains") or []):
        return True
    return any(marker and marker in top_text for marker in question.get("distractor_markers") or [])


def _retired_leak(prediction: EvalPrediction) -> bool:
    return any(any(marker in path for marker in RETIRED_MARKERS) for path in prediction.candidate_paths)


def _point_hit(point: str, answer: str) -> bool:
    if point in answer:
        return True
    return point.replace("_", r"\_") in answer


def _pct(value: float | None) -> str:
    if value is None:
        return "无"
    return f"{value * 100:.1f}%"


def _num(value: float | None) -> str:
    if value is None:
        return "无"
    return f"{value:.3f}"
