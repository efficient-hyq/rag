"""组装一次评测运行的落盘记录，并给出默认的时间戳文件名。"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime
from pathlib import Path
from typing import Any

from rag.eval.metrics import EvalPrediction, explain_prediction


# 每个阶段落盘的候选上限。排在这之后的正确证据仍会单独保留。
STAGE_KEEP = 8
_STAGE_FIELDS = (
    "hit_count",
    "candidate_count",
    "dropped_retired",
    "enabled",
    "need_dependency_recall",
    "intent_type",
    "confidence",
    "reason",
    "seed_count",
    "added_count",
    "missing_count",
    "truncated_count",
    "llm_scored_count",
    "regular_top_n",
    "forced_dependency_count",
    "context_limit",
    "top_k",
)


def default_run_path(root: Path, mode: str, now: datetime | None = None) -> Path:
    """返回 eval/runs/<本地时间戳>-<模式>.json。同一秒重跑时追加序号。"""
    stamp = (now or datetime.now()).strftime("%Y%m%d-%H%M%S")
    directory = root / "eval" / "runs"
    directory.mkdir(parents=True, exist_ok=True)
    candidate = directory / f"{stamp}-{mode}.json"
    serial = 2
    while candidate.exists():
        candidate = directory / f"{stamp}-{mode}-{serial}.json"
        serial += 1
    return candidate


def build_run_document(
    *,
    created_at: str,
    mode: str,
    top_k: int | None,
    questions_path: Path,
    questions: list[dict[str, Any]],
    predictions: list[EvalPrediction],
    traces: list[list[dict[str, Any]]],
    report: dict[str, Any],
    chunks_path: Path | None,
    chunk_count: int | None,
    corpus_snapshot: dict[str, Any] | None,
    index: dict[str, Any],
) -> dict[str, Any]:
    """汇总指标、题目版本和每题的精简阶段快照。不写正文。"""
    by_id = {item.question_id: (item, trace) for item, trace in zip(predictions, traces)}
    details: list[dict[str, Any]] = []
    for question in questions:
        prediction, trace = by_id.get(str(question.get("id")), (None, []))
        gold = _gold_map(question)
        details.append(
            {
                "id": str(question.get("id") or ""),
                "question": str(question.get("question") or ""),
                "question_type": str(question.get("question_type") or ""),
                "span": str(question.get("span") or ""),
                "answerable": bool(question.get("answerable")),
                "smoke": bool(question.get("smoke")),
                "context_ids": list(prediction.context_ids) if prediction is not None else [],
                "judgment": _slim_judgment(explain_prediction(question, prediction)),
                "stages": slim_stages(trace, gold),
            }
        )
    versions = sorted({str(question.get("schema_version") or "") for question in questions})
    return {
        "run": {
            "created_at": created_at,
            "mode": mode,
            "top_k": top_k,
            "questions_path": str(questions_path),
            "questions_sha256": file_sha256(questions_path),
            "questions_schema_version": versions[0] if len(versions) == 1 else versions,
            "schema_versions": versions,
            "question_count": len(questions),
            "question_ids": [str(question.get("id") or "") for question in questions],
            "chunks_path": str(chunks_path) if chunks_path is not None else None,
            "chunks_sha256": file_sha256(chunks_path) if chunks_path is not None else None,
            "chunk_count": chunk_count,
            "corpus_snapshot": corpus_snapshot,
            "index": index,
        },
        "report": report,
        "coverage_rank_histogram": coverage_rank_histogram(details),
        "questions": details,
    }


def load_corpus_snapshot(questions_path: Path) -> dict[str, Any] | None:
    """读取题目旁边的语料快照。文件缺失或损坏时返回空，不中断评测。"""
    path = questions_path.parent / "corpus_snapshot.json"
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, dict) else None


def read_index_manifest(final_index_dir: Path) -> dict[str, Any] | None:
    """读取最终索引上一层的发布清单，只保留版本相关字段。"""
    path = final_index_dir.parent / "manifest.json"
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(payload, dict):
        return None
    keys = ("schema_version", "final_index_dir", "embedding_model", "published_at")
    return {key: payload.get(key) for key in keys}


def retrieval_settings(retriever: Any) -> dict[str, Any]:
    """抄下这次实际使用的召回参数，便于和另一次运行对照。"""
    names = (
        "content_top_k",
        "summary_top_k",
        "bm25_top_k",
        "rewrite_content_top_k",
        "rewrite_summary_top_k",
        "rewrite_bm25_top_k",
        "neighbor_enabled",
        "neighbor_radius",
        "center_top_k",
        "final_top_n",
        "dependency_enabled",
        "dependency_seed_score_ratio",
        "dependency_max_seeds",
        "dependency_seed_capability_weight",
        "dependency_min_confidence",
        "dependency_per_seed_limit",
        "dependency_total_limit",
        "dependency_max_forced_dependencies",
        "dependency_vector_enabled",
    )
    settings: dict[str, Any] = {}
    for name in names:
        if not hasattr(retriever, name):
            continue
        value = getattr(retriever, name)
        if value is None or isinstance(value, (str, int, float, bool)):
            settings[name] = value
    rewriter = getattr(retriever, "query_rewriter", None)
    if rewriter is not None:
        settings["rewrite_enabled"] = bool(getattr(rewriter, "enabled", False))
        model = getattr(rewriter, "model", None)
        if isinstance(model, str):
            settings["rewrite_model"] = model
    reranker = getattr(retriever, "reranker", None)
    if reranker is not None:
        settings["llm_rerank_enabled"] = bool(getattr(reranker, "llm_enabled", False))
        llm_top_n = getattr(reranker, "llm_top_n", None)
        if isinstance(llm_top_n, int):
            settings["llm_top_n"] = llm_top_n
        llm_reranker = getattr(reranker, "llm_reranker", None)
        rerank_model = getattr(llm_reranker, "model", None) if llm_reranker is not None else None
        if isinstance(rerank_model, str):
            settings["rerank_model"] = rerank_model
    return settings


def slim_stages(stages: list[dict[str, Any]], gold: dict[str, list[int]]) -> list[dict[str, Any]]:
    """每个阶段只留摘要、前若干条和落在后面的正确证据。"""
    slimmed: list[dict[str, Any]] = []
    for stage in stages:
        item: dict[str, Any] = {"stage": stage.get("stage")}
        for key in _STAGE_FIELDS:
            if key in stage:
                item[key] = stage[key]
        if "rewritten_queries" in stage:
            item["rewritten_queries"] = list(stage.get("rewritten_queries") or [])
        if "dependency_by_source" in stage:
            item["dependency_by_source"] = {
                str(node_id): list(targets)
                for node_id, targets in (stage.get("dependency_by_source") or {}).items()
            }
        queries = stage.get("queries")
        if isinstance(queries, list):
            item["queries"] = [
                {
                    "query": str(batch.get("query") or ""),
                    "hit_count": batch.get("hit_count"),
                    "hits": _select_rows(batch.get("hits") or [], gold),
                }
                for batch in queries
                if isinstance(batch, dict)
            ]
        for key in ("hits", "candidates", "seeds", "added"):
            if key in stage:
                item[key] = _select_rows(stage.get(key) or [], gold)
        slimmed.append(item)
    return slimmed


def _gold_map(question: dict[str, Any]) -> dict[str, list[int]]:
    gold: dict[str, list[int]] = {}
    for index, group in enumerate(question.get("evidence_groups") or [], start=1):
        if not isinstance(group, dict):
            continue
        for node_id in group.get("node_ids") or []:
            if str(node_id):
                gold.setdefault(str(node_id), []).append(index)
    if not gold:
        for node_id in question.get("relevant_node_ids") or []:
            if str(node_id):
                gold.setdefault(str(node_id), []).append(1)
    return gold


def _slim_judgment(detail: dict[str, Any]) -> dict[str, Any]:
    """去掉证据原文，只留名次和来源。"""
    slim: dict[str, Any] = {
        "coverage_rank": detail.get("coverage_rank"),
        "hit_at_1": detail.get("hit_at_1"),
        "hit_at_5": detail.get("hit_at_5"),
        "hit_at_10": detail.get("hit_at_10"),
        "reciprocal_rank": _round(detail.get("reciprocal_rank")),
        "context_complete": detail.get("context_complete"),
        "doc_hit_at_5": detail.get("doc_hit_at_5"),
        "retired_leak": bool(detail.get("retired_leak")),
        "groups": [
            {
                "index": group.get("index"),
                "rank": group.get("rank"),
                "path": group.get("markdown_relative_path") or "",
                "node_ids": list(group.get("node_ids") or []),
            }
            for group in detail.get("groups") or []
            if isinstance(group, dict)
        ],
    }
    if detail.get("distractor_at_top") is not None:
        slim["distractor_at_top"] = detail["distractor_at_top"]
    if "refused" in detail:
        slim["refused"] = detail["refused"]
    if detail.get("answer_points"):
        slim["answer_points"] = detail["answer_points"]
    if detail.get("missing_prediction"):
        slim["missing_prediction"] = True
    return slim


def _select_rows(rows: list[Any], gold: dict[str, list[int]]) -> list[dict[str, Any]]:
    selected: list[dict[str, Any]] = []
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            continue
        rank = int(row.get("rank") or index + 1)
        node_id = str(row.get("node_id") or "")
        if rank > STAGE_KEEP and node_id not in gold:
            continue
        selected.append(_slim_row(row, rank, gold.get(node_id) or []))
    return selected


def _slim_row(row: dict[str, Any], rank: int, groups: list[int]) -> dict[str, Any]:
    slim: dict[str, Any] = {"rank": rank, "node_id": str(row.get("node_id") or "")}
    path = str(row.get("markdown_relative_path") or row.get("file_name") or "")
    heading = str(row.get("heading_path") or "")
    if path:
        slim["path"] = path
    if heading:
        slim["heading"] = heading
    score = row.get("final_score", row.get("raw_score"))
    if score is not None:
        slim["score"] = _round(score)
    if row.get("llm_score") is not None:
        slim["llm_score"] = _round(row.get("llm_score"))
    route = str(row.get("route") or "")
    if route:
        slim["route"] = route
    routes = _route_summary(row.get("hits") or [])
    if routes:
        slim["routes"] = routes
    if groups:
        slim["gold"] = groups
    if row.get("is_neighbor"):
        slim["neighbor"] = True
    if row.get("is_dependency_evidence"):
        slim["dependency"] = True
    if row.get("is_rewritten"):
        slim["rewritten"] = True
    return slim


def _route_summary(hits: list[Any]) -> str:
    parts: list[str] = []
    for hit in hits:
        if not isinstance(hit, dict):
            continue
        route = str(hit.get("route") or "")
        if not route:
            continue
        mark = "~" if hit.get("is_rewritten") else ""
        parts.append(f"{route}{mark}:{hit.get('rank')}")
    return ",".join(parts)


def _round(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return round(float(value), 4)
    except (TypeError, ValueError):
        return None


def coverage_rank_histogram(details: list[dict[str, Any]]) -> dict[str, int]:
    """统计可回答题的全证据收齐名次。未收齐记为「未命中」。"""
    counts: dict[str, int] = {}
    for item in details:
        if not item.get("answerable"):
            continue
        rank = (item.get("judgment") or {}).get("coverage_rank")
        key = "未命中" if rank is None else str(rank)
        counts[key] = counts.get(key, 0) + 1
    return counts


def file_sha256(path: Path | None) -> str | None:
    if path is None or not path.exists() or not path.is_file():
        return None
    return hashlib.sha256(path.read_bytes()).hexdigest()
