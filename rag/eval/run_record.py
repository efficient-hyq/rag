"""组装一次评测运行的落盘记录，并给出默认的时间戳文件名。"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime
from pathlib import Path
from typing import Any

from rag.eval.metrics import EvalPrediction, explain_prediction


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
    """汇总指标、题目版本和每题的阶段快照。正文按 node_id 只保留一份。"""
    by_id = {item.question_id: (item, trace) for item, trace in zip(predictions, traces)}
    details: list[dict[str, Any]] = []
    for question in questions:
        prediction, trace = by_id.get(str(question.get("id")), (None, []))
        stages, nodes = split_node_text(trace)
        attach_gold(stages, nodes, question)
        details.append(
            {
                "id": str(question.get("id") or ""),
                "question": str(question.get("question") or ""),
                "question_type": str(question.get("question_type") or ""),
                "span": str(question.get("span") or ""),
                "answerable": bool(question.get("answerable")),
                "smoke": bool(question.get("smoke")),
                "schema_version": str(question.get("schema_version") or ""),
                "scored_candidate_ids": list(prediction.candidate_ids) if prediction is not None else [],
                "context_ids": list(prediction.context_ids) if prediction is not None else [],
                "judgment": explain_prediction(question, prediction),
                "stages": stages,
                "nodes": nodes,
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


def split_node_text(stages: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """阶段里只留顺序和分数，正文收到 nodes，同一 node_id 只记一次。"""
    nodes: dict[str, dict[str, Any]] = {}
    compacted: list[dict[str, Any]] = []
    for stage in stages:
        copied = dict(stage)
        for key in ("candidates", "seeds", "added"):
            if key not in copied:
                continue
            copied[key] = [_without_text(item, nodes) for item in copied[key] or []]
        queries = copied.get("queries")
        if isinstance(queries, list):
            copied["queries"] = [_copy_query_batch(batch) for batch in queries]
        compacted.append(copied)
    return compacted, nodes


def attach_gold(stages: list[dict[str, Any]], nodes: dict[str, dict[str, Any]], question: dict[str, Any]) -> None:
    """给快照标上命中了第几组证据。只改即将落盘的副本。"""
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

    def mark(item: dict[str, Any]) -> None:
        node_id = str(item.get("node_id") or "")
        if not node_id:
            return
        groups = gold.get(node_id, [])
        item["gold_groups"] = groups
        node = nodes.get(node_id)
        if node is not None and groups:
            node["gold_groups"] = groups

    for stage in stages:
        for key in ("hits", "candidates", "seeds", "added"):
            for item in stage.get(key) or []:
                if not isinstance(item, dict):
                    continue
                mark(item)
                for hit in item.get("hits") or []:
                    if isinstance(hit, dict):
                        mark(hit)
        for batch in stage.get("queries") or []:
            if not isinstance(batch, dict):
                continue
            for item in batch.get("hits") or []:
                if isinstance(item, dict):
                    mark(item)


def coverage_rank_histogram(details: list[dict[str, Any]]) -> dict[str, int]:
    """统计可回答题的全证据收齐名次。未收齐记为「未命中」。"""
    counts: dict[str, int] = {}
    for item in details:
        judgment = item.get("judgment") or {}
        if not judgment.get("answerable"):
            continue
        rank = judgment.get("coverage_rank")
        key = "未命中" if rank is None else str(rank)
        counts[key] = counts.get(key, 0) + 1
    return counts


def file_sha256(path: Path | None) -> str | None:
    if path is None or not path.exists() or not path.is_file():
        return None
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _without_text(item: dict[str, Any], nodes: dict[str, dict[str, Any]]) -> dict[str, Any]:
    copied = dict(item)
    text = str(copied.pop("text", "") or "")
    node_id = str(copied.get("node_id") or "")
    if node_id and node_id not in nodes:
        nodes[node_id] = {
            "markdown_relative_path": copied.get("markdown_relative_path") or "",
            "heading_path": copied.get("heading_path") or "",
            "archive_path": copied.get("archive_path") or "",
            "file_name": copied.get("file_name") or "",
            "text": text,
            "gold_groups": [],
        }
    elif node_id and text and len(text) > len(str(nodes[node_id].get("text") or "")):
        nodes[node_id]["text"] = text
    return copied


def _copy_query_batch(batch: dict[str, Any]) -> dict[str, Any]:
    copied = dict(batch)
    copied["hits"] = [dict(item) for item in batch.get("hits") or [] if isinstance(item, dict)]
    return copied
