"""把检索中间结果抄成可序列化快照。

只在调用方传入 trace 时使用。快照是新字典，不回写候选对象，也不参与排序。
"""

from __future__ import annotations

from typing import Any


def append_stage(trace: list[dict[str, Any]] | None, stage: str, **fields: Any) -> None:
    """向评测追踪追加一个阶段。trace 为空时什么都不做。"""
    if trace is None:
        return
    payload: dict[str, Any] = {"stage": stage}
    payload.update(fields)
    trace.append(payload)


def snapshot_hits(hits: list[Any]) -> list[dict[str, Any]]:
    """抄写路由命中的名次和原始分。"""
    rows: list[dict[str, Any]] = []
    for hit in hits:
        rows.append(
            {
                "node_id": str(hit.node_id),
                "route": str(hit.route),
                "rank": int(hit.rank),
                "raw_score": float(hit.raw_score),
                "query_text": str(hit.query_text),
                "is_rewritten": bool(hit.is_rewritten),
            }
        )
    return rows


def snapshot_candidates(candidates: list[Any]) -> list[dict[str, Any]]:
    """按当前列表顺序抄写候选、分数和路由命中。"""
    rows: list[dict[str, Any]] = []
    for index, candidate in enumerate(candidates, start=1):
        metadata = candidate.metadata or {}
        seed_score = getattr(candidate, "dependency_seed_score", None)
        rows.append(
            {
                "rank": index,
                "node_id": str(candidate.node_id),
                "fused_score": float(candidate.fused_score),
                "llm_score": None if candidate.llm_score is None else float(candidate.llm_score),
                "final_score": float(candidate.final_score),
                "dependency_seed_score": None if seed_score is None else float(seed_score),
                "is_neighbor": bool(candidate.is_neighbor),
                "center_node_id": candidate.center_node_id,
                "is_dependency_evidence": bool(candidate.is_dependency_evidence),
                "dependency_sources": [dict(item) for item in candidate.dependency_sources],
                "markdown_relative_path": str(metadata.get("markdown_relative_path") or ""),
                "heading_path": str(metadata.get("heading_path") or ""),
                "archive_path": str(metadata.get("archive_path") or ""),
                "file_name": str(metadata.get("file_name") or ""),
                "text": str(candidate.text or ""),
                "hits": snapshot_hits(candidate.hits),
            }
        )
    return rows
