"""装载并校验检索回归题。每组证据都必须能在现行 chunk 正文里原样找到。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from rag.retrieval.retired import is_retired_document, usable_text


QUESTION_TYPES = (
    "factoid",
    "procedure",
    "config",
    "disambiguation",
    "dependency",
    "image",
    "unanswerable",
    "retired_guard",
)

SPANS = ("single", "multi_chunk", "multi_doc")

SCHEMA_VERSION = "eval_question_v2"


def load_questions(path: Path) -> list[dict[str, Any]]:
    """读取 jsonl 评测题，忽略空行。"""
    questions: list[dict[str, Any]] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        item = json.loads(line)
        if not isinstance(item, dict):
            raise ValueError(f"{path}:{line_number} 不是 JSON 对象")
        questions.append(item)
    return questions


def load_chunks(path: Path) -> list[dict[str, Any]]:
    """读取 prepare_chunks 导出的 chunk。"""
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def validate_questions(questions: list[dict[str, Any]], chunks: list[dict[str, Any]] | None = None) -> list[str]:
    """检查字段、跨度，以及每一组证据是否仍是对应 chunk 的连续原文。"""
    errors: list[str] = []
    seen: set[str] = set()
    by_id = {str(row.get("node_id") or ""): row for row in chunks or []}
    for item in questions:
        qid = str(item.get("id") or "")
        if not qid:
            errors.append("存在缺少 id 的题目")
            continue
        if qid in seen:
            errors.append(f"{qid} 重复")
        seen.add(qid)
        qtype = str(item.get("question_type") or "")
        if qtype not in QUESTION_TYPES:
            errors.append(f"{qid} 的 question_type 无效: {qtype}")
        if not str(item.get("question") or "").strip():
            errors.append(f"{qid} 缺少 question")
        if item.get("schema_version") != SCHEMA_VERSION:
            errors.append(f"{qid} 的 schema_version 不是 {SCHEMA_VERSION}")
        span = str(item.get("span") or "")
        if span not in SPANS:
            errors.append(f"{qid} 的 span 无效: {span}")
        answerable = bool(item.get("answerable"))
        groups = item.get("evidence_groups") or []
        if not isinstance(groups, list):
            errors.append(f"{qid} 的 evidence_groups 不是列表")
            groups = []
        if answerable and not groups:
            errors.append(f"{qid} 可回答题缺少 evidence_groups")
        if not answerable and groups:
            errors.append(f"{qid} 不可回答题不应填写 evidence_groups")
        if span == "single" and answerable and len(groups) != 1:
            errors.append(f"{qid} 简单题只能有一组证据")
        if span in {"multi_chunk", "multi_doc"} and len(groups) < 2:
            errors.append(f"{qid} 跨片段题至少要有两组证据")
        if qtype == "dependency" and len(groups) < 2 and not item.get("support_node_ids"):
            errors.append(f"{qid} 依赖题缺少第二组证据")
        if qtype == "image" and not item.get("image_files"):
            errors.append(f"{qid} 图片题缺少 image_files")
        errors.extend(_check_group_shape(qid, span, groups))
        if chunks is None:
            continue
        errors.extend(_check_bound_groups(qid, groups, by_id))
    return errors


def sync_flat_evidence(item: dict[str, Any]) -> dict[str, Any]:
    """用第一组证据回填旧字段，其余组收进 support 字段。评分以 evidence_groups 为准。"""
    groups = item.get("evidence_groups") or []
    if not groups:
        return item
    first = groups[0]
    item["evidence"] = str(first.get("evidence") or "")
    item["node_id"] = str(first.get("node_id") or "")
    item["relevant_node_ids"] = [str(node_id) for node_id in first.get("node_ids") or []]
    item["markdown_relative_path"] = str(first.get("markdown_relative_path") or "")
    item["heading_path"] = str(first.get("heading_path") or "")
    later = groups[1:]
    item["support_evidence"] = str(later[0].get("evidence") or "") if later else ""
    item["support_markdown_relative_path"] = str(later[0].get("markdown_relative_path") or "") if later else ""
    support_ids: list[str] = []
    for group in later:
        support_ids.extend(str(node_id) for node_id in group.get("node_ids") or [])
    item["support_node_ids"] = support_ids
    item["match"] = "all" if later else "any"
    return item


def rebind_questions(questions: list[dict[str, Any]], chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """按每组证据原文和文档路径重新绑定 node_id。切分变化但原文还在时使用。"""
    rebound: list[dict[str, Any]] = []
    for item in questions:
        copied = dict(item)
        if not copied.get("answerable"):
            rebound.append(copied)
            continue
        groups = copied.get("evidence_groups") or []
        if groups:
            rebound_groups: list[dict[str, Any]] = []
            for group in groups:
                evidence = str(group.get("evidence") or "")
                hits = _match_chunks(chunks, evidence, str(group.get("markdown_relative_path") or ""))
                if not hits:
                    raise ValueError(f"{copied.get('id')} 的证据在现行 chunk 中找不到: {evidence}")
                chosen = _most_specific(hits)
                updated = dict(group)
                updated["node_id"] = chosen["node_id"]
                updated["node_ids"] = [row["node_id"] for row in hits]
                updated["heading_path"] = chosen.get("heading_path") or ""
                updated["markdown_relative_path"] = str(chosen.get("markdown_relative_path") or "")
                rebound_groups.append(updated)
            copied["evidence_groups"] = rebound_groups
            copied["image_files"] = _image_files(_most_specific(
                _match_chunks(chunks, str(rebound_groups[0].get("evidence") or ""), str(rebound_groups[0].get("markdown_relative_path") or ""))
            ))
            sync_flat_evidence(copied)
            rebound.append(copied)
            continue
        primary = _match_chunks(chunks, str(copied.get("evidence") or ""), str(copied.get("markdown_relative_path") or ""))
        if not primary:
            raise ValueError(f"{copied.get('id')} 的 evidence 在现行 chunk 中找不到")
        chosen = _most_specific(primary)
        copied["node_id"] = chosen["node_id"]
        copied["relevant_node_ids"] = [row["node_id"] for row in primary]
        copied["heading_path"] = chosen.get("heading_path") or ""
        copied["image_files"] = _image_files(chosen)
        support_evidence = str(copied.get("support_evidence") or "")
        if support_evidence:
            support_path = str(copied.get("support_markdown_relative_path") or "")
            support = _match_chunks(chunks, support_evidence, support_path)
            if not support:
                raise ValueError(f"{copied.get('id')} 的 support_evidence 在现行 chunk 中找不到")
            copied["support_node_ids"] = [row["node_id"] for row in support]
        rebound.append(copied)
    return rebound


def _check_group_shape(qid: str, span: str, groups: list[dict[str, Any]]) -> list[str]:
    errors: list[str] = []
    id_sets: list[set[str]] = []
    paths: list[str] = []
    for index, group in enumerate(groups, start=1):
        if not isinstance(group, dict):
            errors.append(f"{qid} 的第 {index} 组证据不是对象")
            continue
        evidence = str(group.get("evidence") or "")
        node_ids = [str(node_id) for node_id in group.get("node_ids") or [] if str(node_id)]
        path = str(group.get("markdown_relative_path") or "")
        if not evidence:
            errors.append(f"{qid} 的第 {index} 组证据缺少原文")
        if not node_ids:
            errors.append(f"{qid} 的第 {index} 组证据缺少 node_ids")
        if str(group.get("node_id") or "") not in node_ids:
            errors.append(f"{qid} 的第 {index} 组 node_id 不在 node_ids 中")
        if not path:
            errors.append(f"{qid} 的第 {index} 组缺少文档路径")
        id_sets.append(set(node_ids))
        paths.append(path)
    for left in range(len(id_sets)):
        for right in range(left + 1, len(id_sets)):
            overlap = id_sets[left] & id_sets[right]
            if overlap:
                errors.append(f"{qid} 的不同证据组落到了同一个 chunk: {sorted(overlap)}")
    if span == "multi_chunk" and paths and len(set(paths)) != 1:
        errors.append(f"{qid} 的跨 chunk 题必须来自同一份文档")
    if span == "multi_doc" and len(set(paths)) < 2:
        errors.append(f"{qid} 的跨文档题必须来自至少两份文档")
    return errors


def _check_bound_groups(qid: str, groups: list[dict[str, Any]], by_id: dict[str, dict[str, Any]]) -> list[str]:
    errors: list[str] = []
    for index, group in enumerate(groups, start=1):
        if not isinstance(group, dict):
            continue
        evidence = str(group.get("evidence") or "")
        for node_id in group.get("node_ids") or []:
            row = by_id.get(str(node_id))
            if row is None:
                errors.append(f"{qid} 的第 {index} 组 node_id 不在当前 chunk 中: {node_id}")
                continue
            if evidence not in str(row.get("text") or ""):
                errors.append(f"{qid} 的第 {index} 组原文不是 chunk {node_id} 的连续原文")
            path = str(group.get("markdown_relative_path") or "")
            if path and str(row.get("markdown_relative_path") or "") != path:
                errors.append(f"{qid} 的第 {index} 组文档路径与 chunk 不一致: {node_id}")
    return errors


def _match_chunks(chunks: list[dict[str, Any]], evidence: str, markdown_relative_path: str) -> list[dict[str, Any]]:
    hits: list[dict[str, Any]] = []
    for row in chunks:
        if markdown_relative_path and str(row.get("markdown_relative_path") or "") != markdown_relative_path:
            continue
        text = str(row.get("text") or "")
        if evidence not in text:
            continue
        metadata = {
            "archive_path": row.get("archive_path"),
            "markdown_relative_path": row.get("markdown_relative_path"),
            "file_name": row.get("file_name"),
            "doc_id": row.get("doc_id"),
            "heading_path": row.get("heading_path"),
            "text": text,
        }
        if is_retired_document(metadata):
            continue
        usable = usable_text(metadata, text)
        if not usable or evidence not in usable:
            continue
        hits.append(row)
    return hits


def _most_specific(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return min(rows, key=lambda row: (int(row.get("token_size") or 10**9), str(row.get("node_id") or "")))


def _image_files(row: dict[str, Any]) -> list[str]:
    files: list[str] = []
    for image in row.get("images") or []:
        if isinstance(image, dict):
            path = str(image.get("path") or image.get("file_name") or "")
        else:
            path = str(image)
        if path:
            files.append(path)
    return files
