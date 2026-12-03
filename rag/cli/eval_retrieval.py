"""用回归题检查证据是否仍对得上 chunk，或对当前索引计算检索指标。"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from rag.eval.dataset import SCHEMA_VERSION, load_chunks, load_questions, rebind_questions, validate_questions
from rag.eval.metrics import EvalPrediction, format_report, score_predictions
from rag.shared.logging_utils import configure_console_logging, log_phase


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description="校验检索回归题，或对当前索引计算 Hit、MRR 和干扰率")
    parser.add_argument("--questions", default=str(root / "eval" / "questions.jsonl"), help="回归题 jsonl")
    parser.add_argument("--chunks", default=str(root / "storage" / "prepared_chunks" / "chunks.jsonl"), help="用于核对证据的 chunk 文件")
    parser.add_argument("--rebind", action="store_true", help="原文还在但 node_id 已变时，按证据重新绑定并写回题目")
    parser.add_argument("--run", choices=("snippet", "retrieve"), help="snippet 只做混合召回和规则粗排；retrieve 走线上完整召回")
    parser.add_argument("--top-k", type=int, default=10, help="snippet 模式返回的候选数，至少要覆盖 Hit@10")
    parser.add_argument("--output", default="", help="把指标 JSON 写到这个文件")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """校验题目；传入 --run 时才访问嵌入和在线索引。"""
    configure_console_logging()
    args = parse_args(argv)
    questions_path = Path(args.questions)
    chunks_path = Path(args.chunks)
    if not questions_path.exists():
        print(f"找不到回归题: {questions_path}")
        return 1
    questions = load_questions(questions_path)
    chunks = load_chunks(chunks_path) if chunks_path.exists() else None
    if args.rebind:
        if chunks is None:
            print(f"无法重新绑定，找不到 chunk: {chunks_path}")
            return 1
        questions = rebind_questions(questions, chunks)
        _write_questions(questions_path, questions)
        _write_snapshot(questions_path.parent / "corpus_snapshot.json", chunks_path, len(chunks), len(questions))
        print(f"已按现行 chunk 重新绑定 {len(questions)} 题")
    errors = validate_questions(questions, chunks)
    if errors:
        print("回归题校验失败:")
        for error in errors:
            print(f"- {error}")
        return 1
    if chunks is None:
        print(f"题目格式通过。未找到 {chunks_path}，没有核对证据原文。")
    else:
        print(f"回归题校验通过: {len(questions)} 题，证据均能在现行 chunk 中原样找到。")
    if not args.run:
        return 0
    predictions = _run(questions, args.run, max(args.top_k, 1))
    report = score_predictions(questions, predictions)
    print(format_report(report))
    if args.output:
        Path(args.output).write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return 0


def _run(questions: list[dict], mode: str, top_k: int) -> list[EvalPrediction]:
    import logging

    from rag.retrieval.query_service import build_query_service

    logger = logging.getLogger("rag.eval")
    service = build_query_service()
    predictions: list[EvalPrediction] = []
    with log_phase(logger, "检索评测", mode=mode, questions=len(questions)):
        for index, question in enumerate(questions, start=1):
            text = str(question["question"])
            logger.info("评测进度 | %s/%s | id=%s", index, len(questions), question["id"])
            if mode == "snippet":
                candidates = service.retriever.search_snippets(text, top_k=top_k)
                context = candidates
            else:
                result = service.retriever.retrieve(text)
                candidates = result.candidates
                context = result.top_candidates
            predictions.append(
                EvalPrediction(
                    question_id=str(question["id"]),
                    candidate_ids=[item.node_id for item in candidates],
                    context_ids=[item.node_id for item in context],
                    candidate_paths=[str(item.metadata.get("markdown_relative_path") or "") for item in candidates],
                    candidate_texts=[item.text for item in candidates],
                )
            )
    return predictions


def _write_questions(path: Path, questions: list[dict]) -> None:
    path.write_text(
        "".join(json.dumps(item, ensure_ascii=False, sort_keys=True) + "\n" for item in questions),
        encoding="utf-8",
    )


def _write_snapshot(path: Path, chunks_path: Path, chunk_count: int, question_count: int) -> None:
    digest = hashlib.sha256(chunks_path.read_bytes()).hexdigest()
    path.write_text(
        json.dumps(
            {
                "chunks_path": "storage/prepared_chunks/chunks.jsonl",
                "chunks_sha256": digest,
                "chunk_count": chunk_count,
                "question_count": question_count,
                "schema_version": SCHEMA_VERSION,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    raise SystemExit(main())
