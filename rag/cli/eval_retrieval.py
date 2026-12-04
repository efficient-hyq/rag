"""用回归题检查证据是否仍对得上 chunk，或对当前索引计算检索指标。"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path

from rag.eval.dataset import SCHEMA_VERSION, load_chunks, load_questions, rebind_questions, validate_questions
from rag.eval.metrics import EvalPrediction, format_report, score_predictions
from rag.eval.run_record import (
    build_run_document,
    default_run_path,
    load_corpus_snapshot,
    read_index_manifest,
    retrieval_settings,
)
from rag.shared.logging_utils import configure_console_logging, log_phase


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description="校验检索回归题，或对当前索引计算 Hit、MRR 和干扰率")
    parser.add_argument("--questions", default=str(root / "eval" / "questions.jsonl"), help="回归题 jsonl")
    parser.add_argument("--chunks", default=str(root / "storage" / "prepared_chunks" / "chunks.jsonl"), help="用于核对证据的 chunk 文件")
    parser.add_argument("--rebind", action="store_true", help="原文还在但 node_id 已变时，按证据重新绑定并写回题目")
    parser.add_argument("--run", choices=("snippet", "retrieve"), help="snippet 只做混合召回和规则粗排；retrieve 走线上完整召回")
    parser.add_argument("--top-k", type=int, default=10, help="snippet 模式返回的候选数，至少要覆盖 Hit@10")
    parser.add_argument(
        "--output",
        default="",
        help="指标与检索明细 JSON。省略时写入 eval/runs/<时间戳>-<模式>.json",
    )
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
    root = Path(__file__).resolve().parents[2]
    now = datetime.now().replace(microsecond=0)
    predictions, traces, index = _run(questions, args.run, max(args.top_k, 1))
    report = score_predictions(questions, predictions)
    print(format_report(report))
    output_path = Path(args.output) if args.output else default_run_path(root, args.run, now)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    document = build_run_document(
        created_at=now.isoformat(timespec="seconds"),
        mode=args.run,
        top_k=max(args.top_k, 1) if args.run == "snippet" else None,
        questions_path=questions_path,
        questions=questions,
        predictions=predictions,
        traces=traces,
        report=report,
        chunks_path=chunks_path if chunks is not None else None,
        chunk_count=len(chunks) if chunks is not None else None,
        corpus_snapshot=load_corpus_snapshot(questions_path),
        index=index,
    )
    output_path.write_text(json.dumps(document, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"评测明细已写入 {_display_path(output_path, root)}")
    return 0


def _run(questions: list[dict], mode: str, top_k: int) -> tuple[list[EvalPrediction], list[list[dict]], dict]:
    import logging

    from rag.retrieval.query_service import build_query_service

    logger = logging.getLogger("rag.eval")
    service = build_query_service()
    retriever = service.retriever
    index = {
        "final_index_dir": str(retriever.storage_dir),
        "manifest": read_index_manifest(retriever.storage_dir),
        "retrieval": retrieval_settings(retriever),
    }
    predictions: list[EvalPrediction] = []
    traces: list[list[dict]] = []
    with log_phase(logger, "检索评测", mode=mode, questions=len(questions)):
        for index_number, question in enumerate(questions, start=1):
            text = str(question["question"])
            logger.info("评测进度 | %s/%s | id=%s", index_number, len(questions), question["id"])
            trace: list[dict] = []
            if mode == "snippet":
                candidates = retriever.search_snippets(text, top_k=top_k, trace=trace)
                context = candidates
            else:
                result = retriever.retrieve(text, trace=trace)
                candidates = result.candidates
                context = result.top_candidates
            traces.append(trace)
            predictions.append(
                EvalPrediction(
                    question_id=str(question["id"]),
                    candidate_ids=[item.node_id for item in candidates],
                    context_ids=[item.node_id for item in context],
                    candidate_paths=[str(item.metadata.get("markdown_relative_path") or "") for item in candidates],
                    candidate_texts=[item.text for item in candidates],
                )
            )
    return predictions, traces, index


def _display_path(path: Path, root: Path) -> Path:
    try:
        return path.resolve().relative_to(root)
    except ValueError:
        return path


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
