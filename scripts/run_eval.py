#!/usr/bin/env python3
"""知识库检索准确率评测入口。

支持两种检索模式:
    chroma - 使用本地 Chroma 向量检索 + Reranker 真实评测
    http   - 对接外部 HTTP 检索服务

Usage:
    python scripts/run_eval.py --retriever chroma --no-llm
    python scripts/run_eval.py --retriever chroma --fusion-alpha 0.6 --no-llm
    python scripts/run_eval.py --retriever http --endpoint http://localhost:9001/retrieve
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import structlog

from retrievers import ChromaRetriever, HTTPRetriever
from evaluator import Judge, compute_metrics, format_csv_row
from evaluator.metrics import (
    HARD_NEGATIVE_IDS,
    format_eval_summary,
    format_error_analysis,
    format_hard_negative_analysis,
)
from evaluator.judge import KEYPOINT_COVERAGE_THRESHOLD

logger = structlog.get_logger(__name__)


def load_dataset(dataset_path: str) -> list[dict]:
    project_root = Path(__file__).parent.parent
    full_path = project_root / dataset_path if not Path(dataset_path).is_absolute() else Path(dataset_path)
    with open(full_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    logger.info("dataset.loaded", count=len(data), path=str(full_path))
    return data


def run_evaluation(
    dataset: list[dict],
    retriever,
    judge: Judge,
    top_k: int = 3,
    no_llm: bool = False,
) -> list[dict]:
    """执行全量评测。

    每条结果计算:
      top1_hit:         expected_doc_id 排第1
      content_hit:      内容层面通过 (keypoint >= 0.6 AND number >= 0.6)
      final_hit:        top1_hit AND content_hit
      error_type:       "ok" / "rank_mismatch" / "content_mismatch" / "both_mismatch"
      retrieval_similarity_score:
        - no-llm 模式: Reranker Cross-Encoder 分 (query↔Top1文档)
        - LLM 模式:   Qwen3.5-Plus 语义判断 (检索内容↔标准答案)
    """
    results = []
    total = len(dataset)

    for i, qa in enumerate(dataset, 1):
        question = qa["question"]
        expected_answer = qa["answer"]
        must_include = qa.get("must_include", [])
        expected_doc_id = qa.get("expected_doc_id", "")
        qa_id = qa.get("id", f"QA{i:03d}")

        print(f"\n[{i}/{total}] 评测: {question}")

        # ── 1. 检索 ──
        retrieved_docs = retriever.retrieve(question, top_k=top_k)
        retrieved_contents = [d.get("content", "") for d in retrieved_docs]
        retrieved_ids = [d.get("id", "") for d in retrieved_docs]

        rank_of_expected = 0
        if expected_doc_id and retrieved_ids:
            try:
                rank_of_expected = retrieved_ids.index(expected_doc_id) + 1
            except ValueError:
                rank_of_expected = 0

        hard_negs_in_top3 = [did for did in retrieved_ids if did in HARD_NEGATIVE_IDS]

        if not retrieved_docs:
            print(f"  ⚠️  未检索到任何结果")
            results.append({
                "id": qa_id, "question": question, "expected_answer": expected_answer,
                "expected_doc_id": expected_doc_id, "retrieved_docs": [],
                "top1_hit": False, "content_hit": False, "final_hit": False,
                "final_score": 0.0, "retrieval_similarity_score": 0.0,
                "keypoint_coverage": 0.0, "number_match": 0.0,
                "matched_keypoints": [], "missing_keypoints": must_include,
                "number_details": "无检索结果", "first_hit_rank": None,
                "rank_of_expected": 0, "hard_negatives_in_top3": [],
                "error_type": "both_mismatch",
            })
            continue

        # ── 2. retrieval_similarity_score ──
        top1_score = retrieved_docs[0].get("score", 0.0)

        # ── 3. Judge 判断 ──
        if no_llm:
            # fast_judge 内部用 embedding cosine(expected_answer, retrieved_content) 算语义分
            judgement = judge.fast_judge(
                retrieved_contents=retrieved_contents,
                expected_answer=expected_answer,
                must_include=must_include,
            )
        else:
            judgement = judge.judge(
                question=question,
                retrieved_contents=retrieved_contents,
                expected_answer=expected_answer,
                must_include=must_include,
            )

        # ── 4. first_hit_rank ──
        first_hit_rank = None
        for rank, doc in enumerate(retrieved_docs, 1):
            kp_cov, _, _ = judge.check_keypoint_coverage(
                doc.get("content", ""), must_include
            )
            doc["_hit_judgement"] = kp_cov >= KEYPOINT_COVERAGE_THRESHOLD
            if doc["_hit_judgement"] and first_hit_rank is None:
                first_hit_rank = rank

        # ── 5. 三层 hit ──
        top1_hit = (rank_of_expected == 1)
        content_hit = judgement.hit
        # N/A values (-1.0) mean "no data to check" → pass
        kp_ok = judgement.keypoint_coverage < 0 or judgement.keypoint_coverage >= KEYPOINT_COVERAGE_THRESHOLD
        num_ok = judgement.number_match < 0 or judgement.number_match >= 0.6
        if not kp_ok or not num_ok:
            content_hit = False
        final_hit = top1_hit and content_hit

        if final_hit:
            error_type = "ok"
        elif top1_hit and not content_hit:
            error_type = "content_mismatch"
        elif not top1_hit and content_hit:
            error_type = "rank_mismatch"
        else:
            error_type = "both_mismatch"

        # ── 6. 输出 ──
        sim_display = (
            f"检索相似度: {judgement.retrieval_similarity_score:.4f} | "
            if judgement.retrieval_similarity_score > 0 else ""
        )
        print(f"  top1_hit={'✅' if top1_hit else '❌'} | "
              f"content_hit={'✅' if content_hit else '❌'} | "
              f"final_hit={'✅' if final_hit else '❌'} | "
              f"error={error_type}")
        print(f"  分数: {judgement.final_score:.4f} | "
              f"{sim_display}"
              f"关键点: {judgement.keypoint_coverage:.2%} | "
              f"数字: {judgement.number_match:.2%}")
        if expected_doc_id:
            rank_str = f"Top{rank_of_expected}" if rank_of_expected else "❌ 未召回"
            print(f"  expected_doc: {expected_doc_id} → {rank_str}")
        if judgement.missing_keypoints:
            print(f"  缺失关键点: {', '.join(judgement.missing_keypoints)}")
        if hard_negs_in_top3:
            print(f"  ⚠️  干扰文档: {', '.join(hard_negs_in_top3)}")

        result = {
            "id": qa_id, "question": question, "expected_answer": expected_answer,
            "expected_doc_id": expected_doc_id, "retrieved_docs": retrieved_docs,
            "top1_hit": top1_hit, "content_hit": content_hit, "final_hit": final_hit,
            "final_score": judgement.final_score,
            "retrieval_similarity_score": judgement.retrieval_similarity_score,
            "keypoint_coverage": judgement.keypoint_coverage,
            "number_match": judgement.number_match,
            "matched_keypoints": judgement.matched_keypoints,
            "missing_keypoints": judgement.missing_keypoints,
            "number_details": judgement.number_details,
            "first_hit_rank": first_hit_rank,
            "rank_of_expected": rank_of_expected,
            "hard_negatives_in_top3": hard_negs_in_top3,
            "error_type": error_type,
        }
        results.append(result)

    return results


def save_results(results, output_dir, retriever_name, config_info=None):
    project_root = Path(__file__).parent.parent
    out_path = project_root / output_dir if not Path(output_dir).is_absolute() else Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    metrics = compute_metrics(results)

    # 1. 总览报告
    summary = format_eval_summary(metrics, results, retriever_name, config_info)
    with open(out_path / "eval_summary.md", "w", encoding="utf-8") as f:
        f.write(summary)
    print(f"\n📄 总览报告: {out_path / 'eval_summary.md'}")

    # 2. 详细结果 CSV
    csv_path = out_path / "eval_result.csv"
    fieldnames = [
        "id", "question", "expected_answer", "expected_doc_id", "rank_of_expected",
        "retrieved_ids", "retrieved_titles",
        "top1_score", "top1_hit", "content_hit", "final_hit",
        "final_score", "retrieval_similarity_score", "keypoint_coverage", "number_match",
        "missing_keypoints", "number_details", "hard_negatives_in_top3", "error_type",
    ]
    with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in results:
            writer.writerow(format_csv_row(r))
    print(f"📊 详细结果: {csv_path}")

    # 3. 错误分析
    with open(out_path / "error_analysis.md", "w", encoding="utf-8") as f:
        f.write(format_error_analysis(results))
    print(f"📋 错误分析: {out_path / 'error_analysis.md'}")

    # 4. Hard Negative
    with open(out_path / "hard_negative_analysis.md", "w", encoding="utf-8") as f:
        f.write(format_hard_negative_analysis(metrics))
    print(f"🔍 干扰分析: {out_path / 'hard_negative_analysis.md'}")

    # 终端摘要
    print(f"\n{'='*60}")
    print(f"  评测摘要")
    print(f"{'='*60}")
    m = metrics.to_dict()
    content_hits = sum(1 for r in results if r.get("content_hit"))
    final_hits = sum(1 for r in results if r.get("final_hit"))
    error_types = {}
    for r in results:
        et = r.get("error_type", "?")
        error_types[et] = error_types.get(et, 0) + 1
    print(f"  样本总数:                {m['total_samples']}")
    print(f"  Top1 Exact Hit:          {m['top1_exact_hit']:.2%}")
    print(f"  Expected Hit@3:          {m['expected_hit_at_3']:.2%}")
    print(f"  Content Hit:             {content_hits}/{m['total_samples']} ({content_hits/max(m['total_samples'],1):.0%})")
    print(f"  Final Hit:               {final_hits}/{m['total_samples']} ({final_hits/max(m['total_samples'],1):.0%})")
    print(f"  MRR:                     {m['mrr']:.4f}")
    print(f"  平均检索相似度:          {m['avg_retrieval_similarity_score']:.4f}")
    print(f"  平均关键点覆盖率:        {m['avg_keypoint_coverage']:.4f}")
    print(f"  平均数字一致性:          {m['avg_number_match']:.4f}")
    print(f"  Hard Negative 召回:      {m['hard_negative_recalled']} 次")
    print(f"  Error 分布:              {error_types}")
    print(f"{'='*60}")


def main():
    parser = argparse.ArgumentParser(
        description="知识库检索准确率评测工具",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python scripts/run_eval.py --retriever chroma --no-llm
  python scripts/run_eval.py --retriever chroma --fusion-alpha 0.6 --no-llm
  python scripts/run_eval.py --retriever http --endpoint http://localhost:9001/retrieve
        """,
    )
    parser.add_argument("--retriever", choices=["chroma", "http"], default="chroma")
    parser.add_argument("--dataset", default="data/golden_qa.json")
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--output-dir", default="reports")
    parser.add_argument("--no-llm", action="store_true")
    parser.add_argument("--collection", default="customer_service_kb")
    parser.add_argument("--rewrite", action="store_true")
    parser.add_argument("--fusion-alpha", type=float, default=0.6)
    parser.add_argument("--endpoint", default="http://localhost:9001/retrieve")
    parser.add_argument("--api-key", default=None)
    args = parser.parse_args()

    dataset = load_dataset(args.dataset)
    print(f"加载评测数据集: {len(dataset)} 条 QA 对")

    if args.retriever == "chroma":
        retriever = ChromaRetriever(
            collection_name=args.collection,
            rerank_top_k=args.top_k,
            fusion_alpha=args.fusion_alpha,
            query_rewrite=args.rewrite,
        )
        flags = [f"collection={args.collection}", f"top_k={args.top_k}", f"fusion_alpha={args.fusion_alpha}"]
        if args.rewrite:
            flags.append("query_rewrite")
        print(f"使用 ChromaRetriever ({', '.join(flags)})")
    elif args.retriever == "http":
        retriever = HTTPRetriever(endpoint=args.endpoint, api_key=args.api_key)
        print(f"使用 HTTPRetriever (endpoint={args.endpoint})")
    else:
        print(f"未知检索器类型: {args.retriever}")
        sys.exit(1)

    judge = Judge()
    if args.no_llm:
        print("Fast Judge: retrieval_similarity_score = Reranker 分 + 关键点覆盖 + 数字一致性")
    else:
        print("LLM-as-Judge: Qwen3.5-Plus 语义判断 + 关键点覆盖 + 数字一致性")

    print(f"\n开始评测 (top_k={args.top_k})...")
    results = run_evaluation(
        dataset=dataset, retriever=retriever, judge=judge,
        top_k=args.top_k, no_llm=args.no_llm,
    )

    config_info = {"retriever": args.retriever, "top_k": args.top_k, "no_llm": args.no_llm}
    if args.retriever == "chroma":
        config_info["fusion_alpha"] = args.fusion_alpha
        config_info["query_rewrite"] = args.rewrite
    save_results(results, args.output_dir, args.retriever, config_info)

    print("\n✅ 评测完成!")


if __name__ == "__main__":
    main()
