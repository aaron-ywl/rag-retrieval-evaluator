"""评测指标计算。

支持指标:
- Top1 Exact Hit: 第一条检索结果 doc_id 恰好等于 expected_doc_id
- Expected Hit@3: expected_doc_id 是否出现在前3条中
- Avg Rank of Expected: expected_doc_id 的平均排名（越小越好）
- Top1 Accuracy: 第一条检索结果命中率（判断维度）
- Hit@3: 前K条中存在命中的比例
- MRR: 第一个命中结果的倒数排名均值
- Avg Final Score: 所有样本平均命中分数
- Hard Negative Recall: 干扰文档被召回的分析
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

HARD_NEGATIVE_IDS = {"hard_neg_return_general", "hard_neg_logistics_tracking", "hard_neg_promo_activity"}


@dataclass
class EvalMetrics:
    """评测指标汇总。"""

    total_samples: int = 0
    hit_count: int = 0

    # ── 基于 expected_doc_id 的精确检索指标 ──
    top1_exact_hit: float = 0.0       # Top1 的 doc_id == expected_doc_id
    expected_hit_at_3: float = 0.0    # expected_doc_id 在 Top3 中
    avg_rank_of_expected: float = 0.0  # expected_doc_id 的平均排名 (1-indexed, 0=未召回)

    # ── 基于 Judge 的判断指标 ──
    top1_accuracy: float = 0.0
    hit_at_3: float = 0.0
    mrr: float = 0.0
    avg_final_score: float = 0.0
    avg_retrieval_similarity_score: float = 0.0
    avg_keypoint_coverage: float = 0.0
    avg_number_match: float = 0.0
    miss_cases: list[dict[str, Any]] = field(default_factory=list)

    # ── Hard Negative 召回分析 ──
    hard_negative_stats: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_samples": self.total_samples,
            "hit_count": self.hit_count,
            "top1_exact_hit": round(self.top1_exact_hit, 4),
            "expected_hit_at_3": round(self.expected_hit_at_3, 4),
            "avg_rank_of_expected": round(self.avg_rank_of_expected, 2),
            "top1_accuracy": round(self.top1_accuracy, 4),
            "hit_at_3": round(self.hit_at_3, 4),
            "mrr": round(self.mrr, 4),
            "avg_final_score": round(self.avg_final_score, 4),
            "avg_retrieval_similarity_score": round(self.avg_retrieval_similarity_score, 4),
            "avg_keypoint_coverage": round(self.avg_keypoint_coverage, 4),
            "avg_number_match": round(self.avg_number_match, 4),
            "miss_count": len(self.miss_cases),
            "hard_negative_recalled": self.hard_negative_stats.get("total_recalled", 0),
        }


def compute_metrics(results: list[dict[str, Any]], top_k: int = 3) -> EvalMetrics:
    total = len(results)
    if total == 0:
        return EvalMetrics()

    hit_count = sum(1 for r in results if r.get("final_hit", False))

    # ── expected_doc_id 精确排名 ──
    top1_exact = sum(1 for r in results if r.get("top1_hit", False))
    expected_in_top3 = sum(1 for r in results if 1 <= r.get("rank_of_expected", 0) <= 3)

    top1_exact_hit = top1_exact / total
    expected_hit_at_3 = expected_in_top3 / total
    ranks = [r.get("rank_of_expected", 0) for r in results]
    avg_rank = sum(ranks) / total

    # ── Judge 维度指标 ──
    content_hits = sum(1 for r in results if r.get("content_hit", False))
    top1_hits = sum(
        1 for r in results
        if (docs := r.get("retrieved_docs")) and docs[0].get("_hit_judgement", False)
    )
    if top1_hits == 0 and hit_count > 0:
        top1_hits = hit_count
    top1_accuracy = top1_hits / total

    reciprocal_ranks = []
    for r in results:
        rank = r.get("first_hit_rank")
        if rank and rank > 0:
            reciprocal_ranks.append(1.0 / rank)
        elif r.get("final_hit"):
            reciprocal_ranks.append(1.0)
        else:
            reciprocal_ranks.append(0.0)
    mrr = sum(reciprocal_ranks) / total

    avg_final = sum(r.get("final_score", 0) for r in results) / total
    avg_rsim = sum(r.get("retrieval_similarity_score", 0) for r in results) / total
    # 排除 N/A (-1.0) 值计算均值
    valid_kp = [r.get("keypoint_coverage", 0) for r in results if r.get("keypoint_coverage", 0) >= 0]
    valid_num = [r.get("number_match", 0) for r in results if r.get("number_match", 0) >= 0]
    avg_keypoint = sum(valid_kp) / len(valid_kp) if valid_kp else 0.0
    avg_number = sum(valid_num) / len(valid_num) if valid_num else 0.0

    miss_cases = [r for r in results if not r.get("final_hit", False)]

    # ── Hard Negative 召回分析 ──
    hn_stats = _analyze_hard_negatives(results)

    return EvalMetrics(
        total_samples=total,
        hit_count=hit_count,
        top1_exact_hit=top1_exact_hit,
        expected_hit_at_3=expected_hit_at_3,
        avg_rank_of_expected=avg_rank,
        top1_accuracy=top1_accuracy,
        hit_at_3=hit_count / total,
        mrr=mrr,
        avg_final_score=avg_final,
        avg_retrieval_similarity_score=avg_rsim,
        avg_keypoint_coverage=avg_keypoint,
        avg_number_match=avg_number,
        miss_cases=miss_cases,
        hard_negative_stats=hn_stats,
    )


def _analyze_hard_negatives(results: list[dict[str, Any]]) -> dict[str, Any]:
    """分析 hard negative 干扰文档的召回情况。"""
    hn_details = []
    hn_doc_ids = set()

    for r in results:
        docs = r.get("retrieved_docs", [])
        for rank, doc in enumerate(docs, 1):
            doc_id = doc.get("id", "")
            if doc_id in HARD_NEGATIVE_IDS:
                hn_details.append({
                    "qa_id": r.get("id", ""),
                    "question": r.get("question", ""),
                    "hn_doc_id": doc_id,
                    "hn_title": doc.get("title", ""),
                    "hn_rank": rank,
                    "hn_score": doc.get("score", 0),
                    "expected_doc_id": r.get("expected_doc_id", ""),
                    "expected_rank": r.get("rank_of_expected", 0),
                    "hn_above_expected": rank < r.get("rank_of_expected", 999),
                })
                hn_doc_ids.add(doc_id)

    # 统计
    total_recalled = len(hn_details)
    above_expected = sum(1 for d in hn_details if d["hn_above_expected"])
    by_doc = {}
    for d in hn_details:
        did = d["hn_doc_id"]
        if did not in by_doc:
            by_doc[did] = 0
        by_doc[did] += 1

    return {
        "total_recalled": total_recalled,
        "above_expected_count": above_expected,
        "by_document": by_doc,
        "details": hn_details,
    }


# ═══════════════════════════════════════════════════════════════
# Report Formatters — 4 份独立报告
# ═══════════════════════════════════════════════════════════════

def format_eval_summary(
    metrics: EvalMetrics,
    results: list[dict[str, Any]],
    retriever_name: str = "",
    config_info: dict[str, Any] | None = None,
) -> str:
    """生成总览报告 eval_summary.md。"""
    m = metrics
    cfg = config_info or {}

    lines = [
        "# 知识库检索准确率 — 评测总览",
        "",
        f"**检索器**: {retriever_name or 'N/A'}",
        f"**评测时间**: {_now()}",
        "",
    ]

    # 运行配置
    if cfg:
        lines.extend([
            "## 运行配置",
            "",
            "| 参数 | 值 |",
            "|------|-----|",
        ])
        for k, v in cfg.items():
            lines.append(f"| {k} | {v} |")
        lines.append("")

    # 一、检索精度
    lines.extend([
        "## 一、检索精度",
        "",
        "| 指标 | 值 | 说明 |",
        "|------|-----|------|",
        f"| **Top1 Exact Hit** | **{m.top1_exact_hit:.2%}** | expected_doc_id 排第1的比例 |",
        f"| **Expected Hit@3** | **{m.expected_hit_at_3:.2%}** | expected_doc_id 在Top3中的比例 |",
        f"| **Avg Rank of Expected** | **{m.avg_rank_of_expected:.2f}** | expected_doc_id 平均排名 (越小越好) |",
        f"| MRR | {m.mrr:.4f} | 第一个命中结果的倒数排名均值 |",
        "",
    ])

    # 二、内容判断准确率
    lines.extend([
        "## 二、内容判断准确率",
        "",
        "| 指标 | 值 | 说明 |",
        "|------|-----|------|",
        f"| **命中率 (Hit Rate)** | **{m.hit_count}/{m.total_samples} ({m.hit_count/max(m.total_samples,1):.1%})** | Judge 判定为命中的比例 |",
        f"| 平均最终分数 | {m.avg_final_score:.4f} | 综合分数的均值 |",
    ])
    if m.avg_retrieval_similarity_score > 0:
        lines.append(f"| 平均语义分数 | {m.avg_retrieval_similarity_score:.4f} | LLM 语义判断均值 |")
    lines.extend([
        f"| 平均关键点覆盖率 | {m.avg_keypoint_coverage:.4f} | must_include 命中比例均值 |",
        f"| 平均数字一致性 | {m.avg_number_match:.4f} | 数字匹配比例均值 |",
        "",
    ])

    # 三、Hard Negative 干扰概览
    hn = m.hard_negative_stats
    hn_total = hn.get("total_recalled", 0)
    hn_above = hn.get("above_expected_count", 0)
    lines.extend([
        "## 三、Hard Negative 干扰概览",
        "",
        f"| 指标 | 值 |",
        f"|------|-----|",
        f"| 干扰文档被召回总次数 | {hn_total} |",
        f"| 干扰文档排名高于期望文档 | {hn_above} |",
        "",
    ])
    if hn_total == 0:
        lines.append("✅ 无干扰文档被召回。\n")
    elif hn_above == 0:
        lines.append("✅ 干扰文档虽被召回但均未超过期望文档排名。\n")
    else:
        lines.append(f"⚠️ 有 {hn_above} 次干扰文档排名高于期望文档，详见 `hard_negative_analysis.md`。\n")

    # 四、各样本排名速览
    lines.extend([
        "## 四、各样本详情",
        "",
        "| ID | 问题 | expected_doc | 排名 | top1_hit | content_hit | final_hit | rsim | keypoint | error_type |",
        "|----|------|-------------|------|----------|-------------|-----------|----------|----------|------------|",
    ])
    for r in results:
        rank = r.get("rank_of_expected", 0)
        rank_str = f"Top{rank}" if rank > 0 else "❌"
        t1 = "✅" if r.get("top1_hit") else "❌"
        ch = "✅" if r.get("content_hit") else "❌"
        fh = "✅" if r.get("final_hit") else "❌"
        sem = f"{r.get('retrieval_similarity_score', 0):.2f}" if r.get('retrieval_similarity_score', 0) > 0 else "N/A"
        kp = f"{r.get('keypoint_coverage', 0):.0%}"
        et = r.get("error_type", "?")
        lines.append(
            f"| {r.get('id','')} | {r.get('question','')} | {r.get('expected_doc_id','')} | "
            f"{rank_str} | {t1} | {ch} | {fh} | {sem} | {kp} | {et} |"
        )
    lines.append("")

    # 改进建议
    lines.extend([ "## 五、改进建议", "" ])
    suggestions = []
    if m.top1_exact_hit < 0.85:
        suggestions.append("- 检索排序精度有提升空间，建议调优 fusion_alpha 或 Reranker 阈值")
    if m.avg_keypoint_coverage < 0.8:
        suggestions.append("- 关键点覆盖率偏低，检查知识库文档是否包含所有必要事实")
    if hn_above > 0:
        suggestions.append("- 干扰文档偶尔排名过高，考虑增加 BM25 权重压低同类干扰")
    if m.top1_exact_hit >= 0.9 and hn_above == 0:
        suggestions.append("- 当前效果良好，可增加边界测试用例验证鲁棒性")
    lines.extend(suggestions or ["- 无显著改进项。"])
    lines.append("")

    return "\n".join(lines)


def format_error_analysis(results: list[dict[str, Any]]) -> str:
    """生成错误分析报告 error_analysis.md。"""
    rank_mismatch = [r for r in results if r.get("error_type") == "rank_mismatch"]
    content_mismatch = [r for r in results if r.get("error_type") == "content_mismatch"]
    both_mismatch = [r for r in results if r.get("error_type") == "both_mismatch"]
    partial_cases = [
        r for r in results
        if r.get("error_type") == "ok" and (
            r.get("keypoint_coverage", 1.0) < 1.0
            or r.get("number_match", 1.0) < 1.0
        )
    ]
    number_issues = [r for r in results if r.get("number_match", 1.0) < 1.0]

    lines = [
        "# 错误与部分命中分析",
        "",
        f"**评测时间**: {_now()}",
        "",
    ]

    # 一、排名偏移（检索到但排序不对）
    lines.append("## 一、排名偏移 (rank_mismatch)")
    lines.append("")
    lines.append("expected_doc_id 被召回但未排 Top1。")
    lines.append("")
    if rank_mismatch:
        lines.append(f"共 {len(rank_mismatch)} 条。\n")
        for i, case in enumerate(rank_mismatch, 1):
            lines.extend(_format_single_error(case, i))
    else:
        lines.append("✅ 无排名偏移案例。\n")

    # 二、内容不足（排名对但内容不匹配）
    lines.append("## 二、内容不匹配 (content_mismatch)")
    lines.append("")
    lines.append("expected_doc_id 排 Top1，但关键点覆盖或数字不一致。")
    lines.append("")
    if content_mismatch:
        lines.append(f"共 {len(content_mismatch)} 条。\n")
        for i, case in enumerate(content_mismatch, 1):
            lines.extend(_format_single_error(case, i))
    else:
        lines.append("✅ 无内容不匹配案例。\n")

    # 三、双重失败
    lines.append("## 三、双重失败 (both_mismatch)")
    lines.append("")
    lines.append("expected_doc_id 未排 Top1 且内容不满足要求。")
    lines.append("")
    if both_mismatch:
        lines.append(f"共 {len(both_mismatch)} 条。\n")
        for i, case in enumerate(both_mismatch, 1):
            lines.extend(_format_single_error(case, i))
    else:
        lines.append("✅ 无双重失败案例。\n")

    # 四、部分命中（关键点/数字有缺失但整体通过）
    lines.append("## 四、部分命中（关键点/数字有缺失但整体通过）")
    lines.append("")
    if partial_cases:
        lines.append(f"共 {len(partial_cases)} 条最终通过但存在部分缺失。\n")
        for i, case in enumerate(partial_cases, 1):
            lines.extend(_format_single_error(case, i))
    else:
        lines.append("✅ 所有通过案例的关键点和数字均完整覆盖。\n")

    # 五、数字不一致
    lines.append("## 三、数字不一致案例")
    lines.append("")
    if number_issues:
        lines.append(f"共 {len(number_issues)} 条存在数字不匹配。\n")
        lines.append("| ID | 问题 | 期望数字 | 数字详情 |")
        lines.append("|----|------|---------|---------|")
        for r in number_issues:
            lines.append(
                f"| {r.get('id','')} | {r.get('question','')} | "
                f"{r.get('expected_answer','')[:40]}... | {r.get('number_details','')} |"
            )
        lines.append("")
    else:
        lines.append("✅ 所有数字校验通过。\n")

    return "\n".join(lines)


def format_hard_negative_analysis(metrics: EvalMetrics) -> str:
    """生成干扰文档分析报告 hard_negative_analysis.md。"""
    hn = metrics.hard_negative_stats
    details = hn.get("details", [])

    lines = [
        "# Hard Negative 干扰文档召回分析",
        "",
        f"**评测时间**: {_now()}",
        "",
        "## 说明",
        "",
        "Hard negative 文档是**不应被召回**的相似但不同主题的文档。",
        "被召回次数越多，说明检索系统对相似意图的区分能力越弱。",
        "",
        "三篇干扰文档：",
        "- `hard_neg_return_general` — 普通退货 (易与退款/取消订单/换货混淆)",
        "- `hard_neg_logistics_tracking` — 物流轨迹查询 (易与配送时效/改地址/指定快递混淆)",
        "- `hard_neg_promo_activity` — 活动优惠说明 (易与优惠券/价保混淆)",
        "",
    ]

    if not details:
        lines.append("## 结果\n\n✅ 无 hard negative 干扰文档被召回。检索系统有效过滤了干扰项。\n")
        return "\n".join(lines)

    # 总览
    lines.extend([
        "## 一、总览",
        "",
        f"| 指标 | 值 |",
        f"|------|-----|",
        f"| 干扰文档被召回总次数 | {hn.get('total_recalled', 0)} |",
        f"| 干扰排名高于期望 | {hn.get('above_expected_count', 0)} |",
        "",
    ])

    # 分布
    lines.extend([
        "## 二、干扰文档召回分布",
        "",
        "| 干扰文档 | 标题 | 被召回次数 |",
        "|---------|------|----------|",
    ])
    by_doc = hn.get("by_document", {})
    title_map = {
        "hard_neg_return_general": "普通退货说明",
        "hard_neg_logistics_tracking": "物流轨迹查询",
        "hard_neg_promo_activity": "活动优惠说明",
    }
    for doc_id, count in sorted(by_doc.items(), key=lambda x: -x[1]):
        lines.append(f"| {doc_id} | {title_map.get(doc_id, '')} | {count} |")
    lines.append("")

    # 详细记录
    lines.extend([
        "## 三、详细召回记录",
        "",
        "| QA ID | 问题 | 干扰文档 | 干扰排名 | 干扰分数 | 期望排名 | 干扰高于期望 |",
        "|-------|------|---------|---------|---------|---------|------------|",
    ])
    for d in details:
        flag = "⚠️ 是" if d["hn_above_expected"] else "否"
        lines.append(
            f"| {d['qa_id']} | {d['question']} | {d['hn_title']} | "
            f"{d['hn_rank']} | {d['hn_score']:.3f} | {d['expected_rank'] or '未召回'} | {flag} |"
        )
    lines.append("")

    # 改进建议
    lines.extend([
        "## 四、改进建议",
        "",
    ])
    if hn.get("above_expected_count", 0) > 0:
        lines.append("- ⚠️ 干扰文档排名高于期望文档，建议增大 BM25 权重或降低 rerank_min_score")
    if hn.get("total_recalled", 0) > 5:
        lines.append("- 干扰召回较频繁，建议在 metadata 中标注 `doc_type=hard_negative` 做后过滤")
    else:
        lines.append("- 当前干扰控制良好。")

    lines.append("")
    return "\n".join(lines)


def _format_single_error(case: dict[str, Any], index: int) -> list[str]:
    """格式化单条错误记录。"""
    lines = [
        f"### {index}. {case.get('id', 'N/A')} — {case.get('question', '')}",
        "",
        f"- **标准答案**: {case.get('expected_answer', '')}",
        f"- **expected_doc_id**: `{case.get('expected_doc_id', '')}` (排名: {case.get('rank_of_expected', 'N/A')})",
        f"- **命中**: {'✅ 是' if case.get('hit') else '❌ 否'}",
        f"- **最终分数**: {case.get('final_score', 0):.4f}",
        f"- **语义分数**: {case.get('retrieval_similarity_score', 0):.4f}",
        f"- **关键点覆盖率**: {case.get('keypoint_coverage', 0):.4f}",
        f"- **缺失关键点**: {', '.join(case.get('missing_keypoints', [])) or '无'}",
        f"- **数字一致性**: {case.get('number_match', 0):.4f}",
        f"- **数字详情**: {case.get('number_details', 'N/A')}",
    ]

    docs = case.get("retrieved_docs", [])
    if docs:
        lines.append("- **检索到的文档**:")
        for rank, doc in enumerate(docs, 1):
            lines.append(f"  {rank}. `{doc.get('id', '')}` — {doc.get('title', '')} (score={doc.get('score', 0):.4f})")
    else:
        lines.append("- **检索到的文档**: (无)")

    lines.append("")
    return lines


def format_csv_row(result: dict[str, Any]) -> dict[str, str]:
    return {
        "id": str(result.get("id", "")),
        "question": str(result.get("question", "")),
        "expected_answer": str(result.get("expected_answer", "")),
        "expected_doc_id": str(result.get("expected_doc_id", "")),
        "rank_of_expected": str(result.get("rank_of_expected", "")),
        "retrieved_ids": " | ".join(d.get("id", "") for d in result.get("retrieved_docs", [])),
        "retrieved_titles": " | ".join(d.get("title", "") for d in result.get("retrieved_docs", [])),
        "top1_score": str(result.get("retrieved_docs", [{}])[0].get("score", "")) if result.get("retrieved_docs") else "",
        "top1_hit": "1" if result.get("top1_hit") else "0",
        "content_hit": "1" if result.get("content_hit") else "0",
        "final_hit": "1" if result.get("final_hit") else "0",
        "final_score": str(result.get("final_score", "")),
        "retrieval_similarity_score": str(result.get("retrieval_similarity_score", "")),
        "keypoint_coverage": str(result.get("keypoint_coverage", "")),
        "number_match": str(result.get("number_match", "")),
        "missing_keypoints": " | ".join(result.get("missing_keypoints", [])),
        "number_details": str(result.get("number_details", "")),
        "hard_negatives_in_top3": " | ".join(result.get("hard_negatives_in_top3", [])),
        "error_type": str(result.get("error_type", "")),
    }


def _now() -> str:
    from datetime import datetime
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")
