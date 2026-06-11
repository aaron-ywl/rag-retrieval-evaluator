"""混合命中判断引擎。

综合三种方法判断检索内容是否命中标准答案：
1. 语义相似度 (50%) - 期望答案与检索内容的 embedding cosine similarity
2. 关键点覆盖率 (35%) - must_include 关键点在检索内容中出现比例
3. 数字一致性 (15%) - 时间/金额/比例等数字是否一致

No-LLM: 语义维度用 embedding cosine(expected_answer, retrieved_content)
LLM:    语义维度用 Qwen3.5-Plus 判断检索内容是否足以支撑标准答案

最终分数 = 0.30 × semantic + 0.55 × keypoint + 0.15 × number
命中阈值: >= 0.75
关键点覆盖率硬门槛: >= 0.6（低于此值直接判未命中）
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from typing import Optional

import structlog
from openai import OpenAI

logger = structlog.get_logger(__name__)

# ── 权重配置 ──
SEMANTIC_WEIGHT = 0.30
KEYPOINT_WEIGHT = 0.55
NUMBER_WEIGHT = 0.15
HIT_THRESHOLD = 0.75
KEYPOINT_COVERAGE_THRESHOLD = 0.6  # 关键点覆盖率硬门槛

# ── 关键点别名映射 ──
KEYPOINT_ALIASES: dict[str, list[str]] = {
    "订单详情页": ["订单详情", "详情页", "订单页面"],
    "登录页": ["登录页面", "登录入口"],
    "APP首页": ["首页", "APP"],
    "领券中心": ["领券", "领券入口"],
    "商品详情页": ["商品详情", "商品页面"],
    "积分商城": ["积分兑换", "积分商"],
    "售后入口": ["售后", "售后页"],
    "申请退款": ["退款", "退款申请", "点击退款"],
    "申请退货": ["退货", "退货申请"],
    "申请发票": ["发票", "开发票", "开票"],
    "申请价保": ["价保", "价格保护"],
    "到货提醒": ["到货通知", "补货提醒"],
    "修改地址": ["改地址", "修改收货地址", "修改收货"],
    "直接取消": ["取消订单", "取消"],
    "拒收": ["拒收包裹", "拒绝签收"],
    "补发": ["补发商品", "重新发货"],
    "未发货": ["尚未发货", "还没发货", "没有发货", "没发货"],
    "已发货": ["已经发货", "已发出"],
    "签收后申请退货": ["签收后退货", "签收后申请", "退货申请"],
    "手机验证码": ["验证码", "短信验证码", "手机验证"],
    "手机号变更": ["手机号更换", "更换手机号", "变更手机号"],
    "普通快递": ["普通配送", "一般快递", "标准快递"],
    "微信": ["微信支付"],
    "支付宝": ["支付宝支付"],
    "银行卡": ["银行卡支付", "储蓄卡"],
    "花呗": ["花呗支付"],
    "货到付款": ["货到付"],
    "暂不支持指定": ["不支持指定", "不支持", "无法指定"],
    "商家尽量配合": ["尽量配合", "商家配合", "配合"],
    "消费金额": ["消费额", "累计消费"],
    "自动计算": ["自动升级", "系统自动"],
    "系统自动审核": ["自动审核", "系统审核"],
    "购买后15天内": ["15天内", "购买后15天", "15天"],
    "降价": ["价格下降", "价格降低"],
    "退差价": ["退还差价", "退款差价", "差价退款"],
    "开箱视频": ["开箱", "视频", "开箱录像"],
    "问题照片": ["照片", "商品照片", "问题图片"],
    "运费由商家承担": ["运费商家承担", "商家承担运费", "运费由商家"],
    "人工客服": ["客服", "联系客服", "人工"],
    "忘记密码": ["密码找回", "找回密码"],
    "重置": ["重设", "重新设置"],
    "补货后通知": ["补货后", "通知", "提醒通知"],
    "兑换礼品": ["兑换", "礼品兑换", "兑换商品"],
    "银卡满1000元": ["满1000元", "1000元升级银卡", "1000元", "升级为银卡"],
    "金卡满5000元": ["满5000元", "5000元升级金卡", "5000元", "升级为金卡"],
    "铂金满20000元": ["满20000元", "20000元升级铂金", "20000元", "升级为铂金"],
    "签收7天内": ["7天内", "签收后7天", "7天"],
    "换货": ["换货", "换货申请", "申请换货"],
    "尝试拦截": ["拦截改派", "改派尝试", "拦截或改派"],
    "不保证成功": ["不保证", "不一定成功", "无法保证"],
}

_ALIAS_TO_CANONICAL: dict[str, str] = {}
for _canonical, _aliases in KEYPOINT_ALIASES.items():
    for _a in _aliases:
        _ALIAS_TO_CANONICAL[_a] = _canonical


@dataclass
class JudgementResult:
    """单条评测判断结果。"""
    hit: bool
    final_score: float
    retrieval_similarity_score: float  # 期望答案与检索内容的语义相似度
    keypoint_coverage: float
    number_match: float
    matched_keypoints: list[str] = field(default_factory=list)
    missing_keypoints: list[str] = field(default_factory=list)
    number_details: str = ""
    reasoning: str = ""


class Judge:
    """混合命中判断器。"""

    JUDGE_SYSTEM_PROMPT = """你是一个知识库检索质量评估专家。你的任务是判断：给定检索到的知识库内容，是否足以支撑或推导出标准答案。

评估标准：
- 如果检索内容包含了标准答案中的所有关键事实（操作入口、条件、时限、金额等），给高分 (0.8-1.0)
- 如果检索内容包含部分关键事实但缺失重要细节，给中等分 (0.4-0.7)
- 如果检索内容与问题相关但不包含标准答案的关键事实，给低分 (0.1-0.3)
- 如果检索内容完全不相关或包含错误信息，给0分

注意：
- 检索内容不需要逐字匹配标准答案，只要关键事实被覆盖即可
- 如果检索内容包含与标准答案矛盾的信息，应大幅扣分
- 数字（天数、金额、比例）必须一致，不一致则视为未命中

请以 JSON 格式返回，只包含以下字段：
{"score": 0.85, "reasoning": "检索内容包含了退款入口、操作步骤和处理时效，关键事实完整覆盖。"}"""

    def __init__(self):
        from pydantic_settings import BaseSettings

        class _Settings(BaseSettings):
            openai_api_key: str = ""
            openai_base_url: str = "https://www.aiping.cn/api/v1"
            openai_model: str = "Qwen3.5-Plus"
            embedding_model: str = "Qwen3-Embedding-8B"

            class Config:
                env_file = ".env"
                env_file_encoding = "utf-8"
                extra = "allow"

        settings = _Settings()  # type: ignore[call-arg]
        self._client = OpenAI(base_url=settings.openai_base_url, api_key=settings.openai_api_key)
        self._model = settings.openai_model
        self._embedding_model = settings.embedding_model
        self._emb_cache: dict[str, list[float]] = {}
        self._golden_qa: list[dict] | None = None

    # ------------------------------------------------------------------
    # 关键点查找（CLI 和前端统一入口）
    # ------------------------------------------------------------------

    def _resolve_keypoints(self, expected_answer: str) -> list[str]:
        """从 golden_qa.json 查找匹配的 must_include 关键点。

        CLI 和前端都走这个函数，保证关键点来源一致。
        精确匹配优先，否则 LCS 模糊匹配（相似度 ≥ 0.7）。
        """
        if self._golden_qa is None:
            import json
            from pathlib import Path
            qa_path = Path(__file__).parent.parent / "data" / "golden_qa.json"
            with open(qa_path, "r", encoding="utf-8") as f:
                self._golden_qa = json.load(f)

        text = expected_answer.strip()

        # 1. 精确匹配
        for entry in self._golden_qa:
            if text == entry.get("answer", "").strip():
                return entry.get("must_include", [])

        # 2. LCS 模糊匹配
        best_ratio, best_entry = 0.0, None
        for entry in self._golden_qa:
            ratio = self._lcs_ratio(text, entry.get("answer", "").strip())
            if ratio > best_ratio:
                best_ratio = ratio
                best_entry = entry

        if best_entry and best_ratio >= 0.7:
            return best_entry.get("must_include", [])

        return []

    @staticmethod
    def _lcs_ratio(a: str, b: str) -> float:
        """最长公共子序列长度 / 较长字符串长度。"""
        m, n = len(a), len(b)
        if m == 0 or n == 0:
            return 0.0
        prev = [0] * (n + 1)
        for i in range(1, m + 1):
            curr = [0] * (n + 1)
            for j in range(1, n + 1):
                curr[j] = prev[j - 1] + 1 if a[i - 1] == b[j - 1] else max(prev[j], curr[j - 1])
            prev = curr
        return prev[n] / max(m, n)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def fast_judge(
        self,
        retrieved_contents: list[str],
        expected_answer: str,
        must_include: list[str],
    ) -> JudgementResult:
        """快速判断（不调 LLM）。

        semantic_score = embedding_cosine(expected_answer, combined_retrieved_content)

        关键点两级检查:
        1. 每个 golden keypoint 先在用户答案中确认是否存在（别名匹配）
           - 不存在 → 用户改掉了，直接算缺失
        2. 存在的 keypoint 再去检索内容中查（别名匹配）
           - 命中 → matched
           - 不命中 → missing
        覆盖率 = matched / total_golden（分母始终为 golden keypoint 总数）
        """
        combined = "\n\n---\n\n".join(
            f"[文档{i+1}] {c}" for i, c in enumerate(retrieved_contents)
        ) if retrieved_contents else ""

        semantic_score = self._answer_content_similarity(expected_answer, combined)

        # —— keypoint（两级检查）——
        # must_include 为空时从 golden_qa 自动查找（CLI 和前端统一）
        if not must_include:
            must_include = self._resolve_keypoints(expected_answer)
        has_keypoints = bool(must_include)
        if has_keypoints:
            kp_cov, matched, missing = self._keypoint_coverage_two_step(
                combined, must_include, expected_answer
            )
        else:
            kp_cov, matched, missing = -1.0, [], []

        num_match, num_details = self._number_match(expected_answer, combined)
        has_numbers = num_details != "无关键数字需要校验"
        if not has_numbers:
            num_match = -1.0

        if has_keypoints and has_numbers:
            final = SEMANTIC_WEIGHT * semantic_score + KEYPOINT_WEIGHT * kp_cov + NUMBER_WEIGHT * num_match
            reason = "semantic(embed) + keypoint + number"
        elif has_keypoints:
            final = 0.30 * semantic_score + 0.70 * kp_cov
            reason = "semantic(embed) + keypoint (无数字)"
        elif has_numbers:
            final = 0.70 * semantic_score + 0.30 * num_match
            reason = "semantic(embed) + number (无关键点)"
        else:
            final = semantic_score
            reason = "⚠️ 无可信关键点与数字，仅有语义相似度，结果不可靠"

        hit = final >= HIT_THRESHOLD and (has_keypoints or has_numbers)

        return JudgementResult(
            hit=hit,
            final_score=round(final, 4),
            retrieval_similarity_score=round(semantic_score, 4),
            keypoint_coverage=round(kp_cov, 4),
            number_match=round(num_match, 4),
            matched_keypoints=matched,
            missing_keypoints=missing,
            number_details=num_details,
            reasoning=reason,
        )

    def _keypoint_coverage_two_step(
        self, retrieved_content: str, must_include: list[str], expected_answer: str,
    ) -> tuple[float, list[str], list[str]]:
        """两级关键点检查。

        Step 1（严格）: keypoint 必须作为完整短语在用户答案中出现。
                      只有别名表中的等价词才算变体，不做子串拆分。
        Step 2（宽松）: 通过 Step 1 的 keypoint，用别名+子串去检索内容中查。
        覆盖率 = (Step 2 命中数) / (golden 总数)
        """
        total = len(must_include)
        if total == 0:
            return -1.0, [], []

        rt_text = retrieved_content.lower()
        rt_clean = re.sub(r"\s+", "", rt_text)
        ans_text = expected_answer.lower()
        ans_clean = re.sub(r"\s+", "", ans_text)

        matched = []
        missing = []

        for kp in must_include:
            # Step 1（严格）: keypoint 或其别名作为完整短语在答案中？
            if not self._phrase_in_text(kp, ans_clean, ans_text):
                missing.append(kp)
                continue
            # Step 2（宽松）: 在检索内容中？
            if self._alias_match(kp, rt_clean, rt_text):
                matched.append(kp)
            else:
                missing.append(kp)

        coverage = len(matched) / total
        return coverage, matched, missing

    @staticmethod
    def _phrase_in_text(canonical: str, clean_text: str, raw_text: str) -> bool:
        """Step 1 匹配: canonical 或其别名（>=3字）作为子串出现在文本中。

        不做滑动窗口拆分——只检查完整短语。
        如 canonical="补货后通知"，alias"补货后"≥3字→匹配"补货后会通知您"。
        但 canonical="申请退款"，alias"退款"只有2字→跳过→不匹配"退款原因"。
        """
        # 先试 canonical 本身
        if re.sub(r"\s+", "", canonical.lower()) in clean_text:
            return True
        # 再试别名（只取>=3字的，避免"退款"匹配到"退款原因"）
        for alias in KEYPOINT_ALIASES.get(canonical, []):
            if len(alias) >= 3:
                if re.sub(r"\s+", "", alias.lower()) in clean_text:
                    return True
        return False

    def judge(
        self,
        question: str,
        retrieved_contents: list[str],
        expected_answer: str,
        must_include: list[str],
    ) -> JudgementResult:
        """LLM 语义判断。

        与 fast_judge 完全相同的结构和公式，只有 semantic_score 来源不同:
        - fast_judge: embedding cosine(expected_answer, content)
        - judge:      Qwen3.5-Plus 判断检索内容是否足以支撑标准答案
        """
        combined_retrieval = "\n\n---\n\n".join(
            f"[文档{i+1}] {c}" for i, c in enumerate(retrieved_contents)
        ) if retrieved_contents else "(无检索结果)"

        # —— keypoint（两级检查，同 fast_judge）——
        if not must_include:
            must_include = self._resolve_keypoints(expected_answer)
        has_keypoints = bool(must_include)
        if has_keypoints:
            kp_cov, matched, missing = self._keypoint_coverage_two_step(
                combined_retrieval, must_include, expected_answer
            )
        else:
            kp_cov, matched, missing = -1.0, [], []

        # 硬门槛
        if has_keypoints and kp_cov < KEYPOINT_COVERAGE_THRESHOLD:
            return JudgementResult(
                hit=False, final_score=round(kp_cov, 4),
                retrieval_similarity_score=0.0,
                keypoint_coverage=round(kp_cov, 4),
                number_match=-1.0, matched_keypoints=matched,
                missing_keypoints=missing,
                number_details=f"关键点覆盖率 {kp_cov:.0%} < {KEYPOINT_COVERAGE_THRESHOLD:.0%}",
                reasoning="关键点覆盖率不达标，跳过 LLM",
            )

        # —— semantic: LLM ——
        semantic_score = self._llm_semantic_score(question, combined_retrieval, expected_answer)

        # —— number ——
        num_match, num_details = self._number_match(expected_answer, combined_retrieval)
        has_numbers = num_details != "无关键数字需要校验"
        if not has_numbers:
            num_match = -1.0

        # —— 自适应公式（同 fast_judge）——
        if has_keypoints and has_numbers:
            final = SEMANTIC_WEIGHT * semantic_score + KEYPOINT_WEIGHT * kp_cov + NUMBER_WEIGHT * num_match
            reason = "LLM + keypoint + number"
        elif has_keypoints:
            final = 0.30 * semantic_score + 0.70 * kp_cov
            reason = "LLM + keypoint (无数字)"
        elif has_numbers:
            final = 0.70 * semantic_score + 0.30 * num_match
            reason = "LLM + number (无关键点)"
        else:
            final = semantic_score
            reason = "⚠️ 无可信关键点与数字，仅有 LLM 语义分，结果不可靠"

        hit = final >= HIT_THRESHOLD and (has_keypoints or has_numbers)

        result = JudgementResult(
            hit=hit, final_score=round(final, 4),
            retrieval_similarity_score=round(semantic_score, 4),
            keypoint_coverage=round(kp_cov, 4),
            number_match=round(num_match, 4),
            matched_keypoints=matched, missing_keypoints=missing,
            number_details=num_details, reasoning=reason,
        )
        logger.info("judge.llm", question=question[:40], hit=hit,
                     final_score=result.final_score, llm_semantic=result.retrieval_similarity_score)
        return result

    # ------------------------------------------------------------------
    # Public helper
    # ------------------------------------------------------------------

    def check_keypoint_coverage(
        self, retrieved_content: str, must_include: list[str],
    ) -> tuple[float, list[str], list[str]]:
        return self._keypoint_coverage(retrieved_content, must_include)

    # ------------------------------------------------------------------
    # 语义: embedding cosine(expected_answer, retrieved_content)
    # ------------------------------------------------------------------

    def _answer_content_similarity(self, answer: str, content: str) -> float:
        """计算 expected_answer 与 retrieved_content 的 embedding cosine similarity。

        这是「核心语义维度」：期望答案变了，这个分数一定会变。
        """
        try:
            a_emb = self._embed(answer)
            c_emb = self._embed(content)
        except Exception:
            return 0.5  # 降级

        dot = sum(x * y for x, y in zip(a_emb, c_emb))
        na = math.sqrt(sum(x * x for x in a_emb))
        nc = math.sqrt(sum(y * y for y in c_emb))
        if na == 0 or nc == 0:
            return 0.0
        return round(max(0.0, min(1.0, dot / (na * nc))), 4)

    def _embed(self, text: str) -> list[float]:
        """带缓存的 embedding 调用。"""
        if text in self._emb_cache:
            return self._emb_cache[text]
        extra_body = {
            "provider": {
                "only": [], "order": [], "sort": None,
                "input_price_range": [0, 0], "output_price_range": [],
                "input_length_range": [], "output_length_range": [],
                "throughput_range": [], "latency_range": [],
            },
            "consume_type": "api",
        }
        resp = self._client.embeddings.create(
            model=self._embedding_model, input=[text], extra_body=extra_body,
        )
        emb = resp.data[0].embedding
        self._emb_cache[text] = emb
        return emb

    # ------------------------------------------------------------------
    # LLM 语义判断
    # ------------------------------------------------------------------

    def _llm_semantic_score(self, question: str, retrieved_content: str, expected_answer: str) -> float:
        user_prompt = f"""请评估以下检索结果是否命中标准答案。

【用户问题】
{question}

【标准答案】
{expected_answer}

【检索到的知识库内容】
{retrieved_content}

请给出0-1之间的分数和简短理由。"""
        try:
            resp = self._client.chat.completions.create(
                model=self._model,
                messages=[{"role": "system", "content": self.JUDGE_SYSTEM_PROMPT},
                          {"role": "user", "content": user_prompt}],
                temperature=0.1, response_format={"type": "json_object"},
            )
            data = json.loads(resp.choices[0].message.content or "{}")
            score = float(data.get("score", 0.5))
            logger.debug("llm_judge", score=score, reasoning=data.get("reasoning", "")[:100])
            return max(0.0, min(1.0, score))
        except Exception:
            logger.exception("llm_judge.failed")
            return 0.5

    # ------------------------------------------------------------------
    # 关键点覆盖率
    # ------------------------------------------------------------------

    def _keypoint_coverage(
        self, retrieved_content: str, must_include: list[str],
    ) -> tuple[float, list[str], list[str]]:
        if not must_include:
            return 1.0, [], []
        text = retrieved_content.lower()
        clean_text = re.sub(r"\s+", "", text)
        matched, missing = [], []
        for kp in must_include:
            if self._alias_match(kp, clean_text, text):
                matched.append(kp)
            else:
                missing.append(kp)
        return len(matched) / len(must_include), matched, missing

    @staticmethod
    def _alias_match(canonical: str, clean_text: str, raw_text: str) -> bool:
        candidates = [canonical] + KEYPOINT_ALIASES.get(canonical, [])
        for cand in candidates:
            cand_clean = re.sub(r"\s+", "", cand.lower())
            if cand_clean in clean_text:
                return True
            nums = re.findall(r"\d+", cand_clean)
            non_num_parts = [p for p in re.split(r"\d+", cand_clean) if len(p) >= 2]
            if nums:
                if not all(n in raw_text for n in nums):
                    continue
                if non_num_parts and not any(p in clean_text for p in non_num_parts):
                    continue
                if all(n in raw_text for n in nums):
                    return True
            if not nums and len(cand_clean) >= 3:
                for w in [len(cand_clean), len(cand_clean) - 1, max(2, len(cand_clean) // 2)]:
                    for s in range(len(cand_clean) - w + 1):
                        if cand_clean[s:s + w] in clean_text:
                            return True
        return False

    # ------------------------------------------------------------------
    # 数字一致性
    # ------------------------------------------------------------------

    def _number_match(self, expected_answer: str, retrieved_content: str) -> tuple[float, str]:
        expected_nums = self._extract_numbers_with_context(expected_answer)
        retrieved_nums = self._extract_numbers_with_context(retrieved_content)
        details_parts = []
        for ctx, num_str in expected_nums:
            found = any(r_num == num_str for _, r_num in retrieved_nums)
            details_parts.append(f"{'✓' if found else '✗'} {ctx}: {num_str}{'' if found else '，检索内容中未找到'}")
        if not expected_nums:
            return 1.0, "无关键数字需要校验"
        score = sum(1 for d in details_parts if d.startswith("✓")) / len(expected_nums)
        return score, "; ".join(details_parts)

    @staticmethod
    def _extract_numbers_with_context(text: str) -> list[tuple[str, str]]:
        results = []
        for m in re.finditer(r"(\d+[-~至到]\d+)\s*[天个]?", text):
            results.append(("天数范围", m.group(1)))
        for m in re.finditer(r"(\d+)\s*天", text):
            results.append(("天数", m.group(1)))
        for m in re.finditer(r"(\d+)\s*元", text):
            results.append(("金额", m.group(1)))
        if "积分" in text:
            for m in re.finditer(r"(\d+)\s*积分.*?(\d+)\s*元", text):
                results.append(("积分比", f"{m.group(1)}:{m.group(2)}"))
        for m in re.finditer(r"(\d+)\s*个?月", text):
            results.append(("月数", m.group(1)))
        return results
