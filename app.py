#!/usr/bin/env python3
"""FastAPI 检索 + 评测服务。

两个模式:
  - No-LLM: retrieval_similarity_score 复用 Reranker Cross-Encoder 分数
  - LLM:    retrieval_similarity_score 用 Qwen3.5-Plus 语义判断

访问 http://localhost:9001 打开 Web 评测界面。
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).parent))

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from retrievers import ChromaRetriever, HTTPRetriever
from evaluator import Judge

app = FastAPI(title="知识库检索评测工具", version="2.0.0")

# ── 全局实例 ──
retriever: ChromaRetriever | None = None
judge: Judge | None = None


def get_retriever() -> ChromaRetriever:
    global retriever
    if retriever is None:
        retriever = ChromaRetriever()
    return retriever


def get_judge() -> Judge:
    global judge
    if judge is None:
        judge = Judge()
    return judge


# ── 数据模型 ──

class EvaluateRequest(BaseModel):
    query: str = Field(..., min_length=1, description="用户问题")
    expected_answer: str = Field(..., min_length=1, description="期望标准答案")
    top_k: int = Field(3, ge=1, le=10)
    endpoint: str = Field("", description="HTTP 检索服务端点（仅 http 模式需要）")


class EvalResult(BaseModel):
    query: str
    expected_answer: str
    retrieved_docs: list[dict]
    top1_score: float
    hit: bool
    mode: str
    final_score: float
    retrieval_similarity_score: float
    keypoint_coverage: float
    number_match: float
    matched_keypoints: list[str]
    missing_keypoints: list[str]
    number_details: str
    reasoning: str


class BatchEvalRequest(BaseModel):
    samples: list[dict]  # [{question, answer, must_include}]


# ── 路由 ──

@app.get("/", response_class=HTMLResponse)
def index():
    return _PAGE


# ── /retrieve 所需模型 ──

class RetrieveRequest(BaseModel):
    query: str
    top_k: int = 3


class RetrieveResult(BaseModel):
    id: str
    kb_id: str = ""
    title: str = ""
    category: str = ""
    content: str
    score: float


class RetrieveResponse(BaseModel):
    results: list[RetrieveResult]


@app.post("/retrieve", response_model=RetrieveResponse)
def retrieve(req: RetrieveRequest):
    """检索知识库文档 — 供 HTTPRetriever 对接。

    POST /retrieve
    {"query": "怎么申请退款？", "top_k": 3}
    """
    results = get_retriever().retrieve(query=req.query, top_k=req.top_k)
    return RetrieveResponse(results=[RetrieveResult(**r) for r in results])


@app.post("/evaluate/no-llm", response_model=EvalResult)
def evaluate_no_llm(req: EvaluateRequest):
    """No-LLM 评测: Reranker 语义分 + 关键点覆盖 + 数字一致性."""
    r = get_retriever()
    j = get_judge()
    docs = r.retrieve(req.query, top_k=req.top_k)
    if not docs:
        raise HTTPException(500, "检索无结果")

    contents = [d["content"] for d in docs]
    result = j.fast_judge(contents, req.expected_answer, [])

    return EvalResult(
        query=req.query,
        expected_answer=req.expected_answer,
        retrieved_docs=_fmt_docs(docs),
        top1_score=docs[0].get("score", 0.0),
        hit=result.hit,
        mode="No-LLM (Reranker)",
        final_score=result.final_score,
        retrieval_similarity_score=result.retrieval_similarity_score,
        keypoint_coverage=result.keypoint_coverage,
        matched_keypoints=result.matched_keypoints,
        number_match=result.number_match,
        missing_keypoints=result.missing_keypoints,
        number_details=result.number_details,
        reasoning=result.reasoning,
    )


@app.post("/evaluate/llm", response_model=EvalResult)
def evaluate_llm(req: EvaluateRequest):
    """LLM 评测: Qwen3.5-Plus 语义判断 + 关键点覆盖 + 数字一致性."""
    r = get_retriever()
    j = get_judge()
    docs = r.retrieve(req.query, top_k=req.top_k)
    if not docs:
        raise HTTPException(500, "检索无结果")

    contents = [d["content"] for d in docs]
    result = j.judge(req.query, contents, req.expected_answer, [])

    return EvalResult(
        query=req.query,
        expected_answer=req.expected_answer,
        retrieved_docs=_fmt_docs(docs),
        top1_score=docs[0].get("score", 0.0),
        hit=result.hit,
        mode="LLM (Qwen3.5-Plus)",
        final_score=result.final_score,
        retrieval_similarity_score=result.retrieval_similarity_score,
        keypoint_coverage=result.keypoint_coverage,
        matched_keypoints=result.matched_keypoints,
        number_match=result.number_match,
        missing_keypoints=result.missing_keypoints,
        number_details=result.number_details,
        reasoning=result.reasoning,
    )


@app.post("/evaluate/http", response_model=EvalResult)
def evaluate_http(req: EvaluateRequest):
    """HTTP 模式评测: 走外部检索服务 + 关键点覆盖 + 数字一致性."""
    j = get_judge()
    endpoint = req.endpoint or "http://localhost:9001/retrieve"
    http_retriever = HTTPRetriever(endpoint=endpoint)
    docs = http_retriever.retrieve(req.query, top_k=req.top_k)
    if not docs:
        raise HTTPException(500, f"外部检索服务无结果: {endpoint}")

    contents = [d["content"] for d in docs]
    top1_score = docs[0].get("score", 0.0)
    result = j.fast_judge(contents, req.expected_answer, [])

    return EvalResult(
        query=req.query, expected_answer=req.expected_answer,
        retrieved_docs=_fmt_docs(docs),
        top1_score=top1_score, hit=result.hit,
        mode=f"HTTP → {endpoint}",
        final_score=result.final_score,
        retrieval_similarity_score=result.retrieval_similarity_score,
        keypoint_coverage=result.keypoint_coverage,
            matched_keypoints=result.matched_keypoints,
        number_match=result.number_match,
        missing_keypoints=result.missing_keypoints,
        number_details=result.number_details,
        reasoning=result.reasoning,
    )



def _fmt_docs(docs: list[dict]) -> list[dict]:
    return [{
        "id": d.get("id", ""),
        "title": d.get("title", ""),
        "category": d.get("category", ""),
        "content": d.get("content", "")[:200],
        "score": d.get("score", 0.0),
    } for d in docs]


# ── HTML 页面 ──

_PAGE = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>知识库检索评测工具</title>
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
         background: #f5f7fa; color: #333; padding: 24px; max-width: 960px; margin: 0 auto; }
  h1 { font-size: 22px; margin-bottom: 4px; }
  .sub { color: #888; font-size: 13px; margin-bottom: 20px; }
  .card { background: #fff; border-radius: 10px; padding: 20px; margin-bottom: 16px;
          box-shadow: 0 1px 4px rgba(0,0,0,.06); }
  .card h2 { font-size: 15px; margin-bottom: 12px; color: #555; }
  label { display: block; font-size: 13px; font-weight: 600; margin: 10px 0 4px; color: #555; }
  textarea::placeholder { color: #bbb; font-style: italic; }
  textarea, input { width: 100%; padding: 10px 12px; border: 1px solid #ddd; border-radius: 6px;
                    font-size: 14px; font-family: inherit; resize: vertical; }
  textarea { background: #fafafa; }
  textarea:focus, input:focus { outline: none; border-color: #4a90d9; box-shadow: 0 0 0 2px rgba(74,144,217,.15); }
  .btn-row { display: flex; gap: 12px; margin-top: 14px; }
  button { flex: 1; padding: 12px 0; border: none; border-radius: 8px; font-size: 15px;
           font-weight: 600; cursor: pointer; transition: all .15s; }
  .btn-nollm { background: #e8f0fe; color: #1a73e8; }
  .btn-nollm:hover { background: #d2e3fc; }
  .btn-llm { background: #fce8e6; color: #d93025; }
  .btn-llm:hover { background: #f8d7da; }
  button:disabled { opacity: .5; cursor: not-allowed; }

  .result { margin-top: 16px; }
  .badge { display: inline-block; padding: 4px 12px; border-radius: 20px; font-size: 12px; font-weight: 700; }
  .badge-hit { background: #e6f4ea; color: #137333; }
  .badge-miss { background: #fce8e6; color: #c5221f; }
  .score-grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 10px; margin: 12px 0; }
  .score-item { background: #f8f9fa; border-radius: 8px; padding: 12px; text-align: center; }
  .score-item .val { font-size: 22px; font-weight: 700; color: #1a73e8; }
  .score-item .lbl { font-size: 11px; color: #888; margin-top: 2px; }
  .doc-card { background: #f8f9fa; border-radius: 8px; padding: 12px; margin: 8px 0; border-left: 3px solid #1a73e8; }
  .doc-card .doc-title { font-weight: 600; font-size: 14px; }
  .doc-card .doc-meta { font-size: 11px; color: #999; }
  .doc-card .doc-content { font-size: 13px; color: #555; margin-top: 6px; line-height: 1.5; }
  .missing { color: #c5221f; font-size: 13px; margin-top: 8px; }
  .reason { font-size: 13px; color: #666; margin-top: 8px; font-style: italic; }
  .detail-box { background: #f8f9fa; border-radius: 8px; padding: 10px 12px; }
  .detail-title { font-size: 12px; font-weight: 600; color: #555; margin-bottom: 6px; }
  .tag { display: inline-block; padding: 2px 8px; border-radius: 12px; font-size: 11px; margin: 2px; }
  .tag-ok { background: #e6f4ea; color: #137333; }
  .tag-miss { background: #fce8e6; color: #c5221f; }
  .stats { display: flex; gap: 12px; margin-top: 12px; }
  .stat { flex: 1; background: #f8f9fa; border-radius: 8px; padding: 12px; text-align: center; }
  .stat .num { font-size: 26px; font-weight: 700; }
  .stat .label { font-size: 11px; color: #888; }
  .num-green { color: #137333; }
  .num-blue { color: #1a73e8; }
  .spinner { display: inline-block; width: 16px; height: 16px; border: 2px solid #ccc;
             border-top-color: #1a73e8; border-radius: 50%; animation: spin .6s linear infinite; vertical-align: middle; margin-right: 6px; }
  @keyframes spin { to { transform: rotate(360deg); } }
  .ex-tag { display: inline-block; padding: 4px 10px; background: #f0f0f0; border-radius: 14px;
            font-size: 12px; color: #555; cursor: pointer; transition: all .15s; }
  .ex-tag:hover { background: #e0e0e0; color: #1a73e8; }
</style>
</head>
<body>

<h1>🔍 知识库检索准确率评测</h1>
<p class="sub">15 组 QA 对 · 18 条知识库文档 (含 3 条干扰) · Chroma + BM25 + Reranker</p>

<!-- 单条评测 -->
<div class="card">
  <h2>📝 单条评测</h2>
  <label>用户问题</label>
  <textarea id="question" rows="2" placeholder="例如：怎么申请退款？"></textarea>
  <label>期望标准答案</label>
  <textarea id="expected" rows="2" placeholder="例如：在订单详情页点击申请退款按钮，选择退款原因，提交后1-3个工作日处理完成。"></textarea>
  <div style="display:flex;gap:8px;margin-top:8px">
    <span style="font-size:12px;color:#888;line-height:32px">快速填充:</span>
    <span class="ex-tag" onclick="fillExample(0)">退款</span>
    <span class="ex-tag" onclick="fillExample(1)">换货</span>
    <span class="ex-tag" onclick="fillExample(2)">价保</span>
  </div>
  <div class="btn-row">
    <button class="btn-nollm" onclick="doEval('no-llm')">⚡ No-LLM 评测<br><small>Reranker 分 + 关键词 + 数字</small></button>
    <button class="btn-llm" onclick="doEval('llm')">🧠 LLM 评测<br><small>AI 语义判断 + 关键词 + 数字</small></button>
  </div>
  <div id="single-result" class="result"></div>
</div>

<!-- 批量评测 + 整体准确率 -->
<div class="card">
  <h2>📊 批量评测 (本地 Chroma)</h2>
  <div class="btn-row">
    <button class="btn-nollm" onclick="doBatchEval('no-llm')">⚡ 批量 No-LLM</button>
    <button class="btn-llm" onclick="doBatchEval('llm')">🧠 批量 LLM</button>
  </div>
  <div id="batch-result" class="result"></div>
</div>

<!-- 对接外部检索服务 -->
<div class="card">
  <h2>🔗 对接外部检索服务</h2>
  <label>检索服务端点</label>
  <input id="http-endpoint" placeholder="http://your-company-api/retrieve">
  <div style="font-size:12px;color:#888;margin:4px 0 8px">
    协议: POST JSON {query, top_k} → {results: [{id, title, content, score}]}
  </div>
  <div class="btn-row">
    <button class="btn-nollm" onclick="doEval('http')">🔗 单条 HTTP 评测<br><small>调外部接口 → 关键点 + 数字</small></button>
    <button class="btn-llm" onclick="doBatchEval('http')" style="flex:2">🔗 批量 HTTP 评测<br><small>15条全部走外部检索服务</small></button>
  </div>
  <div id="http-result" class="result"></div>
</div>

<script>
// 快速填充示例
const EXAMPLES = [
  {q:"怎么申请退款？", a:"在订单详情页点击申请退款按钮，选择退款原因，提交后1-3个工作日处理完成。"},
  {q:"质量有问题能换吗？", a:"签收7天内质量问题可换货，需提供问题照片，运费由商家承担。"},
  {q:"价保怎么申请？", a:"购买后15天内降价可在订单详情申请价保退差价，系统自动审核。"}
];
function fillExample(i) {
  document.getElementById('question').value = EXAMPLES[i].q;
  document.getElementById('expected').value = EXAMPLES[i].a;
}

function doEval(mode) {
  const q = document.getElementById('question').value.trim();
  const a = document.getElementById('expected').value.trim();
  if (!q || !a) return alert('请填写问题与标准答案');

  const el = mode === 'http' ? document.getElementById('http-result') : document.getElementById('single-result');
  el.innerHTML = '<div class="spinner"></div> 评测中...';

  const body = {query: q, expected_answer: a, top_k: 3};
  if (mode === 'http') {
    body.endpoint = document.getElementById('http-endpoint').value.trim();
  }

  fetch('/evaluate/' + mode, {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify(body)
  })
  .then(r => {
    if (!r.ok) return r.text().then(t => { throw new Error(t.slice(0, 200)); });
    return r.json();
  })
  .then(d => { el.innerHTML = renderSingle(d); })
  .catch(e => { el.innerHTML = '<span style="color:red">请求失败: ' + e.message + '</span>'; });
}

function doBatchEval(mode) {
  const samples = [
    {"question":"怎么申请退款？","answer":"在订单详情页点击申请退款按钮，选择退款原因，提交后1-3个工作日处理完成。"},
    {"question":"快递一般几天到？","answer":"普通快递3-5个工作日，偏远地区5-7天。"},
    {"question":"优惠券怎么领？","answer":"在APP首页领券中心或商品详情页领取店铺优惠券，注意查看使用门槛和有效期。"},
    {"question":"密码忘了怎么找回？","answer":"点击登录页的忘记密码，通过手机验证码重置。手机号变更需联系客服人工找回。"},
    {"question":"质量有问题能换吗？","answer":"签收7天内质量问题可换货，需提供问题照片，运费由商家承担。"},
    {"question":"怎么开发票？","answer":"在订单详情页点击申请发票，可选电子发票或纸质发票，支持个人和企业抬头。"},
    {"question":"会员怎么升级？","answer":"根据近12个月消费金额自动计算。银卡满1000元，金卡满5000元，铂金满20000元。"},
    {"question":"支持哪些支付方式？","answer":"支持微信、支付宝、银行卡、花呗等。部分商品支持货到付款。"},
    {"question":"买错了能取消吗？","answer":"未发货可直接取消。已发货需拒收或签收后申请退货。"},
    {"question":"收到的少了一件怎么办？","answer":"确认少发后在订单中选择少件漏发并提供开箱视频，核实后补发或退差价。"},
    {"question":"什么时候补货？","answer":"可点击到货提醒，补货后会通知您。热门商品一般7-15天补货。"},
    {"question":"积分怎么用？","answer":"100积分抵1元，也可在积分商城兑换礼品。积分有效期12个月。"},
    {"question":"怎么改收货地址？","answer":"未发货可在订单详情修改。已发货联系客服尝试拦截但不保证成功。"},
    {"question":"能指定快递公司吗？","answer":"暂不支持指定，可在备注中说明偏好，商家会尽量配合。"},
    {"question":"价保怎么申请？","answer":"购买后15天内降价可在订单详情申请价保退差价，系统自动审核。"}
  ];

  const batchTarget = (mode === 'http') ? document.getElementById('http-result') : document.getElementById('batch-result');
  batchTarget.innerHTML = '<div class="spinner"></div> 正在评测 15 条...';
  batchTarget.innerHTML += '<div id="progress" style="margin-top:8px;font-size:13px;color:#888;"></div>';

  const endpoint = (mode === 'http') ? document.getElementById('http-endpoint').value.trim() : '';
  const startTime = performance.now();

  let results = [];
  let done = 0;
  function runNext(i) {
    if (i >= samples.length) {
      const elapsed = ((performance.now() - startTime) / 1000).toFixed(1);
      showBatchSummary(results, mode, elapsed);
      return;
    }
    const s = samples[i];
    const body = {query: s.question, expected_answer: s.answer, top_k: 3};
    if (mode === 'http') body.endpoint = endpoint;
    fetch('/evaluate/' + mode, {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({query: s.question, expected_answer: s.answer, top_k: 3})
    })
    .then(r => r.json())
    .then(d => {
      results.push(d);
      done++;
      const elapsed = ((performance.now() - startTime) / 1000).toFixed(1);
      document.getElementById('progress').textContent = `已完成 ${done}/15 | 耗时 ${elapsed}s`;
      runNext(i + 1);
    })
    .catch(e => {
      done++;
      document.getElementById('progress').textContent = `已完成 ${done}/15 (第${i+1}条失败)...`;
      runNext(i + 1);
    });
  }
  runNext(0);
}

function renderSingle(d) {
  let html = `<div style="margin-top:14px">`;
  html += `<span class="badge ${d.hit ? 'badge-hit' : 'badge-miss'}">${d.hit ? '✅ 命中' : '❌ 未命中'}</span>`;
  html += `<span style="font-size:12px;color:#888;margin-left:10px">模式: ${d.mode}</span>`;

  html += `<div class="score-grid">`;
  html += `<div class="score-item"><div class="val">${d.final_score.toFixed(3)}</div><div class="lbl">最终分数</div></div>`;
  html += `<div class="score-item"><div class="val">${d.retrieval_similarity_score.toFixed(3)}</div><div class="lbl">检索相似度</div></div>`;
  const kpVal = d.keypoint_coverage < 0 ? 'N/A' : (d.keypoint_coverage*100).toFixed(0)+'%';
  const numVal = d.number_match < 0 ? 'N/A' : (d.number_match*100).toFixed(0)+'%';
  html += `<div class="score-item"><div class="val">${kpVal}</div><div class="lbl">关键点覆盖</div></div>`;
  html += `<div class="score-item"><div class="val">${numVal}</div><div class="lbl">数字一致</div></div>`;

  html += `</div>`;

  // 关键点匹配详情
  if (d.matched_keypoints && d.matched_keypoints.length > 0) {
    html += `<div class="detail-box" style="margin-top:10px">`;
    html += `<div class="detail-title">✅ 已匹配关键点 (${d.matched_keypoints.length}个)</div>`;
    html += `<div class="detail-tags">${d.matched_keypoints.map(k => `<span class="tag tag-ok">${k}</span>`).join(' ')}</div>`;
    html += `</div>`;
  }
  if (d.missing_keypoints && d.missing_keypoints.length > 0) {
    html += `<div class="detail-box" style="margin-top:6px">`;
    html += `<div class="detail-title" style="color:#c5221f">❌ 缺失关键点 (${d.missing_keypoints.length}个)</div>`;
    html += `<div class="detail-tags">${d.missing_keypoints.map(k => `<span class="tag tag-miss">${k}</span>`).join(' ')}</div>`;
    html += `</div>`;
  }

  // 数字校验详情
  if (d.number_details && d.number_details !== '无关键数字需要校验') {
    html += `<div class="detail-box" style="margin-top:6px">`;
    html += `<div class="detail-title">🔢 数字校验</div>`;
    html += `<div style="font-size:12px;color:#666;line-height:1.6">${d.number_details.split('; ').map(s => {
      const ok = s.startsWith('✓');
      return `<span style="color:${ok?'#137333':'#c5221f'}">${s}</span>`;
    }).join('<br>')}</div>`;
    html += `</div>`;
  }

  // 评分明细: 权重根据可用数据动态匹配后端 fast_judge 逻辑
  const hasKp = d.keypoint_coverage >= 0;
  const hasNum = d.number_match >= 0;
  html += `<div class="detail-box" style="margin-top:10px;background:#fafafa">`;
  html += `<div class="detail-title">📐 评分计算明细</div>`;
  html += `<table style="width:100%;font-size:12px;color:#555;margin-top:6px;line-height:1.8">`;

  if (hasKp && hasNum) {
    html += `<tr><td style="color:#888;width:200px">语义相似度（Embedding Cosine）</td><td style="text-align:right;font-weight:600">0.30</td><td style="color:#888">×</td><td style="text-align:right;font-weight:700;color:#1a73e8">${d.retrieval_similarity_score.toFixed(4)}</td><td style="text-align:right">= ${(0.30*d.retrieval_similarity_score).toFixed(4)}</td></tr>`;
    html += `<tr><td style="color:#888;width:200px">关键点覆盖率（两级检查）</td><td style="text-align:right;font-weight:600">0.55</td><td style="color:#888">×</td><td style="text-align:right;font-weight:700;color:#1a73e8">${d.keypoint_coverage.toFixed(4)}</td><td style="text-align:right">= ${(0.55*d.keypoint_coverage).toFixed(4)}</td></tr>`;
    html += `<tr><td style="color:#888;width:200px">数字一致性（正则校验）</td><td style="text-align:right;font-weight:600">0.15</td><td style="color:#888">×</td><td style="text-align:right;font-weight:700;color:#1a73e8">${d.number_match.toFixed(4)}</td><td style="text-align:right">= ${(0.15*d.number_match).toFixed(4)}</td></tr>`;
  } else if (hasKp) {
    html += `<tr><td style="color:#888;width:200px">语义相似度（Embedding Cosine）</td><td style="text-align:right;font-weight:600">0.30</td><td style="color:#888">×</td><td style="text-align:right;font-weight:700;color:#1a73e8">${d.retrieval_similarity_score.toFixed(4)}</td><td style="text-align:right">= ${(0.30*d.retrieval_similarity_score).toFixed(4)}</td></tr>`;
    html += `<tr><td style="color:#888;width:200px">关键点覆盖率（两级检查）</td><td style="text-align:right;font-weight:600">0.70</td><td style="color:#888">×</td><td style="text-align:right;font-weight:700;color:#1a73e8">${d.keypoint_coverage.toFixed(4)}</td><td style="text-align:right">= ${(0.70*d.keypoint_coverage).toFixed(4)}</td></tr>`;
  } else if (hasNum) {
    html += `<tr><td style="color:#888;width:200px">语义相似度（Embedding Cosine）</td><td style="text-align:right;font-weight:600">0.70</td><td style="color:#888">×</td><td style="text-align:right;font-weight:700;color:#1a73e8">${d.retrieval_similarity_score.toFixed(4)}</td><td style="text-align:right">= ${(0.70*d.retrieval_similarity_score).toFixed(4)}</td></tr>`;
    html += `<tr><td style="color:#888;width:200px">数字一致性（正则校验）</td><td style="text-align:right;font-weight:600">0.30</td><td style="color:#888">×</td><td style="text-align:right;font-weight:700;color:#1a73e8">${d.number_match.toFixed(4)}</td><td style="text-align:right">= ${(0.30*d.number_match).toFixed(4)}</td></tr>`;
  } else {
    html += `<tr><td style="color:#888;width:200px">语义相似度（Embedding Cosine）</td><td style="text-align:right;font-weight:600">1.00</td><td style="color:#888">×</td><td style="text-align:right;font-weight:700;color:#1a73e8">${d.retrieval_similarity_score.toFixed(4)}</td><td style="text-align:right">= ${d.retrieval_similarity_score.toFixed(4)}</td></tr>`;
  }

  html += `<tr style="border-top:1px solid #ddd"><td style="color:#888;padding-top:4px">最终分数</td><td colspan="3" style="text-align:right;font-weight:700;font-size:14px;color:#137333;padding-top:4px">${d.final_score.toFixed(4)}</td><td style="text-align:right;font-size:11px;color:#888;padding-top:4px">≥0.75命中</td></tr>`;
  html += `</table></div>`;

  html += `<h3 style="font-size:14px;margin:12px 0 6px;color:#555">检索结果 Top${d.retrieved_docs.length}</h3>`;
  d.retrieved_docs.forEach((doc, i) => {
    const truncated = doc.content.length >= 200;
    html += `<div class="doc-card">`;
    html += `<div class="doc-title">#${i+1} ${doc.title}</div>`;
    html += `<div class="doc-meta">${doc.category} · score: ${doc.score.toFixed(4)} · ${doc.id}</div>`;
    html += `<div class="doc-content">${doc.content}${truncated ? '…' : ''}</div>`;
    html += `</div>`;
  });

  if (d.reasoning) {
    html += `<div class="reason">💬 ${d.reasoning}</div>`;
  }
  html += `</div>`;
  return html;
}

function showBatchSummary(results, mode, elapsed) {
  const total = results.length;
  const hits = results.filter(r => r.hit).length;
  const accuracy = (hits / total * 100).toFixed(1);
  const avgFinal = (results.reduce((s, r) => s + r.final_score, 0) / total).toFixed(3);
  const avgRsim = (results.reduce((s, r) => s + r.retrieval_similarity_score, 0) / total).toFixed(3);
  const validKP = results.filter(r => r.keypoint_coverage >= 0);
  const avgKP = validKP.length ? (validKP.reduce((s, r) => s + r.keypoint_coverage, 0) / validKP.length * 100).toFixed(0) : 'N/A';
  const validNum = results.filter(r => r.number_match >= 0);
  const avgNum = validNum.length ? (validNum.reduce((s, r) => s + r.number_match, 0) / validNum.length * 100).toFixed(0) : 'N/A';

  let html = `<div style="margin-top:14px">`;
  html += `<span class="badge badge-hit">模式: ${mode.toUpperCase()}</span>`;
  html += `<span style="font-size:12px;color:#888;margin-left:10px">总耗时 ${elapsed}s</span>`;

  html += `<div class="stats">`;
  html += `<div class="stat"><div class="num num-green">${accuracy}%</div><div class="label">整体准确率</div></div>`;
  html += `<div class="stat"><div class="num num-blue">${hits}/${total}</div><div class="label">命中 / 总数</div></div>`;
  html += `<div class="stat"><div class="num" style="color:#1a73e8">${avgFinal}</div><div class="label">平均最终分</div></div>`;
  html += `<div class="stat"><div class="num" style="color:#666">${avgRsim}</div><div class="label">平均检索相似度</div></div>`;
  html += `</div>`;

  html += `<table style="width:100%;margin-top:12px;font-size:12px;border-collapse:collapse">`;
  html += `<tr style="background:#f8f9fa"><th style="padding:6px 8px;text-align:left">#</th><th style="text-align:left">问题</th><th style="text-align:center">命中</th><th style="text-align:center">最终分</th><th style="text-align:center">检索相似度</th><th style="text-align:center">关键点</th></tr>`;
  results.forEach((r, i) => {
    const bg = r.hit ? '' : 'background:#fff3f3';
    html += `<tr style="${bg}">`;
    html += `<td style="padding:4px 8px">${i+1}</td>`;
    html += `<td>${r.query}</td>`;
    html += `<td style="text-align:center">${r.hit ? '✅' : '❌'}</td>`;
    html += `<td style="text-align:center">${r.final_score.toFixed(3)}</td>`;
    html += `<td style="text-align:center">${r.retrieval_similarity_score.toFixed(3)}</td>`;
    const kpCell = r.keypoint_coverage < 0 ? 'N/A' : (r.keypoint_coverage*100).toFixed(0)+'%';
    html += `<td style="text-align:center">${kpCell}</td>`;
    html += `</tr>`;
  });
  html += `</table>`;
  html += `</div>`;
  document.getElementById('batch-result').innerHTML = html;
}
</script>
</body>
</html>"""

if __name__ == "__main__":
    import uvicorn
    r = get_retriever()
    print(f"🚀 检索评测服务: http://localhost:9001")
    print(f"   Collection: {r._collection.name} ({r._collection.count()} 条)")
    uvicorn.run(app, host="0.0.0.0", port=9001)
