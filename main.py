#!/usr/bin/env python3
"""
AI 日报 — 每天早上 8:00 推送「值得群聊转发的 AI 新闻」到个人微信
数据源（4 个）:
  1. HN Firebase (Top 80) → 泛科技社区热帖，兜底大新闻
  2. HN Algolia (24h, 多维度搜索) → 精准捕捉 AI 爆点
  3. ArXiv (cs.AI/cs.CL/cs.LG) → 只保留炸裂论文
  4. TechCrunch AI RSS → 收购/融资/产品发布
推送: Server酱 → 个人微信
"""

import os
import json
import hashlib
import concurrent.futures
from datetime import datetime, timezone, timedelta
from collections import Counter
from xml.etree import ElementTree

import feedparser
import requests
from openai import OpenAI
from requests.adapters import HTTPAdapter
from urllib3 import Retry

# ─── 配置 ───────────────────────────────────────────
DEEPSEEK_KEY = os.environ["DEEPSEEK_API_KEY"]
SERVERCHAN_KEY = os.environ.get("SERVERCHAN_KEY", "")
MAX_ITEMS = 10
BJT = timezone(timedelta(hours=8))

client = OpenAI(api_key=DEEPSEEK_KEY, base_url="https://api.deepseek.com")

session = requests.Session()
retry = Retry(total=2, backoff_factor=0.5, status_forcelist=[429, 500, 502, 503])
session.mount("https://", HTTPAdapter(max_retries=retry, pool_maxsize=20))
session.mount("http://", HTTPAdapter(max_retries=retry, pool_maxsize=20))

NS = {"atom": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}


# ═══════════════════════════════════════════════════════
# 数据源 1: HN Firebase — 泛科技 Top 80
# ═══════════════════════════════════════════════════════

def fetch_hn_top() -> list[dict]:
    """HN Top 80：兜底任何科技圈大新闻"""
    try:
        ids = session.get(
            "https://hacker-news.firebaseio.com/v0/topstories.json", timeout=15
        ).json()[:80]

        def get_item(item_id):
            try:
                return session.get(
                    f"https://hacker-news.firebaseio.com/v0/item/{item_id}.json",
                    timeout=10,
                ).json()
            except Exception:
                return None

        items = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=10) as ex:
            for r in ex.map(get_item, ids):
                if r and r.get("title") and r.get("url"):
                    items.append({
                        "title": r["title"],
                        "url": r.get("url", f"https://news.ycombinator.com/item?id={r['id']}"),
                        "score": r.get("score", 0),
                        "comments": r.get("descendants", 0),
                        "source": "Hacker News",
                    })
        return items
    except Exception as e:
        print(f"  [WARN] HN Firebase: {e}")
        return []


# ═══════════════════════════════════════════════════════
# 数据源 2: HN Algolia — 多维度 24h AI 搜索
# ═══════════════════════════════════════════════════════

def fetch_hn_ai() -> list[dict]:
    """
    HN Algolia 多维度搜索，覆盖 5 条抓取标准：
    大厂动态 / 收购融资 / 产品爆点 / 大佬发言 / 技术整活
    """
    queries = [
        # 大厂大动作
        "OpenAI OR Google DeepMind OR Meta AI OR Anthropic",
        # 收购与投融资
        "AI acquired OR AI funding OR billion OR raises OR merger",
        # 产品爆点
        "launched OR released OR new AI product OR users growth OR viral",
        # 大佬发言
        "Sam Altman OR Elon Musk OR Jensen Huang OR Dario Amodei OR Demis Hassabis",
        # 技术整活
        "benchmark OR beats OR outperforms OR SOTA OR new record OR open source model demo",
    ]
    items = []
    since = int((datetime.now(timezone.utc) - timedelta(hours=24)).timestamp())

    for q in queries:
        try:
            url = (
                f"https://hn.algolia.com/api/v1/search_by_date"
                f"?query={requests.utils.quote(q)}"
                f"&tags=story"
                f"&numericFilters=points>2,created_at_i>{since}"
                f"&hitsPerPage=20"
            )
            resp = session.get(url, timeout=15)
            if resp.status_code != 200:
                continue
            for h in resp.json().get("hits", []):
                items.append({
                    "title": h.get("title", ""),
                    "url": h.get("url") or f"https://news.ycombinator.com/item?id={h['objectID']}",
                    "score": h.get("points", 0),
                    "comments": h.get("num_comments", 0),
                    "source": "Hacker News",
                })
        except Exception as e:
            print(f"  [WARN] HN Algolia: {e}")
            continue

    # URL 去重保留最高分
    seen = {}
    for item in items:
        key = hashlib.md5(item["url"].strip().encode()).hexdigest()
        if key not in seen or item["score"] > seen[key]["score"]:
            seen[key] = item
    return list(seen.values())


# ═══════════════════════════════════════════════════════
# 数据源 3: ArXiv — 论文（仅保留炸裂的）
# ═══════════════════════════════════════════════════════

def fetch_arxiv() -> list[dict]:
    """ArXiv 论文：交给 DeepSeek 判断是否「炸裂」"""
    items = []
    for cat in ["cs.AI", "cs.CL", "cs.LG"]:
        try:
            url = (
                f"http://export.arxiv.org/api/query"
                f"?search_query=cat:{cat}"
                f"&sortBy=submittedDate&sortOrder=descending"
                f"&max_results=10"
            )
            resp = session.get(url, timeout=20)
            root = ElementTree.fromstring(resp.content)

            for entry in root.findall("atom:entry", NS):
                title_el = entry.find("atom:title", NS)
                summary_el = entry.find("atom:summary", NS)
                link_el = entry.find("atom:id", NS)

                title = (title_el.text or "").strip().replace("\n", " ")
                summary = (summary_el.text or "").strip().replace("\n", " ")[:200]
                url_val = (link_el.text or "").strip()

                if title:
                    items.append({
                        "title": title,
                        "url": url_val,
                        "summary": summary,
                        "score": 1,
                        "comments": 0,
                        "source": f"ArXiv",
                    })
        except Exception as e:
            print(f"  [WARN] ArXiv {cat}: {e}")
    return items


# ═══════════════════════════════════════════════════════
# 数据源 4: TechCrunch AI — 产业/融资/收购
# ═══════════════════════════════════════════════════════

def fetch_techcrunch() -> list[dict]:
    """TechCrunch AI RSS：收购、融资、产品发布"""
    items = []
    try:
        d = feedparser.parse("https://techcrunch.com/category/artificial-intelligence/feed/")
        for entry in d.entries[:20]:
            title = getattr(entry, "title", "")
            link = getattr(entry, "link", "")
            if not title or not link:
                continue
            items.append({
                "title": title.strip(),
                "url": link.strip(),
                "score": 10,
                "comments": 0,
                "source": "TechCrunch",
            })
    except Exception as e:
        print(f"  [WARN] TechCrunch: {e}")
    return items


# ═══════════════════════════════════════════════════════
# DeepSeek — AI 信息捕手
# ═══════════════════════════════════════════════════════

CURATOR_PROMPT = """你是一个AI资讯编辑，负责将原始新闻改写成标准推送格式。

## 抓取标准（满足任意一条即可入选）：

1. **大厂大动作**：OpenAI、Google、Meta、Anthropic、字节、阿里、微软、英伟达等头部玩家发布新模型/新功能，或高管变动、内部动荡、重大合作。
2. **收购与投融资**：AI/科技公司收购案，或明星公司融资（金额≥5000万美元）。
3. **产品爆点**：AI产品用户量暴涨或发布突破性功能。
4. **大佬发言**：Sam Altman、黄仁勋、马斯克、Demis Hassabis、Dario Amodei 等圈内顶流的公开发言。
5. **技术整活**：开源模型跑分超越闭源、或亮眼技术Demo。
6. **政策监管**：政府针对AI的重大法案、禁令、调查。

## 严格忽略：

- ❌ 小版本迭代（修bug、UI调整、补丁）
- ❌ 纯市场分析/预测帖
- ❌ 重复旧闻
- ❌ 过于学术化的论文预印本（除非刷新SOTA或开源重磅模型）
- ❌ 与AI无关的纯软件开发、加密货币

## 改写规则（必须遵守）：

1. **模糊表述必须具体化**：把"下禁令"改成"美国OFAC将其列入实体清单，禁止美企供应高端芯片"；把"融资数亿美元"改成具体金额
2. **补全5W1H**：谁 + 对谁 + 多少钱/什么数据 + 什么原因 + 什么影响
3. **删除主观形容词**：禁止使用"地震级""震撼""炸裂"，用数据说话
4. **每条必须附信源链接**：从输入素材中提取 url 字段，无法核实的标注"【待核实】"
5. **分类**：涉及产品/模型上线→"发布"；融资并购→"融资"；监管禁令→"政策"；人员变动→"人事"；股价/市场波动→"市场"

## 输出 JSON 格式：

严格输出以下 JSON 数组（不要 markdown 包裹，不要任何额外文字）：

[
  {
    "rank": 1,
    "category": "发布/融资/政策/人事/市场",
    "title": "事件标题（≤15字）",
    "summary": "一句话：谁 + 做了什么 + 为什么值得关注（含具体数据）",
    "source_url": "原文链接（必填，无法核实标注【待核实】）",
    "key_metrics": "关键数据锚点（金额/跑分/份额/用户数等）"
  }
]

选出最重要的 10 条，按重要性降序排列。只输出 JSON，无其他内容。"""


def ai_curate(raw_items: list[dict]) -> list[dict]:
    if not raw_items:
        return []

    compact = []
    for i, item in enumerate(raw_items[:250]):
        compact.append({
            "id": i,
            "title": item["title"],
            "url": item["url"],
            "source": item["source"],
            "score": item.get("score", 0),
        })

    user_input = json.dumps(compact, ensure_ascii=False, indent=2)

    try:
        resp = client.chat.completions.create(
            model="deepseek-chat",
            messages=[
                {"role": "system", "content": "你是一个AI科技圈的信息捕手。只输出 JSON 数组，不要任何额外文字。"},
                {"role": "user", "content": f"{CURATOR_PROMPT}\n\n今天从各渠道捞上来的原始信息：\n{user_input}"},
            ],
            temperature=0.4,
            max_tokens=4096,
        )
        text = resp.choices[0].message.content.strip()
        if text.startswith("```"):
            text = text.split("\n", 1)[1]
            if text.rstrip().endswith("```"):
                text = text[: text.rfind("```")].strip()
        return json.loads(text)[:MAX_ITEMS]
    except Exception as e:
        print(f"[ERROR] DeepSeek: {e}")
        return []


# ═══════════════════════════════════════════════════════
# 消息推送
# ═══════════════════════════════════════════════════════

CATEGORY_EMOJI = {
    "发布": "🚀",
    "融资": "💰",
    "政策": "⚖️",
    "人事": "👤",
    "市场": "📊",
}


def build_markdown(items: list[dict]) -> str:
    today = datetime.now(BJT).strftime("%Y年%m月%d日")
    weekday = ["一", "二", "三", "四", "五", "六", "日"][datetime.now(BJT).weekday()]

    lines = [
        f"# 📰 AI 日报 | {today} 周{weekday}",
        "",
        "> 全球 AI 要闻 · 每日 8:00 · 数据说话",
        "",
        "---",
        "",
    ]

    for item in items:
        rank = item.get("rank", "•")
        category = item.get("category", "")
        emoji = CATEGORY_EMOJI.get(category, "📌")
        title = item.get("title", "")
        summary = item.get("summary", "")
        metrics = item.get("key_metrics", "")
        url = item.get("source_url", "")

        lines.append(f"## {rank}. {emoji} {title}")
        lines.append(f"> {summary}")
        if metrics:
            lines.append(f"> 📊 {metrics}")
        lines.append(f"[🔗 原文]({url})")
        lines.append("")

    lines.append("---")
    lines.append("🤖 AI 资讯编辑 · HN / ArXiv / TechCrunch")
    return "\n".join(lines)


def push_to_wechat(markdown: str):
    title = markdown.split("\n")[0].replace("# ", "").strip()
    try:
        resp = session.post(
            f"https://sctapi.ftqq.com/{SERVERCHAN_KEY}.send",
            data={"title": title, "desp": markdown},
            timeout=15,
        )
        data = resp.json()
        if data.get("code") == 0:
            print("[OK] 已推送到个人微信 ✅")
        else:
            print(f"[ERROR] Server酱: {data}")
    except Exception as e:
        print(f"[ERROR] Server酱: {e}")


# ═══════════════════════════════════════════════════════
# 主流程
# ═══════════════════════════════════════════════════════

def main():
    print(f"=== AI 日报 === {datetime.now(BJT).isoformat()}")
    print()

    # 1. 并行抓取
    print("[1/4] 抓取数据...")
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        f_top = ex.submit(fetch_hn_top)
        f_ai = ex.submit(fetch_hn_ai)
        f_ax = ex.submit(fetch_arxiv)
        f_tc = ex.submit(fetch_techcrunch)

        hn_top = f_top.result()
        hn_ai = f_ai.result()
        arxiv = f_ax.result()
        tc = f_tc.result()

    print(f"  HN 热门榜:  {len(hn_top)} 条")
    print(f"  HN 精准搜:  {len(hn_ai)} 条")
    print(f"  ArXiv:      {len(arxiv)} 条")
    print(f"  TechCrunch: {len(tc)} 条")

    # 2. 合并 + URL 去重
    seen = set()
    all_items = []
    for item in hn_top + hn_ai + arxiv + tc:
        key = hashlib.md5(item["url"].strip().encode()).hexdigest()
        if key not in seen:
            seen.add(key)
            all_items.append(item)

    src = Counter(i["source"] for i in all_items)
    print(f"  去重后合计: {len(all_items)} 条 | {dict(src)}")

    if not all_items:
        print("[ERROR] 无数据")
        return

    # 3. AI 信息捕手策展
    print("\n[2/4] AI 信息捕手筛选中...")
    top10 = ai_curate(all_items)
    if not top10:
        print("[ERROR] AI 处理失败")
        return

    cats = Counter(i.get("category", "?") for i in top10)
    print(f"  Top {len(top10)} | 分类: {dict(cats)}")
    for i in top10:
        print(f"  {i['rank']}. [{i.get('category','')}] {i['title']}")
        print(f"     {i.get('summary','')}")
        print(f"     📊 {i.get('key_metrics','')}")

    # 4. 推送
    print("\n[3/4] 构建消息...")
    markdown = build_markdown(top10)

    print("[4/4] 推送到微信...")
    if SERVERCHAN_KEY:
        push_to_wechat(markdown)
    else:
        print("[WARN] 未配置 SERVERCHAN_KEY")

    print("\n=== 完成 ===")


if __name__ == "__main__":
    main()
