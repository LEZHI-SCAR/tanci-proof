# -*- coding: utf-8 -*-
"""全书回号重建（最终版 v3）

版心结构（实测确认）
--------------------
  页尾3行: [书名(如「捕葉華生花」)] [卷次(如「捲三」)] [回号(如「第十四回」)]
  页首3行: [回号] [卷次] [书名]      (偶数页反向)

因此每一页的版心都带回了号 —— 这是全书回号最密、最直接的观测源
（实测 109 页有回号观测，覆盖回号 1~33）。

问题：版心回号 OCR 噪声大（「捲一」会被读成「第一回」）。
解决：用**卷次**交叉验证 —— 版心同时印卷次，卷次与回号是单调正相关。

算法
----
1. 提取每页版心三元组（回号 / 卷次 / 书名），按 head|tail 归位
2. 卷次是最易识别的字段（「捲X」「X卷」），先用卷次把全书切成若干卷
3. 每卷内部，回号严格递增；卷界处回号也递增
4. 对每页的回号做 DP：取所有观测值的形近变体候选，
   代价 = 偏离原值 + 破坏单调递增
5. 用正文回目行（强候选，24 个）作为硬锚点钉住分段
"""
import os, sys, re, json, collections, statistics
sys.path.insert(0, r"D:\Program Files\WorkBuddy\bshtmp")
from hui_global import RE_HUI
import huifix

base = json.load(open(r"D:\Program Files\WorkBuddy\bshtmp\work\book_base.json", encoding="utf-8"))
pages = [(p["p"], p["u"]) for p in base["pages"]]

MAXH = 60
PUNCT = "，。！？、；：　 \t"
RE_JUAN = re.compile(r"^[捲卷]?([0-9一二三四五六七八九十]+)[捲卷]?$")
RE_HUI = re.compile(r"^第([0-9一二三四五六七八九十百零两]+)回")


def hanlen(s):
    return len([c for c in s if c.strip() and c not in PUNCT])


def cn2int(d):
    try:
        return huifix.cn_to_int(d)
    except Exception:
        return None


# ---------- 1. 逐页提取版心三元组 ----------
rows = []      # (page, zone, huival, juanval, text)
mid_titles = []  # (page, idx, raw, nxtlen)
for pno, units in pages:
    if pno < 12:
        continue
    n = len(units)
    head = [u.strip() for u in units[:3]]
    tail = [u.strip() for u in units[-3:]]
    for zone, grp in (("head", head), ("tail", tail)):
        hui = ju = None
        for t in grp:
            m = RE_HUI.match(t)
            if m and hui is None:
                hui = (m.group(1), cn2int(m.group(1)), t)
            mj = RE_JUAN.match(t)
            if mj and ju is None:
                ju = (mj.group(1), cn2int(mj.group(1)), t)
        if hui:
            rows.append({"page": pno, "zone": zone, "hui_raw": hui[0], "hui": hui[1],
                         "hui_text": hui[2], "juan": ju[1] if ju else None,
                         "juan_text": ju[2] if ju else None})
    # 正文回目行（mid）
    for i, u in enumerate(units):
        if i < 3 or i >= n - 3:
            continue
        s = u.strip()
        m = RE_HUI.match(s)
        if m:
            nxt = units[i + 1].strip() if i + 1 < n else ""
            mid_titles.append({"page": pno, "idx": i, "raw": m.group(1),
                               "v": cn2int(m.group(1)), "nxtlen": hanlen(nxt)})

rows.sort(key=lambda r: r["page"])
print("版心回号观测: %d 条 (页 %d 个)" % (len(rows), len(set(r["page"] for r in rows))))
print("正文回目行: %d 条" % len(mid_titles))
strong = [t for t in mid_titles if 6 <= t["nxtlen"] <= 8]
print("  其中后接七字联句(强): %d" % len(strong))

# ---------- 2. 卷次统计 ----------
jv = collections.Counter(r["juan"] for r in rows if r["juan"])
print("\n版心卷次分布:", dict(sorted(jv.items(), key=lambda x: (x[0] is None, x[0]))))
