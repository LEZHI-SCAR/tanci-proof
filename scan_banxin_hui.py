# -*- coding: utf-8 -*-
"""全书版心扫描：逐页读取回次标注，构建 page -> 回号 的观测序列。

依据
----
影印本版式（实测 p0012 / p0444 / p1186）：
    一叶两半叶，左右（或上下）排列，右起单栏；
    **左边缘为鱼尾版心窄栏**：
        上鱼尾印「書名 捲N 第M回」
        下鱼尾印「第M回」或页码
    故版心的回次 = **该页所属回次**，是逐页真值。

本脚本：
  1. 扫描全书所有「像/生花/華生」+「捲N」+「第M回」的窄栏
  2. 解析出回号（M 用 OCR 混淆容忍）
  3. 输出 (页, 栏, 回号, 原文)，并统计每回的页覆盖区间
  4. 与 work/hui_final_seq.json 的 32 回边界做交叉验证
"""
import os, re, json, collections

BASE = os.path.dirname(os.path.abspath(__file__))
OCR = os.path.join(BASE, "ocr_cht")
WORK = os.path.join(BASE, "work")

RE_SHU = re.compile(r"(像|生花|華生|花捲|花卷|花．|花·)")
RE_JUAN = re.compile(r"[捲卷]")
RE_HUI = re.compile(r"第([0-9零一二三四五六七八九十百兩两]+)回")

# OCR 数字混淆（来自 work/hui_conf_map.json 的实证统计）
FIX = {
    "士": "十", "土": "十", "吉": "十", "於": "十", "叶": "十", "葉": "十",
    "禁": "十", "新": "十", "無": "十", "鐵": "十", "計": "十", "元": "十",
    "千": "十", "尺": "八", "式": "八", "代": "八", "北": "八",
    "心": "七", "其": "七", "玉": "五", "然": "四", "川": "三", "州": "三",
    "琳": "三", "是": "八", "兒": "八", "克": "九", "允": "九", "丸": "九",
    "凡": "九", "夫": "二", "1": "一", "2": "二", "3": "三", "4": "四",
    "5": "五", "6": "六", "7": "七", "8": "八", "9": "九",
    "l": "一", "I": "一", "Z": "二", "〇": "零", "○": "零",
}
CN = "零一二三四五六七八九"


def cn2int(s):
    s = "".join(FIX.get(c, c) for c in s)
    if not s or not all(ch in CN or ch == "十" for ch in s):
        return None
    total = cur = 0
    for ch in s:
        if ch == "十":
            cur = (cur or 1) * 10
            total += cur
            cur = 0
        else:
            cur = CN.index(ch)
    return total + cur


def main():
    obs = []          # (page, col, hui, raw)
    for p in range(1, 1320):
        f = os.path.join(OCR, "p%04d.json" % p)
        if not os.path.exists(f):
            continue
        d = json.load(open(f, encoding="utf-8"))
        for i, it in enumerate(d.get("items", [])):
            t = (it.get("text") or "").strip()
            if not t or len(t) > 24:
                continue
            if not RE_SHU.search(t):
                continue
            m = RE_HUI.search(t)
            if not m:
                continue
            v = cn2int(m.group(1))
            if not v or v > 40:
                continue
            obs.append((p, i, v, t))
    print("版心回号观测 %d 个，覆盖 %d 页" % (len(obs), len(set(o[0] for o in obs))))
    json.dump([{"page": p, "col": c, "hui": v, "raw": t} for p, c, v, t in obs],
              open(os.path.join(WORK, "banxin_obs.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)

    # 每回的页覆盖
    by_hui = collections.defaultdict(list)
    for p, c, v, t in obs:
        by_hui[v].append(p)
    print()
    print("%-5s %-8s %-9s %-9s %s" % ("回", "观测数", "最小页", "最大页", "页样例"))
    for v in sorted(by_hui):
        ps = sorted(set(by_hui[v]))
        print("%-5d %-8d %-9d %-9d %s"
              % (v, len(ps), ps[0], ps[-1],
                 ",".join(str(x) for x in ps[:8]) + (" ..." if len(ps) > 8 else "")))

    # 逐页投票 -> 每页多数回
    page_vote = collections.defaultdict(collections.Counter)
    for p, c, v, t in obs:
        page_vote[p][v] += 1
    seq = []
    for p in sorted(page_vote):
        seq.append((p, page_vote[p].most_common(1)[0][0]))
    print()
    print("逐页回号序列（页:回）: %d 页" % len(seq))
    # 打印转折点
    print()
    print("回号随页变化的转折点：")
    prev = None
    for p, v in seq:
        if prev is not None and v != prev[1]:
            print("   p%-5d  回%d -> 回%d" % (p, prev[1], v))
        prev = (p, v)
    json.dump({"page_vote": {str(p): v for p, v in seq},
               "page_all": {str(p): dict(page_vote[p]) for p in page_vote}},
              open(os.path.join(WORK, "banxin_page_seq.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)

    # 与现有 32 回表交叉
    cur = json.load(open(os.path.join(WORK, "hui_final_seq.json"), encoding="utf-8"))
    print()
    print("与现有 hui_final_seq.json 交叉：")
    print("%-5s %-9s %-11s %-11s %s" % ("回", "现表页", "版心观测页", "首末版心页", "判定"))
    for x in cur:
        v, p = x["hui"], x["page"]
        ps = sorted(set(by_hui.get(v, [])))
        if not ps:
            print("%-5d %-9d %-11s %-11s %s" % (v, p, "-", "-", "无版心观测"))
            continue
        lo = min(x for x in ps if x <= p) if any(x <= p for x in ps) else None
        hi = min((x for x in ps if x > p), default=None)
        print("%-5d %-9d %-11s %-11s %s"
              % (v, p, "%d..%d" % (ps[0], ps[-1]),
                 "%s..%s" % (lo, hi),
                 "OK" if (lo is not None and lo <= p <= (hi or p)) else "边界偏移"))


if __name__ == "__main__":
    main()
