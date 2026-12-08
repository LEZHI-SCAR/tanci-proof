# -*- coding: utf-8 -*-
"""版心回号形态全量解析 v16 —— 建立「页 -> 回号」的密集观测。

版心 OCR 形态分类（实测 200+ 条）：
  1. 「第三回」        正常
  2. 「十回」「十一回」  缺「第」字
  3. 「第二十十回」      二十八回 -> 「二十」+「十」(八被拆成十)
  4. 「第三於七回」      二十七回 -> 「於」=十, 「七」=七
  5. 「川十回」「川十一回」 三十回 / 三十一回（「川」=三）
  6. 「葉川十一回」      三十一回（「葉」=十）
  7. 「笨十一回」        十二回（「笨」=第）
  8. 「新州+三回」       三十三回（「新」=十,「州」=三）
  9. 「三於一回」        三十一回
  10. 「第於是回」       第二十八回（是=八? 实为「二」「十」「八」三字被误识）

策略：把版心串里的每个汉字映射到「可能数字」，用 DP 找出最优回号解释。
"""
import os, sys, re, json, collections
sys.path.insert(0, r"D:\Program Files\WorkBuddy\bshtmp")
import huifix

base = json.load(open(r"D:\Program Files\WorkBuddy\bshtmp\work\book_base.json", encoding="utf-8"))
pages = [(p["p"], p["u"]) for p in base["pages"]]

# 汉字 -> 候选数字（按可能的正确读法）
CANDS = {
    "一": ["一"], "二": ["二"], "三": ["三"], "四": ["四"], "五": ["五"],
    "六": ["六"], "七": ["七"], "八": ["八"], "九": ["九"], "十": ["十"],
    "零": ["零"], "〇": ["零"],
    "士": ["七"], "土": ["七"], "弋": ["七"],
    "大": ["八"], "犬": ["八"], "式": ["八"], "其": ["八"], "外": ["八"], "公": ["八"],
    "於": ["十"], "叶": ["十"], "葉": ["十"], "是": ["八"], "芫": ["十"],
    "餓": ["二"], "戴": ["二"], "妖": ["二"], "貓": ["二"], "城": ["二"],
    "然": ["四"], "わ": ["四"],
    "州": ["三"], "川": ["三"], "琳": ["三"], "業": ["三"],
    "亓": ["十"], "元": ["十"], "千": ["十"], "干": ["十"], "丰": ["十"],
    "笨": ["第"], "新": ["十"], "禁": ["十"], "無": ["十"], "鐵": ["十"],
    "戴": ["二"], "椿": ["二"], "錯": ["十"], "計": ["十"],
    "壹": ["一"], "貳": ["二"], "參": ["三"], "肆": ["四"], "伍": ["五"],
    "陸": ["六"], "柒": ["七"], "捌": ["八"], "玖": ["九"],
}

RE_HUI = re.compile(r"^第([0-9一二三四五六七八九十百零两]+)回")


def parse_direct(s):
    """标准「第X回」"""
    m = RE_HUI.match(s)
    if m:
        try:
            v = huifix.cn_to_int(m.group(1))
            if v and 1 <= v <= 40:
                return v
        except Exception:
            pass
    # 阿拉伯数字 + 可能的误识尾巴（+1 / 1 / 】/ 】等 表示「二」被拆读）
    m = re.search(r"([0-9]{1,2})([\+\-]?)([0-9]?)\s*回", s)
    if m:
        head = m.group(1)
        tail = (m.group(2) or "") + (m.group(3) or "")
        try:
            v = int(head)
        except Exception:
            v = None
        if v is not None:
            # 「川十1回」= 三 + 十 + 1 -> 1 其实是「二」被拆 -> 32
            if tail in ("1", "+1"):
                v = v * 10 + 2
            elif tail in ("0", "+0"):
                v = v * 10
            if 1 <= v <= 40:
                return v
    return None


def parse_shapes(s):
    """从版心串里按形近字映射解析回号。

    做法：取「回」字前、书名/卷次字后的连续片段，尝试所有候选映射组合，
    拼成中文数字串后求值，取 1..40 范围内且最接近版面语义的解。
    """
    if "回" not in s:
        return None
    # 去掉书名与卷次标记
    core = re.sub(r"[筆綉繡像生花捲卷]", "", s)
    core = core.replace("第", "").replace("回", "")
    # 「川十1回」的末位 1 是「二」被拆读；「+三回」的 + 忽略
    core = core.replace("+", "")
    if re.search(r"1$", core) and len(core) >= 3:
        core = core[:-1] + "二"
    core = re.sub(r"[0-9\s\-]+", "", core)
    if not core or len(core) > 6:
        return None
    # 枚举所有映射
    opts = []
    for ch in core:
        o = CANDS.get(ch)
        if not o:
            o = []
        opts.append(o)
    best = None
    import itertools
    for combo in itertools.product(*opts):
        if not all(combo):
            continue
        cand = "".join(combo)
        try:
            v = huifix.cn_to_int(cand)
        except Exception:
            continue
        if v and 1 <= v <= 40:
            # 优先取「组合中含真实数字字最少」的解（少用形近字 -> 更可信）
            cost = sum(1 for ch, o in zip(core, combo)
                       if ch not in "一二三四五六七八九十零百")
            if best is None or (cost, -v) < (best[0], -best[1]):
                best = (cost, v)
    return best[1] if best else None


# 扫描
rows = []
for pno, units in pages:
    if pno < 12:
        continue
    n = len(units)
    for i, u in enumerate(units):
        if i >= 4 and i < n - 4:
            continue
        s = u.strip()
        if len(s) > 14 or "回" not in s:
            continue
        v = parse_direct(s)
        method = "direct"
        if v is None:
            v = parse_shapes(s)
            method = "shape"
        if v:
            rows.append({"page": pno, "zone": "head" if i < 4 else "tail",
                         "idx": i, "raw": s, "v": v, "m": method})

print("版心回号观测: %d 条 (direct %d / shape %d)"
      % (len(rows), sum(1 for r in rows if r["m"] == "direct"),
         sum(1 for r in rows if r["m"] == "shape")))
cnt = collections.Counter(r["v"] for r in rows)
print("回号分布:", dict(sorted(cnt.items())))
direct = [r for r in rows if r["m"] == "direct"]
dcnt = collections.Counter(r["v"] for r in direct)
print("仅 direct 分布:", dict(sorted(dcnt.items())))

# 与定稿对照
seq = json.load(open(r"D:\Program Files\WorkBuddy\bshtmp\work\hui_final_seq.json", encoding="utf-8"))
known = {int(x["page"]): int(x["hui"]) for x in seq}
bounds = sorted(known.items()) + [(10 ** 9, 0)]
print()
print("=" * 88)
print("区间校验")
print("=" * 88)
ok = bad = 0
for i in range(len(bounds) - 1):
    p, h = bounds[i]
    hi = bounds[i + 1][0]
    votes = collections.Counter(r["v"] for r in rows if p <= r["page"] < hi)
    dvotes = collections.Counter(r["v"] for r in direct if p <= r["page"] < hi)
    top = votes.most_common(3)
    dtop = dvotes.most_common(3)
    mark = "OK" if top and top[0][0] == h else "!!"
    dmark = "OK" if dtop and dtop[0][0] == h else "!!"
    if dmark == "OK":
        ok += 1
    else:
        bad += 1
    print("  %s 第%-3d回 p%-5d..p%-5d 全=%-22s 仅direct=%s"
          % (dmark, h, p, hi - 1, str(dict(top)), str(dict(dtop))))
print()
print("仅 direct 口径: 吻合 %d / 不符 %d" % (ok, bad))

json.dump(rows, open(r"D:\Program Files\WorkBuddy\bshtmp\work\hui_banxin_v16.json", "w",
                     encoding="utf-8"), ensure_ascii=False, indent=1)
