# -*- coding: utf-8 -*-
"""回号规范化：把底稿中破碎的「第X回」残骸改写为规范回号行。

问题
----
底稿 book_base.json 里回号残骸 402 处，形态破碎：
    '第五回'（规范）/'第二吉一回'（廿->吉）/'一百元十五'（十->一百元）
    '第十一1'（与下一单元粘连）/'三十1回'/'笨十川回'
    '號像年生花海三第十五回'（版心款与回号混排）
严格正则 `^第X回$` 只命中 62 处 -> 成品的 18 个回号。

本脚本做法（**不动底稿**，产出修正后的页单元表）
------------------------------------------------
1. 扫描 body 页，收集所有回号残骸候选（含 OCR 变体）：
   - 规范：`^第X回$`
   - 变体：含「回」且含数字，或以「回」结尾且前缀是数字噪声
2. 用**回号语义解析**把残骸解析成整数：
   - 规范中文数字直接转
   - OCR 常见混淆表：吉/士/土/於/千->十, 元/尺/允/外->九, 式->八,
     大/公->六, 其->七, 兮->三, 廿->二十, 弍->二, 弎->三, 弌->一,
     川/十1->十（形近）, 1->一, 11->十一, 】->一
   - 形如「第十一1」= 十一 + 误识的 1（重复位）-> 取前缀
3. 解析出整数后，与**权威回号序列**做**单调序列比对**：
   残骸序列（按页序）应当是若干个严格递增的整数，
   而版心/正文提及会产生噪声（重复、乱序）。
   用 DP 求最长**严格递增子序列**（LIS）保留下来的锚点，
   那些保留下来的就是真回号标题行，其余全部剔除。
4. 权威回号从 hui_final_seq.json 取（33 条，已三源交叉验证）。

输出：work/hui_norm_plan.json
      { 页码: { ui: 规范回号文本, ... } }
"""
import os, sys, json, re, collections

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)

CN = "零一二三四五六七八九"
# OCR 形近/音近混淆：错识字符 -> 正确数字词
FIX = {
    "吉": "十", "士": "十", "土": "十", "於": "十", "千": "十",
    "元": "九", "尺": "九", "允": "九", "外": "九", "丸": "九",
    "式": "八", "大": "六", "公": "六", "其": "七", "兮": "三",
    "丗": "卅", "廿": "二十", "弍": "二", "弎": "三", "弌": "一",
    "川": "十", "州": "十", "一": "一",
    "】": "一", "＋": "一", "+": "一", "1": "一", "0": "零",
}
DIG_CH = "0123456789一二三四五六七八九十百零两吉士土於千元尺允外丸式大公其兮丗廿弍弎弌川州】+"

# 正文提及排除（不能含「一回」「十回」——那是真回号）
EXCLUDE = re.compile(
    r"回[續续]|看回|此回|下回|上回|前回|兩回|一回生|回身|回頭|回轉|回話|"
    r"回思|回顧|回想|回覆|回答|回禀|回報|回信|回禮|回帖|回書|回春|回門|"
    r"回朝|回光|回天|回煞|回神|回巢|回洞|回思量")


def cn_to_int(d):
    """中文数字（可含 OCR 混淆字符已替换）-> 整数。"""
    D = {"零": 0, "〇": 0, "一": 1, "二": 2, "三": 3, "四": 4, "五": 5,
         "六": 6, "七": 7, "八": 8, "九": 9}
    U = {"十": 10, "百": 100, "千": 1000}
    total = section = number = 0
    for ch in d:
        if ch in D:
            number = D[ch]
        elif ch in U:
            unit = U[ch]
            if unit == 10:
                section += (number if number else 1) * 10
                number = 0
            else:
                section += number * unit
                number = 0
            total += section
            section = 0
    return total + section + number


def int_to_cn(n):
    if n <= 0:
        return str(n)
    if n < 10:
        return CN[n]
    if n < 20:
        return "十" + (CN[n % 10] if n % 10 else "")
    if n < 100:
        return CN[n // 10] + "十" + (CN[n % 10] if n % 10 else "")
    s = CN[n // 100] + "百"
    r = n % 100
    if r == 0:
        return s
    if r < 10:
        return s + "零" + CN[r]
    return s + int_to_cn(r)


def parse_num(s):
    """把回号里的数字串（可能含 OCR 混淆）解析为整数，失败返回 None。"""
    if not s:
        return None
    # 纯阿拉伯数字：'11' -> 11, '1' -> 1
    if re.match(r"^\d+$", s):
        try:
            return int(s)
        except ValueError:
            return None
    # 形如 '十1'（十 + 误识的阿拉伯 1）：先按阿拉伯位处理
    m = re.match(r"^([%s]*)(\d)$" % re.escape(CN + "十百千"), s)
    if m:
        head, tail = m.group(1), int(m.group(2))
        if head:
            t = "".join(FIX.get(c, c) for c in head)
            if all(c in CN + "十百千" for c in t):
                v = cn_to_int(t)
                if v:
                    return v * 10 + tail if t.endswith("十") and v % 10 == 0 else v
        return None
    t = "".join(FIX.get(c, c) for c in s)
    t = t.replace("卅", "三十")
    if not all(c in CN + "十百千" for c in t):
        return None
    v = cn_to_int(t)
    return v if v > 0 else None


RE_NUM = re.compile(r"[%s]+" % re.escape(DIG_CH))


def extract_candidates(text):
    """从单元文本中提取回号候选整数列表。"""
    t = str(text).strip()
    if "回" not in t or len(t) > 24:
        return []
    if EXCLUDE.search(t):
        return []
    out = []
    # 优先：'第X回' 形态
    for m in re.finditer(r"第([%s]{1,6})回" % re.escape(DIG_CH), t):
        v = parse_num(m.group(1))
        if v:
            out.append(v)
    # 次选：结尾 'X回'（前缀可为噪声）
    for m in re.finditer(r"([%s]{1,6})回\s*$" % re.escape(DIG_CH), t):
        v = parse_num(m.group(1))
        if v:
            out.append(v)
    # 再次：整串只有数字噪声（'第十一1' 这种没有「回」）
    if not out:
        m = re.match(r"^第?([%s]{1,6})$" % re.escape(DIG_CH), t)
        if m:
            v = parse_num(m.group(1))
            if v:
                out.append(v)
    return out


def main():
    base = json.load(open(os.path.join(BASE, "work", "book_base.json"),
                          encoding="utf-8"))
    seq = {int(x["hui"]): int(x["page"]) for x in
           json.load(open(os.path.join(BASE, "work", "hui_final_seq.json"),
                          encoding="utf-8"))}
    print("权威回号 %d 个: 起始页 %s" % (len(seq), sorted(seq.items())[:5]))

    # 收集候选
    cands = []
    for pg in base["pages"]:
        if pg.get("kind") != "body":
            continue
        for i, u in enumerate(pg["u"]):
            vs = extract_candidates(u)
            for v in vs:
                cands.append({"p": int(pg["p"]), "i": i, "v": v,
                              "raw": str(u)})

    print("候选回号 %d 个" % len(cands))
    vc = collections.Counter(c["v"] for c in cands)
    print("按数值分布:", sorted(vc.items()))

    # 真回号标题行：**页序单调** + 数值严格递增的 LIS
    # 候选已按 (页, ui) 排序；求数值严格递增的最长子序列
    def lis(seq_items):
        n = len(seq_items)
        f = [1] * n
        prev = [-1] * n
        for i in range(n):
            for j in range(i):
                if seq_items[j]["v"] < seq_items[i]["v"] and f[j] + 1 > f[i]:
                    f[i] = f[j] + 1
                    prev[i] = j
        if not n:
            return [], []
        bi = max(range(n), key=lambda i: f[i])
        path = []
        while bi != -1:
            path.append(seq_items[bi])
            bi = prev[bi]
        path.reverse()
        return path, f

    path, flen = lis(cands)
    flen = max(flen) if flen else 0
    print()
    print("LIS 长度 %d（回号真值 %d 个）" % (flen, len(seq)))
    for c in path:
        print("  页%-6d ui%-4d 值=%-3d %r" % (c["p"], c["i"], c["v"],
                                              c["raw"][:24]))

    # 与权威序列比对
    print()
    auth = sorted(seq)
    got = [c["v"] for c in path]
    print("LIS 数值序列:", got)
    print("权威数值序列:", auth)
    missing = [v for v in auth if v not in got]
    extra = [v for v in got if v not in auth]
    print("LIS 中缺:", missing, " 多:", extra)

    json.dump({"path": path, "auth": auth,
               "missing": missing, "extra": extra},
              open(os.path.join(BASE, "work", "hui_lis.json"), "w",
                   encoding="utf-8"), ensure_ascii=False, indent=1)
    print("已写 work/hui_lis.json")


if __name__ == "__main__":
    main()
