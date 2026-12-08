# -*- coding: utf-8 -*-
"""版心回号宽松扫描 + 全书回号最终定稿 v13。

新发现
------
版心回号 OCR 形态极其多样：
    正确     「第三回」「第十二回」
    缺字     「十回」「十一回」
    形近     「第士回」(七)「第大回」(八)「第犬回」(八)「第外回」(八)
    乱码     「妖11回」「戴11回」「餓11回」「餓十回」「然六回」「菜六回」
             「第江回」「第於回」「葉二回」「叶九回」「餓十回」「笨11十回」
             「新州+三回」「第於是回」
    带杂字   「情榮擊生花捲一第士回」「捕彩筆生花舒三第九回」

因此不能用「第X回」正则，必须用「含回字且长度 <= 12」+ 上下文（版心带）来定位，
再从字串中抽取数字（含形近字映射）。

形近数字映射（实测）：
    士/土 -> 七    大/犬/式/其/外 -> 八
    么 -> 么      江 -> ?
    於 -> 十      葉 -> 十
    餓 -> 二      戴 -> 二
    然 -> 四      妖 -> 二
    笨 -> 第      州 -> 三
"""
import os, sys, re, json, collections
sys.path.insert(0, r"D:\Program Files\WorkBuddy\bshtmp")
import huifix

base = json.load(open(r"D:\Program Files\WorkBuddy\bshtmp\work\book_base.json", encoding="utf-8"))
pages = [(p["p"], p["u"]) for p in base["pages"]]

# 版心带 = 页首4 / 页尾4
BANDS = 4

# 形近字 -> 数字
SHAPE = {
    "士": "七", "土": "七", "七": "七",
    "大": "八", "犬": "八", "式": "八", "其": "八", "外": "八", "八": "八",
    "於": "十", "叶": "十", "葉": "十", "十": "十",
    "餓": "二", "戴": "二", "妖": "二", "二": "二",
    "然": "四", "四": "四",
    "州": "三", "三": "三",
    "五": "五", "六": "六", "九": "九", "一": "一",
    "零": "零", "〇": "零", "百": "百",
}
RE_NUM = re.compile(r"[一二三四五六七八九十百零〇]")


def parse_hui(text):
    """从版心串里抽取回号。返回 int 或 None。"""
    if "回" not in text:
        return None
    # 去掉书名/卷次字
    core = re.sub(r"[筆綉繡像生花捲卷第回\d\s\+\-]+", "K", text)
    # 直接找「数字+回」
    m = re.search(r"([一二三四五六七八九十百零〇]+)\s*回", text)
    if m:
        d = "".join(SHAPE.get(c, c) for c in m.group(1))
        try:
            v = huifix.cn_to_int(d)
            if v and 1 <= v <= 40:
                return v
        except Exception:
            pass
    # 阿拉伯数字
    m = re.search(r"(\d{1,2})\s*回", text)
    if m:
        v = int(m.group(1))
        if 1 <= v <= 40:
            return v
    # 乱码单字（如「11回」「+三回」）
    m = re.search(r"([0-9+\-]{1,3})\s*回", text)
    if m:
        s = m.group(1).replace("+", "").replace("-", "")
        if s.isdigit():
            v = int(s)
            if 1 <= v <= 40:
                return v
    # 形近单字（「第士回」「餓十回」）
    m = re.search(r"[第劄]([一二三四五六七八九十])回", text)
    if m:
        d = SHAPE.get(m.group(1), m.group(1))
        try:
            v = huifix.cn_to_int(d)
            if v and 1 <= v <= 40:
                return v
        except Exception:
            pass
    return None


# 扫描
obs = []
for pno, units in pages:
    if pno < 12:
        continue
    n = len(units)
    for i, u in enumerate(units):
        if i < BANDS or i >= n - BANDS:
            s = u.strip()
            if len(s) > 14:
                continue
            v = parse_hui(s)
            if v:
                obs.append({"page": pno, "zone": "head" if i < BANDS else "tail",
                            "idx": i, "raw": s, "v": v})

print("宽松版心回号观测: %d 条" % len(obs))
cnt = collections.Counter(o["v"] for o in obs)
print("回号值分布:", dict(sorted(cnt.items())))

# 已知锚点（页 -> 回号）
known = {12: 1, 49: 2, 84: 3, 126: 4, 159: 5, 196: 6, 234: 7, 284: 8,
         328: 9, 364: 10, 402: 11, 444: 12, 484: 13, 517: 14, 560: 15,
         598: 16, 643: 17, 685: 18, 723: 19, 759: 20, 799: 21, 834: 22,
         877: 23, 915: 24, 962: 25, 999: 26, 1037: 27, 1126: 29, 1267: 32}
kpages = sorted(known.items())
print()
print("=" * 92)
print("区间内版心回号统计（用宽松扫描）")
print("=" * 92)
for i, (p, h) in enumerate(kpages):
    lo = p
    hi = kpages[i + 1][0] if i + 1 < len(kpages) else 10 ** 9
    votes = collections.Counter()
    for o in obs:
        if lo <= o["page"] < hi:
            votes[o["v"]] += 1
    top = votes.most_common(4)
    ok = "OK" if top and top[0][0] == h else "!!"
    print("  %s 第%-3d回 p%-5d..p%-5d 票=%s" % (ok, h, lo, hi - 1, dict(top)))

json.dump(obs, open(r"D:\Program Files\WorkBuddy\bshtmp\work\hui_banxin_all.json", "w",
                    encoding="utf-8"), ensure_ascii=False, indent=1)
