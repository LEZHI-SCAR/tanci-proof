# -*- coding: utf-8 -*-
"""D-⑧ 终验：6 本正文的状态核对 + **风险清单**（仍可能改义/待看的字）。

风险清单的定义：某个字 X 在本书里，s2t 会把它换成另一个字（Y），而 X 本身
也是合法繁体/古字用法 ⇒ 换字可能**改变字义**，须看图定。
"""
import os, re, json, glob, collections, opencc, csv

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
DELIV = r"D:\文稿夹\新书"
HAN = re.compile(r"[\u4e00-\u9fff]")
cc = opencc.OpenCC("s2t")

BOOKS = [
    ("玉釧緣-機械校對版.txt", "清刻本", "位置级（校记逐位置定案）"),
    ("再造天-機械校對版.txt", "道光刻本", "单遍 s2t"),
    ("子虛記-機械校對版.txt", "石印排印本", "单遍 s2t"),
    ("金魚緣-機械校對版.txt", "手寫抄本", "单遍 s2t"),
    ("天雨花-機械校對版.txt", "1934 排印本", "单遍 s2t"),
    ("天雨花-機械校對版·雙源.txt", "1934 排印本", "单遍 s2t"),
]
# 「改了可能改义」的繁体形：这些字的简体形本身也是通行繁体/古字用法
RISKY = {
    "了": "瞭（了＝语助词，瞭＝瞭解）", "只": "隻", "回": "迴", "面": "麪/麵",
    "系": "係", "向": "嚮", "划": "劃", "辟": "闢", "采": "採", "托": "託",
    "托": "託", "台": "臺/檯", "征": "徵", "群": "羣", "准": "準", "游": "遊",
    "占": "佔", "几": "幾", "丰": "豐", "凶": "兇", "岳": "嶽", "云": "雲",
    "于": "於", "后": "後", "干": "幹/乾", "里": "裡/裏", "发": "發/髮",
    "后": "後", "与": "與", "万": "萬", "体": "體", "听": "聽", "儿": "兒",
    "个": "個", "却": "卻", "沈": "瀋", "折": "摺", "什": "甚",
}
# 真正的「纯简体」对照（改了一定对，或基本无害）
SAFE = set("国華华国见见将将内内业业无无云云个个体体万萬与與双雙欢歡会會"
           "县縣听聽丽麗点點联聯难難学學处處发發读讀写寫语語说說书書长長门門"
           "问問间間时時实實从從义義乐樂东東气氣几幾")

rows = []
print("=" * 96)
print("D-⑧ 终验：6 本正文状态 + 风险清单")
print("=" * 96)
print("%-26s %-11s %-22s %9s %9s %9s"
      % ("文件", "底本", "还原方式", "汉字", "简体形", "风险字次"))
for fn, base, how in BOOKS:
    p = os.path.join(DELIV, fn)
    if not os.path.exists(p):
        print("   ✗ 缺失", fn)
        continue
    s = open(p, encoding="utf-8").read()
    h = HAN.findall(s)
    cnt = collections.Counter(h)
    simp = sum(1 for c in h if cc.convert(c) != c)
    risk = sum(v for c, v in cnt.items() if c in RISKY)
    print("%-26s %-11s %-22s %9d %9d %9d"
          % (fn[:24], base, how, len(h), simp, risk))
    for c, v in cnt.most_common():
        if c in RISKY:
            rows.append([fn, base, c, v, cc.convert(c), RISKY[c]])

print()
print("── 风险字明细（按书 × 字）──")
byfn = collections.defaultdict(list)
for r in rows:
    byfn[r[0]].append(r)
out = os.path.join(BASE, "work", "trad_risk_list.tsv")
with open(out, "w", encoding="utf-8", newline="") as f:
    w = csv.writer(f, delimiter="\t")
    w.writerow(["文件", "底本", "刻本侧字形", "次数", "s2t会改成", "风险说明"])
    for r in rows:
        w.writerow(r)
for fn in byfn:
    rs = sorted(byfn[fn], key=lambda r: -r[3])
    tot = sum(r[3] for r in rs)
    print("  %s（合计 %d 次）：" % (fn[:26], tot))
    print("     " + "、".join("%s×%d" % (r[2], r[3]) for r in rs[:14]))
print("\n写出", out)
