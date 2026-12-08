# -*- coding: utf-8 -*-
"""补齐第 28、33 回的定位。

第 28 回：p1037（第27回）.. p1126（第29回）之间，间距 89 页，
         正常回距 ~40 页 -> 第28回起点约在 p1077 附近
         （p1076 版心读作「二十七」，实为第28回之误识）
第 33 回：p1271 版心 = 第三十三回（head），p1284/p1286 版心 = 第三十三回（tail）
         => 第33回起点在 p1267（第32回）之后，p1268..p1271 之间
         但 p1271 的 idx=2 是版心带（head），说明第33回的回目行
         可能在 p1271 之后的正文中（OCR 未识出）
         或第 33 回即为插图章，回目行完全缺失

处理：若第33回的回目行确实缺失，则在 p1271 处补一行「第 三十三 回」
"""
import os, sys, re, json, collections
sys.path.insert(0, r"D:\Program Files\WorkBuddy\bshtmp")
from hui_global import RE_HUI

base = json.load(open(r"D:\Program Files\WorkBuddy\bshtmp\work\book_base.json", encoding="utf-8"))
pages = [(p["p"], p["u"]) for p in base["pages"]]

# 第28回候选起点：看 p1076..p1090 的内容与版心
print("=== p1074-p1082 首尾 unit ===")
for pno, u in pages:
    if 1074 <= pno <= 1082:
        print("  p%-5d head=%s" % (pno, [t.strip()[:9] for t in u[:4]]))
        print("         tail=%s" % ([t.strip()[:9] for t in u[-4:]],))

print()
print("=== p1268-p1274 首尾 unit ===")
for pno, u in pages:
    if 1268 <= pno <= 1274:
        print("  p%-5d head=%s" % (pno, [t.strip()[:9] for t in u[:4]]))
        print("         tail=%s" % ([t.strip()[:9] for t in u[-4:]],))
