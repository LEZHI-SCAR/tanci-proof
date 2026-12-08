# -*- coding: utf-8 -*-
import os, json, re
WORK = r"D:\Program Files\WorkBuddy\bshtmp\books\tianyuhua_pai"
CN = "0-9一二三四五六七八九十百零两"
RE_ONLY = re.compile(r"^第([%s]{1,4})回$" % CN)

for pg in (6, 7, 52, 96, 374):
    d = json.load(open(os.path.join(WORK, "ocr", "p%04d.json" % pg), encoding="utf-8"))
    items = sorted(d["items"], key=lambda it: (it["y0"], it["x0"]))
    print("=== p%04d ===" % pg)
    for i, it in enumerate(items):
        t = it["text"].strip()
        if not t:
            continue
        m = RE_ONLY.match(t)
        flag = ""
        if m:
            # above 检查
            above = [a for a in items
                     if abs(a["x0"] - it["x0"]) < 90 and a["y0"] < it["y0"]
                     and len(a["text"].strip()) > 18]
            flag = " <<纯回号 above=%d>>" % len(above)
            if above:
                flag += " " + str([(a["x0"], a["y0"], a["text"].strip()[:12]) for a in above])
        print("  x=%-5d y=%-5d %s%s" % (it["x0"], it["y0"], t, flag))
