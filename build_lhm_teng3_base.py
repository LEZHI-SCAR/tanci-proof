# -*- coding: utf-8 -*-
"""《榴花梦》誊印影印本 -> 底稿 JSON（正序版 v3 · **书册自然序**）。

为什么要有 v3
------------
`build_lhm_teng2_base.py` 用 `sorted(glob.glob(...))` 拼页，
得到的是**文件名字符串序**：

    01, 01附, 02, 02附, ..., 09, 100, 101, ..., 109, 10, 110, ...

于是「全书行序列」被彻底打乱（`10_` 排在 `109_` 后面），
而行级对齐假设行序 = 书序 → **对齐率只有 5.95%** 的头号根因。

v3 改为**按册号数字排序**（正册在前，同册的附册紧随其后）：

    01, 01附, 02, 02附, ..., 10, 11, ..., 186

附带字段：
  * `vol` : 册号（int）
  * `aux` : 是否附册（校勘/目录/题词，1998 侧无对应正文，不参与对齐）

用法：
    python build_lhm_teng3_base.py
"""
import config_paths as _cfg
import os
import re
import sys
import json
import time
import glob
import collections

BASE = _cfg.BASE
NEWBOOK = _cfg.NEWBOOK
TENG_DIR = os.path.join(NEWBOOK, "榴花梦-李桂玉", "誊印全本_正序")
BASE_JSON = os.path.join(BASE, "work", "lhm_teng_base3.json")
REPORT = os.path.join(BASE, "logs", "build_lhm_teng3_report.json")

PAGE = re.compile(r"^=+\s*第\s*(\d+)\s*页\s*=+\s*$", re.M)
NL = re.compile(r"\r\n|\r|\n")
HAN = re.compile(r"[\u3400-\u9fff]")
RE_JUAN = re.compile(r"^第[0-9一二三四五六七八九十百零兩两〇]+卷$")
RE_BANXIN = re.compile(r"榴花[夢梦]")
NO_TEXT = "无识别文字"


def classify_line(s):
    t = s.strip()
    if not t:
        return "skip", ""
    if NO_TEXT in t:
        return "skip", ""
    if re.fullmatch(r"[0-9〇○O\s]+", t):
        return "skip", ""
    if RE_JUAN.match(t):
        return "juan", t
    if RE_BANXIN.search(t) and len(t) <= 12:
        return "banxin", t
    if len(HAN.findall(t)) == 0:
        return "skip", ""
    return "text", t


def vol_key(fp):
    """册号数字排序：正册在前，同号附册紧随其后。"""
    bn = os.path.basename(fp)
    m = re.match(r"^(\d+)_", bn)
    n = int(m.group(1)) if m else 9999
    return (n, 1 if "附册" in bn else 0, bn)


def main():
    files = sorted(glob.glob(os.path.join(TENG_DIR, "*.txt")), key=vol_key)
    print("输入册数: %d（按册号数字排序）" % len(files))
    print("  首 5 个: %s" % [os.path.basename(f)[:26] for f in files[:5]])
    print("  末 3 个: %s" % [os.path.basename(f)[:26] for f in files[-3:]])
    pages = []
    stat = collections.Counter()
    lenhist = collections.Counter()
    auxpages = 0
    t0 = time.time()
    for fp in files:
        bn = os.path.basename(fp)
        is_aux = "附册" in bn
        m = re.match(r"^(\d+)_", bn)
        vol = int(m.group(1)) if m else 0
        raw = open(fp, encoding="utf-8", errors="replace").read()
        raw = NL.sub("\n", raw)
        parts = PAGE.split(raw)
        if parts[0].strip():
            stat["pre"] += 1
        for i in range(1, len(parts), 2):
            pno = int(parts[i])
            body = parts[i + 1]
            units, kinds = [], []
            for ln in body.split("\n"):
                k, t = classify_line(ln)
                stat[k] += 1
                if k == "text":
                    units.append(t)
                    kinds.append("t")
                    lenhist[len(HAN.findall(t))] += 1
                elif k == "juan":
                    units.append(t)
                    kinds.append("j")
                elif k == "banxin":
                    units.append(t)
                    kinds.append("b")
            if not units:
                continue
            if is_aux:
                auxpages += 1
            pages.append({"p": pno, "f": bn, "aux": is_aux, "vol": vol,
                          "u": units, "k": kinds})
        if len(pages) % 5000 < 40:
            print("  %s: 累计 %d 页 (%.0fs)" % (bn[:26], len(pages), time.time() - t0),
                  flush=True)

    os.makedirs(os.path.dirname(BASE_JSON), exist_ok=True)
    with open(BASE_JSON, "w", encoding="utf-8") as f:
        json.dump({"pages": pages}, f, ensure_ascii=False)

    ntext = sum(len(p["u"]) for p in pages)
    n7 = sum(v for k, v in lenhist.items() if k == 7)
    nt_main = sum(len(p["u"]) for p in pages if not p["aux"])
    print("底稿写入 %s" % BASE_JSON)
    print("  页数 %d（其中附册 %d 页）  单元总数 %d（正文册 %d）"
          % (len(pages), auxpages, ntext, nt_main))
    print("  行分类 %s" % dict(stat))
    tot = sum(lenhist.values())
    print("  行长分布(前12): %s" % sorted(lenhist.items())[:12])
    print("  恰 7 字行 %d / %d = %.2f%%" % (n7, tot, 100.0 * n7 / max(tot, 1)))
    print("  7 的倍数行 %.2f%%"
          % (100.0 * sum(v for k, v in lenhist.items() if k % 7 == 0 and k >= 7)
             / max(tot, 1)))
    with open(REPORT, "w", encoding="utf-8") as f:
        json.dump({"pages": len(pages), "aux_pages": auxpages,
                   "units": ntext, "units_main": nt_main,
                   "kinds": dict(stat),
                   "lenhist": {str(k): v for k, v in lenhist.items()},
                   "verse7": n7, "src": TENG_DIR,
                   "order": "vol_key(册号数字, 附册后置)"}, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
