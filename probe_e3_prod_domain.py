# -*- coding: utf-8 -*-
"""步骤 E-3 探针：候选生成器在**生产域**上的适用性界定。

为什么必须测
------------
步骤 E 的最终用途是给《榴花梦》誊印影印本（竖排 OCR）补标点。
但手册已警告：
  「竖排影印 OCR 未拆列前不可用格律（成立度只有 26%~40%），
    因 OCR 把 2~3 韵句并成一列」

本探针把这句话**量化**：
  对影印底稿的每一行（= 一竖列），量：
    * 行内汉字数 mod 7 的分布
    * 「行 = 单韵句」的比例
    * 「行 = 整联（2 韵句）」的比例
  ⇒ 判定格律先验在生产域到底能不能用。

若生产域不可用 ⇒ 步骤 E 的候选生成器只能服务于
  「已分行的横排文本」（如 1998 排印本、晋江版），
  这是**适用域收窄**，不是失败 —— 但必须写清楚。
"""
import os
import re
import sys
import json
from collections import Counter

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
HAN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")


def load_teng_lines():
    """影印正序底稿的行。

    结构：pages = [{"p":页号, "f":文件名, "aux":bool, "u":[行文本], "k":[行类型]}, ...]
      u = 每页的行文本（竖列）
      k = 行类型（"t" = 正文）
    """
    d = json.load(open(os.path.join(BASE, "work", "lhm_teng_base2.json"),
                       encoding="utf-8"))
    lines = []
    for pg in d["pages"]:
        us = pg.get("u") or []
        ks = pg.get("k") or []
        for i, t in enumerate(us):
            kind = ks[i] if i < len(ks) else "t"
            lines.append((kind, t))
    return lines


def load_1998_lines():
    d = r"D:\文稿夹\新书\榴花梦（1998版全十册）"
    lines = []
    for fn in sorted(os.listdir(d)):
        if not fn.endswith(".txt"):
            continue
        with open(os.path.join(d, fn), encoding="utf-8", errors="ignore") as f:
            for ln in f:
                lines.append(ln)
    return lines


def analyze(lines, label, strip_page=True):
    mods = Counter()
    lens = Counter()
    n = 0
    for item in lines:
        kind, raw = item if isinstance(item, tuple) else ("t", item)
        if kind != "t":
            continue
        s = raw.strip()
        if strip_page and re.match(r"^=+\s*第", s):
            continue
        han = HAN.findall(s)
        if not han:
            continue
        n += 1
        L = len(han)
        lens[L] += 1
        mods[L % 7] += 1
    print("\n【%s】行数 %d" % (label, n))
    print("   行长 top12: %s" % dict(lens.most_common(12)))
    print("   行长 mod7 分布: %s" % {k: "%.1f%%" % (100.0 * v / n)
                                    for k, v in sorted(mods.items())})
    mult7 = sum(v for k, v in lens.items() if k >= 7 and k % 7 == 0)
    print("   长度为 7 倍数（≥7）的行：%d (%.1f%%)" %
          (mult7, 100.0 * mult7 / max(1, n)))
    print("   恰 7 字：%d (%.1f%%)" %
          (lens.get(7, 0), 100.0 * lens.get(7, 0) / max(1, n)))
    return {"n": n, "mods": dict(mods), "mult7": mult7 / max(1, n)}


def main():
    print("=" * 76)
    print("步骤 E-3 探针：格律先验在生产域的成立度")
    print("=" * 76)

    try:
        teng = load_teng_lines()
        analyze(teng, "《榴花梦》誊印影印本 · 正序底稿（竖列 OCR）")
    except Exception as e:
        print("影印底稿读取失败: %s" % e)

    try:
        v98 = load_1998_lines()
        analyze(v98, "《榴花梦》1998 影印排印本（横排行 OCR）")
    except Exception as e:
        print("1998 读取失败: %s" % e)

    # 晋江版（已分行 + 人工精校标点）作为对照
    import build_lhm_jj_verses as B
    files = sorted(f for f in os.listdir(B.SRC_DIR) if f.endswith(".txt")
                   and B.FULLTEXT_MARK not in f and f not in B.PROSE_FILES)
    jj = []
    for fn in files:
        with open(os.path.join(B.SRC_DIR, fn), encoding="utf-8") as f:
            jj.extend(f.read().split("\n"))
    analyze(jj, "《榴花梦》晋江版（横排 · 人工精校）")


if __name__ == "__main__":
    main()
