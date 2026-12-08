# -*- coding: utf-8 -*-
"""步骤 E-3 探针 2：誊印影印本 OCR 的**列长结构**。

════════════════════════════════════════════════════════════════════
为什么必须重查
════════════════════════════════════════════════════════════════════
手册（步骤 E）写：
  「竖排影印 OCR 未拆列前不可用格律（成立度只有 26%~40%，
    因 OCR 把 2~3 韵句并成一列）」

probe_e3_prod_domain.py 的实测数据**与这个归因不符**：
  誊印影印本行长 top5 = {7: 234,396 (41.6%), 6: 176,659 (31.4%),
                          5: 73,055 (13.0%), 4: 22,153, 3: 8,244}
  ⇒ 绝大多数列**就是 1 个韵句（7 格）**，而不是 2~3 个韵句并成 14~21 格。
  ⇒ 「并成一列」不是主因；**「OCR 漏字」才是**。

这会改变步骤 E 在生产域的**用法**：
  若主因是并列 ⇒ 格律要用来「拆列」（找列内 7 的倍数切点）
  若主因是漏字 ⇒ 格律要用来「**判缺**」（这列本该 7 格，现在几格）
两者是完全不同的工程动作。

本探针给出可判定证据：
  ① 列长完整分布（含长尾）
  ② 相对「7 格理想列」的差值分布 ⇒ 缺字数直方图
  ③ 长行（> 7 格 ⇒ 真并列）占比
  ④ 与 1998 排印本（横排，OCR 基本不缺字）对照
"""
import os
import re
import sys
import json
from collections import Counter

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
sys.path.insert(0, BASE)

HAN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")
IDEAL = 7          # 一列 = 一个七言韵句


def load_teng_lines():
    """影印正序底稿的行（竖列 OCR）。"""
    d = json.load(open(os.path.join(BASE, "work", "lhm_teng_base2.json"),
                       encoding="utf-8"))
    out = []
    for pg in d["pages"]:
        us = pg.get("u") or []
        ks = pg.get("k") or []
        for i, t in enumerate(us):
            kind = ks[i] if i < len(ks) else "t"
            if kind != "t":
                continue
            s = t.strip()
            if not s or re.match(r"^=+\s*第", s):
                continue
            han = HAN.findall(s)
            if not han:
                continue
            out.append(len(han))
    return out


def load_1998_lines():
    d = r"D:\文稿夹\新书\榴花梦（1998版全十册）"
    out = []
    for fn in sorted(os.listdir(d)):
        if not fn.endswith(".txt"):
            continue
        with open(os.path.join(d, fn), encoding="utf-8", errors="ignore") as f:
            for ln in f:
                han = HAN.findall(ln)
                if han:
                    out.append(len(han))
    return out


def report(lens, label, unit_desc):
    n = len(lens)
    c = Counter(lens)
    print("\n【%s】%s  行数 %d" % (label, unit_desc, n))
    print("  列长完整分布（全部出现过的长度）：")
    print("    " + "  ".join("%d字:%.2f%%" % (k, 100.0 * v / n)
                             for k, v in sorted(c.items())))
    short = sum(v for k, v in c.items() if k < IDEAL)
    exact = c.get(IDEAL, 0)
    long_ = sum(v for k, v in c.items() if k > IDEAL)
    print("  短于 %d 格（疑漏字）：%d (%.2f%%)" % (IDEAL, short, 100.0 * short / n))
    print("  恰 %d 格：%d (%.2f%%)" % (IDEAL, exact, 100.0 * exact / n))
    print("  长于 %d 格（疑并列）：%d (%.2f%%)" % (IDEAL, long_, 100.0 * long_ / n))
    # 缺字数直方图（把 >7 的行按 7 的倍数折算成「几个韵句」）
    miss = Counter()
    for L, v in c.items():
        if L < IDEAL:
            miss[IDEAL - L] += v
    tot_short = sum(miss.values())
    print("  缺字直方图（仅短列）：" +
          "  ".join("%d缺:%d(%.1f%%)" % (k, v, 100.0 * v / max(1, tot_short))
                    for k, v in sorted(miss.items())))
    miss_chars = sum(k * v for k, v in miss.items())
    print("  ⇒ 短列共缺 %d 字（占短列字数 %.2f%%）"
          % (miss_chars,
             100.0 * miss_chars / max(1, sum((IDEAL - k) * v for k, v in miss.items()))))
    # 「整列缺字」的字数损失
    loss = sum((IDEAL - k) * v for k, v in miss.items())
    print("  ⇒ 若每列本应 %d 格，则这些列共少 %d 格（占应有多少格的 %.2f%%）"
          % (IDEAL, loss, 100.0 * loss / max(1, n * IDEAL)))
    return {"n": n, "exact": exact / n, "short": short / n, "long": long_ / n}


def main():
    print("=" * 76)
    print("誊印影印本 OCR 列长结构探针 —— 检验「并列」还是「漏字」")
    print("=" * 76)
    try:
        teng = load_teng_lines()
        report(teng, "《榴花梦》誊印影印本（竖列 OCR）", "正序底稿")
    except Exception as e:
        print("影印底稿读取失败: %s" % e)
    try:
        v98 = load_1998_lines()
        report(v98, "《榴花梦》1998 影印排印本（横排行 OCR）", "整行")
    except Exception as e:
        print("1998 读取失败: %s" % e)


if __name__ == "__main__":
    main()
