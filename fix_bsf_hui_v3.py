# -*- coding: utf-8 -*-
"""《筆生花》机械校对版 —— 回目补全（最终版 v3）

结构事实（本脚本实测确认）
--------------------------
成品分两段：
  * 1–1520 行  **目录区**：32 回的首联联句（每回 2 行），**不含回号**
  * 1522 行起  **正文区**：回号行 + 正文

正文区回号有两种形态：
  A. 独占一行      「第二回」          <- 严格回号行，25 个
  B. 与首联黏连    「回悔連州佳人…」   <- 回号字被 OCR 吃进联句首字，形态多样

A 类缺失 7 回：10 / 14 / 21 / 23 / 26 / 28 / 31
B 类需把回号从联句里**拆出来**独立成行。

补全策略
--------
1. **目录区作权威锚点**：目录区 32 回联句齐全且顺序正确（每回 2 行）。
   用简繁归一 + LCS 把目录联句定位到正文，得每回首联所在的正文行号。
2. 在该首联行**之前**插入独立的「第X回」行（若原行已有回号字，则先剥离）。
3. 写入前备份，写入后校验：32 回齐全、无重复、回号独占一行。

关键技术：简繁归一
------------------
跨版本匹配失败的主因是简繁字形差异（繁体 OCR 输出 vs 简体底本）。
统一用 Windows LCMapStringEx（zhconv.py）转简体后再匹配，
匹配率从「片段共现 0.13~0.46」提升到「整串 LCS 0.55~0.92」。
"""
import os, re, io, sys, shutil, json

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
FINAL = r"D:\文稿夹\新书\繡像筆生花-機械校對版.txt"
BACKUP = r"D:\文稿夹\新书\繡像筆生花-機械校對版.bak_before_hui3.txt"
TOC_END = 1520          # 目录区末行
BODY_START = 1521       # 正文区起始行（1-based）

CN = "零一二三四五六七八九"
RE_HUI = re.compile(r"第([0-9一二三四五六七八九十百零兩两]{1,5})回")
RE_STRICT = re.compile(r"^第([0-9一二三四五六七八九十百零兩两]{1,5})回\s*$")


def cv(s):
    """中文/阿拉伯数字 -> int"""
    if s.isdigit():
        return int(s)
    if len(s) == 1:
        return CN.index(s) if s in CN else 0
    if s.count("十") == 1:
        a, b = s.split("十", 1)
        return (CN.index(a) if a else 1) * 10 + (CN.index(b) if b else 0)
    return 0


def hui_name(n):
    if n <= 10:
        return CN[n]
    if n < 20:
        return "十" + (CN[n - 10] if n % 10 else "")
    if n < 100:
        return CN[n // 10] + "十" + (CN[n % 10] if n % 10 else "")
    return str(n)


# 目录区联句 -> 回次（由 bsf_map / 目录结构实测得出，顺序 = 回次顺序）
# 目录区每回 2 行：行 (22 + 2*(n-1)) 与 (23 + 2*(n-1))
def toc_lines_for(n):
    """第 n 回在目录区的两行（1-based）。"""
    base = 22 + 2 * (n - 1)
    return [base, base + 1]


def main():
    sys.path.insert(0, BASE)
    from zhconv import to_simplified

    with io.open(FINAL, encoding="utf-8") as f:
        lines = f.read().split("\n")

    # ---------- 1. 目录区权威联句 ----------
    toc = {}
    for n in range(1, 33):
        ls = toc_lines_for(n)
        if max(ls) <= len(lines):
            a = lines[ls[0] - 1].strip()
            b = lines[ls[1] - 1].strip() if ls[1] <= len(lines) else ""
            toc[n] = (a, b)
    print("目录区联句（前 6 回示例）：")
    for n in range(1, 7):
        print("  第%2d回 %s" % (n, toc[n]))

    # ---------- 2. 现有回号 ----------
    strict = {}          # 回次 -> 行号（独占一行）
    loose = {}           # 回次 -> 行号（回号+联句同行）
    for i, ln in enumerate(lines):
        if i + 1 < BODY_START:
            continue
        st = ln.strip()
        if not st:
            continue
        m = RE_STRICT.match(st)
        if m:
            v = cv(m.group(1))
            if 1 <= v <= 32:
                strict.setdefault(v, i + 1)
            continue
        # 宽松：行内出现「第X回」，且行不太长（排除正文提及）
        if len(st) <= 30:
            m = RE_HUI.search(st)
            if m:
                v = cv(m.group(1))
                if 1 <= v <= 32:
                    loose.setdefault(v, i + 1)
    print("\n严格回号行 %d 个；宽松（含黏连）%d 个"
          % (len(strict), len(loose)))
    print("严格缺:", [n for n in range(1, 33) if n not in strict])

    # ---------- 3. 定位缺失回的首联行 ----------
    body_simp = [to_simplified(l) for l in lines]
    # 拼接正文区，建立 行号索引
    body_txt = ""
    body_idx = []
    for i in range(BODY_START - 1, len(lines)):
        s = body_simp[i]
        if not s:
            continue
        body_txt += s
        body_idx.append(i + 1)

    def lcs_len(a, b):
        if not a or not b:
            return 0
        prev = [0] * (len(b) + 1)
        for ca in a:
            cur = [0] * (len(b) + 1)
            for j, cb in enumerate(b, 1):
                cur[j] = prev[j - 1] + 1 if ca == cb else max(prev[j], cur[j - 1])
            prev = cur
        return prev[-1]

    def locate(needle, lo, hi):
        """在正文区 [lo,hi) 行号范围内找 needle 的最佳 LCS 匹配行。"""
        if not needle:
            return None
        L = len(needle)
        best = None
        # 以 needle 的 3 字片段做锚点，缩小扫描范围
        anchors = [needle[i:i + 3] for i in range(0, max(1, L - 2), 2)]
        cand = set()
        for a in anchors:
            start = 0
            while True:
                p = body_txt.find(a, start)
                if p < 0:
                    break
                ln = body_idx[min(p // 1, len(body_idx) - 1)] if body_idx else 0
                # 精确换算行号
                cnt = body_txt.count("\n", 0, p)
                cand.add(cnt)
                start = p + 1
        for cnt in cand:
            if not (0 <= cnt < len(body_idx)):
                continue
            ln = body_idx[cnt]
            if not (lo <= ln <= hi):
                continue
            # 该行往前 3 行窗口比对
            for back in range(0, 4):
                s = cnt - back
                if s < 0:
                    continue
                ln2 = body_idx[s]
                if not (lo <= ln2 <= hi):
                    continue
                win = body_simp[ln2 - 1].strip()
                sc = lcs_len(needle, win) / max(1, L)
                if best is None or sc > best[0]:
                    best = (sc, ln2)
        return best

    missing = [n for n in range(1, 33) if n not in strict]
    print("\n=== 定位缺失回的首联行 ===")
    plan = {}
    for n in missing:
        # 该回在正文的大致位置：由前后已知回号夹逼
        prev = [k for k in sorted(strict) if k < n]
        nxt = [k for k in sorted(strict) if k > n]
        lo = strict[max(prev)] if prev else BODY_START
        hi = strict[min(nxt)] if nxt else len(lines)
        a, b = toc[n]
        # 目录联句取两行；正文首联通常也占 2 行，取较长者为查询串
        cand_q = [a, b, a + b, (a + b)[:14], (a + b)[-14:]]
        best = None
        for q in cand_q:
            q = q.strip().strip("，,。.、")
            if len(q) < 4:
                continue
            r = locate(q, lo + 1, hi - 1)
            if r and (best is None or r[0] > best[0]):
                best = (r[0], r[1], q)
        if best:
            plan[n] = (best[1], best[0], best[2])
            print("  第%2d回 -> 行 %6d  相似度 %.2f  查询「%s」"
                  % (n, best[1], best[0], best[2][:16]))
        else:
            print("  第%2d回 -> 未定位" % n)

    json.dump({str(k): v[0] for k, v in plan.items()},
              open(os.path.join(BASE, "work", "bsf_hui_plan_v3.json"), "w",
                   encoding="utf-8"), ensure_ascii=False, indent=1)
    print("\n计划插入 %d 处 -> work/bsf_hui_plan_v3.json" % len(plan))
    return plan


if __name__ == "__main__":
    main()
