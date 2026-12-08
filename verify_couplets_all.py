# -*- coding: utf-8 -*-
"""全书系统性验证：《全文整理》分隔线区首联 -> 正文栏检索。

对每一回：
  1. 取《全文整理》分隔线区该回的回目行（回号 + 首联 + 次联）；
  2. 在正文栏索引（排除目录页 p10/p11）检索首联；
  3. 看最佳命中栏是否以「第X回」开头 —— 这是判定「该栏就是回目栏」的决定性证据。

输出三态：
  OK      命中栏以「第X回」开头，且回号与回序一致
  MISMATCH 命中栏以「第X回」开头，但回号与回序不符（需要人工复核）
  NOHIT   正文找不到该首联（目录与正文不同源）
"""
import os, re, sys, json, difflib

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
from search_couplet import index

TXT = r"D:\文稿夹\新书\繡像筆生花-邱心如\繡像筆生花-全文整理.txt"
IDX = index()

CN = "零一二三四五六七八九"


def int_to_cn(s):
    s = s.replace("第", "").replace("回", "")
    if s.isdigit():
        return int(s)
    if "十" in s:
        a, _, b = s.partition("十")
        t = (CN.index(a) + 1 if a else 1) * 10
        if b:
            t += CN.index(b)
        return t
    return CN.index(s)


CONF_SUBST = {
    "士": "十", "土": "十", "吉": "十", "於": "十", "叶": "十", "葉": "十",
    "禁": "十", "新": "十", "無": "十", "鐵": "十", "計": "十", "千": "十",
    "尺": "八", "式": "八", "代": "八", "北": "八",
    "心": "七", "其": "七", "玉": "五",
    "允": "九", "丸": "九", "凡": "九",
    "川": "三", "州": "三", "琳": "三", "然": "四",
}

# 混淆字 -> 可能的数码（用于生成候选回号）
CONF_DIGITS = {
    "士": {10}, "土": {10}, "吉": {10}, "於": {10}, "叶": {10}, "葉": {10},
    "禁": {10}, "新": {10}, "無": {10}, "鐵": {10}, "計": {10}, "千": {10},
    "尺": {8}, "式": {8}, "代": {8}, "北": {8},
    "心": {7}, "其": {7}, "玉": {5},
    "允": {9}, "丸": {9}, "凡": {9},
    "川": {3}, "州": {3}, "琳": {3}, "然": {4},
    "大": {6, 8}, "元": {9, 2},
    "1": {2}, "2": {2}, "0": {0},
}


def _parse_digits(chars):
    """标准中文数字串 -> 整数。chars 只含 一..九/十/百/零。"""
    total = section = number = 0
    for ch in chars:
        if ch in "零〇":
            continue
        if ch == "十":
            section += (number or 1) * 10
            number = 0
        elif ch == "百":
            section += (number or 1) * 100
            number = 0
        else:
            number = CN.index(ch)
    return total + section + number


def strict_cn_to_int(s):
    """严格中文数字 -> 整数（用于人工精校的《全文整理》，不容 OCR 混淆）。

    '二十' = 20：a 是「十」前面的位权数字，正确公式是 CN.index(a)*10。
    """
    s = s.replace("第", "").replace("回", "")
    if s.isdigit():
        return int(s)
    if "十" in s:
        a, _, b = s.partition("十")
        t = (CN.index(a) if a else 1) * 10
        if b:
            t += CN.index(b)
        return t
    if s in CN:
        return CN.index(s)
    raise ValueError("无法解析数字: %r" % s)


def cn_candidates(s):
    """回号数字串 -> 所有可能整数集合（容忍 OCR 破碎）。

    例：
      "十一"   -> {11}
      "十一1"  -> {11, 12}
      "二十大" -> {26, 28, 20}
      "三十二一" -> {32, 321, 322}
    """
    s = s.replace("第", "").replace("回", "")
    if not s:
        return set()
    if s.isdigit():
        try:
            return {int(s)}
        except Exception:
            return set()
    # 逐位生成候选（数码位可取一个候选，也可跳过）
    opts = []
    for ch in s:
        if ch in "十百":
            opts.append(("mark", ch))
        elif ch in CN and ch not in "零〇":
            opts.append(("dig", {CN.index(ch)}))
        elif ch in CONF_DIGITS:
            opts.append(("dig", set(CONF_DIGITS[ch])))
        elif ch in "零〇":
            opts.append(("skip", None))
        else:
            opts.append(("skip", None))
    out = set()

    def rec(i, chars):
        if i == len(opts):
            try:
                out.add(_parse_digits(chars))
            except ValueError:
                pass
            return
        kind, val = opts[i]
        if kind == "mark":
            rec(i + 1, chars + [val])
        elif kind == "dig":
            for d in sorted(val):
                rec(i + 1, chars + [CN[d]])
            rec(i + 1, chars)          # 跳过该位（OCR 多字）
        else:
            rec(i + 1, chars)          # 跳过未知位
    rec(0, [])
    out = {v for v in out if 0 < v < 100}
    return out


def cn_to_int(s):
    """中文数字 -> 整数（容 OCR 混淆，单值返回；无法解析抛异常）。"""
    c = cn_candidates(s)
    if len(c) == 1:
        return next(iter(c))
    # 优先取「看起来最像正整数且不带多余位」的一个
    if c:
        return sorted(c, key=lambda v: (v > 40, len(str(v))))[0]
    raise ValueError("无法解析数字: %r" % s)


def norm(s):
    """去掉全角空格等排版空白，只留汉字与标点。"""
    return re.sub(r"[\s\u3000]+", "", s)


def parse_full():
    """解析《全文整理》-> {回号: {'head': 回号行, 'c1': 首联, 'c2': 次联}}"""
    lines = [l.strip() for l in open(TXT, encoding="utf-8").read().split("\n")]
    out = {}
    for i, l in enumerate(lines):
        if not l.startswith("—"):
            continue
        # 分隔线后紧跟回号行（跳过正文分隔线）
        for j in range(i + 1, min(i + 4, len(lines))):
            t = lines[j]
            if not t:
                continue
            if not t.startswith("第"):
                break
            m = re.match(r"^第([0-9一二三四五六七八九十百零两]+)回", t)
            if not m:
                break
            try:
                v = strict_cn_to_int(m.group(1))
            except Exception:
                break
            rest = t[m.end():].strip()
            # 目录区（回号后带联句）也要
            out.setdefault(v, {"head": t, "c1": "", "c2": "", "line": j})
            if rest:
                out[v]["c1"] = rest
            break
    return out


def sim(a, b):
    return difflib.SequenceMatcher(None, a, b).ratio()


def find_couplet(target, topn=4):
    rows = IDX["all"]
    tgt = norm(target)
    n = len(tgt)
    scored = []
    for p, t, x0, x1 in rows:
        if p in (10, 11):
            continue
        tt = norm(t)
        best = 0.0
        for seg in (tt[:n], tt[-n:] if len(tt) > n else tt):
            best = max(best, sim(tgt, seg))
        if tgt and tgt in tt:
            best = max(best, 0.95)
        if best >= 0.5:
            scored.append((best, p, t, x0))
    scored.sort(key=lambda r: -r[0])
    return scored[:topn]


RE_START_HUI = re.compile(r"^第([0-9一二三四五六七八九十百零两]{1,4})回")


def main():
    info = parse_full()
    print("《全文整理》解析到 %d 回" % len(info))
    print()
    ok = mism = nohit = 0
    results = {}
    for v in range(1, 33):
        d = info.get(v)
        if not d:
            print("回%-3d  <<《全文整理》无此回条目>>" % v)
            nohit += 1
            continue
        c1 = d["c1"]
        if not c1:
            print("回%-3d  首联为空（目录与正文不同源，需 OCR 侧证据）  head=%r"
                  % (v, d["head"][:30]))
            nohit += 1
            continue
        hits = find_couplet(c1)
        if not hits:
            print("回%-3d  正文检索无命中  首联=%r" % (v, c1[:20]))
            nohit += 1
            continue
        s, p, t, x0 = hits[0]
        m = RE_START_HUI.match(t)
        state = "NOHIT"
        got = None
        if m:
            cands = cn_candidates(m.group(1))
            got = sorted(cands) if cands else None
            if v in cands:
                state = "OK"
                ok += 1
            else:
                state = "MISMATCH"
                mism += 1
        results[v] = {"page": p, "col_text": t, "sim": s, "cands": got,
                      "state": state, "c1": c1}
        print("回%-3d %-9s p%-5d sim=%.3f 栏回号候选=%-12s 首联=%r"
              % (v, state, p, s, ",".join(map(str, got)) if got else "-", c1[:18]))
        if state == "MISMATCH":
            for s2, p2, t2, _ in hits[1:3]:
                print("        备选 sim=%.3f p%-5d %r" % (s2, p2, t2[:40]))
    print()
    print("汇总: OK=%d  MISMATCH=%d  NOHIT=%d" % (ok, mism, nohit))
    with open(os.path.join(BASE, "work", "verify_couplet_scan.json"), "w",
              encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=1)
    print("-> work/verify_couplet_scan.json")


if __name__ == "__main__":
    main()
