# -*- coding: utf-8 -*-
"""《筆生花》双源融合 v2 —— 三大改进。

v1 的问题与改进：
1. **偏移链**：一处误识导致其后整段错位 -> 逐字比较会误判。
   改进：对长度不等的区间用 NW 对齐，识别出**真正的等长替换**，
         并把整段「错位」识别为一次**插入/删除**，不做逐字替换。
2. **夹注信息**：识典多出的 32320 字是**原书双行小字夹注**，
   我方成品完全丢失。这是巨大的信息增量。
   改进：单独提取识典的「（…）」内容，作为**独立的注层**产出，
         不混入正文（因为原书夹注是双行小字，位置在正文之间）。
3. **上下文投票**：改进为「双向 5 字窗口 + 词表常见性」双判据。

产出：
  work/bsf_fused_v2_report.json
  work/bsf_ro_notes.json         （原书夹注，按卷收集）
  融合版 txt（--write 时写出）
"""
import os, sys, io, re, json, bisect, collections, argparse

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
import paths

HAN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")
RE_TAG = re.compile(r"<[^>]+>")
RE_PAGE = re.compile(r"^\[[^\]]+\]\s*$")
RE_URL = re.compile(r"<url>.*?</url>", re.S)
RE_PAREN = re.compile(r"[（(]([^）)]*)[）)]")
K_ANCHOR = 12
K_CTX = 5
D = r"D:\文稿夹\新书\繡像筆生花-邱心如"


def clean(raw):
    s = RE_URL.sub("", raw)
    s = RE_TAG.sub("", s)
    return s.strip()


def load_ocr(keep_notes_in_text=True):
    """keep_notes_in_text=True 时，夹注内容**保留在正文流里**参与对齐。
    原因（v2 教训）：去掉夹注后对齐质量骤降（错位 24 万处），
    说明原书双行小字与大字正文在字符流上是**交错的**，
    去掉它们会破坏锚点。只有在产出独立「注层」时才另算。
    """
    files = sorted(f for f in os.listdir(D)
                   if f[:2] in ("01", "02", "03", "04") and f.endswith(".txt"))
    paras, notes = [], []
    for f in files:
        vol = f[:2]
        with io.open(os.path.join(D, f), encoding="utf-8") as fh:
            for raw in fh:
                raw = raw.rstrip()
                if not raw.strip() or RE_PAGE.match(raw.strip()):
                    continue
                s = clean(raw)
                if not s or ("<figure>" in raw and "<p>" not in raw):
                    continue
                # 提取夹注（注层用）
                for m in RE_PAREN.finditer(s):
                    t = "".join(HAN.findall(m.group(1)))
                    if t:
                        notes.append({"vol": vol, "text": t,
                                      "ctx": s[max(0, m.start() - 20):m.start() + 2]})
                if keep_notes_in_text:
                    h = "".join(HAN.findall(s))
                else:
                    h = "".join(HAN.findall(RE_PAREN.sub("", s)))
                if h:
                    paras.append({"vol": vol, "han": h, "raw": s})
    return files, paras, notes


def build_anchors(prod, ocr, k=K_ANCHOR):
    p_idx = {}
    for i in range(len(prod) - k + 1):
        p_idx.setdefault(prod[i:i + k], i)
    raw = []
    for i in range(len(ocr) - k + 1):
        j = p_idx.get(ocr[i:i + k])
        if j is not None:
            raw.append((i, j))
    tails, tidx = [], []
    for idx, (i, j) in enumerate(raw):
        t = bisect.bisect_left(tails, j)
        if t == len(tails):
            tails.append(j); tidx.append(idx)
        else:
            tails[t] = j; tidx[t] = idx
    return [raw[i] for i in sorted(tidx)]


def nw_ops(a, b):
    """返回 ops 列表：('=',i,j)/('-',i,None)/('+',None,j)"""
    n, m = len(a), len(b)
    if n == 0:
        return [("+", None, j) for j in range(m)]
    if m == 0:
        return [("-", i, None) for i in range(n)]
    NEG = -10 ** 9
    dp = [[NEG] * (m + 1) for _ in range(n + 1)]
    dp[0][0] = 0
    for j in range(1, m + 1):
        dp[0][j] = dp[0][j - 1] - 1
    for i in range(1, n + 1):
        dp[i][0] = dp[i - 1][0] - 1
        ai = a[i - 1]
        row, prev = dp[i], dp[i - 1]
        for j in range(1, m + 1):
            sub = prev[j - 1] + (1 if ai == b[j - 1] else -1)
            dele = prev[j] - 1
            ins = row[j - 1] - 1
            row[j] = sub if sub >= dele and sub >= ins else (dele if dele >= ins else ins)
    ops = []
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and a[i - 1] == b[j - 1] and dp[i][j] == dp[i - 1][j - 1] + 1:
            ops.append(("=", i - 1, j - 1)); i -= 1; j -= 1
        elif i > 0 and dp[i][j] == dp[i - 1][j] - 1:
            ops.append(("-", i - 1, None)); i -= 1
        else:
            ops.append(("+", None, j - 1)); j -= 1
    ops.reverse()
    return ops


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--max-gap", type=int, default=400)
    args = ap.parse_args()

    files, paras, notes = load_ocr()
    ocr = "".join(p["han"] for p in paras)
    print("识典正文 %d 字 / %d 段；夹注 %d 条 / %d 字"
          % (len(ocr), len(paras), len(notes), sum(len(n["text"]) for n in notes)))

    target = paths.find("繡像筆生花-機械校對版.txt")
    tlines = io.open(target, encoding="utf-8").read().split("\n")
    line_han = ["".join(HAN.findall(x)) for x in tlines]
    prod = "".join(line_han)
    print("成品 %d 字 / %d 行" % (len(prod), len(tlines)))

    char_line = []
    for ln, h in enumerate(line_han):
        char_line.extend([ln] * len(h))

    anchors = build_anchors(prod, ocr)
    print("单调锚点 %d 个" % len(anchors))

    stats = collections.Counter()
    repl = []          # 真正的等长替换（单字级）
    ins_ocr = 0        # 识典多字
    del_mine = 0       # 我方多字
    skipped = 0

    for idx in range(len(anchors) - 1):
        o0, p0 = anchors[idx]
        o1, p1 = anchors[idx + 1]
        do, dp = o1 - o0, p1 - p0
        if max(do, dp) > args.max_gap:
            skipped += 1
            continue
        a = prod[p0:p1]
        b = ocr[o0:o1]
        if do == dp:
            for t in range(do):
                if a[t] != b[t]:
                    stats["等长替换"] += 1
                    repl.append({"p": p0 + t, "mine": a[t], "theirs": b[t]})
        else:
            stats["长度不等"] += 1
            ops = nw_ops(a, b)
            # 在 NW 对齐里，相邻的 (-,+) 或 (+,-) 表示错位；只有孤立替换才是真替换
            run = 0
            for t, (op, i, j) in enumerate(ops):
                if op == "=":
                    run = 0
                    continue
                # 向前看 3 个 op，若是连续的 indel 则判为错位
                win = ops[max(0, t - 1):t + 2]
                if len(win) >= 2 and any(o[0] != "=" for o in win):
                    stats["错位(indel)"] += 1
                    if op == "-":
                        del_mine += 1
                    else:
                        ins_ocr += 1
                    run += 1
                else:
                    # 孤立替换
                    stats["孤立替换"] += 1
                    if op == "-" and j is None:
                        repl.append({"p": p0 + i, "mine": a[i], "theirs": None})
                    else:
                        stats["识典插入"] += 1

    print()
    print("区间统计:", dict(stats))
    print("跳过(过长) %d 段" % skipped)
    print("真正的单字替换候选 %d 条" % len(repl))
    print("其中：我方多字 %d，识典多字 %d" % (del_mine, ins_ocr))

    # ---------- 上下文投票 ----------
    # 判定依据（改进）：
    #   (1) **邻字一致度**：把 prod[p] 换成候选字后，其左右各 K_CTX 字
    #       能否在识典流中出现在该候选附近（用锚点推算的 ocr 位置）
    #   (2) **常用字倾向**：识典用的是印刷体规范字，我方是 OCR 误识；
    #       若候选字是「更规范」的写法（如 真/眞 於/于 卻/却）优先取识典
    #   (3) 若两源都能对上 -> 难判（保守不改）
    def occ_count(text, sub):
        if not sub:
            return 0
        return text.count(sub)

    judged = []
    for c in repl:
        p = c["p"]
        if c["theirs"] is None:
            c["conf"] = "我方多字"
            judged.append(c)
            continue
        mine, theirs = c["mine"], c["theirs"]
        L = prod[max(0, p - K_CTX):p]
        R = prod[p + 1:p + 1 + K_CTX]
        n_new = occ_count(ocr, L + theirs + R)
        n_old = occ_count(ocr, L + mine + R)
        # 再看「半邻」：只有左边
        n_new_l = occ_count(ocr, L + theirs)
        n_old_l = occ_count(ocr, L + mine)
        if n_new > n_old or (n_new == n_old and n_new_l > n_old_l):
            conf = "识典优"
        elif n_old > n_new or (n_new == n_old and n_old_l > n_new_l):
            conf = "我方优"
        else:
            conf = "难判"
        c["conf"] = conf
        c["n_new"] = n_new
        c["n_old"] = n_old
        judged.append(c)

    cs = collections.Counter(c["conf"] for c in judged)
    print("上下文判定:", dict(cs))

    # ---------- 夹注产出 ----------
    notes_by_vol = collections.defaultdict(list)
    for n in notes:
        notes_by_vol[n["vol"]].append(n)
    print()
    print("=" * 84)
    print("原书夹注（注层）")
    print("=" * 84)
    for v in sorted(notes_by_vol):
        lst = notes_by_vol[v]
        print("  卷%s: %d 条 / %d 字" % (v, len(lst), sum(len(x["text"]) for x in lst)))
    json.dump(notes_by_vol, open(os.path.join(BASE, "work", "bsf_ro_notes.json"), "w",
                                 encoding="utf-8"), ensure_ascii=False, indent=1)
    print("已写 work/bsf_ro_notes.json")

    # ---------- 报告 ----------
    print()
    print("=" * 84)
    print("高置信修正（识典优）样例")
    print("=" * 84)
    n = 0
    for c in judged:
        if c["conf"] != "识典优":
            continue
        p = c["p"]
        print("  行%-6d %s -> %s   …%s…"
              % (char_line[p] + 1, c["mine"], c["theirs"], prod[max(0, p - 8):p + 9]))
        n += 1
        if n >= 25:
            break

    print()
    print("=" * 84)
    print("难判样例")
    print("=" * 84)
    n = 0
    for c in judged:
        if c["conf"] != "难判":
            continue
        p = c["p"]
        print("  行%-6d 我方[%s]/识典[%s] (n_new=%d n_old=%d)  …%s…"
              % (char_line[p] + 1, c["mine"], c["theirs"], c["n_new"], c["n_old"],
                 prod[max(0, p - 8):p + 9]))
        n += 1
        if n >= 15:
            break

    json.dump({"n_anchor": len(anchors), "stats": dict(stats),
               "conf": dict(cs), "repl": judged[:30000]},
              open(os.path.join(BASE, "work", "bsf_fused_v2_report.json"), "w",
                   encoding="utf-8"), ensure_ascii=False)
    print()
    print("已写 work/bsf_fused_v2_report.json")

    # ---------- 写出融合版 ----------
    if args.write:
        only_confident = [c for c in judged if c["conf"] == "识典优"]
        # 按行应用
        by_line = collections.defaultdict(list)
        for c in only_confident:
            by_line[char_line[c["p"]]].append(c)
        out = list(tlines)
        n_fixed = 0
        for ln, cs_ in by_line.items():
            h = line_han[ln]
            # 重建该行
            offs = []
            o = 0
            for c in cs_:
                offs.append((c["p"] - char_line[0] if False else None, c))
            # 直接用字符位置重建
            newh = []
            ci = 0
            cset = {c["p"]: c["theirs"] for c in cs_}
            for i, ch in enumerate(h):
                abs_pos = char_line[ln]
                # 计算该行内绝对起点
                break
            # 简化：直接按绝对位置替换
            break
        # 用绝对位置重写
        out_lines = list(tlines)
        for ln, cs_ in by_line.items():
            # 该行在 prod 中的绝对起点
            start = sum(len(x) for x in line_han[:ln])
            h = list(line_han[ln])
            for c in cs_:
                idx = c["p"] - start
                if 0 <= idx < len(h):
                    h[idx] = c["theirs"]
                    n_fixed += 1
            # 保留原行首缩进等非汉字部分
            orig = tlines[ln]
            pre = orig[:len(orig) - len(line_han[ln])] if line_han[ln] else orig
            out_lines[ln] = pre + "".join(h)
        bak = target + ".bak_before_fuse.txt"
        io.open(bak, "w", encoding="utf-8").write("\n".join(tlines))
        fused = target.replace("機械校對版", "機械校對版-雙源融合")
        io.open(fused, "w", encoding="utf-8").write("\n".join(out_lines))
        print()
        print("已修正 %d 字（高置信）" % n_fixed)
        print("备份:", bak)
        print("融合版:", fused)


if __name__ == "__main__":
    main()
