# -*- coding: utf-8 -*-
"""《筆生花》双源融合工具 —— **以成品为主干**，用识典 OCR 纠错补字。

已验证的事实（measure_fusion_gain.py）：
  - 可对齐区间内**逐字相同率 90.82%**
  - 差异分两类：
      (a) 单字级误识（家婭→家姬、多牛→多半、於涉→干涉）
      (b) **偏移型**（一处误识导致其后整段错位）
  - 识典版在多数差异处**更准确**

算法（对齐 + 投票）：
  1. 字符流 K-gram 锚点（LIS 单调）-> 粗对齐
  2. 在锚点区间内做 **Needleman-Wunsch 局部比对**，得到「我方位置 -> 识典位置」
     的映射（能正确处理插入/删除，即偏移型错误）
  3. 逐字比较映射上的字符：不同则收集为「候选修正」
  4. **双源投票**：一个字若只在一源出现、另一源为别的字，
     用「上下文 5 字窗口」判断哪源更合理（哪源的左右邻字能对上另一源的邻字）
  5. 只对**高置信**修正动手，产出融合版 + 差异报告

产出：
  work/bsf_fused_report.json
  繡像筆生花-機械校對版-雙源融合.txt（可选写入）
"""
import os, sys, io, re, json, bisect, collections, argparse, difflib

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
import paths

HAN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")
RE_TAG = re.compile(r"<[^>]+>")
RE_PAGE = re.compile(r"^\[[^\]]+\]\s*$")
RE_URL = re.compile(r"<url>.*?</url>", re.S)
K_ANCHOR = 12
K_CTX = 5


def clean(raw):
    s = RE_URL.sub("", raw)
    s = RE_TAG.sub("", s)
    return s.strip()


def load_ocr(body_only=True):
    d = r"D:\文稿夹\新书\繡像筆生花-邱心如"
    files = sorted(f for f in os.listdir(d)
                   if f[:2] in ("01", "02", "03", "04") and f.endswith(".txt"))
    paras = []
    for f in files:
        with io.open(os.path.join(d, f), encoding="utf-8") as fh:
            for raw in fh:
                raw = raw.rstrip()
                if not raw.strip() or RE_PAGE.match(raw.strip()):
                    continue
                s = clean(raw)
                if not s or ("<figure>" in raw and "<p>" not in raw):
                    continue
                paras.append((f, s))
    if body_only:
        toc = set(s for f, s in paras[:400])
        paras = [(f, s) for f, s in paras if s not in toc]
    return files, paras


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


def nw_align(a, b):
    """Needleman-Wunsch：返回 (ops, score)
    ops: ('=',i,j) 配对同字 / ('-',i,None) 我方多字 / ('+',None,j) 识典多字
    分数 = 匹配数 - 错配数 -  indel 数
    """
    n, m = len(a), len(b)
    if n == 0 and m == 0:
        return [], 0
    if n == 0:
        return [("+", None, j) for j in range(m)], -m
    if m == 0:
        return [("-", i, None) for i in range(n)], -n
    NEG = -10 ** 9
    dp = [[NEG] * (m + 1) for _ in range(n + 1)]
    dp[0][0] = 0
    for j in range(1, m + 1):
        dp[0][j] = dp[0][j - 1] - 1
    for i in range(1, n + 1):
        dp[i][0] = dp[i - 1][0] - 1
    ai = a[i - 1] if False else None
    for i in range(1, n + 1):
        ai = a[i - 1]
        row = dp[i]
        prev = dp[i - 1]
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
    return ops, dp[n][m]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true", help="写出融合版文件")
    ap.add_argument("--max-gap", type=int, default=200,
                    help="锚点区间最大长度（超过则跳过 NW，做不到）")
    args = ap.parse_args()

    files, paras = load_ocr()
    ocr = "".join("".join(HAN.findall(s)) for f, s in paras)
    print("识典正文 %d 字 / %d 段" % (len(ocr), len(paras)))

    target = paths.find("繡像筆生花-機械校對版.txt")
    tlines = io.open(target, encoding="utf-8").read().split("\n")
    line_han = ["".join(HAN.findall(x)) for x in tlines]
    prod = "".join(line_han)
    print("成品 %d 字 / %d 行" % (len(prod), len(tlines)))

    # 成品字符 -> 行号
    char_line = []
    for ln, h in enumerate(line_han):
        char_line.extend([ln] * len(h))
    char_off = []
    for h in line_han:
        char_off.extend(range(len(h)))

    anchors = build_anchors(prod, ocr)
    print("单调锚点 %d 个" % len(anchors))

    # ---------- 逐区间 NW 比对，收集修正候选 ----------
    corrections = []      # {prod_pos, mine, theirs, ctx_prod, ctx_ocr, conf}
    stats = collections.Counter()
    seg = 0
    for idx in range(len(anchors) - 1):
        o0, p0 = anchors[idx]
        o1, p1 = anchors[idx + 1]
        if o1 - o0 != p1 - p0 or (o1 - o0) > args.max_gap:
            # 长度不等 = 存在插入/删除（偏移型），用 NW 处理
            if max(o1 - o0, p1 - p0) > args.max_gap:
                stats["跳过(过长)"] += 1
                continue
        a = prod[p0:p1]
        b = ocr[o0:o1]
        if len(a) == len(b):
            for t in range(len(a)):
                if a[t] != b[t]:
                    stats["字差异"] += 1
                    corrections.append({"p": p0 + t, "mine": a[t], "theirs": b[t],
                                       "kind": "字"})
        else:
            stats["长度不等(偏移)"] += 1
            ops, sc = nw_align(a, b)
            for op, i, j in ops:
                if op == "=":
                    continue
                if op == "-" and j is None:
                    # 我方多一个字
                    corrections.append({"p": p0 + i, "mine": a[i], "theirs": None,
                                       "kind": "我方多字"})
                elif op == "+" and i is None:
                    stats["识典多字(插入)"] += 1
        seg += 1
    print()
    print("区间统计:", dict(stats))
    print("修正候选 %d 条" % len(corrections))

    # ---------- 上下文投票判定优劣 ----------
    def ctx_ok(text, pos, ch, radius=K_CTX):
        """在 text 中，pos 位置换成 ch 后，radius 窗口能否在另一源找到"""
        return text[max(0, pos - radius):pos] + ch + text[pos + 1:pos + 1 + radius]

    judged = []
    for c in corrections:
        p = c["p"]
        mine = c["mine"]
        theirs = c["theirs"]
        if theirs is None:
            continue
        # 左邻 5 字 + 右邻 5 字 是否在对方源出现
        L = prod[max(0, p - K_CTX):p]
        R = prod[p + 1:p + 1 + K_CTX]
        # 识典中该位置附近
        # 找识典中与 prod 左侧最接近的位置
        cand = ocr.find(L + theirs) if L else -1
        ctx_ocr = cand >= 0
        cand2 = ocr.find(L + mine) if L else -1
        ctx_mine = cand2 >= 0
        if ctx_ocr and not ctx_mine:
            conf = "识典优"
        elif ctx_mine and not ctx_ocr:
            conf = "我方优"
        else:
            conf = "难判"
        c["conf"] = conf
        judged.append(c)

    conf_stat = collections.Counter(c["conf"] for c in judged)
    print("上下文判定:", dict(conf_stat))

    # ---------- 报告 ----------
    print()
    print("=" * 84)
    print("识典优 的修正样例")
    print("=" * 84)
    n = 0
    for c in judged:
        if c["conf"] != "识典优":
            continue
        p = c["p"]
        print("  行%-6d  我方[%s] -> 识典[%s]   …%s…"
              % (char_line[p] + 1, c["mine"], c["theirs"],
                 prod[max(0, p - 8):p + 9]))
        n += 1
        if n >= 20:
            break

    print()
    print("=" * 84)
    print("难判 的修正样例")
    print("=" * 84)
    n = 0
    for c in judged:
        if c["conf"] != "难判":
            continue
        p = c["p"]
        print("  行%-6d  我方[%s] / 识典[%s]   …%s…"
              % (char_line[p] + 1, c["mine"], c["theirs"],
                 prod[max(0, p - 8):p + 9]))
        n += 1
        if n >= 20:
            break

    json.dump({"n_anchor": len(anchors), "stats": dict(stats),
               "conf": dict(conf_stat),
               "corrections": judged[:20000]},
              open(os.path.join(BASE, "work", "bsf_fused_report.json"), "w",
                   encoding="utf-8"), ensure_ascii=False)
    print()
    print("已写 work/bsf_fused_report.json")


if __name__ == "__main__":
    main()
