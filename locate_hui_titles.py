# -*- coding: utf-8 -*-
"""回号标题行定位：全局单调匹配首联文本。

问题
----
底稿 book_base.json 里 277 处回号残骸，形态破碎：
    '第五回'（规范）/ '第二吉一回'（数字错）/ '第十一1'（数字错且粘连）
    '一百元十五' / '三十1回' / '笨十川回' / '號像年生花海三第十五回'（版心混排）
所以严格正则 `^第X回$` 只能命中 18 个 -> 成品回号从 32 掉到 18。

思路
----
**首联是每回唯一的文本锚点**（联句表 32 条，每回 14 字 = 首联 7 + 次联 7）。
回号标题行 = 首联单元的前 0~2 个单元。
因此：
  1. 用 difflib 序列相似度（不是 jaccard 集合相似度 —— OCR 错字是**替换**
     而非增删，集合相似度对错字过于敏感）在底稿 body 全部单元中找首联；
  2. 施加**全局单调约束**：回 v 的位置必须严格晚于回 v-1，
     借此排除目录区与正文提及的干扰；
  3. 回号行取首联前 1 个单元，若该单元不含「回」字则取前 2 个。

输出 work/hui_title_anchor.json，供 norm_hui_base.py 规范化使用。
"""
import os, sys, json, re, difflib, collections

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
from zhconv import to_simplified

HAN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")
CN = "零一二三四五六七八九十百零兩两"


def sim(a, b):
    if not a or not b:
        return 0.0
    return difflib.SequenceMatcher(None, a, b).ratio()


def main():
    base = json.load(open(os.path.join(BASE, "work", "book_base.json"),
                          encoding="utf-8"))
    coup = {int(k): to_simplified(v) for k, v in
            json.load(open(os.path.join(BASE, "work", "bsf_couplets_merged.json"),
                           encoding="utf-8")).items()}
    seq = {int(x["hui"]): int(x["page"]) for x in
           json.load(open(os.path.join(BASE, "work", "hui_final_seq.json"),
                          encoding="utf-8"))}

    # 展平底稿 body 单元（只保留汉字，简体）
    units = []
    for pg in base["pages"]:
        if pg.get("kind") != "body":
            continue
        for i, u in enumerate(pg["u"]):
            h = to_simplified("".join(HAN.findall(u)))
            units.append({"p": int(pg["p"]), "i": i, "raw": str(u), "h": h})
    print("底稿 body 单元 %d 个" % len(units))

    # 每回的候选：与首联(前7字)的高相似单元
    cands = {}
    for v in range(1, 33):
        cp = coup.get(v)
        if not cp:
            continue
        head = cp[:7]
        cs = []
        for k, u in enumerate(units):
            h = u["h"]
            if len(h) < 5:
                continue
            # 单元本身，或与下一单元拼接（首联可能被拆成两行）
            best = sim(h[:7], head)
            if k + 1 < len(units):
                h2 = h + units[k + 1]["h"]
                best = max(best, sim(h2[:14], cp[:14]) * 0.92)
            if best >= 0.42:
                cs.append((best, k))
        cs.sort(reverse=True)
        cands[v] = cs

    # 全局单调选择（DP：位置严格递增，最大化总相似度）
    V = sorted(cands)
    NEG = -1e18
    n = len(V)
    F = [[NEG] * len(cands[V[i]]) for i in range(n)]
    BP = [[None] * len(cands[V[i]]) for i in range(n)]
    for j, (sc, k) in enumerate(cands[V[0]]):
        F[0][j] = sc
    for i in range(1, n):
        for j, (sc, k) in enumerate(cands[V[i]]):
            best, bj = NEG, None
            for jj, (psc, pk) in enumerate(cands[V[i - 1]]):
                if pk < k and F[i - 1][jj] > NEG:
                    val = F[i - 1][jj] + sc
                    if val > best:
                        best, bj = val, jj
            F[i][j] = best
            BP[i][j] = bj
    # 终点
    tend, tj = NEG, None
    for j in range(len(cands[V[-1]])):
        if F[-1][j] > tend:
            tend, tj = F[-1][j], j
    picks = [None] * n
    if tj is not None:
        j = tj
        for i in range(n - 1, -1, -1):
            picks[i] = j
            j = BP[i][j]
    print("DP 最优总分 %.2f" % tend)

    print()
    print("=" * 104)
    print("每回标题行定位结果")
    print("=" * 104)
    out = {}
    for i, v in enumerate(V):
        j = picks[i]
        if j is None:
            print("回%-3d  无候选" % v)
            continue
        sc, k = cands[v][j]
        u = units[k]
        # 回号行候选：前 1 个、含「回」；否则前 2 个
        hui_idx = None
        for d in (1, 2, 3):
            if k - d < 0:
                break
            pu = units[k - d]
            if "回" in pu["raw"]:
                hui_idx = k - d
                break
        if hui_idx is None:
            hui_idx = k - 1
        hu = units[hui_idx]
        flag = "" if (hui_idx == k - 1 and "回" in hu["raw"]) else "  <- 需回填"
        print("回%-3d 首联 页%-6d ui%-4d sim=%.2f  |  回号行 页%-6d ui%-4d %r%s"
              % (v, u["p"], u["i"], sc, hu["p"], hu["i"], hu["raw"][:20], flag))
        out[v] = {"cpl_page": u["p"], "cpl_ui": u["i"], "sim": round(sc, 3),
                  "hui_page": hu["p"], "hui_ui": hu["i"],
                  "hui_raw": hu["raw"], "cpl_raw": u["raw"]}
    json.dump(out, open(os.path.join(BASE, "work", "hui_title_anchor.json"),
                         "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print()
    print("已写 work/hui_title_anchor.json")


if __name__ == "__main__":
    main()
