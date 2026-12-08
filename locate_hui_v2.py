# -*- coding: utf-8 -*-
"""回目标题行定位 v2 —— 以**联句（首联）为锚** + 序列单调约束。

为什么不用「回号数字」做锚
------------------------
底稿里回号被 OCR 读坏得很厉害：
    '第十二回' -> '第十一1' + '回諧風感驚失仙躍'（拆两单元且数字错）
    '第二十一回' -> '第二吉一回'（廿->吉）
    '第二十四回' -> '第二於四回'
    '第二十六回' -> '第二十大回'
    '第三十二回' -> '三十1回'
    '第二十五回' -> '第二於五回'
数字不可靠，**联句才是真锚**：联句表 32 条，每回 14 字（首联 2 句 + 次联 2 句），
由人工从目录与正文交叉核定。

定位算法
--------
1. 底稿 body 单元展平成汉字流（简体）
2. 对每回，用 difflib.SequenceMatcher 在**滑动窗口**上匹配联句首 7 字：
   窗口 = 1 个单元、2 个单元拼接（联句常被 OCR 拆成两行）
3. 施加**全局单调约束**（回 v 严格晚于回 v-1）排除目录区与正文提及
4. 回目标题行 = 首联上句单元的前 1 个单元；
   若该单元不像回号（含 '回'/'第' 或短数字噪声），则往前再取 1 个并合并

输出 work/hui_anchor_v2.json
"""
import os, sys, json, re, difflib, collections

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
from zhconv import to_simplified

HAN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")
CN_NUM = "零一二三四五六七八九十百零两"


def ratio(a, b):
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

    units = []
    for pg in base["pages"]:
        if pg.get("kind") != "body":
            continue
        for i, u in enumerate(pg["u"]):
            units.append({"p": int(pg["p"]), "i": i, "raw": str(u),
                          "h": to_simplified("".join(HAN.findall(u)))})
    n = len(units)
    print("底稿 body 单元 %d 个" % n)

    # 1) 每回的候选（首联匹配）
    cands = {}
    TH = 0.42
    for v in range(1, 33):
        cp = coup.get(v)
        if not cp:
            continue
        head = cp[:7]
        cs = []
        for k in range(n):
            h = units[k]["h"]
            if len(h) < 5:
                continue
            best = ratio(h[:7], head)
            if k + 1 < n:
                h2 = h + units[k + 1]["h"]
                best = max(best, ratio(h2[:7], head))
                best = max(best, ratio(h2[:14], cp[:14]) * 0.90)
            if best >= TH:
                cs.append((best, k))
        cs.sort(reverse=True)
        cands[v] = cs[:60]
        print("  回%-3d 候选 %-4d 最强 sim=%.2f @页%d ui%d %r"
              % (v, len(cands[v]), cs[0][0] if cs else 0,
                 units[cs[0][1]]["p"] if cs else 0,
                 units[cs[0][1]]["i"] if cs else 0,
                 units[cs[0][1]]["raw"][:20] if cs else ""))

    # 2) 全局单调 DP
    V = sorted(cands)
    NEG = -1e18
    F = [[NEG] * len(cands[v]) for v in V]
    BP = [[None] * len(cands[v]) for v in V]
    for j, (sc, k) in enumerate(cands[V[0]]):
        F[0][j] = sc
    for i in range(1, len(V)):
        for j, (sc, k) in enumerate(cands[V[i]]):
            best, bj = NEG, None
            for jj, (psc, pk) in enumerate(cands[V[i - 1]]):
                if pk < k and F[i - 1][jj] > NEG:
                    val = F[i - 1][jj] + sc
                    if val > best:
                        best, bj = val, jj
            F[i][j], BP[i][j] = best, bj
    tend, tj = NEG, None
    for j in range(len(cands[V[-1]])):
        if F[-1][j] > tend:
            tend, tj = F[-1][j], j
    picks = [None] * len(V)
    if tj is not None:
        j = tj
        for i in range(len(V) - 1, -1, -1):
            picks[i] = j
            j = BP[i][j]
    print()
    print("DP 总分 %.3f" % tend)

    # 3) 回目标题行
    RE_HUIISH = re.compile(r"[第回0-9%s]" % CN_NUM)
    out = {}
    print()
    print("=" * 108)
    for i, v in enumerate(V):
        j = picks[i]
        if j is None:
            print("回%-3d  DP 无解" % v)
            continue
        sc, k = cands[v][j]
        u = units[k]
        # 标题行：首联前 1 个单元
        hk = k - 1
        note = ""
        if hk < 0:
            hk = k
        hu = units[hk]
        if "回" not in hu["raw"] and "第" not in hu["raw"]:
            # 不像回号：可能是 OCR 把「第X回」拆散了
            # 检查前一个单元是否是数字残骸
            if hk - 1 >= 0 and re.search(r"[0-9%s]{1,5}$" % CN_NUM,
                                         units[hk - 1]["raw"]):
                note = "拆散(前单元=%r)" % units[hk - 1]["raw"][:14]
            else:
                note = "无回号痕迹"
        authp = seq.get(v)
        agree = "" if authp == u["p"] else "  **页与权威(%s)不符**" % authp
        print("回%-3d 首联 页%-6d ui%-4d sim=%.2f | 标题候选 页%-6d ui%-4d %-22r %s%s"
              % (v, u["p"], u["i"], sc, hu["p"], hu["i"],
                 hu["raw"][:20], note, agree))
        out[v] = {"cpl_p": u["p"], "cpl_i": u["i"], "sim": round(sc, 3),
                  "cpl_raw": u["raw"],
                  "t_p": hu["p"], "t_i": hu["i"], "t_raw": hu["raw"],
                  "auth_p": authp, "note": note}
    json.dump(out, open(os.path.join(BASE, "work", "hui_anchor_v2.json"), "w",
                         encoding="utf-8"), ensure_ascii=False, indent=1)
    print()
    print("已写 work/hui_anchor_v2.json")


if __name__ == "__main__":
    main()
