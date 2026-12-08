# -*- coding: utf-8 -*-
"""回号标题行：最终定位器 —— 权威页 + 联句匹配 + 候选评分。

三源证据
--------
1. **权威页码表** work/hui_final_seq.json：回 v -> 起始页（33 条，三源交叉验证）
2. **联句表** work/bsf_couplets_merged.json：回 v -> 14 字联句
3. **底稿**：回号残骸的真实位置 + 首联的真实文本

每回在权威页（或邻页）上枚举「回号状单元」，对每个候选打分：
    score = 联句表[:7] 与该候选**后随单元**的相似度
           + 严格形态加成（^第X回$）
           + 版心位置惩罚（页首 2 行 / 页尾 3 行）
取最高分者。

输出 work/hui_title_final.json（回 v -> 页/ui/原文/置信度）
"""
import os, sys, json, re, difflib, collections

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
from zhconv import to_simplified

HAN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")
CN = "零一二三四五六七八九十百零两"
RE_STRICT = re.compile(r"^第([" + CN + r"]{1,4})回$")
RE_ANY = re.compile(r"第([" + CN + r"]{1,4})回")
EXCLUDE = re.compile(
    r"回[續续]|看回|此回|下回|上回|前回|兩回|一回生|回身|回頭|回轉|回話|"
    r"回思|回顧|回想|回覆|回答|回禀|回報|回信|回禮|回帖|回書|回春|回門|"
    r"回朝|回光|回天|回煞|回神|回巢|回洞|回思量")


def ratio(a, b):
    if not a or not b:
        return 0.0
    return difflib.SequenceMatcher(None, a, b).ratio()


def hui_like(s):
    s = s.strip()
    if not s or len(s) > 12:
        return False
    if EXCLUDE.search(s):
        return False
    return ("回" in s and RE_ANY.search(s)) or bool(RE_STRICT.match(s))


def main():
    base = json.load(open(os.path.join(BASE, "work", "book_base.json"),
                          encoding="utf-8"))
    coup = {int(k): to_simplified(v) for k, v in
            json.load(open(os.path.join(BASE, "work", "bsf_couplets_merged.json"),
                           encoding="utf-8")).items()}
    seq = {int(x["hui"]): int(x["page"]) for x in
           json.load(open(os.path.join(BASE, "work", "hui_final_seq.json"),
                          encoding="utf-8"))}
    by_p = {int(p["p"]): p for p in base["pages"]}

    out = {}
    print("=" * 116)
    for v in range(1, 34):
        ref = coup.get(v)
        head_ref = ref[:7] if ref else ""
        P = seq.get(v)
        if P is None:
            print("回%-3d **无权威页**" % v)
            continue
        # 权威页 +/- 2 页
        cands = []
        for pp in range(P - 2, P + 3):
            pg = by_p.get(pp)
            if not pg or pg.get("kind") != "body":
                continue
            us = pg["u"]
            for i, u in enumerate(us):
                s = str(u).strip()
                if not hui_like(s):
                    continue
                # 后随单元（首联）
                foll = []
                for j in range(i + 1, min(i + 4, len(us))):
                    foll.append((j, to_simplified("".join(HAN.findall(us[j])))))
                best_sim = 0.0
                best_j = None
                for j, h in foll:
                    if len(h) < 5:
                        continue
                    sc = ratio(h[:7], head_ref)
                    if sc > best_sim:
                        best_sim, best_j = sc, j
                strict = 1.0 if RE_STRICT.match(s) else 0.0
                edge = 0.0
                if i < 3 or i >= len(us) - 4:
                    edge = -0.20          # 版心带
                dp = abs(pp - P)
                score = best_sim + strict + edge - 0.03 * dp
                cands.append({"p": pp, "i": i, "raw": s, "sim": best_sim,
                              "foll_j": best_j, "score": score,
                              "dp": dp, "strict": bool(strict),
                              "foll": [h for _, h in foll][:2]})
        if not cands:
            print("回%-3d 页%-5d **无候选**" % (v, P))
            continue
        cands.sort(key=lambda c: -c["score"])
        best = cands[0]
        out[v] = best
        print("回%-3d 权威页%-5d" % (v, P))
        for c in cands[:4]:
            mark = " <<<" if c is best else ""
            print("     页%-6d ui%-4d %-22r 联句sim=%.2f strict=%s score=%.2f%s"
                  % (c["p"], c["i"], c["raw"][:20], c["sim"], c["strict"],
                     c["score"], mark))
    print()
    json.dump({str(k): v for k, v in out.items()},
              open(os.path.join(BASE, "work", "hui_title_final.json"), "w",
                   encoding="utf-8"), ensure_ascii=False, indent=1)
    print("已写 work/hui_title_final.json")


if __name__ == "__main__":
    main()
