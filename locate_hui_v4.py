# -*- coding: utf-8 -*-
"""回号规范化定位器 v4 —— 以「回首双联」结构为锚，不依赖有错的联句表。

版式事实（影印页核验）
----------------------
* 一叶两半叶，右起单栏，左边缘为鱼尾版心：
  上鱼尾 = 「書名 捲N 第M回」，下鱼尾 = 「第M回」 —— **半叶级回数真值**
* 回首的版式签名：**回号行 + 紧接两个七言韵文行（首联 + 次联首行）**
* 版心后面**不会**跟双联韵文 —— 故「双联」是回首的唯一可靠结构判据

定位算法
--------
1. 权威页 P（work/hui_final_seq.json，33 条三源交叉验证）
2. 在页 [P-3, P+3] 内找「双联起点」：连续两个长度 7 的单元
   - 用联句表首联做 difflib 相似度作**软信号**（联句表已知回 10/14/18/24/27/30/31 有误）
   - 软信号无效时退化为「该回首页上的第一个双联」
3. 回号行 = 双联起点之前 0~4 个单元内的回号状单元
   - 形态：^第…回 / ^第N / ^N回 / 以「回」开头（拆散的后半）
4. 动作：
   - replace  该位置已有回号残骸 -> 改写为规范「第N回」
   - insert   该位置无回号残骸   -> 在双联前插入「第N回」

产出 work/hui_norm_plan.json
"""
import os, sys, re, json, difflib

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
from zhconv import to_simplified

WORK = os.path.join(BASE, "work")
HAN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")
CN = "零一二三四五六七八九"

# 数字串（含 OCR 形近误识）与「第…回」的宽松匹配
DIGLIKE = ("零一二三四五六七八九十百千廿卅弌弍弎0123456789"
           "士土吉於叶葉禁新無鐵計笨元尺允丸凡兮川州琳玉台臺心代大式公其外"
           "毒執尺元危北城臺")
RE_HUI_ANY = re.compile(r"第[%s]{1,6}回" % DIGLIKE)
RE_NUM_ONLY = re.compile(r"^[%s]{1,6}回$" % DIGLIKE)
RE_DAI = re.compile(r"^第[%s]{1,6}$" % DIGLIKE)
RE_HUI_LOOSE = re.compile(r"^第?[%s]{1,6}回$" % DIGLIKE)


def han(s):
    return "".join(HAN.findall(str(s)))


def int_to_cn(n):
    D = CN
    if n <= 0:
        return str(n)
    if n < 10:
        return D[n]
    if n < 20:
        return "十" + (D[n % 10] if n % 10 else "")
    if n < 100:
        s = D[n // 10] + "十"
        return s + (D[n % 10] if n % 10 else "")
    return str(n)


def ratio(a, b):
    if not a or not b:
        return 0.0
    return difflib.SequenceMatcher(None, a, b).ratio()


def hui_shaped(s):
    """该单元是否「回号状」（可能是残骸）。"""
    t = s.strip()
    if not t or len(t) > 14:
        return False
    if RE_HUI_LOOSE.match(t):
        return True
    if RE_DAI.match(t):        # 「第十一1」这类拆散的前半
        return True
    if t.startswith("回") and len(t) <= 12:
        return True             # 拆散的后半
    return False


RE_SHUMEI = re.compile(r"(生花|華生|筆生花|繡像|綉像|像筆|捲|卷|彙)")


def verse_ok(s):
    """一个单元能否算作「七言韵文行」。"""
    if len(s) != 7:
        return False
    if "回" in s:
        return False
    if RE_SHUMEI.search(s):
        return False          # 卷端书名 / 版心款
    return True


def main():
    base = json.load(open(os.path.join(WORK, "book_base.json"), encoding="utf-8"))
    by_p = {int(p["p"]): p for p in base["pages"]}
    seq = {int(x["hui"]): int(x["page"])
           for x in json.load(open(os.path.join(WORK, "hui_final_seq.json"),
                                   encoding="utf-8"))}
    coup = {}
    cp = os.path.join(WORK, "bsf_couplets_merged.json")
    if os.path.exists(cp):
        coup = {int(k): to_simplified(v)
                for k, v in json.load(open(cp, encoding="utf-8")).items()}

    plan = {}
    print("=" * 108)
    print("%-4s %-6s %-6s %-6s %-6s %-9s %-6s %-22s %s"
          % ("回", "权威页", "双联页", "联ui", "回号ui", "动作", "相似度", "原文", "备注"))
    print("=" * 108)
    for v in range(1, 34):
        P = seq.get(v)
        if P is None:
            print("回%-3d 无权威页" % v)
            continue
        ref = coup.get(v, "")[:7]
        cands = []
        for pp in range(P - 3, P + 4):
            pg = by_p.get(pp)
            if not pg or pg.get("kind") != "body":
                continue
            us = pg["u"]
            hs = [han(u) for u in us]
            for i in range(len(us) - 1):
                a, b2 = hs[i], hs[i + 1]
                if not verse_ok(a) or not verse_ok(b2):
                    continue
                sim = ratio(a, ref) if ref else 0.0
                cands.append({"p": pp, "i": i, "sim": sim, "a": a, "b": b2})
        if not cands:
            print("回%-3d 页%-5d **无双联**" % (v, P))
            continue
        # --- 选择双联起点 ---
        # a) 联句表可信（最高相似度 >= 0.45）-> 取相似度最高者
        # b) 否则 -> 取**离权威页最近**者（上一页的收联在 P 之前，必须排除）
        top_sim = max(c["sim"] for c in cands)
        if ref and top_sim >= 0.45:
            best = max(cands, key=lambda c: (c["sim"], -abs(c["p"] - P), -c["i"]))
        else:
            best = min(cands, key=lambda c: (abs(c["p"] - P), c["p"], c["i"]))
        weak = not (ref and best["sim"] >= 0.45)

        # ---- 找回号行：在双联起点之前 0~4 个单元 ----
        us = by_p[best["p"]]["u"]
        hit = None
        for k in range(1, 5):
            i = best["i"] - k
            if i < 0:
                break
            if hui_shaped(us[i]):
                hit = i
                break
        if hit is None:
            action = "insert"
            hui_ui = best["i"]
            raw = ""
        else:
            raw = str(us[hit]).strip()
            # 该单元是不是「第N回」的完整形态？
            m = RE_HUI_LOOSE.match(raw)
            action = "replace" if (m and len(raw) <= 8) else "merge"
            hui_ui = hit

        plan[v] = {"page": best["p"], "verse_ui": best["i"],
                   "hui_ui": hui_ui, "action": action,
                   "raw": raw, "sim": round(best["sim"], 3),
                   "weak": weak, "auth_page": P,
                   "couplet": best["a"] + "/" + best["b"]}
        note = []
        if weak:
            note.append("结构推定")
        if best["p"] != P:
            note.append("页偏离权威 %+d" % (best["p"] - P))
        print("回%-3d %-6d %-6d %-6d %-6d %-9s %-6.2f %-22r %s"
              % (v, P, best["p"], best["i"], hui_ui, action, best["sim"],
                 raw[:20], " ".join(note)))

    json.dump({str(k): v for k, v in plan.items()},
              open(os.path.join(WORK, "hui_norm_plan.json"), "w",
                   encoding="utf-8"), ensure_ascii=False, indent=1)
    print()
    from collections import Counter
    print("动作分布:", dict(Counter(v["action"] for v in plan.values())))
    print("已写 work/hui_norm_plan.json")


if __name__ == "__main__":
    main()
