# -*- coding: utf-8 -*-
"""回号规范化器 v3（定稿）—— 目录为主锚 + 权威页校验 + 联句表兜底。

问题回顾
--------
《筆生花》成品回号从 32 个掉到 18 个。根因在**底稿**：底稿里回号残骸
402 处，形态破碎（'第二吉一回'/'一百元十五'/'第十一1'/'三十1回'…），
严格正则 `^第X回$` 只命中 62 处。

四源证据（本次全部打通）
------------------------
1. **目录页**（p10/p11, kind='toc'）：23 个回条目，每条形如
   「第X回」+ 首联7字 + 次联7字。回号 OCR 有误（'第十二一回'、
   '第二二回'、'第一七回'），但**联句干净** -> 用联句反查回号即可纠错。
2. **联句表** work/bsf_couplets_merged.json：32 条人工核定联句
   （回30 条目本身错位，只用于兜底）。
3. **权威页码表** work/hui_final_seq.json：33 条回号 -> 起始页。
4. **底稿正文**：回号残骸的真实位置。

判定流程（逐回独立，不做全链 DP —— v1/v2 的 DP 因个别回无候选而断链）
--------------------------------------------------------------------
对每个回 v：
  a. 取该回的**首联文本**：
     目录条目（按联句反查得到）优先；目录未覆盖的回用联句表。
  b. 在底稿 body 中用 difflib 找首联的最优单元（阈值随距离自适应）。
  c. 回目标题行 = 首联单元**前 1 个单元**：
       - 该单元是「回号状」-> 改写为规范「第X回」
       - 该单元是「纯数字残骸」-> 改写为规范「第X回」
       - 该单元无回号痕迹 -> 说明回号与首联被 OCR 粘连在同单元，
         拆成两个单元（第X回 / 剩余文字）
  d. 交叉验证：与权威页码比对，不一致时记录（不改，仅报告）。

产出 work/hui_fix_plan.json（供 build_book4.py 阶段 2 应用）。
"""
import os, sys, json, re, difflib, collections

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
from zhconv import to_simplified

HAN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")
CN = "零一二三四五六七八九"
RE_STRICT = re.compile(r"^第([" + CN + r"]{1,4})回$")
RE_ANY = re.compile(r"第([" + CN + r"]{1,4})回")
RE_DIGONLY = re.compile(r"^[第]?([" + CN + r"]{1,4})$")
EXCLUDE = re.compile(
    r"回[續续]|看回|此回|下回|上回|前回|兩回|一回生|回身|回頭|回轉|回話|"
    r"回思|回顧|回想|回覆|回答|回禀|回報|回信|回禮|回帖|回書|回春|回門|"
    r"回朝|回光|回天|回煞|回神|回巢|回洞|回思量")


def cn_to_int(d):
    D = {"零": 0, "〇": 0, "一": 1, "二": 2, "三": 3, "四": 4, "五": 5,
         "六": 6, "七": 7, "八": 8, "九": 9}
    U = {"十": 10, "百": 100, "千": 1000}
    total = section = number = 0
    for ch in d:
        if ch in D:
            number = D[ch]
        elif ch in U:
            unit = U[ch]
            if unit == 10:
                section += (number if number else 1) * 10
                number = 0
            else:
                section += number * unit
                number = 0
            total += section
            section = 0
    return total + section + number


def int_to_cn(n):
    if n <= 0:
        return str(n)
    if n < 10:
        return CN[n]
    if n < 20:
        return "十" + (CN[n % 10] if n % 10 else "")
    if n < 100:
        return CN[n // 10] + "十" + (CN[n % 10] if n % 10 else "")
    s = CN[n // 100] + "百"
    r = n % 100
    if r == 0:
        return s
    if r < 10:
        return s + "零" + CN[r]
    return s + int_to_cn(r)


def ratio(a, b):
    if not a or not b:
        return 0.0
    return difflib.SequenceMatcher(None, a, b).ratio()


def is_hui_like(s):
    """是否「回号状」单元（含回、或纯数字残骸），且不是正文提及。"""
    s = s.strip()
    if not s or len(s) > 12:
        return False
    if EXCLUDE.search(s):
        return False
    if RE_STRICT.match(s):
        return True
    if "回" in s and RE_ANY.search(s):
        return True
    if RE_DIGONLY.match(s):
        return True
    return False


def main():
    base = json.load(open(os.path.join(BASE, "work", "book_base.json"),
                          encoding="utf-8"))
    coup = {int(k): to_simplified(v) for k, v in
            json.load(open(os.path.join(BASE, "work", "bsf_couplets_merged.json"),
                           encoding="utf-8")).items()}
    seq = {int(x["hui"]): int(x["page"]) for x in
           json.load(open(os.path.join(BASE, "work", "hui_final_seq.json"),
                          encoding="utf-8"))}

    # ---------- A. 目录页：联句反查回号 ----------
    print("=" * 96)
    print("A. 目录页 -> 每回首联（以联句反查回号，不信 OCR 标签）")
    print("=" * 96)
    head_of = {}          # v -> 首联文本
    for pg in base["pages"]:
        if pg.get("kind") != "toc":
            continue
        us = [str(x).strip() for x in pg["u"]]
        for i, s in enumerate(us):
            if "回" not in s:
                continue
            cands = [(j, us[j]) for j in range(i + 1, min(i + 4, len(us)))
                     if len(us[j]) == 7]
            if not cands:
                continue
            cpl = to_simplified(cands[0][1])
            best = (0.0, None)
            for v, ref in coup.items():
                sc = ratio(cpl, ref[:7])
                if sc > best[0]:
                    best = (sc, v)
            tag = None
            m = RE_ANY.search(s)
            if m:
                tag = cn_to_int(m.group(1))
            fix = "" if best[1] == tag else "  [标签%d->%s]" % (tag or 0, best[1])
            print("  目录 页%-4d ui%-4d 联句=%-10r -> 回%-4s sim=%.2f%s"
                  % (int(pg["p"]), i, cpl, best[1], best[0], fix))
            if best[1] and best[0] >= 0.45:
                if best[1] not in head_of:
                    head_of[best[1]] = cpl
    for v in range(1, 33):
        if v not in head_of and coup.get(v):
            head_of[v] = coup[v][:7]
    print()
    print("首联覆盖: %d / 32（目录 %d，联句表兜底 %d）"
          % (len(head_of), 23, len(head_of) - 23))

    # ---------- 展平底稿 ----------
    units = []
    for pg in base["pages"]:
        if pg.get("kind") != "body":
            continue
        for i, u in enumerate(pg["u"]):
            units.append({"p": int(pg["p"]), "i": i, "raw": str(u).strip(),
                          "h": to_simplified("".join(HAN.findall(u)))})
    pos_of = {(u["p"], u["i"]): k for k, u in enumerate(units)}
    print("底稿 body 单元 %d 个" % len(units))

    # ---------- B. 逐回定位 ----------
    print()
    print("=" * 108)
    print("B. 逐回定位 + 标题行判定")
    print("=" * 108)
    prev = (-1, -1)
    plan = {}
    anchors = {}
    for v in range(1, 33):
        head = head_of.get(v)
        if not head:
            print("回%-3d  **无首联**" % v)
            continue
        authp = seq.get(v)
        scored = []
        for k, u in enumerate(units):
            h = u["h"]
            if len(h) < 5:
                continue
            best = ratio(h[:7], head)
            if k + 1 < len(units):
                h2 = h + units[k + 1]["h"]
                best = max(best, ratio(h2[:7], head))
            if best < 0.30:
                continue
            dp = abs(u["p"] - authp) if authp else 999
            bonus = 0.10 if dp == 0 else (0.06 if dp <= 2 else
                                         (0.0 if dp <= 8 else -0.10))
            scored.append((best + bonus, best, k))
        scored.sort(reverse=True)
        if not scored:
            print("回%-3d  **无候选**" % v)
            continue
        _, topb, topk = scored[0]
        u = units[topk]
        t = topk - 1
        if t < 0:
            t = topk
        tu = units[t]
        raw = tu["raw"]
        if RE_STRICT.match(raw):
            flag = "规范"
        elif is_hui_like(raw):
            flag = "回号残骸"
        else:
            flag = "无痕迹"
        pos = (tu["p"], tu["i"])
        mono = pos > prev
        if mono:
            prev = pos
        a = anchors[v] = {"cpl_p": u["p"], "cpl_i": u["i"], "sim": round(topb, 3),
                          "cpl_raw": u["raw"], "t_p": tu["p"], "t_i": tu["i"],
                          "t_raw": raw, "flag": flag, "auth_p": authp,
                          "head": head, "mono": mono,
                          "alts": [(round(b, 3), units[k]["p"], units[k]["i"],
                                    units[k]["raw"][:12])
                                   for _, b, k in scored[:3]]}
        if flag != "规范":
            plan.setdefault(tu["p"], {})[tu["i"]] = "第%s回" % int_to_cn(v)
        if flag == "无痕迹":
            # 回号与首联粘连 -> 拆分
            plan.setdefault(u["p"], {})[u["i"]] = "__SPLIT__%s|%s" % (
                "第%s回" % int_to_cn(v), u["raw"])
        print("回%-3d 首联 页%-6d ui%-4d sim=%.2f | 标题 页%-6d ui%-4d %-18r %-6s%s%s"
              % (v, u["p"], u["i"], topb, tu["p"], tu["i"], raw[:16], flag,
                 "" if mono else " **非单调**",
                 "" if a["auth_p"] == u["p"] else " (权威页%s)" % a["auth_p"]))

    print()
    print("修复计划: %d 页 %d 处" % (len(plan), sum(len(x) for x in plan.values())))
    for p in sorted(plan):
        for ui, txt in sorted(plan[p].items()):
            print("   页%-6d ui%-4d -> %s" % (p, ui, txt))
    json.dump({"plan": plan, "anchors": anchors},
              open(os.path.join(BASE, "work", "hui_fix_plan.json"), "w",
                   encoding="utf-8"), ensure_ascii=False, indent=1)
    print()
    print("已写 work/hui_fix_plan.json")


if __name__ == "__main__":
    main()
