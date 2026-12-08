# -*- coding: utf-8 -*-
"""回目标题行定位 v3 —— 用**版式签名**而非联句文本。

为什么换方法
------------
v1/v2 都依赖联句表 work/bsf_couplets_merged.json，但该表**本身有错**：
    回30 条目 = '亡狮吼消夙孽荷恩職主材'（11 字，两联被截断错位）
    目录页同一回的联句却是 '二獅明陰消風孽' + '荷號恩職主華村'
所以联句表不能单独当锚。

版式签名（更可靠）
------------------
《筆生花》的正文版式是**回号行独立成行，紧接一行七言首联**。实测底稿：
    页84  ui79='第三回'      ui80='平山堂才打氣錦'(7字)  ui81='宜涼館艷集萃花'(7字)
    页799 ui5 ='第二吉一回'  ui6 ='生幽情雙雙途區'(7字)
    页915 ui79='第二於四回'  ui80='憐弱質代星臨莎'(7字)
    页999 ui33='第二十大回'  ui34='語誠譜情爭夫婦'(7字)
    页444 ui99='第十一1'     ui100='回諧風感驚失仙躍'     ui101='悟立機試挑女俠'(7字)
      ^ 回12 的回号被 OCR 拆散到两个单元（'第十一1' + '回...'），首联在 ui101
故签名 = 「回号状单元」后紧跟「七字韵文单元」。

算法
----
1. 扫描底稿 body，找所有 (回号候选单元, 紧跟的 7 字韵文单元) 对；
   允许回号占 1 个或 2 个单元（拆分情形）。
2. 按页序排列 —— 这应恰是回 1..N 的自然序列。
3. 与权威起始页表 hui_final_seq.json 交叉验证（页号应接近）。
4. 输出每回的回号单元位置 -> 供规范化改写。

产出 work/hui_title_rows.json
"""
import os, sys, json, re, collections

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)

CN = "零一二三四五六七八九十百零两"
DIG = "0123456789" + CN
# 回号状单元：含「回」，或纯数字噪声；长度 <= 12
RE_HUIISH = re.compile(r"^.*第?[" + DIG + r"]{1,6}回.*$")
RE_DIGONLY = re.compile(r"^[第]?[" + DIG + r"]{1,6}$")
# 明显不是回号的正文提及
EXCLUDE = re.compile(
    r"回[續续]|看回|此回|下回|上回|前回|兩回|一回生|回身|回頭|回轉|回話|"
    r"回思|回顧|回想|回覆|回答|回禀|回報|回信|回禮|回帖|回書|回春|回門|"
    r"回朝|回光|回天|回煞|回神|回巢|回洞|回思量")
RE_STRICT = re.compile(r"^第([" + CN + r"]{1,4})回$")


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


def is_huiish(t):
    s = str(t).strip()
    if not s or len(s) > 12:
        return False
    if EXCLUDE.search(s):
        return False
    if RE_STRICT.match(s):
        return True
    if RE_HUIISH.match(s) and ("回" in s):
        return True
    if RE_DIGONLY.match(s):
        return True
    return False


def main():
    base = json.load(open(os.path.join(BASE, "work", "book_base.json"),
                          encoding="utf-8"))
    seq = {int(x["hui"]): int(x["page"]) for x in
           json.load(open(os.path.join(BASE, "work", "hui_final_seq.json"),
                          encoding="utf-8"))}

    pages = base["pages"]
    cands = []
    for pg in pages:
        if pg.get("kind") != "body":
            continue
        us = pg["u"]
        for i, u in enumerate(us):
            if not is_huiish(u):
                continue
            # 紧跟的七字韵文
            cpl1 = None
            if i + 1 < len(us) and len(str(us[i + 1]).strip()) == 7:
                cpl1 = (i + 1, str(us[i + 1]).strip())
            if cpl1 is None:
                continue
            # 拆分情形：回号占两个单元（ui, ui+1），首联在 ui+2
            cpl2 = None
            if i + 2 < len(us) and len(str(us[i + 2]).strip()) == 7:
                cpl2 = (i + 2, str(us[i + 2]).strip())
            cands.append({"p": int(pg["p"]), "i": i, "raw": str(u).strip(),
                          "cpl_i": cpl1[0], "cpl_raw": cpl1[1],
                          "cpl2_i": cpl2[0] if cpl2 else None,
                          "cpl2_raw": cpl2[1] if cpl2 else None})

    print("底稿 body 中「回号状单元 + 紧跟七字韵文」对 %d 个" % len(cands))
    print()
    auth_pages = sorted(seq.items())
    print("=" * 104)
    print("候选序列（按页序）")
    print("=" * 104)
    for n, c in enumerate(cands):
        strict = RE_STRICT.match(c["raw"])
        v = cn_to_int(strict.group(1)) if strict else None
        print("%3d 页%-6d ui%-4d %-16r  首联@ui%-4d %-10r%s"
              % (n + 1, c["p"], c["i"], c["raw"][:14], c["cpl_i"], c["cpl_raw"][:9],
                 "" if not strict else "  -> %d" % v))
    print()
    print("严格规范回号的候选数: %d"
          % sum(1 for c in cands if RE_STRICT.match(c["raw"])))
    json.dump(cands, open(os.path.join(BASE, "work", "hui_title_rows.json"), "w",
                          encoding="utf-8"), ensure_ascii=False, indent=1)
    print("已写 work/hui_title_rows.json")


if __name__ == "__main__":
    main()
