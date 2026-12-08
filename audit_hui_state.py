# -*- coding: utf-8 -*-
"""《筆生花》回目现状全局诊断。

两件事：
A. **校验**已有的 26 个回号行：取其后首联（后 3 行内找最像首联的一行），
   与权威首联表做 Jaccard -> 推出该行**真实**回次（OCR 可能把回号读错）。
B. **定位**缺失的 6 回（14/21/23/26/28/31）：在正文区（排除目录区）
   搜首联关键词的所有出现位置。

输出 work/bsf_hui_audit.json
"""
import os, sys, io, re, json, collections

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
import paths

HAN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")
RE_HUI = re.compile(r"^第([0-9一二三四五六七八九十百零兩两]{1,6})回\s*$")


def han(s):
    return "".join(HAN.findall(s))


def jac(a, b):
    if not a or not b:
        return 0.0
    sa, sb = set(a), set(b)
    return len(sa & sb) / float(len(sa | sb))


def main():
    target = paths.find("繡像筆生花-機械校對版.txt")
    lines = io.open(target, encoding="utf-8").read().split("\n")
    lh = [han(x) for x in lines]
    couplets = json.load(open(os.path.join(BASE, "work", "bsf_couplets_merged.json"),
                              encoding="utf-8"))
    plan = json.load(open(os.path.join(BASE, "work", "bsf_hui_final_plan.json"),
                          encoding="utf-8"))
    plan = {int(k): v for k, v in plan.items()}

    # 目录区边界：第一个回号行之前视为目录区
    hui_rows = [(i + 1, l.strip()) for i, l in enumerate(lines) if RE_HUI.match(l.strip())]
    toc_end = hui_rows[0][0] if hui_rows else len(lines)
    print("成品 %d 行, 目录区 = 前 %d 行" % (len(lines), toc_end))
    print("已有回号行 %d 个" % len(hui_rows))

    # ---------- A. 校验已有回号行 ----------
    print()
    print("=" * 78)
    print("A. 校验已有回号行（用其后首联反查真实回次）")
    print("=" * 78)
    audit = []
    for idx, (ln, txt) in enumerate(hui_rows):
        # 往后 6 行内找最像"某回首联"的一行
        best = (0.0, 0, "")
        for dd in range(1, 8):
            j = ln - 1 + dd          # 0-based: 行 ln 的下一行是 index ln
            if j >= len(lines):
                break
            h = lh[j]
            if len(h) < 6:
                continue
            for v, cp in couplets.items():
                s = jac(h[:16], cp[:16])
                if s > best[0]:
                    best = (s, dd, cp)
        s, dd, cp = best
        claimed = txt
        # 反查是第几回
        rev = [v for v, c in couplets.items() if c == cp]
        real = rev[0] if rev else "?"
        audit.append({"line": ln, "claimed": claimed, "real": real,
                      "score": round(s, 3), "off": dd, "couplet": cp})
        flag = ""
        if real != "?":
            try:
                cn = {1: "一", 2: "二", 3: "三", 4: "四", 5: "五", 6: "六", 7: "七",
                      8: "八", 9: "九", 10: "十"}
                exp = "第%s回" % cn.get(int(real), "?")
                if exp != claimed:
                    flag = "  <<< 回号误识"
            except Exception:
                pass
        if s < 0.30:
            flag += "  (首联相似度低)"
        print("  行%-7d 标称%-8s -> 真实第%-3s回  sim=%.2f  首联=%s%s"
              % (ln, claimed, real, s, cp[:14], flag))

    # ---------- B. 定位缺失回 ----------
    print()
    print("=" * 78)
    print("B. 缺失回定位（正文区搜索首联关键词）")
    print("=" * 78)
    present = set()
    for a in audit:
        if a["real"] != "?":
            present.add(int(a["real"]))
    missing = [v for v in sorted(int(k) for k in couplets) if v not in present]
    print("已确认存在: %s" % sorted(present))
    print("缺失: %s" % missing)

    loc = {}
    for v in missing:
        cp = couplets[str(v)]
        # 用首联中较长的连续片段做子串搜索（取多个 4/5/6 字窗口）
        win = []
        for L in (6, 5, 4):
            for s in range(0, min(len(cp), 18) - L + 1):
                win.append((L, cp[s:s + L]))
        win.sort(key=lambda x: -x[0])
        hits = collections.OrderedDict()
        for L, w in win[:6]:
            for i in range(toc_end, len(lh)):
                if w in lh[i]:
                    hits.setdefault(i + 1, []).append(w)
        loc[v] = []
        for ln in sorted(hits):
            sc = max(len(x) for x in hits[ln])
            loc[v].append({"line": ln, "win": sc, "text": lines[ln - 1][:60]})
        print()
        print("  第%d回  首联=%s  plan=%s" % (v, cp, plan.get(v, {}).get("unit", "")[:20]))
        for h in loc[v]:
            print("     行%-7d win=%d  %s" % (h["line"], h["win"], h["text"]))
        if not loc[v]:
            print("     (正文区未找到)")

    out = {"toc_end": toc_end, "audit": audit,
           "missing": missing, "loc": {str(k): v for k, v in loc.items()}}
    json.dump(out, open(os.path.join(BASE, "work", "bsf_hui_audit.json"), "w",
                         encoding="utf-8"), ensure_ascii=False, indent=1)
    print()
    print("已写 work/bsf_hui_audit.json")


if __name__ == "__main__":
    main()
