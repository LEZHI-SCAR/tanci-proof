# -*- coding: utf-8 -*-
"""交叉验证：历史成品（32 回）首联 × 当前 OCR 栏级定位。

历史成品 work 侧文件 `繡像筆生花-機械校對版.txt.bak_before_p8` 含 32 个
规范回号行（apply_hui_v10.py 插入，联句表锚定）。取出每回的**下一行**
作为首联，再在当前 OCR 栏里做模糊检索，得到「栏级真值」。

好处：
  * 历史成品给的是**首联文本**（脏但可用），栏级给的是**位置**
  * 两者交叉，可覆盖栏级规则漏掉的回（回 28 / 回 30）

产出 work/hui_cross.json：回 -> {page, col, first_couplet, source}
"""
import os, re, io, json, glob, difflib

BASE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.join(BASE, "work")
OCR = os.path.join(BASE, "ocr_cht")
OLD = r"D:\文稿夹\新书\繡像筆生花-邱心如\繡像筆生花-機械校對版.txt.bak_before_p8"

RE_HUI = re.compile(r"^\s*第([0-9一二三四五六七八九十百零兩两]{1,6})回\s*$")
CN = "零一二三四五六七八九"


def cn2int(s):
    if s.isdigit():
        return int(s)
    if len(s) == 1:
        return CN.index(s) if s in CN else 0
    if s.count("十") == 1:
        a, b = s.split("十", 1)
        return (CN.index(a) if a in CN else 0) * 10 + (CN.index(b) if b in CN else 0)
    return 0


def clean(s):
    return "".join(re.findall(r"[\u3400-\u4dbf\u4e00-\u9fff]", s))


def main():
    L = io.open(OLD, encoding="utf-8").read().split("\n")
    first = {}
    for i, l in enumerate(L):
        m = RE_HUI.match(l)
        if not m:
            continue
        v = cn2int(m.group(1))
        if not v:
            continue
        # 首联 = 回号行的下一行（若下一行不是 7 字行，则再取一行）
        for k in (1, 2):
            j = i + k
            if j < len(L):
                t = clean(L[j])
                if len(t) >= 6:
                    first[v] = L[j]
                    break
    print("历史成品提取首联 %d 回" % len(first))

    # 当前 OCR 栏索引
    cols = []
    for cf in sorted(glob.glob(os.path.join(OCR, "p*.json"))):
        p = int(os.path.basename(cf)[1:5])
        try:
            d = json.load(open(cf, encoding="utf-8"))
        except Exception:
            continue
        for k, it in enumerate(d.get("items", [])):
            t = clean(it.get("text") or "")
            if t:
                cols.append((p, k, t))

    out = {}
    print()
    print("%-4s %-8s %-8s %-8s %s" % ("回", "最佳页", "栏序", "相似度", "首联"))
    for v in sorted(first):
        ref = clean(first[v])[:8]
        best = (0.0, 0, 0, "")
        for p, k, t in cols:
            m = difflib.SequenceMatcher(None, t[:8], ref).ratio()
            if m > best[0]:
                best = (m, p, k, t[:20])
        out[v] = {"sim": round(best[0], 3), "page": best[1], "col": best[2],
                  "text": best[3], "ref": ref}
        flag = "" if best[0] >= 0.55 else "  <<< 低"
        print("%-4d %-8d %-8d %-8.2f %-22r %s%s"
              % (v, best[1], best[2], best[0], ref, first[v][:20], flag))

    json.dump({str(k): v for k, v in out.items()},
              open(os.path.join(WORK, "hui_cross.json"), "w",
                   encoding="utf-8"), ensure_ascii=False, indent=1)
    print()
    print("已写 work/hui_cross.json")


if __name__ == "__main__":
    main()
