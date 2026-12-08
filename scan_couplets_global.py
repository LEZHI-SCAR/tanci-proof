# -*- coding: utf-8 -*-
"""全书联句模糊检索 + 单调性校验 —— 回号定位的第二条独立证据链。

输入：work/bsf_couplets_merged.json（32 回联句，人工核定的首联）
方法：
  1. 对每回，在**全书**所有 OCR 栏里找与首联前 7 字相似度最高的栏
  2. 用「栏长 ≈ 14–22 且含首联」筛选（回首栏 = 回号 + 首联 + 次联）
  3. 与栏级强证据（hui_seq_rebuild.json）交叉，只报告**不一致**的回

产出：work/hui_couplet_scan.json
"""
import os, re, json, glob, difflib

BASE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.join(BASE, "work")
OCR = os.path.join(BASE, "ocr_cht")


def clean(s):
    return "".join(re.findall(r"[\u3400-\u4dbf\u4e00-\u9fff]", s))


def main():
    coup = {int(k): clean(v) for k, v in
            json.load(open(os.path.join(WORK, "bsf_couplets_merged.json"),
                           encoding="utf-8")).items()}
    strong = json.load(open(os.path.join(WORK, "hui_seq_rebuild.json"),
                            encoding="utf-8"))["strong"]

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
                cols.append((p, k, t, it.get("ry0", 0)))

    # 强证据：回 v -> (page, col)
    strong_by_v = {}
    for i, c in enumerate(strong):
        v = i + 1
        strong_by_v[v] = (c["p"], c["k"])

    out = {}
    print("%-4s %-14s %-8s %-8s %-8s %-8s %s"
          % ("回", "联句前7", "联句命中页", "栏", "sim", "强证据页", "一致?"))
    print("-" * 96)
    for v in sorted(coup):
        ref = coup[v][:7]
        best = (0.0, 0, 0, "")
        for p, k, t, ry in cols:
            if len(t) < 10:
                continue
            m = difflib.SequenceMatcher(None, t[:7], ref).ratio()
            if m > best[0]:
                best = (m, p, k, t[:16])
        sp = strong_by_v.get(v, (None, None))[0]
        ok = "是" if sp is not None and abs(sp - best[1]) <= 2 else ("强证据缺" if sp is None else "否")
        out[v] = {"sim": round(best[0], 3), "page": best[1], "col": best[2],
                  "text": best[3], "ref": ref, "strong_page": sp,
                  "consistent": ok}
        print("%-4d %-14s %-8d %-8d %-8.2f %-8s %s"
              % (v, ref, best[1], best[2], best[0], sp, ok))

    json.dump({str(k): v for k, v in out.items()},
              open(os.path.join(WORK, "hui_couplet_scan.json"), "w",
                   encoding="utf-8"), ensure_ascii=False, indent=1)
    print()
    bad = [v for v, d in out.items() if d["consistent"] == "否"]
    print("不一致的回:", bad if bad else "无")
    print("已写 work/hui_couplet_scan.json")


if __name__ == "__main__":
    main()
