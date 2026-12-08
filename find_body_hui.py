# -*- coding: utf-8 -*-
"""底稿回号 unit 的**正文候选**筛选。

观察：底稿 p10-p12 是**目录区**（unit 形如「第十二一回」附卷次）；
p49 起是正文区，回号 unit 后面紧跟该回首联。

本脚本：
1. 扫描所有含「第X回」的 unit
2. 对每个候选，取其后 1..4 个 unit，与权威首联表做 Jaccard 匹配
3. 保留匹配度高者 -> 得到「正文回号 -> 回次」对应
4. 剔除目录区（p<=12 或无首联佐证）

产出 work/bsf_hui_body_anchors.json
"""
import os, sys, re, json, collections

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
from zhconv import to_simplified

BA = os.path.join(BASE, "work", "book_base.json")
CP = os.path.join(BASE, "work", "bsf_couplets_merged.json")
HAN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")
CN = "零一二三四五六七八九"
RE_HUI = re.compile(r"第([0-9一二三四五六七八九十百零兩两]{1,5})回")


def cv(s):
    FIX = {"吉": "十", "士": "十", "土": "十", "於": "十", "千": "十",
           "元": "九", "尺": "九", "允": "九", "外": "九", "丸": "九",
           "式": "八", "大": "六", "公": "六", "其": "七", "兮": "三"}
    s = "".join(FIX.get(c, c) for c in s)
    if s.isdigit():
        return int(s)
    if len(s) == 1:
        return CN.index(s) if s in CN else 0
    if s.count("十") == 1:
        a, b = s.split("十", 1)
        av = CN.index(a) if a and a in CN else 1
        bv = CN.index(b) if b and b in CN else 0
        return av * 10 + bv
    return 0


def jac(a, b):
    if not a or not b:
        return 0.0
    sa, sb = set(a), set(b)
    return len(sa & sb) / float(len(sa | sb))


def main():
    d = json.load(open(BA, encoding="utf-8"))
    coup = {int(k): to_simplified(v) for k, v in
            json.load(open(CP, encoding="utf-8")).items()}

    units = []
    for pg in d["pages"]:
        for i, u in enumerate(pg["u"]):
            units.append((pg["p"], i, to_simplified("".join(HAN.findall(u)))))

    # 所有含回号的 unit（不限严格）
    cand = []
    for k, (p, i, h) in enumerate(units):
        m = RE_HUI.search(h)
        if m:
            cand.append((k, p, i, h, cv(m.group(1))))
    print("含回号 unit %d 个" % len(cand))

    # 对每个候选，用后续 unit 匹配首联
    results = []
    for k, p, i, h, v in cand:
        best = (0.0, None, 0)
        for dd in range(1, 6):
            if k + dd >= len(units):
                break
            nh = units[k + dd][2]
            if len(nh) < 4:
                continue
            for cv_, cp in coup.items():
                s = jac(nh[:16], cp[:16])
                if s > best[0]:
                    best = (s, cv_, dd)
        results.append({"p": p, "ui": i, "hui_val": v, "hui_text": h,
                        "couplet_val": best[1], "sim": round(best[0], 3),
                        "off": best[2],
                        "next": units[k + 1][2][:30] if k + 1 < len(units) else ""})

    print()
    print("=" * 92)
    print("正文候选（首联匹配 sim>=0.30）")
    print("=" * 92)
    body = []
    for r in results:
        if r["sim"] >= 0.30:
            body.append(r)
            print("  p%04d u[%3d] 回号=%-3d 首联=%-3s sim=%.2f off=%d | %s | %s"
                  % (r["p"], r["ui"], r["hui_val"], r["couplet_val"],
                     r["sim"], r["off"], r["hui_text"][:26], r["next"][:26]))

    print()
    print("候选 %d 个" % len(body))

    # 按回次归并，取每回最佳
    best_per_v = {}
    for r in body:
        v = r["couplet_val"]
        if v is None:
            continue
        if v not in best_per_v or r["sim"] > best_per_v[v]["sim"]:
            best_per_v[v] = r
    print()
    print("按首联反查得到回次覆盖:")
    for v in sorted(best_per_v):
        r = best_per_v[v]
        print("   第%2d回 <- p%04d u[%3d] sim=%.2f  回号文本=%s"
              % (v, r["p"], r["ui"], r["sim"], r["hui_text"][:22]))

    covered = sorted(best_per_v)
    print()
    print("覆盖 %d/32 回: %s" % (len(covered), covered))
    missing = [v for v in range(1, 33) if v not in covered]
    print("缺: %s" % missing)

    json.dump({"body": body, "best_per_v": {str(k): v for k, v in best_per_v.items()}},
              open(os.path.join(BASE, "work", "bsf_hui_body_anchors.json"), "w",
                   encoding="utf-8"), ensure_ascii=False, indent=1)
    print("已写 work/bsf_hui_body_anchors.json")


if __name__ == "__main__":
    main()
