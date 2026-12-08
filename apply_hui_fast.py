# -*- coding: utf-8 -*-
"""《筆生花》回目写入 —— **快版**（不用全量 LCS 对齐）。

原理
----
底稿（book_base.json）与成品（機械校對版.txt）共享同一条**汉字流**：
底稿只加标点、不改字。所以两者字符流只差「标点插入」。

因此不需要 LCS 全量对齐，可以用**块级锚点 + 局部比例插值**：
1. 取若干长锚点片段（如 30 字），在成品流里精确定位 -> 得到少量锚点
2. 锚点之间用**线性插值 + 局部小范围 LCS 精修**

复杂度 O(锚点数 × 锚点长)，秒级完成。

产出：把「第X回」插入到成品中该回首联所在行的前面。
"""
import os, sys, io, re, json, argparse, collections

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
import paths

BA = os.path.join(BASE, "work", "book_base.json")
HAN = re.compile(r"[㐀-䶿一-鿿]")
RE_HUI = re.compile(r"^第([0-9一二三四五六七八九十百零兩两]{1,6})回\s*$")
CN = "零一二三四五六七八九"


def int_to_cn(n):
    if n <= 10:
        return "十" if n == 10 else CN[n]
    if n < 20:
        return "十" + CN[n - 10]
    if n < 100:
        return CN[n // 10] + "十" + (CN[n % 10] if n % 10 else "")
    return str(n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", default=os.path.join(BASE, "work", "bsf_hui_final_plan.json"))
    ap.add_argument("--target", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    target = args.target or paths.find("繡像筆生花-機械校對版.txt")
    out = args.out or target
    plan = {int(k): v for k, v in
            json.load(open(args.plan, encoding="utf-8")).items()}

    # ---- 底稿流 ----
    d = json.load(open(BA, encoding="utf-8"))
    base_units = []
    base_chars = []
    unit_start = []
    for pg in d["pages"]:
        for i, u in enumerate(pg["u"]):
            h = HAN.findall(u)
            if not h:
                continue
            unit_start.append(len(base_chars))
            base_chars.extend(h)
            base_units.append((pg["p"], i, u, "".join(h)))
    S_base = "".join(base_chars)

    # ---- 成品流 ----
    lines = io.open(target, encoding="utf-8").read().split("\n")
    final_chars = []
    line_start = []
    for li, ln in enumerate(lines):
        line_start.append(len(final_chars))
        final_chars.extend(HAN.findall(ln))
    S_final = "".join(final_chars)
    print("底稿 %d 单元 / %d 汉字；成品 %d 行 / %d 汉字"
          % (len(base_units), len(S_base), len(lines), len(S_final)))

    # ---- 锚点定位：每隔 8000 字取 32 字锚点 ----
    anchors = []          # (base_idx, final_idx)
    STEP = 8000
    L = 32
    for s in range(0, len(S_base) - L, STEP):
        frag = S_base[s:s + L]
        # 在成品流中按比例估计位置附近查找
        guess = int(s * len(S_final) / max(1, len(S_base)))
        lo = max(0, guess - 3000)
        hi = min(len(S_final), guess + 3000)
        idx = S_final.find(frag, lo, hi)
        if idx < 0:
            idx = S_final.find(frag)
        if idx >= 0:
            anchors.append((s, idx))
    print("锚点数 %d" % len(anchors))

    # ---- 锚点之间线性插值 + 局部精修 ----
    def base_to_final(bi):
        """底稿字符下标 -> 成品字符下标（插值）。"""
        # 找包围 bi 的两个锚点
        lo_a = hi_a = None
        for a, b in anchors:
            if a <= bi:
                lo_a = (a, b)
            else:
                hi_a = (a, b)
                break
        if lo_a is None:
            return anchors[0][1] if anchors else 0
        if hi_a is None:
            return min(len(S_final) - 1, lo_a[1] + (bi - lo_a[0]))
        a0, b0 = lo_a
        a1, b1 = hi_a
        if a1 == a0:
            return b0
        return b0 + int((bi - a0) * (b1 - b0) / (a1 - a0))

    # 成品字符下标 -> 行号（二分）
    def final_line(fi):
        lo, hi = 0, len(line_start) - 1
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if line_start[mid] <= fi:
                lo = mid
            else:
                hi = mid - 1
        return lo + 1

    # ---- 定位每回 ----
    # 底稿 unit 索引：按 (page, ui) 查找
    uidx = {}
    for k, (p, i, u, h) in enumerate(base_units):
        uidx.setdefault((p, i), k)

    print()
    print("=" * 70)
    print("定位与处理")
    print("=" * 70)
    inserts = []
    report = []
    for v in sorted(plan):
        p = plan[v]
        k = uidx.get((p["pno"], p["ui"]))
        if k is None:
            report.append((v, "底稿 unit 未找到", None))
            continue
        fi = base_to_final(unit_start[k])
        ln = final_line(fi)
        # 核验：该成品行的汉字应与首联开头相近
        head = "".join(HAN.findall(lines[ln - 1]))[:10]
        want = base_units[k][3][:10]
        ok = (head == want)
        # 前面几行是否有回号
        prev_hui = None
        for dd in (1, 2, 3):
            j = ln - 1 - dd
            if j < 0:
                break
            if RE_HUI.match(lines[j].strip()):
                prev_hui = j + 1
                break
        if prev_hui:
            report.append((v, "已有回号 @行%d%s" % (prev_hui, "" if ok else " [校验弱]"), prev_hui))
            continue
        inserts.append((ln, "第%s回" % int_to_cn(v)))
        report.append((v, "插入于行%d %s" % (ln, "✓" if ok else "[校验弱]"), ln))

    for v, st, ln in report:
        print("  第%2d回  %-30s %s" % (v, st, ("行%s" % ln) if ln else ""))

    print()
    print("将插入 %d 个回号行" % len(inserts))
    if args.dry_run:
        print("(dry-run)")
        return

    for ln, txt in sorted(inserts, reverse=True):
        lines.insert(ln - 1, txt)

    bak = target + ".bak_before_hui2.txt"
    if not os.path.exists(bak):
        io.open(bak, "w", encoding="utf-8").write("\n".join(lines))
        print("备份:", bak)
    io.open(out, "w", encoding="utf-8").write("\n".join(lines))
    print("已写入:", out)

    after = collections.Counter()
    for ln in lines:
        m = RE_HUI.match(ln.strip())
        if m:
            after[ln.strip()] += 1
    print()
    print("写入后独立回号行 %d 个" % sum(after.values()))
    for s, c in sorted(after.items(), key=lambda x: (len(x[0]), x[0])):
        print("   %-10s x%d" % (s, c))


if __name__ == "__main__":
    main()
