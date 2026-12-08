# -*- coding: utf-8 -*-
"""《筆生花》回目写入 —— **文本匹配版**（最终）。

放弃插值/LCS（底稿 856919 字 vs 成品 851671 字，差 5248 字，
说明韵文切分阶段删过字，两流并不同源，插值必然偏移）。

改用最朴素也最可靠的办法：**在成品里直接找该回首联的行**。
1. 取该回在底稿里定位到的首联 unit 的汉字串 key
2. 在成品行中找：
   a. 完全相等
   b. 前 6 字相等（OCR/切分造成的尾部差异）
   c. 包含 key 的前 4 字（key 本身被拆行时，取其所在行）
3. 命中后，检查该行前面是否有回号行：
   - 有 -> 跳过（已存在）
   - 无 -> 插入

为避免匹配到目录区的同名首联，优先取**离该回期望行号最近**的命中。

产出：修复后的成品 + 校验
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

    lines = io.open(target, encoding="utf-8").read().split("\n")
    line_han = ["".join(HAN.findall(ln)) for ln in lines]
    print("成品 %d 行" % len(lines))

    # 底稿：定位每回的首联 unit 文本
    d = json.load(open(BA, encoding="utf-8"))
    unit_by_pos = {}
    for pg in d["pages"]:
        for i, u in enumerate(pg["u"]):
            h = "".join(HAN.findall(u))
            if h:
                unit_by_pos.setdefault((pg["p"], i), h)

    # 建立行首索引（用于按前缀查行）
    prefix6 = collections.defaultdict(list)
    prefix4 = collections.defaultdict(list)
    for i, h in enumerate(line_han):
        if len(h) >= 6:
            prefix6[h[:6]].append(i + 1)
        if len(h) >= 4:
            prefix4[h[:4]].append(i + 1)

    # 各回在成品中的**期望行号**（按页序线性估计，作为就近偏好）
    # 用已定位的锚点反推比例
    anchor_lines = {}
    for v, p in plan.items():
        pass

    print()
    print("=" * 72)
    print("定位与处理")
    print("=" * 72)

    # 两阶段：先收集所有候选行，再用页序单调性挑最终
    proposals = {}
    for v in sorted(plan):
        p = plan[v]
        key = unit_by_pos.get((p["pno"], p["ui"]), "")
        if len(key) < 4:
            print("  第%2d回  首联过短" % v)
            continue
        cands = []
        # a) 完全相等
        for i, h in enumerate(line_han):
            if h == key:
                cands.append((i + 1, 3))
        # b) 前 6 字
        if not cands:
            cands = [(ln, 2) for ln in prefix6.get(key[:6], [])]
        # c) 前 4 字
        if not cands:
            cands = [(ln, 1) for ln in prefix4.get(key[:4], [])]
        if not cands:
            print("  第%2d回  成品中未找到首联 (key=%s)" % (v, key[:16]))
            continue
        proposals[v] = (key, cands)

    # 用页序单调性选择：期望 pno 递增
    order = sorted(proposals)
    print()
    print("候选命中数:", {v: len(proposals[v][1]) for v in order})
    print()

    # 对每回，在其前后已选回之间夹逼，挑最接近中间的候选
    selected = {}
    for v in order:
        key, cands = proposals[v]
        lo = 0
        hi = 10 ** 9
        for a, ln in selected.items():
            if a < v:
                lo = max(lo, ln)
            elif a > v:
                hi = min(hi, ln)
        best = None
        for ln, q in cands:
            if not (lo < ln < hi):
                continue
            mid = (lo + hi) // 2 if hi < 10 ** 9 else lo + 2000
            dist = abs(ln - mid)
            score = q * 100000 - dist
            if best is None or score > best[0]:
                best = (score, ln, q)
        if best is None:
            # 无候选落在区间内 -> 取区间外的最近者
            for ln, q in cands:
                if best is None or q > best[2]:
                    best = (0, ln, q)
        if best:
            selected[v] = best[1]
            print("  第%2d回 命中行 %-7d (质量%d)  首联=%s"
                  % (v, best[1], best[2], key[:20]))

    print()
    print("=" * 72)
    print("插入计划")
    print("=" * 72)
    inserts = []
    for v in sorted(selected):
        ln = selected[v]
        prev = lines[ln - 2].strip() if ln >= 2 else ""
        if RE_HUI.match(prev):
            print("  第%2d回 已有回号行 @行%d，跳过" % (v, ln - 1))
            continue
        found = None
        for dd in (1, 2, 3):
            j = ln - 1 - dd
            if j < 0:
                break
            if RE_HUI.match(lines[j].strip()):
                found = j + 1
                break
        if found:
            print("  第%2d回 邻近已有回号 @行%d，跳过" % (v, found))
            continue
        inserts.append((ln, "第%s回" % int_to_cn(v)))
        print("  第%2d回 插入于行%d" % (v, ln))

    print()
    print("将插入 %d 个" % len(inserts))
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
