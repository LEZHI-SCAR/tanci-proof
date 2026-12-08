# -*- coding: utf-8 -*-
"""精确建立「底稿 unit -> 成品行」的映射，然后写入回号行。

为什么需要
----------
成品的行不是底稿 unit 的 1:1（加标点、韵文切分都改了行结构），
所以「按文本找首联所在行」会误配（首联被拆行、目录区同名）。

正确做法
--------
底稿与成品**共享同一条字符流**（底稿 -> 只加标点，不改字）。
因此：
1. 把底稿所有 unit 的汉字串起来 = 流 S_base
2. 把成品所有行的汉字串起来 = 流 S_final
3. 两者做**字符级 LCS 对齐** -> 得到 base_idx -> final_idx 的映射
4. 底稿第 k 个 unit 的起始字符位置 -> 映射到成品行号

这与 fuse_sources.py 里的 lcs_pairs 同一套机制。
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


def lcs_pairs(a, b):
    """返回 [(a_idx, b_idx)] 的 LCS 对齐对。O(n*m) 内存，用于大文本需分块。"""
    n, m = len(a), len(b)
    if not n or not m:
        return []
    prev = [0] * (m + 1)
    starts = [0] * (n + 1)
    for i in range(1, n + 1):
        cur = [0] * (m + 1)
        ai = a[i - 1]
        for j in range(1, m + 1):
            if ai == b[j - 1]:
                cur[j] = prev[j - 1] + 1
            else:
                cur[j] = prev[j] if prev[j] >= cur[j - 1] else cur[j - 1]
        prev = cur
        starts[i] = j
    # 反向回溯需要完整 DP -> 这里改用分块策略由调用方处理
    return []


def align_block(a, b):
    """小规模精确 LCS 对齐，返回 (a_idx, b_idx) 配对列表。"""
    n, m = len(a), len(b)
    if not n or not m:
        return []
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n - 1, -1, -1):
        ai = a[i]
        row = dp[i]
        nxt = dp[i + 1]
        for j in range(m - 1, -1, -1):
            if ai == b[j]:
                row[j] = nxt[j + 1] + 1
            else:
                v = nxt[j]
                w = row[j + 1]
                row[j] = v if v >= w else w
    out = []
    i = j = 0
    while i < n and j < m:
        if a[i] == b[j]:
            out.append((i, j))
            i += 1; j += 1
        elif dp[i + 1][j] >= dp[i][j + 1]:
            i += 1
        else:
            j += 1
    return out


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
    base_units = []          # (page, ui, text)
    base_chars = []
    for pg in d["pages"]:
        for i, u in enumerate(pg["u"]):
            base_units.append((pg["p"], i, u))
            base_chars.extend(HAN.findall(u))
    S_base = "".join(base_chars)
    # 每个 unit 的起始字符下标
    unit_start = []
    pos = 0
    for p, i, u in base_units:
        unit_start.append(pos)
        pos += len(HAN.findall(u))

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

    # ---- 分块对齐 base -> final（用稀疏锚点，避免 O(n·m) DP） ----
    # 思路：取 base 的若干「长片段」作为锚点，在 final 里找其精确出现位置；
    # 锚点之间的区间再用小规模 DP 精修。O(块数 * 锚点) 而非 O(n·m)。
    BLK = 3000
    STEP = 1500
    mapping = {}              # base_idx -> final_idx

    def anchor_positions(frag):
        """在 S_final 中找 frag 的所有出现位置（用 str.find 加速）。"""
        out = []
        i = S_final.find(frag)
        while i >= 0 and len(out) < 40:
            out.append(i)
            i = S_final.find(frag, i + 1)
        return out

    for s in range(0, len(S_base) - 400, STEP):
        w = S_base[s:s + BLK]
        if len(w) < 400:
            break
        # 取 3 个长度 24 的锚点片段
        anchors = []
        for frac in (0.1, 0.45, 0.8):
            a = int(len(w) * frac)
            frag = w[a:a + 24]
            if len(frag) == 24:
                anchors.append(frag)
        if not anchors:
            continue
        best = None
        for fs in range(max(0, s - 3000), min(len(S_final), s + 3000), 500):
            seg = S_final[fs:fs + BLK + 600]
            sc = sum(1 for frag in anchors if frag in seg)
            if best is None or sc > best[0]:
                best = (sc, fs)
        fs = best[1]
        # 在该窗口内做精确对齐（窗口不大，用 DP）
        w2 = S_base[s:s + BLK]
        seg = S_final[fs:fs + BLK + 400]
        pairs = align_block(w2, seg)
        for bi, fi in pairs:
            mapping[s + bi] = fs + fi
    print("对齐建立映射 %d 个字符位置" % len(mapping))

    # base_idx -> 成品行号
    def final_line_of(base_idx):
        fi = mapping.get(base_idx)
        if fi is None:
            # 找最近的有映射点
            for d in range(1, 200):
                for j in (base_idx - d, base_idx + d):
                    if j in mapping:
                        fi = mapping[j]
                        break
                if fi is not None:
                    break
        if fi is None:
            return None
        # 二分找行
        lo, hi = 0, len(line_start) - 1
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if line_start[mid] <= fi:
                lo = mid
            else:
                hi = mid - 1
        return lo + 1

    # 底稿 unit 索引 -> 成品行
    unit_to_line = {}
    for k, (p, i, u) in enumerate(base_units):
        if not HAN.findall(u):
            continue
        ln = final_line_of(unit_start[k])
        if ln:
            unit_to_line[k] = ln

    # 定位每回的首联 unit
    print()
    report = []
    inserts = []
    for v in sorted(plan):
        p = plan[v]
        # 找到该页该 ui 的 unit 索引
        key = (p["pno"], p["ui"])
        idx = None
        for k, (pp, ii, u) in enumerate(base_units):
            if (pp, ii) == key:
                idx = k
                break
        if idx is None:
            report.append((v, "底稿 unit 未找到", None))
            continue
        ln = unit_to_line.get(idx)
        if not ln:
            report.append((v, "未能映射到成品行", None))
            continue
        # 该行前面是否有回号行？
        prev = lines[ln - 2].strip() if ln >= 2 else ""
        if RE_HUI.match(prev):
            report.append((v, "已有回号行 @行%d" % (ln - 1), ln))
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
            report.append((v, "邻近已有回号 @行%d" % found, found))
            continue
        inserts.append((ln, "第%s回" % int_to_cn(v)))
        report.append((v, "插入于行%d" % ln, ln))

    print("=" * 66)
    print("处理结果")
    print("=" * 66)
    for v, st, ln in report:
        print("  第%2d回  %-24s %s" % (v, st, ("行%s" % ln) if ln else ""))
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

    # 校验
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
