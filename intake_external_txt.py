# -*- coding: utf-8 -*-
"""外部高质量 OCR txt 的**接收入口**。

用户会把「算法 OCR 得到的 txt」放进 `D:\\文稿夹\\新书`（或其子目录）。
本脚本负责：
1. **自动发现**候选文件（排除我们自己产出的成品，避免自比）
2. 对每个候选，估算它与影印本底稿的**同源性**
   （字级一致率；同源则只是「换了个 OCR 引擎」，不同源则需版本对齐）
3. 报告差异率与分歧样例，供判断融合策略

用法：
    python intake_external_txt.py                 # 扫描并报告
    python intake_external_txt.py --file X.txt    # 指定文件
    python intake_external_txt.py --file X.txt --fuse --out Y.txt
"""
import os, sys, io, re, json, argparse, collections

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
import paths
from zhconv import to_simplified

HAN = re.compile(r"[㐀-䶿一-鿿]")

# 我们自己产出的文件（排除）
OURS = [
    "繡像筆生花-機械校對版.txt",
    "繡像筆生花-全文整理.txt",
    "繡像筆生花-校对参照版.txt",
    "天雨花-機械校對版.txt",
]

# 底稿（影印本 OCR 原始 unit 流），作为同源性基准
BASE_JSON = os.path.join(BASE, "work", "book_base.json")


def load_han(path):
    t = io.open(path, encoding="utf-8", errors="ignore").read()
    return "".join(HAN.findall(to_simplified(t)))


def base_stream():
    if not os.path.exists(BASE_JSON):
        return None
    d = json.load(open(BASE_JSON, encoding="utf-8"))
    s = []
    for pg in d["pages"]:
        for u in pg["u"]:
            s.extend(HAN.findall(u))
    return "".join(s)


def lcs_len(a, b):
    """分块 LCS：用 4 字符片段哈希做**稀疏锚点计数**（O(n) 级别，快）。
    锚点命中率可作为一致率的良好代理。"""
    if not a or not b:
        return 0
    K = 6
    if len(a) < K or len(b) < K:
        return 0
    idx = collections.defaultdict(list)
    for i in range(len(b) - K + 1):
        idx[b[i:i + K]].append(i)
    hits = 0
    used = set()
    for i in range(len(a) - K + 1):
        frag = a[i:i + K]
        lst = idx.get(frag)
        if not lst:
            continue
            for j in lst:
                if j not in used and abs(j - i) < 40:
                    used.add(j)
                    hits += 1
                    break
    return hits * K      # 折算成「匹配的字符数」


def sample_diff(ext, base, n=8):
    """抽样给出分歧处文本。"""
    out = []
    BLK, STEP = 1200, 800
    for s in range(0, min(len(ext), 60000), STEP):
        w = ext[s:s + BLK]
        if len(w) < 300:
            break
        lo = max(0, int(s * 0.9) - 2000)
        hi = min(len(base), int(s * 1.1) + 2000)
        best = None
        for bs in range(lo, hi, 400):
            l = lcs_len(w, base[bs:bs + BLK + 200])
            if best is None or l > best[0]:
                best = (l, bs)
        l, bs = best
        if l / max(1, len(w)) > 0.95:
            continue
        aw = base[bs:bs + len(w)]
        i = 0
        while i < min(len(w), len(aw)) and w[i] == aw[i]:
            i += 1
        out.append((s + i, ext[max(0, i - 12):i + 12], aw[max(0, i - 12):i + 12]))
        if len(out) >= n:
            break
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", default=None, help="指定外部 txt（不给则自动扫描）")
    ap.add_argument("--fuse", action="store_true", help="执行融合产出")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    ours_path = paths.find("繡像筆生花-機械校對版.txt")
    base = base_stream()
    if base is None:
        raise SystemExit("缺少底稿 work/book_base.json")
    print("底稿（影印本 OCR）汉字 %d" % len(base))
    print()

    targets = []
    if args.file:
        targets.append(args.file)
    else:
        for d, p in paths.books():
            for f in sorted(os.listdir(p)):
                if f.lower().endswith(".txt") and f not in OURS:
                    fp = os.path.join(p, f)
                    if os.path.getsize(fp) > 200000:      # 只看大文件
                        targets.append(fp)
        for f in sorted(os.listdir(paths.NEWBOOK)):
            fp = os.path.join(paths.NEWBOOK, f)
            if (os.path.isfile(fp) and f.lower().endswith(".txt")
                    and f not in OURS and os.path.getsize(fp) > 200000):
                targets.append(fp)

    if not targets:
        print("未发现候选外部 txt。")
        print("请把文件放进 %s 或其子目录后重试。" % paths.NEWBOOK)
        return

    print("发现 %d 个候选:" % len(targets))
    for t in targets:
        print("   %s" % t)

    for t in targets:
        print()
        print("=" * 70)
        print("分析: %s" % os.path.basename(t))
        print("=" * 70)
        ext = load_han(t)
        print("  汉字 %d" % len(ext))
        # 与底稿的同源率（抽样前 6 万字）
        w = ext[:60000]
        bl = 12000
        l = lcs_len(w[:bl], base[:bl * 2])
        print("  与底稿的 LCS 一致率(前12000字) %.2f%%" % (100.0 * l / max(1, len(w[:bl]))))
        # 全文分块一致率
        tot = 0
        lcs_tot = 0
        for s in range(0, min(len(ext), 200000), 8000):
            ww = ext[s:s + 8000]
            if len(ww) < 500:
                break
            lo = max(0, int(s * 0.9) - 3000)
            hi = min(len(base), int(s * 1.1) + 3000)
            best = 0
            for bs in range(lo, hi, 1000):
                ll = lcs_len(ww, base[bs:bs + 9000])
                if ll > best:
                    best = ll
            lcs_tot += best
            tot += len(ww)
        rate = lcs_tot / max(1, tot)
        print("  与底稿的全文一致率(抽样20万字) %.2f%%  => 差异率 %.2f%%"
              % (rate * 100, (1 - rate) * 100))
        if rate > 0.97:
            print("  判定: **同源**（同版影印本，仅 OCR 引擎不同）-> 可直接融合")
        elif rate > 0.80:
            print("  判定: **基本同源**（可能有少量异文）-> 可融合，需人工抽查")
        else:
            print("  判定: **不同源**（底本有别）-> 需先做版本对齐，不能直接融合")
        print()
        print("  分歧样例:")
        for pos, e, b in sample_diff(ext, base):
            print("    外部: …%s…" % e)
            print("    底稿: …%s…" % b)
            print()

    if args.fuse:
        if not args.file or not args.out:
            raise SystemExit("融合需要 --file 与 --out")
        import subprocess
        cmd = [sys.executable, os.path.join(BASE, "fuse_sources.py"),
               "--external", args.file, "--mode", "align", "--out", args.out]
        print()
        print("执行融合:", " ".join(cmd))
        subprocess.run(cmd)


if __name__ == "__main__":
    main()
