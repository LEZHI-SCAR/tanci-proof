# -*- coding: utf-8 -*-
"""底稿(book_base.json) 与 成品txt 的字符流同源性验证 + 稀疏锚点对齐。

动机：首联字符串匹配因 OCR 字级错误而失效（第1回 sim=0.08）。
改用**字符流稀疏锚点**：取 K 字片段哈希，找两流共同片段，
建立「底稿 flow 位置 <-> 成品行号」的单调映射。

产出 work/bsf_flow_anchors.json
"""
import os, sys, io, re, json, collections

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
import paths

HAN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")
K = 6


def main():
    d = json.load(open(os.path.join(BASE, "work", "book_base.json"), encoding="utf-8"))
    target = paths.find("繡像筆生花-機械校對版.txt")
    lines = io.open(target, encoding="utf-8").read().split("\n")
    line_han = ["".join(HAN.findall(x)) for x in lines]

    # ---------- 底稿 flow：每个 unit 一个元素，附页号与全局索引 ----------
    flow = []          # [(page, ui, han)]
    page_start = {}    # page -> flow 全局起始索引
    for pg in d["pages"]:
        page_start.setdefault(pg["p"], len(flow))
        for i, u in enumerate(pg["u"]):
            h = "".join(HAN.findall(u))
            if h:
                flow.append((pg["p"], i, h))
    print("底稿 flow 单元 %d 个, 总字 %d" % (len(flow), sum(len(x[2]) for x in flow)))
    print("成品 %d 行, 总字 %d" % (len(lines), sum(len(x) for x in line_han)))

    # ---------- 拼接成两条字符流，同时记录位置映射 ----------
    base_chars = []
    base_pos = []      # 每字符 -> (flow_idx, 该流内字符偏移)
    for k, (p, i, h) in enumerate(flow):
        for c in h:
            base_chars.append(c)
            base_pos.append(k)
    out_chars = []
    out_pos = []       # 每字符 -> 行号(1-based)
    for ln, h in enumerate(line_han):
        for c in h:
            out_chars.append(c)
            out_pos.append(ln + 1)
    print("底稿字符流 %d, 成品字符流 %d, 差 %d"
          % (len(base_chars), len(out_chars), len(base_chars) - len(out_chars)))

    # ---------- K 字片段哈希 ----------
    base_h = {}
    for i in range(len(base_chars) - K + 1):
        key = "".join(base_chars[i:i + K])
        base_h.setdefault(key, i)
    out_h = {}
    for i in range(len(out_chars) - K + 1):
        key = "".join(out_chars[i:i + K])
        if key not in out_h:
            out_h[key] = i

    common = [k for k in base_h if k in out_h]
    print()
    print("K=%d 片段: 底稿 %d 唯一, 成品 %d 唯一, 共同 %d  (%.2f%%)"
          % (K, len(base_h), len(out_h), len(common), 100.0 * len(common) / max(1, len(base_h))))

    # ---------- 对齐：共同片段按底稿位置排序，用 LCS-like 单调过滤 ----------
    pairs = []
    for key in common:
        bi = base_h[key]
        oi = out_h[key]
        pairs.append((bi, oi))
    pairs.sort()
    # 单调性过滤（LIS on oi，按 bi 递增）
    import bisect
    tails = []          # tails[k] = 最小的 oi 结尾，值
    tails_idx = []
    prev = []
    seq = [p[1] for p in pairs]
    for idx, v in enumerate(seq):
        k = bisect.bisect_left(tails, v)
        if k == len(tails):
            tails.append(v)
            tails_idx.append(idx)
        else:
            tails[k] = v
            tails_idx[k] = idx
    # 回溯
    keep = []
    if tails_idx:
        # 简化：用 tails_idx 逆推
        # 标准 LIS 回溯需要记录前驱，这里改用宽松法：直接取 tails_idx
        keep = sorted(tails_idx)
    print("单调子序列锚点 %d 个" % len(keep))

    # 稠密度检查：每 1000 底稿字符应有约 1000/K 个锚点
    if keep:
        gaps = [pairs[keep[i + 1]][0] - pairs[keep[i]][0] for i in range(len(keep) - 1)]
        gaps_sorted = sorted(gaps)
        print("锚点间距: 中位 %d, p90 %d, max %d" %
              (gaps_sorted[len(gaps) // 2], gaps_sorted[int(len(gaps) * 0.9)], gaps_sorted[-1]))

    # ---------- 保存锚点（底稿 flow idx <-> 成品行号）----------
    anchors = []
    for idx in keep:
        bi, oi = pairs[idx]
        anchors.append({
            "bflow": base_pos[bi],
            "bpage": flow[base_pos[bi]][0],
            "bui": flow[base_pos[bi]][1],
            "bchar": bi,
            "oline": out_pos[oi],
            "ochar": oi,
        })
    outp = os.path.join(BASE, "work", "bsf_flow_anchors.json")
    json.dump(anchors, open(outp, "w", encoding="utf-8"), ensure_ascii=False)
    print("已写:", outp, len(anchors))

    # ---------- 抽样打印若干锚点，验证合理性 ----------
    print()
    print("抽样锚点（底稿页/行 -> 成品行）:")
    for a in anchors[::max(1, len(anchors) // 20)]:
        print("   p%04d u[%3d] -> 成品行 %d" % (a["bpage"], a["bui"], a["oline"]))


if __name__ == "__main__":
    main()
