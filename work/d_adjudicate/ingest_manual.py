# -*- coding: utf-8 -*-
"""D-⑨：接收人工裁决导出 → 四条下游产出。

输入：work/d_adjudicate/judgment/judgment_*.tsv（工作台「导出 TSV」）
产出：
  ① work/d_pending_judged.tsv        逐条人工结论（合并去重，**后导出者优先**）
  ② work/d_pending_summary.json      分布统计（按层／按卷／按字）
  ③ work/ycy_manual_glyph_policy.tsv ★ 逐书字形政策（人工判断直接给出「这本书里该字怎么写」）
  ④ D:\文稿夹\新书\玉钏缘-校記·人工裁决.txt   **独立增补卷**（不动既有校记口径）

用法：python ingest_manual.py [--dir work/d_adjudicate/judgment]
"""
import os, re, sys, csv, json, glob, argparse, collections, opencc

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
PACK = os.path.join(BASE, "work", "d_adjudicate")
JUD = os.path.join(PACK, "judgment")
ITEMS = os.path.join(PACK, "items.tsv")
OUT_JUDGED = os.path.join(BASE, "work", "d_pending_judged.tsv")
OUT_SUM = os.path.join(BASE, "work", "d_pending_summary.json")
OUT_POLICY = os.path.join(BASE, "work", "ycy_manual_glyph_policy.tsv")
OUT_VOL = r"D:\文稿夹\新书\玉钏缘-校記·人工裁决.txt"
LLM_FULL = os.path.join(PACK, "llm_runs", "FULL_glm-5.3-flash_zoom_v3.tsv")
HAN = re.compile(r"[\u4e00-\u9fff]")
cc = opencc.OpenCC("s2t")
DELTA0 = 10          # 校记刻第N字 → 正文汉字流索引 = N + DELTA0 - 1


def load_items():
    d = {}
    with open(ITEMS, encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            d[int(r["id"])] = r
    return d


def load_judgments(files):
    """合并；同一 id 后导出的优先（ts 大者胜）。"""
    best = {}
    for fp in files:
        with open(fp, encoding="utf-8-sig") as f:
            for r in csv.DictReader(f, delimiter="\t"):
                if "item_id" not in r or not r.get("choice"):
                    continue
                try:
                    iid = int(r["item_id"])
                except ValueError:
                    continue
                ts = int(r.get("ts") or 0)
                if iid not in best or ts >= best[iid]["_ts"]:
                    r["_ts"] = ts
                    r["_file"] = os.path.basename(fp)
                    best[iid] = r
    return best


def build_kj_index():
    """校记：刻第N字 → (刻字, 整理字, 刻本侧上下文, 整行)"""
    p = r"D:\文稿夹\新书\玉钏缘-校記（雙源對校）.txt"
    kj = {}
    rx = re.compile(r"^刻第(\d+)字\u3000「(.+?)」↔整理本「(.+?)」.*?刻…(.*?)…\s*整…")
    for ln in open(p, encoding="utf-8"):
        s = ln.strip()
        m = rx.match(s)
        if m:
            kj[int(m.group(1))] = (m.group(2), m.group(3), m.group(4), s)
    return kj


def join_to_kaoji(items, J, kj):
    """裁决包 item → 校记「刻第N字」。

    连接键：① 校记条目的**刻本侧上下文** ⊂ 裁决包的 ctx_k；
            ② 刻字匹配（校记侧已繁体化，故同时比对 s2t(dc)）；
            ③ 整理字相同。
    多候选时，取上下文在 ctx_k 中位置最接近目标的那一个。
    """
    # 预索引：按上下文分组
    by_ctx = collections.defaultdict(list)
    for N, (a, b, ctx, line) in kj.items():
        if ctx:
            by_ctx[ctx].append(N)
    id2N = {}
    stats = collections.Counter()
    for iid, r in J.items():
        it = items.get(iid)
        if not it:
            continue
        ck = it.get("ctx_k", "")
        dc = it.get("dc", "")
        nc = it.get("nc", "")
        dc_t = cc.convert(dc)
        cands = []
        for ctx, Ns in by_ctx.items():
            pos = ck.find(ctx)
            if pos < 0:
                continue
            for N in Ns:
                a, b = kj[N][0], kj[N][1]
                if (a == dc or a == dc_t) and (b == nc or b == ""):
                    cands.append((abs(pos), N))
        if cands:
            cands.sort()
            id2N[iid] = cands[0][1]
            stats["定位成功"] += 1
        else:
            # 兜底：只按 (刻字, 整理字) 内容连接，取唯一者
            c2 = [N for N, (a, b, c, l) in kj.items()
                  if (a == dc or a == dc_t) and b == nc]
            if len(c2) == 1:
                id2N[iid] = c2[0]
                stats["内容连接(唯一)"] += 1
            else:
                stats["未定位"] += 1
    return id2N, stats


def build_body_stream():
    """繁体化**前**的原件正文汉字流（裁决包的 ctx 是当时的字形）。"""
    p = os.path.join(BASE, "work", "delivered_backup_20261123_d76",
                     "玉釧緣-機械校對版.txt")
    s = open(p, encoding="utf-8").read()
    return "".join(m.group(0) for m in HAN.finditer(s))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=JUD)
    a = ap.parse_args()
    files = sorted(glob.glob(os.path.join(a.dir, "*.tsv")))
    if not files:
        print("★ 没有输入文件（工作台点「导出 TSV」后把文件放进 %s）" % a.dir)
        return 2
    print("读入 %d 份表" % len(files))
    items = load_items()
    J = load_judgments(files)
    print("人工结论 %d 条（来自 %d 份文件）" % (len(J), len(files)))

    # ── ① 合并输出 ──
    with open(OUT_JUDGED, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["item_id", "tier", "juan", "rec_pos", "dc", "nc",
                    "choice", "choice_cn", "note", "ts", "src_file"])
        CN = {"A": "刻本為正（整訛刻正）", "B": "整理本為正（刻訛整正）",
              "U": "存疑（字形不可判）"}
        for iid in sorted(J):
            r = J[iid]
            w.writerow([iid, r.get("tier", ""), r.get("juan", ""),
                        r.get("rec_pos", ""), r.get("dc", ""), r.get("nc", ""),
                        r["choice"], CN.get(r["choice"], r["choice"]),
                        (r.get("note") or "").replace("\t", " "),
                        r.get("ts", ""), r.get("_file", "")])

    # ── ② 统计 ──
    dist = collections.Counter(r["choice"] for r in J.values())
    by_juan = collections.defaultdict(collections.Counter)
    for iid, r in J.items():
        by_juan[r.get("juan", "")][r["choice"]] += 1
    # 与 LLM 初判的一致率（LLM 有效结果 3,791 条）
    llm = {}
    if os.path.exists(LLM_FULL):
        with open(LLM_FULL, encoding="utf-8") as f:
            for r in csv.DictReader(f, delimiter="\t"):
                if r.get("answer") in ("A", "B", "U"):
                    llm[int(r["id"])] = r
    both = [i for i in J if i in llm]
    agree = sum(1 for i in both if llm[i]["answer"] == J[i]["choice"])
    cm = collections.Counter((J[i]["choice"], llm[i]["answer"]) for i in both)
    # LLM 读出的字 vs 人工刻本侧字
    read_same = sum(1 for i in both
                    if llm[i].get("read") and llm[i]["read"] == items.get(i, {}).get("dc"))
    # ③ 逐书字形政策：歧义字上人工的倾向
    AMBIG = set()
    pj = os.path.join(BASE, "work", "valid_trad_ambig.json")
    if os.path.exists(pj):
        AMBIG = set(json.load(open(pj, encoding="utf-8")))
    pol = collections.defaultdict(collections.Counter)
    for iid, r in J.items():
        it = items.get(iid)
        if not it:
            continue
        dc = it["dc"]
        if cc.convert(dc) != dc:
            pol[dc][r["choice"]] += 1

    summary = {
        "n_judged": len(J), "dist": dict(dist),
        "by_juan": {k: dict(v) for k, v in sorted(by_juan.items())},
        "llm_overlap": len(both),
        "llm_agree": agree,
        "llm_agree_rate": round(100.0 * agree / max(1, len(both)), 2),
        "llm_confusion": {"人%s/机%s" % k: v for k, v in sorted(cm.items())},
        "llm_read_equals_dc": read_same,
        "files": [os.path.basename(f) for f in files],
    }
    json.dump(summary, open(OUT_SUM, "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    print("\n── 人工判断分布 ──")
    for k in ("A", "B", "U"):
        print("   %s %-22s %6d (%.1f%%)" % (k, {"A": "刻本為正", "B": "整理本為正",
                                          "U": "存疑"}[k],
                                          dist.get(k, 0), 100 * dist.get(k, 0) / max(1, len(J))))
    print("\n── 与 LLM 初判对照（金标准＝人工）──")
    print("   重叠 %d 条｜一致 %d = %.1f%%" % (len(both), agree,
                                          100 * agree / max(1, len(both))))
    for k in ("A", "B", "U"):
        print("   人%s：机A=%-4d 机B=%-4d 机U=%-4d"
              % (k, cm[(k, "A")], cm[(k, "B")], cm[(k, "U")]))
    print("   LLM 读出的字 == 刻本侧 dc：%d/%d" % (read_same, len(both)))

    # ── ③ 逐书字形政策 ──
    with open(OUT_POLICY, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["刻本侧字形", "s2t会改成", "人工判刻本為正", "人工判整理本為正",
                    "人工判存疑", "本书倾向", "建议"])
        for x, c in sorted(pol.items(), key=lambda kv: -sum(kv[1].values())):
            a, b, u = c["A"], c["B"], c["U"]
            tot = a + b + u
            if a + b == 0:
                lean = "存疑为主"
            elif a >= b * 1.5:
                lean = "刻本原形（俗寫/異體）"
            elif b >= a * 1.5:
                lean = "整理本正字"
            else:
                lean = "两可"
            w.writerow([x, cc.convert(x), a, b, u, lean,
                        {"刻本原形（俗寫/異體）": "保留刻本原字形，不还原",
                         "整理本正字": "按整理本正字还原",
                         "存疑为主": "须看图",
                         "两可": "须看图"}[lean]])
    print("\n── 逐书字形政策（歧义字）──")
    for x, c in sorted(pol.items(), key=lambda kv: -sum(kv[1].values()))[:16]:
        print("   %s→%s  刻本為正 %-4d 整理本為正 %-4d 存疑 %-3d"
              % (x, cc.convert(x), c["A"], c["B"], c["U"]))
    print("   写出", OUT_POLICY)

    # ── ④ 独立增补卷 ──
    kj = build_kj_index()
    id2N, jstats = join_to_kaoji(items, J, kj)
    print("\n── 回填校记 ──")
    print("   可定位到校记条目：%d/%d（%s）"
          % (len(id2N), len(J),
             "、".join("%s %d" % (k, v) for k, v in jstats.items())))

    lines = ["《玉钏缘》校記 · 人工裁决增補卷",
             "=" * 74,
             "",
             "【性質】",
             "\u3000· 本卷是**人工逐字判讀**的結論，與《玉钏缘-校記（雙源對校）》**並列而不相斥**：",
             "\u3000\u3000主校記按 D-⑥ 口徑（異文只判字義；刻本侧以扫描件实际字形为准）；",
             "\u3000\u3000本卷記的是**人工看圖判定的結果**，供覆核與抽換參考；",
             "\u3000· 判定三態：A＝刻本此處為正（整訛刻正）／B＝整理本為正（刻訛整正）",
             "\u3000\u3000／U＝存疑（字形不可判，須回看原圖）；",
             "\u3000· 凡主校記中标 ⚠（刻本侧為 OCR 誤識簡體，字形待核）者，",
             "\u3000\u3000本卷給出的人工判定**優先於**該 ⚠ 標記。",
             "",
             "【統計】",
             "\u3000· 已判 %d 條：刻本為正 %d／整理本為正 %d／存疑 %d"
             % (len(J), dist.get("A", 0), dist.get("B", 0), dist.get("U", 0)),
             "\u3000· 其中可與主校記條目對位的 %d 條（按刻本流字序定位）" % len(id2N),
             "",
             "-" * 74, ""]
    for iid in sorted(J, key=lambda i: id2N.get(i, 10 ** 9)):
        r = J[iid]
        it = items.get(iid, {})
        N = id2N.get(iid)
        where = ("刻第%d字" % N) if N else ("卷%s·裁决包#%s" % (r.get("juan", "?"), iid))
        cn = {"A": "刻本為正（整訛刻正）", "B": "整理本為正（刻訛整正）",
              "U": "存疑（字形不可判）"}[r["choice"]]
        note = (r.get("note") or "").strip()
        lines.append("%-10s　「%s」↔整理本「%s」　→ %s%s"
                     % (where, it.get("dc", "?"), it.get("nc", "?"), cn,
                        ("　〔" + note + "〕") if note else ""))
    open(OUT_VOL, "w", encoding="utf-8", newline="").write("\n".join(lines) + "\n")
    print("   写出", OUT_VOL, "（%d 条）" % len(J))

    print("\n写出", OUT_JUDGED)
    print("写出", OUT_SUM)
    return 0


if __name__ == "__main__":
    sys.exit(main())
