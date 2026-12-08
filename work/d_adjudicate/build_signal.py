"""
D-⑫：把散落在多个运行文件里的机器信号，汇总成每条裁决项的「可疑度评分」

设计依据（全部来自实测，不是拍脑袋）：
  ① 模型 read 出的字 ≡ nc（读对了）  → 精确率 88~92%  ⇒ 低可疑
  ② 模型 read 出的字 ≡ dc（把繁体读成简体）→ 精确率仅 30%  ⇒ 高可疑
  ③ 模型 read 出的字是「第三字」（与两侧候选都不像）→ 高可疑
  ④ 多个模型读出的字互相不一致 → 高可疑
  ⑤ 模型答 U（读不准而弃权）→ 中高可疑
  ⑥ dc 是歧义字（繁体形在繁体书中通行≥2%）→ 高可疑（D-⑨）
  ⑦ dc 是简体形态（OCR 误识风险）→ 中可疑
  ⑧ 模型判 A（你的判定里 A 只占 14%，模型偏 A 更可疑）→ 略增可疑

输出：
  work/d_adjudicate/signal.tsv     —— 每条：id / n_models / read 汇总 / 各因子 / 总分
  work/d_adjudicate/signal.js      —— 工作台用的 JS
"""
import os, csv, glob, json, re, collections
import opencc

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
PACK = os.path.join(BASE, "work", "d_adjudicate")
RUNS = os.path.join(PACK, "llm_runs")
cc = opencc.OpenCC("s2t")
HAN = re.compile(r"[\u4e00-\u9fff]")

sys_path = os.path.join(PACK, "..")
import sys
sys.path.insert(0, os.path.join(BASE, "work", "d_adjudicate"))
import ambig_rule
AMBIG, _ratio = ambig_rule.build_ambig()


def rawread(t):
    if not t:
        return ""
    m = HAN.findall(str(t).strip())
    return m[0] if m else ("?" if "?" in str(t) else "")


def load_items():
    d = {}
    with open(os.path.join(PACK, "items.tsv"), encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            d[int(r["id"])] = r
    return d


def collect_runs():
    """收集所有 (model, prompt) 的 (id → answer, read)"""
    out = {}
    for f in sorted(glob.glob(os.path.join(RUNS, "*.tsv"))):
        base = os.path.basename(f)[:-4]
        try:
            rows = list(csv.DictReader(open(f, encoding="utf-8"), delimiter="\t"))
        except Exception:
            continue
        d = {}
        for r in rows:
            rd = r.get("read") or rawread(r.get("raw", ""))
            ans = r.get("answer") or ""
            if not rd and not ans:
                continue
            d[int(r["id"])] = (ans, rd)
        if d:
            out[base] = d
    return out


MODEL_SHORT = {
    "FULL_glm-5.3-flash_zoom_v3": "GLM",
    "USER_glm-5.3-flash_zoom_v5": "GLM",
    "USER_glm-5.3-flash_zoom_v6": "GLM",
    "USER_glm-5.3-flash_zoom_v8": "GLM",
    "USER_glm-5.3-flash_zoom_v9": "GLM",
    "USER_glm-5.3-flash_hi_v7": "GLM",
    "USER_glm-5.3-flash_zoom": "GLM",
    "USER_hy4std_zoom": "HY4",
    "USER_hy4std_strip": "HY4",
    "USER_hy4std_zoom_v3": "HY4",
    "USER_hy4std_zoom_v5": "HY4",
    "USER_hy4std_zoom_v8": "HY4",
    "USER_deepseek-v4.1-flash_zoom_v5": "DS",
    "USER_minimax-m3.1-flash_zoom_v5": "MM",
    "USER_space-bunny_zoom_v5": "SB",
    "glm-5.3-flash_zoom_v3": "GLM",
    "glm-5.3-flash_zoom_v4": "GLM",
    "deepseek-v4.1-flash_zoom_v3": "DS",
    "hy4std_zoom": "HY4",
}


def _dedup_reads(ev):
    """同一模型多个 prompt 的读字去重：只保留该模型读到的不同字"""
    by_model = collections.OrderedDict()
    for n, rd in sorted(ev):
        m = MODEL_SHORT.get(n, n[:8])
        by_model.setdefault(m, [])
        if rd not in by_model[m]:
            by_model[m].append(rd)
    return [(m, "／".join(v)) for m, v in by_model.items()]


def main():
    items = load_items()
    runs = collect_runs()
    print("数据源 %d 个：" % len(runs))
    for k, v in sorted(runs.items(), key=lambda kv: -len(kv[1])):
        print("   %-46s %5d 条" % (k[:46], len(v)))

    # ── 汇总每个 id 的机器证据 ──
    # 只取「有 read」的运行作为读字证据；答案也收
    reads = collections.defaultdict(list)     # id → [(model_prompt, read)]
    answers = collections.defaultdict(list)   # id → [(model_prompt, answer)]
    for name, d in runs.items():
        for iid, (ans, rd) in d.items():
            if rd and rd != "?":
                reads[iid].append((name, rd))
            if ans in ("A", "B", "U"):
                answers[iid].append((name, ans))

    print("\n有读字证据的条目：%d ／ %d" % (len(reads), len(items)))

    rows = []
    for iid, it in items.items():
        dc, nc = it["dc"], it["nc"]
        t_dc = cc.convert(dc)
        t_nc = cc.convert(nc)

        ev = reads.get(iid, [])
        ans_ev = answers.get(iid, [])

        n_models = len({n for n, _ in ev})
        # 读字分类
        cat = "none"
        read_set = set()
        for _, rd in ev:
            if rd == dc or t_dc == rd:
                read_set.add("dc")
            elif rd == nc or t_nc == rd:
                read_set.add("nc")
            else:
                read_set.add("third")
        if read_set == {"dc"}:
            cat = "dc"
        elif read_set == {"nc"}:
            cat = "nc"
        elif read_set == {"third"}:
            cat = "third"
        elif len(read_set) > 1:
            cat = "mixed"
        elif read_set:
            cat = "mixed"

        # ── 打分（权重由 verify_signal.py 的分层实测反推，见下）──
        #   实测（用用户人工判定作标签，n=748）：
        #     模型答 A ⇒ 与用户不一致 84.1%   ← A 判定几乎不可信
        #     模型答 B ⇒ 与用户不一致 22.1%   ← B 判定相对可靠
        #     read≡nc ⇒ 错 25%｜read≡dc ⇒ 错 81.5%｜read≡third ⇒ 错 75%
        score = 0
        why = []
        # (1) 模型答案（★ 最强信号，先判它）
        #   实测（n=748，用户判定作标签）：
        #     模型答A ⇒ 与用户不一致 84.1%（473 条里错 398）⇒ 几乎是反向指标
        #     模型答B ⇒ 与用户不一致 22.1%（262 条里错 58）  ⇒ 相对可靠
        #     模型答U ⇒ 不一致 69.2%（但只 13 条）
        #   ⇒ 「答A」本身就是最强的可疑信号，且**在 A 子集内部再按 read 细分没有增益**
        #     （read=dc 错率80%、read=mixed 错率82%，几乎一样）
        ans_set = set(a for _, a in ans_ev)
        ans_w = 0
        if "A" in ans_set:
            ans_w += 45;  why.append("★模型答A：与你判断不一致率84%(反向指标)")
        if "B" in ans_set:
            ans_w += 0;   why.append("模型答B：与你判断不一致率22%")
        if "U" in ans_set:
            ans_w += 20;  why.append("模型答U：读不准而弃权(不一致率69%)")
        score += ans_w
        # (2) 读字类别（**仅在模型没有给出答案时**才起作用，避免与 (1) 重复计分）
        if not ans_set:
            if cat == "nc":
                score += 0;   why.append("模型读对(=nc)：模型错率仅25%")
            elif cat == "dc":
                score += 30;  why.append("模型读成dc：错率81%")
            elif cat == "third":
                score += 35;  why.append("模型读出第三字：两侧候选都不对")
            elif cat == "mixed":
                score += 20;  why.append("多模型读字不一致")
            else:
                score += 10;  why.append("无机器读字证据")
        # (3) 字形风险（规则，不依赖模型）
        if dc in AMBIG:
            score += 15;  why.append("歧义字(繁体形在繁体书通行≥2%)")
        elif t_dc != dc:
            score += 8;   why.append("dc是简体形态(OCR误识风险)")
        # 置信度：多模型一致时降权
        if n_models >= 2 and cat in ("nc", "dc"):
            score -= 5

        rows.append({
            "id": iid, "juan": it["juan"], "tier": it["tier"],
            "dc": dc, "nc": nc,
            "n_models": n_models,
            "read_cat": cat,
            "reads": " ".join("%s:%s" % (MODEL_SHORT.get(n, n[:8]), rd)
                              for n, rd in _dedup_reads(ev)),
            "answers": " ".join(sorted(set(a for _, a in ans_ev))),
            "score": score,
            "why": "; ".join(why),
        })

    rows.sort(key=lambda r: (-r["score"], r["id"]))
    out_tsv = os.path.join(PACK, "signal.tsv")
    with open(out_tsv, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), delimiter="\t")
        w.writeheader()
        w.writerows(rows)
    print("\n写出", out_tsv)

    # ── JS（工作台用）──
    payload = {str(r["id"]): {"s": r["score"], "c": r["read_cat"],
                              "r": r["reads"][:60], "w": r["why"][:150],
                              "n": r["n_models"]} for r in rows}
    out_js = os.path.join(PACK, "signal.js")
    with open(out_js, "w", encoding="utf-8") as f:
        f.write("window.SIGNAL = " + json.dumps(payload, ensure_ascii=False) + ";\n")
    print("写出", out_js)

    # ── 分布 ──
    d = collections.Counter(r["score"] for r in rows)
    print("\n可疑度分布（全部 22,012 条）：")
    for s in sorted(d, reverse=True):
        print("   %3d 分：%6d 条" % (s, d[s]))
    print("\n读字类别分布：", dict(collections.Counter(r["read_cat"] for r in rows)))
    return rows


if __name__ == "__main__":
    main()
