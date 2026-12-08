# -*- coding: utf-8 -*-
"""D-⑥：LLM 判读费用测算。

数据源：work/d_adjudicate/llm_runs/*.tsv（实测单次积分、token、一致率）
输出：各模型 × 各规模 的 积分 与 元 估算

积分 → 元 换算（个人版三档 + 加量包，来自官网/官方说明）：
  标准版 连续包月 70 元 = 4000 积分 → 0.0175 元/积分
  高级版 连续包月 140 元 = 9000 积分 → 0.0156 元/积分
  加量包 50 元 = 1000 积分 → 0.0500 元/积分（散买最贵）
"""
import os, csv, glob, json, collections

BASE = r"D:\Program Files\WorkBuddy\bshtmp"
RUNS = os.path.join(BASE, "work", "d_adjudicate", "llm_runs")

# 模型目录里的倍率（来自 llm_list_models）
MULT = {
    "glm-5.3-flash": 0.08, "space-bunny": 0.08, "minimax-m3.1-flash": 0.08,
    "deepseek-v4.1-flash": 0.11, "hy4std": 0.29, "fast-model": 0.15,
    "mimo-v2.6-pro": 0.13, "balanced-model": 0.50, "deep-model": 1.00,
    "hy4flash": 0.03, "hy4flash-free": 0.00, "glm-5.2": 0.79,
    "kimi-k2.5": 0.45, "kimi-k3-1": 1.62,
}
RATE = {"标准版订阅": 0.0175, "高级版订阅": 0.0156, "加量包": 0.0500}

SCOPES = [
    ("人工裁决包全量", 22012),
    ("　├ P 批（待判）", 20812),
    ("　├ R 批（抽样）", 1000),
    ("　└ C 批（校准）", 200),
    ("校记「刻本侧字形不可信」", 32526),
    ("D-② 候选集全量", 96109),
    ("《玉钏缘》校记全部异文", 166125),
]


def load_runs():
    runs = {}
    for p in sorted(glob.glob(os.path.join(RUNS, "*.tsv"))):
        tag = os.path.basename(p)[:-4]
        rows = list(csv.DictReader(open(p, encoding="utf-8"), delimiter="\t"))
        ok = [r for r in rows if r.get("answer")]
        if not ok:
            continue
        sc = [r for r in ok if r.get("match") in ("0", "1")]
        agree = sum(1 for r in sc if r["match"] == "1")
        cred = [float(r["credit"]) for r in ok if r.get("credit")]
        pt = [int(r["prompt_tokens"]) for r in ok if r.get("prompt_tokens")]
        ct = [int(r["completion_tokens"]) for r in ok if r.get("completion_tokens")]
        runs[tag] = {
            "n": len(ok),
            "agree": agree, "nscore": len(sc),
            "acc": 100.0 * agree / max(1, len(sc)),
            "credit": sum(cred), "per": sum(cred) / max(1, len(ok)),
            "pin": sum(pt) / max(1, len(pt)), "pout": sum(ct) / max(1, len(ct)),
            "ms": sum(int(r["ms"] or 0) for r in ok) / len(ok),
        }
    return runs


def main():
    runs = load_runs()
    if not runs:
        print("没有实测数据")
        return
    order = sorted(runs.items(), key=lambda kv: -kv[1]["acc"])
    print("=" * 108)
    print("★ 实测标定（138 条：我的判定作参考真值；注意我的判定本身也非金标准）")
    print("=" * 108)
    print("%-26s %-7s %-9s %-11s %-9s %-9s %-8s %s"
          % ("运行", "倍率", "一致率", "积分/次", "输入tok", "输出tok", "耗时ms", "输出分布"))
    for tag, d in order:
        model = tag.split("_")[0]
        m = MULT.get(model)
        print("%-26s %-7s %-8.1f%% %-11.5f %-9.0f %-9.0f %-8.0f %d条"
              % (tag, ("x%.2f" % m) if m is not None else "-",
                 d["acc"], d["per"], d["pin"], d["pout"], d["ms"], d["n"]))

    print()
    print("=" * 108)
    print("★ 全量费用估算（按各模型实测单次积分）")
    print("=" * 108)
    best = None
    for tag, d in order:
        if best is None or (d["per"], -d["acc"]) < (best[1]["per"], -best[1]["acc"]):
            best = (tag, d)
    for tag, d in order:
        model = tag.split("_")[0]
        print("\n── %s（倍率 x%s｜一致率 %.1f%%｜单次 %.5f 积分）"
              % (tag, MULT.get(model, "?"), d["acc"], d["per"]))
        print("   %-32s %12s %10s %10s %10s"
              % ("规模", "积分", "元(标准版)", "元(高级版)", "元(加量包)"))
        for name, cnt in SCOPES:
            cr = d["per"] * cnt
            print("   %-32s %12.1f %10.2f %10.2f %10.2f"
                  % (name, cr, cr * RATE["标准版订阅"], cr * RATE["高级版订阅"],
                     cr * RATE["加量包"]))

    print()
    print("=" * 108)
    print("★ 吞吐与工时（按实测耗时 × 并发 6）")
    print("=" * 108)
    print("%-26s %-10s %-14s %-14s" % ("运行", "单次耗时", "22,012 条耗时", "136,109 条耗时"))
    for tag, d in order:
        t1 = d["per"] and (22012 * d["ms"] / 1000.0 / 6)
        t2 = (136109 * d["ms"] / 1000.0 / 6)
        print("%-26s %-10.0f %-14s %-14s"
              % (tag, d["ms"], fmt_h(t1), fmt_h(t2)))

    json.dump({"runs": runs, "mult": MULT, "rate": RATE},
              open(os.path.join(BASE, "work", "d_adjudicate", "llm_cost.json"), "w",
                   encoding="utf-8"), ensure_ascii=False, indent=1)
    print("\n写出 work/d_adjudicate/llm_cost.json")


def fmt_h(sec):
    sec = float(sec)
    if sec < 60:
        return "%.0f 秒" % sec
    if sec < 3600:
        return "%.1f 分" % (sec / 60)
    return "%.1f 小时" % (sec / 3600)


if __name__ == "__main__":
    main()
