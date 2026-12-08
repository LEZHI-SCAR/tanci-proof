# LLM 通道接入指南（实测版 D-⑥）

> 最后更新：2026-11-23 20:55（D-⑥ 实测后重写）
> 完整数据见 `work/d_adjudicate/LLM_MODEL_COST_REPORT.md`
> 旧版（以「单字格裁图 + 两候选」为输入的那版）作废：那批裁图取自错误字格，
> 且对照实验证明通用 OCR 读清刻本单字成功率本就很低（随机普通字 39.7%）。

---

## 0. 当前状态：**已打通、已实测，不需要你再做任何接入动作**

| 项 | 值 |
|---|---|
| 应用 | `wbapp_DboLCdhyWu1NDS46DWxO56`（古籍校字） |
| endpoint | `https://ycy-adjudicator.app.workbuddy.host` |
| 配置 | `work/llm_conf.json`（已填实） |
| 运行器 | `work/d_llm_app/run_calib.mjs` |
| 标定 | 8 次 × 138 条，0 失败 |
| 日志 | `logs/d_llm_calib*.log` |

---

## 一、怎么跑

```bash
cd "D:/Program Files/WorkBuddy/bshtmp/work/d_llm_app"

# 标定（138 条，与我此前判定对比）
node run_calib.mjs --model glm-5.3-flash --variant zoom --prompt v2 --conc 6

# 指定条目
node run_calib.mjs --model glm-5.3-flash --ids 1,2,3 --variant zoom

# 输出：work/d_adjudicate/llm_runs/<model>_<variant>[_v3].tsv
#   列：id tier juan dc nc truth answer read match credit prompt_tokens
#       completion_tokens ms err raw
```

**参数**：`--model`（模型 id）、`--variant`（`zoom`/`strip`/`both`，默认 zoom）、
`--prompt`（`v2`/`v3`/`v4`，默认 v2）、`--ids`、`--n`、`--conc`（默认 6）。

---

## 二、选哪个模型（实测，别猜）

| 场景 | 选 | 倍率 | 一致率 | 积分/次 |
|---|---|---|---|---|
| **默认** | **`glm-5.3-flash`** | x0.08 | **62.3%** | **0.01043** |
| 想要输出更干净 | `deepseek-v4.1-flash` | x0.11 | 61.6% | 0.01993 |
| 已开通免费档 | `hy4flash-free` | **x0.00** | 待实测 | — |
| **不要用** | `hy4std`(Hy4)、`kimi-k3-1` | x0.29~1.62 | — | **2.55** |

**两条硬规则**：

1. **成本由「输出推理 token」决定，不由倍率决定**——同 x0.08 的三个模型因输出 18 vs 268/297 token，
   积分差 5 倍。判读只需输出一个字母 ⇒ **选不啰嗦的模型**。
2. **旗舰模型别用在这类任务上**：Hy4 单次 214 秒、7,537 输出 token；
   22,012 条 = 56,131 积分 ≈ **982 元 / 80 小时**（vs 推荐档 230 积分 / 3 小时）。

---

## 三、怎么估钱

```bash
"D:/Python/Python314/python.exe" work/d_adjudicate/cost_estimate.py
```

积分→元（个人版）：标准版 70 元/4000 积分 = 0.0175；高级版 140/9000 = 0.0156；加量包 50/1000 = 0.05。

**22,012 条全量 ≈ 230 积分 ≈ 4 元（订阅折算）/ 11.5 元（加量包），机时 3 小时。**

---

## 四、三条实测出来的使用纪律

1. **「给两个候选」这个框架是必需的**（v2 62.3% vs v4「只让模型读字」39.9%）。
   候选把模型的读字范围约束住了。
2. **模型输出必须先 `opencc s2t` 规范化再比对**。模型爱用简体作答（纱/监/开/韩/与/门/陈），
   不规范化会大量误判成「与两个候选都不符」。
3. **证据图别给太多上下文**：zoom（目标上下各 2 格 + 红框）最优且最省；
   strip（±5.5 格）57.2%、both 54.3% ⇒ **上下文越多越差**。

---

## 五、定位：**筛子，不是裁判**

一致率 62% ⇒ **LLM 结论不得直接写进校记**。它的工程价值是：

- **自动分流**：模型答 U 的条目（11.6%）自动进人工队列；
- **筛分歧**：只把「与人工不一致」的子集给人看，人力从 22,012 压到约 8,000 条以内；
- **v3 的副产品**：`--prompt v3` 让模型额外输出「它读到的那个字」
  ⇒ 直接产出**逐书俗字表**原料（用户明确要的东西）。

---

## 六、还需要用户做的事（可选，但很值）

在 WorkBuddy 控制台为该应用开通以下模型的调用权限（目前报 `model_not_granted`）：

| 模型 | 倍率 | 开通后 |
|---|---|---|
| `hy4flash-free` | **x0.00** | 全量 22,012 条模型费 = **0 积分**（只花机时） |
| `hy4flash` | x0.03 | 约 69 积分 |

开通后告诉我，我重跑 138 条标定验证准确率，达标就切过去。

---

## 七、已知的坑

- `model_not_granted`：模型在目录里但本应用未授权 → 控制台开通。
- `request_invalid_parameter`：`hy4-preview-x` 即使授权也会报错（参数形态不兼容），暂不用。
- HTTP 502：偶发；运行器内置 3 次重试（138 条实测 0 失败）。
- `usage.credit` 是**本次调用消耗的积分**，是最可靠的计费信号；模型目录里的 `credits` 只是显示文本，
  **不是账单**。
- SDK 不提供「用量/配额/账单」查询接口——查总账要去 WorkBuddy 控制台。
