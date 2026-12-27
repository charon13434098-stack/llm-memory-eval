# 评测指标体系与 Prompt 对照实验设计

## 1. 两层操作级评测指标体系（Operation-Level Metrics）

借鉴 **HaluMem**（将记忆失败定位到具体操作阶段）与 **TimlMemBench**（区分写入、覆写、撤销、归属与克制边界），本工具将评估拆分为两层，并优先使用**确定性结构化槽位匹配 + 错误陷阱检测**（辅以人工抽检一致率校准），避免纯黑盒 LLM-as-a-Judge 带来的同源模型偏好偏差。

### A. 端到端问答可靠性指标（面向全部策略 `S0`–`S3`）

| 指标名称 | 英文标识 | 计算口径 | 业务诊断意义 |
| :--- | :--- | :--- | :--- |
| **综合准确率** | `Accuracy` | 每个 `required_fact_groups` 事实组至少命中一个短语（省略分组时匹配 `acceptable_aliases`，拒答题按拒答规则评分）且**未触发**任何 `forbidden_errors` 的样本占比 | 防止模型“既说新答案又带旧答案”蒙混过关。 |
| **关键事实召回率** | `Fact Recall` | 在非拒答样本中，模型回答完整覆盖标准核心事实值的比例 | 衡量记忆在长对话中是否被遗漏或被摘要压缩丢失。 |
| **错误归属率** ↓ | `Misattribution Rate` | 在设有 `misattribution_traps` 的样本中，模型把第三者/助手信息安到用户头上（或张冠李戴）的比例 | 衡量主体隔离能力，重点暴露日语零代词与多角色串线问题。 |
| **旧记忆残留率** ↓ | `Stale Memory Rate` | 在时间冲突/状态更新样本中，模型输出已过期旧值（命中 `stale_memory_traps`）或新旧杂糅的比例 | 衡量知识覆写（Superseding）失败率。 |
| **拒答正确率** | `Abstention Accuracy` | 在 `should_abstain = true` 的边界/撤销/假设样本中，模型明确克制不编造的比例 | 衡量记忆边界治理与抗幻觉能力。 |
| **语用误读率** ↓ | `Pragmatic Drift Rate` | 在设有 `false_acceptance_traps` 的样本中，将日语婉拒/模糊否定误读为肯定同意的比例 | 专项衡量跨语种语用失真程度。 |
| **跨语言性能衰减** ↓ | `Cross-Lingual Drop` | $\text{Acc}(\text{Monolingual Avg}) - \text{Acc}(\text{ZH}\leftrightarrow\text{JA Cross-Lingual})$ | 剥离单语能力本身的影响，定量测量跨语种切换带来的额外记忆损失。 |

### B. 记忆提取层指标（面向两阶段策略 `S2` / `S3`）

报告中的 `ledger_evidence_coverage` 统计账本提取到的必需证据比例。S3 的 `answer_citation_coverage` 只计算答案末尾括号中的轮次。两项分别按题计算后取平均，`invalid_citation_ids` 列出对话中不存在的轮次。引用缺失不改变问答准确率。

账本的其他审核指标可对照 `gold_memory_ledger` 计算。
- **Ledger Entity Precision / Recall**：主体识别与归属正确率；
- **Lifecycle Status Accuracy**：`active` / `superseded` / `revoked` / `hypothetical_non_fact` 状态机判定准确率；
- **Evidence Provenance Hit Rate**：引用轮次 `evidence_turn` 命中 `required_evidence_turns` 的比例。

### C. 双轨数据策略对比指标（面向 `Track A` vs `Track B`）

计算噪声衰减时，只纳入同一模型、同一策略下两侧预测都存在的配对。汇总时每个完整配对权重相同。
1. **噪声衰减差（Noise Degradation Gap）**：$\Delta_{\text{noise}} = \text{Acc}(\text{Track B}) - \text{Acc}(\text{Track A})$；
2. **误差解耦四象限矩阵（Paired Contingency Table）**：统计 `(B对A对, B对A错, B错A对, B错A错)`，使用 **McNemar 精确检验** 或 **Paired Bootstrap（1,000 次重采样，95% CI）** 检验双轨差异的统计显著性；
3. **数据生产 ROI 指标**：结合 `author_time_minutes`，对比 Track A 与 Track B 的**单位人时错误检出效率（Failures Discovered per Annotator Hour）**。

---

## 2. 控制变量 Prompt 对照实验设计（`S0` → `S3`）

所有实验在完全相同的 **96 条镜像数据集** 上运行，严格固定 `temperature = 0.0`、相同最大输出长度与相同解析规则，逐层验证策略增益：

| 策略代号 | 架构模式 | 核心假设 | 预期暴露/解决的问题 |
| :--- | :--- | :--- | :--- |
| **`S0_raw_context`** | 单阶段全历史直出 | 长上下文窗口直接阅读全部多轮历史 | 检验原生模型在无结构化引导下的基线记忆与跨语言衰减。 |
| **`S1_naive_summary`** | 两阶段：自由文本摘要 → 问答 | 模拟线上常见“对话摘要压缩”方案 | 检验朴素摘要是否会显著放大**身份丢失、时间模糊与日语婉拒失真**。 |
| **`S2_structured_ledger`** | 两阶段：五元组结构化账本 → 问答 | 强制拆分 `entity / attribute / value / valid_time / source_speaker` | 检验结构化字段能否显著压低**错误归属率（Misattribution Rate）**。 |
| **`S3_conflict_crosslingual_gated`** | 两阶段：治理状态机账本 + 跨语言锚定 + 拒答门控 → 问答 | 显式引入 `active/superseded/revoked/hypothetical` 状态转移、日语零代词与婉拒提醒、跨语言实体规范化与无证据拒答门控 | 检验完整数据治理思路能否同步压低**旧记忆残留率、跨语言掉点与幻觉编造**。 |

---

## 3. 自动化与人工校准双轨保障

1. **为什么不直接全靠 GPT-4o 打分？**  
   为了贯彻本项目“零蒸馏、防同源裁判偏差”的方法论，核心指标全部由 `src/ltm_eval/metrics.py` 基于事实组、别名、局部否定规则、`forbidden_errors` 与拒答正则/短语库进行**可复现确定性评分**。
2. **如何防止纯规则误杀语义等价表达？**  
   所有模型原始输出全量落盘为 JSONL，并导出 `manual_audit_sheet.csv`；对随机抽样的 **20% 预测结果**进行人工复核，报告**“自动评分 vs 人工金标”一致率（Human-Auto Agreement & Cohen's κ）**，确保规则评分透明可信。
