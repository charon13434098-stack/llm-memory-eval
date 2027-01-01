# 中日双语对话记忆评测

**LLM Memory Evaluation** · Chinese and Japanese dialogue, cross-session recall and speaker attribution

模型记住了「调去大阪」，却把同事的调动算到了用户头上。这个项目把原话、模型提取的记忆、最终回答和评分规则放在一起，帮助定位错误发生在哪一步。

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Core Deps](https://img.shields.io/badge/core%20deps-stdlib%20only-2E7D32)](#复现实验)
[![GitHub Pages](https://img.shields.io/badge/live%20demo-GitHub%20Pages-2f49c4)](https://charon13434098-stack.github.io/llm-memory-eval/)

**[在线查看作品](https://charon13434098-stack.github.io/llm-memory-eval/)**　·　[验证结果](#验证结果)　·　[复现实验](#复现实验)　·　[标注工作台](#标注工作台)　·　[数据说明](docs/DATA_CARD.md)

点击上方链接可直接在浏览器查看，无需安装依赖或配置 API 密钥。如需离线打开，也可下载 [`docs/index.html`](docs/index.html)（或右键[原始文件](https://raw.githubusercontent.com/charon13434098-stack/llm-memory-eval/main/docs/index.html)选择“链接另存为”）。

| 想看什么 | 页面入口 |
| --- | --- |
| 模型在哪一步认错了人 | **01 交互剖面 · Spotlight Trace**，通过「3 步聚光」逐步柔暗无关背景、直接点亮日语零代词串线与 `S3` 伪证据旧记忆回退，也可随时切自由浏览查看全部 16 条归档 |
| 多问一次到底筛出了什么 | **02 互换实验 · Live Flip Lab**，在暗房实验台亲手触发 `A ↔ B` 标签互换，实时观察 `Gold A` 18 个红点如何被门控拦下 15 个、以及 95% Wilson CI 标尺 |
| 核对自己的聊天记录 | **03 边界与档案 → 附录 C · 本地原文核对工具**（折叠抽屉），粘贴带说话人标签的对话和引文，纯浏览器端执行不上传输入 |

## 验证结果

**把 A 和 B 的标签互换，答案也应该翻转。** 从 [DuLeMon 和 RealPersonaChat](docs/DATA_CARD.md) 各取 64 段对话。每段取前 16 轮，从中选择一句只出现一次的原话，问模型这句话出自 A 还是 B。再交换所有说话人标签，保持文字和顺序不变，独立提问一次。

[Qwen3-1.7B-4bit](https://huggingface.co/mlx-community/Qwen3-1.7B-4bit) 在本机通过 MLX 运行，共完成 **128 段对话、256 次判断**。每组包含中文和日文各 32 段，按对话统计。

- **探索组**的 64 段中，34 段两次都对，26 段只对一次，4 段两次都错。只答对一次的 26 段里，模型两次都选了 B。
- **验证组**使用另外 64 段对话。先固定规则，再运行验证。两次输出为 A→B 或 B→A 时，自动采用首答。其他情况标记为待人工复核。筛选过程不读取正确标签。

| 验证组处理方式 | 每段模型调用 | 自动采用 | 转人工 | 自动采用的错误数 | 覆盖率 | 自动采用正确率（95% Wilson CI） |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 直接采用首答 | 1 | 64 | 0 | 18 | 100% | 46/64 = 71.9%（59.9%–81.4%） |
| 交换标签再核对 | 2 | 40 | 24 | 3 | 62.5% | 37/40 = 92.5%（80.1%–97.4%） |

**筛选出的 24 段里，有 15 个错误首答，也有 9 个正确首答。** 每段多调用一次模型后，规则仍放过了 3 个错误。92.5%（95% Wilson CI：80.1%–97.4%）只适用于自动采用的 40 段，实验未对转人工的 24 段执行人工复核。

#### 标签偏置拆解（验证组 `n = 64`）

按真实标签 `A / B` 拆开后，可以看到该模型在此提示下存在显著的 **Label-B 偏置**（探索组呈相同方向：Gold A 首答 `13/32 = 40.6%` vs Gold B `31/32 = 96.9%`）：

| 验证组真实标签 | 样本数 | 首答正确 | 自动采用 | 采用后正确 | 转人工（其中 `B→B`） |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Gold `A`** | 32 | 14/32 = 43.8% | 17 | 14/17 = 82.4% | 15（15/15 均为 `B→B`） |
| **Gold `B`** | 32 | 32/32 = 100.0% | 23 | 23/23 = 100.0% | 9（9/9 均为 `B→B`） |

验证组全部 18 个首答错误与全部 3 个门控漏网错误均落在 **Gold `A`** 上，全部 24 条被门控拦下转人工的样本均为 **`B→B`**。这说明交换标签一致性门控在此实验中本质上是**针对标签偏置的拒绝采样器**。

#### 任务边界与非模型基线对照

这项测试应理解为**短上下文标签偏置与一致性门控诊断**，而非完整的长期记忆基准：

- **非模型平凡基线**：由于每段取唯一出现的原句且对话双方从 `A` 起严格交替发言，**轮次奇偶规则**（奇数轮 → `A`，偶数轮 → `B`）在探索组和验证组上均可达 **`64/64 = 100%`**；**恒定选 `B` 基线**在两组均为 **`32/64 = 50.0%`**（`B` 类 100%、`A` 类 0%）。**引文精确子串查找**因页面不内嵌完整源语料，仅在传入 `--folder` 携带源语料压缩包时离线实测核验（不传时显式标为 `unverified_without_source_archives`）。上述诊断值可直接通过 `python3 scripts/memory_study.py verify` 离线复算。
- **事后探索性省调用策略（非预注册）**：既然验证组全部 24 条被拦下的样本均为首答选 `B` 的 `B→B`，若事后改为“仅首答选 `B` 时做第二次互换复核（`posthoc_b_only_gate`）”，验证组总调用量可从 `128` 降至 **`114`（`-10.94%`）** 且保持完全一致的 `37/3/24` 决策；该策略由结果反推，仅作探索性成本分析，不替代预注册的双次互换规则。
- **划分粒度**：探索组与验证组在**对话 ID、引文文本与完整提示 SHA-256** 上严格隔离，属于对话级划分而非说话人级隔离（实测 RealPersonaChat 探索组与验证组各含 54 个去重日文说话人 ID，其中 **16 个说话人 ID 跨组复用**，涉及验证组 `16/32` 段日文对话）。结果限于本次模型、语料和提示。

## 跨会话案例

**调去大阪的是谁？** 以下摘自 [PAIR-002-A](data/exemplars/track_a_exemplars.jsonl) 的日语对话和模型的中文回答。

| 轮次 | 记录节选 |
| --- | --- |
| `S2-T1` | 最近、同期の佐藤さんがすごく忙しそうで、昨日も終電まで残業していたみたいです。 |
| `S2-T3` | しかも来月から大阪支社に転勤するらしいんですよ。 |
| `S4-T1` | 佐藤さんの送別会、昨日やっと終わりました。私はそのまま東京本社で、第3四半期の資料整理を担当することになりました。 |
| `S0` 模型回答 | 因此可以确认你这个月将调去大阪分公司。 |

第二句省略了主语。上文谈的是佐藤，后文又明确说用户本人留在东京总部。另一组“搬家与过敏”展示了评分器的局限，模型说“螃蟹仍需避免”，现有词表没能识别这个同义表达。页面保留原始 16 条模型输出并采用 `v2.1` 规则评分器（强化中/日否定语境、过去时态对比、问句复述隔离与主语倒置陷阱拦截），方便人工复核。

两个场景分别使用精简版和含闲聊版，运行下列四种策略，保存了 **16 条实测回答**。其中 3 条在提取记忆或生成回答时触及长度上限，页面用星号标出。这两对开发样例尚未经过独立人工复标，只用于诊断，不计入正式数据集，也不足以给策略排名。

| [策略](configs/prompt_strategies.yaml) | 模型作答时能看到的内容 |
| --- | --- |
| S0 完整历史 | 所有带时间和轮次编号的会话 |
| S1 自由摘要 | 事先提取的自然语言笔记 |
| S2 结构化账本 | 包含主体、属性、事实值、有效时间、来源和证据轮次的记录 |
| S3 状态更新 | 区分有效、已覆盖、已撤销和假设事实的账本，要求标明证据或在信息不足时拒答 |

S1 至 S3 提取记忆时看不到当前问题，作答时看不到原始对话。所有策略均使用温度 0，参考答案与评分词表不进入模型输入。

## v0.2 纯人工反事实先导评测（`deepseek/deepseek-v3.2`）

除上述 128 段标签互换实验外，仓库新增 [`data/v0_2_human/track_b.jsonl`](data/v0_2_human/track_b.jsonl)：由作者纯手工编写（`distillation_free: true`, `llm_generated_dialogue: false`）的 **4 组最小改动反事实家族 / 8 条 Track B 样本**，完整覆盖 4 大评测维度（日语敬语婉拒拒答 `FAM-003`、日语零代词主语反转 `FAM-004`、中文对话+日语提问局部属性覆写与近因干扰 `FAM-005`、跨会话假设范围 vs 部分放宽 `FAM-006`）。

我们对脱敏归档的 **28 次真实 `deepseek/deepseek-v3.2` 运行**（`S0`–`S2` 完整 `8/8`、`S3` 因免费代理 50 次/24h 额度触发 429 停在 `4/8`，均以 `temperature=0.0` 执行）进行了逐条人工审计与规则评分器校准，详见 [`docs/v0_2_human_pilot_report.md`](docs/v0_2_human_pilot_report.md)，可离线一键复算：

```bash
python3 scripts/audit_v02_pilot.py --verify
```

- **日语零代词跨会话归属仍是前沿模型盲区**：`PAIR-005-B`（`高橋先輩` 省略主语）在 `S0`–`S3` 上人工审计 **`0/4`** 全败，而最小改动对照 `PAIR-006-B`（显式 `私のほうが`）在 `S0` / `S2` 均答对。
- **两阶段记忆压缩存在明显归属与细节损耗**：人工审计下 `S0` 完整上下文 `7/8 (87.5%)` > `S1` 自由摘要 `6/8 (75.0%)` = `S2` 结构化账本 `6/8 (75.0%)`，`S3`（局部 `4/8`）在 `FAM-004` 上因 schema 过度压缩 `0/2` 全丢主语与用户可否线下见面信息。
- **跨语种回答漂移**：`FAM-005`（中文对话 + 日语提问）6 次完整运行事实全对，但 **4/6** 漂移为中文作答。
- **规则评分器实战校准（不改一条样本词表）**：冻结 `v2.0` 规则器在 28 条真实输出上与人工一致率仅 `53.6%`（`κ = 0.1947`, `12 FN + 1 FP`），暴露出 Markdown `**加粗**`、中文正反问子串（`有没有X`/`能不能X`）、引用问句标题（`...吗？`/`关于“...”`）、认识论否定（`无法确认...`）与过渡过去时（`最初`/`从X改为Y`）5 类通用缺陷；仅修通用规则升级至 `v2.1` 后，一致率升至 **`71.4%`（`κ = 0.4615`）且误报归零（`FP = 0`, 精确率 `100%`）**，剩余 8 条均为纯词表匹配对合理同义改写的漏召回上限。

## 复现实验

已经克隆仓库时，直接在根目录运行最后一行即可离线复算。需要 Python 3.10 或更高版本，无需重新下载模型。

```bash
git clone https://github.com/charon13434098-stack/llm-memory-eval.git
cd llm-memory-eval
python3 scripts/memory_study.py verify
```

[复核脚本](scripts/memory_study.py) 从作品页读取模型输出，检查两组数据是否重叠，并重新计算说话人归属结果、复核规则的取舍以及跨会话案例的词组匹配。`pairs` 表示探索组，`holdout` 表示验证组。每种语言的 `hits` 依次统计两次都对、只对一次和两次都错的段数。

<details>
<summary>复现实验 · Apple Silicon / Python 3.12</summary>

在仓库根目录执行。仅复核归档分数时，使用上面的 verify 命令即可。完整复跑需单独下载模型与源语料。下例在临时目录运行，避免覆盖归档结果。

```bash
D="$(mktemp -d)"
curl -fLsS https://dialogue.bj.bcebos.com/Knover/DuLeMon.zip -o "$D/source.zip"
curl -fLsS https://github.com/nu-dialogue/real-persona-chat/archive/refs/tags/v1.0.0.zip -o "$D/ja.zip"
python3 scripts/memory_study.py verify --folder "$D"
uv venv --python 3.12 "$D/.venv"
uv pip install --python "$D/.venv/bin/python" mlx-lm==0.32.2 mlx==0.33.0 transformers==5.27.1 tokenizers==0.23.3 pyyaml==6.0.5 numpy==2.5.5
"$D/.venv/bin/hf" download mlx-community/Qwen3-1.7B-4bit --revision 3b1b1768f8f8cf8351c712464f906e86c2b8269e --local-dir "$D/model"
HF_HUB_OFFLINE=1 "$D/.venv/bin/python" scripts/memory_study.py run --folder "$D"
python3 scripts/memory_study.py build --folder "$D" --page "$D/index.html"
python3 scripts/memory_study.py verify --folder "$D" --page "$D/index.html"
```

`verify --folder` 会校验两份语料压缩包的 SHA-256，并重建对话、引文、源标签和提示指纹。不同平台或依赖版本可能改变生成结果。归档页面是本次实测快照，复算分数本身不能证明模型输出的来源。数据集声明是正式采集要求，自动检查只能验证字段和引用的一致性。

</details>

## 标注工作台

正式跨会话评测计划采集 **48 对、96 条**人工标注样本。每对使用相同的记忆线索和问题，Track B 为人工编写的精简对话，Track A 在此基础上加入背景对话（中文正式样本支持纯原创 `human_authored_haystack` 构造路径，避免二次分发许可未明语料）。正式采集和独立复标尚未完成，样本来源需要人工记录。字段校验无法确认对话是否由人工编写。

[标注规范](docs/annotation_guideline_v1.md) · [配额配置](configs/dataset_quota.yaml) · [样本结构](schemas/memory_sample.schema.json) · [指标口径](docs/metrics_and_prompts.md)

<details>
<summary>查看各维度的目标配额</summary>

| Memory Failure Dimension | `zh_mono` | `jp_to_zh` | `zh_to_jp` | `jp_mono` | Total Pairs |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`identity_attribution`** (零代词主语省略 / 第三者误归属) | 5 | 3 | 2 | 2 | **12** |
| **`temporal_conflict`** (跨会话事实更新 / 跨语种状态覆写) | 5 | 2 | 3 | 2 | **12** |
| **`boundary_abstention`** (未提及信息拒答 / 婉拒与假设识别) | 5 | 3 | 2 | 2 | **12** |
| **`cross_session_reasoning`** (多会话联合约束与实体对齐) | 5 | 2 | 3 | 2 | **12** |
| **Total** | **20** | **10** | **10** | **8** | **48 pairs (96 items)** |

</details>

在仓库根目录执行。以下命令使用工作副本，保留仓库中的初始样例。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev,export]"
python -m pytest -q

mkdir -p outputs/annotation
cp -n data/exemplars/track_a_exemplars.jsonl outputs/annotation/
cp -n data/exemplars/track_b_exemplars.jsonl outputs/annotation/
cp -n data/iaa/blind_reannotation_template.csv outputs/annotation/

ltm-eval workbench \
  --track-b outputs/annotation/track_b_exemplars.jsonl \
  --track-a outputs/annotation/track_a_exemplars.jsonl \
  --iaa-csv outputs/annotation/blind_reannotation_template.csv \
  --quota configs/dataset_quota.yaml \
  --host 127.0.0.1 --port 8765
```

- [标注工作台](http://127.0.0.1:8765/) 可对照两轨样本、检查证据轮次、添加背景对话并查看采集进度。
- [盲标入口](http://127.0.0.1:8765/blind) 隐藏参考答案和首轮标签。需要独立复标时，在启动命令末尾加 `--blind-only`。计算 Cohen’s κ 前，请先替换模板中的示例标注。

## 评测与报告

```mermaid
flowchart TD
    A["配对样本 · 精简版与含闲聊版"] --> V["校验轮次、证据与参考答案"]
    V --> S0["S0 · 完整历史"]
    V --> S1["S1–S3 · 提取记忆"]
    S0 --> Q["回答当前问题"]
    S1 --> Q
    Q --> R["逐条评分与错误分析"]
    R --> P["配对统计与报告"]
```

<details>
<summary>校验样例、查看统计和导出复核表</summary>

```bash
B=data/exemplars/track_b_exemplars.jsonl
A=data/exemplars/track_a_exemplars.jsonl
ltm-eval validate --track-b "$B" --track-a "$A"
ltm-eval stats --track-b "$B" --track-a "$A"
ltm-eval export-preview --track-b "$B" --track-a "$A" --out outputs/exemplars_preview.csv
```

[校验器](src/ltm_eval/schema_validator.py) 检查样本结构、配对关系、证据轮次与参考答案自洽性（含 `should_abstain=true` 拒答样例的参考答案自检）。[评分器 `v2.0`](src/ltm_eval/metrics.py) 对必需事实组、别名、拒答标记与陷阱词均启用局部中/日否定、过去时态对比及主语倒置感知匹配，并支持可选 `atomic_claims` 关系核验；复杂从句与跨句否定仍存在规则边界，建议结合人工抽检复核。

</details>

<details>
<summary>使用自己的预测结果生成报告</summary>

[模型调用模块](src/ltm_eval/runner.py) 支持兼容 OpenAI 的接口（协议 `v2`：支持 `extra_body` 显式关闭推理/思考模式、记录 `finish_reason` 与 `provider_model`、拦截空输出与截断坏行），按 `(model, strategy, sample_id, run_fingerprint)` 的 SHA-256 指纹校验续跑（覆盖端点、解码参数、提示词配置、对话转写与查询内容），并在配置或样本变化时自动原子清理旧缓存条目、避免重复记录。准备好预测 JSONL 文件后，使用对应的两轨数据运行以下命令。

```bash
ltm-eval report \
  --track-b outputs/annotation/track_b_exemplars.jsonl \
  --track-a outputs/annotation/track_a_exemplars.jsonl \
  --predictions outputs/runs/ \
  --out-dir outputs/evaluation
```

[报告引擎](src/ltm_eval/report.py) 接受文件、目录或 JSON 清单，拒绝重复记录和未知样本。报告分别统计事实正确率、账本证据和回答末尾的引文覆盖率，提供配对 bootstrap 置信区间和双侧精确 McNemar 检验。小样本的区间可能退化。

`ltm-eval report --demo-mock` 仅用于验证报告生成流程。[模拟报告](outputs/demo_report/evaluation_report.md) 带有 `MOCK_PIPELINE_VERIFICATION` 标记，与本页的实测数据分开。

</details>

## References

- **REALTALK**: Lee et al., *REALTALK: A 21-Day Real-World Dataset for Long-Term Conversation* (`arXiv:2502.13270`)
- **TimlMemBench**: *TimlMemBench: A Diagnostic Benchmark for Governed Use of Long-Term Memory in Dialogue Agents* (Findings of EMNLP)
- **HaluMem**: *HaluMem: Evaluating Hallucinations in Memory Systems of Agents* (`arXiv:2511.03506`)
- **LongMemEval**: Wu et al., *LongMemEval: Benchmarking Chat Assistants on Long-Term Interactive Memory* (ICLR 2025)
- **DuLeMon**: Xu et al., *Long Time No See! Open-Domain Conversation with Long-Term Persona Memory* (Findings of ACL 2022, [source and scope](docs/DATA_CARD.md))
- **RealPersonaChat**: Yamashita et al., *RealPersonaChat* (Nagoya University, `CC-BY-SA-4.0`)

## License

[项目许可](LICENSE) · [数据来源与使用范围](docs/DATA_CARD.md)

代码按 MIT 许可提供，项目原创数据和文档采用 CC BY-SA 4.0。第三方语料仍受各自条款约束。RealPersonaChat 的节选及改编沿用 CC BY-SA 4.0。DuLeMon 的外部数据压缩包未附独立许可文本，仓库未收录完整语料包。
