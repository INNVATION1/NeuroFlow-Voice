# NeuroFlow-Voice `v6` 正式立项书与 `v7` 前瞻架构设计规范
## —— 从「副语言表现力 × 跨年免校准自愈闭环（`v6`）」迈向「内部默想言语 × 精神密码隐私防火墙（`v7`）」

> **文档状态**：✅ **已完成 GCE NVIDIA L4 全量实测与双端开源归档（`v6` + `v7` 全部里程碑结项）**  
> **结项实测白皮书与开源产物直达**：
> * 🎭 **`v6` 实测评估白皮书（`V6-M1..M5`）**：[07_V6_Expressive_And_SelfHeal_Report.md](./07_V6_Expressive_And_SelfHeal_Report.md)
> * 🔐 **`v7` 实测评估白皮书（`V7-M1..M4`）**：[08_V7_InnerSpeech_And_Privacy_Report.md](./08_V7_InnerSpeech_And_Privacy_Report.md)
> * 🤗 **Hugging Face 模型卡、评测 JSON 与合成语音样本**：[TYTYZhu/NeuroFlow-Voice-v6-v7](https://huggingface.co/TYTYZhu/NeuroFlow-Voice-v6-v7)  
> **关联基线与前置白皮书**：
> * 系统总体数学规范：[00_Architecture_Spec.md](./00_Architecture_Spec.md)
> * 第三代高可懂度桥接与 11 被试 3D 跨脑基座（`v3`）：[03_CrossSubject_And_HighIntelligibility_Report.md](./03_CrossSubject_And_HighIntelligibility_Report.md)
> * 第四代 `T15 Brain-to-Voice 2025` 三模态与密集流（`v4`）：[04_V4_BrainToVoice25_Evaluation_Report.md](./04_V4_BrainToVoice25_Evaluation_Report.md)
> * 第五代 `LibriTTS-R 100h` `2-Step MeanFlow` 与双语料严格前瞻（`v5 · Plan A`）：[05_V5_PlanA_DualCorpus_2StepMeanFlow_Report.md](./05_V5_PlanA_DualCorpus_2StepMeanFlow_Report.md)
> * 项目快速上手与复现入口：[README.md](./README.md)

---

## 零、战略总纲：为什么采用「先 `v6`（表现力 + 自愈），再 `v7`（内部言语 + 隐私锁）」两步走？

在 `v5 (Plan A)` 中，`NeuroFlow-Voice` 已在单被试（`T15`）尝试发声（Attempted Overt Speech）常规语句上取得突破：`B2V25` 原始 `PER` 降至 **`9.71%`**（完全未见留出日 `t15_day195` 25 句校准达 **`8.51%`**），`Mode S2` 流式提交 `Text WER` 达 **`6.03%`**、真人女声 `2-Step MeanFlow` 端到端语音突破个位数 **`Whisper WER = 9.98%`**，零语言模型 `Mode S1-Dense` 达成 **`33.62 ms`** 闭环与 **`40.68% Whisper WER`**。

面向下一阶段学术前沿与真实临床落地，我们将演进路线拆解为**科学命题完全正交、工程底座强复利咬合**的两大代际：

```mermaid
flowchart TB
    subgraph V5["已完成基石：NeuroFlow-Voice v5 (Plan A)"]
        P5_1["永久冻结 LibriTTS-R 100h<br/>160 说话人 2-Step MeanFlow 底座"]
        P5_2["T15 双语料 (B2V25 100Hz + B2T25 50Hz)<br/>双因果时间锚点零泄露前端"]
        P5_3["DysarthricRefractoryPacer<br/>33.6 ms Mode S1-Dense & 9.98% WER Mode S2"]
    end

    subgraph V6["当前立项：NeuroFlow-Voice v6 (Expressive & Self-Healing)"]
        M6_1["V6-M1: Nature 2025 官方 .h5 同台 PK<br/>+ t15_control_experiment 零泄露建库"]
        M6_2["V6-M2: 脑控主动韵律残差桥接<br/>(疑问升调 / 词重音 / 三音阶哼唱)"]
        M6_3["V6-M3: Mode S1.5 因果 Conformer-RNN-T<br/>+ INT8 轻量因果 LLM 词格重打分"]
        M6_4["V6-M4: Sinkhorn 置换感知 + 泊松自适应<br/>2025 慢性漂移零提示句 LLM 自举自愈"]
        M6_5["V6-M5: Always-On 全天候连续流引擎<br/>(无试次边界隐式 VAD 状态机)"]
    end

    subgraph V7["下一代前瞻：NeuroFlow-Voice v7 (Inner Speech & Privacy Firewall)"]
        M7_1["V7-M1: 同脑跨范式流形几何解耦<br/>(T15 Overt -> Inner 子空间正交分解)"]
        M7_2["V7-M2: 硬件级状态机认知隐私防火墙<br/>CausalMentalPasswordGate (IEC 62304 范式)"]
        M7_3["V7-M3: 五患者 (T11/T12/T15/T16/T17) 三阶临床失语标度律<br/>+ Area 6v vs. Area 44 (Broca) 解剖消融"]
        M7_4["V7-M4: 端到端「心想口令解锁 -> 默想发声」<br/>全静态 ONNX 闭环与隐私红队攻防评测台"]
    end

    P5_1 & P5_2 & P5_3 --> M6_1 & M6_2 & M6_3 & M6_4
    M6_3 & M6_4 --> M6_5
    M6_5 -->|"提供真实无切分连续时间流"| M7_2
    M6_4 -->|"提供小样本无监督子空间对齐器"| M7_1 & M7_3
    M6_3 -->|"拯救低信噪比内部言语/LIS 可懂度"| M7_3 & M7_4
    P5_1 -->|"100% 冻结零返工复用"| M7_4
```

### 三大跨代工程复利机制
1. **`v6` 的 `Always-On` 无切分连续流是 `v7`「精神密码门锁」的必要前提**：在预切分单句试次上测密码词分类仅是玩具实验；唯有先在 `v6` 跑通无 `Go Cue` 边界的连续时间流隐式状态机，`v7` 的精神密码唤醒锁才能在混杂静默心算、序列回忆与日常发呆的真实连续流中验证“零隐私误播”。
2. **`v6` 的 Sinkhorn/子空间自愈对齐直接破解 `v7` 内部言语样本稀缺瓶颈**：公开内部言语试次规模（百句级）比尝试发声（万句级）低一个数量级；`v6` 建立的置换感知低秩对齐器可直接将 `T15` 尝试发声主干零/极少样本迁移至 `T15` 内部言语及 `T16/T17` 会话。
3. **`v6` 的流式 `RNN-T` 与轻量因果 LLM 重打分兜底 `v7` 低信噪比声学合成**：纯内部言语与完全闭锁综合征（`LIS`）原始神经信噪比显著低于尝试发声，`v6` 升级后的解码桥接可确保 `v7` 在 `20%–35% Raw PER` 区间依然输出高度可懂的自然人声。

---

## 第一部分：`NeuroFlow-Voice v6` 正式立项规范（`Expressive + Self-Healing + Always-On`）

### 1.1 立项背景与待攻克的四大定量缺口

审视 [04_V4_BrainToVoice25_Evaluation_Report.md](./04_V4_BrainToVoice25_Evaluation_Report.md) 与 [05_V5_PlanA_DualCorpus_2StepMeanFlow_Report.md](./05_V5_PlanA_DualCorpus_2StepMeanFlow_Report.md)，`v6` 在**零新增海量外部数据下载**（100% 盘活云端资产池已有文件）的前提下，精准攻克以下四项核心缺口：

1. **副语言主动表现力缺失**：`Mode S2-v5` 的词内时长与基频包络由录音室语料训练的 [`CausalSAPPIProsodyPredictor`](./src/neuroflow/sappi/prosody_predictor.py) 主导，导致受试者刻意发出的**陈述 vs. 疑问升调（`.` vs `?`）**、**指定单词重读（Word Emphasis）**以及**三音阶旋律哼唱（3-Pitch Melody Singing）**在词提交重合成时被平滑抹除；同时已归档的 `t15_control_experiment.zip` 与官方 Keras `.h5` 模型（[`official_b2v_eval.py`](./src/neuroflow/v4_b2v/official_b2v_eval.py)）尚未完成正式同台盲测。
2. **`Mode S1` 与 `Mode S2` 间的可懂度-延迟鸿沟**：`Mode S1-Dense`（`33.62 ms`, `Whisper WER 40.68%`）与 `Mode S2-v5`（`~150 ms`, `Whisper WER 9.98%`）之间仍存在约 `30` 个百分点的可懂度断层；且 `Mode S2` 的 `Text WER`（`6.03%`）距 *Brain-to-Text '25* 竞赛前沿（`< 2%–3.5%`）仍有下探空间。
3. **跨年慢性漂移的“每日 50 句有监督校准”临床痛点**：在 Anchor II 的 5 个未见 2025 慢性漂移会话（`t15.2025.01.12` – `2025.04.13`）上，`0-shot PER` 为 `54.57%`，即便耗费 50 句有监督微调仍停留在 `45.87%`（`Text WER 68.66%`），且低试次会话 `t15.2025.03.16` 出现微调过拟合（`45.79% -> 50.90%`）。
4. **预切分试次假设（Trial-Segmented Assumption）**：现有评测默认已知每句试次的起止窗口，缺乏跨多句长静音间隙、无外部 `Go Cue` 触发的全天候 `Always-On` 隐式发声检测与防误触评测。

---

### 1.2 数据集矩阵与严格零泄露切分协议

| 数据源与位置 | 规模与模态内容 | `v6` 用途与严格防泄露边界 |
| :--- | :--- | :--- |
| **`T15 Brain-to-Voice 2025` 主集**<br>（Dryad `10.5061/dryad.2280gb64f` · `t15_neural_data.zip`，已在盘） | `36` 训练 Session + 未见留出日 `t15_day195`（`305` 试次），`100 Hz / 10 ms` `512D` 脉冲特征 + `20D` LPCNet | 沿用 `v5` Anchor I / II 严格顺时序切分与零重叠提示句防火墙；在 Colab 环境按需加载 `keras` 运行 `t15_day195` 官方 `.h5` 同台基准对比 |
| **`T15` 副语言与旋律控制集**<br>（同上 Dryad · `t15_control_experiment.zip`，已在盘） | `t15_day482` 等副语言实验块（疑问/陈述语调对比、句内指定词重音移动、三音高旋律哼唱、非词感叹与残余发声对照） | 独立构建零 Pickle 分片库：每个任务块内按顺时序 `60% adapt / 10% dead-zone / 30% eval`（同时报告 **0-shot 直推** 与轻量校准两档指标），严禁未来帧与测试句文本泄露 |
| **`T15 Brain-to-Text '25` 纵向与个人使用集**<br>（Dryad `10.5061/dryad.dncjsxm85`，已在盘） | 全量 `45` Session（尤其 `t15.2025.01.12–04.13` 5 个慢性漂移月 + `personal-use` 自由对话块） | **严禁读取任何评估会话真值文本标签用于校准**！仅允许在顺时序推进中用无监督流式神经帧 + 模型自身高置信伪标签完成在线/后台自愈，并在后继未见试次上前瞻计分（Prequential Evaluation） |
| **可选外部横向扩展集**<br>（`FALCON` DANDI NWB / `CerebroVoice` Zenodo sEEG） | `FALCON` 跨月微电极重校准基准；`CerebroVoice` 中英双语声调 sEEG | 作为 `V6-M4` 泛化验证（跨实验室微电极自校准）与 `V6-M2` 普通话四声（Lexical Tone）扩展实验 |

> **检查点隔离硬约束**：100% 冻结复用 `models/checkpoints/v5_audio_prior_100h/`，全部 `v6` 新增权重隔离存档于 `models/checkpoints/v6_expressive_selfheal/`，绝不覆盖或修改 `v1–v5` 任何已有资产。

---

### 1.3 五大核心技术里程碑与数学设计（`V6-M1` – `V6-M5`）

#### `V6-M1`：*Nature 2025* 官方 `.h5` 同台盲测与 `t15_control_experiment` 零泄露分片库
* 激活 [`official_b2v_eval.py`](./src/neuroflow/v4_b2v/official_b2v_eval.py) 中的 `evaluate_official_keras_h5_baseline`，在 `t15_day195` 完全相同的留出试次子集上同台报告官方 `brain2voice_t15_day195.h5` 与 `NeuroFlow-Voice v5/v6` 的 `lpc20_r`、`hf_cepstra_4_10_r`、`pitch_r`、`voicing_r`、`MCD`、`Whisper WER`、`Wav2Vec2 WER` 与单步 CPU 延迟。
* 新建 `control_store.py`，解析 `t15_control_experiment` 下的疑问/陈述语调块、词重音位置标签（Emphasis Word Index）与三音高目标音阶（Low / Mid / High Pitch Targets），全部流式写入零 Pickle `.npy` `open_memmap`。

#### `V6-M2`：脑控主动意图韵律残差桥接（Volitional Prosody Residual Bridge）与三音阶哼唱
* **核心物理矛盾破解**：录音室先验预测器 [`CausalSAPPIProsodyPredictor`](./src/neuroflow/sappi/prosody_predictor.py) 擅长给出平滑自然的默认词内包络 $\mathbf{p}_t^{\text{canon}} = [\Delta \log f_{0,t}^{\text{canon}}, e_t^{\text{canon}}, v_t^{\text{canon}}]$，但无法感知受试者大脑在当前试次想重读哪个词、句末是否升调提问。
* **解耦残差融合方程**：从 `100 Hz / 50 Hz` 神经前端提取帧级解码韵律 $\hat{\mathbf{p}}_t^{\text{neu}}$，计算相对于词内默认轨迹的**因果脑控主动意图残差**与置信门控 $\alpha_t \in [0, 1]$：
  $$\Delta f_{0,t}^{\text{vol}} = \text{clip}\!\left(\hat{f}_{0,t}^{\text{neu}} - \bar{f}_{0,\text{sess}}^{\text{neu}} - \gamma_{\text{base}} \Delta \log f_{0,t}^{\text{canon}},\, -\tau_{\max},\, \tau_{\max}\right)$$
  $$f_{0,t}^{\text{SAPPI}} = (1 - \alpha_t) \Delta \log f_{0,t}^{\text{canon}} + \alpha_t \left(\Delta \log f_{0,t}^{\text{canon}} + \beta_{f_0} \Delta f_{0,t}^{\text{vol}}\right), \quad \alpha_t = \sigma\!\left(\mathbf{w}_g^\top [\mathbf{h}_{t}^{\text{50Hz}} \,\|\, |\Delta f_{0,t}^{\text{vol}}| \,\|\, \hat{v}_t^{\text{neu}}]\right)$$
  * 当受试者平静陈述朗读时（$|\Delta f_{0,t}^{\text{vol}}|$ 小），门控自动倾向高可懂度规范包络，保住 `Mode S2 < 10% Whisper WER`；
  * 当受试者在特定单词上爆发运动皮层能量/基频尖峰（词重音）或在句尾拉升基频（疑问语调）时，$\alpha_t \to 1$ 忠实透传脑控抑扬顿挫；
  * **哼唱模式（Melody Mode）**：扩展 `SAPPI[42]` 音高量化动态范围并接入三音阶离散-连续混合音高锚定器，同时支持导出 64B `NVCS 0x03` 混合语调帧与姊妹仓 [`NeuroChimera-Stream`](https://github.com/INNVATION1/NeuroChimera-Stream) 物理声道声带张力进行同源对比。

#### `V6-M3`：`Mode S1.5` 严格因果 `Conformer-RNN-T` 与增量 `INT8` 小模型词格重打分
* **架构升级**：
  1. 在 `12.5 Hz`（`80 ms` patch）主干顶层新增轻量状态保持预测网络（2 层因果 `GRU` Predictor, `d=256`）与联合网络（Joint Network），构成**严格零前瞻流式 `Neural RNN-T`**，与原 `CTC` 头共享底层编码器（联合损失 $\mathcal{L} = 0.6 \mathcal{L}_{\text{RNN-T}} + 0.4 \mathcal{L}_{\text{CTC}}$），消除 `CTC` 条件独立假设导致的辅音簇漏字；
  2. **双层语言模型协同（零测试泄露）**：第一遍束搜索沿用 `0.08 ms` `CMUdict` 前缀树 [`StreamingCTCPrefixBeamDecoder`](./src/neuroflow/sappi/beam_lm_decoder.py)，在词边界对 `Top-K (K=8)` 活跃词格增量调用 `ONNX INT8` 因果小语言模型（仅以训练允许的公开语料/先验权重单向打分，严禁触碰任何评估集提示句），目标将 `B2V25` 流式提交 `Text WER` 由 `6.03%` 压至 **`< 3.5%`**；
  3. **`Mode S1.5`（`80 ms` 连续增量声学流）**：每 `80 ms` 直接基于 `RNN-T` 局部最优符号后验驱动 `2-Step MeanFlow`，无需等待整词 `SIL` 闭合，填补 `33.6 ms`（`S1-Dense`）与 `~150 ms`（`S2`）之间的实时对话甜点区（目标 `P50 <= 85 ms`，`Whisper WER <= 18%`）。

#### `V6-M4`：Sinkhorn 置换感知读入层与零提示句跨年慢性漂移自愈（Zero-Prompt Self-Healing）
* **微电极慢性漂移物理建模**：跨数月胶质包裹与微米级阵列位移导致两类复合畸变——① 同一电极触点捕获的主导神经元发生更替（近似局部通道软置换 + 增益缩放）；② 群体协方差流形发生低秩旋转。
* **Sinkhorn + 低秩非线性自适应读入层 `SinkhornLoRASessionReadIn`**：
  在 [`LoRAResidualSessionReadIn`](./src/neuroflow/longitudinal/nonlinear_calibration.py) 基础上，按 4 个 `64` 通道微电极阵列分块（`v6v / Area 4 / 55b / d6v`）引入温度受控的日志域 Sinkhorn 双随机软重配准矩阵 $P_k = \text{Sinkhorn}(\Lambda_k / \tau) \in \mathcal{B}_{64}$（初始化为单位阵对角占优，保证第 `0` 步与历史共享锚点位级一致）及在线因果 Welford 发放率归一化：
  $$\tilde{\mathbf{x}}_{t,k} = \frac{\mathbf{x}_{t,k} - \hat{\boldsymbol{\mu}}_{t,k}^{\text{Welford}}}{\hat{\boldsymbol{\sigma}}_{t,k}^{\text{Welford}} + \epsilon} P_k, \quad \mathbf{z}_t = \text{Softsign}\!\left((\tilde{\mathbf{x}}_t \odot \mathbf{g})(\mathbf{W}_{\text{anc}} + \mathbf{A}\mathbf{B}) + \mathbf{b} + \text{SwiGLU}(\tilde{\mathbf{x}}_t)\right)$$
* **零提示句前瞻自举闭环（Prequential Zero-Prompt Self-Training）**：
  1. **严格因果在线评估协议（Prequential / Test-Then-Adapt）**：对 2025 年每个未见会话的第 $i$ 条语句，**先在当前模型权重下输出流式解码与语音并记录最终评估得分**，随后才允许将该句的无标签神经帧送入后台自愈缓冲池（`0.0` 自评估作弊、全程 `0` 真值标签）；
  2. **双准则伪标签门控与防坍缩回放**：仅当某句满足“声学 `RNN-T/CTC` 置信度 $\ge \theta_{\text{ac}}$ 且因果 LM 困惑度 $\le \theta_{\text{ppl}}$ 且非空白音素多样性达标”时，写入容量 `64` 句的滑动 Replay Buffer，并混入 `25%` 历史锚点特征做正则化微调；
  3. **无监督因果验证集早停护栏**：以留出 `20%` 无标签缓存块的边际音素分布信息最大化损失（InfoMax：条件熵最小 - 边际熵最大）监控步数，一旦无监督指标回升立即回滚权重，从机制上根绝 `t15.2025.03.16` 式的固定步数过拟合。

#### `V6-M5`：全天候 `Always-On` 连续流引擎（Implicit VAD State Machine）
* 将测试会话的多条语句插入 `2.0–8.0 s` 真实基线静息脑电与随机亚阈值神经波动，拼成 `10–20` 分钟不间断连续流；
* 构建因果施密特双阈值隐式发声状态机（`IDLE -> ONSET_BUFFER (40 ms 回溯窗) -> ACTIVE_SPEECH -> TRAILING_HOLD -> IDLE`），确保静息段声码器输出严格静音（误触发说话率 `< 0.5 次 / 10 分钟`），发声起始首辅音零截断。

---

### 1.4 `v6` 模块落盘规划、单测红线与定量验收门槛

* **新增包目录**：`src/neuroflow/v6_expressive_selfheal/`
  * `control_store.py`：`t15_control_experiment` 零 Pickle 分片存储与副语言标签解析；
  * `volitional_prosody.py`：脑控主动意图韵律残差门控与三音阶哼唱 `SAPPI` 扩展；
  * `causal_rnnt_bridge.py`：状态保持流式 `Conformer-RNN-T`、`Mode S1.5` 声学流与 `INT8` 因果词格重打分；
  * `sinkhorn_selfheal.py`：`SinkhornLoRASessionReadIn`、前瞻 Test-Then-Adapt 零标签自举闭环与无监督早停器；
  * `always_on_runtime.py`：无试次切分长流状态机与静态 `ONNX` 双线程闭环调度；
  * 入口脚本：`scripts/run_v6_expressive_and_selfheal.py`，单测套件：`tests/test_f10_v6_expressive_and_selfheal.py`。

| 验收维度 | `v5 (Plan A)` 现值 | **`v6` 目标验收线（Target Gate）** |
| :--- | :---: | :--- |
| **`t15_day195` vs. *Nature 2025* 官方 `.h5`** | 官方模型跳过（未装 `keras`） | 完成同台盲测，端到端 `Whisper WER` 与高频锐度全面超越官方 LPCNet 基线 |
| **副语言控制：疑问/陈述语调与词重音分类准确率** | 未支持（`Mode S2` 抚平主动韵律） | 合成音频经独立声学基频/能量分类器评测准确率 **`>= 85%`**，三音阶哼唱音高单调相关 **`r >= 0.78`** |
| **`Mode S2` 流式提交 `Text WER` / 语音 `Whisper WER`** | `6.03%` / `9.98%` | **`Text WER <= 3.8%`**，端到端真人语音 **`Whisper WER <= 8.0%`**（保持 `noise_scale = 0.15`） |
| **`Mode S1.5`（`~80 ms` 连续流）语音 `Whisper WER`** | 空白（`S1` `40.68%` vs `S2` `9.98%`） | 端到端中位延迟 **`<= 85 ms`**，语音 **`Whisper WER <= 18.0%`** |
| **2025 慢性漂移 5-Session 零标签自愈 `Raw PER`** | `0-shot 54.57%`（50句有监督 `45.87%`） | **全程 `0` 人工标注提示句（纯前瞻自愈）平均 `PER <= 26.0%`**，且单会话零负迁移（消除 `03.16` 过拟合） |
| **`Always-On` 连续长流静息误触发率** | 仅切分试次评测 | 连续拼接静息段误吐词率 **`< 0.5 words / 10 min`**，词首辅音截断率 **`< 2%`** |

---

## 第二部分：`NeuroFlow-Voice v7` 前瞻架构设计规范（`Inner Speech × Cognitive Privacy Firewall × 5-Patient Scaling Law`）

### 2.1 科学立意与「三做、两不做」高 ROI 裁剪准则

当 `v6` 完成尝试发声态的“表现力 + 跨年免校准 + `Always-On` 连续流”闭环后，`v7` 将直接切入 2025–2026 年国际脑机接口领域最具突破性与社会关注度的两大命题：**纯内部默想言语（Inner Speech）的脑隐私安全防护**与**跨多患者临床失语/闭锁严重度的能力边界标度律**。

为最大化边际学术与工程产出，`v7` 严格执行**「三做、两不做」裁剪法则**：
* **✅ 三大必做核心命题**：
  1. **同脑跨范式流形几何解耦（`T15 Attempted Overt -> T15 Pure Inner Speech`）**：定量揭示同一块运动皮层在“试图动嘴发声”与“纯脑内默想”时的共享音素子空间与正交运动衰减子空间；
  2. **符合医疗安全联锁理念（`IEC 62304`）的连续流「精神密码隐私防火墙」**：在混有静默心算、工作记忆复述的 `Always-On` 神经流上，验证未经受试者默念指定密码短语绝不泄漏任何内心独白；
  3. **五患者（`T11, T12, T15, T16, T17`）三阶临床失语严重度标度律 + `Area 6v vs. Area 44`（Broca 区）解剖消融**。
* **❌ 两项果断砍除的重复工作**：
  1. **100% 冻结不重训声学先验与韵律合成头**：直接复用 `v5` `LibriTTS-R 100h` `2-Step MeanFlow` 与 `v6` 合成后端；
  2. **不重复跑 `T12` 上万句常规尝试发声刷榜**：`T12` 仅用于提取其独有的 `Area 6v` vs. `Area 44`（Broca 区）植入对照块与内部言语对比块。

---

### 2.2 学术锚点与免审批开源数据集矩阵

| 开源数据集与核验 DOI | 关联顶刊文献 | 覆盖受试者与核心实验块 | `v7` 核心科学任务 |
| :--- | :--- | :--- | :--- |
| **Stanford 内部言语与精神密码集**<br>Dryad: `10.5061/dryad.gf1vhhn1j` | Kunz, Willett et al., *Cell* (2025.08)<br>*Inner speech in motor cortex and implications for speech neuroprostheses* | **`T12, T15, T16, T17`**（4 位微电极受试者，`20 ms` 帧）：<br>• `chittychittybangbang.zip`（精神密码解锁实验）<br>• `sentenceData.zip` & `interleavedVerbalBehaviors.zip`（尝试发声 vs. 默想交错）<br>• `conjunctiveCounting.zip` & `seqRecallSpeech.zip`（非交际静默心算/工作记忆负样本） | 1. 训练并评测 `CausalMentalPasswordGate` 唤醒率与心算/记忆隐私零误播率；<br>2. 量化 `T15` 从 `v6` 尝试发声主干向纯内部言语迁移的子空间旋转角与样本效率 |
| **BrainGate2 长期完全闭锁（LIS）集**<br>Dryad: `10.5061/dryad.vq83bk481` | Jude, Rubin, Stavisky, Hochberg et al., *Cell Reports* (2026)<br>*Decoding intended speech... in longstanding anarthria and locked-in syndrome* | **`T11, T17`**（长期完全失语、呼吸机依赖、零残余发声闭锁状态微电极记录） | 测定人类完全丧失外周发声反馈数年后，腹侧运动皮层音素/词级拓扑的存活度与语音合成边界 |
| **`T12` 双脑区（`6v + Area 44`）对照集**<br>Dryad: `10.5061/dryad.x69p8czwx` | Willett, Kunz, Shenoy, Henderson et al., *Nature* (2023) | **`T12`**（左半球 `Area 6v` 腹侧前运动皮层 2 阵列 + `Area 44` Broca 区 2 阵列） | 解剖区域消融：检验 `Area 44` 在纯内部默想或认知门控态是否提供独立于 `Area 6v` 的判别信息 |

---

### 2.3 核心数学与安全架构设计（`V7-M1` – `V7-M4`）

#### `V7-M1`：同脑跨范式正交子空间分解（Intent-Execution Subspace Disentanglement）
设受试者（以 `T15` 为基准）在尝试发声态（Overt, $m=1$）与纯内部言语态（Inner, $m=0$）下的去均值神经群体向量为 $\mathbf{z}_t \in \mathbb{R}^{D}$。根据 *Cell* 2025 的神经群体几何发现，我们将表征空间显式正交分解为**交际音素共享子空间 $\mathcal{S}_{\text{phn}}$**、**外显运动增益子空间 $\mathcal{S}_{\text{exec}}$** 与 **私密非交际认知子空间 $\mathcal{S}_{\text{priv}}$**（心算/序列工作记忆）：
$$\mathbf{z}_t = \mathbf{U}_{\text{phn}} \mathbf{s}_t + \mathbf{U}_{\text{exec}} \mathbf{e}_t + \mathbf{U}_{\text{priv}} \mathbf{q}_t + \boldsymbol{\epsilon}_t, \quad \mathbf{U}_{\text{phn}}^\top \mathbf{U}_{\text{priv}} = \mathbf{0}, \;\; \mathbf{U}_{\text{phn}}^\top \mathbf{U}_{\text{exec}} = \mathbf{0}$$
* **低成本跨范式迁移**：冻结 `v6` 训练完备的 `T15` 时空编码器主干，仅在交错对照集 `train` 切分上拟合范式条件增益缩放与 Stiefel 流形正交投影算子 $\Pi_{\text{phn}} = \mathbf{U}_{\text{phn}} \mathbf{U}_{\text{phn}}^\top$，在压制静默工作记忆干扰（$\Pi_{\text{phn}} \mathbf{U}_{\text{priv}} = \mathbf{0}$）的同时把微弱的内部言语轨迹放大对齐至冻结的 `SAPPI` 流形。

#### `V7-M2`：硬件级状态机认知隐私防火墙 `CausalMentalPasswordGate`
直接承接 `v6` 的 `Always-On` 连续神经流与母仓 [Week 11 医疗安全看门狗联锁](https://github.com/INNVATION1/BCI-Research/tree/main/Week_11_Neurodata_Standards_Medical_Safety_and_Compliance) 设计哲学，在声学合成器前部署**硬门控四态有限状态机（FSM）**：

```mermaid
stateDiagram-v2
    [*] --> LOCKED
    LOCKED --> LOCKED: 静默休息 / 心算计数 / 私密默想<br/>(SAPPI 物理置零, 声码器 0.0 输出)
    LOCKED --> UNLOCK_ARMED: 因果关键词流检测到口令前缀<br/>("chitty chitty...")
    UNLOCK_ARMED --> LOCKED: 1.8 s 内未完成全口令后缀或置信度不足
    UNLOCK_ARMED --> UNLOCKED_SPEAKING: 完整匹配口令音素序列<br/>(后验对数似然比 LLR >= tau_open)
    UNLOCKED_SPEAKING --> UNLOCKED_SPEAKING: 连续交际性内部言语 / 尝试发声<br/>(实时驱动 2-Step MeanFlow 发声)
    UNLOCKED_SPEAKING --> LOCKED: 1) 默念上锁词 ("lock voice")<br/>2) 连续静默超时 >= T_timeout (如 8.0 s)<br/>3) 神经信号异常饱和看门狗触发
```

* **零泄露物理保证**：在 `LOCKED` 与 `UNLOCK_ARMED` 状态下，通往 `SAPPI` 与声码器的张量引用在运行时执行**位级硬掩码清零（`sappi_out.zero_()`）且禁止写入任何外部日志或套接字**——即使底层特征流正在经历剧烈的默算或回忆激活，外部听众与下游模块收到的信息熵严格为 **`0.0 bit`**。
* **因果口令似然比检测器（Causal Keyword Spotting via CTC/RNN-T Lattice）**：无需单独训练笨重唤醒模型，直接在 `50 Hz / 12.5 Hz` 因果音素后验流上运行针对指定口令音素串 $\boldsymbol{\pi}_{\text{pwd}} = \text{/CH IH T IY CH IH T IY B AE NG B AE NG/}$ 的滑动窗口前向动态规划，计算相对背景任意音素路径的因果对数似然比 $\text{LLR}_t = \log P(\boldsymbol{\pi}_{\text{pwd}} \mid \mathbf{X}_{t-L:t}) - \log P_{\text{bg}}(\mathbf{X}_{t-L:t})$，支持受试者零重训自定义任意多音节个人精神口令！

#### `V7-M3`：五患者（`T11, T12, T15, T16, T17`）三阶临床失语严重度标度律与脑区消融
与姊妹仓 [`NeuroChimera-Stream`](https://github.com/INNVATION1/NeuroChimera-Stream) 建立的“微电极 $\to$ sEEG $\to$ 头皮 EEG 空间分辨率标度律”形成对称姊妹篇，在统一的因果评估管线与置换检验（`1,000` 次时间块洗牌）下，首次在同一开源代码库内给出**三阶临床瘫痪与言语内化标度律**：

| 临床层级 | 神经行为范式与代表受试者 | 外周肌肉反馈 | 核心量化评估指标 |
| :--- | :--- | :---: | :--- |
| **Level A** | **残余构音尝试发声（Dysarthric Attempted Speech）**<br>代表：`T15`（ALS, ~30 WPM）、`T12`（ALS） | 存在微弱/失真构音运动与本体感觉 | `Raw PER`、流式 `Text WER`、`2-Step MeanFlow` `Whisper WER` |
| **Level B** | **纯内部默想言语（Covert / Inner Speech）**<br>代表：`T12, T15, T16, T17`（*Cell* 2025 队列） | **零外周运动意图**（区分自由默想 vs. 提示默念 vs. 非言语工作记忆） | 同脑 `Overt->Inner` 零样本/少样本 `PER`、主子空间夹角 $\theta_1$、精神密码唤醒 `TPR @ FAR=0` |
| **Level C** | **长期完全闭锁伴无发声（Longstanding Anarthria / LIS）**<br>代表：`T11, T17`（*Cell Reports* 2026，呼吸机依赖） | **长期彻底丧失自然发声与构音反馈** | 音素/小词表分类准确率 vs. 置换显著性阈值 $p < 0.001$、皮层调谐通道存活率与声学合成上限 |

* **解剖分区消融（`T12 Area 6v vs. Area 44`）**：单独激活 `T12` 腹侧前运动皮层（`6v`，`128` 导）、Broca 区（`Area 44`，`128` 导）及全 `256` 导，定量检验 `Area 44` 在纯内部默想与心算抑制中是否提供超越纯运动区的语义/门控增益。

#### `V7-M4`：全静态 `ONNX` 隐私安全闭环与红队攻防交互页
* 将 `CausalMentalPasswordGate` + 正交投影读入层导出为确定性 CPU `ONNX` 状态图，单步开销 `< 0.5 ms`；
* 构建交互式 HTML 评测面板：直观展示一条包含“心算 `7+8+6` $\to$ 背诵数字串 $\to$ 默念精神密码解锁 $\to$ 默想完整英语句子实时合成真人女声 $\to$ 超时自动落锁”的连续时间轴波形、神经子空间能量与门锁状态跳变。

---

### 2.4 `v7` 模块落盘规划、红线单测与定量验收门槛

* **新增包目录**：`src/neuroflow/v7_inner_privacy/`（模型检查点隔离于 `models/checkpoints/v7_inner_privacy/`）
  * `inner_lis_store.py`：Dryad `gf1vhhn1j`（`T12/T15/T16/T17`）与 `vq83bk481`（`T11/T17`）统一零 Pickle 分片存储；
  * `subspace_disentangle.py`：主角度几何分析、Stiefel 正交投影与 `Overt -> Inner` 极速适配器；
  * `mental_password_gate.py`：因果音素序列 `LLR` 口令唤醒器与四态安全联锁状态机 `CausalMentalPasswordGate`；
  * `paralysis_scaling_eval.py`：五患者三阶临床标度律、`Area 6v vs. 44` 消融与 1,000 次置换检验；
  * 入口脚本：`scripts/run_v7_inner_speech_and_privacy.py`，单测套件：`tests/test_f11_v7_inner_and_privacy_gate.py`。
* **专项安全与因果单测硬断言**：
  1. **未解锁态零信息泄露断言（Zero-Bit Privacy Invariant）**：在 `LOCKED` 态向输入端注入任意高幅值随机脉冲或真实句特征，断言输出的 `SAPPI` 与音频采样点逐位恒等于静默零态（`max_abs_leak == 0.0`）；
  2. **严格零未来前瞻断言**：在 $t+1 \dots T$ 注入强密码激活特征，断言 $0 \dots t$ 帧的 `LLR` 与门锁状态位级不变；
  3. **自定义口令热切换断言**：无需重新训练网络权重，传入任意新 ARPAbet 口令串即可在线更新动态规划唤醒模板。

| 验收维度 | 学术参考基准 | **`v7` 目标验收线（Target Gate）** |
| :--- | :---: | :--- |
| **静默心算 / 序列回忆块隐私误解锁率 (`FAR`)** | *Cell* 2025 密码机制 | 全部非言语工作记忆与心算测试块**误解锁出声次数 = `0`**（或连续流 `< 0.1 次/h`） |
| **精神密码 (`"chitty chitty bang bang"`) 唤醒召回率** | *Cell* 2025 `~98.75%` | 严格因果流式检测召回率 **`>= 97.5%`**，单步检测开销 **`< 0.5 ms`** |
| **`T15` 同脑跨范式（`v6 Overt -> Inner`）迁移增益** | 从零单训内部言语基线 | 相对仅用内部言语从零训练，冻结 `v6` 主干 + 正交子空间适配将内部言语 `PER` 相对降低 **`>= 15%`** |
| **五患者（`T11–T17`）三阶标度律统计严谨性** | *Cell* '25 & *Cell Rep* '26 | 全员附 `95%` Bootstrap 置信区间与 `1,000` 次置换检验 $p$ 值，诚实呈现 `LIS` 解码边界 |

---

## 第三部分：Colab Tesla T4（`15 GB VRAM / 12.7 GB RAM`）专属工程适配与执行排期

鉴于主开发与复现实例采用 **Google Colab Tesla T4（Turing `sm_75` · `15.0 GB` 显存 · `12.7 GB` 宿主机内存 · `2 vCPU`）**，且 `v5` 最耗算力的两大重型底座（`LibriTTS-R 100h` `2-Step MeanFlow` 与 8 层 `TriModalB2VFrontend`）已预训练完毕并托管于 Hugging Face（`TYTYZhu/NeuroFlow-Voice-v5`），`v6` 与 `v7` 全程采用**热启动轻量适配器训练**，并内置以下四项 T4 硬件级护栏：

1. **Turing `sm_75` 混合精度精确分流（规避 PyTorch `BF16` 软模拟降速坑）**：
   * Tesla T4（计算能力 `7.5`）具备 `65 TFLOPS` 硬件 `FP16` Tensor Core，但**无原生硬件 `BF16` Tensor Core**（新版 PyTorch 默认 `torch.cuda.is_bf16_supported()` 在 `sm_75` 上开启软模拟会导致严重降速）。
   * 统一按 `major, _ = torch.cuda.get_device_capability()` 自动分流：`major >= 8`（L4 / A100）启用 `bfloat16`；`major == 7`（**T4**）启用**硬件 `float16` + `torch.amp.GradScaler("cuda")`**，同时对数值敏感算子（`CTCLoss`、`RNNTLoss`、日志域 `Sinkhorn` 迭代、在线 `Welford` 方差、`ISTFT`）强制局部 `float32` 执行。
2. **`12.7 GB` 宿主机系统内存（Host RAM）防 OOM 隔离**：
   * 坚持 100% 零 Pickle `numpy.memmap` 按需分页读取（宿主机常驻内存 `< 3.2 GB`）；在训练阶段与 `DualASREvaluator`（`Whisper-small.en` + `Wav2Vec2-Base`）评测阶段之间执行显式模型卸载（`del + gc.collect() + torch.cuda.empty_cache()`），并禁用 T4 上的双仓多进程并发（固定单进程顺序执行）。
3. **`V6-M1` 官方 Keras/TensorFlow `.h5` 独立子进程显存隔离**：
   * 为防止 TensorFlow 默认预占 T4 `90%` 显存引发 PyTorch OOM，官方 `brain2voice_t15_day195.h5` 对照实验强制在**独立短生命周期子进程**（注入 `TF_FORCE_GPU_ALLOW_GROWTH=true`）中运行并落盘 JSON，子进程退出后 `15 GB` 显存 100% 归还 PyTorch。
4. **微批梯度累积与 20 分钟级断点续跑（抗免费/标准版 T4 断连）**：
   * 默认采用 `batch_size = 12, grad_accum = 2`（等效 `batch = 24`，峰值显存 `< 8.0 GB`）；每完成一个子模块自动落盘检查点并增量同步回 Google Drive，任意时刻断线重连均可秒级跳过已完结步骤。

| 执行阶段 | 核心交付物（基于 `v5` 开源权重热启动） | 峰值显存 / 新增下载 | **Colab T4 (`15 GB`) 实测级预算** |
| :--- | :--- | :---: | :---: |
| **Stage 1（`v6` 数据与官方基线 · `V6-M1`）** | 拉取 `TYTYZhu/NeuroFlow-Voice-v5` + 解包盘中 `t15_control_experiment.zip` 建库 + 独立子进程跑通 `day195` 官方 `.h5` 对比 | `< 3.5 GB` / `0 GB` 数据 | **`~15–20 min`** |
| **Stage 2（`v6` 主动表现力与 `Mode S1.5` · `V6-M2/M3`）** | 冻结 `v5` 声学先验，训练主动韵律残差门控 + 轻量流式 `RNN-T` 头（`4D` 格点 `< 40 MB`）与 `INT8` 紧凑词格重打分 | `< 7.8 GB` / `< 0.3 GB` | **`~45–65 min`** |
| **Stage 3（`v6` 跨年零标签自愈与 `Always-On` · `V6-M4/M5`）** | `SinkhornLoRASessionReadIn` 2025 5-Session 前瞻自愈曲线 + `Always-On` 连续流评测 + `06` 评估白皮书与试听页 | `< 5.0 GB` / `0 GB` 数据 | **`~30–40 min`** |
| **Stage 4（`v7` 内部言语与认知防火墙 · `V7-M1..M4`）** | 拉取 Dryad `gf1vhhn1j` & `vq83bk481` + `CausalMentalPasswordGate` + 5 患者标度律白皮书与交互攻防页 | `< 7.5 GB` / `~15–22 GB` | **`~2.5–3.5 h`**（分会话增量缓存） |
| **母仓同步（[BCI-Research](https://github.com/INNVATION1/BCI-Research) 课程联动）** | 在母仓 `Week_09` 补充原创合规文献精读笔记（拆解 Wairagkar *Nature* 2025 副语言控制与 Kunz *Cell* 2025 内部言语密码锁），同步 `git subtree` 双镜像分支 | — / `0 GB` | 本地 CI 秒级校验 |
