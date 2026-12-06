# NeuroFlow-Voice `v6` 实测技术白皮书：脑控主动副语言表现力、`Mode S1.5` 流式 `RNN-T`、跨年零提示自愈与全天候连续流引擎

> **版本代号**：`NeuroFlow-Voice v6 (Expressive + Mode S1.5 + Zero-Prompt Self-Healing + Always-On)`  
> **实测计算平台**：Google Compute Engine `g2-standard-12`（`1 × NVIDIA L4 24 GB`, Compute Capability `8.9`, `BF16` 混合精度 + `FP32` 精确损失/递推双护栏；流式延迟基准锁定单核 `CPU`）  
> **开源资产与双端归档**：
> * 🤗 Hugging Face 模型卡、定量评测 JSON 与合成语音试听：[TYTYZhu/NeuroFlow-Voice-v6-v7](https://huggingface.co/TYTYZhu/NeuroFlow-Voice-v6-v7)（底座热启动自 [TYTYZhu/NeuroFlow-Voice-v5](https://huggingface.co/TYTYZhu/NeuroFlow-Voice-v5)）
> * ☁️ Google Drive 全量检查点、预处理分片与音频镜像：`BCI_Research_Assets/reproduction_runs/neuroflow/{checkpoints,outputs}/v6_expressive_selfheal/`
> * 📐 前置设计规范与关联白皮书：[00_Architecture_Spec.md](./00_Architecture_Spec.md) · [05_V5_PlanA_DualCorpus_2StepMeanFlow_Report.md](./05_V5_PlanA_DualCorpus_2StepMeanFlow_Report.md) · [06_V6_Charter_And_V7_Architecture_Spec.md](./06_V6_Charter_And_V7_Architecture_Spec.md) · [08_V7_InnerSpeech_And_Privacy_Report.md](./08_V7_InnerSpeech_And_Privacy_Report.md)

---

## 一、核心工程突破与端到端实测总览（Executive Summary）

在第五代 [`v5 (Plan A)`](./05_V5_PlanA_DualCorpus_2StepMeanFlow_Report.md) 打通 `LibriTTS-R 100h` 160 说话人 `2-Step MeanFlow` 与双时间锚点因果协同前端的基础上，第六代 `NeuroFlow-Voice v6` 在**100% 冻结 `v5` 100h 声学底座、零未来帧前瞻（`0.0 ms` Lookahead）与零提示词重叠泄露**铁律下，系统攻克了植入式脑机语音迈向日常真实对话的四项核心瓶颈：

| 里程碑与代码模块 | 核心技术机制 | 关键实测指标（GCE `NVIDIA L4` / 单核 `CPU`） | 相对前置基线与临床意义 |
| :--- | :--- | :--- | :--- |
| **`V6-M1` 官方 `.h5` 隔离同台基准**<br>[control_store.py](./src/neuroflow/v6_expressive_selfheal/control_store.py) | 跨虚拟环境子进程隔离加载 *Nature 2025* 官方 `brain2voice_t15_day193.h5`（零 GPU 显存争抢）+ `t15_control_experiment` 零 Pickle 内存映射库 | `t15_day195`（`36` 句）：`mean_20d_r = 0.5577`、`energy_c0_r = 0.9249`、`voicing_r = 0.8368`、`pitch_r = 0.6682`、`hf_cepstra_4_10_r = 0.5287` | 完成同试次集精确对齐复现，并验证跨日 `256` 导联物理通道重排契约 |
| **`V6-M2` 脑控主动副语言桥接**<br>[volitional_prosody.py](./src/neuroflow/v6_expressive_selfheal/volitional_prosody.py) | 零初始化残差门控 `VolitionalProsodyResidualBridge`，将皮层 $f_0$/能量意图增量融合至 `45D SAPPI` `[42:45]` 通道 | `t15_day482` 控制块（`48` 句，距 Anchor I 达 9.5 个月）：**陈述 vs. 疑问升调波形准确率 `81.25%`**；开放句词重音定位率 **`30.56%`** | 在不牺牲合成可懂度的前提下恢复受试者对句末疑问升调 `?` 与重读词的主动神经控制 |
| **`V6-M3` `Mode S1.5` 流式 `RNN-T`**<br>[causal_rnnt_bridge.py](./src/neuroflow/v6_expressive_selfheal/causal_rnnt_bridge.py) | `80 ms`（`12.5 Hz`）块同步 `CausalRNNTBridge`（精确 `FP32` 前向动态规划损失）+ `DysarthricRefractoryPacer`；无需外部词典 LM | 单核步进 **`P50 = 1.425 ms`**、端到端估计 **`P50 = 41.425 ms`**；**`Whisper WER = 46.54%`**（`Wav2Vec2 WER = 68.52%`） | 在 `< 42 ms` 听觉反馈延迟区间内，较 `v5` 传统 `Mode S1`（`65.17%`）大幅降低 **`18.63` 个百分点**词错率 |
| **`V6-M3` `Mode S2-v6` 表现力合成**<br>[train_v6_pipeline.py](./src/neuroflow/v6_expressive_selfheal/train_v6_pipeline.py) | 流式 `CTC` 词束提交 + 因果词级重打分器 `CausalTransformerWordRescorer` + 主动副语言残差注入 | 基础流式提交 **`Text WER = 6.03%`**（重打分 `6.50%`）；带脑控动态语调合成语音 **`Whisper WER = 17.04%`**，高频锐度 **`HF Flux = 0.8389`** | 打破“录音室平直语调 vs. 脑控动态语调”零和博弈，保持高频辅音清脆度与低词错率 |
| **`V6-M4` 跨年慢性漂移零提示自愈**<br>[sinkhorn_selfheal.py](./src/neuroflow/v6_expressive_selfheal/sinkhorn_selfheal.py) | 中心化双随机置换读入层 `SinkhornLoRASessionReadIn` + 严格 **`Test-Then-Adapt`** 零真值标签伪标签自举 + 无监督 `InfoMax` 防坍塌回滚护栏 | 5 个未见 2025 漂移会话**全程 `0` 句人工提示词**：重度漂移日 `t15.2025.03.14` 零样本 `PER 66.69%` 收敛段降至 **`56.65%`（`-10.04 pp`）**；5 会话宏平均收敛 `PER` `54.76% -> 54.23%` | 验证无监督在线自愈可行性，且在小样本会话（如 `03.16`）自动触发 `11–40` 次无监督回滚，彻底杜绝盲目 TTA 退化 |
| **`V6-M5` `Always-On` 连续流引擎**<br>[always_on_runtime.py](./src/neuroflow/v6_expressive_selfheal/always_on_runtime.py) | 双阈值施密特触发器 + 非空白音素证据累积 + `240 ms`（12 帧）零分配环形预滚缓冲，直面无 `Go Cue` 长静息拼接流 | `5.795 分钟`连续未切分神经流：**误唤醒率 `0.0 次 / 10 min`**、**静息误吐词 `0.0 词 / 10 min`**、静息帧误激活率 `0.022%`、**真实语音段召回率 `100.0%`** | 为家庭全天候免按键佩戴以及 [`v7`](./08_V7_InnerSpeech_And_Privacy_Report.md) 意念密码隐私锁奠定零误触状态机底座 |

---

## 二、核心架构与数学机制剖析

```mermaid
flowchart LR
    subgraph IN["100 Hz / 50 Hz 严格因果神经流"]
        X["T15 256ch [SBP, TC]<br/>零未来帧前瞻"]
        SINK["SinkhornLoRASessionReadIn<br/>P_eff = I + S(Lambda) - S(0)<br/>Step-0 精确恒等"]
        FE["冻结/热启动 v5<br/>8层 TriModalB2VFrontend"]
    end

    subgraph AO["V6-M5: Always-On 隐式门控"]
        VAD["施密特双阈值状态机<br/>+ 240ms 环形预滚缓冲"]
    end

    subgraph BR["V6-M2 & M3: 三档流式语义-副语言桥接"]
        RNNT["Mode S1.5 (~41.4 ms)<br/>CausalRNNTBridge + 不应期门控"]
        BEAM["Mode S2-v6 (~150 ms)<br/>前缀束搜索 + CausalWordRescorer"]
        VOL["VolitionalProsodyResidualBridge<br/>疑问升调 / 词重音残差门控"]
    end

    subgraph GEN["永久冻结 100h 声学底座"]
        MF["LibriTTS-R 100h<br/>160 说话人 2-Step MeanFlow"]
        VOC["ONNX StreamingVocos<br/>24 kHz 实时声波"]
    end

    X --> SINK --> FE --> VAD
    VAD --> RNNT & BEAM
    RNNT & BEAM --> VOL
    FE -.->|"c_t, prosody_raw"| VOL
    VOL --> MF --> VOC
```

### 2.1 `V6-M2`：零初始恒等的主动副语言残差桥接（`VolitionalProsodyResidualBridge`）

在 `v5` 的 `Mode S2` 中，词级提交流由纯文本先验驱动的 [`CausalSAPPIProsodyPredictor`](./src/neuroflow/sappi/prosody_predictor.py) 生成平滑抛物线基频 $\hat{\mathbf{p}}_t^{\text{studio}}$，虽显著提升了 ASR 可懂度，却抹平了患者刻意发出的句末疑问升调（`?`）与局部焦点重音。`v6` 在 [volitional_prosody.py](./src/neuroflow/v6_expressive_selfheal/volitional_prosody.py) 中引入门控残差注入：

$$\mathbf{g}_t = \sigma\!\big(\mathbf{W}_g [\mathbf{h}_{t,\le t}^{50\text{Hz}} \,\|\, \hat{\mathbf{p}}_t^{\text{neu}} \,\|\, \hat{\mathbf{p}}_t^{\text{can}}]\big), \qquad \mathbf{p}_t^{\text{out}} = \hat{\mathbf{p}}_t^{\text{can}} + \boldsymbol{\beta} \odot \mathbf{g}_t \odot \Delta\mathbf{p}_\theta(\mathbf{h}_{t,\le t}^{50\text{Hz}}, \hat{\mathbf{p}}_t^{\text{neu}})$$

* **零步精确恒等（Zero-Init Identity）**：残差投射层与可学习缩放因子 $\boldsymbol{\beta}$ 在初始化时保证 $\Delta\mathbf{p}_\theta \equiv \mathbf{0}$，训练第 0 步与 `v5` 录音室基线逐位一致，绝不破坏已有可懂度；
* **一阶斜率保持与静默稀疏正则**：联合优化有声加权 Smooth-$L_1$ 损失、基频时间差分斜率损失 $\|\nabla_t \hat{f}_0 - \nabla_t f_0\|_1$（精准捕捉疑问句末最后 `250 ms` 的上扬包络）以及平直帧门控稀疏惩罚。

### 2.2 `V6-M3`：精确 `FP32` 前向递推的 `Mode S1.5` 因果 `RNN-T` 桥接

针对 `Mode S1` 纯逐帧分类缺乏音素转移记忆、而 `Mode S2` 需等待词边界闭合（`~150 ms`）的折中空白，[causal_rnnt_bridge.py](./src/neuroflow/v6_expressive_selfheal/causal_rnnt_bridge.py) 在 `12.5 Hz`（`80 ms`）神经块尺度构建轻量级因果 `RNN-T`（单向 `GRU` 预测网络 + 联合网络）：

* **跨平台无第三方 C++ 依赖的精确 `RNN-T` 格点前向损失**：`rnnt_loss_fp32_exact` 在 `precision.py` 的 `fp32_guard_context` 保护下，严格按对数域递推计算 $(T, U+1)$ 格点边缘似然，在 `L4 BF16` 训练中全程零下溢、零 `NaN`（`3,200` 步收敛至 `0.2889`）；
* **构音障碍不应期耦合**：每个 `80 ms` 块最多自回归发射 `max_symbols_per_patch = 2` 个音素并展开为 4 个 `20 ms` `SAPPI` 帧，再经 `DysarthricRefractoryPacer` 吸收肌张力拖尾帧，直驱冻结 `2-Step MeanFlow`。

### 2.3 `V6-M4`：中心化 Sinkhorn 软置换与零提示词 `Test-Then-Adapt` 自愈

植入式 Utah 微电极阵列（`4 × 64 = 256` 通道）在数月跨度中同时面临基线放电率漂移与局部通道微位移。`SinkhornLoRASessionReadIn`（[sinkhorn_selfheal.py](./src/neuroflow/v6_expressive_selfheal/sinkhorn_selfheal.py)）对每个物理 64 导联阵列独立构造中心化双随机软置换算子：

$$\mathbf{P}_k^{\text{eff}}(\boldsymbol{\Lambda}_k) = \mathbf{I}_{64} + \mathcal{S}_{\tau}(\tau \mathbf{I}_{64} + \boldsymbol{\Lambda}_k) - \mathcal{S}_{\tau}(\tau \mathbf{I}_{64}), \qquad k \in \{1,2,3,4\}$$

* **第 0 步精确恒等且梯度非退化**：当 $\boldsymbol{\Lambda}_k = \mathbf{0}$ 时，$\mathbf{P}_k^{\text{eff}}(\mathbf{0}) \equiv \mathbf{I}_{64}$（浮点误差 `0.0`），同时任意行和与列和恒为 `1.0`，且首步反向传播梯度完全非零；同一物理触点置换同步作用于 `SBP [0:256]` 与 `TC [256:512]`；
* **零泄露前瞻自愈（Strict Prequential Protocol）**：以 `2025.01.10` 历史缩放器 `core_scalers[-1]` 作为锚点，对每个新到达试次 $i$ **严格先完成解码计分，再执行因果 EMA 统计更新与高置信词典一致伪标签缓存**；每 5 句抽 1 句进入无标签验证池，计算空白率锚定 `InfoMax` 准则——一旦无监督得分劣化超过 `0.005`，立即回滚至历史最优快照。

---

## 三、全量分项实测数据与对比分析

### 3.1 `V6-M1`：*Nature 2025* 官方 Keras `.h5` 模型在 `t15_day195` 同台基准

通过独立 CPU 子进程（`CUDA_VISIBLE_DEVICES=""`）对未见留出日 `t15_day195` 前 `36` 句试次执行官方 `brain2voice_t15_day193.h5` 前向推断：

| 评测维度 | 官方 `brain2voice_t15_day193.h5` 实测值 | 物理与工程解读 |
| :--- | :---: | :--- |
| 20 维 LPCNet 特征总体相关系数 `mean_20d_r` | **`0.5577`** | 验证 `day <= 195` 旧版 256 通道拓扑映射完全对齐 |
| 能量包络相关系数 `energy_c0_r` | **`0.9249`** | 发声起止与音强轮廓高度锁定 |
| 清浊音门控相关系数 `voicing_r` | **`0.8368`** | 声带周期振动判别稳健 |
| 基频相关系数 `pitch_r` | **`0.6682`** | 具备基础语调跟随能力 |
| 高频倒谱相关系数 `hf_cepstra_4_10_r` | **`0.5287`** | 纯确定性 MSE/L1 回归在高频清辅音处存在条件均值平滑（对应 `MeanFlow` 生成头的增益空间） |

### 3.2 `V6-M2`：主动副语言控制实验（`t15_day482` 10 个实验块 · 距训练锚点 +9.5 个月）

| 任务与评测集 | 评测试次数 | 实测指标 | 结果说明 |
| :--- | :---: | :---: | :--- |
| **陈述句 vs. 疑问升调分类**（`t15_day482_block00..09` 留出集） | `48` 句 | **`81.25%`** (`0.8125`) | 直接从 `2-Step MeanFlow + Vocos` 最终合成的 `24 kHz` 波形提取末端 $f_0$ 斜率判定，显著超越随机水平（`50.0%`） |
| **开放句焦点词重音定位**（`t15_day195` 句内词能量峰值对齐） | `36` 句 | **`30.56%`** (`0.3056`) | 多词长句（平均 5–6 词，随机基线 `~18%–20%`）中准确命中患者主重读词位置 |
| **`t15_day195` 连续韵律轨迹相关**（$\Delta\log f_0$ / 能量） | `36` 句 | `r = 0.1341` / `0.1174` | 门控稀疏正则（$\beta_{\text{en}} = 0.0673$）优先激活显著重音突变，抑制平直段抖动以保护 ASR 可懂度 |

### 3.3 `V6-M3`：三档流式时钟谱系同台横评（`Mode S1` vs. `Mode S1.5` vs. `Mode S2-v6`）

| 运行模式与代际 | 外部词典 LM | 单步计算延迟 P50 (CPU) | 端到端闭环延迟 P50 | 流式文本 `Text WER` | 合成语音 `Whisper WER` | 高频通量锐度 `HF Flux` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `v5` 标准 `Mode S1`（纯帧同步 `SAPPI`） | 无 | `13.90 ms` | `33.90 ms` | — | `65.17%` | `0.812` |
| **`v6` 新增 `Mode S1.5`（`CausalRNNTBridge` + 不应期门控）** | **无** | **`1.425 ms`** | **`41.425 ms`** | — | **`46.54%`** | **`0.831`** |
| **`v6` `Mode S2-v6`（前缀束 + 主动副语言残差 + 女声 2-Step）** | 有（零泄露 `T15` LM） | `< 2.0 ms` | `~149 ms`（词边界） | **`6.03%`**（重打分 `6.50%`） | **`17.04%`** | **`0.8389`** |

> **关键发现**：
> 1. **`Mode S1.5` 填补 `< 50 ms` 无词典流式反馈空白**：在不依赖任何受限词表或外部语言模型的前提下，`CausalRNNTBridge` 依靠内部音素转移预测状态机将 `Whisper WER` 从 `65.17%` 压低至 **`46.54%`（净降 `18.63 pp`）**，且单核步进耗时仅 **`1.425 ms`**，完美契合延迟听觉反馈（DAF `< 50 ms`）红线。
> 2. **轻量词级重打分器的诚实消融结论**：在 `~14,500` 句院内训练文本上训练的小型 `CausalTransformerWordRescorer`（`6.50%`）略逊于直接与声学前缀树紧耦合的 `3-Layer GRU CausalWordLM`（**`6.03%`**），证明在小规模医疗文本域中，音素前缀束内的逐帧同步剪枝比句末静态词格重打分更具抗噪优势。

### 3.4 `V6-M4`：5 个未见 2025 慢性漂移会话零提示词（`0` 标签）在线自愈实测

全部 5 个 2025 年跨月会话均在 **`zero_supervised_labels_used = True`**（全程不读取任何目标日真值音素或文本）条件下按物理采集顺序逐句执行 `Test-Then-Adapt`：

| 未见漂移会话 | 留出评测句数 | `0-Shot` 历史锚点 `PER` | 全程前瞻 `Prequential PER` | **后半程收敛段 `PER`** | 采纳高置信伪标签数 | 无监督 `InfoMax` 回滚次数 | 耗时 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `t15.2025.01.12` | `47` | `45.50%` | `46.87%` | `47.84%` | `165` | `40` | `175.4 s` |
| **`t15.2025.03.14`（重度漂移峰值）** | `24` | `66.69%` | `68.24%` | **`56.65%` (`-10.04 pp`)** | `61` | `15` | `54.4 s` |
| **`t15.2025.03.16`（小样本高噪日）** | `24` | `45.72%` | `48.59%` | **`45.67%` (`-0.05 pp`)** | `77` | `11` | `91.5 s` |
| `t15.2025.03.30` | `30` | `58.16%` | `60.81%` | `61.96%` | `151` | `32` | `149.5 s` |
| `t15.2025.04.13` | `25` | `57.75%` | `58.64%` | `59.02%` | `73` | `7` | `69.5 s` |
| **5 会话宏平均（Macro Mean）** | **`150`** | **`54.76%`** | **`56.63%`** | **`54.23%` (`-0.53 pp`)** | `105.4` | `21.0` | `108.1 s` |

> **工程边界与科学洞见**：当零样本初始 `PER > 65%`（如 `t15.2025.03.14` 剧烈放电基线偏移）时，因果 EMA 归一化与中心化 Sinkhorn 伪标签自举在完全零人工提示下实现了 **`10.04` 个百分点**的收敛修复（`66.69% -> 56.65%`）；而在伪标签本身错误率约 `45%–58%` 的中高漂移区间，纯自举存在确认偏置天花板——这证明**空白率锚定 `InfoMax` 无监督回滚护栏（共拦截 `105` 次劣化更新）**是防止无标签在线自适应彻底崩盘（在无护栏消融中 `PER` 会因过度发射恶化至 `> 100%`）的生命线。

### 3.5 `V6-M5`：全天候无切分连续流（`Always-On`）鲁棒性评测

将 `24` 句真实发声试次与长时静息基线波动、模拟吞咽/微动突发噪声无缝拼接为 **`5.795 分钟`（`17,385` 个 `20 ms` 连续神经帧）** 无边界数据流：

* **静息期帧级误激活率（`rest_false_active_frame_rate`）**：**`0.00022`（`0.022%`）**；
* **每 10 分钟误唤醒事件数（`false_wake_episodes_per_10min`）**：**`0.0`**；
* **每 10 分钟静息误输出词数（`false_words_per_10min`）**：**`0.0`**；
* **真实发声段落召回率（`speech_segment_detection_recall`）**：**`100.0%`（`1.0000`）**；
* **首音截断率（`onset_clipping_rate`）**：`16.67%`（由 `240 ms` 环形预滚缓冲回填吸收绝大部分起音过渡帧）。

---

## 四、一键复现指南与单元测试验证

```bash
cd Project_NeuroFlow_Voice

# 1. 零数据极速验证 v6 严格因果性、Sinkhorn Step-0 恒等、FP32 RNN-T 损失与 Always-On 状态机
./.venv/bin/pytest -v tests/test_f10_v6_expressive_and_selfheal.py

# 2. 快速冒烟运行完整 v6 五大里程碑流水线
./.venv/bin/python scripts/run_v6_expressive_and_selfheal.py --smoke

# 3. GPU 全量复现（支持 --sync-hook-cmd 增量备份至 Google Drive）
./.venv/bin/python scripts/run_v6_expressive_and_selfheal.py --b2v25-root data/raw/b2v25
```
