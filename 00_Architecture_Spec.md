# NeuroFlow-Voice 系统架构设计说明书（v1 → v5 核心主干 + Clinical iEEG 新主线 & v6/v7 探索归档）
## —— 多头因果神经编码 × 45D SAPPI / 密集残差 × 1-Step MeanFlow（Vocos Mel & Kyutai Mimi 双空间）实时脑机语音合成系统

> **项目定位**：面向 `< 50 ms` 延迟听觉反馈（DAF）红线的下一代端到端流式脑机语音假体独立工程  
> **核心科学命题**：在严格零未来前瞻（Zero Future Lookahead）约束下，融合 **Brain2voice 2.0 多任务语义锚定前端** 与 **少步/一步帧级因果条件流匹配后端（Frame-Causal OT-CFM & 1-Step MeanFlow）**，并在统一前端下正面横评 **Space A（`Vocos 24 kHz 100-bin Log-Mel`）** 与 **Space B（`Kyutai Mimi 24 kHz 12.5 Hz 全因果神经 Codec 连续潜空间`）**。

---

## 一、背景动机与三代脑机语音合成架构演进

| 代际与代表工作 | 核心映射拓扑 | 端到端延迟 | 音色与可懂度核心瓶颈 |
| :--- | :--- | :--- | :--- |
| **第一代：纯连续确定性回归**<br>（Wairagkar et al., *Nature* 2025） | 因果解码器 $\to$ L1/MSE 连续声学特征 $\to$ LPCNet | `< 15 ms` | **均值塌缩（Mean-Collapse Blurring）**：在多峰条件声学分布上最小化均方/L1误差导致清辅音爆破与高频共振峰严重模糊（人工听写 `WER = 43.75%`） |
| **第二代：多头离散锚定 + GAN**<br>（*Brain2voice 2.0*, 2026；Littlejohn et al., *Nat. Neurosci.* 2025） | 因果 Transformer + 音素/RVQ 头 + 多尺度 GAN $\to$ LPCNet；或 80 ms RNN-T $\to$ Speech Units $\to$ HiFi-GAN | `10 ms` – `~1 s` | GAN 多尺度对抗训练在单被试漂移数据上极易失稳；LPCNet 受限于 16 kHz 手工倒谱音色上限；RNN-T 离散单元存在块滞后 |
| **第三代（本项目 `NeuroFlow-Voice`）**<br>**多头因果编码 × 帧级因果流匹配** | **RoPE 因果 Transformer（环形 KV-Cache + Masked SSL + 软音素/韵律锚定）** $\times$ **Frame-Causal OT-CFM（2/4步）& 1-Step MeanFlow** $\to$ **Space A (`Vocos`) / Space B (`Kyutai Mimi`)** | **Space A: `~32–45 ms`**<br>**Space B: `~82–90 ms`** | **无对抗博弈稳定训练** + **音素软嵌入防语义幻觉** + **一步/两步采样保留锐利清辅音与原生脑控语调** |

---

## 二、总体四层因果流式架构（Dual-Space × Multi-Step/One-Step Matrix）

![NeuroFlow-Voice v1–v4 端到端因果流式模型架构](./docs/assets/neuroflow_architecture.svg)

<details>
<summary>📐 点击展开文本版 Mermaid 架构图（可编辑源码对照）</summary>

```mermaid
flowchart LR
    subgraph L1["Layer 1: 严格因果神经信号前端 (50 Hz / 20 ms)"]
        N_B2T["皮层内 256 导脉冲 (T15 Area 6v)<br/>半高斯因果 FIR 平滑"]
        N_SEEG["颅内 sEEG (Dutch sub-03)<br/>双极导联 + 70-150 Hz 双子带 HG + 运动电位"]
    end

    subgraph L2["Layer 2: 多任务因果编码主干 (CausalMultimodalFrontend)"]
        ADA["Day/Session-Specific Softsign Adapter"]
        TFM["6层 RoPE 因果滑窗 Transformer<br/>(d=384, Ring KV-Cache 单帧 O(W) 推理)"]
        SSL["辅助头 1: Masked Neural Span SSL<br/>(仅训练期重构遮挡帧, 推理零开销)"]
        PHN["辅助头 2: 41类帧级音素锚定头<br/>(CTC + 帧对齐 CE -> Soft Phoneme Embedding)"]
        PRO["辅助头 3: 连续韵律头<br/>(log F0 + Energy + VAD)"]
        COND["多模态条件融合向量 c_t"]
    end

    subgraph L3["Layer 3: 帧级因果生成头三路同台消融 (物理帧轴 100% 因果)"]
        H0["Head 0: Deterministic L1 Baseline<br/>(复现条件均值模糊)"]
        H1["Head 1: Frame-Causal OT-CFM<br/>(NFE = 2 / 4 Midpoint ODE)"]
        H2["Head 2: 1-Step MeanFlow / 一致性自蒸馏<br/>(NFE = 1 一步直出, < 1.5 ms)"]
    end

    subgraph L4["Layer 4: 双声学流形与流式波形重建后端 (24 kHz)"]
        SPA["Space A: 100-bin Log-Mel (50 Hz)<br/>15:8 因果插值 + Overlap-Add Streaming Vocos"]
        SPB["Space B: Kyutai Mimi 连续潜空间 (12.5 Hz / 80 ms)<br/>零泄露正交白化子空间 + 全因果 Mimi 解码器"]
    end

    N_B2T --> ADA
    N_SEEG --> ADA
    ADA --> TFM
    TFM -.-> SSL
    TFM --> PHN
    TFM --> PRO
    TFM --> COND
    PHN --> COND
    PRO --> COND
    COND --> H0 & H1 & H2
    H0 & H1 & H2 --> SPA & SPB
```

</details>

---

## 三、关键数学与工程设计细节

### 3.1 双声学流形（Space A vs. Space B）严格时间对齐设计
1. **Space A（`VocosMelSpace` · 超低延迟高解析频谱流形）**：
   * 采样率 `24,000 Hz`，目标维度 `100` 维对数梅尔谱，与神经输入保持 **1:1 帧同步（`50 Hz`，每帧 `20 ms` = `480` 采样点）**。
   * 在送入 `Vocos`（原生 `hop_length = 256`，即 `93.75 Hz`）前，通过严格的**两点因果线性插值器**（仅利用 `(mel_{t-1}, mel_t)`，绝对不读取 `mel_{t+1}`）按精确有理数比 `15 : 8` 上采样至 `93.75 Hz`，并以因果历史帧缓冲 + `10.67 ms` Hann 窗 Overlap-Add 消除块边界相位跳变。
2. **Space B（`MimiCodecLatentSpace` · 全因果神经音频编解码器潜空间）**：
   * 基于 `kyutai/mimi`（`24,000 Hz`），原生帧率为 **`12.5 Hz`（每帧 `80 ms` = `1,920` 采样点）**，与 `50 Hz`（`20 ms`）神经特征形成**精确 `4 : 1` 整数锁相**（每 4 个 `20 ms` 神经帧聚合成 1 个 `80 ms` 条件帧）。
   * 提取 `quantizer.decode(codes)` 处的 `512` 维语义+声学联合连续潜表示，并严格仅在 `train` 切分上拟合正交主子空间白化投影（`512 -> D_proj`，使各维均值为 0、方差为 1 且正交去相关），与标准高斯先验 $\mathcal{N}(0, I)$ 最优传输路径天然契合；解码阶段逆投影回 `512` 维直驱全因果 `MimiModel` 解码器。

### 3.2 多任务因果神经前端（防过拟合与防幻觉双重锁）
* **环形 KV-Cache 滑窗因果自注意力**：限制最大历史上下文窗口 $W = 40$ 帧（`800 ms`），支持全序列并行因果掩码训练与在线 `step(x_t, cache)` 单帧递推（批处理与逐帧流式最大数值偏差 `< 1e-5`）。
* **软音素锚定条件化（Soft Phoneme Conditioning）**：
  $$\mathbf{e}_t^{\text{phn}} = \text{Softmax}(\mathbf{z}_t^{\text{phn}}) \mathbf{W}_{\text{emb}}, \quad \mathbf{c}_t = \text{Proj}\big([\mathbf{h}_t \,\|\, \mathbf{e}_t^{\text{phn}} \,\|\, \hat{\mathbf{p}}_t]\big)$$
  将帧级音素后验期望嵌入显式注入流匹配条件向量 $\mathbf{c}_t$，确保生成模型仅负责补充共振峰锐度与自然音色纹理，而不发生跨词语义篡改。

### 3.3 帧级因果 OT-CFM 与 1-Step MeanFlow 统一框架
严格区分**物理帧时间轴 $t \in \{1, \dots, T\}$**（100% 因果掩码，仅看 $\le t$）与**流传输时间轴 $\tau \in [0, 1]$**：
1. **Frame-Causal OT-CFM（`Head 1`）**：
   插值状态 $\mathbf{x}_\tau = (1 - \tau)\mathbf{x}_0 + \tau \mathbf{x}_1$（$\mathbf{x}_0 \sim \mathcal{N}(0, I)$），最小化条件直线速度场回归损失：
   $$\mathcal{L}_{\text{CFM}} = \mathbb{E}_{\tau, \mathbf{x}_0, \mathbf{x}_1} \big\| \mathbf{v}_\theta(\mathbf{x}_{\tau, \le t}, \tau, \mathbf{c}_{\le t}) - (\mathbf{x}_1 - \mathbf{x}_0) \big\|_2^2$$
   在线流式推理采用 `NFE = 2` 或 `NFE = 4` 中点/欧拉因果求解器。
2. **1-Step MeanFlow / 轨迹自蒸馏（`Head 2`, `NFE = 1`）**：
   学习区间 $[r, \tau]$ 上的平均速度场 $\mathbf{u}_\theta(\mathbf{x}_\tau, r, \tau, \mathbf{c}_{\le t})$，通过教师轨迹一致性与 MeanFlow 恒等约束使单步映射 $\hat{\mathbf{x}}_1 = \mathbf{x}_0 + \mathbf{u}_\theta(\mathbf{x}_0, 0, 1, \mathbf{c}_{\le t})$ 一步直达目标声学流形，将生成头在线推理压缩至单次前向（`< 1.5 ms`）。

---

## 四、整体解耦训练与校准流程（Phase 1 → Phase 2 → v3 → v4 → v5 → v6/v7）

为了兼顾**真人多说话人声学保真度**、**跨月神经信号漂移鲁棒性**、**跨被试/跨模态零重训迁移能力**与 **`10 ms` 级高时空精度声学合成**，`NeuroFlow-Voice` 采用严格解耦的渐进式训练与冻结策略：

![NeuroFlow-Voice 全阶段解耦训练与跨脑迁移流程图](./docs/assets/neuroflow_training_pipeline.svg)

### 4.1 Phase 1：真人多说话人 `1-Step MeanFlow` 声学先验底座（训练后永久冻结）
* **数据与特征构建**（[`libritts_sappi.py`](./src/neuroflow/acoustic_prior/libritts_sappi.py)）：在 `LibriTTS-R` `25.00 小时`（`19,664` 句、40 位平衡男女说话人）上，通过 `20 ms` MAP 声学变点对齐构造标准 `45D SAPPI` 输入，并注入 `25%` 构音障碍慢语速增强（长塞音自动衰减至静音以消除连续嘶声），同步生成 Space A（`Vocos 100-bin Log-Mel @ 50 Hz`）与 Space B（`Kyutai Mimi 64D` 仅训练集 SVD 正交白化流形 `@ 12.5 Hz`）零 Pickle `numpy.memmap` 分片缓存。
* **教师蒸馏与一步均值流**（[`train_prior.py`](./src/neuroflow/acoustic_prior/train_prior.py)）：先训练 `Frame-Causal OT-CFM` 教师模型，再通过有界 $\hat{\mathbf{x}}_1$ 端点参数化、无分类器引导（CFG）烘焙与频谱共振峰斜率/时间调制双梯度损失蒸馏出 `OneStepMeanFlowHead`（逐层 `AdaLN-Zero` 调制 40 位说话人音色）。训练完成后**永久冻结全部 Phase 1 权重**。

### 4.2 Phase 2：纵向自监督预训练与 5 个未来月极速漂移校准
* **Stage 2A（无监督纵向表征）**：在 `B2T25`（`T15`）前 `40` 个纵向 Session 上，以 `Masked Neural Span SSL`（`18%` 连续片段掩码、`span_len = 3`）训练 `SessionAffineReadIn` 与 6 层 RoPE 因果 Transformer（锁定 `FP32` + $\mu$P 学习率上界 + `AdamW eps=1e-4`）。
* **Stage 2B（多任务音素/韵律监督）**：联合训练 `41` 类音素锚定头（`CTC` + 帧对齐 `CE`）与 `3D` 因果韵律头，直接输出 `45D SAPPI` 对接已冻结的 Phase 1 `1-Step MeanFlow`（在相同 6-Session 未见盲测集上，`PER` 由 `18.72%` $\to$ `16.03%` $\to$ `14.04%`）。
* **Stage 2C（跨月漂移 5 分钟校准）**：面对相隔 `5.5–8.5` 个月的 5 个未来测试 Session，冻结 **`> 99%` 主干参数**，仅用每个 Session 的前 `50` 句（`~5 分钟`）微调新 Session 的读入适配器，平均 `PER` 由从零训练的 `79.74%` 降至 `41.68%`。

### 4.3 v3 Route 1：零重训高可懂度桥接与非线性慢漂移适应
在不改动任何 Phase 1 与 Phase 2 主干权重的前提下，升级 `Mode S2` 词边界出声通路与慢性漂移读入层：
1. **Route 1A（[`prosody_predictor.py`](./src/neuroflow/sappi/prosody_predictor.py)）**：训练 `CausalSAPPIProsodyPredictor` 预测音素时长与抛物线平滑韵律弧线，替代固定方波时长，将音素时长误差由 `40.67 ms` 压至 `24.79 ms`。
2. **Route 1B（[`beam_lm_decoder.py`](./src/neuroflow/sappi/beam_lm_decoder.py)）**：仅在 `core_train` 语料上训练 `CausalWordLM`，配合带**词内犹豫 `SIL` 吸收机制**的发音前缀树 CTC 束搜索解码器（单步 `0.081 ms`），将 `728` 句未见测试集流式 `Text WER` 从 `55.16%` 降至 `26.11%`，端到端 48 句真人语音 `Wav2Vec2 WER` 由 `81.22%` 直降 `35.41` 个百分点至 `45.81%`。
3. **Route 1C（[`nonlinear_calibration.py`](./src/neuroflow/longitudinal/nonlinear_calibration.py)）**：以 `LoRAResidualSessionReadIn`（第 0 步与线性锚点严格恒等）叠加因果指数移动平均（EMA）熵最小化测试时自适应（TTA），将 5 个未来漂移月的平均端到端语音 `WER` 由 `101.43%` 降至 `78.62%`（单月最低 `61.56%`）。

### 4.4 v3 Phase 3：11 被试（`3D-sEEG` + `T15`）跨脑空间核基础模型
* **统一 3D 皮层连续核**（[`readin_adapters.py`](./src/neuroflow/frontend/readin_adapters.py) · [`train_phase3_foundation.py`](./src/neuroflow/cross_subject/train_phase3_foundation.py)）：将 10 位 `Dutch-iBIDS` `3D-sEEG` 人类受试者与 `T15` 256 导微电极纳入统一 `PerceiverCoordReadIn`（3D 傅里叶坐标核 + 模态/个体嵌入 + $\sqrt{N_{\text{ch}}/32}$ 密度归一化）与共享 6 层 RoPE 因果主干联合预训练。
* **零样本与极少样本新大脑迁移**：在留一未见人脑 `sub-03` 上实现纯 3D 坐标 0 样本直推（`VAD AUROC = 0.755`，全段 `MCD = 1.65 dB`）；仅微调 **`< 0.25%` 参数**（较单被试从零训练节省 `183–186×` 参数）即全面超越单被试基线，并零重训直连冻结 Phase 1 `1-Step MeanFlow` 实现 `< 39 ms` 实时发声。

### 4.5 v4 演进：`T15 Brain-to-Voice 2025`（`10 ms`）三模态编码 × 零步恒等密集流匹配（`F8–F11`）
* **三时钟多任务前端**（[`trimodal_frontend.py`](./src/neuroflow/v4_b2v/trimodal_frontend.py) · [`rvq_tokenizer.py`](./src/neuroflow/v4_b2v/rvq_tokenizer.py)）：面向 *Nature 2025* `T15 Brain-to-Voice 2025` 全量 37 Session（`100 Hz / 10 ms`），以 8 层 `d_model=512` `TriModalB2VFrontend` 沿 `100 Hz -> 50 Hz -> 12.5 Hz` 联合监督 `20D` LPCNet 声学特征、`4 × 256` 离散残差量化（RVQ）码本、`12.5 Hz CTC + 50 Hz` 帧级音素与 `Masked Neural Span SSL`（未见测试集 `Raw PER 14.27%`、`pitch_r = 0.7156`、`voicing_r = 0.8117`）。
* **零步位级恒等密集残差流匹配与全静态 ONNX 导出**（[`dense_prior_meanflow.py`](./src/neuroflow/v4_b2v/dense_prior_meanflow.py) · [`onnx_export.py`](./src/neuroflow/v4_b2v/onnx_export.py)）：将 Phase 1 40 说话人 `1-Step MeanFlow` 条件投影扩展至 `45D SAPPI + 128D` 零初始化密集因果残差，微调前严格保持 `< 1e-6` 位级恒等，导出全静态单步 `ONNX` 后 `Mode S1-Dense` 实现 **`32.17 ms`** 端到端闭环；`Mode S2-v4` 达成 **`8.18%` 流式文本 WER** 与 **`26.64%` 真人男声 / `35.71%` 女声 `Wav2Vec2 WER`**，未见留出日 `t15_day195`（`305` 试次）25 句（`13.69 s`）校准即降至 **`14.07% PER`**（完整评测见 [04_V4_BrainToVoice25_Evaluation_Report.md](./04_V4_BrainToVoice25_Evaluation_Report.md)）。

### 4.6 v5 演进：`LibriTTS-R 100h` `2-Step MeanFlow` × 双语料严格前瞻协同 × `33.6 ms` 构音障碍帧同步（`Plan A · A1–A5`）
* **160 说话人 `2-Step MeanFlow` 与可微可懂度精调**（[`prior_100h_trainer.py`](./src/neuroflow/v5_plan_a/prior_100h_trainer.py) · [`intelligibility_loss.py`](./src/neuroflow/v5_plan_a/intelligibility_loss.py)）：将声学先验扩容至 `LibriTTS-R 100h`（`80F + 80M`，`hidden=512`），支持凸中点 `0 -> 0.55 -> 1.0` 两步采样与掩码多分辨率 STFT / 音素可懂度联合精调。
* **同脑双语料因果防泄露协同与构音障碍不应期门控**（[`joint_t15_corpus.py`](./src/neuroflow/v5_plan_a/joint_t15_corpus.py) · [`interface.py`](./src/neuroflow/sappi/interface.py)）：在双时间锚点严格零文本重叠下协同训练 `B2V25`（`100 Hz`）与 `B2T25`（`50 Hz`），将 `B2V25` 原始 `PER` 压至 **`9.71%`**（留出日 `t15_day195` 25 句达 **`8.51%`**），`Mode S2` 达成 **`6.03%` 文本 WER** 与 **`9.98%` 真人女声 `Whisper WER`**，零 LM `Mode S1-Dense` 经 `DysarthricRefractoryPacer` 达成 **`33.62 ms` / `40.68% Whisper WER`**（详见 [05_V5_PlanA_DualCorpus_2StepMeanFlow_Report.md](./05_V5_PlanA_DualCorpus_2StepMeanFlow_Report.md)）。

### 4.7 v6 与 v7 实测演进：副语言表现力 × 免校准自愈 $\to$ 内部默想言语 × 精神密码隐私门锁 × 完全闭锁（`LIS`）标度律
* **`v6`（`Expressive + Self-Healing + Always-On` · `V6-M1..M5` · 已完成 GCE L4 全量实测）**：在同台复现 *Nature 2025* 官方 `brain2voice_t15_day193.h5` 基线（`mean_20d_r = 0.5577`）之上，通过 `VolitionalProsodyResidualBridge`（[`volitional_prosody.py`](./src/neuroflow/v6_expressive_selfheal/volitional_prosody.py)）在相隔 9.5 个月的 `t15_day482` 控制集上实现 **`81.25%` 疑问/陈述主动语调准确率**；以零 LM `CausalRNNTBridge`（[`causal_rnnt_bridge.py`](./src/neuroflow/v6_expressive_selfheal/causal_rnnt_bridge.py) · `Mode S1.5`）在 **`41.43 ms`** 端到端延迟下将 `Whisper WER` 压至 **`46.54%`**（较 `v5 Mode S1` 直降 `18.63 pp`）；并以 `SinkhornLoRASessionReadIn`（[`sinkhorn_selfheal.py`](./src/neuroflow/v6_expressive_selfheal/sinkhorn_selfheal.py)）在 `0` 提示句无监督 `Test-Then-Adapt` 下将重度漂移日 `t15.2025.03.14` 收敛 `PER` 改善 **`-10.04 pp`**，配合 `Always-On` 隐式状态机（[`always_on_runtime.py`](./src/neuroflow/v6_expressive_selfheal/always_on_runtime.py)）达成 **`0.0 FWW/10m`** 与 `100%` 语音召回（详见 [07_V6_Expressive_And_SelfHeal_Report.md](./07_V6_Expressive_And_SelfHeal_Report.md)）。
* **`v7`（`Inner Speech × Cognitive Privacy Firewall × 4-Patient LIS` · `V7-M1..M4` · 已完成 GCE L4 全量实测）**：通过同脑 `Overt -> Pure Inner` 子空间正交分解（[`subspace_disentangle.py`](./src/neuroflow/v7_inner_privacy/subspace_disentangle.py)）在 `T15` 开放大词表纯内部言语上实现 **`-10.24 pp PER`** 迁移增益；构建符合 `IEC 62304` 联锁范式的 `CausalMentalPasswordGate`（[`mental_password_gate.py`](./src/neuroflow/v7_inner_privacy/mental_password_gate.py)），在 `T12` 上达成 **`59.14%` 口令唤醒召回率、`6.49%` 自发默想误解锁率与 `LOCKED` 态严格 `0.0-bit` 下游泄露**（单步 `3.55 ms`）；并在 `T15/T16/T12` 与完全闭锁综合征（`Complete LIS`）受试者 `T17` 上完成四患者 `Attempted vs. Pure Inner` 临床标度律与 15 阵列 `HCP` 分区消融（[`paralysis_scaling_eval.py`](./src/neuroflow/v7_inner_privacy/paralysis_scaling_eval.py)），实证 **`i6v/55b` 保留纯内部言语而 `M1/s6v` 退回随机水平**的皮层功能分离（立项书见 [06_V6_Charter_And_V7_Architecture_Spec.md](./06_V6_Charter_And_V7_Architecture_Spec.md)，实测白皮书见 [08_V7_InnerSpeech_And_Privacy_Report.md](./08_V7_InnerSpeech_And_Privacy_Report.md)）。

### 4.8 `v5 × Universal Brain` 临床颅内脑电（`ECoG / 3D-sEEG`）跨患者新主线与 `v6 / v7` 代际复盘
* **代际路线工程反思**：`v5` 已将 `45D SAPPI -> LibriTTS-R 100h (160 人 2-Step MeanFlow)` 声学下半身打磨至被试无关收敛态，而在 `T15` 单一微电极受试者小样本子集上叠加局部模块（`v6 / v7`）已触及边际收益递减与生理信噪比上限；因此将 `v6 / v7` 作为单微电极边界探索归档，确立 **“100% 冻结 `v5` 声学下半身 + Meta `Universal Brain`（11.3 万小时多模态脑基座）离线微调与 `0.0 ms` 零泄露因果知识蒸馏”** 为面向主流临床 `ECoG / 3D-sEEG` 的核心新主线。
* **协议与环境双隔离蒸馏架构**（[`ubm_bridge_models.py`](./src/neuroflow/ubm_ieeg/ubm_bridge_models.py) · [`causal_distill_student.py`](./src/neuroflow/ubm_ieeg/causal_distill_student.py) · [`pipeline_runner.py`](./src/neuroflow/ubm_ieeg/pipeline_runner.py)）：在独立 `.venv_ubm` 中对 `Universal Brain (tiny/small/base)` 注入 `ZeroInitLoRALinear` 并在 `val` 选出最优教师、仅导出 `train` 软靶标；在线部署纯 `MIT` 协议 `PerceiverCoordReadIn + 6L RoPE CausalDistilledIEEGStudent`（单核 CPU ONNX **`6.54–7.21 ms`**，`max_future_leak == 0.0`），在 `Angrick 2025` `128-ch` ALS `50words` 上达成 **`57.67% WER / 66.28% PER`**（较从零训练 **`-12.00 / -10.97 pp`**、`25%` 低数据 **`-16.69 pp PER`**），并在 `Dutch` 10 人 `3D-sEEG` 未见新脑与 `Bouchard 2013` `256-ch` vSMC `EC2`（**`63.36% PER / 47.45%` 帧音素准确率**）上全面胜出（详见 [09_V5_UniversalBrain_Clinical_iEEG_Report.md](./09_V5_UniversalBrain_Clinical_iEEG_Report.md)）。

### 4.9 `v5.1` 演进：过渡解耦混合蒸馏、`15` 脑 `3D-MNI` 跨模态、`4/8/12 mm` 空间标度律与 `INT8 Q8` 浏览器 WASM 契约（`Stage M1–M3`）
1. **Stage M1 过渡解耦混合块-帧蒸馏与仅训练集声学边界对齐**（[`causal_distill_student.py`](./src/neuroflow/ubm_ieeg/causal_distill_student.py) · [`mel_forced_align.py`](./src/neuroflow/ubm_ieeg/mel_forced_align.py) · [`v51_ablation_runner.py`](./src/neuroflow/ubm_ieeg/v51_ablation_runner.py)）：
   * 针对 `500 ms` 教师块涂抹短促辅音爆发的根因，在 `kd_mode="block_marginal"` 中引入纯 `train` 过渡区掩码（音素边界 `±3` 帧及 `≤7` 帧短音素段，`boundary_ce_boost=2.2`）：稳态帧保留 `0.65` 帧级锚定以抑制 CTC 插入抖动，同时叠加 `0.35` 移位不变 `25`-帧块边际 + $L_\beta$ Log-Mean-Exp 峰值蒸馏；
   * 对含真实录音 `mel_50` 的训练试次仅在 `train` 集执行冻结 `MelPhonemeIntelligibilityHead` 单调 Viterbi 强制对齐（`val / test` 位级不变），并可选附加仅在 `forward_batch` 运行的 `100-bin Mel + ΔMel` 光谱通量辅助头（**`100%` 剥离出 `forward_step` 与 `_FixedWindowStudentONNXWrapper`，`0` 推理开销**）；在 `Angrick 50words` 上沿严格 `val` 门控贪心链实现单调 `val_PER` 下降（`A0 80.18% -> A1 78.48% -> A2 69.97% [test_PER 66.22%] -> A3 69.48%`），同时在无录音 `Bouchard` 与单次曝光 `NGSLS` 上如实记录未过 `val` 门控的边界结论。
2. **Stage M2A/B `15` 脑 `3D-MNI` 跨模态预训练与 `4/8/12 mm` 物理间距标度律**（[`datasets_ieeg.py`](./src/neuroflow/ubm_ieeg/datasets_ieeg.py) · [`v51_ablation_runner.py`](./src/neuroflow/ubm_ieeg/v51_ablation_runner.py)）：
   * 汇聚 `12` 名 Held-In 受试者（`Angrick` `50w`+音节 + `Bouchard` `EC2/EC9/GP31` + `Dutch` 8 人 `3D-sEEG`）经统一 `PerceiverCoordReadIn` 训练共享因果基座，验证 `B1`（无异构教师干扰）在 `3` 位完全未见新脑（`GP33` ECoG `0-Shot 80.67%` / 10 词 `C→V MAE -90.88 ms`、`Dutch sub-03` 10 词 `-7.54 pp PER / +9.42 pp AUROC`、`sub-08` `+6.80/+8.38 pp AUROC`）上的显著迁移红利，同时实证多脑异构独立教师 `B2` 的软靶标冲突退化；
   * 通过无统计泄露的二维物理电极网格降采样 `subsample_ieeg_suite_spatial_pitch(grid_stride ∈ {1,2,3})`，在 `Angrick 50words` 上测得 `4/8/12 mm` 三档全正 `UBM` 空间补偿（`12 mm` `18` 导 `+35.59 pp` 反超 `128` 导从零训练 `7.48 pp`）与 `Bouchard EC2` `4/8 mm` 正收益及 `12 mm` 稀疏边界。
3. **Stage M3 `INT8 Q8` WASM-Safe 导出与零服务器成本浏览器端契约**（[`export_v51_wasm_web_bundle.py`](./scripts/export_v51_wasm_web_bundle.py) · [`hf_space_wasm_demo/`](./hf_space_wasm_demo/README.md)）：
   * 仅对 `MatMul / Gemm` 施以 `QuantType.QInt8` 动态量化（保留 `1D Conv` 为 FP32 以规避浏览器 `ConvInteger` 算子缺口），将 `50.1 MB` FP32 因果学生压缩 **`3.61×` 至 `13.87–13.91 MB`**，单核 CPU 步进提速 **`2.1×–2.3×` 至 `2.70–3.34 ms P50`**，并通过 `4/4` `0.000000` 未来冲击零泄露、`4/4` `≤ 0.34 pp WER` 等价与 `3/4` 贪心 `PER ≤ 0.50 pp` 审计（诚实标注 `GP31` 空白阈值插入敏感性）；
   * 规范 `onnx_web/v51_web_manifest.json` 协议（含 `12–16` 条留出 `test` 试次 FP16 因果流、`3D MNI` 毫米双极坐标、`85` 维 `[lp12, lp50, pro50]` `From-Scratch` 对照张量及四阶段消融审计表），驱动静态页面 `TYTYZhu/NeuroFlow-Voice-v5-Demo` 在浏览器内以 `$0.00` 服务器成本运行三模态实时推理与 50 FPS 3D MNI 皮层热图（完整定量白皮书见 [10_V5_1_TimeDecoupled_MultiCohort_iEEG_Report.md](./10_V5_1_TimeDecoupled_MultiCohort_iEEG_Report.md)）。

---

## 五、工程与合规护栏（Guardrails）
1. **严格零未来泄露单测**：固定随机噪声种子 $\mathbf{x}_0$，任意篡改 $t+1 \dots T$ 的输入神经帧，断言 $0 \dots t$ 帧的前端隐状态、音素概率、流匹配声学输出逐元素误差严格为 `0.0`。
2. **严格顺时序切分**：所有归一化器、Mimi 正交投影矩阵、音素时长对齐模型均严格仅在顺时序 `train` 集拟合，`val` 与 `heldout_test` 零统计量泄露。
3. **零隐私路径泄露**：全仓使用 `pathlib.Path` 相对解析，通过 `scripts/verify_project.py` 独立仓与主仓双重门禁校验。
