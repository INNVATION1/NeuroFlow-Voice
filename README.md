# NeuroFlow-Voice：多尺度因果神经编码 × 被试无关 `45D SAPPI` × 160 人 `2-Step MeanFlow` 实时脑机语音合成系统

![Release: v5.1.1](https://img.shields.io/badge/Release-v5.1.1-0f766e)
![Python 3.10--3.12](https://img.shields.io/badge/Python-3.10%20--%203.12-3776AB?logo=python&logoColor=white)
![Causality: 0.0ms Lookahead](https://img.shields.io/badge/Causality-0.0ms%20Future%20Lookahead-10b981)
![Latency: 33.6ms E2E](https://img.shields.io/badge/Latency-33.6ms%20S1%20%7C%200.65ms%20Q8%20Student-0284c7)
[![HF Acoustic Prior & Micro](https://img.shields.io/badge/%F0%9F%A4%97%20Weights-NeuroFlow--Voice--v5-FFD21E)](https://huggingface.co/TYTYZhu/NeuroFlow-Voice-v5)
[![HF Clinical iEEG](https://img.shields.io/badge/%F0%9F%A4%97%20Weights-Clinical--iEEG-f59e0b)](https://huggingface.co/TYTYZhu/NeuroFlow-Voice-v5-Clinical-iEEG)
[![Live WASM Demo](https://img.shields.io/badge/%F0%9F%A7%A0%20Live%20Demo-Browser%20WASM%20Space-8b5cf6)](https://huggingface.co/spaces/TYTYZhu/NeuroFlow-Voice-v5-Demo)

**NeuroFlow-Voice (`v5.1.1`)** 是一套严格遵循**零未来前瞻（`0.0 ms` Lookahead）**与**批处理 / 单帧流式位级等价（`< 1e-5`）**的实时脑机语音合成系统。系统通过统一的被试无关 **`45D SAPPI` 双时钟物理语音瓶颈**，将**皮层内微电极阵列（开放连续句）**与**临床颅内宏电极 / 深部电极（`ECoG / 3D-sEEG`）**两条神经解码轨道无缝对接至同一套**永久冻结的 `LibriTTS-R 100h`（160 位真人说话人）`2-Step MeanFlow` 声学合成底座**，支持单核 CPU `INT8 Q8` ONNX 毫秒级闭环与纯浏览器 `WASM SIMD` 零服务器成本实时发声。

* 🧠 **在线三模态浏览器实时推理（Utah 微电极 + ALS `128-ch` ECoG + `256-ch` vSMC ECoG + 50 FPS 3D 皮层热图）**：[Hugging Face Space Live WASM Demo](https://huggingface.co/spaces/TYTYZhu/NeuroFlow-Voice-v5-Demo)（本地源码镜像：[`hf_space_wasm_demo/`](./hf_space_wasm_demo/README.md)）
* 🔊 **合成语音盲听对比页**：[微电极连续句试听](https://innvation1.github.io/NeuroFlow-Voice/#v5-audio-demo) · [临床 ALS `128-ch` ECoG 蒸馏 AB 对照](https://innvation1.github.io/NeuroFlow-Voice/#v5-ubm-ieeg-demo)
* 🤗 **开源预训练权重**：[`TYTYZhu/NeuroFlow-Voice-v5`](https://huggingface.co/TYTYZhu/NeuroFlow-Voice-v5)（100h 160 人声学底座 + 微电极主干） · [`TYTYZhu/NeuroFlow-Voice-v5-Clinical-iEEG`](https://huggingface.co/TYTYZhu/NeuroFlow-Voice-v5-Clinical-iEEG)（临床 `iEEG` FP32 / `INT8 Q8` ONNX 因果学生）

---

## 一、技术架构（System Architecture）

![NeuroFlow-Voice v5.1.1 端到端实时因果架构](./docs/assets/neuroflow_v511_architecture.svg)

系统由四层完全解耦的因果流式模块组成，任意模块满足未来帧 `+50.0` 冲击扰动下历史输出误差严格为 `0.000000`：

### 1. 双轨因果神经信号处理层（[`src/neuroflow/dsp/`](./src/neuroflow/dsp/causal_dsp.py)）
* **皮层内微电极轨道（`256-ch` Utah Array）**：提取 `100 Hz`（`10 ms`）与 `50 Hz`（`20 ms`）阈值穿越脉冲计数（Threshold Crossings）及 `300–1000 Hz` 脉冲频带功率（SBP），经半高斯因果 FIR 平滑与严格仅顺时序 `train` 集拟合的标准化器输入编码器。
* **临床颅内脑电轨道（`ECoG / 3D-sEEG`）**：通过状态保持 `sosfilt(..., zi=zi)` 因果重采样至 `500 Hz`，采用**零跨行二维物理相邻双极差分**（[`build_ecog_2d_grid_bipolar_pairs`](./src/neuroflow/dsp/causal_dsp.py)，彻底消除 `8×8` / `16×16` 网格行尾跨折伪双极），提取双子带因果 High-Gamma（`70–105 Hz`、`105–150 Hz`）与局部运动电位（LMP）同步降采样至 `50 Hz`，并保留各语料真实原生三维坐标空间（皮层网格模板、皮层表面或个体 `AC-PC` 立体定向毫米坐标）。

### 2. 场景适配的因果神经编码主干（[`frontend/`](./src/neuroflow/frontend/) · [`v4_b2v/`](./src/neuroflow/v4_b2v/) · [`ubm_ieeg/`](./src/neuroflow/ubm_ieeg/)）
* **微电极三时钟编码器（`TriModalB2VFrontend`）**：前端接入跨会话共享锚点 `SharedAnchorDualCorpusReadIn` 与低秩非线性慢漂移适配器 `LoRAResidualSessionReadIn`，经 `100 Hz → 50 Hz` 因果卷积干路与 `12.5 Hz` 8 层 `d=512` RoPE 环形 `KV-Cache` 滑窗因果 Transformer（窗口 $W=64$），同步输出音素后验、韵律包络与 `384D` 密集声学残差。
* **临床 `iEEG` 双架构按场景分工**：
  * **三维连续空间核因果学生（[`CausalDistilledIEEGStudent`](./src/neuroflow/ubm_ieeg/causal_distill_student.py)）**：由满秩三维傅里叶坐标核 [`PerceiverCoordReadIn`](./src/neuroflow/frontend/readin_adapters.py)（含模态/个体嵌入与 $\sqrt{N_{\text{ch}}/32}$ 触点密度归一化）连接 6 层 `d=384` RoPE 滑窗因果 Transformer（$W=48$），支持任意通道数、少样本开放词表、`12 mm` 稀疏宏电极与 `< 0.25%` 参数跨患者/跨月极速校准。
  * **轻量因果循环基线（[`CausalGRUCTCIeegBaseline`](./src/neuroflow/ubm_ieeg/causal_gru_baseline.py)）**：采用无转置连续内存因果移位线性混合 + 2 层单向 `GRU-CTC`（`d=256`，`~1.1M` 参数），为单患者固定稠密（`4 mm`）闭集网格提供强时序归纳偏置。

### 3. 被试无关 `45D SAPPI` 双时钟标准瓶颈（[`src/neuroflow/sappi/`](./src/neuroflow/sappi/interface.py)）
所有神经编码器统一投影至 `50 Hz × 45D` 物理语音接口，彻底解耦上游脑电传感器与下游声码器：
* **`[0:41]`**：41 类 ARPAbet 音素后验单纯形（含 `BLANK` 与 `SIL`）；
* **`[41]`**：因果音素驻留计时器 $\tau_{\text{dwell}} = \tanh(\text{dwell}/8) \in [0, 1)$；
* **`[42:45]`**：说话人归一化连续韵律包络 `[\Delta\log f_0, \text{norm\_energy}, \text{vad\_prob}]`。

同一声学底座并行支持两条实时出声通路：
1. **`Mode S1-Dense`（`< 34 ms` 零语言模型帧同步反馈轨）**：`20 ms` 逐帧直通，内置零前瞻构音障碍不应期门控 `DysarthricRefractoryPacer`（实时截断 ALS 慢语速卡滞拖音引起的音节复读）及 `has_dense` 门控 `Gated-LoRA` 密集残差。
2. **`Mode S2`（`~149 ms` 词边界高可懂度自然语音轨）**：由流式发音前缀树 CTC 束搜索 + `CausalWordLM`（[`beam_lm_decoder.py`](./src/neuroflow/sappi/beam_lm_decoder.py)，单步 `0.081 ms`，支持词内犹豫 `SIL` 吸收）提交词边界，经跨词状态保持 [`CausalSAPPIProsodyPredictor`](./src/neuroflow/sappi/prosody_predictor.py) 生成自然音素时长与平滑韵律弧线，并令 `dense_gate = 0` 严格锁定原生录音室音质。

### 4. 永久冻结 160 说话人 `2-Step MeanFlow` 与流式声码器（[`flow/`](./src/neuroflow/flow/causal_flow.py) · [`vocoder/`](./src/neuroflow/vocoder/spaces.py)）
* **`2-Step MeanFlow` 条件流生成头（[`PriorAnchoredDenseMeanFlowV5`](./src/neuroflow/v5_plan_a/gated_lora_meanflow.py)）**：8 层因果扩张卷积 `AdaLN-Zero` 网络（`hidden=512`，支持 160 位真人男女音色零重训实时热切换），沿凸中点轨迹 $\tau: 0 \to 0.55 \to 1.0$ 两步求解（`NFE = 2`；`Mode S1` 支持 `NFE = 1` 一步直出），在 `noise_scale = 0.15` 下兼顾清辅音爆破锐度与自然谐波质感。
* **流式 `24 kHz` 波形重建**：主力 **Space A（`StreamingVocos` ONNX）** 将 `50 Hz` `100-bin` 对数梅尔谱经严格两点因果 `15:8` 线性插值至 `93.75 Hz`，配合因果历史帧缓冲与 `10.67 ms` Hann 窗 Overlap-Add 输出 `24 kHz` 连续音频；同时兼容 **Space B（`Kyutai Mimi` `12.5 Hz` `64D` 仅训练集 SVD 白化流形）**。

---

## 二、训练方法（Training Methodology）

![NeuroFlow-Voice v5.1.1 解耦训练与特权因果蒸馏流程](./docs/assets/neuroflow_v511_training.svg)

项目采用**「声学下半身一次预训练永久冻结 + 神经上半身按模态解耦训练 / 因果蒸馏」**的三阶段训练体系：

### 1. 阶段 1：被试无关 100 小时真人声学底座预训练（训练后永久冻结）
在完全不接触任何脑电数据的条件下，基于 `LibriTTS-R 100h`（`80` 女 + `80` 男共 160 位平衡说话人）构造 `45D SAPPI → 24 kHz` 通用发声先验（[`prior_100h_trainer.py`](./src/neuroflow/v5_plan_a/prior_100h_trainer.py)）：
1. **对齐与慢语速增强**：通过 `20 ms` MAP 声学变点对齐提取帧级 `45D SAPPI`，并注入 `25%` 构音障碍慢语速拖长与塞音静音衰减增强（消除长驻留塞音高频嘶声）。
2. **`OT-CFM` 教师 → `2-Step MeanFlow` 蒸馏**：先训练 `20,000` 步帧因果最优传输条件流匹配（`Frame-Causal OT-CFM`）教师，再通过有界 $\hat{\mathbf{x}}_1$ 端点参数化与无分类器引导（CFG）烘焙完成 `12,000` 步区间一致性蒸馏。
3. **无教师可微声学可懂度精调（`2-Step Polish`）**：脱离教师平滑上界，直接对两步生成谱施加 `3,000` 步联合精调（[`intelligibility_loss.py`](./src/neuroflow/v5_plan_a/intelligibility_loss.py)：冻结 `MelPhonemeIntelligibilityHead` 帧音素分类损失 + 可微 `Vocos` 解码器 + 静音掩码多分辨率 `STFT` 共振峰损失）。**完成后全部权重永久冻结。**

### 2. 阶段 2A（微电极连续语音轨）：双语料严格前瞻协同与跨韵律蒸馏
* **严格时间防火墙双语料融合（[`joint_t15_corpus.py`](./src/neuroflow/v5_plan_a/joint_t15_corpus.py)）**：合并同被试 `B2V25`（`100 Hz`，37 会话）与 `B2T25`（`50 Hz`，45 会话），严格按评估锚点日期截断未来会话，并 100% 剔除与验证集、测试集、留出日及远期漂移集重叠的提示句（`0.0%` 文本泄露，`CausalWordLM` 仅在过滤后训练文本上拟合）。
* **自监督 + 多任务神经编码**：以 `18%` 连续片段遮挡重构（`Masked Neural Span SSL`）联合 `20D` LPCNet 声学回归、`4×256` 残差矢量量化（RVQ）码本、`12.5 Hz CTC` 与 `50 Hz` 音素/韵律头共同训练前端。
* **双轨零冲突声学桥接（[`train_v5_pipeline.py`](./src/neuroflow/v5_plan_a/train_v5_pipeline.py)）**：`Mode S2` 采用冻结 `GT_SAPPI` 跨韵律流蒸馏对齐预测韵律与真实录音室韵律；`Mode S1-Dense` 采用零初始化的 `has_dense` 门控 LoRA 经直通估计器（STE）微调逐帧声学轨迹；跨月新会话冻结 `> 99%` 主干，仅需 25–50 句（`13–17 s`）微调低秩读入层。

### 3. 阶段 2B（临床 `ECoG / 3D-sEEG` 轨）：离线特权脑基座微调 × 辅音护盾因果蒸馏
针对临床宏电极单患者采集时长短（`15–60 min`）、从零训练易过拟合且大模型非因果的矛盾，设计**双环境协议隔离特权蒸馏**（[`ubm_bridge_models.py`](./src/neuroflow/ubm_ieeg/ubm_bridge_models.py) · [`causal_distill_student.py`](./src/neuroflow/ubm_ieeg/causal_distill_student.py)）：
1. **离线非因果特权教师（`.venv_ubm` 隔离环境）**：在 `11.3 万小时` 人类多模态神经记录上预训练的 Meta `Universal Brain`（`500 ms` 双向时空块，前瞻延迟 $\ge 500\text{ ms}$）顶层 `50%` 注意力块注入零初始化 `Rank-16 LoRA`（`Step 0` 与冻结线性探测严格恒等，实施 `LP-FT`），经 `UBMSpatialTemporalBridge` 上采样至 `50 Hz`。按无神谕 `val` 复合得分选出最优容量教师，**100% 仅在 `train` 切分导出 `50 Hz` 软靶标（`384D` 潜向量 + `41D` 音素 logits）**；验证、测试与部署期完全卸载教师。
2. **在线 `0.0 ms` 因果学生混合蒸馏（纯 `MIT` 主环境）**：
   * **硬标签与仅 `train` 梅尔强制对齐**：联合优化 `12.5 Hz CTC`、`50 Hz` 帧交叉熵（音素转换边界 `±3` 帧加权 `2.2×`）与 `3D` 韵律损失；对含同步录音队列（如 `Angrick 50words`），**仅在 `train` 集**执行冻结梅尔分类头单调 Viterbi 音素边界对齐（[`mel_forced_align.py`](./src/neuroflow/ubm_ieeg/mel_forced_align.py)），并可附加仅训练期存在的 `Mel + ΔMel` 光谱通量辅助头（`A3`，导出推理图时 100% 剥离）。
   * **`A1` 辅音护盾与先验去偏蒸馏**：在温度缩放 `KL` 与 `384D` 余弦特征蒸馏（`A0`）基础上，针对无同步录音的短音节/开放词表队列启用 **`shield_active_consonants=True`**（保护短促辅音爆发帧免受 `500 ms` 教师块均值涂抹）与 **`teacher_prior_debias_tau=0.50`**（消除教师块级元音/静音先验偏置）。
3. **WASM-Safe `INT8 Q8` 动态量化**：仅对线性/注意力 `MatMul / Gemm` 执行 `QInt8` 动态量化，保留 `1D Conv` 为 `FP32`，在兼顾浏览器 WASM 算子兼容性的同时实现 `3.61×` 无损级压缩。

### 4. 训练与评测防泄露铁律
* **零统计量与零验证泄露**：全部通道缩放器、2D 双极导联、SVD 白化基底、梅尔 Viterbi 对齐与词级 LM 100% 仅在顺时序 `train` 切分拟合；跨患者 `0 / 10 / 25-shot` 严格锁死零目标脑 `val` 集接触（`zero_target_val_leakage_verified = true`）。
* **去神谕与 5-Seed 统计审计**：全量临床实验在 **5 随机种子（`42, 2026, 7, 1337, 99`）** 下执行 `10,000` 次试次级自助法 `95% CI` 与 `10,000` 次双侧配对置换检验 `p` 值，同步审计无真值标签的盲测辅元转换误差 `blind_cv_boundary_mae_ms`、`val` 标定 `blank_calibrated_per` 以及多数类单序列坍缩率（[`v51_stats_and_diagnostics.py`](./src/neuroflow/ubm_ieeg/v51_stats_and_diagnostics.py)）。

---

## 三、项目性能（System Performance & Benchmarks）

![NeuroFlow-Voice v5.1.1 核心性能与空间标度律](./docs/assets/neuroflow_v511_benchmarks.svg)

### 3.1 冻结声学底座与皮层内微电极连续句合成性能（`LibriTTS-R 100h` & `T15`）

| 评测模块与任务场景 | 核心配置 | 关键实测指标 |
| :--- | :--- | :--- |
| **160 说话人声学先验盲测**<br>（`LibriTTS-R` 48 条未见常长句） | `2-Step MeanFlow` (`NFE = 2`, `hidden=512`)<br>+ 流式 `StreamingVocos` (`24 kHz`) | 跨说话人黄金男/女声 **`Whisper WER = 13.15% / 13.10%`**<br>流式 `StreamingVocos` **`Whisper WER = 14.29%`** · 高频调制锐度恢复 **`90.8%`** |
| **`T15` 开放连续句神经解码**<br>（双语料严格因果前瞻） | `TriModalB2VFrontend` (`8L, d=512`)<br>`Anchor I (<=2024.02)` / `Anchor II (<=2025.01)` | `B2V25` 494 条测试试次 **`Raw PER = 9.82% / 9.71%`**<br>基频相关性 **`pitch_r = 0.729`** · 清浊音相关性 **`voicing_r = 0.818`** |
| **完全未见留出日极速校准**<br>（`t15_day195`，305 测试试次） | 冻结 `> 99%` 主干，仅用 **25 句（`12.99 s`）**<br>校准读入适配器（严格前瞻 Anchor I） | `0-shot PER 10.01%` → **25 句校准后 `Raw PER = 8.51%`** |
| **`Mode S2` 自然语音端到端合成**<br>（词提交高可懂度轨，`ns = 0.15`） | 流式前缀树词束 `CausalWordLM` (`0.081 ms/step`)<br>+ 冻结 160 人 `2-Step MeanFlow` | 流式提交文本 **`Committed Text WER = 6.03%`**（词提交闭环 `~149 ms`）<br>端到端真人女声 **`Whisper WER = 9.98%`** · 男声 **`14.71%`** |
| **`Mode S1-Dense` 帧同步实时反馈**<br>（**零词等待 · 零语言模型**） | `DysarthricRefractoryPacer` + `1-Step ONNX`<br>逐帧 `20 ms` 锁相流式合成 | 端到端总延迟 **`P50 = 33.62 ms`**（单步计算 `13.62 ms / P99 22.53 ms`）<br>零 LM 连续语音 **`Whisper WER = 40.68%`**（`MCD = 2.865 dB`） |
| **跨年慢性神经漂移校准**<br>（`2025.01–04` 5 个未见漂移月） | `LoRAResidualSessionReadIn`<br>每会话 **50 句（`16.6 s`）** 极速校准 | 5 会话宏平均 `0-shot PER 54.57%` → **50 句校准 `45.87%`**<br>单会话最低 **`32.67% PER`**（`2025.01.12`）与 **`39.75% PER`**（`2025.04.13`） |

### 3.2 临床颅内脑电（`ECoG`）5-Seed 全矩阵性能与架构分工边界

在全部 4 套临床公开 `ECoG` 队列上（零跨行 2D 物理双极，`5` 随机种子 `mean ± std`、`10k` Bootstrap `95% CI` 与配对置换检验 `p` 值），实测清晰界定了**循环强基线**与**`UBM` 空间核因果蒸馏**的精确适用边界：

| 临床队列（模态 / 2D 双极维 / 测试规模） | `From-Scratch Causal TFM` (`Raw PER` ↓) | `2-Layer Causal GRU-CTC` *(零 UBM 强基线)* | **`UBM-Distilled Causal Student` (`v5.1.1`)** | 统计显著性与核心工程结论 |
| :--- | :---: | :---: | :---: | :--- |
| **`Angrick 2025 NGSLS`**<br>ALS `128-ch` ECoG (`378D`)<br>`~700` 开放词 · `515 train / 103 test` | `100.62 ± 17.54%`<br>`[96.79, 104.82]` | `101.81 ± 7.40%`<br>`[95.95, 108.82]` | **`90.30 ± 1.10%` (`A1`) ★**<br>`[87.99, 92.67]` · `AUROC 0.860` | **少样本开放词表唯一不崩溃方案**：同时击败 `Scratch` (**`-10.32 pp`**, `p=0.0001`) 与 `GRU-CTC` (**`-11.51 pp`**, `p=0.0001`)，方差收窄 `16×` |
| **`Bouchard 2013 EC2`**<br>焦点 vSMC `256-ch` ECoG (`765D`)<br>`57` 类 CV 音节 · `378 test` | `75.00 ± 43.85%`<br>`Blind CV: 77.4 ms` | **`51.59 ± 1.27%` ★**<br>`[50.26, 52.96]`<br>`Blind CV: 43.9 ms` | **`55.26 ± 10.52%` (`A1`)**<br>`[53.86, 56.69]`<br>`WER 92.75%` (`A0: 62.51%`) | `A1` 辅音护盾较 `A0` 净降 **`-7.25 pp PER / -5.08 pp WER`** (`p=0.0001`)，较 `Scratch` `-19.74 pp`；固定稠密单脑闭集 `GRU-CTC` 最优 |
| **`Angrick 2025 50words`**<br>ALS `128-ch` ECoG (`378D`)<br>`50` 词沟通 · `1,500 train / 300 test` | `78.42 ± 3.42%`<br>`WER 61.33%` | **`54.12 ± 4.72%` ★**<br>`[51.42, 56.90]`<br>**`WER 35.53 ± 4.77%`** | **`69.62 ± 4.08%` (`A0` `val` 胜出)**<br>`WER 57.20%` · 语音 `Whisper 70.83%`<br>**`67.55 ± 2.21%` (`A3` 最低 `test`)** | 双因子对照证实 `UBM A0` 显著优于无 UBM 的 `Scratch+Mel-Viterbi` (`73.86%`, **`-4.24 pp`**, `p=0.0007`)；稠密闭集优选 `GRU-CTC` |
| **`Bouchard 2013 GP31`**<br>广域额颞 `256-ch` ECoG (`765D`)<br>`57` 类 CV 音节 · `904 test` | `83.53 ± 6.07%`<br>`Blind CV: 73.3 ms` | **`79.57 ± 2.15%` ★**<br>`[78.78, 80.35]`<br>`Blind CV: 52.5 ms` | `87.81 ± 15.94%` (`A1`)<br>*(非离群 4 seeds `80.4–81.2%`)* | 广域网格直接运动皮层信噪比饱和；单离群种子拉高 Transformer 均值，`GRU-CTC` 全程保持 `±2.15%` 低方差 (`p=0.0001`) |

### 3.3 `4 / 8 / 12 mm` 物理电极间距标度律与 15 脑跨患者迁移

1. **真实 `500 Hz` 单极重提 `4 / 8 / 12 mm` 空间稀疏化交叉定律（`Angrick 50words`，5 Seeds × 3 模型）**：

| 物理电极间距（保留通道 / 2D 双极维） | `2-Layer Causal GRU-CTC` (`Raw / Cal PER`) | `From-Scratch Transformer` (`Raw / Cal PER`) | **`UBM-Distilled v5.1.1`** (`Raw / Cal PER`, `95% CI`) | 空间补偿与交叉结论 |
| :--- | :---: | :---: | :---: | :--- |
| **`4 mm` 高密度网格** (`128 ch` / `378D`) | **`54.07% / 53.86%` ★** | `81.81% / 76.14%` | `72.47% / 70.64%` `[69.27, 75.66]` | UBM 较 Scratch **`+9.34 pp`** (`p=0.0001`)；高密度下 `GRU-CTC` 占优 |
| **`8 mm` 中等间距** (`32 ch` / `96D`) | **`81.27% / 80.58%` ★** | `97.88% / 92.09%` | `90.10% / 86.16%` `[86.63, 93.80]` | UBM 较 Scratch **`+7.78 pp`** (`p=0.0001`)；与 `GRU-CTC` 差距腰斩 |
| **`12 mm` 临床标准宏电极** (**`18 ch`** / `54D`) | `89.41% / 88.08%` | `116.41% / 105.34%` | **`88.57% / 85.65%` ★** `[85.61, 91.60]` | 削减 `85.9%` 电极后 UBM 较 Scratch 大幅补偿 **`+27.84 pp`** (`p=0.0001`)，**正式追平并反超 `GRU-CTC`**（`3/5` seeds 胜出） |

2. **15 脑原生坐标零目标 `val` 泄露跨患者迁移（`Angrick` + `Bouchard` + `Dutch-iBIDS` 10 人 `3D-sEEG` 荷兰语词典 G2P，5 Seeds）**：
   * **少样本抗插入失控**：在 `10 / 25` 试次极少样本校准下，12 脑共享空间核基座（`B1 / B2`）以 `p = 0.0001–0.021` 彻底消除未见新脑从零训练（`B0`）的 CTC 插入爆炸（未见 `256-ch` ECoG `GP33`：`91.07% → 80.30% PER`；未见 `127-ch` sEEG `sub-03`：`188.27% → 87.92%`；未见稀疏 `54-ch` sEEG `sub-08`：`292.44% → 85.43%`）。
   * **零样本发声转换定位**：在未见 ECoG `GP33` 上，引入多脑 UBM 蒸馏的 `B2` 将零样本无神谕辅元边界误差 `blind_cv_boundary_mae_ms` 从 `101.5 ms` 显著压低至 **`59.0 ms`（`-42.49 ms`, `p = 0.0001`）**，并在 10 试次率先打破单序列坍缩（`top1: 99.8% → 71.2%`）。
   * **客观解剖边界**：坍缩诊断同时证实，在未执行统一非刚性 `MNI152` 体素配准且混合英/荷双语的异构原生坐标空间下，纯 `0-shot` 音素序列仍受限于多数类先验，实现真正跨脑零样本开放拼读有赖于未来多小时级统一立体定向配准连续句语料。

### 3.4 端侧 `INT8 Q8` 量化压缩、全测试集奇偶审计与实时推理延迟

| `v5.1.1` 临床胜出模型 | `FP32 → INT8 Q8` 体积 (`压缩比`) | `+50.0` 未来冲击泄露 (`FP32 / Q8`) | **全测试 `val`-校准 `ΔCalPER` / `ΔWER`** | **Apple Silicon 单核 `Q8 P50 / P95`** | Colab Xeon 单核 `Q8 P50` | 串联完整声学底座端到端 `P50` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`angrick_50words` (`A0`, `378D`)** | `50.13 → 13.87 MiB` (`3.61×`) | **`0.000000 / 0.000000`** | **`+0.12 pp` (`PASS`) / `-0.66 pp`** | **`0.649 / 0.734 ms`** | `4.60 ms` | **`~33.6 ms`** (`1-Step S1`) / `47.7 ms` (`2-Step`) |
| **`angrick_ngsls` (`A1`, `378D`)** | `50.13 → 13.87 MiB` (`3.61×`) | **`0.000000 / 0.000000`** | **`-1.38 pp` (`Q8 更优`) / `+0.00 pp`** | **`0.650 / 0.795 ms`** | `4.59 ms` | **`~34.2 ms`** (`1-Step S1`) / `48.0 ms` (`2-Step`) |
| **`bouchard_EC2` (`A1`, `765D`)** | `50.17 → 13.91 MiB` (`3.61×`) | **`0.000000 / 0.000000`** | **`+0.13 pp` (`PASS`) / `+0.00 pp`** | **`0.697 / 0.813 ms`** | `5.19 ms` | **`~34.1 ms`** (`1-Step S1`) / `47.8 ms` (`2-Step`) |
| **`bouchard_GP31` (`A1`, `765D`)** | `50.17 → 13.91 MiB` (`3.61×`) | **`0.000000 / 0.000000`** | `+19.35 pp` (跨块漂移 PTQ 边界) / **`+0.00 pp`** | **`0.700 / 0.807 ms`** | `5.71 ms` | **`~34.0 ms`** (`1-Step S1`) / `48.0 ms` (`2-Step`) |

---

## 四、快速开始（Quickstart）

所有脚本自动适配 **Apple Silicon (`mps`) / NVIDIA GPU (`cuda`) / `cpu`**；可通过环境变量 `NEUROFLOW_STORAGE_ROOT` 将大体积数据集与权重重定向至外置磁盘，国内网络可设置 `HF_ENDPOINT="https://hf-mirror.com"`。

### 1. 环境安装与 1 分钟零数据因果不变量自检

无需下载任何数据集或权重，直接验证严格零未来泄露、批/流式数值等价、2D 零跨行物理双极与 `INT8 Q8` 量化管线：

```bash
# 独立克隆：git clone https://github.com/INNVATION1/NeuroFlow-Voice.git && cd NeuroFlow-Voice
# 或从母仓进入：cd Project_NeuroFlow_Voice

uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[dev]"

# 静态代码规范、严格类型检查与合成张量单元测试
.venv/bin/ruff check src tests scripts
.venv/bin/mypy --config-file pyproject.toml src tests scripts
.venv/bin/pytest -v tests -k "not (dutch_sub03 or oracle_intelligibility or streaming_runtime_dual_space or sappi_s1_equivalence or lora_residual_step0)"

# 30 秒跑通临床 iEEG v5.1.1 全阶段本地冒烟测试
.venv/bin/python scripts/run_v51_sprint.py --stage all --smoke --no-resume
```

### 2. 拉取开源预训练权重与复现双主线实验

```bash
# 0) 缓存本地 Vocos / Mimi 流式声码器与评估模型 (~1.2 GB)
.venv/bin/python scripts/download_pretrained_codecs.py

# --- 轨道 A：冻结 100h 160 人声学底座 + T15 微电极连续句主线 ---
# 拉取 Hugging Face 预训练权重（--anchor prior_only 仅拉取 485 MB 通用声学底座，或 prospective_day195 / both）
.venv/bin/python scripts/download_v5_pretrained_weights.py --anchor prospective_day195
.venv/bin/python scripts/run_v5_plan_a.py --anchor prospective_day195
.venv/bin/python scripts/run_v5_plan_a.py --anchor prospective_2025_drift --stage neural_and_eval

# --- 轨道 B：临床跨患者 ECoG / 3D-sEEG 因果蒸馏主线 (v5.1.1) ---
# 方式 1：直接拉取开源因果蒸馏学生权重 (.pt + FP32/Q8 .onnx)、5-Seed 报告与 Web WASM 资产包
.venv/bin/python scripts/download_v5_ubm_ieeg_weights.py --version v51 --suite all --include-reports --include-onnx-web

# 方式 2：挂载已隔离的 .venv_ubm 教师环境，从头运行 5-Seed 临床消融、15 脑迁移、空间标度律与 Q8 审计
.venv/bin/python scripts/download_v5_pretrained_weights.py --anchor prior_only
.venv/bin/python scripts/run_v51_sprint.py --stage all --ubm-python /path/to/.venv_ubm/bin/python
```

### 3. 本地启动三模态浏览器 WASM 实时推理台

```bash
# 导出最新 WASM Web 资产包并启动本地零依赖静态服务器（或直接访问上方 Hugging Face Space 在线版）
.venv/bin/python scripts/export_v51_wasm_web_bundle.py
python3 -m http.server 8080 -d hf_space_wasm_demo
```

---

## 五、目录结构与技术文档导航（Repository Layout & Docs）

```text
NeuroFlow-Voice/
├── src/neuroflow/
│   ├── dsp/                 # 因果脉冲平滑、500 Hz 状态保持重采样、零跨行 2D 物理双极与仅训练集缩放器
│   ├── frontend/            # SessionAffine / PerceiverCoordReadIn 3D 空间核 + RoPE 环形 KV-Cache Transformer
│   ├── sappi/               # 45D SAPPI 双时钟接口、构音障碍不应期门控、因果韵律预测器与前缀树词束 LM
│   ├── flow/                # 帧因果有界端点 OT-CFM & 1-Step / 2-Step MeanFlow (AdaLN-Zero)
│   ├── vocoder/             # Space A (15:8 因果插值 StreamingVocos ONNX) & Space B (Kyutai Mimi 64D)
│   ├── v4_b2v/              # 100 Hz 三模态编码前端、LPCNet RVQ 与静态 ONNX 导出基础设施
│   ├── v5_plan_a/           # LibriTTS-R 100h 先验训练、可微可懂度精调、双语料时间防火墙与 Gated-LoRA
│   ├── ubm_ieeg/            # Universal Brain 离线 LoRA 桥接、CausalDistilledIEEGStudent、GRU-CTC 基线与 5-Seed 审计
│   ├── runtime/             # 双时钟流式合成引擎与 pylsl 实时闭环收发
│   └── eval/                # MCD、高频调制锐度 (HF Flux)、Whisper + Wav2Vec2 双裁判与盲测 C→V 边界指标
├── hf_space_wasm_demo/      # 纯浏览器 ONNX Runtime Web (WASM SIMD) 三模态实时推理与 3D 皮层热图前端
├── docs/assets/             # 系统架构图、训练蒸馏流程图、性能标度律图表与在线试听音频样本
├── scripts/                 # 免登录公开数据下载、预训练权重拉取、训练评测编排与仓库隐私/链接门禁
└── tests/                   # 50+ 项严格零未来泄露、批/流式等价性、2D 双极拓扑与统计检验单元测试
```

### 核心技术白皮书与系列工程
* 📐 **架构与数学规范**：[00_Architecture_Spec.md](./00_Architecture_Spec.md)
* 🌟 **100h `2-Step MeanFlow` 声学底座与微电极连续句白皮书**：[05_V5_PlanA_DualCorpus_2StepMeanFlow_Report.md](./05_V5_PlanA_DualCorpus_2StepMeanFlow_Report.md)
* 🌐 **临床 `ECoG / 3D-sEEG` × `Universal Brain` 因果蒸馏白皮书**：[09_V5_UniversalBrain_Clinical_iEEG_Report.md](./09_V5_UniversalBrain_Clinical_iEEG_Report.md)
* 🔬 **`v5.1.1` 5-Seed 方法学加固、归因对照、15 脑迁移与空间标度律审计白皮书**：[10_V5_1_TimeDecoupled_MultiCohort_iEEG_Report.md](./10_V5_1_TimeDecoupled_MultiCohort_iEEG_Report.md)
* 🔗 **同系列开源工程**：[BCI-Research（12 周 EE+SWE 脑机接口全栈课程母仓）](https://github.com/INNVATION1/BCI-Research) · [NeuroChimera-Stream（双流解码 × Rust/Wasm 2D 物理声道空气动力学合成）](https://github.com/INNVATION1/NeuroChimera-Stream)

<details>
<summary>🗂️ 专题与早期基线实验报告归档（点击展开）</summary>

* 单被试双空间声学流形基线：[01_NeuroFlow_Evaluation_Report.md](./01_NeuroFlow_Evaluation_Report.md) · 纵向 45-Session 预训练：[02_Longitudinal_And_AudioPrior_Report.md](./02_Longitudinal_And_AudioPrior_Report.md) · 词束韵律桥接与跨脑空间核：[03_CrossSubject_And_HighIntelligibility_Report.md](./03_CrossSubject_And_HighIntelligibility_Report.md) · `100 Hz` 三模态编码评估：[04_V4_BrainToVoice25_Evaluation_Report.md](./04_V4_BrainToVoice25_Evaluation_Report.md)
* 单微电极副语言/自愈与内部言语隐私门锁专题探索：[06_V6_Charter_And_V7_Architecture_Spec.md](./06_V6_Charter_And_V7_Architecture_Spec.md) · [07_V6_Expressive_And_SelfHeal_Report.md](./07_V6_Expressive_And_SelfHeal_Report.md) · [08_V7_InnerSpeech_And_Privacy_Report.md](./08_V7_InnerSpeech_And_Privacy_Report.md)

</details>
