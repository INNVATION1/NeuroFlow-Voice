# NeuroFlow-Voice：多头因果神经编码 × 被试无关 `SAPPI` × 真人多说话人 `1-Step MeanFlow` 实时脑机语音合成系统

![Milestone: v5.1.1 Sealed](https://img.shields.io/badge/Milestone-v5.1.1%20Hardened-0f766e)
![Python 3.10+](https://img.shields.io/badge/Python-3.10%20--%203.12-3776AB?logo=python&logoColor=white)
![Architecture: SAPPI + 2-Step MeanFlow](https://img.shields.io/badge/GenAI-1%2F2--Step%20MeanFlow%20(Vocos%20%2B%20Mimi)-8A2BE2)
![Causality: 0.0ms Lookahead](https://img.shields.io/badge/Streaming-Zero%20Future%20Leakage%20(%3C34ms%20S1)-success)
[![Hugging Face Models](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-TYTYZhu%2FNeuroFlow--Voice--v5-FFD21E)](https://huggingface.co/TYTYZhu/NeuroFlow-Voice-v5)
[![Hugging Face Clinical iEEG](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-v5--Clinical--iEEG-f59e0b)](https://huggingface.co/TYTYZhu/NeuroFlow-Voice-v5-Clinical-iEEG)
[![Hugging Face v6/v7](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-TYTYZhu%2FNeuroFlow--Voice--v6--v7-FFD21E)](https://huggingface.co/TYTYZhu/NeuroFlow-Voice-v6-v7)
[![Live HF Space](https://img.shields.io/badge/%F0%9F%A7%A0%20Live%20Inference-HF%20Space%20WASM%20Demo-10b981)](https://huggingface.co/spaces/TYTYZhu/NeuroFlow-Voice-v5-Demo)

> [!IMPORTANT]
> **📌 `v5.1.1` 方法学加固正式封版声明（Methodologically Hardened Milestone Sealed）**：
> 本项目现秉持工程克制与顶刊级方法学严谨度正式封版于 **`v5.1.1`（Plan B · 5-Seed 全矩阵加固封版）**。在当前全球开源脑电语料的客观边界内，两条核心技术轨道均已完成闭环收敛、统计显著性验证（`5 seeds × 10k Bootstrap 95% CI × 10k 配对置换检验`）与全链路可追溯交付：
> * **皮层内微电极连续句轨道（`T15` 45-Session 开放连续句）**：收敛于 **`6.03% Text WER / 9.98% Whisper WER`**（`Mode S2`）与 **`33.62 ms`** 零语言模型帧同步流（`Mode S1-Dense`），配套 `160` 说话人 `LibriTTS-R 100h` `2-Step MeanFlow` 永久冻结声学底座；
> * **临床跨患者颅内脑电轨道（`v5 × Universal Brain` + `v5.1.1` 5-Seed，15 脑原生坐标 `ECoG / 3D-sEEG`）**：完成真零跨行 2D 物理双极、荷兰语词典 G2P、去神谕盲测边界、2 层因果 `GRU-CTC` 零 UBM 强基线与坍缩诊断全套加固——明确界定**稠密固定 4 mm 单脑闭集优先 `GRU-CTC`（`Angrick 50words 54.12% PER / 35.53% WER`, `Bouchard EC2 51.59% PER`）**，而 **`UBM` 因果蒸馏在少样本开放词表（`NGSLS 90.30 ± 1.10%` 同时击败 `Scratch -10.32 pp` 与 `GRU-CTC -11.51 pp`, `p=0.0001`）与极稀疏 `12 mm`（`18` 导）临床宏电极上实现显著反超（`+27.84 pp` vs Scratch `p=0.0001`，追平并 `3/5` seeds 反超 `GRU-CTC`）**；全部 `4/4` `v5.1.1` 胜出模型完成 `3.61×` `INT8 Q8` 压缩（`14.54–14.59 MB`）、`0.000000` 严格零未来泄露与 Apple Silicon 单核 CPU `0.65–0.70 ms P50` 实测验证。
> * **为何在此正式封版而非强推 `v5.2` 微补丁？** 目前全球公开可获取的临床 `ECoG / sEEG` 语音生成数据集均仅为 **短时孤立单字 / 音节会话（`15–60 min`）**，尚无任何多小时级公开英文连续自然句临床 `ECoG` 语料。我们拒绝通过人工拼接孤立单字伪造“连续句基准”或堆砌边际微调补丁，故将工程正式封版于 **`v5.1.1`**；未来 `v6+` 临床连续句迭代将以学界公开多小时级临床连续句 `iEEG` 数据集（**`>= 3–5 h`** 配对神经-音频/文本与统一立体定向配准坐标）为客观重启触发条件。

本项目是独立自完备的实时流式脑机语音合成基础架构工程，配套完整技术白皮书与开源模型权重：
* 📐 架构与数学设计说明书：[00_Architecture_Spec.md](./00_Architecture_Spec.md)
* 📊 第一代（`v1 · F0–F3`）双套件基线与 35 WPM 物理边界白皮书：[01_NeuroFlow_Evaluation_Report.md](./01_NeuroFlow_Evaluation_Report.md)
* 🚀 第二代（`v2 · Option A · F4–F6`）真人 40 说话人声学底座 × 45-Session 纵向预训练白皮书：[02_Longitudinal_And_AudioPrior_Report.md](./02_Longitudinal_And_AudioPrior_Report.md)
* 🏆 第三代（`v3 · Route 1 + Phase 3`）高可懂度因果韵律-词束桥接 × 11 被试 3D 空间核跨脑基座白皮书：[03_CrossSubject_And_HighIntelligibility_Report.md](./03_CrossSubject_And_HighIntelligibility_Report.md)
* ⚡ 第四代（`v4 · F8–F11`）*Nature 2025* `T15 Brain-to-Voice 2025`（`10 ms`）三模态编码 × 零步恒等密集 `1-Step MeanFlow` 白皮书：[04_V4_BrainToVoice25_Evaluation_Report.md](./04_V4_BrainToVoice25_Evaluation_Report.md)
* 🌟 **第五代（`v5 · Plan A · A1–A5` · 当前核心主干底座）** `LibriTTS-R 100h` `2-Step MeanFlow` × 双语料严格前瞻协同 × `33.6 ms` 构音障碍帧同步白皮书：[05_V5_PlanA_DualCorpus_2StepMeanFlow_Report.md](./05_V5_PlanA_DualCorpus_2StepMeanFlow_Report.md)
* 🌐 **临床跨患者新主线（`v5 × Universal Brain Clinical iEEG`）** 11.3 万小时脑基座 `iEEG` 微调 × `0.0 ms` 零泄露因果蒸馏 × 冻结 `v5` `100h 2-Step MeanFlow` 白皮书：[09_V5_UniversalBrain_Clinical_iEEG_Report.md](./09_V5_UniversalBrain_Clinical_iEEG_Report.md)（`Angrick 2025` `128-ch` ALS `50words` 因果蒸馏 **`WER 57.67% / PER 66.28%`** 较从零训练 **`-12.00 pp / -10.97 pp`**、`25%` 低数据 **`-16.69 pp PER`**；`Dutch` `10` 人 `3D-sEEG` 未见新脑 `0-Shot / 10-Word` 全面胜出；`Bouchard 2013` `256-ch` `EC2` 因果蒸馏 **`PER 63.36%`** / 活跃帧音素准确率 **`47.45%`** 较从零训练 **`-6.08 pp / +5.74 pp`**，单核 CPU ONNX **`6.54–7.21 ms`**）
* 🔬 **临床 `iEEG` 方法学加固与 5-Seed 全矩阵审计（`v5.1.1 · Plan B · Stage M1–M3`）** 真零跨行 2D 物理双极 × 2 层因果 `GRU-CTC` 归因对照 × `A1` 辅音护盾去偏 × 15 脑原生坐标零泄露跨被试坍缩诊断 × 真 `500 Hz` `4/8/12 mm` 空间标度律 × `INT8 Q8` 单核/WASM 部署白皮书：[10_V5_1_TimeDecoupled_MultiCohort_iEEG_Report.md](./10_V5_1_TimeDecoupled_MultiCohort_iEEG_Report.md)（5-seed 实测：`Bouchard EC2` 修复版 `A1` 逆转击败 `A0` `-7.25 pp PER / -5.08 pp WER (p=0.0001)`；少样本开放词表 `Angrick NGSLS` `UBM A1 90.30 ± 1.10%` 同时显著击败 `Scratch (-10.32 pp)` 与 `GRU-CTC (-11.51 pp, p=0.0001)`；`Angrick 50words` 真 `500 Hz` `12 mm (18-ch)` 稀疏网格 `UBM 88.57% / cal 85.65%` 击败 `Scratch +27.84 pp (p=0.0001)` 并反超 `GRU-CTC 89.41%`；同时诚实揭示固定稠密 `4 mm` 单脑闭集下 `GRU-CTC` 显著领先 Transformer、`Bouchard EC2` `seed=42` CTC 插入失稳以及异构未配准坐标系下 `0-shot` 多数类坍缩边界）
* 🗂️ *历史探索分支归档（`v6 / v7` 单微电极边际边界实验，见下方复盘反思）*：[06_V6_Charter_And_V7_Architecture_Spec.md](./06_V6_Charter_And_V7_Architecture_Spec.md) · [07_V6_Expressive_And_SelfHeal_Report.md](./07_V6_Expressive_And_SelfHeal_Report.md) · [08_V7_InnerSpeech_And_Privacy_Report.md](./08_V7_InnerSpeech_And_Privacy_Report.md)

> [!NOTE]
> **🧭 代际演进工程反思（为何确立 `v5` 为正统主干，并将 `v6 / v7` 归档为单点边界探索？）**：
> 1. **`v5` 已完成“通用声学下半身”与“单患者微电极上半身”的双重收敛**：`45D SAPPI -> LibriTTS-R 100h (160 人 2-Step MeanFlow)` 完全独立于脑电传感器与受试者，在 `T15` 微电极上已达 `6.03% Text WER` / `9.98% Whisper WER` 与 `33.62 ms` `Mode S1-Dense`（`40.68% Whisper WER`）。
> 2. **对 `v6 / v7` 路线的诚实反思**：在 `T15` 单一 Utah 微电极受试者的小样本子任务（24–48 句）上继续堆叠局部补丁出现了显著的边际收益递减与主指标折损——`v6` 注入主动副语言残差导致 `Mode S2 Whisper WER` 由 `9.98%` 退化至 `17.04%`，`Mode S1.5`（`41.4 ms / 46.54%`）在延迟与词错率上均未超越 `v5 Mode S1-Dense`（`33.6 ms / 40.68%`），零提示 Sinkhorn 自愈在 5 个漂移会话上的宏平均 `PER` 仅微动 `-0.53 pp`；`v7` 虽在神经科学上证实了 `i6v/55b` 与 `M1` 的默想解剖双分离及 `0.0-bit` 门锁安全性，但 `125k` 开放词表纯内部言语受限于生理信噪比（合成 `WER 88.99%`），尚不足以支撑开放自由语音合成。
> 3. **回归临床主航道**：`v5` 真正待突破的结构性短板并非 `T15` 单人边角特性，而是让这套被试无关的 `100h 2-Step MeanFlow` 声学底座走出全球仅个位数的 Utah 微电极孤岛，结合大规模预训练脑电基础模型（`Universal Brain`）与因果知识蒸馏，服务临床成百上千例主流 **`ECoG / sEEG`** 患者。
* 🤗 **Hugging Face 开源预训练权重与评测归档**：[TYTYZhu/NeuroFlow-Voice-v5](https://huggingface.co/TYTYZhu/NeuroFlow-Voice-v5) · [TYTYZhu/NeuroFlow-Voice-v5-Clinical-iEEG](https://huggingface.co/TYTYZhu/NeuroFlow-Voice-v5-Clinical-iEEG) · [TYTYZhu/NeuroFlow-Voice-v6-v7](https://huggingface.co/TYTYZhu/NeuroFlow-Voice-v6-v7)
* 🧠 **Hugging Face 在线三模态实时推理演示页（纯浏览器 ONNX Runtime Web WASM SIMD · `$0` 永久零服务器成本 · Utah 微电极 + ALS 128-ch ECoG + Bouchard 256-ch vSMC + 50 FPS 3D 原生皮层/模板热图 + `v5.1.1` 5-Seed 消融审计抽屉）**：[TYTYZhu/NeuroFlow-Voice-v5-Demo](https://huggingface.co/spaces/TYTYZhu/NeuroFlow-Voice-v5-Demo)（本地版本控制源码镜像位于 [`hf_space_wasm_demo/`](./hf_space_wasm_demo/README.md)，导出与一键推送脚本 [`scripts/export_v51_wasm_web_bundle.py`](./scripts/export_v51_wasm_web_bundle.py)）
* 🔊 **在线试听临床 `ECoG` 蒸馏合成与 `v5 / v6 / v7` 实测语音展示页**：[临床 ALS `128-ch` ECoG 蒸馏 AB 对照](https://innvation1.github.io/NeuroFlow-Voice/#v5-ubm-ieeg-demo) · [v5 对比试听](https://innvation1.github.io/NeuroFlow-Voice/#v5-audio-demo) · [v6/v7 归档试听](https://innvation1.github.io/NeuroFlow-Voice/#v6-audio-demo)

> 🔗 **系列开源仓库矩阵导航（Ecosystem Cross-Links）**：
> * 📚 **全栈理论与实验母仓**：[BCI-Research（面向 EE + SWE 的 12 周脑机接口从零入门课程库）](https://github.com/INNVATION1/BCI-Research)（本项目亦以 `git subtree` 方式同步维护于母仓 `Project_NeuroFlow_Voice/` 子目录）
> * 🚀 **当前独立镜像仓**：[NeuroFlow-Voice](https://github.com/INNVATION1/NeuroFlow-Voice)（`45D SAPPI` × 真人多说话人 `1-Step MeanFlow` × 纵向与 11 被试 3D 跨脑基座）
> * 🎙️ **姊妹声道物理合成仓**：[NeuroChimera-Stream](https://github.com/INNVATION1/NeuroChimera-Stream)（双流解码 × `CHIMERA` Rust/Wasm 2D 物理声道 FDTD 空气动力学实时发声）

系统在**严格零未来前瞻（`0.0` Future Leakage）**与**批处理 / 逐帧流式位级等价（`max_diff < 1e-5`）**约束下，构建了四层全解耦的实时脑机语音生成体系：

1. **可插拔空间读入层（[readin_adapters.py](./src/neuroflow/frontend/readin_adapters.py)）**：支持单被试跨月校准 `SessionAffineReadIn`、非线性低秩残差校准 `LoRAResidualSessionReadIn`，以及异构通道 + 3D 脑区立体定向坐标热插拔 `PerceiverCoordReadIn`；
2. **纵向/跨被试自监督因果主干（[multimodal_tfm.py](./src/neuroflow/frontend/multimodal_tfm.py)）**：6 层 `d_model=384` RoPE 环形 `KV-Cache` 滑窗 Transformer，支持无监督 `Masked Neural Span SSL` 与多任务声学/音素联合训练；
3. **45D `SAPPI` 双时钟标准瓶颈接口（[interface.py](./src/neuroflow/sappi/interface.py)）**：一套声学底座同时服务 **`Mode S1`（`38.16 ms` `pylsl` 帧同步听觉反馈轨）** 与 **`Mode S2`（`~150 ms` 词边界自然语速高可懂度轨，支持因果平滑韵律预测器 [prosody_predictor.py](./src/neuroflow/sappi/prosody_predictor.py) 与流式发音前缀树词级 LM [beam_lm_decoder.py](./src/neuroflow/sappi/beam_lm_decoder.py)）**；
4. **真人多说话人双空间 `1-Step MeanFlow` 声学先验底座（[causal_flow.py](./src/neuroflow/flow/causal_flow.py)）**：在 `LibriTTS-R` `25.00 小时` 40 位真实男女说话人语料上预训练并永久冻结，同时支持 **Space A（`ONNX StreamingVocos` `100-bin` 梅尔流形，`50 Hz`）** 与 **Space B（`Kyutai Mimi` `64D` 正交白化流形，`12.5 Hz`）** 及真人男女音色零重训实时热切换。

---

## 系统架构与整体训练流程总览（Architecture & Training Pipeline）

### 端到端实时因果模型架构（v1 → v4）

![NeuroFlow-Voice v1–v4 端到端因果流式模型架构](./docs/assets/neuroflow_architecture.svg)

### 全阶段解耦训练与跨脑迁移全流程

![NeuroFlow-Voice 全阶段解耦训练与跨脑迁移流程图](./docs/assets/neuroflow_training_pipeline.svg)

| 阶段 | 核心脚本 | 语料与规模 | 训练模块 vs. 冻结模块 | 核心目标与关键产出 |
| :--- | :--- | :--- | :--- | :--- |
| **Phase 1**<br>真人声学先验底座 | [`run_phase1_audio_prior.py`](./scripts/run_phase1_audio_prior.py) | `LibriTTS-R` 25h（40 位平衡男女说话人） | **训练**：`OT-CFM` 教师 $\to$ 有界 `1-Step MeanFlow`（Space A &amp; B）<br>**训练后永久冻结** | 构造被试无关 `45D SAPPI -> 24 kHz` 一步语音先验（`MCD_oracle 2.97 dB`，最佳音色 `WER 5.56%`） |
| **Phase 2**<br>纵向神经基础模型 | [`run_phase2_longitudinal_and_bridge.py`](./scripts/run_phase2_longitudinal_and_bridge.py) | `B2T25` (`T15` 45 Session / 16 个月) | **2A/2B 训练**：`SessionAffineReadIn` + 6L RoPE（`Masked SSL` + CTC/韵律）<br>**2C 校准**：冻结 `&gt;99%` 主干，50 句微调读入层；**全程冻结 Phase 1** | 40-Session + SSL 将 `PER` 压至 `14.04%`；5 个未来漂移月仅需 50 句（~5 min）校准（`PER 79.74% -> 41.68%`） |
| **v3 Route 1**<br>零重训高懂度桥接 | [`run_route1_high_intelligibility.py`](./scripts/run_route1_high_intelligibility.py) | `B2T25` `core_train` + 5 个未来漂移月 | **训练**：`CausalSAPPIProsodyPredictor`、`CausalWordLM`、`LoRAResidualSessionReadIn` + 因果熵 TTA<br>**冻结**：Phase 1 + Phase 2 主干 | 音素时长误差降至 `24.79 ms`，728 句流式 `Text WER` 降至 `26.11%`，48 句端到端语音 `WER` 直降 `35.41` pts 至 `45.81%` |
| **v3 Phase 3**<br>11 被试 3D 跨脑基座 | [`run_phase3_cross_subject.py`](./scripts/run_phase3_cross_subject.py) | 10 位 `3D-sEEG` + `T15` 256ch | **训练**：`PerceiverCoordReadIn` + 共享 6L RoPE 主干；少样本仅微调 `&lt;0.25%` 参数<br>**直连冻结 Phase 1 MeanFlow** | 未见新脑 `sub-03` 零样本 `VAD AUROC = 0.755`（Colab GPU `0.770`），参数量较从零训练减少 `183–186×` |
| **v4 (`F8–F11`)**<br>10 ms 三模态 × 密集流 | [`run_v4_b2voice25_meanflow.py`](./scripts/run_v4_b2voice25_meanflow.py) | *Nature 2025* `T15 B2V25` 37 Session（`100 Hz`） | **Stage 1**：8L `TriModalB2VFrontend`（LPCNet + RVQ + CTC + SSL）<br>**Stage 2**：从 Phase 1 先验零步恒等初始化 `PriorAnchoredDenseMeanFlow` + 静态 ONNX | `Mode S1-Dense` ONNX 端到端 **`32.17 ms`**；`Mode S2-v4` 流式 **`Text WER 8.18%`**、真人男/女声 **`WER 26.64% / 35.71%`**；留出日 `t15_day195` 25 句校准达 **`14.07% PER`** |
| **v5 (`Plan A · A1–A5`)**<br>100h `2-Step` × 双语料协同 | [`run_v5_plan_a.py`](./scripts/run_v5_plan_a.py) | `LibriTTS-R 100h`（160 人）+ `T15` `B2V25` + `B2T25`（双因果锚点） | **A1/A2**：`hidden=512` `2-Step MeanFlow` + 可微可懂度 Polish<br>**A3–A5**：双语料零泄露协同前端 + Stage 3A 跨韵律蒸馏 + `DysarthricRefractoryPacer` + Stage 3B Gated-LoRA | **`B2V25` Raw PER 降至 `9.71%–9.82%`**，留出日 `day195` 25 句达 **`8.51%`**；`Mode S2`（`ns=0.15`）提交 **`Text WER 6.03%`**、女声 2-Step **`Whisper WER 9.98%`**；零 LM `Mode S1-Dense` **`33.62 ms` / `Whisper 40.68%`**；2025 慢性漂移 5-session 0-shot PER 直降 **`17.49 pts`** |
| **v6 (`V6-M1..M5`)**<br>副语言 × `S1.5` × 零提示自愈 | [`run_v6_expressive_and_selfheal.py`](./scripts/run_v6_expressive_and_selfheal.py) | `T15` `day482` 控制集 + *Nature 2025* `.h5` + 2025 5-Session 连续流 | **训练**：`VolitionalProsodyResidualBridge`、`CausalRNNTBridge`、`SinkhornLoRASessionReadIn`（`Test-Then-Adapt`）<br>**冻结**：`v5` 100h `2-Step MeanFlow` + Anchor I/II 主干 | `day482` **疑问/陈述语调 `81.25%`**；零 LM `Mode S1.5` **`41.4 ms` / `Whisper WER 46.54%`**（较 `S1` `-18.63 pp`）；`2025.03.14` 零提示句自愈 **`PER 66.69% -> 56.65%`**；`Always-On` **`0.0 FWW/10m`**（`100%` 召回） |
| **v7 (`V7-M1..M4`)**<br>内部言语 × 精神密码 × `LIS` | [`run_v7_inner_speech_and_privacy.py`](./scripts/run_v7_inner_speech_and_privacy.py) | *Cell 2025* `T12/T15/T16/T17` 四患者（含完全闭锁 `LIS`）+ `15` 阵列 `HCP` | **训练**：正交子空间解耦迁移、`CausalMentalPasswordGate`、四患者 `Attempted vs. Pure Inner` 标度律<br>**冻结**：`v5` 声学底座 + `LOCKED` 硬件零泄露钳位 | `T15` 开放词表纯默想正交迁移 **`PER -10.24 pp`**；`T12` 精神密码 **`TPR 59.14%` / 默想误解锁 `6.49%` / `0.0 bit` 泄露**；四患者（含完全闭锁 `T17 LIS` `52.10% / 32.77%`）全显著 `p=0.001`，揭示 **`i6v/55b` 保留 vs. `M1` 归零** 解剖分离 |
| **`v5 × Universal Brain`**<br>临床跨患者 `iEEG` 新主线 | [`run_v5_ubm_ieeg.py`](./scripts/run_v5_ubm_ieeg.py) | `Angrick 2025` `128-ch` ALS ECoG + `Dutch` 10 人 `3D-sEEG` + `Bouchard 2013` `256-ch` vSMC ECoG | **Stage A (`.venv_ubm`)**：`Universal Brain` (`tiny/small/base`) + `Rank-16 LoRA` LP-FT<br>**Stage B**：`0.0 ms` `CausalDistilledIEEGStudent`<br>**冻结**：`v5` `100h 2-Step MeanFlow` | `Angrick 50words` 因果蒸馏 **`WER 57.67% / PER 66.28%`**（较从零训练 **`-12.00 / -10.97 pp`**，`25%` 低数据 **`-16.69 pp PER`**）；`Dutch` 未见脑 `sub-03 / sub-08` 10 词/0-shot **`PER -2.45 / -5.06 pp`**；`Bouchard EC2` `256-ch` **`PER 63.36%` / 帧音素 `47.45%`**（**`-6.08 / +5.74 pp`**），CPU ONNX **`6.54–7.21 ms`** |
| **`v5.1.1` (`Plan B · 5-Seed`)**<br>2D 物理双极 × 归因对照 × 15 脑零泄露 × 标度律 × `Q8` | [`run_v51_sprint.py`](./scripts/run_v51_sprint.py)<br>[`export_v51_wasm_web_bundle.py`](./scripts/export_v51_wasm_web_bundle.py) | `15` 人跨模态脑库（原生模板/表面/AC-PC 坐标 + 荷兰语词典 G2P + 零跨行 2D 物理双极） | **M1**：5-Seed `val` 门控 `A0→A3` + `GRU-CTC` / 双因子 Viterbi 归因对照<br>**M2A/B**：零目标 `val` 泄露 15 脑迁移（含坍缩诊断）+ 真 `500 Hz` `4/8/12 mm` 标度律<br>**M3**：`INT8 Q8` 零泄露 + `val` 校准 `blank_bias` 审计 | `EC2` 修复版 `A1` 逆转击败 `A0 -7.25 pp (p=0.0001)`；`NGSLS` `UBM A1 90.30 ± 1.10%` 同时击败 `Scratch (-10.32 pp)` 与 `GRU-CTC (-11.51 pp, p=0.0001)`；`50words` `12 mm (18-ch)` `UBM 88.57%` 较 Scratch `+27.84 pp (p=0.0001)` 并反超 `GRU-CTC`；诚实披露稠密 `4 mm` `GRU-CTC` 优势（`54.1% / 51.6%`）与异构 `0-shot` 多数类坍缩；`4/4` `Q8` 压缩 `3.61×` (`14.5 MB`)、零泄露 `0.0`、Apple Silicon 1-Core `0.65–0.70 ms`（详见 [10 白皮书](./10_V5_1_TimeDecoupled_MultiCohort_iEEG_Report.md)） |

---

## 一、环境准备与硬件兼容性（Prerequisites）

* **计算设备自动适配**：所有训练脚本均自动检测 **Apple Silicon (`mps`) $\to$ NVIDIA GPU (`cuda`) $\to$ `cpu`**，无需手动改代码；流式合成与延迟评测默认在单核 CPU + ONNX Runtime 上运行即可跑进 `< 39 ms` 实时线。云端 GPU 并行复现与 Drive 预处理归档见母仓 [Colab_GPU_Cloud_Reproduction_Guide.md](https://github.com/INNVATION1/BCI-Research/blob/main/docs/Colab_GPU_Cloud_Reproduction_Guide.md) 与 [Colab_GPU_Full_Reproduction.ipynb](https://github.com/INNVATION1/BCI-Research/blob/main/notebooks/Colab_GPU_Full_Reproduction.ipynb)。
* **系统级依赖（仅 `pylsl` 闭环测试需要 `liblsl`）**：
  * **macOS**: `brew install labstreaminglayer/tap/lsl`
  * **Linux / Conda**: `conda install -c conda-forge liblsl`（或从 [liblsl Releases](https://github.com/sccn/liblsl/releases) 安装对应 `.deb`）
* **外置硬盘与国内网络加速（可选但超实用）**：
  ```bash
  # 可选 1：将所有数据集、预训练权重和输出音频重定向到大容量外置 SSD（保持代码仓仅数 MB）
  export NEUROFLOW_STORAGE_ROOT="/Volumes/ExternalSSD/neuroflow_assets"   # Linux 可填 $HOME/ssd/neuroflow_assets

  # 可选 2：国内网络加速 HuggingFace 声码器与数据集拉取
  export HF_ENDPOINT="https://hf-mirror.com"
  ```

---

## 二、三档渐进式爽跑指南（Choose Your Track）

### ⚡ Track A：1 分钟零数据极速自检（无需下载任何数据集、无需 GPU）

克隆仓库后，**不用下任何大文件**即可一键验证包安装、严格因果性（`0.0` 未来泄露）、批处理/单步流式等价性、有界 `1-Step MeanFlow` 与 3D `PerceiverCoordReadIn`：

```bash
# 若独立克隆镜像仓：git clone https://github.com/INNVATION1/NeuroFlow-Voice.git && cd NeuroFlow-Voice
# 若从母仓 BCI-Research 进入：cd Project_NeuroFlow_Voice

# 方式 1：使用 uv（极速推荐，约 15 秒装完）
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[dev]"

# 方式 2：若未安装 uv，使用标准 venv + pip 完全等价：
# python3 -m venv .venv
# .venv/bin/pip install --upgrade pip
# .venv/bin/pip install -e ".[dev]"

# 运行代码风格检查、mypy --strict 严格类型检查与全套单元测试
.venv/bin/ruff check src tests scripts
.venv/bin/mypy --config-file pyproject.toml src tests scripts
.venv/bin/pytest -v tests
```

---

### 🚀 Track B（主推）：全解耦基础模型流水线一键复现（`Phase 1` $\to$ `Phase 2` $\to$ `v3`）

所有数据拉取脚本均为**100% 公开免登录直连下载**，内置**HTTP 断点续传、SHA256/CRC32 校验与 `.npy` 零拷贝内存映射缓存（OOM-free）**——中途随时 Ctrl+C 中断，下次重跑自动秒级跳过已完成阶段！

| 步骤与脚本 | 作用说明 | 下载/磁盘占用 | 典型首次运行耗时 (MPS / GPU) |
| :--- | :--- | :---: | :---: |
| `download_pretrained_codecs.py` | 缓存 `Vocos 24kHz`、`Kyutai Mimi` 声码器与 `Wav2Vec2` 评估器 | ~1.2 GB | ~1–2 分钟 |
| `download_libritts_r_subset.py` | 拉取 `LibriTTS-R` 25h（40 位平衡男女说话人）录音室语音 | ~3.6 GB | ~3–6 分钟 |
| `download_b2t25_longitudinal.py` | 拉取 `Brain-to-Text '25` (`T15`) 全量 45 个临床纵向 Session | ~9.5 GB | ~5–12 分钟 |
| `download_dutch_10subjects.py` | *(Phase 3 需要)* 并行 Range 拉取全部 10 位人类 `3D-sEEG` 被试 | ~4.5 GB | ~3–6 分钟 |

#### 1. 拉取声码器与公开数据集

```bash
# 1) 缓存本地预训练声码器 (Space A Vocos, Space B Mimi) 与 Wav2Vec2 独立评估模型
.venv/bin/python scripts/download_pretrained_codecs.py

# 2) 拉取 Phase 1 真人多说话人语料 (LibriTTS-R 25h) 与 Phase 2 纵向脑机语料 (B2T25 45 Sessions)
.venv/bin/python scripts/download_libritts_r_subset.py
.venv/bin/python scripts/download_b2t25_longitudinal.py
```

#### 2. 运行训练与端到端闭环评测（均自动落盘缓存，后续阶段零返工复用）

```bash
# [Phase 1] 训练并冻结 40 说话人 Space A/B 1-Step MeanFlow 真人声学先验底座
# (💡 若只想 3 分钟极速冒烟跑通全流程，可加参数：--l1-steps-a 200 --cfm-steps-a 300 --mf-steps-a 200 --l1-steps-b 200 --cfm-steps-b 300 --mf-steps-b 200 --eval-utts 8)
.venv/bin/python scripts/run_phase1_audio_prior.py

# [Phase 2] 40-Session 纵向 SSL 预训练 + 5 个未来漂移月 5 分钟校准 + S1/S2 双时钟发声
# (💡 极速冒烟可加参数：--ssl-steps 150 --sup-steps 300 --skip-no-ssl-ablation --eval-trials 8)
.venv/bin/python scripts/run_phase2_longitudinal_and_bridge.py

# [v3 · 路线 1] 零重训主干升级：因果平滑韵律预测器 + 流式发音前缀树词级 LM + LoRA 非线性慢漂移校准
.venv/bin/python scripts/run_route1_high_intelligibility.py

# [v3 · 路线 2 / Phase 3] 下载 10 位 3D-sEEG 被试 + 训练 PerceiverCoordReadIn 跨被试/跨模态基础模型与零样本/少样本迁移
.venv/bin/python scripts/download_dutch_10subjects.py
.venv/bin/python scripts/run_phase3_cross_subject.py

# [v4 · F8–F11] T15 Brain-to-Voice 2025 (10 ms) 三模态编码 + 零步恒等密集 1-Step MeanFlow + 静态 ONNX 闭环评测
# (需提前解压 Dryad 公开数据集 t15_brain_to_voice_2025 并通过 --b2v25-root 或 B2V25_DATA_ROOT 指定)
.venv/bin/python scripts/run_v4_b2voice25_meanflow.py --b2v25-root /path/to/t15_brain_to_voice_2025

# [v5 · Plan A · A1–A5] 方式 1：直接从 Hugging Face Hub 拉取开源预训练权重跳过从头训练（推荐）
# (可选 --anchor prior_only 仅拉取 485 MB 被试无关 100h 声学底座，或 prospective_day195 / both)
.venv/bin/python scripts/download_v5_pretrained_weights.py --anchor prospective_day195

# [v5 · Plan A · A1–A5] 方式 2：端到端训练 / 复用已下载权重直接跑双时间锚点全量评测
.venv/bin/python scripts/run_v5_plan_a.py --anchor prospective_day195
.venv/bin/python scripts/run_v5_plan_a.py --anchor prospective_2025_drift --stage neural_and_eval

# [v6 · V6-M1..M5] 脑控主动语调桥接 + Mode S1.5 流式 RNN-T + 2025 零提示句漂移自愈 + Always-On 连续流评测
.venv/bin/python scripts/run_v6_expressive_and_selfheal.py --b2v25-root /path/to/t15_brain_to_voice_2025

# [v7 · V7-M1..M4] 拉取 Cell 2025 内部言语/完全闭锁 (T12/T15/T16/T17) 公开数据并运行正交子空间解耦 + 精神密码隐私门锁评测
.venv/bin/python scripts/download_v7_inner_datasets.py --target-root /path/to/kunz_2025_inner_speech
.venv/bin/python scripts/run_v7_inner_speech_and_privacy.py --inner-root /path/to/kunz_2025_inner_speech

# [v5 / v5.1 × Universal Brain Clinical iEEG] 方式 1：从 Hugging Face Hub 直接拉取 v1 + v5.1 因果蒸馏学生权重 (.pt + FP32/Q8 .onnx)、消融报告与可选 WASM Web 资产包
.venv/bin/python scripts/download_v5_ubm_ieeg_weights.py --suite all --include-reports
.venv/bin/python scripts/download_v5_ubm_ieeg_weights.py --version v51 --suite all --include-reports --include-onnx-web

# [v5 / v5.1 × Universal Brain Clinical iEEG] 方式 2：冻结复用 v5 100h 声学底座 + 隔离 .venv_ubm 教师微调与 0.0 ms 因果蒸馏 / v5.1 四阶段消融重训
.venv/bin/python scripts/download_v5_pretrained_weights.py --anchor prior_only
.venv/bin/python scripts/run_v5_ubm_ieeg.py --phase all --ubm-python /path/to/.venv_ubm/bin/python
.venv/bin/python scripts/run_v51_sprint.py --stage all --ubm-python /path/to/.venv_ubm/bin/python
```

---

### 🎧 Track C：打开浏览器交互式盲听评测台（HTML Showcase）与可选 `v1` 基线

运行完实验后，一键生成交互式盲听网页并在本地浏览器丝滑试听真人原声、`L1`、`OT-CFM` 与 `1-Step MeanFlow`（女声 / 男声切换）的对比效果：

```bash
# 1. 生成交互式盲听汇总页 (写入 outputs/showcase_index.html)
.venv/bin/python scripts/build_interactive_showcase_html.py

# 2. 启动零依赖本地静态服务，随后在浏览器打开 http://localhost:8080/showcase_index.html
python3 -m http.server 8080 -d outputs
```

<details>
<summary>📌 <b>（可选）复现早期单被试联合训练基线（v1 · Suites 1 & 2）</b></summary>

`v1` 基线脚本 `scripts/run_neuroflow_experiments.py` 额外使用轻量 `Piper` 合成器构造单被试替代声学目标，并读取 `Dutch-iBIDS sub-03`：

```bash
# 1. 确保 Dutch sEEG 数据与轻量 Piper 语音包已就绪（自带独立拉取脚本，零外部仓库依赖）
.venv/bin/python scripts/download_dutch_10subjects.py
.venv/bin/python scripts/download_piper_voice.py

# 2. 运行 v1 双套件实验（自动选择 MPS / CUDA / CPU）
.venv/bin/python scripts/run_neuroflow_experiments.py
```

</details>

---

## 三、项目目录结构说明（Repository Layout）

所有数据集、权重与音频输出均存放在 `.gitignore` 忽略目录中（支持 `NEUROFLOW_STORAGE_ROOT` 重定向）：

```text
NeuroFlow-Voice/                             # (母仓内对应 Project_NeuroFlow_Voice/)
├── .github/workflows/ci.yml                 # 独立仓 GitHub Actions 自动化单测与静态检查
├── .gitignore / LICENSE                     # 独立仓大体积资产隔离规则与开源协议
├── 00_Architecture_Spec.md                  # 系统架构与数学设计说明书
├── 01_NeuroFlow_Evaluation_Report.md        # v1 (F0–F3) 双套件评估与 35 WPM 物理边界白皮书
├── 02_Longitudinal_And_AudioPrior_Report.md # v2 (F4–F6) 真人声学先验 × 45-Session 纵向预训练白皮书
├── 03_CrossSubject_And_HighIntelligibility_Report.md # v3 高可懂度桥接 × 11 被试 3D Perceiver 跨脑基座白皮书
├── 04_V4_BrainToVoice25_Evaluation_Report.md         # v4 (F8–F11) T15 Brain-to-Voice 2025 三模态 × 密集流评估白皮书
├── 05_V5_PlanA_DualCorpus_2StepMeanFlow_Report.md    # v5 (Plan A · A1–A5) 100h 2-Step MeanFlow × 双语料前瞻评估白皮书
├── 06_V6_Charter_And_V7_Architecture_Spec.md         # v6 立项与 v7 架构设计规范书
├── 07_V6_Expressive_And_SelfHeal_Report.md           # v6 (V6-M1..M5) 副语言语调 × Mode S1.5 × 零提示自愈 × Always-On 白皮书
├── 08_V7_InnerSpeech_And_Privacy_Report.md           # v7 (V7-M1..M4) 内部言语解耦 × 精神密码隐私锁 × 4-Patient LIS 标度律白皮书
├── 09_V5_UniversalBrain_Clinical_iEEG_Report.md      # v5 × Universal Brain 临床 ECoG/3D-sEEG 跨患者因果蒸馏白皮书
├── 10_V5_1_TimeDecoupled_MultiCohort_iEEG_Report.md  # v5.1.1 (Plan B · 5-Seed) 2D 双极 × GRU-CTC 对照 × 15 脑零泄露 × 标度律 × Q8 白皮书
├── hf_space_wasm_demo/                      # 零服务器成本浏览器 WASM 三模态实时推理 Space 源码镜像 (TYTYZhu/NeuroFlow-Voice-v5-Demo)
├── pyproject.toml                           # 包依赖、ruff 与 mypy --strict 静态检查配置
├── src/neuroflow/                           # 核心 Python 包源码
│   ├── dsp/                                 # 因果半高斯平滑、sEEG 多子带滤波与零泄露归一化
│   ├── vocoder/                             # Space A (ONNX Streaming Vocos) & Space B (Kyutai Mimi 64D)
│   ├── alignment/                           # Dutch sEEG 真实人声库与 B2T25 呼吸短语因果对齐库
│   ├── sappi/                               # 45D SAPPI 双时钟接口、构音障碍不应期门控、因果韵律预测器与流式前缀树词级 LM
│   ├── acoustic_prior/                      # LibriTTS-R 20ms MAP 对齐与 40 说话人 MeanFlow 预训练
│   ├── frontend/                            # NeuralReadInAdapter (Affine/Perceiver) + 6 层因果 Transformer
│   ├── longitudinal/                        # T15 45-Session 零拷贝分片存储、线性/LoRA 非线性跨月校准
│   ├── cross_subject/                       # 10 被试 3D-sEEG + T15 跨模态存储与 Perceiver 基础模型训练
│   ├── flow/                                # 有界端点参数化 L1 / Frame-Causal OT-CFM / 1-Step & 2-Step MeanFlow
│   ├── v4_b2v/                              # v4 100 Hz 三模态前端、LPCNet RVQ、密集先验流与静态 ONNX 导出
│   ├── v5_plan_a/                           # v5 100h 先验、可微可懂度损失、双锚点防火墙、Gated-LoRA 与 Stage 3A/3B
│   ├── v6_expressive_selfheal/              # v6 主动韵律残差桥接、流式 RNN-T、Sinkhorn 零提示自愈与 Always-On 引擎
│   ├── v7_inner_privacy/                    # v7 内部言语子空间正交解耦、精神密码隐私防火墙与四患者 LIS 标度律
│   ├── ubm_ieeg/                            # v5 × Universal Brain 临床 iEEG 离线 LoRA 教师桥接与 0.0 ms 因果蒸馏学生
│   ├── runtime/                             # v1 流式引擎与 DualClockSAPPIRuntime + pylsl 闭环收发
│   └── eval/                                # Kubichek MCD、高频调制锐度 (HF Flux)、Whisper + Wav2Vec2 双裁判与 PER/WER
├── scripts/                                 # 免登录数据拉取、Phase 1–3 / Route 1 / v4 训练评测与 HTML 生成脚本
├── tests/                                   # 严格因果零泄露、批/流式等价性与适配器单元测试
├── data/                                    # [Git Ignored] 原始语料与 .npy 零拷贝内存映射缓存
├── models/                                  # [Git Ignored] 预训练声码器权重与各阶段模型检查点 (.pt)
└── outputs/                                 # [Git Ignored] 评测汇总 JSON、合成对比 .wav 与 showcase_index.html
```

---

## 四、核心实测指标里程碑速览

* **Phase 1 真人多说话人 `1-Step MeanFlow` 声学底座（`LibriTTS-R` 40 位说话人盲测）**：`Space A` 一步生成实现 **`MCD_oracle = 2.97 dB`**、**`MCD_human = 3.66 dB`**（`< 3.8 dB`），流网络单核 CPU 推理仅 **`3.39 ms`**，优选真人女声（`spk#4446`, `182.9 Hz`）/ 男声（`spk#8297`, `111.6 Hz`）验证集 **`Wav2Vec2 WER = 5.56% / 6.75%`**，全面优于 2 步 / 4 步 `OT-CFM`；
* **Phase 2 纵向神经解码标度律（`T15` 零语言模型原始 `PER`）**：相同 6-Session 未见盲测子集上实现 **`18.72%`（v1 6-Session） $\to$ `16.03%`（v2 40-Session 无 SSL） $\to$ `14.04%`（v2 40-Session + Longitudinal SSL）** 三级阶跃下降；全量 40-Session（`728` 句，横跨 16 个月）零 LM 原始 `PER` 由 `23.51%` 降至 **`19.62%`**；
* **5 个未来慢性漂移月份（相隔 5.5–8.5 个月）极速校准**：冻结 `>99%` 主干参数、仅用 **50 句（`~5 分钟`）** 校准读入层，5 个未来月份平均 `PER` 由从零训练基线的 `79.74%` 降至 **`41.68%`**（线性基线），叠加 `v3` `LoRAResidualSessionReadIn` + 因果熵最小化 `TTA` 与升级桥接后，5 个未来月份平均合成语音 `WER` 由 `101.43%` 直降至 **`78.62%`**（相隔 8.5 个月的 `2025.04.13` 达 **`38.66%` PER / `61.56%` 语音 WER**，`2025.01.12` 达 **`30.10%` PER / `68.29%` 语音 WER**）；
* **`v3` 零重训高可懂度桥接（Route 1）**：在不修改任何 Phase 1/2 主干权重的前提下，`CausalSAPPIProsodyPredictor` 将音素时长误差由 `40.67 ms` 压至 **`24.79 ms`**，`StreamingCTCPrefixBeamDecoder + CausalWordLM` 将全量 `728` 条未见测试句流式 `Text WER` 从 `55.16%` 腰斩至 **`26.11%`**（单步仅 **`0.081 ms`**），48 句端到端真人语音 **`Wav2Vec2 WER` 由 `81.22%` 直降 `35.41` 个百分点至 `45.81%`**（男声热切换 **`49.73%`**，多句达到 **`0.0%` WER**）；
* **`v3` 跨 11 被试 3D 空间核基座与零/少样本新大脑迁移（Phase 3）**：满秩三维皮层空间核 `PerceiverCoordReadIn` 在完全未见新人类大脑 `sub-03` 上实现 **0 样本纯 3D 坐标直推 `VAD AUROC = 0.755`（全段 `MCD = 1.65 dB`）**，仅微调 `<0.25%` 参数（较从零训练节省 **`183–186 倍`**参数）即在 `sub-03`（10 词 `F1 = 0.584, r = 0.636`）与稀疏触点被试 `sub-08`（30 词 `F1 = 0.458` vs 从零训练 `0.333`）上超越单被试从零训练，并零重训直连冻结 Phase 1 `1-Step MeanFlow` 实现 **`~39 ms`** 实时发声；
* **双时钟实时 `pylsl` 闭环合成与真人音色热切换**：`Mode S1` 端到端闭环总延迟 **`38.16 ms`**（`LSL` 跳延时 `0.322 ms`），`Mode S2` `v3` 端到端词提交闭环总延迟 **`149.05 ms`**（`LSL` 跳延时 `0.493 ms`）；
* **`v4`（`T15 Brain-to-Voice 2025` 全量 37 Session · CUDA GPU 实测，见 [04 白皮书](./04_V4_BrainToVoice25_Evaluation_Report.md)）**：`8` 层 `d=512` `100 Hz` 三模态 `TriModalB2VFrontend` 在 `494` 条未见测试试次上取得 **`Raw PER = 14.27%`**、**`pitch_r = 0.7156`**、**`voicing_r = 0.8117`**（`lpc20_r = 0.4790`）；全静态单步 ONNX `Mode S1-Dense` 端到端闭环压至 **`32.17 ms`**（`MCD_prior = 1.995 dB`，单帧逐点 `ASR WER = 95.81%` 待继续攻关）；`Mode S2-v4` 达成 **`committed_text_wer = 8.18%`**、端到端真人男声 **`Wav2Vec2 WER = 26.64%`**（女声 **`35.71%`**）；留出未见日 `t15_day195`（`305` 试次）仅需 **`25` 句（`13.69 s`）** 即由 `15.62%` 校准至 **`14.07% PER`**。
* **`v5`（`Plan A` · `LibriTTS-R 100h` 160 人 `2-Step MeanFlow` × 双语料前瞻协同 · Colab L4 实测，见 [05 白皮书](./05_V5_PlanA_DualCorpus_2StepMeanFlow_Report.md)）**：
  * **Stage A1/A2（`100h` 160 说话人声学底座）**：`2-Step MeanFlow`（`NFE=2`）在 `48` 条未见常长句上将 `Wav2Vec2 / Whisper WER` 从 `1-Step` 的 `29.28% / 19.55%` 压至 **`19.39% / 14.38%`**（流式 `StreamingVocos` `Whisper = 14.29%`）；
  * **Anchor I（`prospective_day195` · 严格 `<= 2024.02.15` 27 B2T + 37 B2V）**：`B2V25` 测试 `Raw PER` 降至 **`9.82%`**（`pitch_r = 0.7275, voicing_r = 0.8177`），完全未见留出日 `t15_day195` 仅 25 句（`12.99 s`）降至 **`8.51% PER`**（较 `v4` `-39.5%` rel）；`Mode S2-v5`（自然听感 `noise_scale = 0.15`）实现流式 **`Text WER = 6.03%`**、女声 2-Step **`Whisper WER = 9.98%`**（男声 `15.40%`，优于 `1-Step 16.88%`）；零 LM 帧同步 `Mode S1-Dense`（`DysarthricRefractoryPacer` + `1-Step ONNX`）达成 **`33.95 ms`** E2E / **`50.32% Whisper WER`**；
  * **Anchor II（`prospective_2025_drift` · 严格 `<= 2025.01.10` 40 B2T + 37 B2V）**：`B2V25` 测试 `Raw PER` 进一步降至 **`9.71%`**；零 LM `Mode S1-Dense` 达 **`33.62 ms`** E2E / **`40.68% Whisper WER`**（`MCD = 2.865 dB`）；在 `5` 个未见 2025 慢性漂移月（`2025.01.12–04.13`）上，0-shot `Raw PER` 较 Anchor I 直降 **`17.49` pts**（`72.06% -> 54.57%`），50 句（`16.6 s`）校准均达 **`45.87% PER`**（`t15.2025.01.12` 达 **`32.67%`**, `t15.2025.04.13` 达 **`39.75%`**）。
* **`v6`（`Expressive + Self-Healing + Always-On` · GCE NVIDIA L4 实测，见 [07 白皮书](./07_V6_Expressive_And_SelfHeal_Report.md)）**：
  * **同台对照 *Nature 2025* 官方 `brain2voice_t15_day193.h5`（`V6-M1`）**：在 `t15_day195` 上复现官方 `20D` LPCNet 相关性（`mean_20d_r = 0.5577`, `energy_c0_r = 0.9249`, `voicing_r = 0.8368`, `pitch_r = 0.6682`）；
  * **脑控主动副语言语调与零 LM `Mode S1.5`（`V6-M2/M3`）**：在相隔 9.5 个月的 `t15_day482` 控制实验评估集上达成**疑问升调 vs. 陈述降调波形解码准确率 `81.25%`**；零语言模型 `CausalRNNTBridge`（`Mode S1.5`）在单核 CPU 实测 **`41.43 ms`** 端到端延迟下将 `Whisper WER` 从 `v5 Mode S1` 的 `65.17%` 直降 **`18.63 pp` 至 `46.54%`**（`Mode S2-v6` `Text WER = 6.03%`, `Whisper WER = 17.04%`）；
  * **零提示句跨年漂移自愈与 `Always-On` 全天候状态机（`V6-M4/M5`）**：严格遵循 `Test-Then-Adapt`（`0` 监督标签 + InfoMax 防坍缩回滚看门狗），将重度慢性漂移日 `t15.2025.03.14` 收敛 `PER` 由 `66.69%` 无监督压降至 **`56.65%`（`-10.04 pp`）**；在 `5.80 分钟` 未切分静息+言语连续流中实现 **`0.0` 次误唤醒/10分钟**、**`0.0` 误播词/10分钟** 与 **`100.0%` 真实言语段召回率**。
* **`v7`（`Inner Speech Subspace Disentanglement × Mental Password Firewall × 4-Patient LIS Scaling` · GCE NVIDIA L4 实测，见 [08 白皮书](./08_V7_InnerSpeech_And_Privacy_Report.md)）**：
  * **同脑 `Overt -> Pure Inner Speech` 流形几何与正交迁移（`V7-M1`）**：量化 `T15` 尝试发声与纯内部言语前 16 主角（最小 `9.88°`、中位 `32.50°`、$\overline{\cos^2\theta}=0.5639$），在混合 `125k` 开放大词表纯内部言语上通过正交子空间对齐迁移将 `PER` 从从零训练的 `88.17%` 压至 **`77.93%`（`-10.24 pp`）**；
  * **符合 `IEC 62304` 联锁范式的认知隐私防火墙（`V7-M2`）**：`CausalMentalPasswordGate`（精神口令 `"chitty chitty bang bang"`）在 `T12` 上实现 **`59.14%` 口令唤醒召回率**，将无提示自发默想误解锁率压至 **`6.49%`**、静默心算/序列记忆误解锁率压至 **`8.33%`**，且 `LOCKED` 态下游 `45D SAPPI` 信息泄露严格为 **`0.0000 bits`**（单核 CPU 单步 `P50 = 3.55 ms`）；
  * **四患者临床失语/完全闭锁（`LIS`）标度律与 `15` 阵列皮层解剖分离发现（`V7-M3`）**：横跨 `T15`、`T16`（纯内部言语 `77.94%`）、`T12`（纯内部言语 `52.48%`）与**呼吸机依赖完全闭锁综合征受试者 `T17`（`lis_attempted = 52.10%`, `lis_inner = 32.77%`）** 全部达到 `1,000` 次置换检验 **`p = 0.001`** 极显著解码；15 阵列 `HCP` 分区消融揭示**腹侧前运动皮层 `i6v` 与中额回 `55b` 强力保留纯内部言语表征，而初级运动皮层 `M1` 与背侧 `s6v` 在纯默想时跌落至随机机遇线（`p > 0.06` NS）**。
* **`v5 × Universal Brain` 临床颅内脑电跨患者新主线（GCE `Tesla V100` 训练 × 单核 CPU `ONNX` 闭环实测，见 [09 白皮书](./09_V5_UniversalBrain_Clinical_iEEG_Report.md)）**：
  * **Phase 1A（`Angrick 2025` 临床 ALS 慢性 `128-ch` ECoG）**：在 `50words`（`1,500 train / 200 val / 300 test`）上，`Stage A` `Universal Brain` 随容量单调提升（`Tiny 88.28% -> Small-LoRA 80.01% -> Base-LoRA 77.39% PER, VAD AUROC 0.9699`）；`Stage B` **`0.0 ms` 零泄露因果蒸馏学生**（单核 CPU ONNX `P50 = 6.54 ms`, `max_future_leak = 0.0`）直连 100% 冻结 `v5 100h 2-Step MeanFlow`，达成 **`57.67% WER`（`42.33%` 词准确率）/ `66.28% PER`**，较同架构从零训练直降 **`-12.00 pp WER / -10.97 pp PER`**（`25%` 极低数据量下直降 **`-16.69 pp PER`**）并反超非因果 `UBM-Base-LoRA` 教师 `-18.00 pp WER`；相隔 `+17` 个月远期会话仅微调 `<0.25%` 空间核参数（`11.7 s`）即由 `96.94%` 恢复至 **`79.59%–81.63% WER`**；在 `NGSLS` ~700 词单次曝光开放词表上将 `PER` 压至 **`89.06%`**（`VAD AUROC 0.8457` vs 从零训练 `91.20% / 0.8250`）；
  * **Phase 1B（`Dutch-iBIDS` 10 人 `3D-sEEG` 跨脑迁移）**：8 位 Held-In 受试者预训练后迁移至完全未见新脑，`UBM-Distilled` 在 `sub-03`（`127` 导）`0-Shot / 10` 词校准上超越从零训练（`92.46% vs 94.91% PER, -2.45 pp`），并在稀疏触点新脑 `sub-08`（`54` 导）`0-Shot` 上打破从零训练的 `100.0%` 空白坍缩（**`94.94% PER, -5.06 pp`**，`VAD AUROC -> 0.5522`）；
  * **Phase 2（`Bouchard 2013` 高密度 `256-ch` vSMC ECoG 英语 CV 音节构音）**：在焦点 vSMC 覆盖的 `EC2`（`378` 测试试次）上，`Stage A` 由 `UBM-Small 79.63%` 显著缩放至 **`UBM-Base-LoRA 68.65% PER`**（`VAD AUROC 0.9953`），`0.0 ms` 因果蒸馏学生进一步突破至 **`63.36% PER`**（较从零训练 **`-6.08 pp`**）、**活跃发声帧音素准确率 `47.45%`（`+5.74 pp`）**、`VAD AUROC 0.9023`（`+0.0809`）与能量相关性 `r = 0.7139`（`+0.1698`），单核 CPU ONNX 仅 **`7.12 ms`**；在广域网格双倍样本的 `GP31`（`904` 测试试次）上量化了空间信噪比饱和边界（`UBM-Base-LoRA 78.10% PER`、因果学生 `80.09% PER`、硬标签 `C->V` 边界 `MAE = 76.7 ms`、`25%` 低数据活跃帧准确率 `+1.87 pp`）。
* **`v5.1.1`（`Plan B · 5-Seed` 方法学加固全矩阵 · Colab L4 + A100-80GB 实测，见 [10 白皮书](./10_V5_1_TimeDecoupled_MultiCohort_iEEG_Report.md)）**：
  * **Stage M1 5-Seed 消融与三大归因对照（`42, 2026, 7, 1337, 99` · 零跨行 2D 物理双极 · 去神谕 `blind_cv_boundary_mae_ms`）**：
    * **架构分工边界**：在单患者固定稠密 `4 mm` 网格闭集任务上，零 UBM 2 层因果 `GRU-CTC` 强基线显著领先 6 层坐标 Transformer（`Angrick 50words: 54.12 ± 4.72% PER / 35.53% WER`；`Bouchard EC2: 51.59 ± 1.27% PER / blind_CV 43.9 ms`；`GP31: 79.57 ± 2.15% PER / blind_CV 52.5 ms`，均 `p=0.0001`）；而在少样本开放词表 **`Angrick NGSLS`**（`515` 训练试次，~700 词）上，`Scratch`（`100.62%`）与 `GRU-CTC`（`101.81%`）双双过拟合崩溃，**`UBM A1` 以 `90.30 ± 1.10% PER`（`95% CI [87.99, 92.67]`）同时显著击败两者（`-10.32 pp / -11.51 pp`, `p=0.0001`）**；
    * **`A1` 辅音护盾去偏逆转 & 双因子解耦**：在 `Bouchard EC2` 上，启用 `shield_active_consonants=True` + `tau=0.50` 的 `A1` 彻底逆转 `v5.1.0` 的崩塌并显著击败 `A0`（`62.51% -> 55.26% PER`, **`-7.25 pp`**, `WER 97.83% -> 92.75%`, **`p=0.0001`**）；在 `Angrick 50words` 上，双因子对照证实在 `Scratch`（`78.42%`）→ `Scratch+Viterbi`（`73.86%, p=0.0011`）之上，`UBM A0`（`val` 胜出 `69.62 ± 4.08%`, `WER 57.20%`, 端到端 `v5` 合成 **`Whisper WER 70.83%`**, `MCD 4.38 dB`）仍带来显著净增益（`-4.24 pp vs Scratch+Viterbi, p=0.0007`），`A3` 在测试集进一步达到 `67.55 ± 2.21% PER / 56.47% WER`；
  * **Stage M2A 15 脑原生坐标零目标 `val` 泄露迁移与坍缩诊断（5 Seeds · 荷兰语词典 G2P 重建）**：严格锁死 `zero_target_val_leakage_verified = true` 后，12 脑共享基座（`B1/B2`）在极少样本（`10/25` 试次）下以 `p=0.0001–0.021` 彻底消除目标脑从零训练 `B0` 的 CTC 插入失控（`GP33 91.07% -> 80.30%`, `sub-03 188.27% -> 87.92%`, `sub-08 292.44% -> 85.43%`），且 `B2` 在未见 ECoG `GP33` 上将零样本 `blind_cv_boundary_mae_ms` 压低 **`-42.49 ms` (`101.5 -> 59.0 ms, p=0.0001`)**；同时坍缩诊断诚实披露异构原生坐标与跨语种脑库上的 `0-shot` 处于多数类音素先验坍缩（`top1 = 79–100%`），`B2 vs B1` 在荷兰语 sEEG（`N=14`）无显著优势（`p > 0.20`），`Angrick` 三任务共训对 `NGSLS` 无显著 `PER` 收益（`p=0.568`）；
  * **Stage M2B 真 `500 Hz` 单极重提 `4 / 8 / 12 mm` 2D 物理双极标度律（A100-80GB · 5 Seeds × 3 模型）**：在 `Angrick 50words`（`128 -> 32 -> 18` 导）上，UBM 全三档以 `p=0.0001` 显著击败 `From-Scratch Transformer`（`+9.34 / +7.78 / +27.84 pp`），并在标准临床宏电极 **`12 mm (18-ch)`** 上正式与 `GRU-CTC` 发生交叉反超（**`UBM 88.57% / cal 85.65%` vs `GRU-CTC 89.41% / cal 88.08%`**，`3/5` seeds 胜出）；在 `Bouchard EC2` 上诚实揭示 6 层 Transformer 于 `seed=42` 的 CTC 插入失稳（余 4 seeds `56.1%–71.6%`，而 `GRU-CTC` 全程低方差 `51.90% -> 67.01% -> 72.59%`）；
  * **Stage M3 `FP32 → INT8 Q8` 单核 CPU 零泄露验证与三模态 WASM 演示**：全部 `4/4` `v5.1.1` 胜出模型已完成本地 `3.61×` 动态量化（`52.6 MB -> 14.54–14.59 MB`）、**`0.000000` 严格零未来冲击泄露**与 **Apple Silicon 单核 CPU `0.65–0.70 ms P50`（`P95 0.73–0.81 ms`）** 实时微基准验证（Colab x86 单核基线 `2.70–3.34 ms P50`）；前端 [`hf_space_wasm_demo/`](./hf_space_wasm_demo/README.md) 已同步升级支持 `v5.1.1` 5-seed CI / `p` 值 / 坍缩诊断 / 原生坐标系与原生 CPU vs WASM 分口径延迟渲染。
* **Colab CUDA GPU 跨硬件复现一致性核验**：同套 `v2 / v3` 流水线在 Colab CUDA GPU 重跑实现 `Phase 1 MCD_oracle = 2.94 dB`、`v3 Route 1` 728 句流式 `Text WER = 24.09%`、48 句端到端真人女声 `WER = 44.25%` 与 `Phase 3` 未见 `sub-03` 零样本 `VAD AUROC = 0.7697`。

---

## 五、常见问题与避坑速查（FAQ & Troubleshooting）

1. **`import pylsl` 报错 `RuntimeError: LSL binary library file was not found`**：
   请先安装系统级 `liblsl`（macOS 执行 `brew install labstreaminglayer/tap/lsl`；Linux 推荐 `conda install -c conda-forge liblsl`）。若自定义了安装位置，设置环境变量 `export PYLSL_LIB=/opt/homebrew/lib/liblsl.dylib` 即可。
2. **想要强制重新训练已有缓存的模型或重建特征库**：
   默认情况下，所有脚本检测到已生成的 `models/checkpoints/.../*.pt` 或 `data/processed/...` 缓存会直接加载以节省时间。如需从头重训或重建数据缓存，传入 `--force-retrain` 或 `--force-rebuild-data` / `--force-rebuild-cache` 即可。
3. **内存占用与防 OOM 机制**：
   本项目全部大规模预处理缓存（`25h LibriTTS-R` 与 `45-Session B2T25`）均采用零 Pickle 的 `numpy.memmap` 分片存储，16 GB 统一内存的 MacBook 亦可平稳运行全套训练与评测。
4. **提交 PR 前的独立仓库合规自检**：
   在本项目根目录执行 `python3 scripts/verify_project.py`，一键校验零本地隐私路径泄露、零断链且无越界父目录引用。
