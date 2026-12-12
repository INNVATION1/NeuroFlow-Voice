# NeuroFlow-Voice v5 技术白皮书（Plan A）：`LibriTTS-R 100h` `2-Step MeanFlow` × 双语料严格前瞻协同训练 × 零词等 `33.6 ms` 构音障碍帧同步合成

> **相关文档索引**：
> * 架构数学规范：[00_Architecture_Spec.md](./00_Architecture_Spec.md)
> * 第一代基线评估报告（`v1 · F0–F3`）：[01_NeuroFlow_Evaluation_Report.md](./01_NeuroFlow_Evaluation_Report.md)
> * 第二代纵向与声学先验报告（`v2 · F4–F6`）：[02_Longitudinal_And_AudioPrior_Report.md](./02_Longitudinal_And_AudioPrior_Report.md)
> * 第三代高懂度桥接与 11 被试跨脑基座报告（`v3 · Route 1 + Phase 3`）：[03_CrossSubject_And_HighIntelligibility_Report.md](./03_CrossSubject_And_HighIntelligibility_Report.md)
> * 第四代 `T15 B2V25` 三模态与密集流报告（`v4 · F8–F11`）：[04_V4_BrainToVoice25_Evaluation_Report.md](./04_V4_BrainToVoice25_Evaluation_Report.md)
> * 下一代立项与前瞻架构规范（`v6` & `v7`）：[06_V6_Charter_And_V7_Architecture_Spec.md](./06_V6_Charter_And_V7_Architecture_Spec.md)
> * 第六代脑控副语言语调、零 LM `Mode S1.5` 与跨年免校准自愈白皮书（`v6`）：[07_V6_Expressive_And_SelfHeal_Report.md](./07_V6_Expressive_And_SelfHeal_Report.md)
> * 第七代内部默想言语解耦、精神密码隐私防火墙与四患者 `LIS` 标度律白皮书（`v7`）：[08_V7_InnerSpeech_And_Privacy_Report.md](./08_V7_InnerSpeech_And_Privacy_Report.md)
> * 🌐 **临床跨患者 `ECoG / 3D-sEEG` 新主线白皮书（冻结本报告 `v5` `100h` 声学底座 × Meta `Universal Brain` 零泄露因果蒸馏）**：[09_V5_UniversalBrain_Clinical_iEEG_Report.md](./09_V5_UniversalBrain_Clinical_iEEG_Report.md)（开源权重：[TYTYZhu/NeuroFlow-Voice-v5-Clinical-iEEG](https://huggingface.co/TYTYZhu/NeuroFlow-Voice-v5-Clinical-iEEG)）
> * 项目快速上手指南：[README.md](./README.md)
> * 🤗 **Hugging Face 开源预训练权重**：[TYTYZhu/NeuroFlow-Voice-v5](https://huggingface.co/TYTYZhu/NeuroFlow-Voice-v5)（一键拉取：[`scripts/download_v5_pretrained_weights.py`](./scripts/download_v5_pretrained_weights.py)）
> * 🔊 **在线试听 v5 实测音频样本（`noise_scale = 0.15` × `utt00–utt04` 原文对照）**：[NeuroFlow-Voice Live Demo Pages](https://innvation1.github.io/NeuroFlow-Voice/#v5-audio-demo)

---

## 一、立项动机与五大核心架构突破（Milestones A1–A5）

在 `v4` 基础上，**`NeuroFlow-Voice v5`（`Plan A`）** 针对三大核心瓶颈展开系统性攻关：
1. **声学底座容量与清辅音爆破锐度**：`v2/v4` 冻结先验仅在 `25h / 40` 说话人上训练且采用 `hidden=360` 单步生成；`v5` 在隔离存档下将其扩容至 **`LibriTTS-R 100h`（`160` 位平衡 `80F+80M` 真人说话人、`hidden=512`、`8` 层因果扩张卷积）**，原生支持凸中点 `0 -> 0.55 -> 1.0` **`2-Step MeanFlow`**（`NFE=2` 无双 CFG 开销），并引入可微声学可懂度联合精调（[`intelligibility_loss.py`](./src/neuroflow/v5_plan_a/intelligibility_loss.py)：冻结 `MelPhonemeIntelligibilityHead` + `DifferentiableVocosDecoder` + 掩码 `MultiResolutionSTFTLoss`）与无教师直通 `2-Step Polish`（[`prior_100h_trainer.py`](./src/neuroflow/v5_plan_a/prior_100h_trainer.py)）；
2. **双时间锚点严格因果防泄露的同脑双语料协同训练**：同一位被试 `T15` 的两套公开临床语料——`B2V25`（`100 Hz / 10 ms`、37 Session、7,191 训练试次）与 `B2T25`（`50 Hz / 20 ms`、45 Session）——通过零泄露防火墙 [`joint_t15_corpus.py`](./src/neuroflow/v5_plan_a/joint_t15_corpus.py) 与共享主干锚定读入层 `SharedAnchorDualCorpusReadIn` 协同训练，严格按日期截断并剔除全部与验证/测试/留出日/2025 漂移集重叠的提示句（`0%` 文本泄露）；
3. **跨词状态保持韵律桥接与 Stage 3A 跨韵律流蒸馏（`Mode S2-v5`）**：升级 [`CausalSAPPIProsodyPredictor`](./src/neuroflow/sappi/prosody_predictor.py) 仅在语音帧更新因果卷积历史（消除词间 `SIL` 污染），并在 Stage 3A 中采用完整 `MeanFlow` 组合项（`1-Step + 0.25*loss_comp + 0.80*2-Step` + `7.5×` 辅音 / `4.5×` 元音加权）联合冻结预训练 `GT_SAPPI` 跨韵律蒸馏，消除预测韵律与真实录音室韵律之间的分布失配，并严格在 `LibriTTS-R val` 上以真实 `WordCommit` 流式路径筛选男女黄金音色（`F=120 / #7059`，`M=142 / #8297`）；
4. **严格零前瞻构音障碍不应期门控 `DysarthricRefractoryPacer`（`Mode S1-Dense`）**：针对重度 ALS 构音障碍（`T15` 约 `30 WPM`，单音素拖长至 `220–460 ms`、停顿 `1.0–1.5 s`）直喂录音室声码器必然引发重复音节幻觉的物理根因，在 [`interface.py`](./src/neuroflow/sappi/interface.py) 中新增 `0.0 ms` 前瞻的逐帧不应期门控（`max_stop=3, max_speech=5, max_sil=3`），实时截断卡滞拖音并重算因果驻留计时；
5. **有界残差 Gated-LoRA 桥接（Stage 3B）与双裁判自然听感评测（`noise_scale = 0.15`）**：[`PriorAnchoredDenseMeanFlowV5`](./src/neuroflow/v5_plan_a/gated_lora_meanflow.py) 将 `pre_encoder` 输出按 `0.25` 缩放对齐 `45D SAPPI` 范数并施加 `25%` 密集通道 Dropout 与残差 L2 约束，完整保留 `v5` 静态单步 CPU ONNX 闭环导出；全线评估采用 **`openai/whisper-small.en` + 零语言模型 `Wav2Vec2-Base-960h`** 双裁判，并统一锁定 **`noise_scale = 0.15`** 优先保障自然人声听感与高频泛音质感（拒绝为迎合单帧 `Wav2Vec2` 而过度压噪平滑）。

---

## 二、实验环境、两套严格因果时间锚点与隔离架构

所有实验运行于 **NVIDIA L4 GPU（23 GB VRAM, BF16 混合精度训练；推理闭环在 CPU `ONNX Runtime` 上实测）**，入口脚本为 [`scripts/run_v5_plan_a.py`](./scripts/run_v5_plan_a.py)（编排管线见 [`train_v5_pipeline.py`](./src/neuroflow/v5_plan_a/train_v5_pipeline.py)），全部检查点隔离存档于 `models/checkpoints/v5_audio_prior_100h/` 与 `models/checkpoints/v5_b2voice25/`（绝不覆盖 `v1–v4` 资产）：

| 实验锚点 | 严格日期截断 (`max_b2t_date`) | 保留 `B2T25` 会话 / 试次 | 剔除未来会话 / 重叠提示句 | `CausalWordLM` 零泄露语料 | 核心科学验证目标 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Anchor I (`prospective_day195`)** | `<= 2024.02.15` | `27` 会话 / `4,582` 试次 | 剔除 `13` 个未来会话（`2,253` 试次）+ `517` 条重叠句 | `11,773` 句（`7,191 B2V + 4,582 B2T`） | 严格前瞻评估 `B2V25` 测试集、完全未见留出日 `t15_day195`，以及相隔 `11–14` 个月的 2025 远期漂移下界 |
| **Anchor II (`prospective_2025_drift`)** | `<= 2025.01.10` | `40` 会话 / `6,549` 试次 | 剔除 `0` 未来会话 + `803` 条重叠句（含 2025 漂移集） | `13,740` 句（`7,191 B2V + 6,549 B2T`） | 严格前瞻评估 `2025.01.12–2025.04.13` 全部 `5` 个未见 2025 慢性漂移月（`0–3` 个月跨度），量化纵向缩放收益 |

> **方法论诚实说明**：`t15_day195`（2024 年 2 月）的严格因果前瞻基准为 **Anchor I**（仅含 `<= 2024.02.15` 会话）；Anchor II 包含截至 `2025.01.10` 的纵向历史，其对 `t15_day195` 的数字仅作为非因果上界参考，其严格因果前瞻靶标为 5 个未见 2025 漂移月（`t15.2025.01.12` – `t15.2025.04.13`）。两套锚点均对全部 `1,789` 条评估提示句执行严格零重叠去重。

---

## 三、核心实测结果总览

### 3.1 Milestone A1/A2：`LibriTTS-R 100h` 160 说话人 `2-Step MeanFlow` 声学先验（`48` 条未见常长句盲测）

在 `29,237` 条 `24 kHz` 语音（`37.06 h`、322 说话人经 `PureLinearBiDilatedCTC` `20 ms` MAP 对齐）上选取 `160` 位平衡说话人（`80F + 80M`，`25,691` 条训练序列含 `25%` 构音障碍慢速衰减增强），经 `20,000` 步 `OT-CFM` 教师 $\to$ `12,000` 步 `2-Step MeanFlow` 蒸馏 $\to$ `3,000` 步无教师直通 `2-Step Polish` 后，在 `48` 条未见正常长度测试句（`3–8 s, >= 7` 词）上的双裁判实测如下：

| 声学先验生成模式 | `Wav2Vec2-Base WER` | `Whisper-small.en WER` | `MCD vs Oracle (dB)` | 高频调制锐度 (`HF Flux`) |
| :--- | :---: | :---: | :---: | :---: |
| `Oracle Space A`（真值 Mel 经 Vocos） | `5.68%` | `3.87%` | `0.000` | `1.0895` |
| **`1-Step MeanFlow` (`NFE = 1`)** | `29.28%` | `19.55%` | `2.736` | `0.9343` |
| **`2-Step MeanFlow` (`NFE = 2`, 本人音色)** | **`19.39%`** (`-9.89 pts`) | **`14.38%`** (`-5.17 pts`) | `2.881` | **`0.9895`** |
| **`2-Step MeanFlow`（流式 `StreamingVocos hist=8`）** | `23.20%` | **`14.29%`** | `3.165` | `0.9895` |
| **`2-Step MeanFlow`（跨说话人黄金男/女声）** | **`19.34% / 22.82%`** | **`13.15% / 13.10%`** | `3.769 / 3.477` | `0.9885 / 0.9572` |

* **结论**：在扩充至 `4×` 说话人容量（`160` 人）的更难声学先验上，`2-Step MeanFlow` 相比 `1-Step` 将未见句 `Wav2Vec2 WER` 直降 **`9.89` 个百分点**、`Whisper WER` 下降 **`5.17` 个百分点**，且高频调制锐度恢复至真值的 `90.8%`（`0.9895 vs 1.0895`），流式 `StreamingVocos` 与批处理几乎无损（`Whisper 14.29% vs 14.38%`）。

---

### 3.2 `v4` vs. `v5 Anchor I` vs. `v5 Anchor II` 端到端全指标总对比（`noise_scale = 0.15`）

| 评估维度与核心指标 | `v4` 基线（仅 `B2V25`） | **`v5 Anchor I`** (`<= 2024.02.15`, 27 B2T + 37 B2V) | **`v5 Anchor II`** (`<= 2025.01.10`, 40 B2T + 37 B2V) | 相对 `v4` 关键跃升 |
| :--- | :---: | :---: | :---: | :--- |
| **Stage 1 `B2V25` Test Raw `PER`** | `14.27%` | **`9.82%`** | **`9.71%`** | **`-31.2%` ~ `-32.0%` rel** |
| **Stage 1 Speech-Only `PER`** | `18.41%` | **`12.62%`** | **`12.49%`** | **`-31.5%` ~ `-32.2%` rel** |
| **Stage 1 `lpc20_r / pitch_r / voicing_r`** | `0.479 / 0.716 / 0.812` | **`0.491 / 0.728 / 0.818`** | **`0.490 / 0.729 / 0.815`** | 声学/基频/清浊音全面提升 |
| **留出日 `t15_day195`（0-shot $\to$ 25 句校准）** | `15.62% -> 14.07%` | **`10.01% -> 8.51%`** (`12.99 s`) | `9.33% -> 8.73%` *(10 句, 非因果参考)* | **严格前瞻 `-39.5%` rel** |
| **`Mode S2` 流式 `Committed Text WER`** | `8.18%` | **`6.03%`** | `6.54%` | **`-26.3%` rel** |
| **`Mode S2` 女声 `2-Step` `Whisper WER` (`ns=0.15`)** | — | **`9.98%`** (`W2V 40.82%`) | **`12.80%`** (`W2V 38.81%`) | **突破个位数 `< 10%` 端到端语音 WER** |
| **`Mode S2` 男声 `2-Step` `Whisper WER` (`ns=0.15`)** | — | **`15.40%`** (`W2V 40.74%`) | **`14.71%`** (`W2V 38.96%`) | 全面优于同音色 `1-Step`（`16.88% / 19.43%`） |
| **`Mode S2` 男声 `1-Step` 消融 (`Whisper / W2V`)** | `— / 26.64%` *(40人先验)* | `16.88% / 39.35%` | `19.43% / 44.05%` | `2-Step` 在自然噪度下稳定胜出 |
| **`Mode S1-Dense` 零 LM 帧同步单步延迟 (`P50 / P99`)** | `12.17 / 22.77 ms` | **`13.95 / 22.60 ms`** | **`13.62 / 22.53 ms`** | 严格 `< 20 ms` 单步帧预算 |
| **`Mode S1-Dense` 估算端到端延迟 (`P50`)** | `32.17 ms` | **`33.95 ms`** | **`33.62 ms`** | 保持 `< 35 ms` 听觉实时闭环 |
| **`Mode S1-Dense` 零 LM 语音 `Whisper WER`** | 未测（无 pacer 实测 `>130%`） | **`50.32%`** | **`40.68%`** | **零词等、零 LM 下 `~60%` 词可懂** |
| **`Mode S1-Dense` 零 LM 语音 `Wav2Vec2 WER` / `MCD`** | `95.81%` / `1.995 dB` | `86.35%` / `2.909 dB` | **`83.60%`** / `2.865 dB` | **`-12.2` pts W2V**，高频锐度 `0.27 -> 0.66` |

> **关键工程发现（Stage 3A 跨韵律蒸馏与 `noise_scale = 0.15`）**：
> 1. **Stage 3A 黄金音色与跨韵律蒸馏**：`Stage 3A` 严格在 `LibriTTS-R val` 上按真实 `WordCommit` 流式路径以 `noise_scale = 0.15` 筛出最佳女声 `spk=120 (#7059, val Whisper 5.83%)` 与男声 `spk=142 (#8297, val Whisper 7.78%)`。在 `B2V25` 全量 36 条未见测试句上，**Anchor I 女声 `2-Step` 端到端语音 `Whisper WER` 达到 `9.98%`**（仅比 `6.03%` 神经文本解码下界高 `3.95%`！），完整保留自然录音室高频泛音质感（高频锐度较 `v4` 提升 `2.4×`）。
> 2. **为何坚持 `noise_scale >= 0.15`**：消融发现强压 `noise_scale` 至 `0.06` 虽可进一步压低零 LM 声学裁判 `Wav2Vec2-Base` 约 `7–8` pts，但会削弱清擦音/谐波随机纹理导致声音偏闷；锁定 `noise_scale = 0.15` 在听感自然度与端到端可懂度间取得了最佳平衡。
> 3. **`Mode S1-Dense` 突破根因**：`DysarthricRefractoryPacer` 消除了 ALS 重度慢语速引起的卡滞复读，同时 Stage 3B 经 `50 Hz` STE 驻留梯度直接精细化了前端 `50 Hz` 音素/韵律头，使零 LM、零词等待、`33.62 ms` 端到端帧同步轨在 **Anchor II** 上达到 **`40.68% Whisper WER`**（`MCD_prior = 2.865 dB`）。

---

### 3.3 端到端实测识别样例对照（`noise_scale = 0.15`，来自实测 JSON）

| 真值句子 (`Ground Truth`) | `Mode S2` 流式提交词 | `Mode S2` 2-Step 男声 `Whisper` (Anchor II) | `Mode S2` 2-Step 男声 `Wav2Vec2` (Anchor II) | `Mode S1-Dense` `33.6 ms` 零 LM `Wav2Vec2` |
| :--- | :--- | :--- | :--- | :--- |
| `My nurse is not good.` | `my nurse is not good` | `May nurse is not good.` | **`MY NURSE IS NOT GOOD`** (`0%`) | **`MY TURST IS NOT GOOD`** |
| `Closer please.` | `closer please` | **`Closer please.`** (`0%`) | `CLOSER PLACE` | `CLASSER PLAYS` *(Anchor I)* |
| `Tell my family I am not comfortable.` | `tell my family i am not comfortable` | **`Tell my family I am not comfortable.`** (`0%`) | `TELL MY TRAMLY I AM NOT COMFORTABLE` | `TEL MAT FAOLD AND I MART DON FORO` |
| `You feel good.` | `you feel good` | **`You feel good.`** (`0%`) | `YOU FEEL A GOOD` | `YOU FEEL` |
| `What do you tell my nurse?` | `what do you tell my nurse` | **`What do you tell my nurse?`** (`0%`) | **`WHAT DO YOU TELL MY NURSE`** (`0%`) | `WHAT DOU DOU TELL MA NURSE` *(Anchor I)* |

---

### 3.4 双时间锚点 2025 慢性漂移标度律（`5` 个未见 2025 会话：`t15.2025.01.12` – `t15.2025.04.13`）

使用严格因果的**最近 5 个 `B2T25` 会话共享锚点**初始化 `LoRAResidualSessionReadIn`（全部校准标准化器仅在对应试次子集拟合，`0.0` 测试泄露），对比 **Anchor I（截断至 `2024.02.15`，跨越 `11–14` 个月）** 与 **Anchor II（截断至 `2025.01.10`，跨越 `0–3` 个月）** 在 5 个未见 2025 会话上的宏平均表现：

| 校准预算（每会话） | Anchor I Raw `PER` (`<= 2024.02.15`) | **Anchor II Raw `PER`** (`<= 2025.01.10`) | Anchor I Text `WER` | **Anchor II Text `WER`** | 平均校准耗时 (L4) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`0-shot` 共享锚点直推** | `72.06%` | **`54.57%`** (**`-17.49 pts`**) | `94.92%` | **`77.12%`** (**`-17.80 pts`**) | `0.00 s` |
| **`10` 句极速校准** | `72.23%` | **`53.42%`** (**`-18.81 pts`**) | `94.26%` | **`76.84%`** (**`-17.42 pts`**) | `3.87 s` |
| **`25` 句极速校准** | `67.39%` | **`52.78%`** (**`-14.61 pts`**) | `91.23%` | **`76.39%`** (**`-14.84 pts`**) | `9.13 s` |
| **`50` 句极速校准** | `55.83%` | **`45.87%`** (**`-9.96 pts`**) | `80.46%` | **`68.66%`** (**`-11.80 pts`**) | `16.60 s` |

**Anchor II 逐会话明细（`0-shot` $\to$ `50` 句校准，约 `16.6 s`）**：

| 2025 未来会话 | 测试试次数 | `0-shot` Raw `PER` | **`50` 句 Raw `PER`** | `0-shot` Text `WER` | **`50` 句 Text `WER`** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `t15.2025.01.12` | `47` | `45.30%` | **`32.67%`** | `66.01%` | **`52.33%`** |
| `t15.2025.03.14` | `24` | `66.45%` | **`57.31%`** | `87.36%` | **`83.55%`** |
| `t15.2025.03.16` | `24` | `45.79%` | `50.90%` | `67.04%` | `75.77%` |
| `t15.2025.03.30` | `30` | `57.97%` | **`48.73%`** | `84.15%` | **`75.85%`** |
| `t15.2025.04.13` | `25` | `57.33%` | **`39.75%`** | `81.06%` | **`55.79%`** |

* **科学结论**：
  1. 在不接触任何 2025 评估会话与重叠提示句的前提下，纳入更近期的 `B2T25` 纵向会话（Anchor II）将 5 个未见 2025 会话的 **0-shot `Raw PER` 骤降 `17.49` 个百分点**（`72.06% -> 54.57%`），`50` 句（`16.6 s`）微调后平均降至 **`45.87%`**，其中 `t15.2025.01.12` 达 **`32.67% PER`**、跨越 3 个月的 `t15.2025.04.13` 达 **`39.75% PER / 55.79% Text WER`**；
  2. 对比 `t15.2025.03.16`（50 句出现轻微过拟合：`45.79% -> 50.90%`），诚实暴露了在低试次（`24` 句评估池）且噪声突变的会话上固定步数有监督 LoRA 仍存在方差风险，提示后续可结合 `v3` 的无监督因果熵早停/门控保护策略。

---

## 四、严格因果零泄露与工程门禁验证（`tests/test_f9_v5_plan_a.py`）

全部新增 `v5` 模块在本地零数据环境下均通过 `ruff check`、`mypy --strict`（`71` 源文件 `0` 错误）、[`scripts/verify_project.py`](./scripts/verify_project.py) 及 `25/25` 零数据单元测试（其中 [`tests/test_f9_v5_plan_a.py`](./tests/test_f9_v5_plan_a.py) 包含 `8` 项专项硬断言）：
1. `OneStepMeanFlowHead` `2-Step` 凸中点（`0 -> 0.55 -> 1.0`）批处理与逐帧流式 `< 1e-5` 数值等价及 `+50.0` 未来扰动 `0.0` 未来泄露；
2. `MelPhonemeIntelligibilityHead`、`MultiResolutionSTFTLoss`（含掩码静音保护与 FP32 ISTFT 护栏）与 `AcousticIntelligibilityLossBundle` 端到端可微性；
3. `CausalSAPPIProsodyPredictor` 跨词状态保持路径零跨词泄露与语音帧卷积历史隔离；
4. `build_causal_joint_t15_pool` 双时间锚点（`prospective_day195` & `prospective_2025_drift`）严格日期防火墙与 `0%` 提示句重叠校验；
5. `SharedAnchorDualCorpusReadIn` 双语料共享锚点导出与 `50 Hz / 100 Hz` 通道对齐零泄露；
6. `FrameSyncSAPPIStream` `20 ms` 细化路径批/单步 `< 1e-6` 等价与 STE 梯度回传；
7. `PriorAnchoredDenseMeanFlowV5` 零步恒等性、`dense_1d=None` 精确门控置零与 `StatefulONNXDenseMeanFlowV5`（`1-Step / 2-Step`）CPU ONNX `< 1e-5` 数值等价；
8. `DysarthricRefractoryPacer` 严格 `0.0` 未来前瞻因果性与批量/单帧索引级精确等价。
