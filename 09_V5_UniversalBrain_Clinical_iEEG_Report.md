# NeuroFlow-Voice 临床跨患者新主线技术白皮书（`v5 × Universal Brain Clinical iEEG`）：11.3 万小时多模态脑电基础模型微调 × 零前瞻因果知识蒸馏 × 冻结 `100h 2-Step MeanFlow` 实时语音合成

> **相关文档索引**：
> * 架构数学规范：[00_Architecture_Spec.md](./00_Architecture_Spec.md)
> * 第三代高懂度桥接与 11 被试 3D 空间核跨脑基座报告（`v3`）：[03_CrossSubject_And_HighIntelligibility_Report.md](./03_CrossSubject_And_HighIntelligibility_Report.md)
> * 第五代核心声学底座与双锚点主干报告（`v5 · Plan A`）：[05_V5_PlanA_DualCorpus_2StepMeanFlow_Report.md](./05_V5_PlanA_DualCorpus_2StepMeanFlow_Report.md)
> * 单微电极边际边界探索归档（`v6 / v7`）：[07_V6_Expressive_And_SelfHeal_Report.md](./07_V6_Expressive_And_SelfHeal_Report.md) · [08_V7_InnerSpeech_And_Privacy_Report.md](./08_V7_InnerSpeech_And_Privacy_Report.md)
> * 项目快速上手指南：[README.md](./README.md)
> * 🤗 **临床 `iEEG` 因果蒸馏学生开源权重（`.pt` + 单核 CPU `.onnx`）**：[TYTYZhu/NeuroFlow-Voice-v5-Clinical-iEEG](https://huggingface.co/TYTYZhu/NeuroFlow-Voice-v5-Clinical-iEEG)（一键拉取：[`scripts/download_v5_ubm_ieeg_weights.py`](./scripts/download_v5_ubm_ieeg_weights.py)）
> * 🤗 **冻结声学先验开源权重**：[TYTYZhu/NeuroFlow-Voice-v5](https://huggingface.co/TYTYZhu/NeuroFlow-Voice-v5)（`LibriTTS-R 100h`，160 位真人说话人 `2-Step MeanFlow`）
> * 🔊 **在线试听临床 ALS `128-ch` ECoG 因果蒸馏 AB 对照音频**：[NeuroFlow-Voice Live Demo Pages (`#v5-ubm-ieeg-demo`)](https://innvation1.github.io/NeuroFlow-Voice/#v5-ubm-ieeg-demo)

---

## 一、战略复盘与立项动机：走出单一微电极孤岛，迈向临床主流 `ECoG / 3D-sEEG`

### 1.1 为何以 `v5` 为正统底座开辟 `Clinical iEEG` 新主线？（兼对 `v6 / v7` 的工程反思）

回顾 `NeuroFlow-Voice` 的代际演进：
1. **`v5` 已完成“被试无关声学下半身”的彻底收敛**：`45D SAPPI -> LibriTTS-R 100h (160 说话人 2-Step MeanFlow)` 声学先验完全独立于脑电电极与患者个体，在 `T15` 皮层内 Utah 微电极上已达成 `6.03% Text WER`、`9.98% Whisper WER` 以及 `33.62 ms` 零语言模型帧同步 `Mode S1-Dense`（`40.68% Whisper WER`）。
2. **`v6 / v7` 在单患者微电极小样本上的边际收益递减教训**：在仅围绕 `T15` 单一微电极受试者的 24–48 句边缘子任务上继续叠加局部模块时，`v6` 主动副语言残差使主干 `Mode S2 Whisper WER` 由 `9.98%` 退化至 `17.04%`，`Mode S1.5`（`41.4 ms / 46.54%`）未能超越 `v5 Mode S1-Dense`，零提示 Sinkhorn 自愈在 5 个漂移会话上的宏平均 `PER` 仅微动 `-0.53 pp`；`v7` 虽揭示了 `i6v / 55b` 与 `M1` 的默想解剖分离及 `0.0-bit` 精神密码门锁安全性，但 `125k` 开放词表纯默想直驱合成（`88.99% WER`）受限于生理信噪比尚无法实用。
3. **临床落地真正的最大公约数是 `ECoG` 与 `3D-sEEG`**：全球植入慢性高通道 Utah 微电极阵列的失语受试者仅个位数，而临床神经外科每年实施成千上万例硬膜下皮层脑电（**`ECoG`**，包括面向 ALS 慢性植入的 `128-ch` CortiCom 网格与高密度 `256-ch` vSMC 网格）及立体定向深部脑电（**`3D-sEEG`**）。相比锋电位微电极，`ECoG / sEEG` 反映数万神经元局部场电位空间积分，单患者单次采集时长通常仅数十分钟，**极易在从零训练深度解码器时陷入严重过拟合**。

### 1.2 核心技术破局：Meta `Universal Brain`（11.3 万小时脑基座）× 零前瞻因果蒸馏 × 冻结 `v5` 声学下半身

Meta FAIR 开源的 **`Universal Brain Model`**（`universal-brain v0.1.1`，在 **>2.1 万名受试者、11.3 万小时** `EEG + MEG + iEEG` 多模态人类神经记录与标准三维 `MNI` 立体定向坐标上自监督预训练）天然具备跨模态、任意电极拓扑的空间先验，但其**直接用于实时闭环语音假体存在三大硬障碍**：
1. **非因果长窗与粗时间粒度（`500 ms / 2.0 Hz`）**：`Universal Brain` `iEEG` 编码器以 `500 Hz` 采样、`250` 采样点（`0.5 s`）为最小分块并在窗内执行双向时空注意力，前瞻延迟 $\ge 500\text{ ms}$，违反 `NeuroFlow-Voice` `< 35\text{–}50\text{ ms}` 实时听觉反馈与 **`0.0 ms` 零未来泄露**铁律；
2. **输出空间断层**：`Universal Brain` 仅输出 `2.0 Hz` 通用电极块潜向量，缺乏 `50 Hz` `45D SAPPI` 音素驻留动力学与韵律包络；
3. **开源协议与依赖隔离（`CC BY-NC 4.0` vs. `MIT`）**：`Universal Brain` 预训练权重采用 `CC BY-NC 4.0` 非商业协议且强依赖 `torchtitan / neuraltrain`。

为此，本主线设计了 **“双环境严格隔离（`.venv_ubm` 离线教师 $\to$ `.venv` 纯 `MIT` 因果学生）+ 100% 冻结复用 `v5` `100h 2-Step MeanFlow`”** 的三层解耦架构（核心代码位于 [`src/neuroflow/ubm_ieeg/`](./src/neuroflow/ubm_ieeg/)）：

```text
[临床原始 iEEG: 128-ch ALS ECoG / 10人 3D-sEEG / 256-ch vSMC ECoG + 3D MNI 坐标]
       │
       ├──► Stage A (离线非因果上界教师 · 独立 `.venv_ubm` · CC BY-NC 4.0 严格隔离)
       │      500 Hz 因果带通/陷波 + 仅 train 拟合鲁棒缩放 (±10 截断) + 归一化 MNI [-1,1]^3
       │      ──► Universal Brain (tiny 192D / small 384D / base 768D · Frozen & Top-50% Rank-16 LoRA LP-FT)
       │      ──► UBMSpatialTemporalBridge (通道注意力池化 + 12.5 Hz CTC + 50 Hz 384D/41D 转置卷积上采样)
       │      ──► 严格在 val 选出全局最优教师，仅在 train 试次导出无泄露软靶标 (384D latent + 41D logits)
       │
       └──► Stage B (在线严格零前瞻因果学生 · 纯 MIT PyTorch / 单核 CPU ONNX · 0.0 ms Lookahead)
              因果 High-Gamma (70–150 Hz 双子带) + 因果 LMP @ 50 Hz + 满秩 3D 傅里叶核 PerceiverCoordReadIn
              ──► 6 层 d=384 RoPE 滑窗 KV-Cache CausalMultimodalFrontend (6.54–7.21 ms 单核 CPU ONNX)
              ──► 双重因果蒸馏：L_CTC + 0.65*L_CE + 0.35*L_pro + λ_KD*T²*KL(z_T/T || z_S/T) + λ_cos*(1 - cos)
              ──► 标准 45D SAPPI 瓶颈 (41 音素单纯形 + 因果驻留计时 τ_dwell + Δlog f0 / Energy / VAD)
              ──► 100% 永久冻结 NeuroFlow-Voice v5 (LibriTTS-R 100h · 160 人 2-Step MeanFlow + StreamingVocos)
```

---

## 二、核心算法模块、防泄露铁律与验证集驱动调优（Validation-Guided Iteration）

### 2.1 代码架构与职责映射

| 模块文件 | 核心工程职责与不变量保证 |
| :--- | :--- |
| [`ubm_bridge_models.py`](./src/neuroflow/ubm_ieeg/ubm_bridge_models.py) | 定义 `ZeroInitLoRALinear`（$B=0$ 零初始化确保 `Step 0` 与冻结线性探测位级等价，默认仅注入顶层 `50%` 注意力块 `wq, wk, wv, wo`）与 `UBMSpatialTemporalBridge`（将 `(B, C*P, D_ubm)` 掩码通道池化后分别上采样至 `12.5 Hz` `CTC` 流与 `50 Hz` `45D SAPPI` 流）。 |
| [`causal_distill_student.py`](./src/neuroflow/ubm_ieeg/causal_distill_student.py) | 封装 `CausalDistilledIEEGStudent`（满秩三维连续空间核 [`PerceiverCoordReadIn`](./src/neuroflow/frontend/readin_adapters.py) + 6 层因果 [`CausalMultimodalFrontend`](./src/neuroflow/frontend/multimodal_tfm.py)）、时序对齐双重蒸馏损失（含温度缩放 `KL` 与 `384D` 余弦特征蒸馏）、`< 0.25%` 参数跨月/跨脑极速空间校准、未来扰动零泄露断言（`+50.0` 冲击下 `max_future_leak_abs == 0.0`）与静态窗口单核 CPU ONNX 导出。 |
| [`datasets_ieeg.py`](./src/neuroflow/ubm_ieeg/datasets_ieeg.py) | 三大临床公开颅内语料免登录流式下载、32 通道分块有理数比状态保持 `sosfilt` 因果重采样（将 `256-ch @ 3051.76 Hz` 峰值内存由 `> 54 GB` 压降至 `< 400 MB` 且零采样钟漂）、顺时序切分与 `100%` 仅 `train` 统计量拟合。 |
| [`scripts/ubm_teacher_worker.py`](./scripts/ubm_teacher_worker.py) | 隔离运行于 `.venv_ubm` 的教师微调进程：支持 `FP16` CPU 令牌缓存、逐批流式导出 `train_teacher_targets.npz`（杜绝多千试次 `256-ch` 数据集内存膨胀，绝不触碰 `val / test` 软靶标）与自动 `sm_70` / `sm_80+` 精度适配。 |
| [`pipeline_runner.py`](./src/neuroflow/ubm_ieeg/pipeline_runner.py) & [`scripts/run_v5_ubm_ieeg.py`](./scripts/run_v5_ubm_ieeg.py) | 一期（`Angrick 2025` + `Dutch-iBIDS` 10 人）$\to$ 纯 `val` 验证集蒸馏超参与 CTC 插入奖励网格寻优 $\to$ 二期（`Bouchard 2013` `256-ch`）端到端评测并直连冻结 `v5` `2-Step MeanFlow` 发声（云端编排见母仓 [`gce_run_v5_ubm_ieeg.py`](https://github.com/INNVATION1/BCI-Research/blob/main/scripts/gce_run_v5_ubm_ieeg.py)）。 |

### 2.2 一期验证集诊断与调优消融（`0.0` `test` 窥探）

在一期首轮基准运行后，我们**仅检查 `val` 集诊断指标**定位了三项制约 `iEEG` 小样本微调与词束解码的瓶颈，并实施了针对性算法迭代：
1. **带 `Step-0` 锚定的最佳验证集 `LP-FT` 检查点（消除单次曝光开放词表 LoRA 过拟合）**：由于 `ZeroInitLoRALinear` 在 `Step 0` 严格等价于最佳冻结线性探测桥（`Frozen LP`），在 `LP-FT` 期间按 `val_loss` 保存最优权重可从数学上保证 $\mathcal{L}_{\text{val}}(\text{LoRA}) \le \mathcal{L}_{\text{val}}(\text{Frozen})$；
2. **跨尺寸全局最低 `val_loss` 教师自动选型**：由原先固定取最大尺寸改为在 `{tiny, small, base} × {frozen, lora}` 中自动选取 `val_loss` 最低的教师导出 `train` 蒸馏靶标（例如 `Angrick 2025` `1,500` 试次与 `515` 试次上 `ubm_small_lora` 验证集损失 `3.7109 / 4.7984` 优于参数量翻倍的 `ubm_base_lora` `3.7950 / 4.8085`，而在 `Bouchard 2013` `1,853 / 3,428` 试次 `256-ch` 高密度网格上 `ubm_base_lora` `2.3865 / 2.4652` 显著夺冠）；
3. **仅在 `val` 上标定的流式词典 `CTC` 音素插入奖励（`phoneme_insertion_bonus`）与 `2,200` 步最佳 `val` 学生早停**：消除短促单音节词吸收多音节词的空白帧偏好。

| `Angrick 2025 50words` (`300` 未见测试试次) 迭代前后对比 | 调优前首轮 (`Initial Pass`) | **纯 `val` 驱动调优后 (`Tuned Mainline`)** | 净收益 (`Δ`) |
| :--- | :---: | :---: | :--- |
| **`Stage A`：`UBM-Small-LoRA` `PER / Decoded WER`** | `80.82% / 79.67%` | **`80.01% / 78.67%`** | `-0.81 pp PER / -1.00 pp WER` |
| **`Stage A`：`UBM-Base-LoRA` `PER / Decoded WER`** | `80.17% / 79.00%` | **`77.39% / 75.67%`** | **`-2.78 pp PER / -3.33 pp WER`** |
| **`Stage B`：从零训练因果学生 (`From-Scratch Causal`) `PER / WER`** | `77.67% / 74.67%` | **`77.25% / 69.67%`** | `-0.42 pp PER / -5.00 pp WER` |
| **`Stage B`：`UBM` 因果蒸馏学生 (`UBM-Distilled Causal`) `PER / WER`** | `69.93% / 71.67%` | **`66.28% / 57.67%`** | **`-3.65 pp PER / -14.00 pp WER`（词准确率达 `42.33%`）** |

---

## 三、全量实测结果总览（GCE `Tesla V100-SXM2-16GB` 训练 × 单核 CPU `ONNX` 闭环实测）

### 3.1 Phase 1A-1：`Angrick 2025` 临床 ALS 慢性植入 `128-ch` ECoG 50 词沟通与 `+17` 个月远期漂移校准

语料来自 Johns Hopkins CortiCom 临床试验（*Scientific Data* 2025, `osf.io/s9juc`），受试者为慢性植入双片 `8×8`（共 `128` 导、`4 mm` 间距）腹侧感觉运动皮层硬膜下 `ECoG` 的重度构音障碍 ALS 患者。顺时序切分为 **`1,500 train / 200 val / 300 test`**（2022–2023 主干期），并单独留出**相隔 `+17` 个月（2024 年 6 月）**的慢性漂移会话（`98` 校准池 / `98` 盲测池）。下游 **100% 冻结连接 `NeuroFlow-Voice v5` `100h 2-Step MeanFlow`（女声 `#7059`）**：

| 模型类别与前瞻约束 | 模型配置 | `Raw PER` ↓ | `Decoded Text WER` ↓ | `VAD AUROC` ↑ | 能量相关性 `r` ↑ | `Mode S1 MCD (dB)` ↓ | `Mode S2 v5 2-Step Wav2Vec2 / Whisper WER` ↓ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Stage A**<br>非因果离线教师<br>(`>= 500 ms` 块窗) | `UBM-Tiny (192D) Frozen / LoRA` | `88.28%` | `91.33%` | `0.9611` | `0.8176` | `4.451` | `100.0% / 91.67%` |
| | `UBM-Small (384D) Frozen` | `81.61%` | `87.33%` | `0.9617` | `0.8170` | `4.405` | `100.0% / 100.0%` |
| | `UBM-Small (384D) Rank-16 LoRA` *(最优 `val_loss=3.7109`)* | `80.01%` | `78.67%` | `0.9662` | `0.8279` | **`4.317`** | `91.67% / 83.33%` |
| | `UBM-Base (768D) Frozen` | `79.63%` | `79.33%` | `0.9684` | `0.8309` | `4.369` | `95.83% / 83.33%` |
| | **`UBM-Base (768D) Rank-16 LoRA`** | `77.39%` | `75.67%` | **`0.9699`** | **`0.8435`** | `4.370` | `95.83% / 83.33%` |
| **Stage B**<br>**`0.0 ms` 零前瞻因果流**<br>(`6.54 ms` CPU ONNX) | `From-Scratch Causal Student (100% 数据)` | `77.25%` | `69.67%` | `0.8883` | `0.5874` | `4.458` | `87.50% / 79.17%` |
| | **`UBM-Distilled Causal Student (100% 数据)`** | **`66.28%`** | **`57.67%`** | `0.8834` | `0.5682` | `4.474` | **`79.17%`** `/ 83.33%` |
| **25% 极低数据量**<br>(`375` 训练试次) | `From-Scratch Causal Student (25% 数据)` | `98.59%` | `73.33%` | `0.8785` | `0.5784` | `4.613` | — |
| | **`UBM-Distilled Causal Student (25% 数据)`** | **`81.90%`** | `74.00%` | **`0.8790`** | `0.5778` | `4.624` | — |

* **核心发现 1（因果学生反超非因果大模型教师的“时空分辨率互补效应”）**：`Stage A` 中 `Universal Brain` 随模型容量呈现严格单调提升（`Tiny 88.28% -> Small 80.01% -> Base-LoRA 77.39% PER`，`VAD AUROC` 高达 `0.9699`），但其原生 `500 ms (2.0 Hz)` 分块卷积抹平了单词内部的辅音-元音精细时序跳变；而 `Stage B` `0.0 ms` 因果学生原生运行在 **`20 ms (50 Hz)`** 因果 High-Gamma + LMP 帧率上，吸收 `Universal Brain` 的高维跨脑语义/音素软分布（`T=1.5, kl=0.55, cos=0.35`）后，不仅**较同架构从零训练直降 `-10.97 pp PER` 与 `-12.00 pp WER`（在 `25%` 低数据量下直降 `-16.69 pp PER`）**，更反超非因果 `UBM-Base-LoRA` 教师 **`-11.11 pp PER` 与 `-18.00 pp WER`**！在盲测样例中，`bad -> "bad"`、`glasses -> "Glasses."`、`going -> "going"`、`tell -> "TELL"` 均实现端到端清晰真人女声重建。
* **核心发现 2（相隔 `+17` 个月慢性皮层漂移仅需 `< 0.25%` 空间核参数 12 秒校准）**：在完全冻结 `99.75%` 因果 Transformer 主干、仅微调 `PerceiverCoordReadIn` 空间位置核（**`18,178` 参数，耗时 `11.6 s`**）条件下，`+17` 个月远期会话的 `Decoded Text WER` 由 `0-Shot` 的 `96.94%` 经 `10` 词降至 **`89.80%`**（`UBM-Distilled` 优于 `From-Scratch` `90.82%`），经 `25` 词（约 `1.2` 分钟采集）迅速恢复至 **`79.59%–81.63%`**（端到端 `v5 2-Step MeanFlow` `Whisper / Wav2Vec2 WER` 由 `100.0%` 恢复至 **`83.33%`**，成功拼出并清晰合成 `"glasses"`、`"Good."`、`"You"`）。

---

### 3.2 Phase 1A-2：`Angrick 2025 NGSLS` ~700 词单次曝光开放词表边界探针

在几乎每个英文单词仅出现 1 次的 `NGSLS` 开放词表朗读任务（顺时序切分 `515 train / 102 val / 103 test`，覆盖 ~700 个不重复词）上：

| 模型配置 | `Raw PER` ↓ | `Decoded Text WER` ↓ | 活跃帧音素准确率 ↑ | `VAD AUROC` ↑ | 能量相关性 `r` ↑ | CPU ONNX 单步 `P50 / P99` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Stage A`：`UBM-Tiny (192D) Frozen / LoRA` | `93.61%` | `100.0%` | `8.91%` | **`1.0000`** | **`0.9939`** | 离线非因果 |
| `Stage A`：`UBM-Small (384D) Frozen` | `92.86%` | `100.0%` | `8.50%` | **`1.0000`** | `0.9869` | 离线非因果 |
| **`Stage A`：`UBM-Small (384D) Rank-16 LoRA`** *(最优教师)* | **`92.45%`** | `100.0%` | `7.44%` | **`1.0000`** | `0.9924` | 离线非因果 |
| `Stage A`：`UBM-Base (768D) Frozen / LoRA` | `93.66% / 94.12%` | `100.0%` | `9.73% / 9.29%` | **`1.0000`** | `0.9901 / 0.9912` | 离线非因果 |
| `Stage B`：`From-Scratch Causal Student (0.0 ms)` | `91.20%` | `100.0%` | `5.75%` | `0.8250` | `0.5339` | `7.21 / 8.02 ms` |
| **`Stage B`：`UBM-Distilled Causal Student (0.0 ms)`** | **`89.06%`** (`-2.14 pp`) | **`99.03%`** | **`7.66%`** (`+1.91 pp`) | **`0.8457`** (`+0.0207`) | **`0.5521`** | **`7.21 / 8.02 ms`** |

* **科学诚实性边界结论**：`UBM` 知识蒸馏在仅 `515` 条单次曝光试次上稳定提升了因果学生的音素错误率（`91.20% -> 89.06%`）、活跃帧音素准确率（`+33.2%` 相对提升）与发声门控（`VAD AUROC 0.8457`），但 `4 mm` 间距硬膜下宏电极（Macro-ECoG）在仅 `~15` 分钟单次曝光语料上尚不足以无语言模型盲解 700 词开放词表（`WER 99.03%` vs. 刺入式 Utah 微电极上千句纵向语料的 `< 10%`），清晰界定了临床宏电极开放词表所需的纵向语料规模门槛（通常需 `>= 10–20 小时` 连续句子朗读结合上下文语言模型）。

---

### 3.3 Phase 1B：`Dutch-iBIDS` 10 人 `3D-sEEG` 跨大脑零样本与极少样本迁移（接入冻结 `v5` `100h` 声学底座）

在 8 位 Held-In 立体定向深部脑电受试者（`sub-01, 02, 04, 05, 06, 07, 09, 10`）的 `train` 集上联合预训练跨脑 `CausalDistilledIEEGStudent`，随后在**完全未见过的 2 位新人类大脑**——`sub-03`（男性，`127` 根深部触点）与 `sub-08`（女性，仅 `54` 根稀疏深部触点）上评估 **`0-Shot`（仅凭三维 MNI 脑坐标直推）** 与 **`10 / 30` 词极速空间核校准（仅训练 `13,327–16,540` 参数，耗时 `~9.2 s`）**：

| 未见新受试者（电极规模） | 迁移校准预算 | `From-Scratch` 跨脑学生 `Raw PER / VAD AUROC / MCD` | **`UBM-Distilled` 跨脑学生 `Raw PER / VAD AUROC / MCD`** | 单脑 `Stage A UBM-Base` 非因果参考 | 关键跨脑蒸馏增益 |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **`sub-03`**<br>未见新脑（`127` 导 `3D-sEEG`） | **`0-Shot`（纯 3D 坐标）** | `94.67% / 0.5213 / 6.43 dB` | **`93.65% / 0.5318 / 6.39 dB`** | `91.68% / 0.8908 / 5.46 dB` | **0 样本 `PER -1.02 pp`**，`AUROC +0.011` |
| | **`10` 词校准（`9.5 s`, `16.5k` 参数）** | `94.91% / 0.7464 / 6.08 dB` | **`92.46%`** `/ 0.6711 / 6.39 dB` | *(单脑全量 `train`)* | **10 词极少样本 `PER -2.45 pp`** |
| | **`30` 词校准（`9.6 s`, `16.5k` 参数）** | `95.63% / 0.7009 / 6.21 dB` | **`93.25% / 0.7051`** `/ 6.33 dB` | *(单脑全量 `train`)* | **30 词 `PER -2.38 pp`**，消除过拟合退化 |
| **`sub-08`**<br>未见新脑（`54` 导稀疏 `3D-sEEG`） | **`0-Shot`（纯 3D 坐标）** | `100.00% / 0.5169 / 7.25 dB` | **`94.94% / 0.5230`** `/ 7.29 dB` | `99.48% / 0.9050 / 6.80 dB` | **打破稀疏触点 `100%` 坍缩（`-5.06 pp`）** |
| | **`10` 词校准（`9.3 s`, `13.3k` 参数）** | `100.00% / 0.4997 / 7.27 dB` | **`94.94% / 0.5522 / 7.26 dB`** | *(单脑全量 `train`)* | **`PER -5.06 pp`**，`VAD AUROC +0.0525` |
| | **`30` 词校准（`9.2 s`, `13.3k` 参数）** | `100.00% / 0.5172 / 7.24 dB` | **`95.54% / 0.5415`** `/ 7.31 dB` | *(单脑全量 `train`)* | 全档预算稳定避免全空白坍缩 |

---

### 3.4 Phase 2：`Bouchard 2013` 高密度 `256-ch` vSMC ECoG 英语辅音-元音（`CV`）音节构音基准

二期推进至 UCSF Chang Lab 经典高密度英语构音皮层脑电语料（*Nature* 2013, `dandi:000019/0.220126.2148`），包含 `57` 类英语 `CV` 音节（`19` 辅音 $\times$ `3` 定点元音 `/i:, u:, ɑ:/`），原始采样率 `3,051.76 Hz`、**`256` 导 `4 mm` 高密度 ECoG（因果多频带特征维度达 `765D`）**。按采集 Block 严格顺时序切分 `EC2`（`7` 个 Block：`1,853 train / 397 val / 378 test`）与 `GP31`（`14` 个 Block：`3,428 train / 953 val / 904 test`）：

| 受试者与测试集规模 | 模型阶段与配置 | `Raw PER` ↓ | 活跃帧音素准确率 ↑ | `VAD AUROC` ↑ | 能量相关性 `r` ↑ | `C->V` 边界 `MAE` | CPU ONNX 单步 `P50 / P99` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`EC2`**<br>(`256-ch` 焦点 vSMC 网格)<br>`378` 未见测试试次 | `Stage A`：`UBM-Small (384D) Frozen / LoRA` | `79.63%` | `26.73%` | `0.9938` | `0.9434` | `332.6 ms` | 离线非因果 |
| | `Stage A`：`UBM-Base (768D) Frozen` | `73.81%` | `32.16%` | `0.9950` | `0.9547` | `332.5 ms` | 离线非因果 |
| | **`Stage A`：`UBM-Base (768D) Rank-16 LoRA`** *(最优教师 `val=2.3865`)* | `68.65%` | `38.64%` | **`0.9953`** | **`0.9554`** | `332.6 ms` | 离线非因果 |
| | `Stage B`：`From-Scratch Causal Student (100% 数据)` | `69.44%` | `41.71%` | `0.8214` | `0.5441` | `284.6 ms` | `7.12 / 8.15 ms` |
| | **`Stage B`：`UBM-Distilled Causal Student (100% 数据)`** | **`63.36%`** | **`47.45%`** | **`0.9023`** | **`0.7139`** | `332.2 ms` | **`7.12 / 8.15 ms`** |
| | `Stage B`：`25%` 低数据量 (`From-Scratch` vs. **`UBM-Distilled`**) | `63.62% / 63.76%` | `36.14% ->` **`37.06%`** | `0.8699 ->` **`0.8806`** | `0.6542 ->` **`0.6699`** | **`263.1`** `/ 332.1 ms` | `7.12 / 8.15 ms` |
| **`GP31`**<br>(`256-ch` 广域额颞网格)<br>`904` 未见测试试次 | `Stage A`：`UBM-Small (384D) Frozen / LoRA` | `80.20%` | `24.53%` | `0.9924` | `0.9391` | `345.2 ms` | 离线非因果 |
| | `Stage A`：`UBM-Base (768D) Frozen` | `78.87%` | `25.89%` | `0.9920` | `0.9379` | `345.2 ms` | 离线非因果 |
| | **`Stage A`：`UBM-Base (768D) Rank-16 LoRA`** *(最优教师 `val=2.4652`)* | **`78.10%`** | **`27.03%`** | **`0.9925`** | **`0.9421`** | `345.2 ms` | 离线非因果 |
| | `Stage B`：`From-Scratch Causal Student (100% 数据)` | `80.09%` | `24.44%` | **`0.8513`** | **`0.6399`** | **`76.7 ms`** | `7.02 / 8.15 ms` |
| | `Stage B`：`UBM-Distilled Causal Student (100% 数据)` | `80.09%` | `23.92%` | `0.8441` | `0.6343` | `342.0 ms` | **`7.02 / 8.15 ms`** |
| | `Stage B`：`25%` 低数据量 (`From-Scratch` vs. **`UBM-Distilled`**) | `80.20% / 80.25%` | `23.45% ->` **`25.32%`** | `0.7776 / 0.7405` | `0.5261 / 0.4712` | **`79.0`** `/ 328.1 ms` | `7.02 / 8.15 ms` |

* **二期核心神经工程洞察（`EC2` 大幅跃升 vs. `GP31` 信噪比饱和的解剖学根因）**：
  1. **高密度焦点 vSMC 覆盖（`EC2`）显著激活 `UBM-Base` 规模缩放与因果蒸馏红利**：在覆盖唇、颌、舌、喉完整运动皮层小人的 `EC2` `256-ch` 网格上，`Universal Brain` 从 `Small (79.63% PER)` 扩容至 `Base-LoRA (68.65% PER)` 直降 **`-10.98 pp`**；进一步蒸馏至 `0.0 ms` `50 Hz` 因果学生后，`Raw PER` 压低至 **`63.36%`**（较从零训练直降 **`-6.08 pp`**，较 `UBM-Base-LoRA` 再降 **`-5.29 pp`**），**活跃发声帧音素分类准确率跃升至 `47.45%`（`+5.74 pp`）**，且发声包络跟踪能力出现质的飞跃（`VAD AUROC` 由 `0.8214` 升至 **`0.9023`**，能量相关性 `r` 由 `0.5441` 跃升至 **`0.7139`**）。
  2. **`GP31` 双倍样本量下的空间覆盖饱和规律**：`GP31` 网格更偏向广域额颞区，直接构音运动区有效信噪比较低但训练样本翻倍（`3,428` 条试次）；尽管 `Stage A` 中 `UBM-Base-LoRA` 仍稳定优于 `Small`（`78.10% vs 80.20% PER`）且 `25%` 低数据量下蒸馏学生将活跃帧音素准确率提升 `+1.87 pp`（`25.32% vs 23.45%`），但在 `100%` 样本下从零训练因果学生已触及该网格空间信噪比上限（`80.09% PER`，且硬标签从零训练在 `C->V` 跳变定位上取得 **`76.7 ms` `MAE`**，优于经 `500 ms` 粗粒度块平滑的教师软分布）。这一对照揭示：**未来临床高密度音节蒸馏应仅对音素类别边缘分布施加热蒸馏，而保留硬标签 `50 Hz` 帧级跳变梯度以兼顾 `63%` 级低 `PER` 与 `< 80 ms` 辅元转换锐度**。

---

### 3.5 单核 CPU `ONNX Runtime` 严格因果性核验与毫秒级闭环延迟预算

所有四个临床套件导出的 `CausalDistilledIEEGStudent` ONNX 模型均在单线程 CPU `ONNX Runtime` 上通过未来冲击零泄露硬断言与延迟基准测试：

| 临床套件（原始通道 $\to$ 因果特征维） | 未来冲击泄露 `max_future_leak_abs` | 学生网络单步 CPU ONNX `P50 / P99` | 学生 + 完整 `2-Step MeanFlow + Vocos` 总计算 `P50 / P99` | 叠加 `20 ms` 采集帧步长后 `2-Step` 端到端 `P50` | 切换 `v5 1-Step ONNX` (`~13.6 ms`) 端到端估算 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Angrick 2025 50words` (`128 -> 378D`) | **`0.000000`** | **`6.54 / 7.83 ms`** | `27.68 / 30.05 ms` | `47.68 ms` | **`~33.6 ms` (`< 35 ms`)** |
| `Angrick 2025 NGSLS` (`128 -> 378D`) | **`0.000000`** | **`7.21 / 8.02 ms`** | `28.00 / 29.92 ms` | `48.00 ms` | **`~34.2 ms` (`< 35 ms`)** |
| `Bouchard 2013 EC2` (`256 -> 765D`) | **`0.000000`** | **`7.12 / 8.15 ms`** | `27.80 / 29.52 ms` | `47.80 ms` | **`~34.1 ms` (`< 35 ms`)** |
| `Bouchard 2013 GP31` (`256 -> 765D`) | **`0.000000`** | **`7.02 / 8.15 ms`** | `28.03 / 29.84 ms` | `48.02 ms` | **`~34.0 ms` (`< 35 ms`)** |

* **关键工程指标**：即便面对 **`256` 导高密度 ECoG（`765` 维因果双带 High-Gamma + LMP 特征）**，满秩 3D 空间核 `PerceiverCoordReadIn` 在首步即将其压缩为固定 `d_model = 384` 流形，使单核 CPU ONNX 学生推理稳定保持在 **`6.54–7.21 ms`（远低于 `20 ms` 帧周期预算）**：
  * 直连**纯 CPU 双步高保真 `2-Step MeanFlow + StreamingVocos`** 时，端到端延迟为 **`47.7–48.0 ms`**（满足 `< 50 ms` 实时会话交互线）；
  * 直连 **`v5 Mode S1-Dense 1-Step ONNX`** 帧同步轨时，端到端总延迟压入 **`~33.6–34.2 ms`（严格 `< 35 ms` 自身听觉本体反馈线）**。

---

## 四、一键复现与 Google Drive 资产归档清单

### 4.1 本地极速验证与云端 GPU 全量复现命令

```bash
# 1. 本地零数据、零 universal-brain 依赖的严格因果性、ONNX 等价性与蒸馏流水线单测（纯 MIT 环境）
cd Project_NeuroFlow_Voice
.venv/bin/pytest -v tests/test_f12_ubm_ieeg_bridge.py

# 2. 直接从 Hugging Face Hub 拉取已训练好的临床 iEEG 因果蒸馏学生权重 (.pt + 单核 CPU .onnx) 与评测报告
.venv/bin/python scripts/download_v5_ubm_ieeg_weights.py --suite all --include-reports

# 3. 在已配置独立 .venv_ubm (安装 universal-brain>=0.1.1) 的 GPU 工作站上一键从头复现一期 / 二期全量基准
.venv/bin/python scripts/download_v5_pretrained_weights.py --anchor prior_only
.venv/bin/python scripts/run_v5_ubm_ieeg.py --phase all --ubm-python /path/to/.venv_ubm/bin/python
```

### 4.2 Google Drive 统一资产池归档拓扑（`BCI_Research_Assets`）

一期与二期全部因果预处理特征包、因果蒸馏学生检查点、ONNX 模型、JSON 评测报告与 `24 kHz` `2-Step MeanFlow` 合成对比音频均已永久归档至云端资产池（支持秒级免重算拉取）：
* `raw_datasets/angrick2025_corticom_ecog/preprocessed/ubm_angrick_50words.tar.gz`（`1.05 GB`，含 2022–2023 主干期与 `+17m` 2024 漂移期双流缓存）
* `raw_datasets/angrick2025_corticom_ecog/preprocessed/ubm_angrick_ngsls.tar.gz`（`273.9 MB`，~700 词单次曝光开放词表缓存）
* `raw_datasets/dutch_ibids_all10/preprocessed/ubm_dutch10_v5.tar.gz`（`261.8 MB`，10 位 `3D-sEEG` 受试者跨脑三维 MNI 缓存）
* `raw_datasets/bouchard2013_ecog/preprocessed/ubm_bouchard2013.tar.gz`（`3.54 GB`，`EC2` + `GP31` 共 21 个 NWB Block `256-ch` 流式因果重采样缓存）
* `reproduction_runs/neuroflow_v5_ubm_ieeg/{outputs,checkpoints}/`（含 `phase1_report.json`、`phase2_report.json`、`v5_ubm_clinical_ieeg_master_report.json`、各套件 `CausalDistilledIEEGStudent` `.pt / .onnx` 权重及代表性 `2-Step MeanFlow` 合成 `.wav` 音频）
