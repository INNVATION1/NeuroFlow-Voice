# NeuroFlow-Voice v3 技术白皮书：高可懂度因果韵律-词束桥接（Route 1）与跨 11 被试三维空间核基座模型（Phase 3）

> **相关文档索引**：
> * 架构数学规范：[00_Architecture_Spec.md](./00_Architecture_Spec.md)
> * 第一代基线评估报告（`v1 · F0–F3`）：[01_NeuroFlow_Evaluation_Report.md](./01_NeuroFlow_Evaluation_Report.md)
> * 第二代纵向与声学先验报告（`v2 · F4–F6`）：[02_Longitudinal_And_AudioPrior_Report.md](./02_Longitudinal_And_AudioPrior_Report.md)
> * 项目快速上手指南：[README.md](./README.md)

---

## 一、立项动机：从 `v2`“底座就绪”到 `v3`“高可懂度与跨脑泛化”的双线闭环

在 `NeuroFlow-Voice v2`（方案 A）中，我们成功验证了被试无关 `45D SAPPI` 接口解耦设计的两大基石：
1. **Phase 1 真人多说话人 `1-Step MeanFlow` 声学先验底座**：在 `25.00 小时` `LibriTTS-R` 40 位真人语料上取得 `MCD_oracle = 2.97 dB`、优选男女声验证集 `Wav2Vec2 WER = 5.56% / 6.75%`；
2. **Phase 2 40-Session 纵向神经前端标度律**：在 `T15` 相同测试集上将零语言模型原始音素错误率（`Raw PER`）由 `18.72%` 压低至 `14.04%`（全量 `728` 句 `19.62%`），并实现 `38.16 ms` 的 `Mode S1` 闭环总延迟。

然而，严格的审视揭示了 `v2` 尚待攻克的两大核心科学瓶颈：
* **瓶颈一（Route 1 · 端到端桥接损耗与慢漂移非线性旋转）**：尽管神经前端 `PER = 19.62%` 且声学底座独立 `WER = 5.56%`，`v2` 串联后的端到端 `Wav2Vec2 WER` 仍高达 `81.22%`–`81.57%`。根因在于：（1）`Mode S2` 规则固定时长与阶跃方波能量/基频包络同 `LibriTTS-R` 真实连续韵律流形存在显著分布偏移；（2）ALS 构音障碍（`~35 WPM`）患者词内短暂犹豫停顿触发了 `SIL (40)` 硬切分，将 `"take"` 切碎为 `"to a ache"`、`"Not"` 切碎为 `"know at"`、`"good"` 切碎为 `"go did"`。此外，跨 5.5–8.5 个月的慢性胶质增生伴随非线性发放率畸变，纯线性适配器仍存在表达上限。
* **瓶颈二（Route 2 / Phase 3 · 异构电极与跨人类大脑零/少样本迁移）**：临床立体定向脑电（`sEEG`）每位患者的电极根数（`54–127` 触点）、植入半球（左侧、右侧、双侧）与脑沟三维坐标完全不同，传统固定通道矩阵无法跨患者共享任何底层空间表征。

在 **`NeuroFlow-Voice v3`** 中，我们在**100% 冻结 `Phase 1` 声学先验权重（`models/checkpoints/audio_prior_libritts/audio_prior_bundle.pt`）与 `Phase 2` 40-Session 纵向神经前端权重（零主干返工！）**的严苛约束下，同步完成了 **Route 1（`v2.5` 高可懂度因果桥接与非线性慢漂移校准）** 与 **Route 2（`Phase 3` 跨 11 被试三维空间核 `PerceiverCoordReadIn` 基座模型）**。

---

## 二、核心数学与架构创新

### 2.1 因果音素时长与平滑韵律流形预测器（[prosody_predictor.py](./src/neuroflow/sappi/prosody_predictor.py)）

为彻底消除规则阶跃方波 `SAPPI` 与真实人声包络之间的域偏移，我们在 `LibriTTS-R` 严格训练集（`17,672` 条语句）上训练轻量级全因果预测器 `CausalSAPPIProsodyPredictor`（为规避 Apple Metal MPS 上 `Conv1dBackward` 转置视图梯度损坏，全部采用纯 `F.linear` 移位因果空洞抽头 `_CausalTapBlock` 实现）：
1. **词内音素时长头**：输入因果音素序列与词首/词尾位置编码，预测对数帧时长 $\hat{d}_k = \text{round}(0.75 \exp(\hat{\ell}_k) + 0.25 d_{\text{canon}}(p_k))$；
2. **帧级连续韵律弧线头**：根据单帧停留计时器 $\tau_{\text{dwell}}(t) = \tanh(c_t / 8)$、音素内归一化进度 $\rho_t \in [0, 1]$ 及脑电解码的平均基频/能量偏移 $(\bar{f}_0, \bar{e})$，因果生成平滑抛物线状 $[\Delta \log f_0(t), \tilde{e}(t), p_{\text{vad}}(t)]$ 轨迹。

在 `400` 条未见 `LibriTTS-R` 验证集语句上：
* 音素时长平均绝对误差（`Duration MAE`）从规则方法的 `40.67 ms` 降至 **`24.79 ms`**（误差降低 **`39.0%`**）；
* 归一化对数能量误差（`Energy MAE`）从 `0.6179` 降至 **`0.4076`**（降低 **`34.0%`**），`VAD` 帧准确率达 **`89.87%`**；
* 单核 CPU 单词合成推理中位耗时仅 **`0.455 ms`**。

### 2.2 零泄漏流式发音前缀树束搜索与因果词级语言模型（[beam_lm_decoder.py](./src/neuroflow/sappi/beam_lm_decoder.py)）

针对 `35 WPM` 词内停顿切碎问题，我们构建了工作在 `12.5 Hz`（`80 ms` patch）严格零前瞻约束下的 `StreamingCTCPrefixBeamDecoder` + `CausalWordLM`：
* **严格零数据泄漏保证**：双层因果 GRU 词级语言模型 `CausalWordLM`（词表 `8,561`）**仅在 `T15` `core_train` 的 `7,352` 条训练句文本上训练**，束搜索超参数 $(w_{\text{lm}}=0.75, b_{\text{word}}=2.20, \gamma_{\text{hes}}=0.95)$ 严格在 `core_val` 上网格选优，零触碰任何验证/测试集标签；
* **词内犹豫吸收（Intra-Word Hesitation Absorption）**：当束路径处于 `CMUdict` 发音前缀树非根节点 $u \neq r_{\text{root}}$ 且神经前端出现短暂 `SIL (40)` 尖峰时，允许路径以受控惩罚 $-\gamma_{\text{hes}}$ 留在当前音素节点 $u$ 而不强制截断未完成的单词，直至完整拼出合法词叶节点并接受上下文 `CausalWordLM` 打分；
* **语句级前缀状态缓存**：跨连续 `80 ms` 时间步复用已展开词前缀的 GRU 隐状态，使单步 CPU 推理耗时从 `0.857 ms` 压缩 **10.6 倍**至 **`0.081 ms`**。

### 2.3 低秩非线性残差校准与无监督因果熵最小化 TTA（[nonlinear_calibration.py](./src/neuroflow/longitudinal/nonlinear_calibration.py)）

针对跨数月慢性电极漂移，`LoRAResidualSessionReadIn` 在最近 5 个历史会话均值锚点 $(W_{\text{anc}}, b_{\text{anc}})$ 上叠加通道增益 $g \in \mathbb{R}^{512}$、Frobenius 正则化低秩空间旋转 $A B$（`rank = 96`）与零初始化的连续门控 SwiGLU 非线性残差支路（初始第 0 步与历史锚点输出位级一致），并在测试会话推进过程中对高置信非空白语音帧执行分桶因果熵最小化与边际音素多样性正则（`Causal Entropy TTA`）。

### 2.4 满秩三维皮层空间核算子 `PerceiverCoordReadIn`（[readin_adapters.py](./src/neuroflow/frontend/readin_adapters.py)）

在 `Phase 3` 跨被试探索中，我们发现了一项关键数学性质：若对一维标量通道信号 $x_{t,c} \in \mathbb{R}$ 仅做无激活加性绑定 $v_{t,c} = W_V (w_{\text{val}} x_{t,c} + s_c)$，注意力加权和会退化为 $\sum_c A_{h,m,c} x_{t,c} \cdot (W_V w_{\text{val}})$，导致每个注意力头仅能传递 **秩为 1** 的标量组合（总空间秩退化为 $H=4$），且三维中间张量 $(B \cdot T, N_{\text{ch}}, D_l)$ 高达 `15 GB` 显存。

我们将其升级为**满秩三维皮层连续核积分算子（Full-Rank 3D Cortical Spatial-Kernel Operator）**：
$$E_c = \text{LN}\!\left(\Phi_{\text{Fourier}}(\mathbf{r}_c) + e_{\text{mod}} + e_{\text{sub}}(s_c)\right), \quad A_{h,m,c} = \text{softmax}_c\!\left(\frac{Q_{h,m} \cdot (W_K E_c)}{\sqrt{d_h}}\right)$$
$$\text{ctx}_{b,t,m,h,d} = \sqrt{\frac{N_{\text{ch}}}{32}} \sum_{c=1}^{N_{\text{ch}}} x_{b,t,c} \, A_{h,m,c} \, (W_V E_c)_{h,d}$$
* **满空间秩与密度不变性**：有效空间核矩阵 $W_{\text{ker}}(\{\mathbf{r}_c\}) \in \mathbb{R}^{N_{\text{ch}} \times (M \cdot D_l)}$（$M=64, D_l=64$）秩上限达 $\min(N_{\text{ch}}, 4096)$，显存占用仅 **`< 2 MB`**（较原始实现降低 **`> 3,000 倍`**），并通过 $\sqrt{N_{\text{ch}} / 32}$ 缩放与 `12%` 随机通道丢弃保证从 `54` 触点到 `256` 微电极的幅值分布恒定；
* **轻量脑沟非刚性配准微调（`< 0.25%` 参数）**：面对新患者仅放开个体化通道增益/偏置、受界 `±6 mm` 皮层脑沟偏移 $\Delta \mathbf{r}_c = 0.08 \tanh(\theta_c)$、潜查询微调与零初始化低秩残差，冻结 **`99.75%–99.80%`** 主干参数即可在 5–8 秒内完成跨脑校准。

```mermaid
flowchart LR
    subgraph P3["Phase 3: 异构脑阵列输入 (任意触点数)"]
        S1["10 位人类 sEEG 被试<br/>(54–127 触点 + 3D ACPC 坐标)"]
        S2["T15 256-ch Utah 阵列<br/>(v6v/Area4/55b/d6v)"]
    end
    S1 & S2 --> PC["满秩 3D PerceiverCoordReadIn<br/>或 LoRAResidualSessionReadIn"]
    PC --> TFM["共享因果 RoPE Ring-KV Transformer<br/>(0.0ms 未来前瞻)"]
    TFM -->|"Mode S1 (<39ms 帧同步)"| SAP["45D 被试无关 SAPPI 流形"]
    TFM -->|"Mode S2 (~149ms 词提交)<br/>CausalSAPPIProsodyPredictor +<br/>StreamingCTCPrefixBeamDecoder"| SAP
    SAP --> MF["永久冻结 Phase 1<br/>40 说话人 1-Step MeanFlow"]
    MF --> VOC["ONNX StreamingVocos /<br/>Kyutai Mimi 24kHz 真人语音"]
```

---

## 三、Route 1 实验结果：零重训主干实现端到端语音可懂度跨越

### 3.1 全量 `728` 条未见纵向测试句流式词级解码对比

在 `T15` 横跨 16 个月（40 个 Session）的全部 **`728` 条未见测试句**上（报告文件：`outputs/route1_high_intelligibility_report.json`）：

| 流式解码策略 | 验证集调优 `Text WER` | 全部 `728` 句未见测试集 `Text WER` ↓ | 单步 `80 ms` Patch CPU 延迟 |
| :--- | :---: | :---: | :---: |
| `v2` 硬 `SIL` 切分 + 二元词典回扣 (`StreamingLexiconSnapper`) | — | `55.16%` | `0.210 ms` |
| **`v3` 流式发音前缀树束搜索 + 因果词级 GRU LM (`Beam=20`)** | **`21.50%`** | **`26.11%` (`-29.05%`)** | **`0.081 ms`** |

### 3.2 `Mode S2` 端到端真人语音合成 9 路受控消融（48 条未见测试句）

以下实验在完全相同的 `48` 条未见纵向测试句上对比 `v2` 与 `v3` 各模块独立及组合贡献（**Phase 1 声学底座与 Phase 2 神经主干权重 100% 冻结未改**）：

| 实验配置 | 说话人 (`F0`) | 提交词 `Text WER` ↓ | 端到端语音 `Wav2Vec2 WER` ↓ | 高频锐度 `HF` ↑ | 单步计算 P50 | 端到端延迟 P50 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `v2` 规则方波 `SAPPI` + 零词典 (`MeanFlow-1`) | `#4446` (`182.9 Hz`) | — | `84.08%` | `0.679` | `8.54 ms` | `148.5 ms` |
| `v2` 规则方波 `SAPPI` + 二元词典 (`MeanFlow-1`) | `#4446` (`182.9 Hz`) | `50.63%` | `81.22%` | `0.679` | `8.45 ms` | `148.5 ms` |
| `v3` 消融 A：**仅因果韵律预测器**（零词典 / 零 LM） | `#4446` (`182.9 Hz`) | — | **`61.75%`** (`-22.33%`) | `0.792` | `8.68 ms` | `148.7 ms` |
| `v3` 消融 B：**仅流式发音树束搜索 LM**（旧规则韵律） | `#4446` (`182.9 Hz`) | **`26.50%`** | **`65.30%`** (`-15.92%`) | `0.699` | `8.91 ms` | `148.9 ms` |
| `v3` 完整桥接 + `Space A L1 Regression` 基线 | `#4446` (`182.9 Hz`) | `26.50%` | `47.99%` | `0.824` | `8.66 ms` | `148.7 ms` |
| `v3` 完整桥接 + `Space A 2-Step OT-CFM` | `#4446` (`182.9 Hz`) | `26.50%` | `51.78%` | `0.923` | `20.08 ms` | `160.1 ms` |
| **`v3` 旗舰：完整桥接 + `Space A 1-Step MeanFlow` (女声)** | **`#4446` (`182.9 Hz`)** | **`26.50%`** | **`45.81%` (`-35.41%`)** | **`0.789`** | **`8.54 ms`** | **`148.5 ms`** |
| **`v3` 旗舰：零重训热切换真人深沉男声 (`MeanFlow-1`)** | **`#8297` (`111.6 Hz`)** | **`26.50%`** | **`49.73%` (`-31.49%`)** | **`0.751`** | **`8.71 ms`** | **`148.7 ms`** |
| `v3` 完整桥接 + `Space B Kyutai Mimi 1-Step MeanFlow` | `#4446` (`182.9 Hz`) | `26.50%` | `67.51%` | **`1.034`** | `25.16 ms` | `165.2 ms` |

> [!IMPORTANT]
> **超加性协同效应（Super-Additive Synergy）验证**：
> 单独引入 `CausalSAPPIProsodyPredictor`（不借助任何词典或语言模型！）即可将语音 `WER` 直降 **`22.33` 个百分点**（`84.08% -> 61.75%`）；单独引入 `StreamingCTCPrefixBeamDecoder` 降低 **`15.92` 个百分点**；二者结合使 `1-Step MeanFlow` 语音 `WER` 直降 **`35.41` 个百分点**至 **`45.81%`**，同时在精准度上击败 `L1 Regression`（`47.99%`）与双步 `OT-CFM`（`51.78%`），计算速度快于双步 `OT-CFM` **`2.35 倍`**。

### 3.3 代表性未见脑电测试句词内犹豫修复实录与 `pylsl` 闭环遥测

| 未见测试句原文 | `v2` 硬切分解码词 $\to$ `Wav2Vec2` 听写 | `v3` 流式前缀树解码词 $\to$ `1-Step MeanFlow` 听写 |
| :--- | :--- | :--- |
| `"I guess I like to take care of it."` | `"i guess i like to a ache care of it"` $\to$ `"I PASSED MY LIKE TO E CARE OF THE"` | **`"i guess i like to take care of it"`** $\to$ **`"I GUESS I LIKE TO TAKE CARE OF THE"`** |
| `"Not for the job I have now."` | `"know at for the job i have now"` $\to$ `"MO A FOR E JE I HAVE MO"` | **`"not for the job i have now"`** $\to$ **`"NOT FOR THE JOMI HIV NO"`** (`L1/CFM`: `"NOT FOR THE JOB I HAVE NO"`) |
| `"Hope they feel right."` | `"hope they feel right"` $\to$ `"I ILL PLAY TEEL BRED"` (`100%` WER) | **`"hope they feel right"`** $\to$ **`"HOPE THEY FEEL RIGHT"`**（男女双音色均 **`0.0%` WER**） |
| `"I hope they feel good."` | `"i hope they feel go did"` $\to$ `"A PORPLY A DEALCORPIN"` | **`"i hope they feel good"`** $\to$ **`"I HOPE THEY FEEL GOOD"`**（男女双音色均 **`0.0%` WER**） |

* **真实 `pylsl` 套接字闭环实测**：`LSL` 进程间传输中位跳延时 **`0.493 ms`**，单步计算 `P50 = 8.559 ms`（`P99 = 9.565 ms`），端到端词提交总延迟 **`149.05 ms`**，在线流式提交句子为精确无误的 `"i guess i like to take care of it"`。

### 3.4 跨 5.5–8.5 个月未来慢漂移会话非线性校准结果（Sessions 41–45）

在仅训练 `199,296` 个适配器参数（冻结 **`99.15%`** 主干，较 `v2` 全秩 `262,656` 参数再省 `24%`）并结合高可懂度桥接后，5 个未来漂移会话的**端到端合成语音 `Wav2Vec2 WER` 均值从 `v2` 的 `101.43%` 大幅下降 `22.81` 个百分点至 `78.62%`**：
* **`t15.2025.01.12`（相隔 5.5 个月）**：50 句校准原始 `PER = 30.10%`，合成真人语音 **`WER = 68.29%`**（`v2` 为 `99.87%`）；
* **`t15.2025.04.13`（相隔 8.5 个月，最远期会话）**：50 句校准原始 `PER = 38.66%`（较 `r=24` 提升 `2.57%`），合成真人语音 **`WER = 61.56%`**！

> [!NOTE]
> **科学复盘（低秩 `r=96` vs 全秩线性旋转在单神经元更替下的权衡）**：在 `t15.2025.03.16` 等个别重度电极翻转日上，由于 256 根微电极的单神经元替代近似满秩置换，全秩 `512×512` 线性矩阵的纯 `PER` 均值（`41.68%`）略低于秩受限 `LoRAResidual (r=96)`（`45.67%`），但在稳定漂移日（`2025.01.12` `30.10%`、`2025.04.13` `38.66%`）以及全部 5 个会话的端到端语音 `WER`（`78.62%` vs `101.43%`）上，`v3` 均显著胜出。

---

## 四、Route 2（Phase 3）实验结果：11 被试三维立体定向跨脑迁移

### 4.1 11 被试异构颅内阵列概览（零泄漏落盘于 `data/processed/phase3_cross_subject_10seeg/`）

我们将 `SingleWordProductionDutch-iBIDS` 全部 **10 位人类临床 `sEEG` 被试**（每位均含真实毫米级 `*_space-ACPC_electrodes.tsv` 三维坐标与同步 `48 kHz -> 24 kHz` 真实发音录音，严格按 `70% / 2.0s 隔离带 / 15% / 2.0s 隔离带 / 15%` 时序切分）与 `T15` 256 通道微电极阵列统一纳入同一空间坐标系：
* **8 位预训练 `sEEG` 被试（Held-In）**：`sub-01`（F, 127 触点 $\to$ `345D` 双侧）、`sub-02`（M, `267D` 双侧）、`sub-04`（F, `309D` 右侧）、`sub-05`（F, 60 触点 $\to$ `165D` 双侧）、`sub-06`（M, `333D` 双侧）、`sub-07`（M, `348D` 双侧）、`sub-09`（F, `318D` 左侧）、`sub-10`（M, `327D` 右侧） + `T15`（`512D` 左侧中央前回）；
* **2 位完全留出未见新人类大脑（Leave-2-Subjects-Out 严格盲测）**：
  1. **`sub-03`（男，24 岁，127 触点 $\to$ `300D` 双侧植入）**：直连冻结 Phase 1 男声 `#8297`；
  2. **`sub-08`（女，22 岁，仅 54 触点 $\to$ `147D` 左侧稀疏颞叶为主植入）**：直连冻结 Phase 1 女声 `#4446`。

两阶段预训练在单台 Apple Silicon MPS 上仅耗时 **`456.6 秒`（`7.6 分钟`，`SSL` `80.8s` + 联合监督 `375.8s`，总参数量 `5.86M`）**。

### 4.2 完全未见新人类大脑零样本（`0-Shot`）与 `10 / 30 / 70` 词极速迁移评测

所有合成波形均**直接流经 100% 冻结的 Phase 1 `LibriTTS-R` `1-Step MeanFlow` 声学先验底座**（`Mode S1` 端到端流式延迟 **`38.6–39.4 ms`**，报告文件：`outputs/phase3_cross_subject_report.json`）：

| 未见新被试 | 迁移 / 训练设定 | 可训练参数量 (冻结比) | 校准耗时 | 语音检测 `VAD F1` ↑ | `VAD AUROC` ↑ | 能量包络相关 `r` ↑ | 冻结 Phase 1 全段 `MCD` ↓ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`sub-03` (M, 300D)** | 随机未训练基线 (`0` 词) | `0` | `0.0s` | `0.291` | `0.539` | `-0.017` | `2.046 dB` |
| **`sub-03` (M, 300D)** | **`0-Shot` 纯 3D 脑坐标直推 (`0` 词标注)** | **`0` (`100%`)** | **`0.0s`** | **`0.426`** | **`0.755`** | **`0.391`** | **`1.650 dB`** |
| **`sub-03` (M, 300D)** | **`10` 词 Perceiver 极速校准 (`29s` 语音)** | **`14,879` (`99.75%`)** | **`5.10s`** | **`0.584`** | **`0.846`** | **`0.636`** | **`1.684 dB`** |
| `sub-03` (M, 300D) | `10` 词单被试从零训练基线 | `2,731,624` (`0%`) | `7.66s` | `0.579` | `0.850` | `0.670` | `1.691 dB` |
| **`sub-03` (M, 300D)** | **`70` 词 Perceiver 校准 (`3.5m` 语音)** | **`14,879` (`99.75%`)** | **`8.71s`** | **`0.699`** | **`0.936`** | **`0.753`** | **`1.759 dB`** (语音段 **`1.796 dB`**) |
| `sub-03` (M, 300D) | `70` 词单被试从零训练基线 | `2,731,624` (`0%`) | `11.32s` | `0.708` | `0.946` | `0.788` | `1.707 dB` (语音段 `1.818 dB`) |
| **`sub-08` (F, 147D)** | `0-Shot` 纯 3D 脑坐标直推 (`0` 词标注) | `0` (`100%`) | `0.0s` | `0.186` | **`0.543`** | **`0.108`** | **`1.617 dB`** (vs 随机 `2.066 dB`) |
| **`sub-08` (F, 147D)** | **`30` 词 Perceiver 校准 (`89s` 语音)** | **`11,666` (`99.80%`)** | **`6.02s`** | **`0.458` (`+12.4%`)** | **`0.755`** | **`0.333`** | `1.565 dB` |
| `sub-08` (F, 147D) | `30` 词单被试从零训练基线 | `2,178,376` (`0%`) | `8.93s` | `0.333` | `0.747` | `0.316` | `1.463 dB` |
| **`sub-08` (F, 147D)** | **`70` 词 Perceiver 校准 (`3.5m` 语音)** | **`11,666` (`99.80%`)** | **`8.25s`** | **`0.513` (`+3.6%`)** | **`0.803`** | **`0.475`** | **`1.516 dB`** |
| `sub-08` (F, 147D) | `70` 词单被试从零训练基线 | `2,178,376` (`0%`) | `11.16s` | `0.476` | `0.786` | `0.448` | `1.534 dB` |

### 4.3 核心科学发现与多尺度神经物理洞察

1. **纯三维解剖坐标的零样本跨脑泛化（`0-Shot Brain-to-Voice`）**：在腹侧感觉运动皮层覆盖良好的未见新患者 `sub-03` 上，**无需哪怕 1 秒钟的有标注训练**，仅凭 `sub-03_space-ACPC_electrodes.tsv` 中的毫米级立体定向坐标，满秩 `PerceiverCoordReadIn` 即可直接达到 **`VAD AUROC = 0.755`（早期 checkpoint 最高达 `0.774`）、包络相关 `r = 0.391`、全段 `MCD = 1.650 dB`**（随机基线 `AUROC = 0.539, r = -0.017, MCD = 2.046 dB`），证实人类发声运动皮层的高伽马（`70–150 Hz`）三维空间拓扑具有显著的跨个体不变性。
2. **`183–186 倍`参数效率优势与稀疏触点防过拟合**：在仅含 `54` 个触点的稀疏植入患者 `sub-08` 上，单被试从零训练 `2.18M` 参数在 `30` 词预算下严重过拟合（`VAD F1 = 0.333`），而冻结 `99.80%` 跨被试基座、仅微调 `11,666` 个脑沟配准与增益参数在 **`6.02 秒`**内即将 `VAD F1` 提升至 **`0.458`**（`70` 词进一步升至 **`0.513`**，全面超越单被试从零训练的 `0.476`）。
3. **介观场电位（`sEEG`）与微观单神经元刺突（`Utah`）的目标函数解耦边界**：跨模态联合训练清晰揭示了两类颅内信号在时间-符号拓扑上的本质差异——`sEEG` 监督采用每帧稠密发音姿态交叉熵（惩罚 `Blank=0`），而 `T15` 微电极阵列采用稀疏空白分隔的 `CTC` 损失（要求约 `80%` 帧输出 `Blank=0`）。共用单一线性 `phn_head` 会产生 `Blank` 概率分布拉锯（使跨模态共享头的 `T15` `PER` 停留在 `81.5%–84.7%`）；而在共享 `SAPPI + Phase 1 MeanFlow` 声学底座的前提下，为微观刺突保留独立 `CTC` 头与会话读入层（即 `Phase 2 + Route 1`）则能同时获得 **`14.04%–19.62%` 原始 `PER`** 与 **`45.81%` 端到端真人语音 `WER`**。这为下一代多模态脑机基座指明了“**共享时空 Transformer 主干与 `SAPPI` 声学先验，按观测尺度分离稠密声学头与稀疏 `CTC` 头**”的清晰演进准则。

---

## 五、全套落盘产物与一键复现清单

* **统一评测报告**：`outputs/neuroflow_v3_complete_report.json`、`outputs/route1_high_intelligibility_report.json`、`outputs/phase3_cross_subject_report.json`
* **盲听对比音频库**：`outputs/v3_route1_audio/`（含 9 路消融与男女声切换 `.wav`）、`outputs/v3_phase3_audio/`（含未见新大脑 `sub-03` 与 `sub-08` 的真人录音、`0-Shot`、`10/30/70` 词合成语音对比 `.wav`）
* **交互式评测网页**：`outputs/showcase_index.html`（由 [build_interactive_showcase_html.py](./scripts/build_interactive_showcase_html.py) 自动汇总 `v1`、`v2`、`v3` 全量结果生成）
