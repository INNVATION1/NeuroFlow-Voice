# NeuroFlow-Voice 系统架构设计说明书（v1.0）
## —— 多头因果神经编码 × 少步/一步帧级因果条件流匹配（Vocos Mel & Kyutai Mimi 双空间）实时脑机语音合成系统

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

## 四、工程与合规护栏（Guardrails）
1. **严格零未来泄露单测**：固定随机噪声种子 $\mathbf{x}_0$，任意篡改 $t+1 \dots T$ 的输入神经帧，断言 $0 \dots t$ 帧的前端隐状态、音素概率、流匹配声学输出逐元素误差严格为 `0.0`。
2. **严格顺时序切分**：所有归一化器、Mimi 正交投影矩阵、音素时长对齐模型均严格仅在顺时序 `train` 集拟合，`val` 与 `heldout_test` 零统计量泄露。
3. **零隐私路径泄露**：全仓使用 `pathlib.Path` 相对解析，通过 `scripts/verify_project.py` 独立仓与主仓双重门禁校验。
