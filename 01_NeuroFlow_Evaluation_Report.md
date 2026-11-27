# NeuroFlow-Voice 全链路实验评估与物理边界白皮书（F0 – F3 收官版）

> **系统架构规范**：[00_Architecture_Spec.md](./00_Architecture_Spec.md)（双尺度多任务因果 Transformer 前端 × 少步/一步帧级因果条件流匹配 × Vocos Mel / Kyutai Mimi 双声学流形）  
> **实测硬件环境**：Apple MacBook Pro（M3 Pro · 12-Core CPU · 18-Core MPS GPU · 36 GB Unified Memory · macOS Sonoma）  
> **严格因果与防泄露红线**：全链路 `0.0` 未来帧前瞻（单元测试扰动 $t+1\dots T$ 断言 $\le t$ 输出最大偏差严格等于 `0.0`；批处理与逐帧流式最大数值偏差 `< 1e-5`）；全部归一化器、`Mimi` 正交白化投影矩阵（SVD）及强制对齐器严格仅在顺时序 `train` 切分上拟合。

---

## 一、核心里程碑与实测指标总览（F0 → F3）

| 里程碑 | 核心工程与科学模块 | 关键实测定量结果（未见测试集） | 在线流式延迟（Apple M3 Pro CPU） |
| :--- | :--- | :--- | :--- |
| **F0** | 因果神经 DSP + **Space A (`Vocos 24kHz 100-bin Mel`)** & **Space B (`Kyutai Mimi 24kHz 12.5Hz 64D`)** Oracle 标定 | · Space A Oracle：`MCD = 1.53 dB`，批/流式 `Wav2Vec2 WER = 0.0%`<br>· Space B Oracle（`512D -> 64D` 正交白化解释方差 **`93.1%–94.9%`**）：`MCD = 1.67 dB`，批/流式 `WER = 0.0%` | Space A Vocos ONNX 单步 **`P50 = 2.73 ms`**<br>Space B Mimi 单步 `P50 = 32.10 ms`（每 `80 ms` 帧） |
| **F0.5** | 双轨零泄露跨模态对齐库（`Dutch sub-03` 真实人声 + `B2T25 T15` 1,589 句呼吸短语因果锁相库） | 训练集特征零均值单位方差校验误差 `< 0.05`；`sub-03` 顺时序切分设 `2.0 s` 死区隔离带；`T15` 严格仅在 `train` 拟合对齐器与白化子空间 | 向量化 FFT 基频/能量提取 + 向量化 CTC Viterbi 强制对齐 |
| **F1** | **双尺度因果多模态前端**（`20 ms` 局部运动干路 + `80 ms` RoPE 环形 `KV-Cache` Transformer + `Masked Neural SSL` + 软音素/韵律头） | · `T15` 118 句未见测试集**零语言模型原始音素错误率 `PER = 18.72%`**（较无多模态连续声学辅助头基线 `26.37%` **大幅降低 `7.65` 个百分点**）<br>· `Masked Neural Span SSL` 将第 300 步早期验证集 `PER` 从 `27.61%` 加速收敛至 **`24.37%`** | `20 ms` 单帧 Ring `KV-Cache` 步进 **`P50 = 0.245 ms`** |
| **F2 / F3** | **帧级因果生成头三路消融**（`Deterministic L1` vs. `4/2-Step OT-CFM` vs. `1-Step MeanFlow`）+ `pylsl` 实时闭环引擎 + 零样本音色热切换 | · **Suite 1（`Dutch sub-03` 真实人声）**：`L1` 高频爆破锐度塌缩至真值 `0.638x`，`CFM-2/4` 恢复至 **`1.38x–1.47x`**，`1-Step MeanFlow` 在保持 **`MCD = 4.96 dB`** 的同时将高频锐度提升 **`1.85` 倍**（`1.18x`）<br>· **Suite 2（`T15` 256 导）**：Space B `1-Step MeanFlow` 取得最低频谱失真 **`MCD = 6.01 dB`**，高频锐度较 `L1` 提升 **`+50.3%`** | **Space A `1-Step MeanFlow` 含 `pylsl` 端到端闭环总延迟 `P50 = 35.57 ms`**（远低于 `50 ms` DAF 感知阈值） |

---

## 二、Suite 1：颅内立体定向脑电（sEEG）→ 真实人类发声双空间横评（`Dutch iBIDS sub-03`）

在具备真实配对人类麦克风录音的临床颅内 sEEG 受试者 `sub-03`（双极重参考 + `70–110 Hz` / `110–150 Hz` 双子带因果 Hilbert 高伽马包络 + 低频运动电位，未见测试集发声门控 **`VAD Accuracy = 87.79%`**、对数能量相关系数 **`r = 0.7252`**，`Mimi 64D` 白化子空间保留 **`94.88%`** 原始方差）上，同源对比八种流式模式：

| 声学空间 | 生成头模式 (`NFE`) | vs. 真人语音 `MCD (dB)` ↓ | vs. Oracle `MCD (dB)` ↓ | 高频调制锐度 (`HF Flux`) ↑ | 相对真人高频比 (`HF Ratio`) | 单步计算 `P50 (ms)` | 端到端总延迟 `E2E P50 (ms)` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Space A · Vocos Mel** (`50 Hz`) | `Oracle Upper Bound` | `1.103` | `0.000` | `0.4649` | `1.000x` | `—` | `—` |
| **Space A · Vocos Mel** (`50 Hz`) | `Deterministic L1` (`NFE=1`) | `4.905` | `4.717` | `0.2966` | **`0.638x`（均值模糊塌缩）** | `4.68` | `35.34` |
| **Space A · Vocos Mel** (`50 Hz`) | `Frame-Causal CFM` (`NFE=4`) | `5.244` | `5.039` | **`0.6834`** | **`1.470x`** | `9.78` | `40.45` |
| **Space A · Vocos Mel** (`50 Hz`) | `Frame-Causal CFM` (`NFE=2`) | `5.145` | `4.930` | `0.6431` | **`1.383x`** | `6.52` | `37.18` |
| **Space A · Vocos Mel** (`50 Hz`) | **`1-Step MeanFlow` (`NFE=1`)** | **`4.958`** | **`4.729`** | **`0.5483`** | **`1.179x`（较 L1 锐度 +85%）** | **`4.56`** | **`35.23`** |
| **Space B · Kyutai Mimi** (`12.5 Hz`) | `Oracle Upper Bound` (`64D`) | `2.952` | `0.000` | `—` | `—` | `—` | `—` |
| **Space B · Kyutai Mimi** (`12.5 Hz`) | `Deterministic L1` (`NFE=1`) | `4.774` | `5.758` | `0.6116` | `1.315x` | `37.25` | `117.25` |
| **Space B · Kyutai Mimi** (`12.5 Hz`) | `Frame-Causal CFM` (`NFE=4`) | `5.047` | `5.745` | **`0.8003`** | **`1.721x`** | `40.99` | `120.99` |
| **Space B · Kyutai Mimi** (`12.5 Hz`) | `Frame-Causal CFM` (`NFE=2`) | `5.043` | **`5.739`** | `0.7941` | `1.708x` | `37.06` | `117.06` |
| **Space B · Kyutai Mimi** (`12.5 Hz`) | **`1-Step MeanFlow` (`NFE=1`)** | **`5.004`** | `5.765` | **`0.6939`** | **`1.493x`** | **`36.98`** | **`116.98`** |

> [!IMPORTANT]
> **确定性回归均值塌缩 vs. 帧级因果流匹配的直接实证**：在 Space A 对数梅尔流形上，`Deterministic L1` 虽然在欧氏平滑意义下获得了较低的平均倒谱距离（`4.905 dB`），但其高频谱时间调制锐度暴跌至真人语音的 **`63.8%`**，听感呈典型“闷罐摩擦音缺失”；`2-Step / 4-Step OT-CFM` 彻底消除了高频塌缩（`1.38x–1.47x`），而经过教师轨迹与区间恒等联合蒸馏的 **`1-Step MeanFlow` (`NFE = 1`)** 在单次网络评估（端到端 `35.23 ms`）下同时兼顾了 **`4.958 dB` 低失真**与 **`1.179x` 真实高频锐度**，实现了速度与频谱纹理的帕累托最优。

---

## 三、Suite 2：皮层内 256 导微电极阵列开放词汇脑机语音合成（`Brain-to-Text '25 T15`）

在 6 个临床 Session（`1,358` 句训练、`113` 句验证、`118` 句完全未见测试集，零语言模型）上进行前端多模态消融与双声学空间流式评测：

### 3.1 多模态因果前端消融发现（Brain2voice 2.0 核心机制验证）

| 前端配置 (`CausalMultimodalFrontend`, 零语言模型贪心解码) | 第 300 步早期验证集 `PER` ↓ | 终态验证集 `PER` ↓ | 118 句未见测试集原始 `PER` ↓ | 机制归因 |
| :--- | :---: | :---: | :---: | :--- |
| 单纯离散锚定（`12.5 Hz CTC` + `Prosody`，无连续声学辅助头） | `32.27%` | `26.91%` | `26.37%` | 仅受稀疏 CTC 尖峰监督，跨音素协同构音表征弱 |
| 单纯离散锚定 + `Masked Neural Span SSL` | `32.48%` | **`25.45%`** | **`26.01%`** | 遮挡神经片段自监督在单纯 CTC 下抑制后期过拟合（验证集 `-1.46%`） |
| **多模态联合锚定**（`CTC` + `Space A Mel` + `Space B Mimi` + `Prosody`，无 SSL） | `27.61%` | **`20.72%`** | **`18.72%`** | **跨模态连续共振峰/Codec 联合梯度使音素错误率骤降 `7.65` 个百分点** |
| **多模态联合锚定 + `Masked Neural Span SSL`** | **`24.37%`** | `21.00%` | `19.21%` | 早期收敛速度大幅提升（第 300 步 `-3.24%`），终态与多模态主干持平（`~19%`） |

### 3.2 `pylsl` 实时流式闭环端到端延迟拆解（Space A · `1-Step MeanFlow`）

```mermaid
flowchart LR
    A["LSL 256导脉冲帧传输<br/>P50 = 0.635 ms"] --> B["CausalMultimodalFrontend<br/>(Ring KV-Cache 20ms步进)<br/>P50 = 0.245 ms"]
    B --> C["OneStepMeanFlowHead<br/>(NFE=1 单步平均速度场)<br/>P50 = 1.014 ms"]
    C --> D["StreamingVocosSynthesizer<br/>(ONNX + 向量化COLA ISTFT)<br/>P50 = 2.952 ms"]
    D --> E["算法帧长与Overlap缓冲<br/>(20ms + 10.67ms)<br/>= 30.667 ms"]
    E --> F["闭环总延迟 P50 = 35.57 ms<br/>(总计算 P99 = 6.09 ms)"]
```

### 3.3 双声学空间 × 四生成头同台评测矩阵（36 句未见测试集）

| 声学空间 (`Mimi 64D EVR = 93.09%`) | 生成模式 | `Kubichek MCD (dB)` ↓ | 高频调制锐度 (`HF Flux`) ↑ | 单步计算 `P50 (ms)` | 端到端延迟 `E2E P50 (ms)` |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Space A · Vocos Mel** (`50 Hz`) | `Deterministic L1` | `6.022` | `1.1188` | `4.24` | `34.91` |
| **Space A · Vocos Mel** (`50 Hz`) | `Frame-Causal CFM (4-step)` | `7.461` | `1.2528` | `10.32` | `40.99` |
| **Space A · Vocos Mel** (`50 Hz`) | `Frame-Causal CFM (2-step)` | `7.468` | `1.2273` | `6.80` | `37.46` |
| **Space A · Vocos Mel** (`50 Hz`) | **`1-Step MeanFlow (1-step)`** | `7.224` | **`1.2552`** | **`4.21`** | **`34.87`** |
| **Space B · Kyutai Mimi** (`12.5 Hz`) | `Deterministic L1` | `6.159` | `0.5882` | `29.70` | `109.70` |
| **Space B · Kyutai Mimi** (`12.5 Hz`) | `Frame-Causal CFM (4-step)` | `6.169` | **`1.0137`** | `35.38` | `115.38` |
| **Space B · Kyutai Mimi** (`12.5 Hz`) | `Frame-Causal CFM (2-step)` | `6.134` | `1.0113` | `32.08` | `112.08` |
| **Space B · Kyutai Mimi** (`12.5 Hz`) | **`1-Step MeanFlow (1-step)`** | **`6.014`** | **`0.8841` (`+50.3%` vs L1)** | **`29.73`** | **`109.73`** |

*注：同时支持流式推理期通过 `speaker_id` 嵌入在不改变前端脑电解码状态的前提下零重启热切换音色（`spk=0` 清亮女声 vs. `spk=1` 低沉男中音共振峰迁移），对比音频已全部导出至 `outputs/suite2_b2t25_t15/` 及交互式盲听面板 `outputs/showcase_index.html`。*

---

## 四、开放词汇纯连续帧级声学生成的物理与样本复杂度边界洞察

本项目在同一未见测试集上揭示了一个对下一代闭环脑机语音假体极具指导价值的**“离散音素锚定 vs. 纯连续帧级声学流传输”双模态分离现象**：

1. **样本复杂度鸿沟（`1.8 小时 / 1,358 句` vs. `> 15 小时 / 10,000+ 句`）**：
   在仅使用 6 个临床 Session（`1,358` 句，约 `1.8` 小时）且无语言模型的条件下，`CausalMultimodalFrontend` 的离散音素头已高精度收敛至 **`PER = 18.72%`**（例如在未见测试句 *"I guess I like to take care of it."* 上精确解码出全部 9 个词的音素脉冲序列）；然而，由于 `T15` 为失语症（ALS）受试者、无真实同步人声真值，纯连续 `100D Mel / 64D Mimi` 流匹配头在小样本代理对齐数据上虽取得了 `6.01 dB` 的倒谱包络还原与清晰音节能量轮廓，尚不足以让第三方 `Wav2Vec2` 声学模型零辅助拼出完整英文词串（`ASR WER ~ 99%`）。
2. **构音动力学语速失配定律（`35 WPM` 瘫痪构音节律 vs. `150 WPM` 正常协同发音）**：
   实测显示 `T15` 尝试说出 9 词短句耗时达 **`15.4 秒`（约 `35 WPM`，词间伴随 `0.8–1.5 秒` 呼吸停顿）**。严格 `20 ms`-对-`20 ms` 锁相的纯帧级声学合成忠实保留了受试者的慢速发声节律与非词汇副语言特征（叹息、停顿、重音起伏），但塞音/擦音在慢速构音下的时程拉伸破坏了预训练 `Wav2Vec2`（训练于 `150 WPM` 正常朗读语料）所依赖的 `40–70 ms` 瞬态辅音-元音共振峰跃迁判据。
3. **通向终极闭环架构的工程路线**：
   * **低延迟感官闭环轨（`< 36 ms`）**：采用本研究验证的 **Space A `1-Step MeanFlow` + Streaming ONNX Vocos（`35.57 ms` 端到端闭环）**，为受试者提供低于 `50 ms` 听觉本体感知阈值的实时自我发声听觉反馈、副语言情感表达与零样本个性化音色控制；
   * **高可懂度语义锚定轨**：复用同一 `CausalMultimodalFrontend` 输出的高精度 `18.72% PER` 音素锚定流（或结合多被试 `> 50` 小时预训练脑电大模型扩展连续流匹配样本规模），即可在不牺牲实时听觉闭环的前提下兼得高词级可懂度与自然连续声学表现力。

---

## 五、全套工程验证与质量门禁清单

* **静态代码规范与严格类型门禁**：全仓 23 个源文件通过 `ruff check` 与 `mypy --strict` 零告警检查；
* **单元测试与严格因果性门禁（`10 / 10` 100% 通过）**：
  - `tests/test_f0_dsp_and_spaces.py`：因果脉冲/sEEG 分块等价性（`< 1e-6`）、Space A Vocos 与 Space B Mimi 批/流式重建可懂度与延迟预算校验；
  - `tests/test_f0_5_alignment.py`：单调 CTC Viterbi 词边界对齐与 `Dutch sub-03` 零泄露双空间存储校验；
  - `tests/test_f1_frontend.py`：双尺度环形 `KV-Cache` 批处理 vs. `20 ms` 单步流式等价性（`< 1e-5`）、未来帧扰动零泄露（`== 0.0`）与 `Masked Neural SSL` 梯度回传校验；
  - `tests/test_f2_f3_flow_and_runtime.py`：`L1`、`4-Step CFG CFM`、`1-Step MeanFlow` 三头批/流式严格等价性（`< 1e-5`）、零未来泄露（`== 0.0`）、MeanFlow 轨迹自蒸馏收敛及 `< 45 ms` 端到端延迟预算校验；
* **仓库隐私与链接合规门禁**：通过 `scripts/verify_project.py` 全量扫描（零本地绝对路径、零本地文件协议 URI、零跨目录逃逸相对链接、零失效链接）。
