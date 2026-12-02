# NeuroFlow-Voice v4 技术白皮书：`T15 Brain-to-Voice 2025`（`10 ms`）三模态因果编码 × 零步恒等密集流匹配（`PriorAnchoredDenseMeanFlow`）

> **相关文档索引**：
> * 架构数学规范：[00_Architecture_Spec.md](./00_Architecture_Spec.md)
> * 第一代基线评估报告（`v1 · F0–F3`）：[01_NeuroFlow_Evaluation_Report.md](./01_NeuroFlow_Evaluation_Report.md)
> * 第二代纵向与声学先验报告（`v2 · F4–F6`）：[02_Longitudinal_And_AudioPrior_Report.md](./02_Longitudinal_And_AudioPrior_Report.md)
> * 第三代高懂度桥接与 11 被试跨脑基座报告（`v3 · Route 1 + Phase 3`）：[03_CrossSubject_And_HighIntelligibility_Report.md](./03_CrossSubject_And_HighIntelligibility_Report.md)
> * 项目快速上手指南：[README.md](./README.md)
> * 🔊 **在线实测音频试听页（`utt00–utt04` 原文对照 × 三轨对比）**：[NeuroFlow-Voice Live Audio Demo](https://innvation1.github.io/NeuroFlow-Voice/#v4-audio-demo)

---

## 一、立项动机：打通 `Option A` 真人先验与 `Option B` 密集脑电声学表征

在 `v1`–`v3` 演进中，我们观察到两类路线之间存在结构性权衡：
* **`v1`（直接神经流匹配）**：从神经信号直接回归声学流形，保留细微副语言/音高动态，但受限于单被试配对语料规模，音色保真度与泛化受限；
* **`v2 / v3`（被试无关 `45D SAPPI` + 永久冻结 `LibriTTS-R` 40 说话人 `1-Step MeanFlow`）**：以极低延迟（`Mode S1 38.16 ms`）和高自然度真人音色完成跨年漂移校准与跨脑迁移，但在 `Mode S1` 帧同步轨上受限于 `80 ms` 音素块阶梯与窄 `45D` 瓶颈，难以传递 `10 ms` 级清辅音爆破与连续喉部声学纹理。

在 **`NeuroFlow-Voice v4`**（Milestones `F8–F11`）中，我们将架构直接扩展至 *Nature 2025* 公开的 **`T15 Brain-to-Voice 2025`** 高时间分辨率语音神经数据集（`100 Hz / 10 ms`、Dryad `10.5061/dryad.2280gb64f`），提出两项核心创新：
1. **三时钟多任务 `TriModalB2VFrontend`**（[`trimodal_frontend.py`](./src/neuroflow/v4_b2v/trimodal_frontend.py)）：在严格 `0.0 ms` 未来前瞻约束下，沿 `100 Hz (10 ms) -> 50 Hz (20 ms) -> 12.5 Hz (80 ms)` 锁相三时钟同时联合监督四项 *Brain2voice 2.0* 目标——`100 Hz / 50 Hz` `20D` LPCNet 声学轨迹（辅音共振峰 `4:10` 加权 `+1.5×`）、`50 Hz` `4 × 256` 离散残差向量量化（[`LPCNetRVQTokenizer`](./src/neuroflow/v4_b2v/rvq_tokenizer.py) + 可微软码本期望嵌入）、`12.5 Hz CTC + 50 Hz` 帧级音素细化头，以及 `12.5 Hz` `Masked Neural Span SSL`；
2. **零步位级恒等密集残差流匹配 `PriorAnchoredDenseMeanFlow`**（[`dense_prior_meanflow.py`](./src/neuroflow/v4_b2v/dense_prior_meanflow.py)）：将已预训练的 Phase 1 `LibriTTS-R` 40 说话人 `1-Step MeanFlow` / `OT-CFM` 条件投影矩阵从 `45D` 扩展至 `45 + 128D`，前 `45` 列 `100%` 拷贝原冻结真人先验权重，后 `128` 列经严格因果 `CausalDensePreEncoder` 零初始化——**微调第 0 步对任意密集神经输入与 Phase 1 40 说话人先验保持位级一致（`max_abs_diff < 1e-6`）**，微调后在保留零重训男女音色热切换的同时注入 `20 ms` 密集协同构音线索；
3. **全静态单步 CPU `ONNX Runtime` 闭环导出**（[`onnx_export.py`](./src/neuroflow/v4_b2v/onnx_export.py)）：将 `TriModalB2VFrontend` 拆分为 `v4_frontend_fast_50hz.onnx`（每 `20 ms` 执行）与固定容量环形 `KV-Cache` 图 `v4_frontend_patch_12_5hz.onnx`（每 `80 ms` 执行），联合 `v4_dense_meanflow_1step.onnx` 实现 `< 1e-5` 数值等价与 **`32.17 ms`** 端到端闭环中位延迟。

---

## 二、实验设置与零泄露切分（`T15 Brain-to-Voice 2025` 全量 37 Session）

所有实验运行于 **NVIDIA CUDA GPU（Colab GPU 实测）**，入口脚本为 [`scripts/run_v4_b2voice25_meanflow.py`](./scripts/run_v4_b2voice25_meanflow.py)（底层流水线见 [`train_v4_pipeline.py`](./src/neuroflow/v4_b2v/train_v4_pipeline.py)）：

| 数据集与切分项 | 规模与规范 | 防泄露保证 |
| :--- | :--- | :--- |
| **训练会话（`36` Sessions）** | `t15_day025` – `t15_day193`（官方 `21` 组会话读入层），按顺时序切分为 **`7,196` train / `494` val / `494` test** | 每 Session 严格顺时序切分；全部标准化器与 `LPCNetRVQTokenizer` 100% 仅在 `train` 拟合，零 Pickle `open_memmap` 存储 |
| **完全未见留出日（`1` Session）** | **`t15_day195`（`305` 条未见测试试次）** | 全程不参与 Stage 1 / Stage 2 预训练，专用于 `0 / 10 / 25 / 50` 试次极速漂移校准评估 |
| **声调与副语言对照集** | `t15_control_experiment`（`t15_day482_block00..05`，共 `6` 个 Block × `24` 试次 = `144` 试次） | 独立盘点并保留用于后续韵律/重音控制扩展评估 |
| **模型规模与训练耗时（CUDA）** | Stage 1：`8` 层 `d_model=512, n_heads=8` `TriModalB2VFrontend`（`2,803.8 s`）；Stage 2：`OT-CFM` 教师（末步损失 `0.6629`）$\to$ `PriorAnchoredDenseMeanFlow`（末步损失 `0.2488`，合计 `1,357.01 s`） | 仅以公开 `LibriTTS-R` Phase 1 先验初始化流头，测试集与 `t15_day195` 零统计量泄露 |

---

## 三、核心实测结果总表

### 3.1 Stage 1 三模态神经前端性能（`494` 条未见测试试次）

| 评估指标 | 实测值 | 物理与声学含义 |
| :--- | :---: | :--- |
| **Raw `PER`（全帧音素错误率）** | **`14.27%`** | 零语言模型、纯因果 CTC 音素解码错误率 |
| **Speech-Only `PER`（纯语音段）** | **`18.41%`** | 剔除静音段后的纯发声段音素错误率 |
| **`20D` LPCNet 总体相关性 (`lpc20_r`)** | **`0.4790`** | `10 ms` 连续 Bark 倒谱 + 基频轨迹重建相关性 |
| **高频辅音共振峰相关性 (`lpc_hf_r`)** | **`0.4192`** | 决定清辅音清晰度的 `4:10` 高频倒谱维度相关性 |
| **连续音高相关性 (`pitch_r`)** | **`0.7156`** | `10 ms` 神经解码连续基频轮廓与真实发声高度同步 |
| **清浊音门控相关性 (`voicing_r`)** | **`0.8117`** | 声带周期性/清浊音切换实现极高保真追踪 |

### 3.2 `Mode S1-Dense`（纯静态 ONNX `< 35 ms`）vs. `Mode S2-v4`（词束 LM + 真人音色）

| 运行模式 | 延迟 / 吞吐实测 | 文本 `WER` | 端到端语音 `Wav2Vec2 WER` | 声学保真指标 |
| :--- | :--- | :---: | :---: | :--- |
| **`Mode S1-Dense`（静态 ONNX 帧同步）** | 单步计算 **`P50 = 12.17 ms`** / `P99 = 22.77 ms`<br>端到端估算 **`P50 = 32.17 ms`** | —（无词表/无 LM） | `95.81%` *(见下方诚实性剖析)* | `MCD_prior = 1.995 dB`<br>`HF Flux = 0.2735` |
| **`Mode S2-v4`（流式前缀树束 LM · 真人女声 `#4446`）** | 词边界自然语速轨 | **`8.18%`** | **`35.71%`** | 零重训复用冻结 40 说话人 `1-Step MeanFlow` |
| **`Mode S2-v4`（流式前缀树束 LM · 真人男声 `#8297`）** | 词边界自然语速轨 | **`8.18%`** | **`26.64%`** | 零重训热切换真人男声，较 `v3`（`49.73%`）再降 **`23.09` pts** |

> **科学诚实性剖析（为何 `Mode S1-Dense` 与 `Mode S2-v4` 出现可懂度分化？）**：
> 1. **`Mode S2-v4` 的跃升**：借助 `100 Hz` 三模态监督得到的强音素后验（`Raw PER 14.27%`）与流式词级束搜索，提交文本错误率压缩至 **`8.18%`**，直驱冻结真人 `1-Step MeanFlow` 后端到端真人语音 `Wav2Vec2 WER` 在男声上达 **`26.64%`**（女声 **`35.71%`**），大幅刷新 `v3` 纪录（`45.81% / 49.73%`）。
> 2. **`Mode S1-Dense` 的现存边界**：虽然 `Mode S1-Dense` 达成了 **`32.17 ms`** 超低延迟与 **`1.995 dB`** 对先验梅尔谱的紧贴合，但在零词典、纯逐帧密集残差注入下，连续语音 `Wav2Vec2 WER` 仍高达 **`95.81%`**（例如 `"What do you tell my nurse?"` 声学直出被识别为 `"WELL O YOU ELL MI MERERS"`，保留了音节节奏与元音轮廓，但快速辅音清晰度仍明显弱于 `Mode S2-v4`）。后续优化方向包括：在 Stage 2 中引入更强的辅音段对比/ASR 感知损失、以及探索流式词内局部回溯重合成。
> 3. **官方 Keras `.h5` 对照说明**：当前评估环境中未安装 `keras`，脚本按设计安全跳过官方 *Nature 2025* `.h5` 权重对照（`available: false`），安装 `keras` 后可直接在同一留出日上完成同台评测。

### 3.3 未见测试句端到端识别样例对比（来自实测 JSON）

| 真值句子 (`Ground Truth`) | `Mode S2-v4` 流式解码词 | `Mode S2-v4` 合成女声 `Wav2Vec2 ASR` | `Mode S1-Dense` 32 ms 帧同步 `ASR` |
| :--- | :--- | :--- | :--- |
| `My nurse is not good.` | `my nurse is not good` | `MATNURSE IS NOT GOOD` | `I NURSE IS A DO` |
| `Closer please.` | `classes please` | `PLASIS PLEASE` | `AH SE ALI` |
| `Tell my family I am not comfortable.` | `tell my family i am not comfortable` | `KILL MY FAMILY I AM NOT COMFORTABLE` | `T A TO A AM NO O O` |
| `You feel good.` | `you feel good` | `YOU FEEL A GOOD` | `YE PFAEL PO` |
| `What do you tell my nurse?` | `what do you tell my nurse` | **`WHAT DO YOU TELL MY NURSE`** (`0.0% WER`) | `WELL O YOU ELL MI MERERS` |

### 3.4 完全未见留出日 `t15_day195`（`305` 条试次）极速漂移校准曲线

| 校准预算与策略 | 校准墙钟耗时 | Raw `PER` | Speech `PER` | `lpc20_r` | `lpc_hf_r` | `pitch_r` | `voicing_r` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`adjacent_day193`（邻近会话直推 · `0` 句）** | `0.00 s` | `14.92%` | `20.04%` | **`0.4222`** | **`0.3582`** | **`0.6869`** | **`0.7451`** |
| **`0-shot`（未校准初始读入 · `0` 句）** | `0.00 s` | `15.62%` | `20.77%` | `0.3901` | `0.3289` | `0.6407` | `0.6991` |
| **`10` 句极速校准** | `6.05 s` | `15.00%` | `20.07%` | `0.3856` | `0.3270` | `0.6342` | `0.6879` |
| **`25` 句极速校准（推荐甜点）** | **`13.69 s`** | **`14.07%`** | **`18.76%`** | `0.4018` | `0.3422` | `0.6431` | `0.7236` |
| **`50` 句校准** | `20.32 s` | **`14.07%`** | `18.91%` | `0.3976` | `0.3305` | `0.6548` | `0.7181` |

* **结论**：在完全未见的 `t15_day195`（`305` 条试次）上，仅用 **`25` 句（CUDA 耗时 `13.69 s`）** 即可把 `Raw PER` 从 `15.62%` 压至 **`14.07%`**（超越邻近日直推的 `14.92%`，并追平训练集同分布测试表现 `14.27%`）；而直接复用邻近会话读入层（`adjacent_day193_0_shot`）在零校准成本下即能保持 `0.6869` 基频相关性与 `0.7451` 清浊音相关性。

---

## 四、Colab GPU 全量复现对照补录（`v2 / v3` 云端一致性核验）

除上述全新 `v4` 里程碑外，我们亦在同套 **Colab CUDA GPU** 环境下完整重跑了 `v2 / v3` 主线以核验跨硬件（Apple Silicon `MPS` vs. NVIDIA `CUDA`）复现一致性：
* **Phase 1（`LibriTTS-R` 40 说话人 `1-Step MeanFlow`）**：`Space A` 一步生成实测 **`MCD_oracle = 2.940 dB`**、**`MCD_human = 3.642 dB`**（与本地 `2.97 / 3.66 dB` 高度一致）；
* **Phase 2（40-Session 纵向缩放）**：无 SSL 基线在 `v1` 6-Session 同源测试子集上即达 **`PER = 13.22%`**（全量 40-Session `20.02%`）；
* **v3 Route 1（高可懂度桥接与 5 个未来月漂移校准）**：全量 `728` 句未见测试集流式 `Text WER` 由 `50.99%` 降至 **`24.09%`**；`48` 句端到端真人语音 `Wav2Vec2 WER` 由 `79.30%` 降至 **`44.25%`**（男声 **`50.18%`**）；5 个未来漂移月 `LoRA + 熵 TTA` 平均语音 `WER` 降至 **`77.48%`**；
* **v3 Phase 3（跨 11 被试 3D 空间核零样本迁移）**：留一未见 `sub-03` 纯 3D 坐标 `0-shot` 实测 **`VAD AUROC = 0.7697`**（全段 `MCD = 1.978 dB`）。

---

## 五、工程质量与因果零泄露单测验证（`F8–F11`）

新增 5 项零数据单元测试（[`tests/test_f8_v4_b2v25_and_dense_flow.py`](./tests/test_f8_v4_b2v25_and_dense_flow.py)），在本地及 GitHub Actions 零数据环境下全部通过（`17 passed, 5 skipped`，全仓 `62` 个源文件 `ruff` + `mypy --strict` 零错误）：
1. `LPCNetRVQTokenizer` 仅训练集拟合、`4` 级残差量化误差严格低于单级、`.npz` 零 Pickle 往返与可微软码本梯度回传验证；
2. 合成 `.mat`（`36D -> 20D` LPCNet、`spikepow + threshcross`）`open_memmap` 分片存储与顺时序零泄露切分验证；
3. `TriModalB2VFrontend` 跨 `100 Hz / 50 Hz / 12.5 Hz` 三时钟 `+50.0` 未来扰动 **`0.0` 未来泄露**与批/单步等价（`< 1e-5`）验证；
4. `PriorAnchoredDenseMeanFlow` 第 0 步与 Phase 1 40 说话人先验 **`< 1e-6` 位级恒等**、`OT-CFM + 1-Step MeanFlow` 收敛及流式等价验证；
5. `StatefulONNXTriModalFrontend` 与 `StatefulONNXDenseMeanFlow` 静态单步 `ONNX Runtime` 与 PyTorch 逐帧递推 **`< 1e-5`** 数值等价验证。
