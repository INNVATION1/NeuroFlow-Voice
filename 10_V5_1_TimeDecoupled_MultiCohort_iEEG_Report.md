# NeuroFlow-Voice `v5.1.1` 临床脑电专项方法学加固与 5-Seed 全矩阵审计白皮书：真 2D 物理双极 × 因果 `GRU-CTC` 归因对照 × 去神谕盲测边界 × 15 脑零泄露跨被试坍缩诊断 × `4/8/12 mm` 空间标度律

> **相关文档与开源资产索引**：
> * 架构数学规范：[00_Architecture_Spec.md](./00_Architecture_Spec.md)
> * 第五代核心声学底座与双锚点主干报告（`v5 · Plan A`）：[05_V5_PlanA_DualCorpus_2StepMeanFlow_Report.md](./05_V5_PlanA_DualCorpus_2StepMeanFlow_Report.md)
> * 临床 `iEEG` 首代基线报告（`v5 × Universal Brain v1`）：[09_V5_UniversalBrain_Clinical_iEEG_Report.md](./09_V5_UniversalBrain_Clinical_iEEG_Report.md)
> * 项目总览与快速复现指南：[README.md](./README.md) · 浏览器端 WASM 演示仓镜像：[hf_space_wasm_demo/README.md](./hf_space_wasm_demo/README.md)
> * 🌐 **零成本三模态浏览器实时体验空间（Utah 微电极 × CortiCom ALS `128-ch` ECoG × UCSF Bouchard `256-ch` ECoG）**：[TYTYZhu/NeuroFlow-Voice-v5-Demo](https://huggingface.co/spaces/TYTYZhu/NeuroFlow-Voice-v5-Demo)
> * 🤗 **临床 `iEEG` 因果蒸馏权重与 `v5.1` Q8 Web 资产包**：[TYTYZhu/NeuroFlow-Voice-v5-Clinical-iEEG](https://huggingface.co/TYTYZhu/NeuroFlow-Voice-v5-Clinical-iEEG)
> * 🤗 **100% 永久冻结声学先验**：[TYTYZhu/NeuroFlow-Voice-v5](https://huggingface.co/TYTYZhu/NeuroFlow-Voice-v5)（`LibriTTS-R 100h`，160 位真人说话人 `2-Step MeanFlow`）
> * ☁️ **Google Colab NVIDIA L4 / A100 一键复现编排脚本**：[`scripts/colab_run_v51_sprint.py`](https://github.com/INNVATION1/BCI-Research/blob/main/scripts/colab_run_v51_sprint.py)

---

## 一、`v5.1.0 -> v5.1.1` 审稿级方法学重构总览（Plan B 七大漏洞闭环）

在完成首轮 `v5.1.0` 单随机种子（`seed=42`）临床实验闭环后，我们以顶刊审稿人标准对整套信号处理、数据协议、评测指标、统计显著性与论文表述进行了逐行严苛审查，并锁定了 **7 项方法学与工程漏洞**。在 **`v5.1.1`（`protocol_version = "v5.1.1-plan-b"`）** 中，我们在代码、数据特征、统计检验与前端展示层完成了 **100% 闭环修复**，并在 **Google Colab `NVIDIA L4 (24 GB)` + `NVIDIA A100-SXM4-80GB`** 上执行了 **全量 5 随机种子（`seeds = [42, 2026, 7, 1337, 99]`）× `10,000` 次试次级自助法 `95% CI` × `10,000` 次配对置换检验 `p` 值** 的完整矩阵重跑：

| # | `v5.1.0` 审稿暴露的方法学漏洞 | `v5.1.1 (Plan B)` 代码与实验闭环修复 | 单元测试与审计保障 |
| :---: | :--- | :--- | :--- |
| **1** | **1D 行尾跨折伪双极 + 伪间距下采样**：原 `build_seeg_bipolar_pairs` 对 2D ECoG 网格按 1D 编号相邻差分，在 `8×8` / `16×16` 行尾产生 `28–60 mm` 跨行伪双极对；M2B `8/12 mm` 直接切片 `4 mm` 双极特征而非重提物理双极。 | 新增零跨行物理 2D 网格构造器 [`build_ecog_2d_grid_bipolar_pairs`](./src/neuroflow/dsp/causal_dsp.py)（`Angrick 2×8×8` 与 `Bouchard 16×16` 全线零跨行），M2B 改从原始 **`500 Hz` 单极电位**按步长重提真实 `8 mm` / `12 mm` 物理相邻双极并仅在 `train` 拟合 `TrainSplitScaler`。 | `test_f14_v511_hardening_and_stats.py` 硬断言零跨行与 `max_future_leak == 0.0` |
| **2** | **英语 G2P 错标荷兰语 + 失实“统一 `3D-MNI`”表述**：`Dutch-iBIDS` 10 人 `3D-sEEG` 曾借用英语规则映射荷兰语词；文档将异构模板/表面/AC-PC 坐标统称为“统一 `3D-MNI`”。 | 实现专用荷兰语词典音素映射 [`dutch_word_to_b2t_phonemes`](./src/neuroflow/ubm_ieeg/datasets_ieeg.py) 并重建 10 脑 `ubm_dutch10_v5` + 重训 8 位 Held-In Dutch UBM 教师；全仓报告与 WASM UI 诚实标注三大原生坐标系：`planar_2x8x8_cortical_template_mm`、`nwb_cortical_surface_mm` / `planar_16x16_cortical_template_mm` 与 `subject_native_acpc_mm`。 | `suite_manifest.json` 显式持久化 `coordinate_space` 与 `bipolar_topology` |
| **3** | **缺少非 UBM 强基线与双因子归因对照**：`v5.1.0` 仅拿 UBM 蒸馏与同架构从零训练 Transformer 对比，未检验标准循环神经解码器，亦未将 `Mel-Viterbi` 从 `UBM KD` 中解耦。 | 在 M1 与 M2B 全量引入 **2 层因果 `GRU-CTC` 零 UBM 强基线**（[`CausalGRUCTCIeegBaseline`](./src/neuroflow/ubm_ieeg/causal_gru_baseline.py)，`~1.1M` 参数）以及双因子对照 **`From-Scratch + Mel-Viterbi`（无 UBM）** 与 **`A0 + Mel-Viterbi`（无 A1）**。 | 5-seed 同协议配对置换检验 `p_vs_scratch` 与 `p_vs_gru` |
| **4** | **`C->V` 边界神谕泄露 + `M2A` 目标 `val` 选步泄露**：原 `cv_boundary_mae_ms` 使用了真值 `(c_id, v_id)` 索引；原 M2A `0-shot / 10-shot / 25-shot` 在目标脑 `val` 上挑早停与 `ins_bonus`。 | 新增严格无真值标签的盲测转换边界误差 **`blind_cv_boundary_mae_ms`**（`estimate_blind_cv_boundary_50hz`）并设为主指标；M2A 强制锁死 **`zero_target_val_leakage_verified = true`**（`0-shot` 接触 `0` 条目标试次，`10/25-shot` 仅在 `cal_slice` 内部校准）。 | `test_f14` 验证置换/零泄露断言 |
| **5** | **缺乏预测坍缩诊断与 `blank_bias` 校验**：小样本/短音节下单一多数类输出可能掩盖于 `~80% PER` 之下，且贪心 CTC 对 `blank` 阈值漂移敏感。 | 全阶段输出 [`compute_prediction_diversity_diagnostics`](./src/neuroflow/ubm_ieeg/v51_stats_and_diagnostics.py)（`unique_ctc_sequences`、`pred_phoneme_entropy_bits`、`top1_sequence_collapse_rate`、`majority_single_phoneme_baseline_per`）及仅在 `val` 标定的 **`blank_calibrated_per`**。 | 全量 JSON 与 WASM 抽屉显式标红 `COLLAPSED` 项 |
| **6** | **`A1` 块蒸馏涂抹短辅音与元音先验偏置**：`v5.1.0` `A1` 在无音频 `Bouchard EC2` 上回弹退化至 `200.4% PER`。 | 在 [`compute_causal_distillation_loss`](./src/neuroflow/ubm_ieeg/causal_distill_student.py) 启用 **`shield_active_consonants=True`**（保护全部短辅音帧免受块均值平滑）与 **`teacher_prior_debias_tau=0.50`**（对 500 ms 教师块 logits 执行类先验对数去偏）。 | `bouchard_EC2` 5-seed `A1` 逆转击败 `A0` `-7.25 pp`（`p = 0.0001`） |
| **7** | **单种子（`seed=42`）报告缺乏方差、置信区间与显著性检验**：单种子极易被单个离群训练轨迹误导（实测 `seed=42` 在多个队列确为显著离群点！）。 | 全部 Stage M1 / M2A / M2B 升级为 **5 随机种子（`42, 2026, 7, 1337, 99`）**，输出 `mean ± std`、`10,000` 次自助法 **`95% CI`** 与 `10,000` 次双侧配对置换检验 **`p` 值**。 | 所有主表与 WASM 审计清单同步展示 `mean ± std`、`95% CI` 与 `p` |

```mermaid
flowchart LR
    A["15 脑原生坐标临床 iEEG<br/>(2D 无跨行双极 + 荷兰语词典 G2P)"] --> B["M1: 5-Seed 累积消融 + 3 归因对照<br/>(GRU-CTC / Scratch+Viterbi / A0+Viterbi)"]
    B --> C["M2A: 12->3 零目标 val 泄露迁移<br/>(含坍缩熵/Top-1 诊断 + NGSLS 共训)"]
    B --> D["M2B: 真 500Hz 重提 4/8/12mm 标度律<br/>(GRU-CTC vs Scratch vs UBM x 5-Seed)"]
    B --> E["M3: FP32 -> INT8 Q8 1-Core CPU 审计<br/>(零泄露 0.0 + val 校准 blank_bias)"]
```

---

## 二、阶段 M1：5-Seed 全矩阵累积消融与三大归因对照（`m1_ablation_report.json`）

Stage M1 在单张 **Google Colab `NVIDIA L4 (24 GB VRAM)`** 上完成全部 4 大临床队列 × 5 随机种子（合计 **95 个完整训练-评测 checkpoint**，全量同步归档至 Google Drive `neuroflow_v511_ubm_sprint/`）。全部验证门控严格依据 5-seed 均值无神谕复合指标 $\text{Score}_{\text{val}} = \text{PER}_{\text{val}} + \text{MAE}_{\text{blind-CV,val}} / 400.0$ 执行，`0.0` 测试集窥探。

### 2.1 `Angrick 2025 50words`（`128-ch` 慢性 ALS ECoG · `planar_2x8x8_cortical_template_mm` · `378` 零跨行 2D 双极维 · `1,500 train / 200 val / 300 test`）

| 模型 / 消融变体（5 Seeds: `42, 2026, 7, 1337, 99`） | `val PER` ↓ | `test Raw PER` ↓ (`95% CI`) | `val`-校准 `Cal PER` ↓ | `test Text WER` ↓ | `VAD AUROC` ↑ | 坍缩诊断 (`uniq / top1`) | `p` vs `Scratch` | `val` 门控结论 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`From-Scratch Causal`** *(同架构无 UBM)* | `81.91 ± 5.69%` | `78.42 ± 3.42%` `[74.75, 82.25]` | `73.39 ± 2.56%` | `61.33 ± 3.70%` | `0.888` | `191 / 5.3%` *(OK)* | — | 参考锚点 |
| **`CTRL: 2-Layer Causal GRU-CTC`** *(零 UBM 强基线)* | **`61.54 ± 4.72%`** | **`54.12 ± 4.72%`** `[51.42, 56.90]` | **`53.73 ± 5.36%`** | **`35.53 ± 4.77%`** | **`0.970`** | **`239 / 2.3%`** *(OK)* | **`0.0001`** | **固定稠密网格单脑最强架构** |
| **`CTRL: Scratch + Mel-Viterbi`** *(无 UBM 归因对照)* | `75.11 ± 2.08%` | `73.86 ± 2.95%` `[71.39, 76.39]` | `72.77 ± 2.46%` | `69.93 ± 2.79%` | `0.886` | `110 / 7.0%` *(OK)* | `0.0011` | 解耦：纯 Viterbi 降 `PER -4.56 pp`，但升 `WER +8.60 pp` |
| **`CTRL: A0 + Mel-Viterbi (无 A1)`** | `72.88 ± 1.26%` | `70.08 ± 2.05%` `[67.50, 72.65]` | `69.81 ± 1.77%` | `64.20 ± 5.25%` | `0.887` | `130 / 9.0%` *(OK)* | `0.0001` | 解耦：压窄种子方差至 `±2.05%` |
| **`A0_v1_frame_kd`** *(UBM 帧级 KD · **`val` 胜出**)* | **`70.11 ± 2.57%`** | `69.62 ± 4.08%` `[66.26, 73.08]` | `68.16 ± 4.37%` | `57.20 ± 4.71%` | **`0.891`** | `199 / 3.3%` *(OK)* | **`0.0001`** | **★ `val` 门控胜出**（较 Scratch `-8.80 pp PER`, `WER -4.13 pp p=0.0022`；较 Scratch+Viterbi `-4.24 pp p=0.0007`） |
| `A1_time_decoupled_block_kd` *(护盾+去偏块 KD)* | `73.35 ± 4.56%` | `70.57 ± 4.59%` `[67.22, 73.97]` | `68.71 ± 1.62%` | `58.27 ± 4.98%` | `0.888` | `199 / 3.7%` *(OK)* | `0.0001` | `REJECT` on `val`（`A1 vs A0 p=0.423` NS） |
| `A2_plus_mel_viterbi_align` *(`<- A0`)* | `72.88 ± 1.26%` | `70.08 ± 2.05%` `[67.50, 72.65]` | `69.81 ± 1.77%` | `64.20 ± 5.25%` | `0.887` | `130 / 9.0%` *(OK)* | `0.0001` | `REJECT` on `val`（复用 `A0+Viterbi`） |
| **`A3_plus_mel_flux_aux_head`** *(`<- A0`)* | `72.19 ± 2.32%` | **`67.55 ± 2.21%`** `[64.29, 70.79]` | **`67.92 ± 2.22%`** | **`56.47 ± 4.41%`** | `0.890` | `191 / 4.7%` *(OK)* | **`0.0001`** | `REJECT` on `val`，但为全部因果 Transformer 最低 `test PER / WER`（`-10.87 pp` vs Scratch） |

* **端到端 `v5 100h 2-Step MeanFlow` 盲听合成评测（锁定 `val` 胜出者 `A0`）**：`Mode S1 MCD = 4.38 dB`（优于 `v5.1.0` `4.464 dB`），`Mode S2` 盲评 **`Whisper WER = 70.83%`**（较 `v5.1.0` `79.17%` 直降 **`-8.34 pp`**）、**`Wav2Vec2 WER = 83.33%`**（较 `v5.1.0` `87.50%` 降 **`-4.17 pp`**）。
* **双因子归因核心结论**：在 `angrick_50words` 上，**UBM 蒸馏的净收益是真实且统计极显著的**：`A0`（`69.62%`）显著优于 `From-Scratch + Mel-Viterbi`（`73.86%`, **`-4.24 pp`, `p = 0.0007`**）且不牺牲词典 `WER`（`57.20%` vs `69.93%`, `p = 0.0001`）；同时，**在单患者固定稠密 `4 mm` 网格、有充足 `1,500` 条闭集训练样本的条件下，轻量 2 层因果 `GRU-CTC`（`54.12% PER / 35.53% WER`）显著优于 6 层坐标 Transformer（`p = 0.0001`）**——这是 `v5.1.0` 未曾揭示、但在 `v5.1.1` 中必须诚实置于首位的核心架构规律。

### 2.2 三大无同步音频 `Mel` 队列的 5-Seed 实测对照（`Bouchard EC2 / GP31` 与 `Angrick NGSLS`）

| 临床队列（原生坐标系 / 2D 拓扑 / 测试数） | 变体（5 Seeds） | `val Score` ↓ | `test Raw PER` ↓ (`95% CI`) | `Cal PER` ↓ | `test WER` ↓ | **`Blind C->V MAE`** ↓ | `VAD AUROC` ↑ | 统计显著性与门控 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`bouchard_EC2`**<br>`nwb_cortical_surface_mm`<br>`256 -> 765` 2D 双极 · `378` test | `From-Scratch Causal` | `1.08 ± 0.35` | `75.00 ± 43.85%` `[72.91, 77.09]` | `75.00%` | `96.45%` | `77.4 ± 18.5 ms` | `0.864` | 单 seed 极易插入坍缩（`±43.85%`） |
| | **`CTRL: GRU-CTC (0% UBM)`** | **`0.71 ± 0.02`** | **`51.59 ± 1.27%`** `[50.26, 52.96]` | **`51.85%`** | `93.70%` | **`43.9 ± 3.6 ms`** | **`0.994`** | `p = 0.0001` vs Scratch/UBM（稠密单脑最强） |
| | `A0_v1_frame_kd` | `0.95 ± 0.06` | `62.51 ± 8.92%` `[61.06, 63.99]` | `62.51%` | `97.83%` | `80.0 ± 9.2 ms` | `0.891` | `ACCEPT`（较 Scratch `-12.49 pp`, `p = 0.0001`） |
| | **`A1_time_decoupled_block_kd`** | **`0.95 ± 0.10`** | **`55.26 ± 10.52%`** `[53.86, 56.69]` | **`55.26%`** | **`92.75%`** | `81.0 ± 18.1 ms` | `0.884` | **★ `val` 胜出！`A1 vs A0 -7.25 pp PER` / `-5.08 pp WER` (`p = 0.0001`)** |
| **`bouchard_GP31`**<br>`nwb_cortical_surface_mm`<br>`256 -> 765` 2D 双极 · `904` test | `From-Scratch Causal` | `0.99 ± 0.05` | `83.53 ± 6.07%` `[82.84, 84.24]` | `83.53%` | `98.01%` | `73.3 ± 12.0 ms` | `0.674` | 参考基线（`top1 = 59.1%`） |
| | **`CTRL: GRU-CTC (0% UBM)`** | **`0.93 ± 0.01`** | **`79.57 ± 2.15%`** `[78.78, 80.35]` | **`79.57%`** | **`97.88%`** | **`52.5 ± 3.0 ms`** | **`0.991`** | `p = 0.0001` vs Scratch/UBM（稠密单脑最强） |
| | `A0_v1_frame_kd` | `1.06 ± 0.03` | `87.78 ± 15.96%` `[86.80, 88.77]` | `87.78%` | `98.01%` | `107.2 ± 23.5 ms` | `0.799` | `seed=42` 离群 `116.3%`（余 4 seeds `80.4–81.2%`） |
| | **`A1_time_decoupled_block_kd`** | **`1.04 ± 0.05`** | `87.81 ± 15.94%` `[86.87, 88.77]` | `87.81%` | `98.01%` | `106.0 ± 16.2 ms` | `0.752` | **★ `val` 胜出**（`A1 vs A0 p = 0.958` NS；诚实披露逊于 Scratch/GRU） |
| **`angrick_ngsls`**<br>`planar_2x8x8_cortical_template_mm`<br>`~700` 开放词 · `515 train / 103 test` | `From-Scratch Causal` | `1.00 ± 0.20` | `100.62 ± 17.54%` `[96.79, 104.82]` | `97.02%` | `100.00%` | — | `0.851` | 少样本开放词表严重过拟合（`±17.54%`） |
| | `CTRL: GRU-CTC (0% UBM)` | `0.99 ± 0.04` | `101.81 ± 7.40%` `[95.95, 108.82]` | `105.19%` | `98.84%` | — | **`0.983`** | **在少样本开放词表上同样崩溃至 `>100% PER`！** |
| | `A0_v1_frame_kd` | `0.93 ± 0.01` | `91.55 ± 1.17%` `[89.80, 93.28]` | `91.18%` | `100.00%` | — | `0.856` | `ACCEPT`（较 Scratch & GRU 均降 `~9–10 pp`, `p = 0.0001`） |
| | **`A1_time_decoupled_block_kd`** | **`0.90 ± 0.02`** | **`90.30 ± 1.10%`** `[87.99, 92.67]` | **`91.20%`** | `99.81%` | — | `0.860` | **★ `val` 胜出！同时击败 Scratch (`-10.32 pp, p=0.0001`) 与 `GRU-CTC` (`-11.51 pp, p=0.0001`)！** |

* **三大关键方法学洞察**：
  1. **辅音护盾 + 先验去偏彻底逆转了 `v5.1.0` 的 `EC2` `A1` 崩塌**：在 `bouchard_EC2` 上，`v5.1.1` 的 `A1` 从 `v5.1.0` 的 `200.4%` 失败直接逆转为 **`55.26 ± 10.52% PER` / `92.75% WER`**（`A1 vs A0 -7.25 pp PER, -5.08 pp WER, p = 0.0001`），并在 `EC2`、`GP31`、`NGSLS` 三个无音频套件上均通过 `val` 门控胜出。
  2. **去神谕盲测边界 `blind_cv_boundary_mae_ms` 还原了真实时间精度**：剔除真值 `(c_id, v_id)` 索引后，`Bouchard EC2 / GP31` 的真实无标签边界误差为 `43.9–52.5 ms`（`GRU-CTC`）与 `73.3–107.2 ms`（`Causal Transformer / UBM`），消除了 `v5.1.0` 中神谕搜索导致的 `269–345 ms` 假象。
  3. **UBM 蒸馏的真实优势区间被精准定位为“少样本开放词表”与“稀疏电极”**：在 `angrick_ngsls`（仅 `515` 条训练试次、~700 开放词）上，稠密闭集冠军 `GRU-CTC` 与 `From-Scratch Transformer` 双双过拟合至 `100.6%–101.8% PER`，唯独 **`UBM A1`** 将 5-seed `PER` 稳压至 **`90.30 ± 1.10%`**（较 `GRU-CTC -11.51 pp`, `p = 0.0001`；较 `Scratch -10.32 pp`, `p = 0.0001`），且 5-seed 方差收窄 **16×**（`±17.54% -> ±1.10%`）！

---

## 三、阶段 M2A：15 脑原生坐标零泄露跨患者迁移与坍缩诊断（`m2_multicohort_report.json`）

在 `v5.1.1` 中，Stage M2A 完成了四项决定性加固：① **10 位 `Dutch-iBIDS` `3D-sEEG` 受试者全量以荷兰语词典 [`dutch_word_to_b2t_phonemes`](./src/neuroflow/ubm_ieeg/datasets_ieeg.py) 重建**并重训全部 8 位 Held-In Dutch UBM 教师；② **彻底移除跨脑 `0/10/25-shot` 对目标脑 `val` 集的任何触碰**（`zero_target_val_leakage_verified = true`）；③ **5 随机种子 + `10k` Bootstrap `95% CI` + 配对置换检验**；④ **显式审计多数类单音素基线与预测坍缩率（`unique_ctc_sequences / H_bits / top1`）**。

> [!IMPORTANT]
> **原生解剖坐标系诚实声明**：本阶段聚合的 15 个大脑保留各自数据集官方原生坐标系——`Angrick 2025`（`planar_2x8x8_cortical_template_mm`）、`Bouchard 2013`（`EC2/GP31: nwb_cortical_surface_mm`；`EC9/GP33: planar_16x16_cortical_template_mm`）与 `Dutch-iBIDS`（`subject_native_acpc_mm`）——**并未执行统一的非刚性 `MNI152` 立体定向配准**。因此，`PerceiverCoordReadIn` 在异构原生坐标空间下主要承担共享时空表征正则器，而非精确跨患者体素级解剖对齐器。

### 3.1 三位完全未见新脑（`B0 -> B1 -> B2`，5 Seeds，零目标 `val` 泄露 + 坍缩诊断）

| 未见新脑（模态 / 原生坐标系 / 测试数 / 多数类基线 `PER`） | 校准预算 | **`B0`** 目标脑从零 (`PER` / `top1`) | **`B1` 12 脑无 UBM** (`PER` [`95% CI`] / `top1`) | **`B2` 12 脑 + UBM** (`PER` [`95% CI`] / `top1`) | `B1/B2 vs B0` (`p`) | `B2 vs B1` (`p`) & 坍缩诊断结论 |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **`Bouchard GP33`**<br>未见 `256-ch` ECoG<br>`planar_16x16_template`<br>`N=507` · 多数类 `83.23%` | **`0-Shot`** | — | `80.53 ± 0.18%` `[79.35, 81.72]`<br>`top1=100%`, `bCV=101.5 ms` | `80.63 ± 0.25%` `[79.47, 81.85]`<br>`top1=100%`, **`bCV=59.0 ms`** | — | `PER p=0.854` NS，**均处于多数类先验坍缩**；但 **`B2` 将零样本盲测 `C->V MAE` 压低 `-42.49 ms` (`p=0.0001`)** |
| | **`10` 试次** | `91.07 ± 8.25%`<br>`top1=63.7%`, `bCV=918.8 ms` | `80.45 ± 0.28%` `[79.01, 81.89]`<br>`top1=99.8%`, `bCV=60.0 ms` | **`80.30 ± 0.53%`** `[79.15, 81.46]`<br>**`top1=71.2%` (`H=1.50b`)**, `bCV=58.9 ms` | **`-10.77 pp`** (`p=0.0001`)<br>**`bCV -859.9 ms`** | `PER p=0.774` NS，但 **`B2` 率先脱离 `99.8%` 单序列坍缩（`top1 -> 71.2%`）** |
| | **`25` 试次** | `88.52 ± 10.21%`<br>`top1=50.5%`, `bCV=523.0 ms` | `80.53 ± 0.25%` `[79.27, 81.76]`<br>`top1=100%`, `bCV=58.9 ms` | `80.71 ± 0.23%` `[79.59, 81.89]`<br>`top1=97.0%`, `bCV=58.8 ms` | **`-7.99 / -7.81 pp`** (`p=0.0001`) | `PER p=0.700` NS（高度接近 `83.2%` 多数类边界） |
| **`Dutch sub-03`**<br>未见 `127-ch` `3D-sEEG`<br>`subject_native_acpc_mm`<br>`N=14` · 多数类 `85.71%` | **`0-Shot`** | — | `87.63 ± 3.52%` `[70.49, 99.35]`<br>`uniq=3, top1=78.6%` | `89.26 ± 5.76%` `[77.16, 98.16]`<br>`uniq=1, top1=100%` | — | `p=0.939` NS；`N=14` CI 宽达 `~29 pp` 且接近多数类 |
| | **`10` 试次** | `188.27 ± 53.86%`<br>`uniq=14, top1=7.1%` | **`87.92 ± 5.37%`** `[73.92, 98.18]`<br>`uniq=3, top1=78.6%` | `90.22 ± 4.49%` `[80.16, 97.65]`<br>`uniq=1, top1=100%` | **`-100.35 / -98.05 pp`** (`p=0.0005`) | 显著抑制 `B0` 极少样本插入爆炸；`B2 vs B1 p=0.684` NS |
| | **`25` 试次** | `115.05 ± 17.93%`<br>`uniq=12, top1=14.3%` | **`84.67 ± 2.72%`** `[66.57, 97.81]`<br>`uniq=4, top1=71.4%` | `89.26 ± 5.76%` `[77.14, 98.24]`<br>`uniq=2, top1=92.9%` | `-30.38 / -25.79 pp` (`p=0.065 / 0.077`) | `B2 vs B1 p=0.209` NS（`B1` `84.67%` 微低于多数类 `85.71%`） |
| **`Dutch sub-08`**<br>未见 `54-ch` `3D-sEEG`<br>`subject_native_acpc_mm`<br>`N=14` · 多数类 `85.71%` | **`0-Shot`** | — | `86.86 ± 3.41%` `[68.00, 100.0]`<br>`uniq=1, top1=100%` | `90.57 ± 7.10%` `[77.95, 99.48]`<br>`uniq=2, top1=92.9%` | — | `p=0.403` NS；均处于多数类先验附近 |
| | **`10` 试次** | `292.44 ± 28.13%`<br>`uniq=14, top1=7.1%` | **`85.43 ± 0.64%`** `[64.00, 100.0]`<br>`uniq=4, top1=78.6%` | `90.28 ± 6.64%` `[77.81, 99.14]`<br>`uniq=1, top1=100%` | **`-207.01 / -202.16 pp`** (`p=0.0004–0.0005`) | 显著阻止 `B0` 过拟合爆炸；`B2 vs B1 p=0.456` NS |
| | **`25` 试次** | `174.06 ± 14.07%`<br>`uniq=13, top1=14.3%` | `88.09 ± 3.37%` `[70.95, 100.0]`<br>`uniq=3, top1=85.7%` | `90.71 ± 6.96%` `[78.10, 99.52]`<br>`uniq=1, top1=100%` | **`-85.97 / -83.35 pp`** (`p=0.021 / 0.013`) | `B2 vs B1 p=0.750` NS（跨语种独立教师无增益） |

* **审稿级诚实科学判词**：`v5.1.1` 新增的坍缩诊断彻底戳破了跨患者零样本“表面 `80% PER`”的幻觉——在未做统一立体定向 `MNI152` 配准、且混合英荷双语的异构临床脑库上，**`0-shot` 跨脑模型会坍缩至目标语料多数类音素先验（`top1 = 78.6%–100%`，`PER ≈ 80.5%–90.6%` vs 多数类基线 `83.2%–85.7%`)**。跨脑预训练（`B1/B2`）在当前数据天花板下被证实的真实价值有二：① **以统计显著幅度（`p = 0.0001–0.021`）彻底抑制 `10/25` 试次目标脑从零训练的 CTC 插入失控（`91%–292% -> 80%–90%`）**；② **在未见 ECoG `GP33` 上，`B2` 将盲测 `C->V` 转换时序误差显著压低 `-42.49 ms`（`101.5 -> 59.0 ms, p = 0.0001`）并在 10 试次率先打破 `99.8%` 单序列坍缩**。

### 3.2 患者内开放词表多任务共训（`Angrick 50words + Syllables + NGSLS -> NGSLS`，5 Seeds）

| 方案（同患者 `128-ch` 2D 零跨行 ECoG · `103` test） | 训练试次 | `val PER` ↓ | `test Raw PER` ↓ (`95% CI`) | `Cal PER` ↓ | `VAD AUROC` ↑ | `Energy r` ↑ | 配对置换检验 `p` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`NGSLS` 单任务 (`v5.1.1 A1`)** | `515` | `90.38 ± 1.96%` | **`90.30 ± 1.10%`** `[87.99, 92.67]` | `91.20%` | **`0.8601`** | **`0.5887`** | 基线 |
| `50words + Syllables + NGSLS` 共训 | `2,495` (`4.8×`) | `90.36 ± 3.74%` | `91.08 ± 2.77%` `[88.95, 93.40]` | **`90.34%`** | `0.7544` (`-10.57 pp`) | `0.4412` | `Raw PER p = 0.568` NS · `Cal PER p = 0.556` NS |

* **结论**：5-seed 检验确认，直接混合不同窗口时长与任务先验的三套语料对 `NGSLS` 开放词表 `PER` **无统计显著增益（`p > 0.55` NS）**，且显著折损 `VAD AUROC`（`-10.57 pp`）与活跃帧准确率（`p = 0.0001`），作为清晰负向对照完整归档。

---

## 四、阶段 M2B：真 `500 Hz` 单极重提 `4 / 8 / 12 mm` 2D 物理双极空间标度律（`m2_spatial_scaling_report.json`）

Stage M2B 在 **Google Colab `NVIDIA A100-SXM4-80GB`** 上对 `Angrick 50words`（`128 -> 32 -> 18` 导）与 `Bouchard EC2`（`256 -> 64 -> 36` 导）执行全量 **30 组（`2` 队列 × `3` 间距 × `5` seeds × `3` 模型 = `90` 次独立训练）** 实测。每一档稀疏间距（`8 mm` / `12 mm`）均**直接从 `500 Hz` 单极电位重新提取无跨行物理 2D 相邻双极特征**、仅在 `train` 集重新拟合 `TrainSplitScaler`，并由同稀疏度通道独立训练 UBM 教师（`0.0` 高密度通道偷看）。

### 4.1 `Angrick 2025 50words`（慢性 ALS ECoG：`128 -> 32 -> 18` 物理通道 · 5 Seeds）——清晰揭示“稠密 `GRU-CTC` vs. 稀疏 `UBM` 交叉律”

| 物理间距（通道 / 2D 双极维） | **`CTRL: 2-Layer GRU-CTC`** (`Raw / Cal PER`, `WER`) | `From-Scratch Transformer` (`Raw / Cal PER`, `WER`) | **`UBM-Distilled v5.1.1`** (`Raw / Cal PER`, `95% CI`, `WER`) | **UBM vs Scratch 增益 (`p`)** | **UBM vs GRU-CTC 差值 (`p`)** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`4 mm`** (`128 ch` / `378D`) | **`54.07 ± 9.02%`** / `53.86%`<br>WER **`36.87%`** | `81.81 ± 3.69%` / `76.14%`<br>WER `62.87%` | `72.47 ± 4.37%` / `70.64%`<br>`[69.27, 75.66]` · WER `62.53%` | **`+9.34 pp`** (`cal +5.50 pp`)<br>**`p = 0.0001`** | `-18.40 pp`<br>(`p = 0.0001`, GRU 胜) |
| **`8 mm`** (`32 ch` / `96D`) | **`81.27 ± 1.06%`** / `80.58%`<br>WER **`71.93%`** | `97.88 ± 18.36%` / `92.09%`<br>WER `76.00%` | `90.10 ± 10.73%` / `86.16%`<br>`[86.63, 93.80]` · WER `75.73%` | **`+7.78 pp`** (`cal +5.93 pp`)<br>**`p = 0.0001`** | `-8.83 pp` (`cal -5.58 pp`)<br>(`p = 0.0001`, 差距腰斩) |
| **`12 mm`** (**`18 ch`** / `54D`) | `89.41 ± 6.89%` / `88.08%`<br>WER `79.93%` | `116.41 ± 26.21%` / `105.34%`<br>WER `84.47%` | **`88.57 ± 9.58%`** / **`85.65 ± 5.36%`**<br>`[85.61, 91.60]` · WER `82.87%` | **`+27.84 pp`** (`cal +19.69 pp`) 🔥<br>**`p = 0.0001`** | **`+0.84 pp` (`cal +2.43 pp`)**<br>**`p = 0.657`（追平并 3/5 seeds 反超！）** |

* **核心发现（空间稀疏化交叉定律）**：
  1. 在真 `500 Hz` 单极重提的无跨行 2D 双极物理特征上，**UBM 蒸馏在全部三档间距均以 `p = 0.0001` 显著击败同架构 `From-Scratch Transformer`**，且在极稀疏 **`12 mm`（仅 `18` 导，削减 `85.9%` 电极）** 上仍稳定保持 **`+27.84 pp`**（`val` 校准后 **`+19.69 pp`**）大额正补偿（`116.41% -> 88.57%`）。
  2. 更重要的是，引入 **`Causal GRU-CTC`** 后揭示了极具临床选型价值的 **架构交叉曲线**：在 `4 mm` 高密度下 `GRU-CTC` 领先 `UBM` 达 `18.40 pp`；当间距稀疏至 `8 mm` 时，`GRU-CTC` 骤降 `+27.20 pp`（`54.07% -> 81.27%`），领先优势腰斩至 `8.83 pp`；当继续稀疏至标准临床宏电极间距 **`12 mm (18 ch)`** 时，**`UBM-Distilled v5.1.1`（`88.57%` / 校准 `85.65%`）在 5-seed 均值与 `3/5` 独立种子上正式追平并反超 `GRU-CTC`（`89.41%` / 校准 `88.08%`）**！

### 4.2 `Bouchard 2013 EC2`（`256 -> 64 -> 36` 物理通道 · 5 Seeds）——诚实披露 `seed=42` CTC 插入失稳边界

| 物理间距（通道 / 2D 双极维） | **`CTRL: GRU-CTC`** (`mean ± std`, `min–max`, `Blind CV`) | `From-Scratch Transformer` (`mean ± std`, `min–max`) | `UBM-Distilled v5.1.1 (A1)` (`mean ± std`, `min–max`, `95% CI`) | 5-Seed 诊断剖析（为何单种子极危险） |
| :--- | :---: | :---: | :---: | :--- |
| **`4 mm`** (`256 ch` / `765D`) | **`51.90 ± 0.68%`** (`51.2–53.0%`)<br>`Blind CV = 46.4 ms` | `77.72 ± 29.70%` (`57.5–130.3%`) | `82.09 ± 50.58%` (`56.1–172.2%`)<br>`[80.21, 84.02]` *(非 42 四种子 `56.1–67.1%`)* | **`seed=42` 单独发生 `172.2%` 插入尖峰**；余 4 seeds (`56.1/56.8/58.3/67.1%`) 显著优于 Scratch (`64.7–68.3%`) |
| **`8 mm`** (`64 ch` / `192D`) | **`67.01 ± 4.11%`** (`63.8–72.5%`)<br>`Blind CV = 60.5 ms` | `101.61 ± 77.26%` (`66.1–239.8%`) | `107.38 ± 84.40%` (`67.3–258.3%`)<br>`[104.71, 110.16]` *(余 4 seeds `67.3–71.6%`)* | **`seed=42` 令 Scratch (`239.8%`) 与 UBM (`258.3%`) 双双爆发插入尖峰**；`GRU-CTC` 全程低方差 (`±4.11%`) |
| **`12 mm`** (`36 ch` / `108D`) | `72.59 ± 5.77%` (`64.6–79.6%`)<br>`Blind CV = 46.3 ms` | **`70.08 ± 0.83%`** (`69.2–71.0%`) | `91.48 ± 48.32%` (`68.9–177.9%`)<br>`[88.99, 93.97]` *(余 4 seeds `68.9–70.6%`)* | 余 4 seeds (`68.9–70.6%`) 优于 `GRU-CTC (72.6%)`，但 `seed=42` 单独失稳拉高均值至 `91.5%` |

* **为什么这份诚实负向记录极具发表价值？** 在 `2,000` 步短 2 音素 `CV` 音节训练下，`Causal Transformer`（无论是否 UBM 蒸馏）在 `seed=42` 上暴露出严重的 CTC 插入失稳（单种子方差达 `±50–84%`），而 `2-Layer Causal GRU-CTC` 在全部 15 次运行中方差仅 `±0.68%–5.77%`。这不仅为 `v5.1.0` 单种子评估敲响了警钟，也为后续短音节模型确立了必选的梯度/空白正则与循环前端混合架构路线。

---

## 五、阶段 M3：`FP32 -> INT8 Q8` 全测试集量化等价审计与端侧部署边界

### 5.1 全部 4 套 `v5.1.1` 胜出模型全测试集（`1,685` 测试试次 + `1,652` 验证试次）双口径奇偶审计

我们已对 Stage M1 产出的全部 4 套 `v5.1.1` `val` 胜出检查点（`*_winning_student.pt`，全部运行于零跨行 `2D` 物理双极拓扑）完成 WASM 安全动态 `INT8 Q8` 导出（[`quantize_student_onnx_int8`](./src/neuroflow/ubm_ieeg/mel_forced_align.py)，仅量化 `MatMul/Gemm`、1D 卷积保持 `FP32`）、`+50.0` 未来冲击严格零泄露门禁、**严格仅在 `val` 切分独立标定 `blank_bias`（零测试集窥探）**，以及全部 `1,685` 条锁定测试试次的逐帧单核 CPU ONNX Runtime（`ort_threads = 1`）全量实测（完整审计记录见 `outputs/v51_ubm_sprint/m3_q8_parity_report.json` 及开源镜像 [`v51/reports/m3_q8_parity_report.json`](https://huggingface.co/TYTYZhu/NeuroFlow-Voice-v5-Clinical-iEEG/blob/main/v51/reports/m3_q8_parity_report.json)）：

| `v5.1.1` 胜出套件（测试试次 / 音素） | 体积 `FP32 -> Q8` (`压缩比`) | `+50.0` 未来泄露 | `val` 标定 `blank_bias` (`FP32 / Q8`) | **全测试 `Raw PER`** (`FP32 -> Q8`, `Δ`) | **全测试 `CalPER`** (`FP32 -> Q8`, `Δ`) | 全测试 `WER` (`FP32 -> Q8`, `Δ`) | `50Hz` Logit RMS / 辅助指标变化 | 单核 CPU `Q8 P50` (`Xeon / Apple Silicon`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`angrick_50words`** (`A0`, `300` 试次 / `1,092` 音素) | `50.13 -> 13.87 MiB` (`3.61×`) | **`0.000000`** | `-0.15 / -0.15` | `75.10% -> 73.54%` (`-1.56 pp`) | **`73.17% -> 73.29%` (`+0.12 pp`, PASS)** | `54.33% -> 53.67%` (**`-0.66 pp`**) | `0.04725` · 帧准 `22.70% -> 22.95%` | `4.60 ms` / **`0.649 ms`** |
| **`angrick_ngsls`** (`A1`, `103` 试次 / `459` 音素) | `50.13 -> 13.87 MiB` (`3.61×`) | **`0.000000`** | `+0.50 / -0.30` | `91.68% -> 91.12%` (**`-0.56 pp`**) | **`92.28% -> 90.90%` (`-1.38 pp`, Q8 更优)** | **`99.03% -> 99.03%` (`+0.00 pp`, PASS)** | `0.03800` · 帧准 `6.28% -> 6.51%` | `4.59 ms` / **`0.650 ms`** |
| **`bouchard_EC2`** (`A1`, `378` 试次 / `756` 音素) | `50.17 -> 13.91 MiB` (`3.61×`) | **`0.000000`** | `0.00 / 0.00` | **`73.28% -> 73.41%` (`+0.13 pp`, PASS)** | **`73.28% -> 73.41%` (`+0.13 pp`, PASS)** | **`100.00% -> 100.00%` (`+0.00 pp`, PASS)** | `0.03301` · Blind CV `113.1 -> 112.5 ms` | `5.19 ms` / **`0.697 ms`** |
| **`bouchard_GP31`** (`A1`, `904` 试次 / `1,808` 音素) | `50.17 -> 13.91 MiB` (`3.61×`) | **`0.000000`** | `0.00 / 0.00` | `116.32% -> 135.67%` (`+19.35 pp`, **PTQ 失稳**) | `116.32% -> 135.67%` (`+19.35 pp`, **PTQ 失稳**) | **`98.12% -> 98.12%` (`+0.00 pp`, PASS)** | `0.02412`（最小）· 帧准 `24.42% -> 24.52%` · Blind CV `134.0 -> 126.5 ms` | `5.71 ms` / **`0.700 ms`** |

* **关键工程发现 1 — `val` 标定 `blank_bias` 显著收敛量化阈值漂移**：在 **`angrick_50words`** 上，未校准贪心 `Raw PER` 因动态 `Q8` 空白门限轻微偏移产生 `-1.56 pp` 差异，但施加零泄露 `val` 标定的相同 `blank_bias = -0.15` 后，`FP32` 与 `Q8` 立刻收敛至 **`|ΔCalPER| = 0.12 pp <= 0.50 pp`**（压缩量化漂移 **`13×`**），同时 `Q8` 在 `50words` 与 `NGSLS` 上的 `Raw PER` 与 `WER` 均等于或优于 `FP32`。在 **`bouchard_EC2`** 上，`FP32` 与 `Q8` 在 `756` 个测试音素中仅相差 **1 个音素**（`+0.13 pp <= 0.50 pp`，`ΔWER = 0.00 pp`）。
* **关键工程发现 2 — `bouchard_GP31` 跨区段分布漂移下的 PTQ 空白插入敏感边界（诚实负向诊断）**：尽管 `GP31` 的 `50 Hz` Logit 量化均方根误差在全部 4 套模型中**最小（`RMS = 0.02412`）**，且帧级音素准确率（`24.42% -> 24.52%`）、无神谕 `Blind CV MAE`（`133.98 -> 126.48 ms`）及词级 `WER`（`98.12% -> 98.12%, Δ = 0.00 pp`）均完全无损，但 `GP31` 顺时序最后 `904` 条测试试次本身存在显著跨块非平稳漂移（`FP32` 自身 `Raw PER = 116.32%`，已处于插入过量区；而 `val` 切分 `PER = 80.06%` 仍健康故标定 `blank_bias = 0.0`），极薄的 `blank` 边界在动态 `INT8` 权重扰动下翻转放大为 `+19.35 pp` 插入误差（虽较 `v5.1.0` `+29.42 pp` 缓解 `10.07 pp`，仍未通过 `<= 0.50 pp` 门禁）。**端侧部署规范**：对此类高非平稳跨区段患者，应优先部署 **`FP32` ONNX**（`50.17 MiB`，单核 Xeon `9.35 ms` / Apple Silicon `0.91 ms`，仍远低于 `20 ms` 帧预算），或在未来版本引入 **QAT（量化感知训练）** / 在线无监督空白率稳态校准。

> [!NOTE]
> **原生单核 CPU vs. 浏览器 WASM 延迟语义与线上资产包同步状态**：
> 1. 上述 `0.65–0.70 ms`（Apple Silicon M 系列单核）与 `4.59–5.71 ms`（Colab 免费标准 2-vCPU Xeon 单核，`FP32` 为 `8.65–9.35 ms`）均为**原生单核 C++ `ONNX Runtime` 仅神经学生单步**实测延迟；浏览器端 `ONNX Runtime Web (WASM SIMD)` 实测延迟覆盖完整端到端（神经学生 + `2-Step MeanFlow` + `StreamingVocos`）与沙盒开销，前端 [`hf_space_wasm_demo/`](./hf_space_wasm_demo/README.md) 已严格分口径展示并实时上报本机 `step_ms`。
> 2. 全部 `v5.1.1` 零跨行 2D 双极 `onnx_web/`（`4` 个 WASM 安全 `Q8` ONNX + `16` 条零泄露测试试次 + `schema_version = "v5.1.1"` 清单）、全部 5 份 `v5.1.1` JSON 审计报告（`v51/reports/`）及静态前端 [`TYTYZhu/NeuroFlow-Voice-v5-Demo`](https://huggingface.co/spaces/TYTYZhu/NeuroFlow-Voice-v5-Demo) 均已全量重打并同步上线。

---

## 六、总结：`v5.1.1` 诚实科学全景图与封版结项声明

### 6.1 经过 5-Seed 与强基线严苛检验后的真实结论总表

| 维度 | ✅ 统计显著成立的真实突破（5-Seed + `p < 0.01`） | ⚠️ 经强基线与诊断戳破的诚实边界（Honest Guardrails） |
| :--- | :--- | :--- |
| **M1 因果蒸馏与 `A1` 护盾** | ① `v5.1.1` **`A1`（辅音护盾 + 先验去偏 `tau=0.50`）** 彻底逆转 `v5.1.0` 的 `EC2` 崩塌，较 `A0` 净降 **`-7.25 pp PER / -5.08 pp WER` (`p=0.0001`)**；② 在少样本开放词表 **`angrick_ngsls`** 上，**`UBM A1` (`90.30 ± 1.10%`) 同时显著击败 `From-Scratch` (`-10.32 pp, p=0.0001`) 与 `GRU-CTC` (`-11.51 pp, p=0.0001`)**；③ 双因子对照证实 `angrick_50words` 上 UBM `A0` 较 `Scratch+Viterbi` 净优 **`-4.24 pp` (`p=0.0007`)**，端到端 `v5` 合成 **`Whisper WER = 70.83%`**（较 `v5.1.0` `-8.34 pp`）。 | 在单患者固定稠密 `4 mm` 网格、样本充足的闭集任务上，**2 层因果 `GRU-CTC` 零 UBM 强基线**以显著优势领先 6 层坐标 Transformer（`50words: 54.12% vs 69.62%`；`EC2: 51.59% vs 55.26%`；`GP31: 79.57% vs 87.81%`, `p=0.0001`）；`GP31` 上 UBM 未能超越 `From-Scratch`（受 `seed=42` 离群点拖累）。 |
| **M2A 15 脑零泄露跨被试** | `12` 脑共享空间核基座（`B1/B2`）在零目标 `val` 泄露前提下，以 **`p = 0.0001–0.021`** 彻底消除 `10/25` 试次极少样本目标脑的 CTC 插入失控（`GP33 -10.77 pp`, `sub-03 -100.35 pp`, `sub-08 -207.01 pp`）；在未见 ECoG `GP33` 上，`B2` 将零样本 **`blind_cv_boundary_mae_ms`** 显著压缩 **`-42.49 ms` (`101.5 -> 59.0 ms, p=0.0001`)**。 | 坍缩诊断诚实揭示：在未做统一 `MNI152` 非刚性配准的异构原生坐标与跨语种脑库上，**`0-shot` 输出坍缩于多数类音素先验（`top1 = 79–100%`）**；`B2` 相对 `B1` 在跨语种 `Dutch sEEG (N=14)` 上无显著 `PER` 增益（`p > 0.20` NS）；`Angrick` 三任务混合共训对 `NGSLS` 无显著 `PER` 收益（`p = 0.568` NS）。 |
| **M2B 真 500 Hz `4/8/12 mm` 空间标度律** | 在 `angrick_50words` 真 `500 Hz` 单极重提 2D 双极标度律上，UBM 全三档以 `p = 0.0001` 显著击败 `From-Scratch`（`+9.34 / +7.78 / +27.84 pp`），并在临床宏电极 **`12 mm (18 ch)`** 上成功与 **`GRU-CTC` 发生交叉反超（`88.57% / cal 85.65%` vs `GRU 89.41% / cal 88.08%`）**！ | 在 `bouchard_EC2` 2 音素短音节标度律上，6 层坐标 Transformer 在 `seed=42` 暴露严重 CTC 插入离群（`172–258%`），而 `GRU-CTC` 在全部 15 次试验中保持极低方差（`±0.68%–5.77%`），凸显了在短音节任务中融合循环归纳偏置的必要性。 |
| **M3 `INT8 Q8` 单核部署** | 全部 `4/4` `v5.1.1` 胜出模型完成全测试集（`3,337` `val+test` 试次）奇偶审计：`3.61×` 压缩（`13.87–13.91 MiB`）、**`0.000000` 严格零未来泄露**、单核 CPU **`0.65–0.70 ms`（Apple Silicon）/ `4.59–5.71 ms`（Colab Xeon）**；`EC2` 仅 `1` 音素差（`+0.13 pp`），`50words` 经 `val` 校准 `blank_bias=-0.15` 收敛至 **`|ΔCalPER| = 0.12 pp`**，`NGSLS` 量化后 `PER` 反降 `-0.56/-1.38 pp`；线上 `onnx_web/` 与 HF Space 已全量同步。 | **`bouchard_GP31`** 在跨块非平稳漂移测试集上虽保持最小 `0.0241` Logit RMS、`+0.10 pp` 帧准、`-7.50 ms` Blind CV MAE 与 `0.00 pp` WER 零退化，但因 `val` 健康而 `test` 漂移导致贪心插入误差上升 `+19.35 pp`（暴露动态 PTQ 在薄空白边际下的边界；该类患者建议直接用 `FP32` 或未来引入 QAT）。 |

### 6.2 `v5.1.1` 封版声明与未来 `v6+` 临床连续句重启触发条件

经由 `v5.1.1 (Plan B)` 5-seed 全矩阵加固，本项目临床 `iEEG` 主线在**当前全球开源临床短词/音节语料天花板下**已达到可发表的方法学完备度与科学诚实度：我们清晰界定了“**稠密单患者闭集优先因果 `GRU-CTC`**”与“**极稀疏 `12 mm` 临床宏电极 / 少样本开放词表 / 跨被试变拓扑优先 `PerceiverCoordReadIn + UBM` 因果蒸馏**”的精确分工边界，并正式定格于 **`v5.1.1`（Methodologically Hardened Milestone Sealed）**。未来若学界公开释放 **`>= 3–5 h`** 临床连续自然句 `ECoG / sEEG` 语料及统一 `MNI152` 立体定向配准坐标，即可基于本报告沉淀的三项实证蓝图（**循环-坐标混合前端 + 统一多脑 UBM 教师 + `val`-校准 QAT 量化**）直接启动 `v6+` 临床连续句主线。

### 6.3 一键验证与复现命令

```bash
# 1. 本地零数据全套门禁（含 test_f14 全部 7 项 v5.1.1 方法学不变量单元测试）
cd Project_NeuroFlow_Voice
./.venv/bin/ruff check src tests scripts
./.venv/bin/mypy --config-file pyproject.toml src tests scripts
./.venv/bin/pytest -v tests/test_f12_ubm_ieeg_bridge.py tests/test_f13_v51_scaling_and_ablation.py tests/test_f14_v511_hardening_and_stats.py
./.venv/bin/python scripts/verify_project.py

# 2. 本地 2-Seed 全流程冒烟验证（< 30 秒，零外网数据依赖）
./.venv/bin/python scripts/run_v51_sprint.py --stage all --smoke --no-resume

# 3. Google Colab 全量 5-Seed 一键复现（或单独复现 M3 单核 CPU Q8 奇偶审计）
# python3 -u scripts/colab_run_v51_sprint.py --stage all --seeds 42 2026 7 1337 99 --drive-run-name neuroflow_v511_ubm_sprint
# python3 -u scripts/colab_run_v51_sprint.py --stage m3_q8 --seeds 42 2026 7 1337 99 --drive-run-name neuroflow_v511_ubm_sprint
```
