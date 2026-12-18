# SCFlow 推理优化总结与 107 服务器实验交接方案

> **2026-12-18 执行记录**　已按提交 `8fd7494` 完成 P0、P1 和重建版 P2，合计 4,240 个样本。见[正式评测、消融和复核说明](results/server107-2026-12-18/README.md)。下文保留原交接方案和本地试验数据。可选 P3 未执行。

> **适用仓库**：`scflow-style-lab`  
> **核心结论**：我们在**不重新训练任何模型权重**的前提下，对 SCFlow 的推理与 UnCLIP 解码链路完成了 **4 项协同改进**（100% 确定性、零额外参数、默认全部关闭完全向后兼容）。**不需要重跑原有基线和外部对比方法**，只需在 107 服务器上按 **P0 → P1 → P2** 优先级补跑新方案与关键消融行即可。

---

## 一、我们具体改进了什么？（4 项核心 + 2 项工程修复）

### 1. 确定性 `v-prediction` DDIM Inversion（核心突破）
- **原版痛点**：原版 UnCLIP 解码从纯随机噪声 `x_T = None` 从头重绘，导致建筑严重变形甚至旋转 90°（`LPIPS ≈ 0.85`）；即使改用随机 `SDEdit`，仅换一个随机种子（`2025 → 2026`）`LPIPS` 就会剧烈波动 `0.56 ↔ 0.48`。
- **改进做法**：
  - 修复了上游 `DDIMSampler.encode` 针对 SD2.1-UnCLIP 的 **2 个真实 bug**：① 反演时间步误用循环下标 `i` 而非 `ddim_timesteps[i]`；② 缺少 `v-prediction → eps` 转换（`predict_eps_from_z_and_v`）。
  - 启用 `use_ddim_inv=True`、`sdedit_strength=0.60`、`ddim_steps=25`（有效 15 步前向反演 + 15 步逆向去噪），从内容图潜变量确定性地沿 ODE 轨迹反演后再做风格解码。
- **效果**：100% 消除随机种子方差，建筑轮廓与边缘大幅锁死（在 8 张未见图上 `LPIPS` 较随机 SDEdit 再降 `-0.114`，`SSIM` 从 `0.367` 升至 `0.535`，`Edge-Sim` 从 `0.680` 升至 `0.794`）。

### 2. 范数保持正交风格残差（Orthogonal Style Residual，$\alpha = 0.40$）
- **原版痛点**：紧空间反演保住了结构，但会导致风格变淡（退化为接近原图）；直接加大风格向量权重又会把参考图里的无关物体（如猫、人物）带入建筑画面。
- **改进做法**：在 CLIP `ViT-L/14` 球面上，剔除风格向量中与内容向量平行的分量，仅注入**纯正交风格方向**，并缩放回 UnCLIP 原先校准的范数半径 $r = \frac{1}{2}(\|p_0\|_2 + \|p_1\|_2)$：
  $$s_{\perp} = \frac{u_s - \langle u_s, u_c \rangle u_c}{\|u_s - \langle u_s, u_c \rangle u_c\|_2}, \qquad z_{\text{target}} = r \cdot \frac{u_m + \alpha \, s_{\perp}}{\|u_m + \alpha \, s_{\perp}\|_2}, \quad \alpha = 0.40$$
- **效果**：留一消融（`LOO_No_Ortho`）移除该模块后，风格相似度骤降 `-0.0593`、综合得分暴跌 `-0.1199`，证实它是「紧反演不退化为原图」的关键支点。

### 3. 去偏空 Prompt + 去照片感负向 Prompt + 适中 CFG
- **原版痛点**：原版写死了 `cfg_scale = 10.0` 与 `prompt = "detailed, high-quality, 4k"`，导致画面过饱和、锐化偏现代，且 72%–78% 输出坍缩到单一 `Expressionism` 流派（`Impressionism` / `Post_Impressionism` 为 0%）。
- **改进做法**：清空正向偏置 prompt（`prompt = ""`），设置 `negative_prompt = "photograph, photorealistic, raw photo, blurry, distorted, watermark"` 抑制低重绘时的原图偷懒，将 `cfg_scale` 调整为 `6.2`。

### 4. Flow ODE / 多参考抗噪融合 + 显存/兼容性工程修复
- **二阶 ODE + SLERP**：Flow 阶段用 `Midpoint (2 步 = 4 NFE)` + 球面插值 `SLERP`（与原版 `Euler × 4` 等计算量）。
- **多参考抗噪融合**：`content_aware`（内容感知 + 质心一致性）+ `norm_preserve`（范数保持）。在 3 张同风格 + 1 张跨风格离群图实测中，离群权重从 `0.250` 压至 **`0.00585`（抑制 42.7×）**，范数保持 **`1.000`**（`mean` 会缩水 `7.8%`）。
- **工程修复**：`sd21-unclip-l.ckpt` 已内置全部 294 个 OpenCLIP 文本编码器参数，跳过重复联网下载；无 `xformers` 时自动回退 PyTorch 原生 SDPA；`noise_augmentor` 与 AdaIN 增加 `fork_rng` 严格 RNG 隔离。

---

## 二、本地 RTX 4060 实测证据（为什么要跑 107）

- **8 张完全未见中南校园图消融**（`csu_03 / 09 / 12 / 18 / 25 / 30 / 33 / 38`）：
  - `A0 原版基线` → `A5 最终方案`：`LPIPS` **`0.8472 → 0.4871 (-42.5%)`**、`SSIM` **`0.0792 → 0.5125 (6.47×)`**、`Edge-Sim` **`0.4482 → 0.7733 (+72.5%)`**、`CLIP-Content` **`0.5848 → 0.6011`**、综合多指标 `MultiQ` **`0.4782 → 0.6069 (+0.1287)`**、单图耗时 **`12.2s → 7.7s (1.58× 提速)`**。
- **中南 30 景 × 2 风格（60 张全量）**：`LPIPS = 0.4614`、`SSIM = 0.5321`、`Edge-Sim = 0.7752`、`CLIP-Content = 0.6283`、`CLIP-Style = 0.6553`（相对原图风格增益 `+0.1742`）。
- **需要 107 服务器补齐的原因**：本地仅有 `cubism` 与 `drip` 2 种风格，缺少 `COCO × WikiArt 800 对` 正式 8 流派数据与 `ArtFID / Style FID / DINOv2 / Style Top-1` 正式评测指标。

---

## 三、107 服务器实验方案（分级优先级）

> **公平性硬性要求**：① 必须使用与原版 SCFlow 基线（`D: 1-step` / `E: 4-step`）**完全相同的 800 对 JSONL manifest**、相同随机种子 `2025` 和相同指标评测脚本；② 原有基线与队友外部对比方法**无需重跑**；③ 所有命令已封装在 `scripts/run_server107_experiments.sh` 中，默认开启 `--resume` 断点续跑且关闭 `stage_offload`（107 大显存 GPU 上无需 CPU 搬运，速度更快）。

| 优先级 | 实验组 | 配置文件 | 样本规模 | 预计耗时（单卡 4090/A100） | 用途 |
| :---: | :--- | :--- | :---: | :---: | :--- |
| **P0（必跑）** | **`A5_full_ours`（主方法）** | `configs/scflow_optimized.yaml` | `COCO×WikiArt 800` | ~20–40 min | **直接填进主实验表**，与原版 SCFlow 及外部方法对比 `ArtFID / FID / LPIPS / DINOv2 / Style Top-1` |
| **P1（强烈建议）** | `A2_sdedit_debias` | `configs/ablation/A2_sdedit_debias.yaml` | `800` | ~15–25 min | 消融：随机 SDEdit + 去偏 CFG |
| **P1（强烈建议）** | `A3_ddim_inv` | `configs/ablation/A3_ddim_inv.yaml` | `800` | ~20–40 min | 消融：确定性 DDIM Inversion 替换随机 SDEdit |
| **P1（强烈建议）** | `A4_plus_ortho` | `configs/ablation/A4_plus_ortho.yaml` | `800` | ~20–40 min | 消融：加入正交风格残差（无负向 prompt） |
| **P1（强烈建议）** | `LOO_no_ortho` | `configs/ablation/LOO_no_ortho.yaml` | `800` | ~20–40 min | 留一消融：从 A5 去掉正交风格残差 |
| **P2（展示加分）** | **中南 30 景 × 8 流派** | `configs/scflow_optimized_csu30.yaml` | `240` | ~8–15 min | 论文/PPT 8 流派校园定性展示图（需同步 `dataset/csu_campus_v1`） |
| **P3（算力富余）** | `A0/A1` 复核 + 多参考/$\alpha$ 敏感性 | `scripts/run_server107_experiments.sh p3` | `6 × 800` | ~2–3 h | `mean` vs `weighted` 融合、`alpha=0.2/0.6` 及严格同机基线复核 |

---

## 四、给组长的 3 步操作指令

### 第 1 步：同步改动文件到 107 服务器
需同步的文件（已验证全部向后兼容，不涉及 `member3-external-baselines` 外部方法）：
- **代码**：`src/backends/base.py`、`src/backends/scflow.py`、`src/backends/style_fusion.py`、`src/runner.py`
- **SCFlow 内核**：`third_party/scflow_pkg/scflow/trainer_module.py`、`third_party/scflow_pkg/scflow/ldm/models/diffusion/ddim.py`、`third_party/scflow_pkg/scflow/ldm/models/diffusion/dpm_solver/sampler.py`、`third_party/scflow_pkg/scflow/ldm/modules/diffusionmodules/model.py`、`third_party/scflow_pkg/scflow/ldm/modules/encoders/modules.py`
- **配置与脚本**：`configs/scflow_optimized.yaml`、`configs/scflow_optimized_csu30.yaml`、`configs/ablation/`（7 个 YAML）、`scripts/test_scflow_optimizations.py`、`scripts/run_server107_experiments.sh`
- **数据集（仅跑 P2 时需要）**：`dataset/csu_campus_v1/`

### 第 2 步：一键运行（建议先跑 `p0` 看主实验指标，再跑 `p1` / `p2`）
```bash
cd /path/to/scflow-style-lab
export CUDA_VISIBLE_DEVICES=0
export MANIFEST_800=/path/to/coco_wikiart_800.jsonl   # 填与原版基线完全相同的 800 对 manifest 路径

# 0. 快速自检（约 5 秒，验证向后兼容与配置解析）
bash scripts/run_server107_experiments.sh preflight

# 1. P0：必跑主实验（A5_Full_Ours）
bash scripts/run_server107_experiments.sh p0

# 2. P1：核心 4 组消融实验（A2 / A3 / A4 / LOO_No_Ortho）
bash scripts/run_server107_experiments.sh p1

# 3. P2：中南 30 景 × 8 流派展示图（240 张）
bash scripts/run_server107_experiments.sh p2
```

### 第 3 步：运行已有评测脚本并回传结果
对 `runs/server107_opt_v1/` 下生成的各个目录，使用项目**现有的正式评测脚本**计算并汇总：
1. `ArtFID ↓`、`Style FID ↓`、`LPIPS ↓`、`DINOv2 ↑`、`Style Top-1 / Top-3 ↑`（以及各流派的 per-class 分布，重点看 `Impressionism` / `Post_Impressionism` / `Realism` 是否脱离 0%）。
2. 各目录内的 `run.json` 与 `summary.json`（含 `total_ms`、`decode_ms`、`peak_vram_mb`、`nfe`）。
3. **P0 跑完即可先发一份 `ArtFID / FID / LPIPS / Style Top-1` 结果**，确认无误后再继续跑 P1/P2。
