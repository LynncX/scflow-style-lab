# SCFlow Style Lab

基于 [SCFlow](https://github.com/CompVis/SCFlow)（流匹配）的图像风格迁移课程项目。
核心思路：不重训任何权重，只改推理链路，将单参考 1 步 Flow Matching 基线推向可用质量（见[方法](#方法)）。

## 方法
本节配置对应[实验结果](#实验结果)中的主方法。

流水线如下，改进集中于三个环节（★ 标注处）：

```mermaid
flowchart TD
    C["内容图"] -->|"CLIP"| CC["内容向量"]
    S["同流派参考图 ×3"] -->|"CLIP 融合 ★"| SV["风格向量"]
    CC --> F["Flow Matching<br>一步生成潜变量"]
    SV -->|"正交残差注入 ★"| F
    F -->|"Midpoint 2 步 SLERP"| Z["DDIM 反演重绘 ★"]
    Z --> D["UnCLIP 解码 ★"]
    D -->|"prompt 与 CFG 引导 ★"| O["512×512 输出"]
```

- **CLIP 融合 + 正交残差**（风格向量 ★）：三张参考图融合以抑制单图噪声；注入前剔除与内容向量平行的分量，避免参考图中的无关内容渗入画面。α = 0.40 控制风格强度。
- **DDIM 反演**（生成起点 ★）：由内容图确定性反演得到初始噪声，替代随机噪声，输出可复现、结构稳定。
- **解码引导**（★）：空正向 prompt + 负向 prompt 抑制照片质感，CFG 6.2，缓解过饱和与流派坍缩。
- **Midpoint + SLERP**：Flow 求解器，与原 Euler 4 步计算量相同、轨迹更稳。

四个环节均可通过配置独立开关（见 `configs/`）。

## 实验结果

在 107 服务器上完成 6 组实验，共 4,240 个样本；主实验为 COCO × WikiArt 的 800 对配对、8 个流派。同一输入（目标流派：新艺术）在基线与本文方法下的输出对照：

| E · 单参考 4 步基线 | A5 · 本文完整方案 |
| --- | --- |
| ![E 基线](results/server107-2026-12-18/examples/E.png) | ![A5](results/server107-2026-12-18/examples/A5.png) |

更多对照（各消融配置与校园实拍组）见[结果文档](results/server107-2026-12-18/README.md)。

| 组别 | 参考图 | ArtFID ↓ | Style FID ↓ | LPIPS ↓ | DINOv2 ↑ | Top-1 ↑ |
|---|---:|---:|---:|---:|---:|---:|
| E · 单参考 4 步基线 | 1 | 29.761 | 15.415 | 0.8130 | 0.2886 | 18.0% |
| A4 · 加正交残差 | 3 | 22.531 | 15.030 | 0.4055 | 0.4436 | **16.9%** |
| **A5 · 完整方案** | 3 | **21.972** | **14.790** | 0.3915 | 0.4771 | 15.5% |

主要结论：感知质量（ArtFID / LPIPS / Style FID）优于 4 步基线，但风格命中率（Top-1）未超过单参考基线；正交残差是风格强度与内容保持之间的取舍开关。消融与逐流派分析见[结果文档](results/server107-2026-12-18/README.md)。

所有结果带 SHA-256 指纹与逐样本记录，可离线复核：

```bash
python results/server107-2026-12-18/verify.py
```

## 目录结构

```
src/            # runner（实验调度）、worker（隔离子进程）、backends/（SCFlow 与对比方法）、evaluation/（评测输入校验）
configs/        # 基线、A5 主方法、消融、runner 实验配置
patches/        # 上游源码修复
manifests/      # 上游版本固定
scripts/        # 冒烟、预检、评测入口、服务器实验脚本
results/        # 实验归档（server107-2026-12-18/ 为主实验）与复核脚本
tests/          # 单元测试
third_party/    # SCFlow 源码（含本地补丁）
```

## 快速上手

本地模拟运行需要 Python 3.10+ 和 Git。PyTorch 张量测试在缺少依赖时跳过。真实推理依赖见 `requirements.txt`，上游源码可用 `python scripts/bootstrap.py --prepare` 准备。

```bash
PYTHONPATH=src bash scripts/check.sh          # mock 闭环
PYTHONPATH=src python -m unittest discover -s tests
```

下列命令演示模拟生成、断点续跑和评测输入校验。

```bash
PYTHONPATH=src python src/runner.py configs/experiments/mock_adain.json \
  --out-dir runs/mock_adain --resume
```

```bash
python scripts/evaluate.py runs/mock_adain --allow-simulated
```

## 服务器运行

按 [环境说明](ENVIRONMENT.md) 准备依赖、模型权重和图片清单。

```bash
python -m pip install -r requirements.txt
python scripts/download_assets.py --group ckpt
python scripts/check_gpu.py
python scripts/preflight.py configs/baseline_scflow.yaml
PYTHONPATH=src python src/runner.py configs/baseline_scflow.yaml \
  --out-dir runs/baseline_1step --resume
```

### 如何选择积分方式和参考图

`src/runner.py` 默认按配置中的 `num_steps` 固定积分。可用 `--set scflow.integration=adaptive --set scflow.adaptive_threshold=0.05` 复现二档基线。这里的 0.05 仅为示例。设置 `num_steps=1`，先计算一步预测，两个终点的均方根差严格超过阈值才从起点重算四步。最终只解码一次，`nfe` 包含试算与重算的实际速度网络调用。

| 参考方式 | 配置字段 | 每条样本所需的字段 |
|---|---|---|
| 单图 | `scflow.style_fusion=single` | `style_path` |
| 三图自动融合 | `scflow.style_fusion=mean/weighted/content_aware` | `style_path` 与三张不同的 `style_paths`，首张与单图一致。依次对应等权、CLIP 相似度加权、加入内容相似度。仅 `content_aware` 可缺省列表回退单图。 |
| 清单指定融合 | `scflow.fusion=mean/weighted` | 用 `style_paths` 代替 `style_path`。默认等权，指定 `weighted` 时须给出对应的非负 `style_weights`，总和须大于零。 |

两个融合配置互斥。以下清单配合 `--set scflow.fusion=weighted` 时，实际权重为 0.75 和 0.25。

```json
{"sample_id":"pair01","content_path":"c.png","style_paths":["s1.png","s2.png"],"style_weights":[3,1]}
```

每次运行在输出目录中写入 `config.json`、`records.jsonl`、`run.json` 和 `predictions/`。真实 SCFlow 的逐样本 `provenance` 包含融合权重、终点差异、回退标记和最终步数。预检、断点续跑和评测导出使用同一套输入规则，所有参与计算的图片都纳入哈希校验。模拟运行不验证真实画质或自适应计算量。

## 后续计划

- 跑通 AdaIN / StyTr² / StyleID 的真实 GPU 推理，核对与原版实现的数值等价，形成四方法公平对比表
- 统一四个方法的预处理协议
- 提升风格命中率：当前 Top-1 以表现主义为主、巴洛克尚未命中，目标追平单参考基线（18.0%）
- 补充多种子与跨数据集实验，检验结果稳定性
- 执行可选 P3 实验
- 实现前后端演示服务（方案见开题文档）
