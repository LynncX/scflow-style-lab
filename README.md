# SCFlow Style Lab

基于 [SCFlow](https://github.com/CompVis/SCFlow) 的图像风格迁移课程项目。工作台支持上传照片、选择或上传参考画、对比原图与结果、查看自适应决策、下载作品和参数。推理沿用已有模型权重。

**[工作台使用与构建](web/README.md) · [上传推理部署](joint/LIVE.md) · [联合自适应算法](joint/README.md) · [校园实验报告](results/joint-2026-12-28/report.md) · [第二轮探索](results/opt-round2-2026-12-29/README.md) · [第三轮独立盲测与单因素消融](results/opt-round3-2027-01-01/README.md) · [第四轮双路自注意力突破 CG-DPFlow](results/opt-round4-2027-01-02/README.md)**

## 工作台如何自适应

同一画派在不同照片上可以选出不同步数。模型先按内容为参考画分配权重，再根据照片结构复杂度、内容与画风的特征距离、首次预测的两端差异，在 1 至 4 步之间分配计算量。解码时沿原图轮廓保护建筑、桥梁和船等细节，允许局部造型变化。

- **已有课堂演示包**　完整解压后打开 `index.html`。选择「立体主义」，依次切换荷花池、天鹅湖、银杏大道、和平楼，查看四种选步和保护区域。上传新图后，浏览器先提供本地配色预览。配置好 GPU 服务后可在实时面板调节**风格强度 $\alpha$（`0.20–0.80`）**与**轮廓保护倍率（`0.00–1.50×`）**（后端亦兼容可选锐化指数 `mask_gamma`），点击「开始迁移」运行 SCFlow。
- **从源码开始**　完整工作台依赖[五组实验素材](web/README.md#从仓库启动)。仓库保留源码、冻结校准参数、逐组指标与复核工具。模型权重、原始照片、工作台大包和 SSH 配置由部署者另行准备。

### 校园实验结果

24 张照片与 3 个画派构成 72 对。自动选中 1、2、3、4 步的数量依次为 19、7、23、23，共调用速度网络 194 次。该统计只覆盖 Flow 积分，整图还需要反演和解码。以下结果来自未参与本轮校准的 18 张照片，共 54 对。

| 方案 | 平均 Flow 调用次数 | 边缘 F1 ↑ | DINOv2 ↑ | LPIPS ↓ |
|---|---:|---:|---:|---:|
| 联合自适应 | 2.7593 | 0.9161 | 0.7565 | 0.2160 |
| 相同步数关闭轮廓保护 | 2.7593 | 0.9066 | 0.6734 | 0.2571 |
| 固定 1 步 | 1.0000 | 0.9209 | 0.7787 | 0.2063 |
| 等预算随机分配的期望 | 2.7593 | 0.9167 | 0.7592 | 0.2153 |

开启轮廓保护后，54 对中有 50 对的边缘 F1 提高。单独看步数分配，现有样本未显示相对[等预算随机分配](results/joint-2026-12-28/budget.md)的稳定画质优势。完整[逐组数据](results/joint-2026-12-28/analysis.csv)包括 432 条新实验记录和 72 条历史对照。

以下命令可在无需 GPU 和原图的情况下复算两份报告。需要 Python 3.10+、NumPy、Pillow、OpenCV、SciPy 和 scikit-image。逐图核验另见[完整评测流程](joint/README-evaluation.md)。

```bash
python -B -X utf8 results/joint-2026-12-28/verify.py
python -B -X utf8 results/server107-2026-12-18/verify.py
python -B -X utf8 results/opt-round2-2026-12-29/analyze_inverted_policy.py
python -B -X utf8 results/opt-round3-2027-01-01/verify.py
python -B -X utf8 results/opt-round4-2027-01-02/verify.py
python -B -X utf8 -m unittest discover -s joint
python -B -X utf8 -m unittest web.test_serve
```

> 仓库已配置 [GitHub Actions 离线核验工作流](.github/workflows/ci.yml)，在无 GPU 环境下自动执行 mock 闭环、全套单测、公开归档数据复算及前端脚本语法检查。

## 基准实验方法
本节介绍 COCO × WikiArt 主实验的 A5 配置。校园工作台采用上文的联合方案，两组实验独立统计。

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

## 基准实验结果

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
joint/          # 联合选步、轮廓保护、冻结校准、GPU 推理服务与评测
web/            # 工作台前端、SSH 本机网关、打包与浏览器验收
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

- **第四轮双路自注意力扩展（CG-DPFlow）已完成独立盲测归档**：[`joint/dual_path.py`](joint/dual_path.py) 以纯非侵入式钩子将 SCFlow 全局流匹配与 U-Net 解码层轮廓门控自注意力风格 K/V 注入、钟形时序调度与频域高频锚定协同（零修改冻结哈希）；在 20 对全新未见留出校园图上全面外推「风格 × 结构 × 耗时」Pareto 前沿（详阅 [`results/opt-round4-2027-01-02/README.md`](results/opt-round4-2027-01-02/README.md)）。下一步将在新数据集上独立验证轮廓密度归一化高频锚定，消除高密纹理图的过度锁边。
- 提升多流派风格检索表现：核查参考画自身命中率与按流派混淆矩阵，改善非表现主义流派（立体主义、巴洛克、印象派）的首位命中率，并结合人眼盲评交叉验证
- 持续完善多基准对比与预处理统一（8 种外部对比与校园融合结果已归档于 `codex/fusion-paper-20261230` 分支），补充多种子稳定性测试
