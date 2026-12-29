# SCFlow 校园照片的联合自适应推理

这次改动解决两件事。其一，照片与画风共同决定积分预算。其二，生成器会沿着原图的反演轨迹保护轮廓。模型权重、团队原始仓库与既有课程实验保留原样。

## 借鉴的实现和论文

在 2026 年 12 月 28 日核对了仓库公开的三个分支头。下表固定到具体提交，便于小组复核。

| 分支 | 已检查的实现 | 本次采用的部分 |
|---|---|---|
| [codex/scflow-baseline-512 · 4de98a9](https://github.com/LynncX/scflow-style-lab/blob/4de98a9f6fccbc88ce247c754aabf925b2fa9302/src/backends/scflow.py) | `fuse_styles`、`endpoint_gap`、`integrate`。试算后依据端点差异决定是否追加计算，并记录网络调用次数。 | 保留逐次计数。归一化端点差异，加入结构和画风距离，复用首次速度。 |
| [codex/scflow-member2-fusion · d440271](https://github.com/LynncX/scflow-style-lab/blob/d4402714ec3ff7edddb1276cd3eb32d4a6554874/src/backends/style_fusion.py) | 内容感知的三参考融合、向量长度校正、球面插值与正交风格残差。 | 直接复用这些算子，保留每对的三幅画权重。 |
| [master · 35848da](https://github.com/LynncX/scflow-style-lab/blob/35848da13712aeaa1ca08fcdb7ae4f0c82416ec9/src/backends/scflow.py) | 核对了主干的多参考、求解器和内容反演接口。与本地工作分支相关算法实现一致。 | 采用兼容的特征、反演与解码接口。固定档对照都用同一种求解器。 |

[SCFlow 原论文](https://openaccess.thecvf.com/content/ICCV2025/papers/Ma_SCFlow_Implicitly_Learning_Style_and_Content_Disentanglement_with_Flow_Models_ICCV_2025_paper.pdf) 将内容和风格信息映射到特征空间，为比较两支落点提供了依据。特征相近仍可能产生不同的桥梁和船只。为保留具体位置，参考 [SDEdit](https://arxiv.org/abs/2108.01073) 的加噪强度取舍与 [DiffEdit](https://arxiv.org/abs/2210.11427) 的区域约束和反演思路，引入按空间和时刻变化的原图潜变量回注。这里用多尺度梯度生成软掩码，未引入文本差分模型或额外训练。三信号公式与重绘规则是本项目的工程设计。

## 一张照片如何生成

1. **结合参考画**。对每幅画计算它与画派均值的余弦相似度，再加上它与内容图相似度的 0.5 倍。除以温度 0.05 后做 softmax，三项权重加起来为 1。按权重融合并校正向量长度。
2. **估计难度**。将照片中央方裁，取两种尺度的灰度梯度幅值的几何平均 G。三个原始信号依次为 mean(log(1+32G))、1−cos(内容, 融合画风)、2‖a−b‖/(‖a‖+‖b‖)。a、b 是首次速度预测向前走完整区间时两支的落点。它们的相对距离属于经验信号，没有理论上的误差上界保证。
3. **分配积分步数**。每项按校准集的第 5、95 百分位缩放并裁到 [0,1]，得到 s、d、g。难度为 0.4s+0.3d+0.3g。超过校准难度的第 25、50、75 百分位，每超过一条增加一步。得分恰好等于分界时留在较低档。只用 02、04、26、30、36、38 这 6 张照片的三种配对校准。其余 18 张用于组内留出检查。全部照片曾用于校园展示，留出检查只针对本轮校准。
4. **复用预测**。等距 Euler 首步用已计算的速度除以所选步数。用 PyTorch 前向钩子核对速度网络的真实调用次数。每个固定档独立求出特征。与自动档同档且张量完全相等时，固定档才复用该次解码。两支落点经球面插值和 α=0.5 的正交残差得到最终条件。
5. **保护边缘**。基于 G 在 8×8 区域内按最大值 65%、均值 35% 聚合，归一化后平滑。页面可叠加的 96×96 权重图是缩放前的空间掩码，进入生成器时双线性缩到实际潜变量尺寸。反演与去噪各 D=8+round(4s) 步，重绘强度 D/25。去噪每次更新后，按 M×(0.44−0.10s)×(0.22+0.78k/(D−1)) 与同一时刻原图潜变量混合。M 为当地空间权重，k 从 D−1 递减到 0。稀疏场景少重绘，既有边缘保护更强。该设置允许局部造型变化。

## 实验口径

- 初试固定单向 12 步、峰值 0.23+0.10s。查看校准照片 26 的船体变形后，改用上面的自适应重绘规则。两批输出分开保存。画面上的积分步数与解码的 D 分开统计。
- 每批 24 张照片 × 3 个画派 × 6 种设置，共 432 条新记录，含 360 次独立图像解码。`joint` 为联合方案，`plain` 使用相同特征和步数，关闭潜变量回注。`fixed1` 至 `fixed4` 只固定积分步数。另有 72 条旧二档结果，历史配置同时变化，适于整体对照。
- 以原图为参照核对轮廓 F1、模糊 SSIM、DINOv2、LPIPS，再看同一 648 张参考画的八类检索结果。保留历史评测的中央裁剪和缩放口径。固定档、等预算随机分配与关掉保护的对照回答不同问题。详情见 [离线评测说明](README-evaluation.md)。
- 离线工作台展示 GPU 预生成结果，上传新照片时先执行浏览器本地预览。使用 [在线推理入口](LIVE.md) 后可以提交给配置好的 GPU 服务器运行同一套联合模型。首次速度复用减少的是 Flow 调用，反演、解码与缓存另计。

## 服务器环境

公开仓库包含实验脚本和原始校准参数。仅运行 CPU 测试需 Python 3.10+、NumPy、Pillow、OpenCV、SciPy 和 scikit-image，在仓库根执行 `python -B -X utf8 -m unittest discover -s joint`。重跑生成还需 Linux、Bash、可用的 NVIDIA 驱动、已安装 SCFlow 依赖的 CUDA 环境，以及另行准备的下列材料。

| 变量 | 默认目录或文件 | 用途 |
| --- | --- | --- |
| `SCFLOW_DATA` | `$HOME` | 下级 `Results/scflow_campus_closeout_v1/generation/` 包含原始 `plan.json` 和清单对应的 24 张照片、9 张参考画 |
| `SCFLOW_LAB` | `$HOME/scflow-style-lab` | 已配置的项目环境，提供下列解释器、缓存与评测器的默认路径 |
| `SCFLOW_SRC` | `$SCFLOW_DATA/Experiments/scflow-member2-8fd7494` | 已部署的实验源码，含 `src/backends`、`third_party/scflow_pkg` 和 `ckpts` 下的 `scflow_last.ckpt`、`sd21-unclip-l.ckpt` |
| `SCFLOW_PYTHON` | `$SCFLOW_LAB/.venv/bin/python` | 已装 PyTorch、SCFlow 和相关依赖的 Python |
| `XDG_CACHE_HOME`、`HF_HOME` | `$SCFLOW_LAB/.cache`、`$XDG_CACHE_HOME/huggingface` | 本地缓存，含 `$XDG_CACHE_HOME/clip/ViT-L-14.pt` 和离线模型资源 |
| `SCFLOW_EVALUATOR` | `$SCFLOW_LAB/runs/setup/fixed4_benchmark` | 仅批量评测需要，含原版 `evaluate.py`、依赖及 648 张检索参考画 |

三个启动脚本都加载同目录的 `env.sh`。可在服务器环境中导出变量，或在部署目录创建仅限本人读写的 `.env`，以 Bash 赋值语句填写所需绝对路径。该文件会被 Bash 执行，只使用可信内容，不提交本机配置。示例路径需按实际目录调整。

```bash
SCFLOW_DATA=/srv/scflow/data
SCFLOW_LAB=/srv/scflow/lab
SCFLOW_SRC=/srv/scflow/source
```

在线服务使用 [frozen/config0.json](frozen/config0.json) 的 18 对样本校准值。文件保留历史 `run_signature`、源码和权重摘要。发布版 `run107.py` 仅调整了未配置 `SCFLOW_DATA` 时的默认路径。在线服务接受原始脚本或精确匹配发布版 SHA-256 的脚本，同时核对其余代码和权重。请保持 `joint/` 内脚本和冻结记录的 LF 换行。新批量实验按实际脚本生成自己的签名和 `config0.json`，不会更新冻结记录。

**上游版本和换行**　冻结记录对应提交 `8fd7494` 的独立检出。其中 `src/backends/style_fusion.py`、`third_party/scflow_pkg/scflow/trainer_module.py` 和 `third_party/scflow_pkg/scflow/ldm/models/diffusion/ddim.py` 按 CRLF 换行计算字节摘要。主线融合模块已有后续改动，直接把当前仓库设为 `SCFLOW_SRC` 会触发源码校验失败。在包含该提交的仓库中，可以按下面的方式准备一个全新的源码目录。已有原实验环境时可跳过检出。核验命令只检查源码和校准记录，首次加载模型时另行核对权重。

```bash
cd joint
source ./env.sh
# 仅在目标目录尚不存在时执行。随后按上表准备模型、缓存和校园素材。
git -c core.autocrlf=true worktree add --detach "$SCFLOW_SRC" 8fd7494
"$SCFLOW_PYTHON" -B -c 'from live_worker import load_config; print(load_config()["run_signature"])'
```

## 复现

复制整个 `joint/` 到空的独立实验目录，配置上述环境。在该目录下执行以下命令。双卡实验需要 GPU 0 和 1，启动时每卡至少有 12,000 MiB 空闲显存。每次更换配置或代码版本都需使用新的实验目录。

```bash
source ./env.sh
"$SCFLOW_PYTHON" -B masks107.py
bash start.sh 0 1
# 将下面两个数字替换成上一步输出的两个 worker PID
bash finish.sh 12345 12346
```

`finish.sh` 等待两进程退出，完整核验后输出 `full.zip`，再算 `metrics.csv`。将这两个文件放到本地 `scflow-style-lab` 的相邻目录 `SCFlow-联合选步保真-20261228`。解包与核验可单独运行。严格评测还需要[历史校园结果和原图](README-evaluation.md)，工作台构建需要[前端说明](../web/README.md)列出的其他实验材料。本地从仓库根执行以下命令。

```powershell
$study = '../SCFlow-联合选步保真-20261228'
python -B -X utf8 -m unittest discover -s joint
python -B -X utf8 joint/pack107.py --unpack "$study/full.zip"
python -B -X utf8 joint/verify.py $study
python -B -X utf8 joint/analyze.py $study --strict
python -B -X utf8 joint/budget.py $study
python -B -X utf8 web/build.py --archive
node web/smoke.cjs
python -B -X utf8 web/check_archive.py
```

浏览器验收需本机 Node.js、Playwright、Chromium 或 CHROME_PATH，见 [工作台说明](../web/README.md)。
