# 校园联合实验离线复核

在 `scflow-style-lab` 下运行。将 `D:\实验\joint` 替换为本次实验的输出目录。脚本仅在该目录写入或更新 `analysis.csv`、`summary.json`、`report.md`，不改动历史实验。

```powershell
python -B -X utf8 -m unittest joint.test_analyze -v
python -B -X utf8 joint/analyze.py 'D:\实验\joint' --strict
```

CPU 复核依赖 NumPy、Pillow、OpenCV、SciPy 和 scikit-image。默认从项目上一级读取历史数据，移动项目后可加 `--workspace 'D:\课程设计\03-项目工作区'`。不需要 GPU 或联网。

## 输入与核验

- `rows0.jsonl`、`rows1.jsonl` 等分片逐行记录 `sid, photo, style, arm, steps, sha256`。照片编号如 `26`，画派为 `Art_Nouveau`、`Cubism`、`Impressionism`。每个 `sid` 对应 `images/{sid}.png`，须为 512×512 RGB，SHA-256 取 PNG 文件的字节哈希。
- 新实验共 24 张照片 × 3 个画派 × 6 组，合计 432 条。动态联合方案 `joint` 与去掉结构保护的 `plain` 逐对使用相同步数，`fixed1` 到 `fixed4` 各固定 1 到 4 步。同一照片下相同哈希的图像仅计算一次，保留各组记录。重复的样本编号或同组重复照片与画派、步数不合规、已登记图片缺失及校验失败均中止评测。
- 对 `run107.py` 的扩展记录，脚本还核对各分片的 `run_signature`、实际调用次数 `nfe` 与同一配对的动态步数 `chosen`。若固定组标注 `decode_reused=true`，其步数和哈希必须与对应的联合组一致。
- 可选 `metrics.csv` 按 `sid` 合并 `dino, lpips, hit8, target_cos`。如表中还带有照片、画派、组别、步数或哈希，会与分片交叉核对。每项指标单独按有效数据统计，未提供的值留空。请确认新旧检索使用同一画库及特征模型，再作跨批比较。
- 历史 `old_adaptive` 使用 `SCFlow-自适应验证-20261215/结果表/校园逐对.csv` 的 `selected` 与 `*_shared` 指标。选 1 步时取该目录的 `GPU/fixed1`，选 4 步时取 `SCFlow-结题-校园实验/generation/scflow`。两者均按 `images/{style}/campus_{photo}.png` 定位。原照来自 `SCFlow-结题-校园实验/generation/inputs`。若存在历史的 `records.jsonl` 和 `campus_source_rows.csv`，按其中对应哈希复核。
- `--strict` 要求以上 7 组各有 72 对。缺组时仍列出已核验记录，退出码为 2，缺少的组合列在 `summary.json` 的 `missing`。省略此选项可检查部分批次。只有 `complete=true` 表示图像覆盖完整，外部指标覆盖率需另看 `metric_n`。若输入校验出错，应先修复后再运行，避免沿用之前的报告。

## 如何读结果

先看 `report.md` 留出集，再看校准集和总体。校准照片编号为 02、04、26、30、36、38，每张的三种画派都进入同一组。留出集 18 张共 54 对，校准集 6 张共 18 对。`analysis.csv` 保留逐图结果、步数、分组和哈希，图像覆盖完整时应有 504 条数据记录。

`summary.json` 下的 `splits.holdout.arms.joint` 给出留出集联合方案的均值、四档步数频数和逐指标样本量。`splits.holdout.paired.plain.f1` 是同照片、同画派的联合方案减去消融方案的 F1 差值。每项只取两边都有数值的配对，`wins` 统计差值大于零的数量，`ties` 统计等于零的数量。对步数和 LPIPS，正差表示数值增大。按照片整簇有放回抽样 2,000 次，种子 2025，保留抽中照片对应的所有有效画派，取 2.5% 与 97.5% 分位数。少于两张照片时不报告区间。校准集结果用于描述，多个对照未作多重比较校正。

沿用校园空间结构评测的原照 EXIF 转正、中央正方形 Lanczos 裁剪至 768、半像素双线性缩放至 512。按 BT.601 亮度计算 Canny 边缘（σ=1，阈值 0.10/0.20），双向欧氏距离允许 3 像素偏差。两图均无边缘时 F1 为 1，只有一边有边缘时为 0。亮度先做 σ=1.5 高斯模糊，再用 11×11 高斯窗口（σ=1.5）和总体协方差计算 SSIM。

`rgb_mae` 比较输出与对齐并按最近偶数规则取整的原图 RGB，按通道平均绝对差除以 255。`copy=1` 仅表示全部像素逐通道相同，无法识别所有近似复制。偏色或噪点也会增大像素差。判断画风请结合八类检索命中率和目标余弦、本轮样张与原照。步数仅描述积分预算，耗时需单独实测。旧自适应可能同时改变推理配置，评估结构保护优先使用相同步数的 `plain`。

## 动态选步的等预算对照

完成严格复核后，运行 `python -B -X utf8 joint/budget.py 'D:\实验\joint'`。脚本读取 `analysis.csv`，在同目录写入 `budget.md` 和 `budget.json`。合成测试命令为 `python -B -X utf8 -m unittest joint.test_budget -v`。

留出集与总体各自打乱照片和画派组合之间的步数，保留该集合内动态方案的四档频数及总步数。若总计 N 对，其中有 nₖ 对分配 k 步，则任意一对分到 k 步的概率为 nₖ/N。以此为权重对四个固定步数组的均值求和，即为随机分配的精确期望。报告列出动态均值减去该期望的差，LPIPS 为负差时表示动态方案更接近原照。参与加权的任一档缺测时，对应期望留空。结果仅描述本批差异，无法推断统计显著性或端到端加速。
