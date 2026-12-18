# SCFlow 实验结果

本目录收录已核实的正式结果和试跑产物。原 COCO × WikiArt 清单共 800 组，由 100 张内容图与 8 种风格组成。三张有序参考图的路径保存在归档中的原始清单。

| 范围 | 实际覆盖 | 结果文件 |
| --- | --- | --- |
| 107 推理优化与消融 · 2026-12-18 | A5、A2、A3、A4、去正交残差各 800 对，另有重建版校园展示 240 对。附运行参数、逐样本和分流派指标、输出文件指纹与离线复核脚本。 | [结果与对照图](server107-2026-12-18/README.md) · [比较表](server107-2026-12-18/comparison.csv) · [运行记录](server107-2026-12-18/records.zip) · [校验值](server107-2026-12-18/SHA256SUMS) |
| D/E/F 单参考积分消融 | 固定 1 步、固定 4 步、自适应 1/4 步各 800 组。每组有结果总表和逐样本 CSV。含官方特征测试 3,000 条、独立阈值校准 5,600 条、复现配置和复核回执。 | [正式结果归档](scflow-def-verified-2026-11-26.zip) · [复核报告](scflow-def-verification.md) · [固定 1 步汇总 JSON](scflow-1step-summary.json) |
| A 单参考早期试跑 | 8 组原始预测图、CLIP 特征、逐样本日志、指标和清单。 | [单参考试跑](scflow-1step-pilot.zip) |
| A/B/C 融合试跑 | B 和 C 各 8 组，包含预测图、CLIP 特征、日志、配置和逐样本权重。A 列取历史固定 1 步结果中的对应 8 张图。 | [融合试跑](scflow-multiref-pilot-af270ee.zip) · [A/B/C 对照图](scflow-multiref-pilot-comparison.png) |
| 单对图片部署验证 | 固定 1 步的首轮真实输出及运行记录。 | [样图](scflow-baseline-smoke.png) · [运行记录](scflow-baseline-smoke-run.json) |

历史自适应 F 组用的是端点相对 L2 差异。B/C 由提交 `af270ee` 生成，固定 Euler 1 步和种子 `2025`。C 组以余弦相似度做 softmax，温度为 `0.1`。相应的配置与命令见[试跑说明](../docs/style-fusion-ablation.md)。

三组正式原始预测已发布到 [D/E/F 原始结果 Release](https://github.com/LynncX/scflow-style-lab/releases/tag/scflow-def-raw-2026-12-04)。D/E 各提供 8 个 ZIP 分包。F 提供 800 条独立原始记录与恢复脚本，复用与 D 逐字节一致的 800 张图和 2,400 份 CLIP 向量。GitHub 的 19 个附件均已核对 SHA256。

服务器原件保存在 `107` 的 `/data/wang/XuanyiLi/Results/`。每个实验目录的 `predictions/` 下有 800 张图和 2,400 份 CLIP 特征。

- D 对应 `scflow_coco_wikiart_v1_1step_512`
- E 对应 `scflow_coco_wikiart_v1_4step_512`
- F 对应 `scflow_coco_wikiart_v1_adaptive_1v4_512`

B/C 各 800 组正式结果及跨方法主表尚无已核实的交付物。各文件的字节校验值见 [SHA256SUMS](SHA256SUMS)。
