# A2-X 与生产质量诊断集成（2026-12-01）

本文件记录五项研究成果的生产集成状态。A0（`risk_model="mixture"`）仍是默认；A2-X r=3 是显式可选模式，未切换默认。

## 1. 集成状态

| 项目 | 状态 | 生产落点 |
|---|---|---|
| A2-X r=3 方向风险 | 已集成 | `dsm_registration.observation_covariance("selected")`、`planimetric.estimate_planimetric` |
| GLS 求解器解耦 | 已集成 | `gls.py`：`build_gls_system` / `solve_gls_system` / `solve_regularized_rbf` |
| 数值稳定性诊断 | 已集成 | `gls.diagnostics`（basic + extended）、`summary.quality_diagnostics.solver` |
| 空间质量诊断 | 已集成 | `application/quality.py`：匹配、观测、场、边界、映射、阵列拓扑、块留出（含隔离式变体） |
| 候选歧义诊断 | 已集成 | `quality.matching_quality`，逐 tile 复用现有 top-5/风险候选 |
| 统一质量报告 | 已集成 | `dsm_registration_quality/v2`，`basic`/`extended`，独立 `--quality-json` |

## 2. A2-X 调用

```python
from registration_algorithms.application import (
    FinalPipelineInputs, PlanimetricInputs, run_final_pipeline,
)

run_final_pipeline(FinalPipelineInputs(
    world=world,
    planimetric=PlanimetricInputs(
        visible_dsm=visible_dsm, thermal_dsm=thermal_dsm,
        visible_world=world, risk_model="a2x-r3",
    ),
    visible_ortho=visible_ortho, thermal_ortho=thermal_ortho,
    output_json=output_json,
    quality_level="extended",
    quality_json=quality_json,
))
```

CLI：

```bash
python3 tools/run_3d_residual_mapping_pipeline.py --result-dir <run> \
  --risk-model a2x-r3 --quality-level extended --quality-json quality.json \
  --visible-dsm ... --thermal-dsm ... --visible-ortho ... --thermal-ortho ...
```

A2-X 算子：

```text
Σ_i = B [ Σ_k π_ik (C_ik^px + δ_ik δ_ik^T) ] B^T + σ0² I
B = diag(r, -r),  π_ik = softmax(50 ρ_ik),  r = 0.1 m, σ0 = 0.05 m
```

- 决策搜索半径保持 2 m；3 m 风险池只改观测精度；
- 结构重排确认的 tile 保留候选自身协方差；其余 tile 使用上式；
- 局部 Hessian 与候选散布在搜索帧内相加后统一变到 EN；修复前散布项未过 `B`，E/N 相关项符号与局部项相反，2026-12-01 已修正。A0 mixture 路径未改；
- CLI 默认使用 2% 面积目标、不设固定 40 m 上限（run296 = 41.8 m），`--planimetric-tile-m` 仅作可选上限；
- `shadow_a2x=True` 继续以 A0 交付并记录 A0/A2-X 差异；
- A2-X 的 records、accepted、ambiguous、invalid_displacements、漂移域和结构状态与 A0 逐站一致（见验收 JSON）。

## 3. GLS 接口与数值等价

`gls.py` 负责：

- `build_gls_system(kernel, residual, precision, ridge)`：构造 2N×2N 正规方程；`precision` 是已乘拟合权重的 (a,b,d)；
- `solve_gls_system(system)`：生产 `np.linalg.solve`；奇异时显式 `lstsq` 回退并记录 `solve_status`/`solve_fallback`；
- `solve_regularized_rbf(...)`：构造+求解+诊断的唯一入口；
- `whitened_design(...)`：2N×2N 白化设计，供 SVD/有效自由度审计；
- `diagnostics(...)`：基础诊断常开，扩展诊断按需。

run296 A0 数值等价（与生产场同一算子重建）：

| 指标 | 结果 |
|---|---:|
| 系数最大绝对差 | 9.01e-15 m |
| 系数中位绝对差 | 1.27e-15 m |
| 正规方程归一化后向误差 | 4.94e-17 |
| 白化设计重建 normal 最大差 | 4.44e-15 |
| 白化设计重建 rhs 最大差 | 4.44e-16 |

## 4. 数值与空间诊断

`summary.quality_diagnostics` 分段：

- `matching`：主峰 cc、候选数、次峰/竞争、主次分离、最小候选间距、mode 质量、周期歧义、搜索边界、选中峰来源、结构状态/替换、风险矩阵特征值与主方向；逐 tile 列表 + 聚合计数；
- `observation`：NN P50/P90、凸包面积/顶点、最大覆盖空洞（含采样步长）、有效观测数、方向风险特征值、ambiguous/search/period 计数；
- `solver`：观测/RBF 中心数、正规方程维度、实际 tile/step/kernel/ridge、精度迹、精度有限/对称/正定、后向误差、求解状态；扩展含条件数、特征值、白化奇异值谱、`d_eff=Σσ²/(σ²+ridge)`、有效自由度比例、条件噪声增益；
- `field`：组件中心与边界修正后的 Jacobian det 统计、非正数量/位置、局部尺度、异常形变、支撑分级；扩展含加密网格采样（记录步长/样本数）与 2×2 空间块留出；
- `boundary`：核心场 vs 最终场差、补偿启用比例、P50/P95/max、边界观测数/占比、局部 bin 拟合数；
- `mapping`：源/场/目标/保守逐点与组件覆盖、热像正射 alpha、最近观测、Jacobian、阵列最近邻反转/间距变化/阵列内位移离散、grid 分数；
- `performance`：`planimetric_s`、`mapping_s`、`quality_s`、`total_s`。

`basic` 是默认；`extended` 才计算条件数/特征值/SVD/有效自由度/噪声增益/加密网格/块留出。诊断异常写入 `quality_diagnostics.error`，不阻断映射；诊断不改变准入、覆盖或坐标。

## 5. 六站验收

冻结基线与当前工作区逐站逐点比较（**修复前算子**；2026-12-01 修正 E/N 相关项符号后，A2-X 坐标相对冻结基线最大变化为 run296 1.63 px ≈ 31 mm、run302 3.91 px ≈ 66 mm，A0 不变）：

| 站 | 面板 | A0 坐标最大差 | A2-X 坐标最大差 | A0/A2-X 保守变化 |
|---|---:|---:|---:|---:|
| run247 | 490 | 0.0 | 0.0 | 0 |
| run277 | 5,285 | 0.0 | 0.0 | 0 |
| run290 | 1,577 | 0.0 | 0.0 | 0 |
| run294 | 2,241 | 0.0 | 0.0 | 0 |
| run296 | 8,295 | 0.0 | 0.0 | 0 |
| run302 | 915 | 0.0 | 0.0 | 0 |

（差值在 1e-15 m 量级，表中按 0 计。该等价性只对修复前算子成立。）

参考点（30 个目视点，修复前算子测得；验证点集已在清理中删除，修复后需重建才能复评）：

| 指标 | A0 | A2-X r=3 | 冻结目标 |
|---|---:|---:|---:|
| 30 点累计 | 6.016 m | 5.056 m | 5.056 m |
| 12 点调参 | 1.465 m | 1.447 m | — |
| 18 点留出 | 4.551 m | 3.609 m | 3.609 m |
| 留出中位 | 258 mm | 183 mm | 183 mm |

## 6. 性能

- run296 A0：总 24.2 s；`quality_s` 1.68 s（basic）/ 1.57 s（extended），约 6.4%；
- 六站 basic `quality_s` 0.06–1.68 s；A2-X 与 A0 使用相同的 2 m 决策搜索，风险池只多一次 3 m 候选提取；
- GLS 扩展诊断只在 `extended` 或 `--spectral-qa` 时做 SVD/特征分解；基础诊断复用 fit 中间量。

## 7. 复现、回退

```bash
# 测试
cd photo-bridge && PYTHONDONTWRITEBYTECODE=1 python3 -m pytest -q   # 135 passed

# 六站回放（示例：A0 + A2-X）
python3 tools/run_3d_residual_mapping_pipeline.py --result-dir outputs/run296 \
  --risk-model a2x-r3 --quality-level extended --quality-json /tmp/q296.json \
  --visible-dsm .../visible_dsm.tif --thermal-dsm .../thermal_dsm.tif \
  --visible-ortho .../visible_ortho.tif --thermal-ortho .../thermal_ortho.tif
```

回退：

- A0：不传 `--risk-model`（默认 mixture）；
- 关闭诊断：`--quality-level off`；
- 回退代码：`git checkout -- photo-bridge/registration_algorithms/...`（未提交改动）；
- A2-X 与 A0 的决策/准入/结构重排完全一致，回退只切换观测精度，不改变候选池或选中位移。

## 8. 工件

- `outputs/a2x_integration/acceptance_summary.json`：六站验收、决策不变量、GLS 等价、性能；
- `outputs/a2x_integration/quality_run296_a0_basic.json` / `quality_run296_a0_extended.json` / `quality_run296_a2x_basic.json`：质量报告示例；
- 复跑脚本：`tools/run_3d_residual_mapping_pipeline.py`。
