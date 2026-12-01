# 生产算法分析：可见光—热像 DSM 平面配准（photo-bridge）

分析日期：2026-12-01　分析对象：工作区未提交状态（HEAD `82a176a` + 未跟踪的 `application/quality.py`、`A2X_INTEGRATION.md`）
分析方式：全文精读 + 独立数值实验 + 真实数据重放。所有数字均可由文中命令或行号复核。

---

## 0. 结论摘要

1. **算法的本质**是"站点级漂移场"：170 块量级、40 m 量级的瓦片 ECC 平移观测 → 一个全局相似项 + 一个**低维**高斯 RBF → 边缘局部修正 → 面板刚体平均。它不是像素级稠密形变场，也不是三维重建。
2. **RBF 的有效自由度远低于名义规模**：run296 的 340 维 GLS 系统里，**280 个特征值严格等于 ridge（0.1）**，白化设计数值秩 174/340，`d_eff=15.31/340`（4.5%）。核矩阵 K（L=104.5 m，站点 365×239 m）本身数值秩 90，谱从 74 衰减到 0。
3. **ridge 不是数值装饰，而是模型复杂度的旋钮**：λ 0.1→1e-8 时最大系数从 0.077 m 涨到 115.7 m，同一面板坐标的预测差最大 0.39 m、RMS 0.115 m。文档把它当"系数岭"描述，实际承担带宽选择。
4. **位移域门限是固定半径**：6 个站点工件的域协方差**最小特征值全部恰好等于 0.25 m² 下限**。run296 的域半径恒为 1.628 m，实测剔除 20/190（10.5%）粗差（最大偏离 12.3 m），但 1.6 m 以内的系统性错配全部放行；50/50 双峰时域会整体失效（子代理实测保留 20/20）。
5. **支撑门把 25% 的栅格判为 unsupported**：当前默认（重放 run296）`grid_field_fraction=0.7495`，而冻结工件是 0.9789。差异来自 2026-11-30 的"凸包 + D"硬门替换旧的 `d_min≤2T`，工件未随之重生成。
6. **边界修正不是边缘微调，而是覆盖 78.4% 交付点的常规修正**：run296 上 143/170 瓦片落在 2T=83.6 m 带内，10 个局部 bin（每边 2–3 个），修正量 p50 0.023 m / p95 0.195 m / max 0.416 m，且**用全场的样本内残差拟合**。文档已把"未做 grouped cross-fit"列为已知限制，但没说明它作用于绝大多数交付点。
7. **生产工件已经与当前代码不同步**：`outputs/run296` 记录的是 tile 40.0 m、kernel 100.0 m、无结构重排（`structure: null`）、无 `support_class` 字段的旧结果；用当前默认参数重放同一站点得到 tile 41.8 m、kernel 104.5 m、重排 12 条 qualified、保守点 41400→41281。面板坐标实测量级：热像 UV p50 2.17 px / max 9.14 px，EN p50 41 mm / max 175 mm，`component_conservative_valid` 变化 39 块。README/CURRENT_ALGORITHM 里"run296 = 41.8 m"与工件内容矛盾。
8. **精度证据的边界**：唯一的外部精度是 `acceptance_summary.json` 里的 30 个目视点（A0 合计 6.016 m、中位 0.191 m；A2-X 5.056 m / 0.135 m）。生成该指标的脚本与验证点集已随研究目录删除，**仓库内无法复算**。仓库内最接近泛化误差的独立量是 2×2 空间块留出 **RMSE 0.500 m（p50 0.377）**，即瓦片级位移的跨块预测误差约为单面板中位误差的 2.6 倍。
9. **单观测失败是 fail-open**：只有 1 条观测时，场返回恒等零位移、`supports_points` 全 True、`support_confidence`=0，但仍可作为 `field_supported` 通过交付门（已实测）。小于 6 条观测只触发缩 tile 重试，不阻止交付。
10. **文档三层不同步**：`CURRENT_ALGORITHM.md` ≈ 代码；`ALGORITHM_MATH_MODEL.md` 仍描述旧模型（40 m 上限、`d_min≤2T` 支撑、逆 Hessian"不进入生产"、`<3 观测不做支撑权重`）；`outputs/` 是更旧的配置。三者同时被 README 当作"生产现状"引用。

---

## 1. 任务、数据与契约

### 1.1 输入输出

| 输入 | 说明 |
|---|---|
| `visible_dsm.tif` / `thermal_dsm.tif` | 同投影米制 CRS（`load_grid` 强制校验，`dsm_registration.py:51-58`） |
| `visible_ortho.tif` / `thermal_ortho.tif` | 用于结构重排打分；热像正射的 affine 定义交付 UV |
| `world_model.json` | 每块组件的 `center_xyz` 与 4 角（可见光 EN） |

输出（`visible_to_thermal_mapping_result.json`）：每块组件 center+4 corners 的可见/热像 EN、UV、位移、三态有效、支撑分级、位置不确定度、保守交付标记，加七段质量诊断。

### 1.2 站点尺度（`outputs/*` 工件）

| run | tile (m) | L (m) | 观测 | 剔除 | 面板点 | 保守点 | 面板 | grid 支撑率 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 247 | 10.2 | 25.5 | 127 | 21 | 2450 | 2450 | 490 | 0.938 |
| 277 | 34.8 | 87.0 | 189 | 27 | 26870 | 26350 | 5285 | 1.000 |
| 290 | 28.4 | 71.0 | 88 | 11 | 7885 | 7885 | 1577 | 0.762 |
| 294 | 20.2 | 50.5 | 140 | 16 | 11500 | 11105 | 2241 | 0.980 |
| 296 | 40.0（旧）/41.8（当前） | 100/104.5 | 170 | 28（旧）/20（当前） | 41475 | 41400/41281 | 8295 | 0.979/0.749 |
| 302 | 11.8 | 29.5 | 111 | 42 | 6085 | 4426 | 915 | 0.975 |

站点短边 239 m、长边 365 m，公共网格 0.1 m。可见光正射比热像正射大一圈（386×253 m vs 365×239 m），**场只在 DSM 交集上有观测**，这是 25% 栅格 unsupported 的根源。

### 1.3 关键契约

- 覆盖判定用**热像 DSM 原生网格**（`mapping.py:69-75`），不是热像正射 alpha；UV 用热像正射 affine。
- 支付策略：五点原始（未修正）位置全 nodata 的组件不进 payload（`mapping.py:252-274`）。
- 诊断不得改变坐标：`final_pipeline.py:116-119` 兜住质量报告异常，仅写 `quality_diagnostics.error`。

---

## 2. 生产链路

```text
CLI(PipelineConfig)                       tools/run_3d_residual_mapping_pipeline.py:111-148
 └ run_final_pipeline                    application/final_pipeline.py:76-150
    ├ estimate_planimetric               application/planimetric.py:239-369
    │   ├ load_grid + adaptive_tiling    dsm_registration.py:45-86 / planimetric.py:193-235
    │   ├ register（最多 3 次 attempt）   dsm_registration.py:611-701
    │   │   ├ _register_tile × N         dsm_registration.py:174-360
    │   │   ├ masked_ecc_surface（6 FFT）masked_ecc.py:59-113
    │   │   └ apply_displacement_domain   dsm_registration.py:502-532
    │   ├ rescore_structure              planimetric.py:416-464 → ortho_structure.py
    │   └ fit_regularized_field          residual_model.py:217-289 → gls.py
    ├ compute_mapping                    application/mapping.py:60-213
    │   ├ panel_points（刚体 5 点均值）   forward_mapping.py:102-236
    │   ├ grid_mapping / _grid_summary   forward_mapping.py:249-399
    │   └ evaluate_boundary_field        boundary_field.py:159-258
    └ build_quality_report               application/quality.py:665-695
```

时间占比（run296 重放 25 s）：planimetric ≈ 14.3 s、mapping ≈ 8.5 s、quality ≈ 1.6 s（`quality_run296_a0_extended.json:performance`）。

---

## 3. 观测层：tile、相关、候选

### 3.1 网格与掩膜

`load_grid` 取两幅 DSM 包围盒交集，按 0.1 m 重投影（双线性），有效掩膜 = 有限 ∧ 在 `elevation_range_for` 值域内（`dsm_sampling.py:46-80`，默认 (-100, 80) m，站点高程中位数越界时以中位 ±90 m 重建窗口）。联合掩膜 `J = Jv ∧ Jt`，无效像元置 0 并靠掩膜排除，不以零值参与归一化。

### 3.2 tile：2% 面积，无上限

`target_px = sqrt(0.02·W·H)/r`，偶数化后 `step = tile/2`（`planimetric.py:211-221`）。**代码没有 40 m 上限**，`PLANIMETRIC_TILE_M = None`（`run_3d_residual_mapping_pipeline.py:32`）；run296 得 418 px = 41.8 m，step 20.9 m，170 个网格 tile + 76 个边界 tile。

细节：`requested_tile_m` 路径（`planimetric.py:218-220`）未做偶数化，奇数 tile 会让 `tile//2` 的实际重叠变成 50.5%，且 2× 降采样窗口 ≠ tile/2。默认路径不受影响。

### 3.3 掩膜归一化相关（本层最扎实的部分）

`masked_ecc_surface` 用 6 次 `rfft2` 一次性得到 `M_s, C_v, C_t, C_vv, C_tt, C_vt`，全部定义在同一 `M_s(x)=J(x)J(x+s)` 上（`masked_ecc.py:86-107`），并要求重叠面积 ≥ 50% 零滞后面积（`:96-97`）。子代理用逐像素暴力重算在 3 个 lag 上**逐位一致**，说明没有"整块零填充污染"的经典缺陷。

符号约定自洽：`ρ(s)` 比较的是 `v(x)` 与 `t(x+s)`，所以 s 就是"可见光像素加上 s 落到热像"，`dx=r·sx, dy=-r·sy`（`dsm_registration.py:89-97`），合成实验（热像内容南移 3 px、东移 5 px）恢复 `(+0.504, -0.310)`，真值 `(+0.500, -0.300)`。

### 3.4 粗初值与 prior

`findTransformECC(MOTION_TRANSLATION, 200 次 / 1e-7, gaussFilt=5)` 在 1/2 分辨率上解平移，2× 还原（`dsm_registration.py:201-210`）。实测降采样粗初值误差 < 0.05 px，而它只用于给 20 px（2 m）圆盘定心，精度绰绰有余。

**问题**：`first_n = (first - first.mean()) / first.std()` 用的是**整块**统计（含 nodata 0），而纹理门用 `first[mask].std()`（`:197-200`）；ECC 也未传 `inputMask`。masked_ecc 模块开头明确批评的正是"整块比较含零填充"这种做法，粗初值这一步没有遵守同一原则。ECC 失败时静默 `prior=(0,0)`（`:206-209`），会把"峰落在原点"的 tile 混入定域用的无争议集合。

### 3.5 候选与观测协方差

- top-5 **只在 prior 圆盘内**取（`:224-226`）；盘外全局峰只喂 `alias_conflict` 诊断位（`:220-231`），自 2026-11-26 起不参与筛选。
- 亚像素抛物线插值解析式正确并钳制 ±0.5 px（`masked_ecc.py:153-166`）。
- 归一化逆 Hessian：`_peak_curvature` 在整数 3×3 上取二阶差分，要求 `-H` 正定，否则返回 `eye(2)`；`_peak_covariance` 再把**均值方差归一到 1 px²**（`masked_ecc.py:135-150`）。后果：尖峰与钝峰得到同一个 `[[1,0],[0,1]]`，只保留各向异性、丢弃曲率尺度；峰在窗口边界时与正常峰数值不可区分。
- 单峰退化：top-5 只有 1 个候选时 `Σ_px=0`，协方差完全由 `σ0=0.05 m` 托底。run296 **140/170** 条观测是单候选，`direction_risk.sigma_e_m` 的 p50 恰好 0.05、p90 0.098 —— 也就是说 82% 的观测精度是常数，所谓"2×2 协方差 GLS"只对 30 条观测真正起差异化作用。
- A2-X（`risk_model="a2x-r3"`）把池扩到 3 m、`selected` 分支里**局部 Hessian 过 B=diag(r,-r)、候选散布不过 B**（`dsm_registration.py:142-155`）。同一候选池实测 off-diagonal：mixture −0.0236、selected +0.0273。文档承认这是"冻结工件使用的算子"，但一个协方差里混两个坐标系使 E/N 相关项不可解释。

### 3.6 权重

`w_i = cc_i · vf_i^1.5 / n_i · s_i`（`residual_model.py:238-263`）。`n_i` 是 tile/8 格网对每个 footprint 的覆盖计数（run296 实测 min 2.52 / 中位 6.84 / max 10.04），`s_i = exp(-½(δ_i/δ0 −1)²)` 是最近邻支撑因子。文档称"少于 3 条观测不做支撑权重"（`ALGORITHM_MATH_MODEL.md:597`）**代码里没有实现**；N=1 时 `δ=inf → s=0`，正是下文 fail-open 的来源。

另需注意 `n_i` 的离散化：覆盖计数用 `floor`/`ceil` 取整（`residual_model.py:102-120`），一个 41.8 m footprint 落到约 10×10 格而非 8×8，整体计数偏大约 40%（与真实重叠数 4 相比偏大更多），且极差达 4 倍。也就是说 `1/n_i` 这项不仅在均衡真实重叠，也把栅格化误差带进了权重。

---

## 4. 位移域：唯一的准入筛选

### 4.1 实现

二维 KDE（`h=0.8N^{-1/6}`，`S_0` 为逐轴 MAD，下限 0.15 m）→ 中位数 + 10–90 分位 7×7 多起点 mean-shift（确定性）→ Mahalanobis 椭圆迭代 ≤8 轮（`χ²₂,₀.₉₉₅=10.5966`），协方差**特征值**下限 0.25 m²（`dsm_registration.py:447-491`、`:377-400`）。自 2026-11-30 起先用 `candidate_unambiguous`（无竞争峰且未触搜索边界）定域、不足 8 条回退全部观测，再用同一椭圆筛全部观测（`:502-532`）——这一点与文档一致且确实落地。

### 4.2 实测（run296，当前默认）

| 指标 | 值 |
|---|---|
| 域中心 | (0.0414, −0.2368) m |
| 协方差 | diag(0.2500, 0.2502) → **两个特征值都贴在下限** |
| 半轴 / 半径 | 1.6276 / 1.6284 m，radius 3.2552 |
| 定域观测 | 144（clean） |
| 原始记录 | 122 网格 + 68 边界 = 190 |
| 剔除 | 20（10.5%），最大偏离 12.3 m |
| Mahalanobis² 分位 | 1.43 / 3.57 / 11.86 / 78.9 / 604（p50/p75/p90/p95/max） |

六站工件的域协方差**最小特征值全部恰好 0.25**（247: 0.375/1.95；277: 0.250/0.383；290: 0.250/0.250；294: 0.250/1.196；296: 0.250/0.268；302: 0.250/0.438）。结论：**下限在全部站点 binding**，"99.5% 椭圆"实际上是"永远不窄于 ±1.63 m 的圆/椭圆"，只拦 ≥1.6 m 的粗差；1.6 m 以内的系统性错配（面板阵列 2–4 m 周期的一半、遮挡造成的半周期错配）全部放行。

### 4.3 失效模式

子代理构造 50/50 双峰（间隔 2.5 m）：median 落在两簇之间的低谷 → `MAD(dx)` ≈ 半簇间距 → `S_0` 极大 → 首轮椭圆吞下两簇 → `Cov(全部)` 再撑大 → **20/20 全部保留**，半轴 1.63 × 4.08 m。40/60 才降到 12/20。即：唯一准入门在"整站对半错配"时完全失效，而这些错配观测会以满权重进入 GLS（GLS 只做光滑，不剔除）。

另：tile 按 50% 重叠布设（step = tile/2），相邻 tile 共享一半像素、对角共享 1/4，二维上每个观测与约 8 个邻居强相关；而 KDE 的 `h`、`MIN_OBSERVATIONS=8`、χ² 椭圆都按独立同分布处理。名义 170 条观测的有效独立样本量明显低于 170（二维 50% 重叠下通常按 ~1/4 量级估），域统计因此偏乐观、带宽偏小。

---

## 5. 场模型（核心）

### 5.1 形式与参数化

\[ T(p) = p + f(p),\quad f(p)=B(p-p_c)+t_0+g(p),\quad B=\begin{pmatrix}u&-v\\v&u\end{pmatrix} \]

`p_c` 取被接受瓦片中心的算术均值（`residual_model.py:237`），不是域中心；内部存 `B,t_0,p_c`，序列化输出 `A=I+B`、`t_abs=t_0−B·p_c`（`:336-344`）。往返与 v1 legacy 路径实测误差 0.0 / 4e-15，无符号错误。

相似项用**加权最小二乘 + 4 轮硬阈值**（不是 Huber IRLS）：阈值 `max(3·1.4826·MAD, 0.5 m)`，离群权重 0.2，内点不足一半时整轮回退（`:123-169`）。

RBF：`K_ij=exp(-‖p_i−p_j‖²/2L²)`，`L=max(2.5W_t, 4δ0)`，ridge 0.1，2N×2N 分块正规方程（`gls.py:82-112`），用 `np.linalg.solve`（LU）。精度先按 `median(½tr)` 归一化再乘 `w_i`（`residual_model.py:196,274`），所以 λ 与协方差绝对尺度无关——这是本层最正确的尺度处理。

### 5.2 数值结构（run296 A0 extended 实测量）

| 指标 | 值 | 含义 |
|---|---:|---|
| 观测 / 中心 / 维数 | 170 / 170 / 340 | 正规方程 2N×2N |
| 正规阵条件数 | 3.23e3 | **是 λ 撑出来的假健康值** |
| 特征值 = λ 的数量 | **280/340**（1e-9 内） | 82% 的方向只有 ridge |
| 谱 < 0.11 的比例 | 94.1% | 同上 |
| 白化设计数值秩 | 174/340 | 真实秩远小于 340 |
| 白化设计保留条件数 | 1.3e13 | 正规方程再平方 → 26 位损失 |
| `d_eff` | **15.31 / 340（4.5%）** | 有效拟合方向约 15 |
| 条件噪声增益 | p50 1.24 / max 1.83 | 观测白噪声到 RBF 的放大，尚可 |
| 核矩阵 K 谱 | 74.1 → 0，秩 90 @1e-12 | L 与站尺度同量级导致近奇异 |

**结论**：名义上"170 个中心的连续位移场"，实际只有约 15 个自由度的趋势项。20–60 m 尺度的真实漂移无法表达，误差被推给边界模型或直接落在交付坐标上。

### 5.3 ridge 敏感性（实测）

在 run296 的真实 170 条观测上重拟合：

| λ | max\|coef\| | 相对 λ=0.1 的预测 RMS | 最大坐标差 |
|---:|---:|---:|---:|
| 0.1 | 0.077 m | — | — |
| 1e-2 | 0.221 m | 0.031 m | 0.074 m |
| 1e-4 | 1.436 m | 0.093 m | 0.352 m |
| 1e-8 | 115.7 m | 0.115 m | 0.393 m |

无 ridge 时 K 的 λ_min ≈ −4.2e-15，正规方程在 `np.linalg.solve` 下会真正奇异；子代理实测 λ=1e-8 时外插预测从 0.05 m 变到 −0.06 m，全程无任何告警。**ridge 0.1 事实上是模型选择参数（等价于核谱截断），不是"数值稳定项"**，但代码只校验 `ridge>0`，文档也只写"系数岭 0.1"。

### 5.4 已经被实现、却没被使用的更优求解器

`gls.py:155-181` 的 `whitened_design` 给出 2N×2N 白化设计（Cholesky 逐观测），`DᵀD+λI` 与生产正规阵实测差 1.8e-15，即**代数等价**。用它的 QR/SVD 求解可以把条件数从 1e13 量级降到 1e6，但当前只用于诊断。

### 5.5 少观测 fail-open（实测）

```text
fit_regularized_field([1 条观测]) →
  gradient = 0, translation = 0, coefficients = 0
  weights = [0.0], support_confidence = 0
  但 supports_points([[1000,2000],[1010,2000]]) = [True, True]
```

原因是 `_weighted_displacement_similarity` 把 0 权重替换成 1.0（`:135`），同时 `support = exp(-½((inf/tile)−1)²) = 0` 把 precision 全清零，只剩 ridge。`field_support_mask` 只看 `weight>0 ∧ nearest≤D`，而这里 `weight`（核密度）恒 >0、`nearest=0`、`hull=None` 走退化分支得到 margin=0 → interior。结果是"零位移且保守有效"的组件。生产入口只要求 `accepted` 非空（`planimetric.py:305-311`），`MINIMUM_ACCEPTED_TILES=6` 只触发重试，不阻止交付。

---

## 6. 支撑与不确定度

### 6.1 硬支撑

```text
field_supported = (weight > 0) ∧ (nearest ≤ D) ∧ (hull_margin ≤ 0.5·T)
D = min(30, max(10, 0.30 × 短边)) = 30 m（短边 239 m）
```
（`forward_mapping.py:402-414`，与 CURRENT_ALGORITHM §4 一致；与 ALGORITHM_MATH_MODEL §4.2 的 `d_min≤2T` 不一致。）

| 分级 | run296 面板点 |
|---|---:|
| interior | 36889 |
| edge（凸包外 ≤ 0.5T） | 4457 |
| extrapolated | 0 |
| unsupported | 129 |

栅格层面：`grid_field_fraction = 0.7495`，`grid_unsupported_fraction = 0.2505`。凸包 10 顶点、54841 m²，只覆盖 DSM 交集（87272 m²）的 63%——tile 中心内缩半块 + 边界 tile 被域剔除共同造成。**这是"保守交付"的主要代价**，而旧工件（`d_min≤2T=83.6 m`）只有 2.1%。

### 6.2 连续支撑与位置不确定度

`S(p)=Σw_i·exp(−‖p−p_i‖²/2(T/2)²)/Σw_i`（`residual_model.py:446-462`）：run296 面板点 p50 = **0.036**，最大 0.088。因为观测间距 20.9 m 恰好等于 T/2，S 永远到不了 1；这个量没有自然尺度，作为"置信度"会误导（0.036 不代表 3.6% 可信）。文档已声明"不设 C_min"，但没说明它的量纲含义。

`position_sigma(p) = hypot(r/√N_eff, r·min(max(h,0)/D,1))`（`:584-589`）：r 是**全站**残差中位模长（0.184 m），p50 = 0.153 m、p90 = 0.198 m。它是预算不是置信区间，且不含边界修正的不确定性。

---

## 7. 边界局部修正

### 7.1 结构

每条边按切向 bin（`bin = 2T = 83.6 m`，半窗 2T，拟合 taper 4T）拟合"法向 + 切向 + 法向×inward"线性模型，最小 4 个 tile，ridge 0.01（`boundary_field.py:105-156`）。查询时：切向在相邻 bin 间线性混合，四角按到边距离平方反比混合、幅度取最强参与边的 taper，`α(s)=(e^{−s²/2T²}−e^{−2})/(1−e^{−2})` 在 2T 处归零（`:192-256`）。

**名不副实**：设计矩阵每边只有 3 列非零（E/W 边用列 [0,2,4]，N/S 边用列 [1,3,5]），实测 `rank=3, cond=inf`，`lstsq` 靠最小范数静默兜底。文档"每个 bin 6 个系数"（CURRENT_ALGORITHM §5）应改为 3 个可辨识系数。

### 7.2 实测（run296）

| 指标 | 值 |
|---|---|
| 带内 tile（≤2T） | 143/170（84%） |
| 局部拟合 | 10 个（3/2/2/3 按边） |
| 受影响面板点 | 78.4%（max(edge)=119 m） |
| 修正量 p50 / p90 / p95 / max | 0.0225 / 0.1275 / 0.195 / 0.416 m |

对比：核心场自身样本内残差 p50 = 0.184 m。**修正量 p95（0.195 m）与整个站点的场残差同量级，却作用在 78% 的交付点上**，说明它不是"边缘微调"。

### 7.3 三个结构性问题

1. **拟合目标是全场样本内残差**：`_tile_data` 用 `delta = 相似项 + 残差` 再减 `field.evaluate()`（`boundary_field.py:89-112`），残差里已经含 RBF 拟合过的成分。文档 §7.1 已列为已知限制，但没有说明"影响面 78%"。
2. **权重不继承场拟合权重**：只用原始 `cc`（`:101`），被核心场判为离群（×0.2）、覆盖少（/n_i）、最近邻异常（s_i）的 tile 在边缘趋势里仍是满权重。子代理合成实验：相干斜坡下边缘修正达 0.18 m（≈4.5× 带内残差均值），纯噪声 σ=0.08 m 也能造出 0.14–0.42 m 的修正。
3. **质量门只在存在重排 tile 时启用**：`if reranked and P90 > 0.5 m: continue`（`:149-151`）。run296 有 12 条 qualified 所以门开着；一旦某站 0 条 qualified，边界修正**完全没有质量门**。且 `reranked` 取 `structure_status=="qualified"`（含"结构确认原峰"），不是只含被替换的 tile —— 与文档"重排 tile 不参与边缘趋势拟合"的措辞不一致（run296 是排除 12 条而非 2 条）。

---

## 8. 原生正射结构重排

每块 tile 带 24 个候选（`STRUCTURE_CANDIDATE_LIMIT`），`ortho_patch` 以 0.05 m 网格重采样两幅正射的 8.5 m patch，`edge_description` 用 Sobel + 高斯得到 double-angle 方向单位向量与强度，`component_structure` 用面板 OBB 生成结构权重，`image_scores` 按候选平移取"方向一致性 × 热像强度"，`adjudicate` 依次卡 mass≥40、diversity≥0.075、overlap≥0.65、score≥0.25、与 ≥0.18 m 外竞争峰的 margin≥0.025（`ortho_structure.py:22-189`）。qualified 后还要过 `_inside_domain`（入场域复核，`planimetric.py:439-443`），再改写 dx/dy 并把 σ 换成候选自身归一化逆 Hessian + σ0²。

run296 实测：170 条打分 → **12 qualified / 58 competing_structure / 100 weak_context**，实际替换 2 条（`structure_original_*` 可查）。对交付坐标的影响（开/关重排 A/B）：**component shift 差 p50 5.6 mm、p95 24.8 mm、max 43 mm**，2784/8295 个组件变化 >1 cm。即：该阶段目前是厘米级微扰，不是结构性的纠错。

局限（文档已承认，代码也如此）：打分只比方向一致性与覆盖/质量/margin，**不使用候选的相关系数 cc**，低 cc 的 ECC 峰可以在结构上取胜；候选池缺正确峰时仍会选错，score 与 margin 也无法区分两类。

---

## 9. 映射与交付

- **刚体**：五点各自 `f(p)` 后取均值作为整块平移（`forward_mapping.py:148-154`）。因为 world model 的 center 就是四角均值（`visible_world_model.py:112`），在纯仿射下均值恰等于 `f(center)`，偏差只来自 RBF 非线性 —— 实现正确且优雅。
- **三态**：`source_valid` = 未修正位置在**热像 DSM 原生网格**有高程；`target_valid` = 修正位置有高程；`field_supported` = 6.1 的硬门；逐点 `conservative = source ∧ field ∧ target`；组件 `center ∧ (≥2 corners)`（`:202-234`）。
- **payload**：只排除五点原始位置全 nodata 的组件；`valid` 兼容字段 = 组件源覆盖，**不是**交付验收口径。
- **grid 与 panel 不一致**：grid 用逐点位移，panel 用刚体均值；同一组件在两份数据里的 `delta_e/delta_n` 不同，文档未说明（`mapping.py:195-201` 的 `delta_e_m` 来自 grid）。
- **运行口径**：run296（当前默认）8295 块 → 交付 8295，组件保守 8255（99.5%），低置信 40；中心 field_supported 8266、target_valid 8284。

---

## 10. 质量报告（`dsm_registration_quality/v2`）

七段：`matching / observation / solver / field / boundary / mapping / performance`，`basic` 全有，`extended` 追加法方程谱、白化设计奇异值、`d_eff`、条件噪声增益、加密 Jacobian 网格与 2×2 块留出（`quality.py:665-695`）。诊断不读回生产路径，异常只写入 `error`（`final_pipeline.py:116-119`）——这一条有测试保证（`off/basic/extended` 坐标差 0，`quality_level_equivalence`）。

**报告里有三处会误导读报告的人**：

| 字段 | 问题 |
|---|---|
| `matching.records` / `admitted` / `attempts[].accepted` | 恒等于"域筛选后的记录"，`admitted` 恒 True，`outliers` 恒 0（`planimetric.py:282-290,317`） |
| `attempts[].invalid_displacements` | 实为"非有限位移 + 域外"合计，语义错（`dsm_registration.py:530`） |
| `solver.normal_condition_number` | 3.2e3 是 λ 撑出的值，掩盖真实秩 174/340；同段 `whitened_design_condition_number`=2e20 又与之矛盾 |

有价值的量：`d_eff`、`block_holdout`（RMSE 0.500 / p50 0.377 / p95 0.882）、`support_class_points`、`fit_residual_m`（p50 0.184 / p90 0.390 / max 1.24）、`position_sigma_m`（p50 0.153）、`boundary.applied_fraction`。

---

## 11. 验证：测试、重放与精度证据

### 11.1 测试

`python3 -m pytest -q` → **135 passed in 1.32 s**（与 README/CURRENT_ALGORITHM 声称一致）。覆盖面偏单元级：合成平移恢复、掩膜相关、边界连续性、支撑分级、GLS 等价、质量报告口径；没有真实站点回归基线。

### 11.2 重放：当前默认 vs 冻结工件（run296）

```bash
python3 tools/run_3d_residual_mapping_pipeline.py --result-dir outputs/run296 --out-dir /tmp/replay296 \
  --visible-dsm ../ortho-data/station_64_run_296/visible_dsm.tif \
  --thermal-dsm ../ortho-data/station_64_run_296/thermal_dsm.tif \
  --visible-ortho ../ortho-data/station_64_run_296/visible_ortho.tif \
  --thermal-ortho ../ortho-data/station_64_run_296/thermal_ortho.tif
```

| 项 | 冻结工件 | 当前重放 |
|---|---|---|
| tile / step | 40.0 / 20.0 | 41.8 / 20.9 |
| kernel L | 100.0 | 104.5 |
| structure | `null` | 12 qualified / 2 replaced |
| 域中心 | (0.0237, −0.2186) | (0.0414, −0.2368) |
| 域协方差 | (0.2502, 0.2679) | (0.2500, 0.2502) |
| 记录 / ambiguous / 剔除 | 170 / 34 / 28 | 170 / 37 / 20 |
| 保守面板点 | 41400 | 41281 |
| 保守组件 | 8274 | 8255 |
| support_class 字段 | 无 | interior 36889 / edge 4457 / unsupported 129 |
| grid 支撑率 | 0.9789 | 0.7495 |
| 面板热像 UV 差 | — | p50 2.17 px / p95 5.10 px / max 9.14 px |
| 面板 EN 差 | — | p50 41 mm / p95 97 mm / max 175 mm |
| component_conservative 变化 | — | 39 块 |

**结论：`outputs/` 不是当前代码的产物**，`acceptance_summary.json` 里的 `cli_smoke.tile_m=41.8` 与工件里的 40.0 直接冲突（两者不可能同时成立）。24.9 s 完成一次全量重放，重新生成工件的成本极低。

更进一步：`acceptance_summary.json` 声称 `a0_vs_frozen.uv_max = 0.0`、六站"坐标最大差 1e-15 m 量级"，但用当前默认参数重放 run296 与磁盘工件的实测差是 UV p50 2.17 px、max 9.14 px（EN max 175 mm）。两者**不可能同时成立**，说明该总结比较的"冻结"不是磁盘上的 `outputs/*`，或总结本身已过期。这条"逐位一致"的结论目前无法用仓库内容复核，不应作为验收依据。

### 11.3 精度证据的边界

- 唯一的独立精度：`acceptance_summary.json`（6 站 30 目视点）——A0 合计 6.016 m、中位 0.191 m、留出 18 点 4.551 m / 0.258 m / p95 0.417 m；A2-X 5.056 m / 0.135 m / 3.609 m / 0.183 m。
- 生成脚本与点集已随 `registration_algorithms/research/` 与其他实验目录删除（`cleanup.deleted_files=807`），**仓库内无法复算**。
- A2-X 只用 3 m 风险池替换观测精度，就把外部合计误差降了 16%（6.02→5.06 m），说明 A0 的 `mixture` 权重确实次优；这与"82% 观测精度是 σ0 常数"的观察一致。

---

## 12. 问题清单

按严重度排序；"证据"均可由行号或本文实验复核。P0 = 会产生错误交付或错误结论。

| # | 级别 | 位置 | 问题 | 影响 | 修复方向 |
|---|---|---|---|---|---|
| 1 | P0 | `residual_model.py:135,251-263,273-276`；`planimetric.py:305-311` | 只有 1 条观测时场恒为零位移，`supports_points` 仍全 True（已实测；N=2 时相似项被跳过但 RBF 仍会拟合，梯度恒 0） | 极少观测站点静默输出"零位移 + 保守有效" | 拟合前强制 ≥3（更好 ≥6）观测；否则 raise 或把 field_supported/conservative 全置 false 并写诊断 |
| 2 | P0 | `boundary_field.py:45-76` | 6 系数设计每边只有 3 列非零，`cond=inf`，靠 lstsq 最小范数兜底 | "6 系数局部模型"名不副实，ridge 对 3 列为空转 | 按边拆成 3 系数参数化并显式置零列 |
| 3 | P0 | `boundary_field.py:89-112,149-151` | 边界修正拟合全场样本内残差；仅在用重排时才有 0.5 m 质量门 | 78% 交付点带样本内修正，误差不可估 | 改为 grouped cross-fit；质量门对所有站点启用，门限与残差尺度挂钩 |
| 4 | P0 | `outputs/*`、README、CURRENT_ALGORITHM §6 | 生产工件是旧配置产物，与当前默认不可互认 | 任何"与冻结工件逐位一致"的结论只在该旧配置下成立 | 重跑六站生成工件，并在文档记录生成命令与 commit |
| 5 | P1 | `residual_model.py:257-276`；`gls.py:103-125` | λ 决定有效自由度（d_eff 15/340）；无 λ 时正规阵奇异；λ 1e-8 时系数 115 m、坐标差 0.39 m，全程无告警 | "连续位移场"实为低维趋势，参数敏感且无守卫 | 用已实现的 whitened design 做 QR/SVD；把 λ 或 d_eff 作为显式模型选择参数并输出 |
| 6 | P1 | `dsm_registration.py:380-383,447-491` | 0.25 m² 特征值下限在 6/6 站点 binding，域半径恒 ≥1.63 m；50/50 双峰时域完全失效（20/20 保留） | 唯一准入门只拦 ≥1.6 m 粗差 | 下限改相对形式（k·MAD²）或变小；用 mean-shift 局部簇协方差初始化；报告"下限是否 binding" |
| 7 | P1 | `masked_ecc.py:135-150` | 逆 Hessian 归一化到 1 px²，丢弃曲率尺度；边界峰与正常峰都退化成 `eye(2)` | `local/selected` 精度实为常数，文档"1/5 权重"是硬编码比值 | 保留曲率尺度，或明确标注该协方差只含各向异性 |
| 8 | P1 | `dsm_registration.py:142-155` | `selected` 分支局部项过 B、散布项不过 B，同一协方差混两个坐标系（实测 off-diag −0.0236 vs +0.0273） | E/N 相关项不可解释 | 散布项也过 B，或加对照测试锁定符号并显式注释约定 |
| 9 | P1 | `dsm_registration.py:197-209` | 粗初值用整块（含 nodata）归一化且不传 inputMask；ECC 失败静默 prior=(0,0) | 边界 tile prior 有偏；失败 tile 混入 clean 定域集 | mask 内归一化 + inputMask；标记 `prior_fallback` 并排除出 clean |
| 10 | P1 | `planimetric.py:282-290,317`；`quality.py:200-223` | `records≡accepted`、`outliers≡0`、`admitted≡True`、`invalid_displacements` 语义错 | 质量报告无法反映筛选强度；被拒 20–42 条无逐条记录 | register 返回被拒计数（域外/非有限分开） |
| 11 | P1 | `boundary_field.py:101` | 边界拟合只用 cc，不继承 fit_weights（0.2 离群因子、s_i、n_i） | 被核心场降权的 tile 在边缘趋势里满权重 | tile 里存并复用 fit_weights |
| 12 | P1 | `mapping.py:62-75` | 未校验可见正射与热像正射 CRS 一致/米制 | 不同 CRS 时 UV 静默错位 | 加与 ortho_structure 同级的 CRS 校验 |
| 13 | P2 | `residual_model.py:139-168` | 4 轮硬阈值而非 Huber；末轮 mask 变化后梯度仍来自旧 mask；阈值绝对 0.5 m | 末轮权重与相似项不自洽；对亚分米位移几乎不筛 | 末轮用最终 mask 再拟合一次；阈值随尺度自适应 |
| 14 | P2 | `residual_model.py:251-254` | 重复点 `δ=0` 被过滤后 `δ0` 退回 tile_m，`s=0.6065` | 重复/孤立瓦片行为不可预期 | `δ=0` 时 s 取 1 |
| 15 | P2 | `gls.py:246-276` | 条件数诊断自相矛盾（3.2e3 vs 2e20），无门限 | 读报告的人会以为系统健康 | 以白化设计秩/条件数为主指标 |
| 16 | P2 | `residual_model.py:282` | `reranked` = qualified（含确认原峰），非仅替换 | 边界拟合排除 12 条而非 2 条 | 用 `structure_original_*` 判别 |
| 17 | P2 | `ortho_structure.py:142-154,166-189` | 重排打分不使用候选 cc | 低 cc 峰可替换高 cc 峰 | 替换要求候选 ρ 不低于 DSM 峰一档 |
| 18 | P2 | `residual_model.py:446-462` | `support_confidence` 在 T/2=间距 时恒 ≈0.04，无自然尺度 | 作为"置信度"误导 | 归一为"有效邻居数/设计值"或删除 |
| 19 | P2 | `forward_mapping.py:270-310`；`mapping.py:204-207` | `summary` 仍 concatenate 9 个全长数组再丢弃；`_evaluate_with_support` 白算 support | run296 约 70 MB 额外常驻，多一次 N×M exp | 按块累计标量统计 |
| 20 | P2 | `planimetric.py:169-190`；CLI `--planimetric-field-max-distance-m` | 参数只记录不生效，D 恒由 `min(30,0.3·短边)` 决定 | 调参被静默忽略 | 取 `min(requested, 公式)` 或删参数 |
| 21 | P2 | `dsm_registration.py:302-303` | `attempt=3` 赋的 `tile/8` 从未使用（实际 3 档：tile, /2, /4） | 与"减半重试 3 次"表述不符 | 改成 2**(attempt-1) |
| 22 | P2 | `dsm_registration.py:411-412` | median/MAD 回退的尺度下限写成 0.5 m（`sqrt(0.25)`），与文档 0.15 m 不一致 | 两条回退路径初始尺度差 10 倍 | 统一到一处施加 |
| 23 | P3 | `dsm_registration.py:321-351,662-664`；`residual_model.py:308`；`gls.py:70` | 死字段：`prior_sx/sy`、`uniqueness`、`competing_separation_m`、`sample_east/north`、`self.cc`；`precision_checks.symmetric` 恒真 | 冗余计算与误导 schema | 删除或接线 |
| 24 | P3 | `masked_ecc.py:332-347` | `estimate_period_m` 纯 Python 双循环，418 px tile 实测 136 ms，比 6 次 FFT（63 ms）还贵 | 弱模式 tile 上周期估计主导耗时 | 向量化 |
| 25 | P3 | `quality.py:211-217` | 0.02/0.73/max(1,0.5P) 在质量模块重新硬编码 | 调参后诊断与生产门限漂移 | 从 masked_ecc 导入常量 |

---

## 13. 改进优先级建议

**P0（先做，成本低、影响直接）**

1. 给 `fit_regularized_field` 加最小观测数校验（≥3，建议 ≥6），并把"支撑为真但权重全零"变成显式失败。当前这是唯一一条会让错误结果看起来成功的路径。
2. 重跑六站工件并记录生成命令/commit；把 README 与 CURRENT_ALGORITHM 里的数字绑到工件而不是口头配置。
3. 边界层：改用 `structure_original_*` 判别替换；把 fit_weights 传进局部拟合；质量门对所有站点启用；把 6 系数压成 3 系数。

**P1（结构性，收益大）**

4. 用 `whitened_design` 的 QR/SVD 取代正规方程求解；把 λ 的语义写成"核谱截断/有效自由度"，并在质量报告里输出 `binding` 标志。
5. 位移域：下限改相对形式（如 `max(0.05, k·MAD²)`），初始化改用 mean-shift 局部簇协方差，并输出"下限是否 binding"。
6. 边界修正改为 grouped cross-fit（按 bin 留一），并把修正量本身写进 `position_sigma` 预算。

**P2（工程与可维护性）**

7. `competing` 与 `admitted` 语义拆分；被拒记录与其原因进入 attempts。
8. summary 模式按块累计统计量；`_evaluate_with_support` 在 summary 路径关掉。
9. 清理死字段与重复硬编码常量。

---

## 14. 文档与实现不一致清单

| 文档位置 | 声称 | 实际 |
|---|---|---|
| `ALGORITHM_MATH_MODEL.md:76,892` | tile 上限 40 m | 无上限（`planimetric.py:211-221`），296 现为 41.8 m |
| `ALGORITHM_MATH_MODEL.md:88-99,905` | `field_supported = d_min ≤ 2T`，无 C_min | `nearest ≤ 30 m ∧ hull_margin ≤ 0.5T`（`forward_mapping.py:402-414`） |
| `ALGORITHM_MATH_MODEL.md:325-362` | §5.6 只定义 mixture 一种观测协方差（候选散布 + σ0²I） | 代码还有 `local` / `selected` 路径（A2-X、结构替换），见 `dsm_registration.py:117-159` |
| `ALGORITHM_MATH_MODEL.md:597` | 少于 3 条观测不做支撑权重 | 未实现（`residual_model.py:251-263`） |
| `CURRENT_ALGORITHM.md:188` | 每个 bin 6 个系数 | 3 个可辨识（设计 3 列为零） |
| `CURRENT_ALGORITHM.md:206` | 存在结构重排 tile 时排除重排 tile | 排除了所有 `qualified`（含确认原峰） |
| `README.md:36-37` | `summary` 不构造完整 grid 数组 | 构造 9 个全长数组，仅 payload 丢弃 |
| `README.md:57` | run296 = 41.8 m | 工件是 40.0 m |
| `CURRENT_ALGORITHM.md:5, README:109` | 135 passed | 一致（实测 135 passed） |

---

## 15. 能力边界与结论

**这套算法能做好的**：在缺少绝对锚点的前提下，把热像 DSM 相对可见光 DSM 的站级平面漂移压到中位 0.19 m、留出 p95 0.42 m；把周期性阵列 tile 的粗差（>1.6 m）挡在门外；对每个面板给出可审计的源/场/目标三态和保守标记；诊断覆盖到法方程谱、空间块留出与支撑分级，这在本领域少见地完整。

**它做不到的**（都有代码依据）：

1. **局部（20–60 m 尺度）漂移**：RBF 只有 ~15 个有效自由度，块留出 RMSE 0.50 m。
2. **1.6 m 以内的系统性错配**：位移域下限固定，歧义/alias 自 2026-11-26 起只记录不筛选。
3. **边界外推的独立验证**：边界模型用样本内残差、作用于 78% 交付点。
4. **绝对几何真值**：没有锚点校正、没有 V5 原始热像投影，`conservative_valid` 只表示三态同时成立。
5. **可复算的外部精度**：30 点验证集与脚本已删除，仓库内无法重建。

**一句话判断**：链路设计与工程实现（掩膜相关、中心化相似项、精度归一化、诊断分层）质量高于其宣称的精度水平；当前最大的技术欠账不是"公式写错"，而是**正则化/自由度没有被当作模型选择问题对待**（λ 与域下限都在硬编码地决定结果），以及**生产工件与代码脱节**导致所有历史数字无法与当前行为对上。
