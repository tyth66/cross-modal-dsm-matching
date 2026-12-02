# 当前正式算法（run 296）

更新时间：2026-12-02

测试：147 passed（生产测试）

2026-12-02 变更（性能）：瓦片匹配改用 fork 进程池（记录逐位一致）；掩膜 ECC 面 FFT 零填充从 2H 收紧到 H+limit（面板坐标最大差 1.2e-7）；两幅 DSM 重投影并发执行。run296 23.9 s / 2.92 GB → 9.7 s / 1.71 GB，run294 10.5 s → 4.1 s。

2026-12-02 变更（性能）：摘要网格改为目标点数上限（`GRID_SUMMARY_MAX_POINTS=120000`，`--grid-step` 作为下限，实际步长由 `grid_step_px` 报告）；交付 JSON 改为增量流式写出。run296 端到端 23.9 s / 2.92 GB → 13.5 s / 1.58 GB。

2026-12-02 变更（性能）：CLI 进程内 `GDAL_CACHEMAX=128`（可通过同名环境变量覆盖），六站峰值内存下降约 12%–42%；结构重排按 `ecc_workers` 并行（每线程独立正射句柄），run296 重排耗时 6.9 s → 1.9 s。六站交付 JSON 与改前逐位一致（仅 `summary.outputs` 路径不同）。

2026-12-02 变更：诊断与主链路物理拆分——`run_final_pipeline` 不再调用质量诊断；诊断改由独立入口 `tools/run_dsm_quality_report.py`（复用同一输入重算 planimetric + mapping 后只写报告），交付 JSON 不再包含任何 `quality_report` 字段。

2026-12-02 变更：原生正射结构重排成为唯一候选选择路径——删除 `structure_rerank` 开关与“无正射则跳过重排”的回退，`visible_ortho`/`thermal_ortho` 为必需输入；未通过结构确认的 tile 仍保留 DSM 峰。

2026-12-02 变更：唯一生产风险模型收敛为 A0 mixture，删除 A2-X 风险模型、shadow 执行路径与实验 CLI（`--risk-model`、`--shadow-a2x`）；删除 mapping/quality 中的 shadow 字段与 `a2x_observations`。删除前后六站生产数值逐位一致（max EN/UV diff = 0.0，保守翻转 0，拓扑变化 0）。

2026-11-30 变更：入场漂移域改由候选无争议观测估计；原生正射结构重排默认开启（`structure_rerank`）；支撑改为凸包 + 距离，输出四级分级和坐标不确定度；边界修正增加局部质量门；重排解需通过入场域复核并使用候选自身协方差。

2026-11-26 变更：tile 面积目标 1% → 2%；移除歧义 / alias 筛选分支，只保留二维位移域作为唯一观测筛选；`ambiguous`、`alias_conflict`、`candidate_mode_*`、`period_m` 仍逐 tile 记录，但只作诊断。

2026-11-25 变更（边界）：按切向线性混合相邻两个 bin 的修正量（不再取最近 bin）；四角按到边的距离平方反比混合相邻两条边。内部区域（距边 ≥2T）修正为零。

2026-11-24 变更：位移域改为二维 KDE + mean-shift 99.5% 椭圆，删除逐轴 mode 域；歧义筛选改为二维候选 mode 质量；移除恒真的反向一致性检查与仅诊断的 `edge_confidence`；RBF 使用 ECC 2×2 协方差的广义加权残差；移除高通。


## 1. 算法链路

可见光/热像 DSM
→ 公共米制网格
→ 2% 面积 tile / 50% 重叠
→ masked ECC
→ 二维候选 mode 质量 / alias（仅记录）
→ 二维 KDE + mean-shift 位移域（唯一筛选）
→ 核心连续场（全局相似 + RBF）
→ 覆盖数归一化
→ 高斯支撑置信度
→ 边界局部残差修正
→ panel rigid 映射
→ conservative 交付

## 2. 采样

| 项目 | 值 |
|---|---:|
| 公共网格 | 0.1 m |
| tile 面积 | 图像 2% |
| tile（296） | 41.8 m（2% 目标，不设上限） |
| step（296） | 20.9 m |
| tile（141） | 34.8 m |
| step（141） | 17.4 m |
| 重叠 | 50% |

完整 tile 使用完整窗口；边界 tile 由有效 data 轮廓向内生成，只使用 mask 有效区域。

### 位移域

二维 KDE + mean-shift：

- 联合密度 mode，不再逐轴估计；
- 初始协方差用逐轴 MAD，带宽系数 0.8；
- 99.5% Mahalanobis 椭圆，χ²=10.5966；
- 协方差特征值下限 0.25 m²；
- 逐轴 mode / 1.5 m 轴对齐矩形已删除；
- 这是唯一的观测筛选门：椭圆外的 tile 直接丢弃，`ambiguous`/`alias_conflict` 不再剔除。

2026-11-30 起椭圆先由**候选无争议观测**估计（`candidate_unambiguous`：首峰无竞争候选模式且未触搜索边界），再用它筛全部观测；这类观测不足 8 条时回退到全部观测。旧流程用全部首峰定域再筛同一批首峰，争议峰会把椭圆撑宽，域和被检验的对象是同一批数据。

- 输出 center_dx_m、center_dy_m、covariance_m2、semiaxis_m、radius、confidence、estimator、rejected、domain_observations、uncontested_observations。

### 歧义 / alias（仅诊断）

2026-11-26 起不再参与筛选，只逐 tile 记录；场拟合只受位移域限制。

- top-5 候选按 `softmax(50ρ)` 加权；
- 在候选位移空间做二维 mean-shift，带宽 2 px；
- 主 mode 质量 `M_1 < 0.73` 且两个 mode 间隔 ≥ `max(1,0.5P)` 时记入 `ambiguous`；
- `alias_conflict` 继续输出；
- 输出 candidate_mode_count、candidate_top_mass、candidate_second_mass、candidate_mode_separation_m、candidate_ambiguity；
- 每个候选还携带 `covariance_px`（归一化逆 Hessian，均值 1 px²），当前仅用于诊断/联合 EM，不参与生产歧义门。

## 3. 核心场

T(p)=p+f(p)

f(p)=B(p-p_c)+t_0+g(p)

B=A-I

d_c(p)=f(p)

- A：坐标映射的旋转 + 尺度相似变换；
- B=A−I：位移梯度；
- t_0：中心化平移；
- p_c：场站参考中心；
- g：Gaussian RBF 残差；
- 代码内部保存 `B,t_0,p_c`，求值返回 `B(p−p_c)+t_0+g`；序列化仍输出 `A=I+B`、`t_abs=t_0−B·p_c` 以兼容旧消费者；
- 完整 tile 与边界 tile 均进入拟合；
- 观测位置为实际窗口中心 p_w。

### 权重

w_i = cc_i · valid_i^1.5 / n_i · s_i

- n_i：tile footprint 内平均覆盖数（精确面积重叠，见下）；
- s_i：tile 间距支撑因子。

n_i 按连续平均覆盖密度精确积分：对边长 T 的轴对齐正方形窗口，

    n_i = max(1, Σ_j (1 - |e_i - e_j|/T)+ (1 - |n_i - n_j|/T)+ )

即 Ω_i 内覆盖数 C(x)=Σ_j 1_{Ω_j}(x) 的平均值。该积分对平移、90° 旋转与轴翻转严格不变。

### 参数

| 参数 | 值 |
|---|---:|
| IRLS | 4 次 |
| 鲁棒阈值 | max(3×MAD, 0.5 m) |
| 离群权重 | 0.2 |
| RBF 核长 | 100.0 m（296）；87.0 m（141） |
| RBF ridge | 0.1 |
| 协方差 GLS | 唯一路径 |
| 位移域 | 二维 KDE + mean-shift，99.5% |
| 域协方差下限 | 0.25 m² |
| 候选 mode 质量下限 | 0.73（仅诊断） |
| 候选 mean-shift 带宽 | 2 px（仅诊断） |
| 旧歧义 margin（诊断） | 0.02 |
| 歧义 / alias 筛选 | 不硬筛；记录并传播为同源证据（见 §4） |

### IRLS 状态语义

鲁棒相似项固定执行 4 轮：每轮在上一轮内点集上做加权最小二乘，按残差重算
`τ = max(3×1.4826×MAD, 0.5 m)` 并更新内点集。返回的旋转/平移来自第 4 轮求解，
返回的 mask 是第 4 轮更新后的内点集；GLS-RBF 使用更新后的 mask 对全部观测降权
（内点 1.0，外点 0.2）。即相似项参数比最终权重滞后一轮，这是固定迭代终止的确定语义。

ECC 的 2×2 协方差通过广义加权残差进入 RBF 拟合，是唯一 RBF 权重路径；不再提供标量权重回退。高通已从算法与 CLI 中移除。

### A0 观测风险矩阵

唯一生产风险模型。对 tile 的候选峰 {s_k, ρ_k}：

```text
π_k = softmax_k(50 ρ_k)
s̄  = Σ_k π_k s_k
M   = Σ_k π_k (s_k − s̄)(s_k − s̄)^T
Σ   = B M B^T + σ0² I,   B = diag(r, −r),   σ0 = 0.05 m
```

单候选时 M=0，Σ=σ0²I。结构重排替换的 tile 改用所选候选的归一化逆 Hessian 协方差
（模式内，均值方差 1 px²）；这类 tile 的 GLS 权重约为无争议首峰的五分之一。

### GLS-RBF 目标

```text
min_c  Σ_i (r_i − Φ_i c)^T Σ_i^{-1} (r_i − Φ_i c) + ridge · ‖c‖²
```

r_i 为相似项残差，Φ_i 为核矩阵行（核长 `L=max(2.5T,4δ0)`），Σ_i 为上式观测协方差
（GLS 内按中位平均精度归一化），ridge=0.1。白化后的正规方程在 `gls.py` 求解。

## 4. 支撑

连续支撑置信度：

S(p) = Σ w_i exp(-||p-p_i||^2/(2(T/2)^2)) / Σ w_i

- T=41.8 m（296）；34.8 m（141）；
- sigma_support=T/2=20.9 m（296）；17.4 m（141）；
- 输出 support_confidence；
- 不设 C_min。

硬支撑：

field_supported = [h(p) <= T/2 且 d_t <= D]

D 是场支撑距离 min(30, max(10, 0.30 × 短边))。h(p) 是到观测中心凸包的带符号
距离（凸包外为正）。旧规则只有 d_t <= 2T，单侧支撑也能通过；现在凸包外的点
必须在半个 tile 足迹内，且最近观测在 D 内。

支撑分级 support_class（逐点，交付 JSON 输出）：

| 级别 | 条件 |
|---|---|
| interior | 凸包内 |
| edge | 凸包外、但在 T/2 足迹内 |
| extrapolated | 凸包外超过 T/2 足迹 |
| unsupported | 最近观测超过 D |

坐标不确定度（逐点输出 position_sigma_m）：

sigma(p) = hypot(r / sqrt(N_eff(p)), r * min(max(h(p),0)/D, 1))

r 是该站拟合残差的中位模长，N_eff 是支撑核加权后的有效观测数。这是
不确定度预算，不是标定过的置信区间：第一项随局部观测数下降，第二项随
凸包外距离线性增长并在 D 处饱和到 r。

候选唯一性（逐点输出 unambiguous_fraction，逐组件输出 candidate_unambiguous）：

u(p) = Σ w_i k_i [i 无竞争候选峰且未触搜索边界] / Σ w_i k_i

入场仍不硬筛歧义观测：歧义观测的协方差已经放大，GLS 权重随之下降。u(p) 另外回答
“这个位置的支撑是否主要来自仍有竞争峰的观测”，供交付端区别“候选唯一”和“存在竞争候选”。

u(p) 不是同源确认。原生正射结构重排在候选池含正确峰时可靠，但缺正确峰时仍可能选错，分数与 margin 也无法区分两类。两幅正射是必需输入，结构重排是唯一候选选择路径（无跳过分支）；未通过确认的 tile 保留 DSM 峰，边界修正另加局部质量门（见 §5）。限制是不能保证逐块组件身份。实现见 `ortho_structure.py`。

2026-11-30 代码评审修订：重排解必须仍在入场漂移椭圆内，否则标记 `outside_domain` 并保留首峰；替换时改用候选自身的 ECC 协方差；重排器校验两幅正射 CRS 一致且为投影米制；共线观测的退化凸包按到拟合直线的垂距计算支撑。

## 5. 边界修正

边界残差：

r_i=d_i-d_c(p_w,i)

按边和切向 bin 拟合局部残差；每个 bin 3 个可辨识系数（法向偏置、法向斜率、切向偏置）。

查询时按切向线性混合相邻两个 bin 的修正量：bin 中心处等于该 bin 自身的修正，bin 之间按距离线性过渡，因此修正量沿边连续、接缝处不再跳变。

四角处相邻两条边同时生效：每边权重取到该边距离的平方反比，幅度取最强参与边的 taper（不叠加两侧 taper），因此跨角平分线连续、单边区域的修正量与之前完全一致。

### 当前参数

| 参数 | 值 |
|---|---:|
| bin | 2T = 83.6 m（296）；69.6 m（141） |
| 局部半窗 | 同 bin |
| 拟合 taper | 4T = 167.2 m（296）；139.2 m（141） |
| 最小局部 tile | 4 |
| 局部 ridge | 0.01 |
| 局部权重 | cc |
| 边界衰减 | Gaussian sigma=T，范围 2T |

2026-11-30：存在结构重排 tile 时，重排 tile 不参与边缘趋势拟合；局部模型 P90 拟合误差超过 0.5 m 的 bin 不输出修正，退回核心场。没有重排 tile 时不启用该门，默认路径逐点不变。

边界衰减归一化到范围端点为零：

alpha(s) = (exp(-s^2/(2T^2)) - exp(-2)) / (1 - exp(-2))

s in [0, 2T]

### 交付

conservative = source_valid AND field_supported AND target_valid

组件映射按 5 点（中心 + 四角）刚体平移：Δ = 场在 5 点处的修正均值，5 点加同一 Δ
（热像像素坐标），不做旋转或缩放；四角各自保留覆盖与支撑判定。

生产覆盖来自热像 DSM 的原生网格。原始五点中至少一点有有效高程时，组件纳入映射结果。修正后覆盖和场支持用于诊断，输出仍采用热像正射像素坐标。

摘要网格（`summary.grid_*`）按 `GRID_SUMMARY_MAX_POINTS=120000` 控制采样点数：`--grid-step` 是下限，实际步长写入 `grid_step_px`；它只影响汇总统计，不影响面板坐标。交付 JSON 由 `write_mapping_result` 逐面板写出，避免整份 payload 与序列化字符串同时驻留。

## 6. 正式文件

当前生产回放工件（`photo-bridge/outputs/`，gitignored）：

- `outputs/run296/visible_to_thermal_mapping/visible_to_thermal_mapping_result.json`
- `outputs/run296/visible_world_model/world_model.json`
- `outputs/production_cleanup/baseline/q296.json`（清理前基线）
- `outputs/production_cleanup/cleaned/q296.json`（清理后回归）

历史研究工件、可视化与实验目录已移除；生产工件不再包含 `edge_confidence`、`consistent`、`fb_error_m`、`reverse_cc` 等旧字段。

## 6.1 生产质量报告

质量诊断是**独立入口**：主链路 `run_final_pipeline` 不调用诊断、不写诊断文件；诊断由 `tools/run_dsm_quality_report.py` 单独启动（schema `dsm_registration_quality/v2`，`--level basic|extended`，`--out` 指定路径）。该入口用相同输入重算 planimetric + mapping，再只写报告，不触碰交付 JSON。报告分 `matching`、`observation`、`solver`、`field`、`boundary`、`mapping`、`performance` 七段；`numerical`/`observations` 保留为兼容别名。

- `basic`（默认）：候选主/次峰与竞争/周期/搜索边界/结构状态、NN P50/P90、凸包与最大空洞、方向风险特征值、组件中心 Jacobian、边界修正量、覆盖与阵列拓扑；
- `extended`：额外输出法方程条件数/特征值、白化设计奇异值、`d_eff=Σσ²/(σ²+ridge)`（固定权重与相似项条件下的 RBF 有效自由度，分母 2N）、条件噪声增益、加密 Jacobian 网格和空间留出。三套留出并列：
  - `rmse_m`：按瓦片中心四分块，仍与训练瓦片共享 footprint（50% 重叠），偏乐观；
  - `isolated_rmse_m`：再剔除与验证瓦片 footprint 相交的训练瓦片。隔离半径是瓦片边长 T，而支撑门只接受 `nearest ≤ D`（D ≤ 30 m），因此 **T > D 的站点所有验证点都不满足支撑门**（run277/run296 support = 0.00）。该指标是"无共享 footprint 的空间预测与无支撑外推稳定性压力测试"，**不是交付域定位精度**；
  - `sparse_rmse_m`：按格网行列奇偶相位留出四分之一瓦片（边界瓦片始终留在训练集），最近训练观测仍在支撑距离内、support = 1.00，才是交付域内的场预测指标。
  每折记录训练/验证数量、支撑率、覆盖率与 footprint 重叠率 `leakage.fraction`；并给出 M0（相似项）/M1（+RBF）/M2（+边界）在同一验证集上的消融，每折独立重拟合相似项、RBF 与边界模型。
- 诊断不改变准入、覆盖或坐标；独立入口失败直接报错，不影响此前已生成的交付 JSON。

GLS 矩阵构造、方向精度、线性求解和数值诊断统一在 `registration_algorithms/gls.py`；生产场拟合与审计共用同一算子。

## 7. 已知限制

1. 边界残差仍是核心场样本内残差，尚未做 grouped cross-fit；
2. 顶部/底部修正后仍有残余；
3. 边界局部模型仍是 3 系数、最少 4 观测、ridge 0.01，可辨识性偏弱；
4. 边界/外推区域的小后验方差可能主要来自先验，必须与 support 诊断一起解释；
5. `period_m` 按需计算：唯一候选模式不跑额外自相关 FFT，记录为 `None`；只有弱模式且候选间距足够时才计算。
6. 歧义 / alias 筛选已移除（2026-11-26）：coherent alias 不再有显式保护，只靠位移域与鲁棒场拟合；`ambiguous`/`alias_conflict` 仅作诊断。
