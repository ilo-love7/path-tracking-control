<div align="center">

# 路径跟踪没有免费午餐：MPC 输在高速
### 运动学自行车模型 × Pure Pursuit / Stanley / 非线性 MPC → 三路径族 × 两速度档 × 噪声·失配·轮胎全口径

![python](https://img.shields.io/badge/python-3.10%2B-blue)
![tests](https://img.shields.io/badge/tests-73%20passed-brightgreen)
![metric](https://img.shields.io/badge/%E4%BD%8E%E9%80%9F%20MPC%20lat__rms-0.0040%20m-orange)
![data](https://img.shields.io/badge/data-synthetic%20bicycle%20model-lightgrey)
[![license](https://img.shields.io/badge/license-MIT-green)](LICENSE)

<p align="center">
  <img src="figures/fig21_scenario_suite.png" width="760" alt="场景族上的选型稳定性：MPC 胜场集中在 20 km/h，Pure Pursuit 覆盖 40/60 km/h 非失效格">
</p>

</div>

---

同一台运动学自行车模型（Kong et al., IEEE IV 2015）上，把 **Pure Pursuit / Stanley / 非线性 MPC** 放进同一套场景族：
双移线 + 环形 + clothoid 变曲率 × 20/60 km/h × 侧风/量测噪声/模型失配/饱和轮胎，
统一评跟踪精度、控制平滑度、计算耗时与失效包络。输入路径与速度剖面，输出四类指标与"什么条件下谁能活"。
最好读数：低速 MPC lat_rms **0.0040 m**、高速 Pure Pursuit **0.0081 m**——但真正结论是**没有任何一个控制器全场景最优**。

**先看这 5 件事：**

1. **速度反转是结构性的，不是调参没调好**：低速 MPC 最优（0.0040/0.0113 m），高速 Pure Pursuit 最优（0.0081/0.0203 m），MPC 在 60 km/h 退到 0.126/0.143 m；加长 horizon 的假说被证伪（N≥10 误差放大 12–43 倍），翻转点钉在 **20–40 km/h**（§2, §3.6）
2. **Stanley 的稳态误差正解是曲率前馈，不是增益调度**：后轴误差口径下 +曲率前馈把恒曲率稳态误差改善 **33×**（环形低速 0.132→0.004 m），反超 MPC；而增益速度调度反而恶化 6–54%（负结果）（§3, §3.7）
3. **噪声场景下简单反馈保命**：σ=5 cm 量测噪声时 Stanley 最稳，PP/MPC 因最近点索引跳动崩到 12–24 m；108 格失效包络里只有 26 格通过（Stanley 11 > PP 8 > MPC 7），σ≥10 cm 全灭（§3.8）
4. **"加个滤波"是反直觉负结果**：EMA 滤波（α=0.3）**全灭 0/108**——相位滞后毁掉稳定裕度；滞回单独零效果；两者只帮 Stanley（11→13）。失效主因是噪声直接污染控制量，不是索引跳动（§3.9）
5. **零成本的第一道防线是速度规划**：曲率+噪声自适应安全速度剖面让 PP 从 **8/27 到 9/9 全通过**（lat_rms 7.05→0.048 m），Stanley 8/9、MPC 5/9——不需要换控制器、不需要加传感器（§3.11）

---

## 数据

无外部数据集：路径与扰动全部合成，参数对齐 PythonRobotics 参考实现（7 万+ star）的量级，便于复现与横向理解。

| 场景族 | 角色 | 参数 | 关键量 |
|---|---|---|---|
| 双移线 | 标准横向机动 | 横移 2.0 / 3.5 / 5.0 m | lat_rms、lat_max、转角速率 |
| 环形 | 恒曲率（稳态误差暴露） | R = 15 / 30 m | 稳态误差、侧向加速度 |
| Clothoid | 变曲率（曲率前馈价值） | κ_max = 0.02 / 0.05 / 0.10 | 峰值误差、平滑度 |
| 速度档 | 低速 / 高速分界 | 20 / 40 / 60 km/h | 选型翻转点 |
| 扰动 | 鲁棒性 | 侧风 0.5 m/s²、噪声 σ=1–10 cm、2-DOF 动力学植物、Pacejka-lite 饱和轮胎 | 失效率、发散距离 |

评测口径：lat_rms 全程均方根横向误差；发散判定用 lat_max 阈值（>5 m 记硬失效）；所有场景固定种子，控制器超参在所有场景**不重调**。

## Results

**v1.0 基线（`results/comparison_metrics.json`，lat_rms [m]）：**

| 场景 | PurePursuit | Stanley | **MPC** |
|---|---|---|---|
| 双移线 20 km/h | 0.0077 | 0.0408 | **0.0040** |
| 双移线 60 km/h | **0.0081** | 0.0239 | 0.1264 |
| 环形 20 km/h | 0.0222 | 0.1319 | **0.0113** |
| 环形 60 km/h | **0.0203** | 0.1027 | 0.1431 |

MPC 求解 5–6 ms/步（IPOPT，N=5），10 Hz 控制可行；Stanley 计算量 <0.1 ms。

<p align="center">
  <img src="figures/bar_lat_rms.png" width="620" alt="四场景 lat_rms 对比：MPC 低速最优、高速退化；Pure Pursuit 相反">
</p>

上图就是「速度反转」本身：同一组超参下，低速两场景 MPC 领先 2–10 倍，高速两场景反过来落后 6–15 倍。
不是 MPC 调坏了——把 horizon 加长（N≥10）误差反而放大 12–43 倍，终端代价去掉只降 4.8 倍，仍不足以翻盘。

**v1.1–v1.3 关键结果：**

| 深化组 | 关键结果 |
|---|---|
| 速度反转根因（§3.1） | 短窗参考采样 + PP 误差反馈的渐近稳定结构优势；MPC-A（自适应 horizon）全面差于固定 N=5（负结果） |
| Stanley+曲率前馈（§3.2） | 后轴误差口径稳态误差 33× 改善（0.132→0.004 m），反超 MPC |
| 鲁棒性分层（§3.3） | 侧风 MPC 最优；噪声 σ=5 cm 下 Stanley 最稳，PP/MPC 崩坏 12–24 m |
| 模型失配（§3.4） | 2-DOF 植物 + 高速环形：运动学 MPC 完全发散（82 m）、PP 4.4 m、**Stanley 1.5 m 最稳**——优化型控制器放大失配 |
| E7 场景族选型（§3.6） | MPC 6 个胜场全在 20 km/h；PP 11 个胜场覆盖 40/60 km/h 非失效格；κ_max=0.10 + 60 km/h 三者全灭（物理极限） |
| E8 增益调度（§3.7） | 负结果：Stanley 误差随速度自然下降（−22~−41%），linear/speed_inv 增强反馈恶化 6–54% |
| E9 失效包络（§3.8） | 108 格 26 格通过（Stanley 11 > PP 8 > MPC 7）；σ=5 cm 仅 Stanley 低速弯存活 3 格；**Stanley 软失效（≤1.8 m）vs PP/MPC 硬发散（5–57 m）** |
| E26 观测滤波（§3.9） | EMA 全灭 0/108、滞回零效果、滤波+滞回只帮 Stanley（11→13）；部署包络：R≤15 m 限速 ≤20 km/h，σ≥5 cm 时限速 ≤20 km/h 且 R≥30 m |
| E27 饱和轮胎（§3.10） | 双刃剑：救了已发散格（MPC R15/40: 45.7→4.3 m）但毁了边界格（Stanley R15/60: 2.8→25.9 m）；μ 敏感性非单调 |
| E28 速度规划（§3.11） | PP 8/27→**9/9**（lat_rms 7.05→0.048 m）、Stanley 8/9、MPC 5/9（需配滤波） |

<p align="center">
  <img src="figures/deepening_bar_lat_rms.png" width="620" alt="深化实验的 lat_rms 对比：速度规划把 Pure Pursuit 的噪声死穴整段消掉">
</p>

第二张图是全文最有用的一格：**不换控制器、不加传感器**，只把速度剖面按曲率与噪声自适应压下来，
PP 就从 8/27 变成 9/9——工程上先试这个，再谈换算法。

## Quick start

```bash
git clone https://github.com/ilo-love7/path-tracking-control.git
cd path-tracking-control
pip install -r requirements.txt

pytest tests -q          # 73 项，纯仿真，无外部数据
bash run_all.sh          # 00 校验 → 01 对比 → 02 深化 → 03 场景套件 → v1.3 → 动画
```

核心产出：报告 `reports/基准评测报告-N4.md`（§1–§4）、指标 `results/*.json`（270+ 行）、图与动画 `figures/`（54 个文件）。

## Bring your own data

没有数据集，换的是**路径与车辆参数**：路径用 `(x, y)` 点列（自动样条化），车辆参数在 `configs/config.yaml`。

```python
from src.path_tracking.path import Path
from src.path_tracking.controllers import PurePursuit, Stanley, MPC

path = Path.from_points(xy)                      # 任意点列，自动按弧长参数化
ctrl = Stanley(wheelbase=2.7, k=1.0, ff=True)    # ff=True 开启曲率前馈
log = simulate(path, ctrl, v=8.33, noise_sigma=0.0, wind=0.0)
print(log.metrics["lat_rms"], log.metrics["steer_rate_rms"])
```

换动力学植物（如 2-DOF）需扩 `src/path_tracking/vehicle.py`；非线性轮胎已内置 Pacejka-lite 开关。

## How it works

1. **路径**：样条 + clothoid 变曲率生成，按弧长等距采样
2. **控制器**：PP（Ld = 2.0 + 0.1·v 自适应前瞻）/ Stanley（前轴 + 曲率前馈可选）/ 非线性 MPC（IPOPT，N=5，终端代价可关）
3. **仿真**：运动学自行车模型步进，可叠侧风、量测噪声、2-DOF 植物、饱和轮胎
4. **指标**：lat_rms / lat_max / 转角速率 RMS / 求解耗时；失效按 lat_max 阈值分软硬
5. **裁决**：场景族网格（速度 × 曲率 × 噪声）统计通过格数，报"谁在什么条件下活"

## Reproduce

```bash
# v1.0 基线（§1–§2）
python scripts/00_verify_env.py && python scripts/01_compare_controllers.py

# v1.1 深化（§3.1–§3.4）：根因 / 前馈 / 鲁棒性 / 失配
python scripts/02_deepening.py

# v1.2 场景族（§3.6–§3.8）：选型稳定性 / 增益调度 / 失效包络
python scripts/03_scenario_suite.py

# v1.3 深化（§3.9–§3.11）：滤波+滞回 / 饱和轮胎 / 速度规划
python scripts/04_filtering_hysteresis.py && python scripts/05_nonlinear_tire.py
python scripts/06_velocity_planning.py && python scripts/07_make_animations.py
```

## Layout

```
configs/config.yaml    车辆/动力学参数、控制器超参、速度档、场景网格
src/path_tracking/     vehicle（运动学 + 2-DOF）/ path（样条 + clothoid）/ metrics
                       controllers（PP / Stanley / Stanley+FF / MPC / MPC-A）/ scheduling
                       simulate（扰动注入）/ plots
scripts/               00–07 分轮实验（v1.0 · v1.1 · v1.2 · v1.3）
tests/                 73 项单测
reports/               基准评测报告-N4.md + 工作记录-N4.md
results/               comparison / deepening / scenario_suite / v13_* JSON（270+ 行指标）
figures/               轨迹与误差图 + GIF 动画（54 个文件）
```

## 边界与负结果

1. **加长 horizon / 自适应 horizon 都不救高速 MPC**（负结果）：N≥10 误差放大 12–43 倍，MPC-A 全面差于固定 N=5——问题在短窗参考采样结构，不在 N（§2, §3.1）
2. **增益调度是负结果**：Stanley 误差本身随速度下降，增强反馈反而恶化 6–54%；正解是曲率前馈（§3.7）
3. **朴素滤波不是工程解**：EMA 相位滞后使 108 格全灭——"先滤一下噪声"这种直觉在闭环里会毁稳定裕度（§3.9）
4. **非线性轮胎是双刃剑**：饱和区救了已发散格，却毁掉边界格；μ 敏感性非单调，不能当"更真实所以更好"用（§3.10）
5. **失效包络是场景特定的**：R≤15 m / σ≥5 cm 的限速结论来自本套运动学模型与固定超参，换车辆参数需重扫（§3.8）

## Going deeper

<details>
<summary>v1.1 · 速度反转根因 / Stanley 曲率前馈 / 鲁棒性与模型失配</summary>

horizon 假说被证伪；曲率前馈 33× 改善；失配场景 Stanley 1.5 m 最稳 vs MPC 82 m 发散；MPC-A 负结果。
产出 `scripts/02_deepening.py`、`results/deepening_metrics.json`。
</details>

<details>
<summary>v1.2 · 场景族选型稳定性 / 增益调度负结果 / 108 格失效包络</summary>

MPC 胜场全在 20 km/h、翻转点 20–40 km/h；108 格 26 通过；Stanley 软失效 vs PP/MPC 硬发散。
产出 `scripts/03_scenario_suite.py`、`results/scenario_suite.json`、`fig21–23`。
</details>

<details>
<summary>v1.3 · 观测滤波+滞回 / 饱和轮胎 / 轨迹级速度规划</summary>

EMA 全灭 0/108；饱和轮胎双刃剑；速度规划让 PP 8/27→9/9。产出 `scripts/04–07`、`results/v13_*.json`。
</details>

## Citation & licence

```bibtex
@software{n4_path_tracking_2026,
  author = {ilo-love7},
  title  = {车辆路径跟踪控制器仿真对比：PP / Stanley / MPC},
  year   = {2026},
  url    = {https://github.com/ilo-love7/path-tracking-control}
}
```

MIT License。车辆模型：Kong et al., *IEEE IV* 2015；参考实现量级对齐 AtsushiSakai/PythonRobotics（参数对齐，代码独立实现）。
