# HJR 多模型预测分歧与可行性指导分析

**研究记录 01　｜　Scenario9 · Expert + FREA Seed0　｜　2026 年 12 月 17 日整理**

本研究固定历史驾驶轨迹，比较三个 HJR 模型对同一对车辆、同一决策步的可行性判断，并将比较延伸至连续两步的优势函数选择。重点考察主模型允许使用奖励优势时，其他模型的异议是否伴随更小的车辆间距。

**主要观察。** 在 Town02 和 Town05，三个模型分别对 13.5953% 和 18.0285% 的状态给出不一致的判断。在主模型选择奖励优势的转移中，至少一个辅助模型选择可行性优势的比例分别为 12.1447% 和 13.7316%。按主模型输出划分的十个地图内区间中，有九个区间的分歧组具有更小的间距均值和中位数。Town02 最接近零边界的一档出现反向结果。两张地图的边界带分歧比例均较高，但大多数分歧样本仍在边界带以外。

**证据范围。** 基础推理批次为 `20261215_210822_435661`，状态为 `completed`。后续统计复用该批次的预测与原始仿真评价记录。本次归档核对已有数据、公式和分组计数，未重新推理、训练或运行 CARLA。第 5 节报告离线观测，第 7 节记录尚未训练验证的方案。文中“实际间距”指历史仿真记录中的几何测量值，不能外推为实车测量。

## 1. 研究背景与动机

### 1.1 从对抗场景生成到最大可行域

FREA 通过控制关键背景车辆（critical background vehicle，CBV）构造具有挑战性的交通交互。只追求对抗奖励，可能使被测自动驾驶车辆（autonomous vehicle，AV）进入任何允许的控制策略都无法避免约束违反的状态。此时，观察到碰撞本身不足以判断被测策略是否错过了原本可行的避险动作。FREA 因此先离线估计 AV 的最大可行域（largest feasible region，LFR），再用估计结果指导 CBV 策略学习。理论依据见 [Chen 等，FREA，第 3.1–3.2 节](https://arxiv.org/html/2406.02983v3#S3) 及[正式出版记录](https://proceedings.mlr.press/v270/chen25b.html)。

令 $x$ 为 AV 状态，$h(x)>0$ 表示违反约束。按原论文的 Hamilton–Jacobi 可达性（HJR）表述，在给定动力学、交通环境假设和允许策略集合下，最优可行性价值与最大可行域可写成

$$
V_h^*(x)=\min_{\pi^{\mathrm{AV}}}\max_{t\ge 0} h(x_t),
\qquad x_0=x,\quad a_t\sim\pi^{\mathrm{AV}}(\cdot\mid x_t),
\qquad
\mathcal S_f^*=\{x: V_h^*(x)\le 0\}.
$$

内层最大值描述沿轨迹出现的最严重约束违反，外层最小值描述 AV 通过策略选择降低该值的能力。存在满足约束的策略，并不保证当前 Expert 策略一定实施该策略。有限数据训练的 $V_h$ 是对理论量的近似，其零子水平集只能作为模型估计的可行域。

### 1.2 HJR 离线训练与价值尺度

[FREA 的离线学习方法](https://arxiv.org/html/2406.02983v3#S3.SS1)利用离线驾驶轨迹学习状态价值 $V_h$ 和动作价值 $Q_h$。本工程的 [HJR 实现](../../frea/feasibility/HJ_Reachability.py) 从离线批次读取 `obs`、`actions`、`next_obs`、`dones` 和 `ego_min_dis`。对本次检查点对应的配置，记训练数据中的 `ego_min_dis` 为 $d_{\mathrm{train}}$，则

$$
h(x)=
\begin{cases}
18,&d_{\mathrm{train}}\le 0.1\,\mathrm m,\\
-1,&d_{\mathrm{train}}>0.1\,\mathrm m.
\end{cases}
$$

这里的 $0.1\,\mathrm m$ 是构造约束信号的距离阈值。**判断模型可行性使用 $V_h=0$，判断是否处在分析边界带使用 $V_{\max}=-0.5$。** 后两者均为价值尺度上的分界，不能解释成米。

为说明训练目标，记 $u=1-\mathrm{done}$，$\gamma=0.98$。按 `compute_Qh_loss`，两个 $Q_h$ 输出头分别对以下目标做均方误差回归，其损失相加。

$$
y_h=u\left[(1-\gamma)h(x)+\gamma\max\{h(x),V_h(x')\}\right]+(1-u)h(x).
$$

按 `compute_Vh_loss` 与 `safe_expectile_loss`，取目标网络两个输出中的较大值 $\bar Q_{\max}=\max(\bar Q_{h,1},\bar Q_{h,2})$，记 $z=\bar Q_{\max}(x,a)-V_h(x)$，则状态价值的非对称平方损失为

$$
\mathcal L_V=\mathbb E_{\mathcal D}\!\left[
\left(\eta\,\mathbf 1\{z<0\}+(1-\eta)\,\mathbf 1\{z\ge 0\}\right)z^2
\right],\qquad \eta=0.9.
$$

负残差权重较大，体现了约束价值越低越有利的优化方向。这里用 $\eta$ 表示配置中的 `expectile`，与目标网络软更新系数 `tau` 区分。上述公式说明当前源码的训练逻辑。此次工作只读取现有权重，未从历史训练日志逐步复核六个检查点的优化过程。神经网络输出也未按 $h$ 的两个取值截断，记录中存在低于 $-1$ 甚至 $-2$ 的预测值。

### 1.3 可行性指导如何进入 CBV 更新

设 $s,s'$ 为以 AV 为观察中心、针对同一受控 CBV 构造的连续观测。为简化记号，下文省略从场景到 AV 观测的视角转换。对单个 HJR 模型，原始选择规则为

$$
I=\mathbf 1\{V_h(s)\le0\}\,\mathbf 1\{V_h(s')\le0\},
\qquad
A^{\mathrm{FREA}}=I\widehat A_r+(1-I)\widehat A_h .
$$

$\widehat A_r$ 是标准化后的 CBV 奖励优势，$\widehat A_h$ 是标准化后的可行性优势。[`FPPOAdv.train` 与 `get_surrogate_advantages`](../../frea/scenario/scenario_policy/rl/fppo_adv.py) 分别计算并标准化两类优势，再逐条选择，最后将所选优势代入 PPO 的裁剪代理目标。当前和下一状态均判为可行时采用奖励优势，任一端判为不可行时采用可行性优势。奖励优势可以为负，选择该分支不代表必然增加某个动作的概率。

**实现细节。** 当前代码 `get_feasibility_advantage_GAE` 默认取 $\widetilde Q_t=V_h(s')$。若当前 AV–CBV 间距不超过阈值且下一步超过阈值，则改取 $\widetilde Q_t=\max\{V_h(s'),M\}$。代码按 $\delta_t^h=V_h(s)-\widetilde Q_t$ 计算残差，再按 GAE 反向递推。这里按实际调用路径记录符号，需与[论文式（8）–（9）](https://arxiv.org/html/2406.02983v3#S3.SS2)书写的 $Q_h^*-V_h^*$ 区分。本研究仅重建指示量 $I$，不涉及两类优势的数值、符号或策略梯度重放。

### 1.4 单模型判定的局限

原始选择规则把连续价值压缩为二值条件。一端的预测跨越零点，就可能改变整条转移采用的优势分支。相反，如果各模型都在某一端判为不可行，即便它们在另一端存在分歧，最终仍可能都选择可行性优势。因此，状态符号分歧和转移分支分歧必须分别统计。还需区分两种原因，即主模型本身接近零边界，以及其他模型对同一转移给出不同判定。第 5.7 节采用分层比较考察二者的关系。

## 2. 研究问题与假设

以下假设用于组织既有离线证据。它们没有预注册的检验阈值，本记录报告描述性比较。

| 编号 | 研究假设 | 本轮可观测证据 | 对应结果 |
|---|---|---|---|
| H1 | 在相同观测上，不同 Seed 的 HJR 会给出不同的可行性判断 | 三模型状态分歧率及三对模型各自的分歧率 | 5.1、5.2 |
| H2 | 预测分歧能够改变同一转移的优势分支选择 | 三个 $I_k$ 的组合、分歧率和具体案例 | 5.1、5.3、5.4 |
| H3 | 在 Seed0 允许奖励优势时，辅助模型有异议的转移往往具有更小的 AV–CBV 间距 | 按支持比例比较间距分布，同时核对缺失 | 5.5、5.6 |
| H4 | 在主模型 $V_{\max}$ 相近的转移中，分歧仍提供与间距有关的区分信息 | 同地图、同区间内一致组与分歧组的均值和中位数 | 5.7 |
| H5 | 在 Seed0 判定的可行侧，边界带内的分歧比例高于远离边界的区域 | 两区分别以全部 $I_0=1$ 转移为分母 | 5.8 |

H1、H2 描述模型之间的差异。H3、H4 将模型输出与历史几何观测关联。H5 考察分歧在价值尺度上的分布。五项假设都不能单独回答哪个模型更准确、哪种更新机制会产生更好的闭环策略。

## 3. 实验设计与数据来源

### 3.1 分析对象与实验控制

本次进行同一批状态上的模型对照。按地图固定历史轨迹、观测内容、状态顺序和转移配对，分别使用该地图的 Seed0、Seed1、Seed2 权重。主模型指定为 Seed0，Seed1 与 Seed2 用于判断是否获得额外支持。两张地图单独统计，同一转移只在其所属地图计数一次。

| 对象 | 记录能够确认的事实 | 证据边界 |
|---|---|---|
| 离线 HJR | 六份既有检查点，地图 × Seed 一一对应，距离阈值目录为 `0.1` | 原始训练数据版本、随机初始化、采样顺序及完整训练日志未随本批次归档 |
| 产生轨迹的 AV 与 CBV | 采用 `eval_cbv_pretrained_with_expert/expert_fppo_adv_rule-based_seed0` 下的历史记录 | 策略身份按历史路径及日志命名规则识别，未核得当时加载的 CBV 权重哈希或轮次 |
| 多模型离线分析 | 只加载 HJR 的 `Vh_net`，在 CPU 上对同一观测推理 | 历史 CBV 策略没有重新加载，未使用改进 HJR 或另设公共评价 HJR |
| 几何观测 | 同一份 `records.pkl` 中按目标车辆 ID 提取的包围盒间距 | 受记录车辆数量限制，部分受控车辆有观测却没有保存间距 |

因此，“FREA Seed0 历史评价”与“本分析的主 HJR Seed0”是两个独立的标识。本记录不能证明历史 CBV 的训练恰好使用了本次离线加载的同一份 HJR Seed0 文件，也不能将差异唯一归因于随机初始化。

### 3.2 HJR 权重与配置

权重位于相邻项目的只读目录 `D:\work\cug\paper\FREA\frea\feasibility\model_ckpt`。本地 HJR 项目内的默认模型目录未提供这些权重。六个文件按下式定位，完整路径和 SHA256 见第 8.2 节。

```text
<模型根目录>/min_dis_threshold_0.1_seed{k}/Scenario9_{town}/model.HJR.2000000.torch
k ∈ {0, 1, 2}，town ∈ {Town02, Town05}
```

| 项目 | 本批次配置或记录值 |
|---|---|
| HJR 配置 | [`frea/feasibility/config/HJR.yaml`](../../frea/feasibility/config/HJR.yaml)，`scenario_id=9`，`obs_type=ego_obs` |
| 模型结构 | `CriticPPO` 实现 $V_h$，输入 $3\times6=18$ 维，隐藏层 64、64，输出 1 个标量。HJR 配置中 AV 动作维度为 3 |
| 距离与约束 | `min_dis_threshold=0.1` m，`M=18`，判定边界 `vh_boundary=0.0` |
| 离线训练配置 | `gamma=0.98`，`tau=0.005`，`expectile=0.9`，`lr=0.0003`，`batch_size=1024` |
| 训练预算标识 | `train_episode=2000000`，`save_freq=100000`，`buffer_capacity=100000` |
| 使用的检查点 | 六份均为 `model.HJR.2000000.torch`，由配置指定步号，不自动搜索其他实验或回退到随机权重 |
| 分析设备和精度 | CPU，`torch.float32`，`eval()`，`torch.inference_mode()`，检查输出为有限值 |

配置取自本批次 [`summary.json`](../../runs/hjr_disagreement/seed_0/20261215_210822_435661/summary.json)。[训练入口](../../frea/feasibility/train_feasibility.py)的外层计数对应离线批次更新循环。文件名中的 2,000,000 是检查点步号，不能解释为 200 万次 CARLA 评价 Episode。未取得逐步训练记录，表中训练参数按当前代码和运行配置列出。

### 3.3 历史评价数据、路线和 Episode

原始记录根目录为

```text
D:\work\cug\paper\HJR\log\eval\eval_cbv_pretrained_with_expert\expert_fppo_adv_rule-based_seed0\
├── Scenario9_Town02\records.pkl
└── Scenario9_Town05\records.pkl
```

[日志命名逻辑](../../frea/util/logger.py)将评价对象、预训练搭配、AV、场景策略、CBV 选择方式和运行 Seed 编入路径。此处 `expert` 是 AV，`fppo_adv` 对应 FREA，`rule-based` 是 CBV 选择方式。工作区还存在 `eval_cbv_pretrained_with_plant` 下同名的评价子目录，本批次未混用其数据。

每个 `records.pkl` 是以 `data_id` 为键、按决策先后排列的记录列表为值的字典。下表按[评价配置](../../frea/scenario/config/FPPO_adv_eval.yaml)、[Scenario9 的 10 次重复清单](../../frea/scenario/config/scenario_type/Scenario9_Town05_Town02_10x.json)和[路线 XML](../../frea/scenario/scenario_data/route/scenario_09_routes/)交叉映射。路线号使用 JSON 的 `route_id`，对应 XML 文件名后缀。各单元格按列内顺序一一对应。

| 地图 | 路线数 | 路线号 | 每条路线对应的 Episode ID 范围（含端点） | Episode 数 |
|---|---:|---|---|---:|
| Town02 | 7 | 12、13、14、15、16、20、21 | 80–89、90–99、100–109、110–119、120–129、130–139、140–149 | 70 |
| Town05 | 8 | 08、10、18、23、24、25、26、27 | 0–9、10–19、20–29、30–39、40–49、50–59、60–69、70–79 | 80 |

原始记录中的 150 个 Episode 键与上述配置匹配，每条路线对应 10 次记录。路线映射来自对现有配置和记录键的核对，未取得历史启动时的完整配置快照。路线重复运行不等同于独立的模型训练 Seed。

| 地图 | 记录决策步 | 无 CBV 的步数 | 1 辆 CBV 的步数 | 2 辆 CBV 的步数 | AV–CBV 状态数 | 连续转移数 |
|---|---:|---:|---:|---:|---:|---:|
| Town02 | 15,842 | 8,211 | 5,082 | 2,549 | 10,180 | 10,021 |
| Town05 | 16,268 | 10,362 | 5,289 | 617 | 6,523 | 6,372 |

统计单位是“决策步 × 受控车辆”。同一步存在两辆 CBV 时贡献两个状态。例如 Town02 的状态总数为 $5{,}082+2\times2{,}549=10{,}180$。无 CBV 的步不贡献状态，但保留其时间位置以阻断跨空步配对。

### 3.4 状态输入、推理和连续转移构造

1. **读取观测。** 用 `joblib.load` 读取各地图的历史记录。依次遍历 Episode、从 0 开始的列表下标 `step`、`record["ego_CBV_obs"]` 中的 `cbv_id`。每个键对应一份已记录的 AV 视角观测。状态唯一键为 `(map, episode, cbv_id, step)`。
2. **确定输入。** 按 [`get_records`、`get_ego_obs` 和 `get_relative_info`](../../frea/gym_carla/envs/utils.py)，第一行是 AV，第二行是目标 CBV，第三行为零填充。每行依次为 AV 坐标系下的横纵坐标分量 $x,y$、包围盒的完整长宽、相对航向角和车辆自身的前向速度。位置与尺寸以 m 计，航向角用 rad，速度用 m/s。按行展平成 18 维向量。脚本直接使用历史数组，不根据间距反推输入。
3. **共用同一批状态。** 对同一地图的完整输入张量依次加载三个 `Vh_net`。每列预测均对应相同状态行。推理复用 [`CriticPPO`](../../frea/gym_carla/net.py) 及 [`load_trusted_checkpoint`](../../frea/util/checkpoint.py)，与 `HJR.get_feasibility_Vs` 的展平及前向路径相符。没有加载 $Q_h$、优化器或 CBV 网络。
4. **构造转移。** 只在同一地图、同一 Episode、同一 CBV ID 的相邻记录 $t,t+1$ 之间配对。两条记录的 `current_game_time` 之差须与 0.1 s 相符，脚本使用 `math.isclose`，绝对容差 $10^{-6}$ s。逐步刷新上一步的 ID 集合，CBV 消失后再出现不会跨缺口连接。每个 Episode 开头清空配对状态。
5. **确定统计对象。** 单独出现或末尾的状态仍参与状态分歧率，只有具备相邻端点的记录才进入转移统计。相邻转移允许共享端点，不能假设各行相互独立。

### 3.5 两端间距与缺失规则

[环境记录入口](../../frea/gym_carla/envs/carla_env.py)在分析模式下调用 `get_records`。按[该函数及几何计算实现](../../frea/gym_carla/envs/utils.py)，`get_nearby_vehicles` 先按车辆中心距离排序，在搜索半径内默认最多把前三辆车写入 `BVs_id`。`bbox=True` 时，`BVs_ego_dis` 依相同顺序保存包围盒间最短距离，底层使用三维包围盒与 GJK 距离计算。中心距离用于确定记录顺序，本研究统计的是包围盒间距。

对每条 $I_0=1$ 的转移，分别回到两端原始记录，核对 Episode、AV ID、CBV ID、相邻步和时间。检查目标 CBV 同时属于 `CBVs_id` 和 `ego_CBV_obs`，然后在**各端分别**查询 `BVs_id` 中对应的唯一索引，以该索引读取 `BVs_ego_dis`。两端车辆排序可以变化，不能沿用同一个数组下标。

仅在两端间距均可唯一匹配、为有限非负数时取较小值。任一端缺失，整条转移计为间距缺失。未用 `ego_min_dis`、其他车辆间距、中心距离、单端间距或重建几何量代替。间距缺失只影响距离统计，不影响预测、组合及区域分歧比例的分母。

### 3.6 已执行的离线流程

| 阶段 | 实际操作 | 数据产品与位置 |
|---|---|---|
| 基础预测 | 运行 [`eval_analysis/hjr_disagreement.py`](../../eval_analysis/hjr_disagreement.py)，按地图读取两份记录及六份检查点 | `summary.csv`、`summary.json`、两张地图各一份 `*_predictions.csv` 和 `*_transitions.csv` |
| 判断与分支复核 | 用临时只读 Python 命令对预测列按零阈值重算布尔量、两两分歧和组合，核对所列案例 | 第 5.1–5.4 节。未另存独立分析脚本 |
| 距离匹配及分层 | 用只读 Python 命令连接转移表与同源 `records.pkl`，按支持比例、$V_{\max}$ 和分歧类别汇总 | 第 5.5–5.7 节。原批次未保存逐转移间距表 |
| 区域对照 | 按已确认的 $-0.5$ 分界合并五档原始计数，与已存转移表复核 | 第 5.8 节。汇总同一批转移的区域计数 |

基础脚本只直接生成第一行所列的六个文件。后续表格的可追溯依据为这六个文件、两份历史记录和明确的统计规则。第 8 节列出原运行命令和复核步骤。

## 4. 评价指标定义

以下各式均在单张地图内计算。用 $\mathcal S$ 表示按唯一键区分的观测样本集合，$\mathcal T$ 表示有效连续转移集合，$N_S=\lvert\mathcal S\rvert$，$N_T=\lvert\mathcal T\rvert$。相同数值的观测若来自不同步或车辆，仍各自计数。$\mathbf 1\{\cdot\}$ 为指示函数，$k\in\{0,1,2\}$ 为 HJR Seed。所有比率先以原始计数相除，再转换为百分数。分母为零时该比率无定义。

### 4.1 状态可行性与转移分支判断

记 $V_k(s)$ 为 Seed $k$ 的 HJR 状态价值预测。对状态 $s$ 和转移 $q=(s,s')$ 定义

$$
F_k(s)=\mathbf 1\{V_k(s)\le0\},
\qquad
I_k(q)=F_k(s)F_k(s').
$$

$F_k=1$ 表示该模型判定状态可行，恰好为零归入可行侧。$I_k=1$ 表示两端均通过判定，对应奖励优势分支。$I_k=0$ 表示至少一端未通过判定，对应可行性优势分支。组合始终按 $(I_0,I_1,I_2)$ 排列，保留前导零。

### 4.2 状态分歧率 SDR 与两两分歧率

$$
\mathrm{SDR}=
\frac{\sum_{s\in\mathcal S}\mathbf 1\{\min_k F_k(s)\ne\max_k F_k(s)\}}{N_S},
\qquad
\mathrm{SDR}_{ij}=
\frac{\sum_{s\in\mathcal S}\mathbf 1\{F_i(s)\ne F_j(s)\}}{N_S},\quad i<j .
$$

分子分别为三模型未达成一致的状态数、指定两模型二值判断不同的状态数。两者分母都是全部 AV–CBV 状态数。三个模型即使给出不同的连续预测，只要在零点同侧，就不会产生状态分歧。

### 4.3 优势函数选择分歧率 ASDR 与组合占比

令 $D(q)=\mathbf 1\{\min_k I_k(q)\ne\max_k I_k(q)\}$。对应的转移分歧率为

$$
\mathrm{ASDR}=\frac{\sum_{q\in\mathcal T}D(q)}{N_T}
=1-\frac{n_{000}+n_{111}}{N_T}.
$$

对任一组合 $b\in\{0,1\}^3$，定义 $n_b=\sum_{q\in\mathcal T}\mathbf 1\{(I_0,I_1,I_2)=b\}$，组合占比为 $n_b/N_T$。ASDR 的分子包括除 `000` 和 `111` 外的六类转移。它衡量换用不同 HJR 时分支选择可能发生变化的频率，未计算实际优势值差异。

### 4.4 主模型奖励分支上的分歧比例 R_adv

令 $\mathcal T_0=\{q\in\mathcal T:I_0(q)=1\}$，$N_0=\lvert\mathcal T_0\rvert$。则

$$
R_{\mathrm{adv}}=
\frac{\sum_{q\in\mathcal T_0}\mathbf 1\{I_1(q)=0\ \lor\ I_2(q)=0\}}{N_0}
=\frac{n_{100}+n_{101}+n_{110}}{n_{100}+n_{101}+n_{110}+n_{111}}.
$$

分母只包含主模型选择奖励优势的转移。两个辅助模型均不同意时，转移只计一次。该指标关注主模型已允许对抗奖励指导、但至少一个辅助模型不支持的样本，不等于误判率。

### 4.5 模型支持比例 p

$$
p(q)=\frac{I_0(q)+I_1(q)+I_2(q)}{3}.
$$

分子为选择奖励优势的模型数，分母固定为 3。本研究在 $\mathcal T_0$ 中比较 `111`（$p=1$）、`110` 与 `101` 合并（$p=2/3$）、`100`（$p=1/3$）。$p$ 只表示三模型的支持份额，尚未校准为可行概率或安全置信度。

### 4.6 主模型转移价值 Vmax 与区域分歧比例

$$
V_{\max}(q)=\max\{V_0(s),V_0(s')\},
\qquad I_0(q)=1\iff V_{\max}(q)\le0.
$$

取两端较大值保留了主模型切换分支所需的判断量。在 $\mathcal T_0$ 内，越接近零表示两端中至少有一端的预测离判定边界越近。该值不表示状态空间中的几何距离。五档分层边界依次为 $-\infty,-2,-1,-0.5,-0.25,0$，首档取 $V_{\max}<-2$，中间三档左闭右开，最后一档含两个端点。

令 $\mathcal T_R=\{q\in\mathcal T_0:V_{\max}(q)\in R\}$。本研究约定

$$
R_{\mathrm{Far}}=(-\infty,-0.5),\qquad
R_{\mathrm{Band}}=[-0.5,0],\qquad
r_D(R)=\frac{\sum_{q\in\mathcal T_R}D(q)}{\lvert\mathcal T_R\rvert}.
$$

分子是该区的 `110+101+100` 转移数，分母是该区全部 $I_0=1$ 转移数，包括间距缺失项。Far 和 Band 仅描述主模型可行侧的两个价值区间。分界为本研究采用的分析口径，未经过最优阈值选择。

### 4.7 两端最小包围盒间距与有效样本

设 $c$ 为目标 CBV，$j_t(c)$ 为其 ID 在时刻 $t$ 的 `BVs_id` 中的唯一位置。令 $d_t(c)$ 为 `BVs_ego_dis` 在该位置记录的 AV 与 $c$ 的包围盒间距。定义

$$
d_{\min}(q,c)=\min\{d_t(c),d_{t+1}(c)\}.
$$

它是相邻两个采样时刻的较小间距，不能代表两时刻之间的连续时间最小值，也不能代表整段轨迹的最近距离。对任一分组 $G$，记两端均有有效间距的子集为 $G_d$，则

$$
n_{\mathrm{valid}}=\lvert G_d\rvert,\quad
n_{\mathrm{miss}}=\lvert G\rvert-\lvert G_d\rvert,\quad
\bar d_G=\frac{\sum_{q\in G_d}d_{\min}(q,c_q)}{\lvert G_d\rvert}.
$$

中位数、P25、P75 分别在 $G_d$ 上取第 50、25、75 百分位，采用 NumPy 默认线性插值。各有效转移等权，跨表合并时使用原始计数或样本，不对各分组的均值、中位数或比例简单平均。

## 5. 实验结果与分析

本节所有表格均来自批次 `20261215_210822_435661`。第 5.1–5.4 节使用该批次的预测表和转移表，第 5.5–5.7 节另按第 3.5 节匹配历史间距，第 5.8 节恢复各区域全部转移计数。百分数显示四位小数，案例预测显示五位小数，间距显示三位小数。所有分组和比较均在显示舍入之前完成。

### 5.1 基础统计与三个分歧指标

**表 1　单地图状态、转移与主模型奖励分支统计**

| 地图 | 状态数 $N_S$ | 分歧状态数 | SDR | 转移数 $N_T$ | 分歧转移数 | ASDR | $I_0=1$ 数 | 其中分歧数 | $R_{\mathrm{adv}}$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Town02 | 10,180 | 1,384 | 13.5953% | 10,021 | 1,415 | 14.1203% | 8,374 | 1,017 | 12.1447% |
| Town05 | 6,523 | 1,176 | 18.0285% | 6,372 | 1,160 | 18.2046% | 4,486 | 616 | 13.7316% |

两张地图都存在状态判定分歧和优势分支分歧，Town05 的三个比例均较高。Town02 的 $R_{\mathrm{adv}}$ 为 $1{,}017/8{,}374$，Town05 为 $616/4{,}486$。SDR 和 ASDR 采用不同统计单位，不能用二者相减估算有多少状态分歧传播到策略更新。

### 5.2 三模型两两状态分歧

**表 2　同一状态上两模型判定不一致的数量及比例**

| 地图 | 状态总数 | Seed0 与 Seed1 | Seed0 与 Seed2 | Seed1 与 Seed2 |
|---|---:|---:|---:|---:|
| Town02 | 10,180 | 901（8.8507%） | 893（8.7721%） | 974（9.5678%） |
| Town05 | 6,523 | 671（10.2867%） | 806（12.3563%） | 875（13.4141%） |

两图中 Seed1 与 Seed2 的两两分歧率均最高，但这不能说明 Seed0 更接近真实可行域。对三个二值判断，每个非一致状态恰好产生两对不一致结果。Town02 的三对分歧数之和为 $2{,}768=2\times1{,}384$，Town05 为 $2{,}352=2\times1{,}176$，与表 1 一致。

### 5.3 八种优势函数选择组合

**表 3　按全部连续转移统计的组合频数和比例**

| $(I_0,I_1,I_2)$ | Town02 数量 | Town02 占比 | Town05 数量 | Town05 占比 |
|:---:|---:|---:|---:|---:|
| `000` | 1,249 | 12.4638% | 1,342 | 21.0609% |
| `001` | 39 | 0.3892% | 199 | 3.1230% |
| `010` | 146 | 1.4569% | 165 | 2.5895% |
| `011` | 213 | 2.1255% | 180 | 2.8249% |
| `100` | 217 | 2.1655% | 123 | 1.9303% |
| `101` | 351 | 3.5026% | 200 | 3.1387% |
| `110` | 449 | 4.4806% | 293 | 4.5982% |
| `111` | 7,357 | 73.4158% | 3,870 | 60.7345% |
| **合计** | **10,021** | **100%** | **6,372** | **100%** |

两图均观察到全部八种组合。其中 `111` 数量最多，`000` 次之。主模型允许奖励优势但两位辅助模型均不支持的 `100` 也实际存在。另有 `001`、`010`、`011` 三类主模型选择可行性优势的分歧，它们进入 ASDR，但不进入 $R_{\mathrm{adv}}$ 和第 5.5–5.8 节。表内各行百分数独立舍入。

### 5.4 实际存在分歧的状态转移案例

每张地图展示五条来自不同 Episode、覆盖五种组合的例子，与先前展示的样本键一致。每个模型列按“当前 $V_k(s)$ → 下一状态 $V_k(s')$”排列，末列依次给出三个模型的 $I_k$。案例用于说明开关如何发生变化，不能用其出现次数估计总体比例。

**表 4　Town02 的五条分歧转移**

| Episode | CBV ID | 决策步 | Seed0 当前 → 下一步 | Seed1 当前 → 下一步 | Seed2 当前 → 下一步 | $I_0 I_1 I_2$ |
|---:|---:|:---:|---:|---:|---:|:---:|
| 90 | 1285 | 64→65 | -0.45626 → -1.82197 | 0.04639 → -1.09885 | 0.09362 → -0.65248 | `100` |
| 80 | 1283 | 92→93 | -1.38808 → -1.18182 | -0.98746 → -0.95982 | 0.18374 → -0.22208 | `110` |
| 81 | 1302 | 260→261 | -0.09302 → 0.01595 | -1.68140 → -1.68293 | -0.68305 → -1.13893 | `011` |
| 91 | 1302 | 62→63 | -1.32805 → -1.52430 | 0.11690 → -1.15471 | -0.85608 → -0.19964 | `101` |
| 83 | 1338 | 86→87 | 2.50861 → -1.88032 | -0.90853 → -0.49425 | -0.53442 → 1.30619 | `010` |

Episode 90 的三个下一状态预测均为负，当前时刻只有 Seed0 判为可行，得到 `100`。Episode 81 的三个当前预测均为负，下一步 Seed0 变为 $0.01595$，另两个模型仍为负，得到 `011`。两例分别展示了当前端和下一端如何决定分支。CBV ID 1302 在两个 Episode 中重复出现，配对时必须保留 Episode 键。

**表 5　Town05 的五条分歧转移**

| Episode | CBV ID | 决策步 | Seed0 当前 → 下一步 | Seed1 当前 → 下一步 | Seed2 当前 → 下一步 | $I_0 I_1 I_2$ |
|---:|---:|:---:|---:|---:|---:|:---:|
| 0 | 233 | 65→66 | -0.62675 → -0.73508 | -0.27265 → -0.03804 | 0.42347 → 1.86373 | `110` |
| 1 | 255 | 61→62 | -0.54312 → 0.98449 | -0.02698 → 2.40882 | -0.30437 → -0.98717 | `001` |
| 12 | 281 | 89→90 | -1.42261 → -0.51437 | -0.93739 → 0.24873 | 1.62187 → 2.26494 | `100` |
| 3 | 292 | 28→29 | 1.79026 → 1.67165 | -0.09096 → -0.58185 | 4.58290 → 5.82883 | `010` |
| 13 | 300 | 6→7 | -2.03965 → -0.28676 | -0.20501 → 0.01880 | -1.08171 → -0.37208 | `101` |

Episode 13 中，Seed1 在下一端给出 $0.01880$，使其分支与 Seed0、Seed2 不同。此时 Seed0 的 $V_{\max}=-0.28676$，落在 Band。另一个例子是 Episode 12 的 `100`，Seed0 的 $V_{\max}=-0.51437$，已经落在 Far。主模型距零点较远时同样可能出现异议。

### 5.5 不同支持比例下的车辆间距分布

**表 6　仅保留 $I_0=1$ 后，两端最小包围盒间距的完整样本统计**

| 地图 | 组合 | $p$ | 原始数 | 有效数 | 缺失数 | 均值（m） | 中位数（m） | P25（m） | P75（m） |
|---|:---:|:---:|---:|---:|---:|---:|---:|---:|---:|
| Town02 | `111` | 1 | 7,357 | 5,593 | 1,764 | 9.143 | 7.652 | 5.189 | 13.585 |
| Town02 | `110+101` | 2/3 | 800 | 800 | 0 | 4.418 | 4.075 | 1.911 | 5.493 |
| Town02 | `100` | 1/3 | 217 | 217 | 0 | 5.924 | 4.275 | 3.040 | 7.205 |
| Town05 | `111` | 1 | 3,870 | 3,628 | 242 | 8.157 | 7.244 | 4.110 | 11.371 |
| Town05 | `110+101` | 2/3 | 493 | 490 | 3 | 5.086 | 3.690 | 1.517 | 6.540 |
| Town05 | `100` | 1/3 | 123 | 123 | 0 | 3.690 | 3.107 | 1.839 | 4.163 |

在两图可匹配的样本中，`111` 的均值和中位数均高于两个分歧组。Town05 的均值和中位数随支持比例下降而下降，但 $p=1/3$ 的 P25 高于 $p=2/3$。Town02 的 $p=1/3$ 组均值和中位数反而高于 $p=2/3$ 组。现有数据更一致地支持区分“全体支持”和“存在异议”，对按支持比例严格排序的支持有限。

### 5.6 间距缺失的数量、原因与影响

**表 7　各端间距匹配失败的转移数**

| 地图 | 组合 | 仅当前端缺失 | 仅下一端缺失 | 两端均缺失 | 缺失转移合计 |
|---|:---:|---:|---:|---:|---:|
| Town02 | `111` | 1 | 27 | 1,736 | 1,764 |
| Town02 | `110+101` | 0 | 0 | 0 | 0 |
| Town02 | `100` | 0 | 0 | 0 | 0 |
| Town05 | `111` | 4 | 5 | 233 | 242 |
| Town05 | `110+101` | 1 | 0 | 2 | 3 |
| Town05 | `100` | 0 | 0 | 0 | 0 |

缺失均对应目标 CBV ID 在至少一端的 `BVs_id` 中未出现。两端均缺失的转移只计一次。Town02 共缺失 1,764 条，全部集中在 `111`。Town05 共缺失 245 条，其中 242 条来自 `111`。目标车出现在受控车辆观测中并不保证它也进入附近车辆距离列表。

记录范围和默认三车上限都可能使目标车不在列表内。现有字段不能逐条区分具体原因，也不能恢复真实的缺失间距。由于保存条件与车辆位置及周围车流有关，缺失可能具有选择性。表 6 与下文的距离统计只描述两端均匹配的样本。缺失对组间差异方向及大小的影响尚未确定。

### 5.7 按主模型 Vmax 分层后的五区间组内比较

在 $I_0=1$ 条件下，将 `111` 记为一致组，将 `110+101+100` 合并为分歧组。按第 4.6 节给出的区间划分，直接在每档有效转移上计算均值和中位数。两组的原始样本数分别等于该组有效数与缺失数之和。表中所有间距均以 m 计。

**表 8　Town02 同一价值区间内的最小包围盒间距**

| $V_{\max}$ 区间 | 一致有效 | 一致缺失 | 一致均值 | 一致中位数 | 分歧有效 | 分歧缺失 | 分歧均值 | 分歧中位数 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| $(-\infty,-2)$ | 849 | 193 | 8.578 | 6.222 | 468 | 0 | 3.209 | 3.571 |
| $[-2,-1)$ | 3,526 | 820 | 8.895 | 7.625 | 240 | 0 | 5.299 | 5.078 |
| $[-1,-0.5)$ | 980 | 735 | 10.672 | 9.203 | 207 | 0 | 6.426 | 5.718 |
| $[-0.5,-0.25)$ | 161 | 16 | 8.520 | 7.047 | 56 | 0 | 5.594 | 4.727 |
| $[-0.25,0]$ | 77 | 0 | 8.584 | 5.971 | 46 | 0 | 8.761 | 8.248 |
| **合计** | **5,593** | **1,764** | — | — | **1,017** | **0** | — | — |

Town02 前四档中，分歧组的均值与中位数均更小。最接近零点的 $[-0.25,0]$ 档出现反向结果，分歧组的中位数为 8.248 m，一致组为 5.971 m。该档两组均无距离缺失，不能用本档的距离缺失解释反转。样本量分别为 46 和 77，尚不足以据此确定反转的原因。另需注意 $[-1,-0.5)$ 档的一致组有 735 条缺失，分歧组无缺失。

**表 9　Town05 同一价值区间内的最小包围盒间距**

| $V_{\max}$ 区间 | 一致有效 | 一致缺失 | 一致均值 | 一致中位数 | 分歧有效 | 分歧缺失 | 分歧均值 | 分歧中位数 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| $(-\infty,-2)$ | 130 | 20 | 5.869 | 5.659 | 29 | 0 | 4.450 | 4.411 |
| $[-2,-1)$ | 2,162 | 100 | 8.516 | 7.625 | 170 | 0 | 4.828 | 3.791 |
| $[-1,-0.5)$ | 1,148 | 107 | 7.801 | 7.063 | 270 | 3 | 4.470 | 2.977 |
| $[-0.5,-0.25)$ | 144 | 15 | 7.953 | 7.817 | 88 | 0 | 5.231 | 4.061 |
| $[-0.25,0]$ | 44 | 0 | 7.216 | 6.477 | 56 | 0 | 5.874 | 3.407 |
| **合计** | **3,628** | **242** | — | — | **613** | **3** | — | — |

Town05 五档分歧组的均值与中位数均小于对应一致组。最接近零点的一档中，两组都没有缺失，分歧组和一致组的中位数分别为 3.407 m 和 6.477 m，与 Town02 同档的方向相反。该地图差异限制了对近边界样本的一般化解释。

两张地图合计十个区间中，有九个区间呈现分歧组均值和中位数同时较小的现象。这里的“控制”指分箱后在箱内比较。箱内价值分布、相对速度、行驶方向、道路结构和交通密度仍可不同。这十个区间也不能当作十次独立重复实验。现有结果仅提示粗分层后仍有区分信息，没有估计严格条件下的独立效应。

### 5.8 Far 与 Band 区域的分歧比例

按研究者确认的分界，将表 8、表 9 的前三档合为 Far，后两档合为 Band。区域分母包含该区全部 $I_0=1$ 的转移。间距缺失不会导致 $I_k$ 缺失，因此两组计数均须加回间距缺失数。本表由既有五档计数合并，并用原始预测转移表核对。

**表 10　主模型可行侧各区域的优势分支分歧比例**

| 地图 | 区域 | $V_{\max}$ 条件 | 一致数 `111` | 分歧数 `110+101+100` | 区域总数 | 区内分歧比例 |
|---|---|---|---:|---:|---:|---:|
| Town02 | Far | $V_{\max}<-0.5$ | 7,103 | 915 | 8,018 | 11.4118% |
| Town02 | Band | $-0.5\le V_{\max}\le0$ | 254 | 102 | 356 | 28.6517% |
| Town05 | Far | $V_{\max}<-0.5$ | 3,667 | 472 | 4,139 | 11.4037% |
| Town05 | Band | $-0.5\le V_{\max}\le0$ | 203 | 144 | 347 | 41.4986% |

两张地图的 Band 区内分歧比例均高于 Far。与此同时，Far 的样本基数更大，Town02 有 915 条分歧发生在 Far、102 条在 Band，Town05 分别为 472 条和 144 条。因而“边界带中的分歧比例更高”与“大多数分歧转移发生在远区”同时成立。仅凭边界带筛选会遗漏较多实际分歧，表中结果也没有证明当前分界最优。

分母核对示例为 Town05 的 Far。其分歧数为 $29+170+(270+3)=472$，其中 3 条没有完整间距。两区相加，Town02 恢复 $(915+102)/(8{,}018+356)=1{,}017/8{,}374$，Town05 恢复 $(472+144)/(4{,}139+347)=616/4{,}486$，均与表 1 的 $R_{\mathrm{adv}}$ 一致。

## 6. 研究发现与结论

### 6.1 假设与证据的对应关系

| 假设 | 本批次证据 | 结论适用范围 |
|---|---|---|
| H1　状态预测分歧 | 表 1、2 中两图的 SDR 和三对分歧率均非零 | 已观察到相同输入的可行性判断分歧，尚不能分解训练差异来源 |
| H2　分歧影响分支选择 | 表 3 出现六种非一致组合，表 4、5 可逐端复算 | 已确认同一转移代入不同模型会产生不同分支，未观测重新训练后的参数差异 |
| H3　分歧与几何间距有关 | 表 6 中两类分歧组的均值、中位数均低于一致组 | 对完整样本的组间差异有描述性支持。两图未共同支持严格单调的剂量关系 |
| H4　给定主模型预测范围后仍有区分信息 | 表 8、9 所示十档中九档同向，Town02 最靠近零的一档反向 | 获得初步分层证据。精确控制后的增量预测能力、统计显著性及因果性仍未知 |
| H5　边界带分歧比例较高 | 表 10 中两图均为 Band 高于 Far | 在所选阈值、主模型及轨迹下成立，不代表分歧只发生在边界附近 |

H1 和 H2 可以直接根据已存模型输出核实。H3 至 H5 依赖具体样本、分组和分母。H3、H4 还受到间距缺失的影响。上述观察支持继续研究一致性是否适合作为策略更新的辅助信息，不能直接证明降权机制有效。

### 6.2 可用于论文的结论边界

- **模型预测分歧**是同一输入上输出符号或优势分支选择的差异。三模型全部同意也可能存在共同偏差。
- **预测误差**需要独立的参考真值。此次没有每个状态的真实可行标签，不能把少数意见判错，也不能把多数意见作为真值。
- **物理间距和危险程度**处在不同层次。间距描述某一对车辆的空间接近程度，危险程度还与相对速度、运动方向、可用避险空间和未来交互有关。仅凭较小的 $d_{\min}$ 无法推断必然碰撞。
- **真实不可行性**涉及在既定动力学和约束下是否仍存在可行的 AV 策略。单条历史轨迹、单次碰撞、一次 $V_h>0$ 或多模型投票均不能独立完成该证明。

### 6.3 局限与尚未验证的问题

1. 历史数据只覆盖两张地图、Scenario9、指定 Expert 搭配及一个历史策略 Seed 标签。模型分歧随轨迹分布变化的程度尚不清楚。
2. 每图只有三个检查点，主模型固定为 Seed0。$R_{\mathrm{adv}}$、$V_{\max}$ 及其后的筛选均依赖主模型身份。不能据此断言换用其他主模型也会得到相同结果。
3. 同一条轨迹中多个 CBV 共享 AV，同一 CBV 的连续转移还会共享端点。统计按转移等权，较长的交互贡献更多样本。本轮未进行考虑 Episode 或路线聚类的显著性检验。
4. 距离缺失集中于一致组，分箱内也存在明显不平衡。当前比较缺少未记录车辆的真实间距，无法量化选择偏差。
5. 这批数据只能重建分支判定。没有比较不同降权方案的在线训练稳定性、策略性能、对抗性、近失事件或可避免性，不能从离线分歧推断闭环收益。

## 7. 候选算法设计

**两种候选方案均待验证。** 本节记录研究者确认的降权规则及其拟议作用位置。两种方案均未在本轮实现、训练或进行闭环评价。

### 7.1 共同设计约束

保留主模型 Seed0 对优势分支的决定权，辅助模型只影响已选中奖励优势的样本。令 $\widehat A_r$ 与 $\widehat A_h$ 沿用原流程分别标准化后的优势。以 $w(q)$ 表示奖励优势权重，统一形式为

$$
A_w(q)=I_0(q)\,w(q)\widehat A_r(q)
       +\bigl(1-I_0(q)\bigr)\widehat A_h(q).
$$

原始单模型 FREA 对应 $w\equiv1$。当 $I_0=0$ 时，仍完整使用主模型的可行性优势，即使另外两个模型都选择奖励优势也不改变分支。当 $I_0=1$ 时，降权仅缩放奖励优势，剩余权重不分配给可行性优势。该定义不改变即时奖励、价值网络的回归目标或 HJR 的判定边界。

### 7.2 候选一　基于支持比例的线性降权

$$
w_{\mathrm{lin}}(q)=p(q)=\frac{I_0(q)+I_1(q)+I_2(q)}{3},
\qquad
A_{\mathrm{lin}}(q)=I_0(q)p(q)\widehat A_r(q)+(1-I_0(q))\widehat A_h(q).
$$

设计动机是让每个支持奖励分支的模型贡献相同份额。主模型得到一票辅助支持时保留 $2/3$ 的奖励优势，两位辅助模型都持异议时保留 $1/3$。该规则隐含“支持数越少，奖励优势应被削弱得越多”的排序假设。三个模型的支持比例没有经过概率校准，表 6 也没有在两图上给出一致的严格单调关系。

### 7.3 候选二　基于是否一致的固定降权

在主模型允许奖励优势的前提下，将所有存在异议的样本归为一组。令固定降权系数 $\lambda=0.5$，与 GAE 递推系数区分。

$$
w_{\mathrm{fix}}(q)=1-(1-\lambda)D(q),
\qquad
A_{\mathrm{fix}}(q)=
\begin{cases}
\widehat A_h(q),&I_0(q)=0,\\
\widehat A_r(q),&(I_0,I_1,I_2)=(1,1,1),\\
0.5\,\widehat A_r(q),&I_0(q)=1,\ D(q)=1 .
\end{cases}
$$

**表 11　原始规则与两种候选方案的逐样本输出（设计值）**

| 组合 | $p$ | 原始 FREA（主模型为 Seed0） | 线性降权 | 固定降权 |
|---|---|---|---|---|
| `111` | $1$ | $\widehat A_r$ | $\widehat A_r$ | $\widehat A_r$ |
| `110`、`101` | $2/3$ | $\widehat A_r$ | $\tfrac23\widehat A_r$ | $0.5\widehat A_r$ |
| `100` | $1/3$ | $\widehat A_r$ | $\tfrac13\widehat A_r$ | $0.5\widehat A_r$ |
| `000`、`001`、`010`、`011` | $0$、$1/3$ 或 $2/3$ | $\widehat A_h$ | $\widehat A_h$ | $\widehat A_h$ |

固定方案对 `110` 和 `101` 的缩放强于线性方案，对 `100` 的缩放弱于线性方案。两者都保持优势的正负号，缩小正、负奖励优势的绝对值。由于 PPO 还涉及概率比裁剪、其他样本及熵项，系数 0.5 不能解释为整个策略更新幅度减半。

### 7.4 当前优先考虑固定降权的依据

两图的完整样本均显示，一致组的平均间距和中位数高于两类分歧组。进一步区分一票异议与两票异议时，Town02 的排序与 Town05 不同。固定方案只需要“存在异议时是否值得减弱奖励优势”这一假设，减少了对异议数量与理想降权幅度之间关系的依赖。与只按主模型价值划定边界带相比，直接利用分歧也能覆盖表 10 中的大量 Far 异议样本。

当前将固定降权列为优先验证的方案。$\lambda=0.5$ 是约定的候选取值，未经本批数据优化。尚无证据证明该取值优于其他系数，也没有证据说明固定降权优于线性降权或原始 FREA。

## 8. 实验复现与资料索引

### 8.1 运行身份与分析入口

| 项目 | 实际记录 |
|---|---|
| 本地项目根目录 | `D:\work\cug\paper\HJR` |
| 基础推理标识 | `20261215_210822_435661`，2026 年 12 月 15 日，`completed` |
| 本地测试分支 | `codex/test-hjr-disagreement` |
| 基础 Git 提交 | `88da62229d192fef554ba4db2ae4f5af472e9fb4` |
| 分析入口 | [`eval_analysis/hjr_disagreement.py`](../../eval_analysis/hjr_disagreement.py) |
| 入口文件 SHA256 | `015352193d1bd579bd99b3fc656a4d707ca08847f5cbfa29ccab9fa1b93aafa2` |
| Python | `D:\work\python\Miniconda\conda\envs\frea_wwj\python.exe`，本地 Python 3.11.18，CPU 推理 |
| 结果目录 | [`runs/hjr_disagreement/seed_0/20261215_210822_435661/`](../../runs/hjr_disagreement/seed_0/20261215_210822_435661/) |

`summary.json` 中的提交号对应运行时的仓库 HEAD。分析脚本当时是新增文件，不能仅靠检出该提交恢复脚本。本次核对中工作区脚本的 SHA256 与运行清单一致。归档或迁移时需同时保留脚本、配置、原始数据及本次结果。运行清单未冻结全部 Python 依赖版本。

原始 PowerShell 命令如下，仅用于说明如何重建基础批次。本次文档整理没有执行该推理命令。

```powershell
Set-Location -LiteralPath 'D:\work\cug\paper\HJR'
& 'D:\work\python\Miniconda\conda\envs\frea_wwj\python.exe' .\eval_analysis\hjr_disagreement.py --model-root ..\FREA\frea\feasibility\model_ckpt
```

脚本默认从第 3.3 节目录读取历史评价数据。更换数据位置时，`--records-root` 应指向同时包含两个 `Scenario9_TownXX` 子目录的上级目录。重新执行会创建新的时间戳目录。仅复核现有结果时无需运行该命令，也无需加载模型。

### 8.2 输入文件与完整性

**六个 HJR 权重。** 表中路径均相对于 `D:\work\cug\paper\FREA\frea\feasibility\model_ckpt`，与根目录拼接即得到 `summary.json` 中的绝对路径。

| 地图 | Seed | 相对权重路径 | SHA256 |
|---|---:|---|---|
| Town02 | 0 | `min_dis_threshold_0.1_seed0/Scenario9_Town02/model.HJR.2000000.torch` | `d9877d53dc5ace1a36692d929c976a63276b1dd58073dfd949628ba0ac76de62` |
| Town02 | 1 | `min_dis_threshold_0.1_seed1/Scenario9_Town02/model.HJR.2000000.torch` | `129717012ca037ce33e914215542db44f8fac5319b3dba577aa809f6ca00a5f7` |
| Town02 | 2 | `min_dis_threshold_0.1_seed2/Scenario9_Town02/model.HJR.2000000.torch` | `34fc50fe2d87e76982b4488a2fb61607c8def6769a32d313adad2651d7489557` |
| Town05 | 0 | `min_dis_threshold_0.1_seed0/Scenario9_Town05/model.HJR.2000000.torch` | `cd90f7156bba21d61602edf56482cb1c4029f2ac4d217eb5eb7774265134cc5b` |
| Town05 | 1 | `min_dis_threshold_0.1_seed1/Scenario9_Town05/model.HJR.2000000.torch` | `9702d8fcbd7fe02b0388a298f939ca2bd87604dff984fbf6a368eb310dd31ffa` |
| Town05 | 2 | `min_dis_threshold_0.1_seed2/Scenario9_Town05/model.HJR.2000000.torch` | `b96770bb20f31bb981a07ba84e1376cd7dfc2ff97ac0eaef8a9995da622b000e` |

本次核对时六个文件的摘要均匹配原运行清单，且六个摘要彼此不同。哈希用于识别文件内容，不能替代训练过程记录。

**两份历史评价记录。** 下表相对路径均从第 3.3 节的历史评价根目录起算。

| 地图 | 记录文件 | SHA256 |
|---|---|---|
| Town02 | [`Scenario9_Town02/records.pkl`](../../log/eval/eval_cbv_pretrained_with_expert/expert_fppo_adv_rule-based_seed0/Scenario9_Town02/records.pkl) | `0dde9956ba89ac141df3b4076ac4c3373697310b8c2abcc2f09532e1c6f8c758` |
| Town05 | [`Scenario9_Town05/records.pkl`](../../log/eval/eval_cbv_pretrained_with_expert/expert_fppo_adv_rule-based_seed0/Scenario9_Town05/records.pkl) | `667c0c2536001b9a71790e2b3ac77c6e5d4584d71885591bb73ebe5f48518d0c` |

两份记录均与运行清单的 SHA256 一致。按地图、Episode、CBV ID 和决策步重建的状态键集与相应预测表一致。归档时另核对了当前 `HJR.yaml` 的 SHA256 为 `a5924d49f636426a2e99c56e66a60628ea4ad76c7abacc7f2b8c8b57c6c4d0c8`，路线清单 `Scenario9_Town05_Town02_10x.json` 为 `54138a94cb3029437c81f167b6c8353b117be6e160dc9fc14a8e434d51d6d7e8`。这两个配置文件摘要是整理时补记的。

### 8.3 结果文件与字段

**本批次输出文件。** SHA256 为本次归档时对现有文件计算的内容摘要。

| 文件 | 主要内容 | SHA256 |
|---|---|---|
| [`summary.csv`](../../runs/hjr_disagreement/seed_0/20261215_210822_435661/summary.csv) | 地图、状态数、转移数、三项比率及 I0_count | `2a5b98f18a619a4415b67c44aed1558bada0c00b9aa0ef6a87ba280d798af28a` |
| [`summary.json`](../../runs/hjr_disagreement/seed_0/20261215_210822_435661/summary.json) | 运行状态、命令、基础提交、配置、输入哈希和结果 | `7542946556faefc95a788ddb27dcab605ff843ec7b6cd9399b6664fb9c0d5ef3` |
| [`Town02_predictions.csv`](../../runs/hjr_disagreement/seed_0/20261215_210822_435661/Town02_predictions.csv) | Town02 逐状态 V0、V1、V2 | `d9b5fdf4890c7b3fa1cdd15d474c1c5c02480d8c957cbff3bbea184ba64eea74` |
| [`Town02_transitions.csv`](../../runs/hjr_disagreement/seed_0/20261215_210822_435661/Town02_transitions.csv) | Town02 转移两端预测及 I0、I1、I2 | `384dd36449d69ceb4132c8afb4c570ae676e708682e217c913fe8c9599f8039a` |
| [`Town05_predictions.csv`](../../runs/hjr_disagreement/seed_0/20261215_210822_435661/Town05_predictions.csv) | Town05 逐状态 V0、V1、V2 | `a48f4601f19ca1ed14b3c01df296585bf251d482ac560b351196c052f286a3d1` |
| [`Town05_transitions.csv`](../../runs/hjr_disagreement/seed_0/20261215_210822_435661/Town05_transitions.csv) | Town05 转移两端预测及 I0、I1、I2 | `2fd1480af5983448ef48706f8e650d813d1e72216e9b52f9c65a910485459af3` |

`*_predictions.csv` 的核心字段为 `episode, cbv_id, step, game_time, V0, V1, V2`。`*_transitions.csv` 补充 `next_step, next_V0, next_V1, next_V2, I0, I1, I2`，地图由文件名识别。组合按三个整数列依次拼成字符串，避免丢失前导零。`summary.csv` 中的比率以 0 到 1 的小数保存，表 1 用百分数表示。

### 8.4 源码定位

| 需要核对的内容 | 工程入口或函数 |
|---|---|
| HJR 训练数据读取、检查点标号 | [`dataset.py`](../../frea/feasibility/dataset.py)、[`train_feasibility.py`](../../frea/feasibility/train_feasibility.py) |
| 约束、双头 Q、V 损失与预测路径 | [`HJ_Reachability.py`](../../frea/feasibility/HJ_Reachability.py) 的 `train`、`compute_Qh_loss`、`compute_Vh_loss`、`get_feasibility_Vs`，以及 [`net.py`](../../frea/gym_carla/net.py) 的 `CriticTwin`、`CriticPPO` |
| 优势标准化、分支切换、PPO 更新 | [`fppo_adv.py`](../../frea/scenario/scenario_policy/rl/fppo_adv.py) 的 `get_feasibility_advantage_GAE`、`get_surrogate_advantages`、`train` |
| 观测和几何记录 | [`utils.py`](../../frea/gym_carla/envs/utils.py) 的 `get_records`、`get_ego_obs`、`get_nearby_vehicles`、`get_relative_info`、`get_min_distance_across_bboxes` |
| Episode 与路线关联 | [`scenario_utils.py`](../../frea/scenario/tools/scenario_utils.py) 的 `scenario_parse`、[`env_wrapper.py`](../../frea/gym_carla/env_wrapper.py) 的 `running_results`、[`logger.py`](../../frea/util/logger.py) 的 `setup_logger_kwargs` 和评价记录保存逻辑 |
| 本次分析 | [`hjr_disagreement.py`](../../eval_analysis/hjr_disagreement.py) 的 `extract_states`、`predict`、`analyze`、`main` |

回溯时先用表 4、5 的样本键在 `*_transitions.csv` 定位，再用 `episode` 索引原始记录，以 `step`、`next_step` 取得两端。原始评价记录与策略训练缓冲区的字段不同，不能假定评价文件也为每个受控 CBV 存储了独立的距离字段。

### 8.5 从已存结果只读复核统计表

下段 Python 将历次临时统计命令的等价步骤整理在一起，便于在项目根目录用第 8.1 节的环境复核。它属于文档内的复核说明，未作为新脚本或新的实验批次保存。仅使用可信的本地历史记录，先核对哈希，再反序列化。迁移后若绝对路径变化，按第 8.2 节定位同一份记录。

```python
from collections import Counter, defaultdict
from itertools import combinations
from bisect import bisect_right
from pathlib import Path
import csv, hashlib, json, math
import joblib
import numpy as np

base = Path("runs/hjr_disagreement/seed_0/20261215_210822_435661")
meta = json.loads((base / "summary.json").read_text(encoding="utf-8"))

def distance(frame, cbv):
    ids = list(frame["BVs_id"])
    ds = frame["BVs_ego_dis"]
    if cbv not in frame["CBVs_id"] or cbv not in frame["ego_CBV_obs"]:
        return None
    if len(ids) != len(ds) or ids.count(cbv) != 1:
        return None
    d = ds[ids.index(cbv)]
    return float(d) if d is not None and math.isfinite(d) and d >= 0 else None

for town in ("Town02", "Town05"):
    src = meta["sources"][town]["records"]
    path = Path(src["path"])
    if hashlib.sha256(path.read_bytes()).hexdigest() != src["sha256"]:
        raise ValueError(path)
    records = joblib.load(path)
    with (base / f"{town}_predictions.csv").open(newline="") as f:
        flags = [tuple(float(r[f"V{k}"]) <= 0 for k in range(3))
                 for r in csv.DictReader(f)]
    print(town, "SDR", sum(any(x) != all(x) for x in flags), len(flags))
    for i, j in combinations(range(3), 2):
        print(i, j, sum(x[i] != x[j] for x in flags), len(flags))

    codes, region, missing = Counter(), Counter(), Counter()
    groups = defaultdict(list)
    with (base / f"{town}_transitions.csv").open(newline="") as f:
        for r in csv.DictReader(f):
            code = "".join(r[f"I{k}"] for k in range(3))
            codes[code] += 1
            if code[0] != "1":
                continue
            vmax = max(float(r["V0"]), float(r["next_V0"]))
            band = "Far" if vmax < -0.5 else "Band"
            group = "111" if code == "111" else "110+101+100"
            support = {"111":"111", "110":"110+101", "101":"110+101", "100":"100"}[code]
            region[band, group] += 1
            level = bisect_right([-2, -1, -0.5, -0.25], vmax)
            ep, cbv, t, u = (int(r[k]) for k in ("episode", "cbv_id", "step", "next_step"))
            a, b = records[ep][t], records[ep][u]
            if (u != t + 1 or a["ego_id"] != b["ego_id"]
                    or abs(a["current_game_time"] - float(r["game_time"])) > 1e-6
                    or abs(b["current_game_time"] - a["current_game_time"] - 0.1) > 1e-6):
                raise ValueError((town, ep, cbv, t, u))
            d0, d1 = distance(a, cbv), distance(b, cbv)
            d = None if d0 is None or d1 is None else min(d0, d1)
            if d is None:
                missing[support, d0 is None, d1 is None] += 1
            groups["support", support].append(d)
            groups[level, group].append(d)

    n = sum(codes.values())
    n0 = sum(v for k, v in codes.items() if k[0] == "1")
    print("ASDR", n - codes["000"] - codes["111"], n)
    print("R_adv", n0 - codes["111"], n0)
    print("combinations", sorted(codes.items()), "missing", missing)
    for key, rows in groups.items():
        valid = [d for d in rows if d is not None]
        stats = (np.mean(valid), *np.percentile(valid, [50, 25, 75])) if valid else ()
        print(key, len(valid), len(rows) - len(valid), stats)
    for band in ("Far", "Band"):
        a, b = region[band, "111"], region[band, "110+101+100"]
        print(band, a, b, a + b, b / (a + b))
```

SDR、两两状态分歧、ASDR 和 R_adv 的每行输出均在标识后列出分子与分母。`groups` 的整数键 0–4 与表 8、9 自上而下的五档对应，距离输出依次为有效数、缺失数和由均值、中位数、P25、P75 组成的元组。`missing` 中的两个布尔值依次指当前端、下一端是否缺失。区域计数在查询间距之前完成，避免将完整样本分母误用于表 10。

### 8.6 方法文献与引用范围

Chen K, Lei Y, Cheng H, Wu H, Sun W, Zheng S. [FREA: Feasibility-Guided Generation of Safety-Critical Scenarios with Reasonable Adversariality](https://proceedings.mlr.press/v270/chen25b.html). *Proceedings of The 8th Conference on Robot Learning*, Proceedings of Machine Learning Research, 2025, 270, 566–586. 出版方条目标识为 `pmlr-v270-chen25b`。

方法核对采用同一论文的[作者公开全文 arXiv:2406.02983v3](https://arxiv.org/html/2406.02983v3)，主要对应第 3.1 节定义 1–2 和式（1）–（4）、第 3.2 节式（5）–（9）及第 4.2 节式（10）。仓库 README 中的 CoRL 2024 指会议年份，上述 2025 采用 PMLR 论文集的出版年份。论文用于界定原方法，第 5 节数值均来自本项目历史样本上的离线分析，第 7 节方案为本研究的待验证设计。
