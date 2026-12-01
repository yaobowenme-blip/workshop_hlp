# 第 1 步 · 策略输入输出契约

## 实现了什么

在 `workshop_hlp/` 建立了宇树 G1 平地速度指令跟踪任务（`HLP-Velocity-Flat-G1-v0`）的静态策略 I/O 契约，作为后续动作换算、资产关节解析、观测拼接、实验清单与 checkpoint 恢复校验的唯一权威定义。

代码入口：

- [src/humanoid_learning/contracts.py](../src/humanoid_learning/contracts.py)：定义任务 ID `TASK_ID`、23 维受控关节顺序 `CONTROLLED_JOINT_NAMES`、14 维锁定手部关节 `LOCKED_HAND_JOINT_NAMES`，以及 `ActionSpec`、`ObservationField`、`ObservationSpec`、`PolicyIOContract` 与默认实例 `G1_FLAT_POLICY_IO_CONTRACT`（工厂函数 `build_g1_flat_policy_io_contract()`）。
- [tests/test_contracts.py](../tests/test_contracts.py)：使用独立于生产代码的预期表，验证 23/14 维关节顺序与互斥性、78/81 维观测切片语义、Critic 的 Actor 前缀约束、JSON 序列化往返、SHA-256 指纹稳定性与敏感性，以及非法契约的构造期拦截。

本步锁定的核心静态规格如下：

- **任务 ID**：`HLP-Velocity-Flat-G1-v0`
- **动作张量**：`float32 [N, 23]`，裁剪范围 `[-1.0, 1.0]`，缩放常数 `0.5 rad`，列下标 `0..22` 按 `CONTROLLED_JOINT_NAMES` 顺序排列（左腿 6、右腿 6、`torso_joint` 1、左臂 5、右臂 5）。
- **锁定手部关节**：14 个关节，按 `{side}_{stem}_joint` 生成（先 `left` 后 `right`，每侧顺序 `five, three, six, four, zero, one, two`），仅用于仿真资产锁定，不进入动作或观测。
- **Actor 观测张量**：`float32 [N, 78]`

| 切片 | 字段名 | 维度 | 坐标系 | 单位 | 按 23 维关节顺序 |
|---|---|---:|---|---|---|
| `[0:3]` | `base_ang_vel` | 3 | `base`（机体坐标系） | `rad/s` | 否 |
| `[3:6]` | `projected_gravity` | 3 | `base`（机体坐标系） | `dimensionless` | 否 |
| `[6:9]` | `velocity_commands` | 3 | `yaw_aligned_base` | `m/s, m/s, rad/s` | 否 |
| `[9:32]` | `joint_pos_rel` | 23 | `joint` | `rad` | 是 |
| `[32:55]` | `joint_vel_rel` | 23 | `joint` | `rad/s` | 是 |
| `[55:78]` | `last_action` | 23 | `joint` | `dimensionless` | 是 |

- **Critic 观测张量**：`float32 [N, 81]`。前 78 维与 Actor 字段、顺序、单位和切片完全一致，`[78:81]` 追加 `base_lin_vel`（3 维，机体坐标系线速度，单位 `m/s`）。

## 怎么实现的

模块仅使用 Python 标准库（`dataclasses`、`hashlib`、`json`、`math`），不引入 PyTorch 或 Isaac Lab 依赖，便于在无 GPU 环境快速验证。

1. **不可变结构与构造期校验（Fail-Fast）**
   `ActionSpec`、`ObservationField`、`ObservationSpec`、`PolicyIOContract` 全部使用 `@dataclass(frozen=True, slots=True)` 声明。构造 `PolicyIOContract` 时在 `__post_init__` 中强制检查：
   - 受控关节与锁定手部关节均无重复、无空串，且两集合严格互斥（disjoint）。
   - `action.dim == len(controlled_joint_names)`。
   - 所有标记 `uses_controlled_joint_order=True` 的观测字段维度必须等于受控关节数（23）。
   - `critic_observation` 的 `dtype` 与 `actor_observation` 相同，且前 `len(actor_observation.fields)` 个字段与 Actor 完全一致。
2. **连续切片自动推导**
   `ObservationSpec.slices` 根据有序 `fields` 逐项累加偏移量生成 `dict[str, slice]`，避免人工维护起止下标与字段维度脱节。反序列化 `from_dict()` 时也会核对序列中携带的 `dim` 和 `slice`，防止损坏的清单文件静默通过。
3. **规范序列化与 SHA-256 指纹**
   `PolicyIOContract.to_dict()` 将所有字段（包括推导后的 `slice` 和数值标准化后的浮点数）展开为纯 JSON 原生类型；`to_json()` 使用 `json.dumps(..., sort_keys=True, separators=(",", ":"), ensure_ascii=True)` 生成规范字符串。字典键排序保证了跨运行和跨平台的字节一致性，而 JSON 数组严格保留顺序，因此任何关节顺序、字段顺序、维度、单位、坐标系或动作缩放常数的改动都会改变 `digest()` 返回的 64 位小写十六进制 SHA-256 指纹。

当前默认契约 `G1_FLAT_POLICY_IO_CONTRACT.digest()` 的实测值为：

```text
131044a6cef740ed0a728b27e7dce71eea1cc66102678fa8eda0ef2b20531e7d
```

## 怎么测试的

在 `workshop_hlp/` 目录下实测执行了以下命令：

```bash
uv sync --locked --group dev
uv run --locked pytest -q
uv run --locked ruff check src tests
uv run --locked ruff format --check src tests
```

实测结果：

- `uv sync --locked --group dev`：成功，环境与 `uv.lock` 一致。
- `uv run --locked pytest -q`：返回 `8 passed`（包含第 0 步的 1 个包导入测试和本步的 7 个契约测试）。
- `uv run --locked ruff check src tests`：返回 `All checks passed!`。
- `uv run --locked ruff format --check src tests`：返回 `4 files already formatted`。
- 模块来源检查：`uv run --locked python -c 'import humanoid_learning.contracts as c; print(c.__file__)'` 输出 `/home/wenzi/文档/ChatGPT/机器人平台/workshop_hlp/src/humanoid_learning/contracts.py`。

未在本步验证的项目：真实 PyTorch 张量的动作裁剪/缩放/软限位计算、G1 USD 资产关节解析与锁定、实际 78/81 维观测张量拼接、Isaac Lab 仿真步进和 PPO 训练更新将在后续对应模块逐项验证。

## 需要掌握什么

1. **形状正确不等于语义正确**：神经网络只检查 `[N, 78]`、`[N, 81]` 和 `[N, 23]` 能否做矩阵乘法，不会检查第 3 列是不是左膝，也不会检查 `[0:3]` 是角速度还是重力投影。契约把这些隐含约定显式化、可序列化、可测试。
2. **非对称 Actor-Critic 结构**：Actor 只拿实机部署时也能可靠获取的 78 维观测；Critic 在前 78 维完全复用 Actor 布局的基础上，只在末尾 `[78:81]` 追加仿真器里可直接读取的真值 `base_lin_vel`（机体线速度），用于降低价值估计方差，同时不破坏 Actor 的部署输入。
3. **契约指纹的工程意义**：当某次改动悄悄调整了观测顺序、单位或动作缩放，如果继续从旧 checkpoint 恢复训练，网络权重和优化器动量会面对语义完全改变的输入/输出。将 `digest()` 固化进实验清单 `manifest.json` 后，恢复门禁可以在加载权重前直接拦截不兼容的契约变更。

## 容易出错的地方

### 具体算例：23 维关节顺序错位

假设某并行环境中策略输出一个 `float32 [1, 23]` 的归一化动作向量 `a`，其余分量全为 `0.0`，仅在索引 `3` 处给出 `+0.6`：

```text
按契约预期：
  a[3] = +0.6  -> index 3 是 left_knee_joint
               -> 目标偏移 = 0.5 * (+0.6) = +0.30 rad（左膝弯曲）
  a[9] =  0.0  -> index 9 是 right_knee_joint
               -> 目标偏移 = 0.5 * ( 0.0) =  0.00 rad（右膝保持默认位）
```

如果下游资产接入没有按 `CONTROLLED_JOINT_NAMES` 显式做名称映射，而是直接沿用了 USD 内部的关节枚举顺序（例如把左/右腿顺序颠倒，导致索引 `3` 实际落到 `right_knee_joint`，或者按字母顺序排列，导致索引 `0` 变成 `left_ankle_pitch_joint`）：

1. **不会报任何形状错误**：张量依然是 `float32 [1, 23]`，前向传播和仿真步进都会“安静地”继续跑。
2. **控制指令张冠李戴**：本该让左膝弯曲 `+0.30 rad` 的指令被送进了右膝（或踝关节）。
3. **观测与动作双边错配**：如果动作侧与观测侧（`joint_pos_rel` `[9:32]`、`joint_vel_rel` `[32:55]`、`last_action` `[55:78]`）各自采用不同顺序，策略在下一步读到“左膝没动、右膝偏了”，于是继续加大左膝输出，形成正反馈震荡，最终导致训练崩溃或学出无法迁移的畸形策略。

### 其他常见错误

- **同宽字段互换**：`base_ang_vel`、`projected_gravity`、`velocity_commands` 都是 3 维；`joint_pos_rel`、`joint_vel_rel`、`last_action` 都是 23 维。只检查总维度 78/81 发现不了这类互换，必须对照独立的有序字段表和切片范围检查。
- **手部关节混入受控集合**：14 个手部关节只用于资产锁定，如果误放进 23 维受控列表，会导致动作和观测维度漂移，甚至让策略去驱动手指而非躯干/肢体。
- **测试直接引用生产常量当预期值**：如果测试写 `assert len(CONTROLLED_JOINT_NAMES) == len(CONTROLLED_JOINT_NAMES)` 或从生产代码推导预期切片，会失去拦截回归的能力；测试预期必须独立写死。

## 下一步怎么使用它

把本模块放回完整数据流 `速度指令 + 机器人状态 -> 观测 -> 策略 -> 动作 -> 仿真 -> Rollout -> PPO -> Checkpoint/评估` 中，后续模块按以下方式直接消费本契约：

1. **第 2 步（动作换算 `action_math`）**：使用 `ACTION_DTYPE`、`ACTION_CLIP_RANGE`（`[-1, 1]`）和 `ACTION_SCALE`（`0.5 rad`），对真实 `[N, 23]` 张量执行 `float32` 转换、裁剪、`q_target = q_default + scale * action` 和软关节限位。
2. **G1 资产与关节解析**：在加载 G1 模型时，以 `CONTROLLED_JOINT_NAMES` 和 `LOCKED_HAND_JOINT_NAMES` 作为唯一名称来源（配合 `preserve_order=True`）解析关节索引，解析结果与契约不一致时立即中止环境创建。
3. **观测拼接模块**：按 `G1_FLAT_POLICY_IO_CONTRACT.actor_observation.slices` 和 `critic_observation.slices` 依次拼接 78 维 Actor 张量和 81 维 Critic 张量。
4. **实验清单与 Checkpoint 恢复**：训练启动时将 `G1_FLAT_POLICY_IO_CONTRACT.to_dict()` 或 `G1_FLAT_POLICY_IO_CONTRACT.digest()` 写入 `manifest.json`；续训和评估前先比对指纹，契约有变即拒绝加载旧权重或优化器状态。
