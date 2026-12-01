# 第 1 步 · 策略输入输出契约

## 实现了什么

在 `workshop_hlp/` 建立了宇树 G1 平地速度指令跟踪任务（`HLP-Velocity-Flat-G1-v0`）的静态策略 I/O 契约，作为后续动作换算、资产关节解析、观测拼接、实验清单与 checkpoint 恢复校验的唯一权威定义。

代码入口：

- [src/humanoid_learning/contracts.py](../src/humanoid_learning/contracts.py)：定义任务 ID `TASK_ID`、23 维受控关节顺序 `CONTROLLED_JOINT_NAMES`、14 维锁定手部关节 `LOCKED_HAND_JOINT_NAMES`，以及 `ActionSpec`、`ObservationField`、`ObservationSpec`、`PolicyIOContract` 与默认实例 `G1_FLAT_POLICY_IO_CONTRACT`（工厂函数 `build_g1_flat_policy_io_contract()`）。
- [tests/test_contracts.py](../tests/test_contracts.py)：使用独立于生产代码的预期表，验证 23/14 维关节顺序与互斥性、78/81 维观测切片语义、Critic 的 Actor 前缀约束、JSON 序列化往返、SHA-256 指纹稳定性与敏感性，以及非法契约的构造期拦截。

本步锁定的核心静态规格如下：

- **任务 ID**：`HLP-Velocity-Flat-G1-v0`
- **动作张量**：`float32 [N, 23]`，默认裁剪范围 `None`（不做显式动作硬裁剪，支持按实验传入 `(low, high)` 区间做对比），缩放常数 `0.5 rad`，列下标 `0..22` 按 `CONTROLLED_JOINT_NAMES` 顺序排列（左腿 6、右腿 6、`torso_joint` 1、左臂 5、右臂 5）。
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
bb3c5a901a16ad3a7cbfb945d040bac47207bee6f8433cc5170d4f281a54a1a3
```

## 类与方法详解

本节逐项说明 [src/humanoid_learning/contracts.py](../src/humanoid_learning/contracts.py) 中每个辅助函数、类、属性与方法的职责，并对校验、切片推导、反序列化和指纹计算等复杂逻辑提供文字结构图。

### 整体对象结构图

```text
build_g1_flat_policy_io_contract(action_clip_range=...)
        │
        ▼
┌──────────────────────────────────────────────────────────┐
│                     PolicyIOContract                     │
│  - task_id: str                                          │
│  - controlled_joint_names: tuple[str, ...]   (23 维)     │
│  - locked_hand_joint_names: tuple[str, ...]  (14 维)     │
│  - action ──────────────► ActionSpec                     │
│  - actor_observation ───► ObservationSpec (78 维)        │
│                              └── fields ──► ObservationField × 6
│  - critic_observation ──► ObservationSpec (81 维)        │
│                              └── fields ──► ObservationField × 7
└──────────────────────────────────────────────────────────┘
```

**图解说明**：`PolicyIOContract` 是顶层聚合契约，持有任务标识、受控/锁定关节顺序以及 3 个子规格对象；所有类均为不可变 dataclass（`frozen=True, slots=True`），确保契约在创建完成并通过校验后无法在运行期被意外篡改。

---

### 1. 内部校验辅助函数

这 5 个私有函数被各类的 `__post_init__` 和 `from_dict` 复用，用来在构造期尽早拦截非法配置（Fail-Fast）：

- `_validate_non_empty_str(value, field_name)`：检查 `value` 是字符串且去除空白后非空，否则抛 `ValueError`。
- `_validate_positive_int(value, field_name)`：检查 `value` 是严格大于 0 的整数，并显式排除 `bool`（因为 Python 中 `isinstance(True, int)` 为真）。
- `_validate_non_negative_int(value, field_name)`：检查 `value` 是大于等于 0 的非布尔整数，用于反序列化时校验切片端点（拒绝 `False` 或 `0.0`）。
- `_normalize_finite_float(value, field_name)`：检查 `value` 是非布尔有限数值（排除 `bool`、`NaN`、`±inf` 和溢出 `float64` 的超大整数），拒绝 `int` 转 `float64` 丢失精度的值（如 `2**53 + 1`），并将 `-0.0` 统一规范化为 `+0.0`，确保等价契约的 JSON 与 SHA-256 指纹完全一致。
- `_validate_unique_names(names, field_name, *, allow_empty=False)`：检查 `names` 为字符串元组、默认非空（`allow_empty=True` 时允许为空）、每个元素均为非空字符串，且不存在重复名称。

---

### 2. `ActionSpec`：动作规格类

**用途**：描述策略输出动作张量的静态元数据，包含 `dim`（动作维度）、`dtype`（数据类型）、`clip_range`（可选裁剪区间）、`scale`（缩放系数）、`scale_unit`（缩放单位）和 `semantics`（语义标识）。

- `__post_init__()`：构造期校验动作元数据合法性，并把 `clip_range` 与 `scale` 统一规范化为无 `-0.0`、无精度损失的 `float`。
- `to_dict()`：转为纯 JSON 原生字典；直接输出规范化后的 `scale`，`clip_range` 为 `None` 时输出 `None`，否则输出双元素列表 `[low, high]`。
- `from_dict(data)`：从字典还原 `ActionSpec` 实例，与 `__post_init__()` 共用 `_normalize_finite_float` 校验与规范化逻辑。

#### 复杂方法结构图：`ActionSpec.__post_init__()`

```text
输入 ActionSpec 字段
  │
  ├──► 校验 dim 为正整数，dtype 为非空字符串
  │
  ├──► 判断 clip_range 是否为 None
  │       ├── 是 ──► 跳过区间边界检查（不启用显式硬裁剪）
  │       └── 否 ──► 检查为长度为 2 的 tuple
  │                     └──► 用 _normalize_finite_float 规范化 low、high（统一 -0.0，拒绝精度丢失/溢出）
  │                            └──► 检查规范化后 low < high，并写回规范化元组
  │
  └──► 用 _normalize_finite_float 规范化 scale 且校验 > 0，校验 scale_unit 与 semantics 非空
          │
          ▼
      校验通过（任一步失败则抛出 ValueError）
```

**图解说明**：
- 当 `clip_range` 不为 `None` 时，在构造期就完成 `float64` 规范化（把 `-0.0` 归零为 `0.0`，拒绝 `2**53 + 1` 等无法无损表示的整数），再验证 $\text{low} < \text{high}$，保证对象等价性、JSON 编码与 SHA-256 指纹三者严格一致。
- 缩放系数要求满足 $\text{scale} > 0$，保证动作符号与关节偏移方向一致且不退化为零缩放。

#### 复杂方法结构图：`ActionSpec.from_dict(data)`

```text
输入字典 data
  │
  ├──► 读取 clip_raw = data["clip_range"]
  │       ├── clip_raw is None ──► clip_range = None
  │       └── 否则 ──► 检查 clip_raw 为长度 2 的 list/tuple
  │                      └──► 调用 _normalize_finite_float 规范化两端为 (low, high)
  │
  ├──► 调用 _normalize_finite_float 规范化 data["scale"]
  │
  └──► 调用 cls(...) 构造对象 ──► 自动触发 ActionSpec.__post_init__() 全量校验
          │
          ▼
      返回不可变的 ActionSpec 实例
```

**图解说明**：JSON 中没有 `tuple` 类型，列表 `[low, high]` 在反序列化后需显式转回 `(float, float)`；构造与反序列化共用 `_normalize_finite_float`，保证 `(-1, 1)`、`(-1.0, 1.0)` 以及 `(-0.0, 1.0)`、`(0.0, 1.0)` 在契约等价性和指纹上完全一致。

---

### 3. `ObservationField`：单个观测字段类

**用途**：描述观测向量中一个连续字段块的元信息，包括 `name`（字段名）、`dim`（维度）、`unit`（物理单位）、`frame`（坐标系）、`description`（自然语言说明）和 `uses_controlled_joint_order`（是否按 23 维受控关节顺序排列）。

- `__post_init__()`：依次校验 `name`、`unit`、`frame`、`description` 为非空字符串，`dim` 为正整数，`uses_controlled_joint_order` 为严格布尔值。
- `to_dict(*, start=None, stop=None)`：序列化字段字典；当上游 `ObservationSpec` 传入起止索引 `start` 和 `stop` 时，附加 `"slice": [start, stop]`，便于在清单文件中直观查看切片位置。
- `from_dict(data)`：从字典构造 `ObservationField`（`uses_controlled_joint_order` 缺省时回退为 `False`），并自动触发 `__post_init__()` 校验。

---

### 4. `ObservationSpec`：有序观测向量规格类

**用途**：由有序的 `fields: tuple[ObservationField, ...]` 和 `dtype` 组成，定义完整观测向量（如 78 维 Actor 或 81 维 Critic）的拼接顺序与切片映射。

- `__post_init__()`：校验 `dtype` 非空、`fields` 为非空元组、每项均为 `ObservationField` 且字段名互不重复。
- `dim`（只读属性）：返回观测总维度（所有字段 `dim` 之和）。
- `field_names`（只读属性）：按拼接顺序返回全部字段名元组。
- `slices`（只读属性）：按字段顺序累加偏移量，返回 `{字段名: slice(start, stop)}` 映射。
- `field_by_name(name)`：按字段名查找并返回对应 `ObservationField`，未找到时抛 `KeyError`。
- `to_dict()`：一边累加切片偏移、一边序列化每个字段，输出包含总维度 `dim`、`dtype` 和带 `slice` 标注的 `fields` 列表的字典。
- `from_dict(data)`：从字典反序列化 `ObservationSpec`，并强校验文件中的 `dim` 和每个字段的 `slice` 是否与重新推导的结果一致。

#### 复杂方法结构图：`ObservationSpec.slices`

```text
初始化 offset = 0, result = {}
  │
  └──► 按顺序遍历 fields 中的每个字段 field
          │
          ├──► 计算当前段结束位置 end = offset + field.dim
          ├──► 记录 result[field.name] = slice(offset, end)
          └──► 推进偏移 offset = end
  │
  ▼
返回连续无重叠的切片字典 result
```

**图解说明**：设第 $k$ 个字段（从 0 开始计数）的维度为 $d_k$，则其切片区间 $[s_k, e_k)$ 满足：

$$s_k = \sum_{j=0}^{k-1} d_j, \qquad e_k = s_k + d_k, \qquad \text{dim} = \sum_{k=0}^{M-1} d_k$$

切片完全由有序 `fields` 自动推导，避免手写起止下标与维度脱节。

#### 复杂方法结构图：`ObservationSpec.from_dict(data)`

```text
输入字典 data
  │
  ├──► 检查 data["fields"] 为 list/tuple，并逐项调用 ObservationField.from_dict()
  │
  ├──► 构造 spec = cls(fields=..., dtype=data["dtype"])  (触发 __post_init__)
  │
  ├──► 若 data 含 "dim" 字段 ──► 先校验为非布尔正整数，再核对 data["dim"] == spec.dim（拒绝 78.0 / True）
  │
  └──► 计算 expected_slices = spec.slices，逐项比对 raw_fields
          └──► 若某项含 "slice" ──► 先校验为长度 2 的序列且两端为非布尔非负整数，
                                     再核对 [start, stop] == [sl.start, sl.stop]（拒绝 [False, 3] / [0.0, 3]）
  │
  ▼
返回校验通过的 ObservationSpec 实例
```

**图解说明**：`to_dict()` 导出的 `dim` 与 `slice` 属于冗余可读信息；`from_dict()` 不盲信它们，而是用 `fields` 重算真实布局后再反查，防止手工改动或损坏的 `manifest.json` 静默通过加载。

---

### 5. `PolicyIOContract`：策略 I/O 顶层契约类

**用途**：整合任务 ID、受控关节顺序、锁定手部关节列表、动作规格与 Actor/Critic 观测规格，提供跨组件一致性校验、JSON 序列化以及稳定 SHA-256 指纹。

- `__post_init__()`：执行全契约跨字段一致性校验（见下方结构图）。
- `action_dim`（只读属性）：快捷返回 `self.action.dim`（23）。
- `actor_obs_dim`（只读属性）：快捷返回 `self.actor_observation.dim`（78）。
- `critic_obs_dim`（只读属性）：快捷返回 `self.critic_observation.dim`（81）。
- `critic_extra_fields`（只读属性）：切片返回 Critic 相对 Actor 多出的特权观测字段元组（当前为 `(base_lin_vel,)`）。
- `joint_index(joint_name)`：查询某个受控关节在 23 维向量中的列下标（不存在时抛 `ValueError`）。
- `to_dict()`：递归展开为纯 JSON 原生字典。
- `from_dict(data)`：将字典中的关节序列转为元组，并分别调用 `ActionSpec.from_dict`、`ObservationSpec.from_dict` 还原后构造 `PolicyIOContract`（自动触发全量跨字段校验）。
- `to_json()`：将 `to_dict()` 输出编码为规范 JSON 字符串（键排序、无多余空格、纯 ASCII）。
- `from_json(payload)`：解析 JSON 字符串，校验顶层为映射对象后委托给 `from_dict()`。
- `digest()`：对规范 JSON 字符串计算 64 位小写十六进制 SHA-256 指纹。

#### 复杂方法结构图：`PolicyIOContract.__post_init__()`

```text
输入 PolicyIOContract 全部字段
  │
  ├──► [1. 基础标识与关节集合校验]
  │       ├── task_id 非空字符串
  │       ├── controlled_joint_names 非空且无重复
  │       ├── locked_hand_joint_names 允许为空但无重复
  │       └── 受控关节集合与锁定手部关节集合必须严格互斥（交集为空）
  │
  ├──► [2. 子规格类型检查]
  │       └── action / actor_observation / critic_observation 类型正确
  │
  ├──► [3. 关节维度一致性检查]
  │       ├── action.dim 必须等于受控关节总数 N_j
  │       └── Actor 与 Critic 中凡 uses_controlled_joint_order=True 的字段
  │           其 dim 均必须等于 N_j
  │
  └──► [4. 非对称 Actor-Critic 前缀一致性检查]
          ├── critic_observation.dtype 必须等于 actor_observation.dtype
          └── critic_observation.fields 前 K 项必须与 actor_observation.fields 完全一致
  │
  ▼
校验通过（任一步不满足即抛出 ValueError）
```

**图解说明**：
- 记受控关节集合为 $J_{\text{ctrl}}$（大小 $N_j = |J_{\text{ctrl}}| = 23$），锁定手部关节集合为 $J_{\text{lock}}$（大小 14），契约强制满足：
  $$J_{\text{ctrl}} \cap J_{\text{lock}} = \varnothing, \qquad \text{action.dim} = N_j$$
- 记 Actor 观测字段序列长度为 $K = |\text{actor.fields}|$，Critic 观测必须满足前缀约束 $\text{critic.fields}[0:K] = \text{actor.fields}$，保证 Critic 完整包含 Actor 观测且只在末尾追加特权信息。

#### 复杂方法结构图：`PolicyIOContract.digest()`

```text
PolicyIOContract 实例
  │
  ▼  to_dict()
纯 JSON 原生字典（含推导切片与标准化 float）
  │
  ▼  to_json()
规范 JSON 字符串（sort_keys=True, separators=(",", ":"), ensure_ascii=True）
  │
  ▼  .encode("utf-8")
确定性 UTF-8 字节流
  │
  ▼  hashlib.sha256(...).hexdigest()
64 位小写十六进制 SHA-256 指纹
```

**图解说明**：设规范化 JSON 编码算子为 $\mathcal{C}(\cdot)$，指纹定义为：

$$\text{digest}(P) = \text{SHA256}\!\left(\text{UTF8}(\mathcal{C}(P.\text{to\_dict}()))\right)$$

其中字典键排序消除了不同运行间键顺序差异，而 JSON 数组严格保留顺序，因此任何关节顺序、字段顺序、维度、单位、坐标系、`clip_range` 或 `scale` 的变化都会导致指纹改变。

---

### 6. 工厂函数与模块级默认实例

- `build_g1_flat_policy_io_contract(*, action_clip_range=ACTION_CLIP_RANGE)`：按当前任务的受控/锁定关节列表、动作规格与 Actor/Critic 观测规格构造 `PolicyIOContract`；支持通过 `action_clip_range` 关键字参数快速生成不同裁剪范围的实验契约，供后续消融实验使用。
- 模块级默认常量实例：
  - `ACTOR_OBSERVATION_FIELDS` / `CRITIC_EXTRA_OBSERVATION_FIELDS` / `CRITIC_OBSERVATION_FIELDS`：Actor 6 项字段、Critic 追加的 `base_lin_vel` 字段以及拼接后的 Critic 7 项字段定义。
  - `G1_FLAT_ACTION_SPEC`、`G1_FLAT_ACTOR_OBSERVATION_SPEC`、`G1_FLAT_CRITIC_OBSERVATION_SPEC`：默认动作与观测规格实例。
  - `G1_FLAT_POLICY_IO_CONTRACT`：调用 `build_g1_flat_policy_io_contract()` 生成的默认权威契约单例。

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

### 动作参数说明：`ACTION_CLIP_RANGE` 与 `ACTION_SCALE`

在下游动作换算（第 2 步 `action_math`）与 PD 位置控制链路中，策略输出的原始动作向量 `a` 按以下方式转为关节目标位置与力矩：

```text
1) 可选裁剪：a_used   = clip(a, low, high)        # 当 ACTION_CLIP_RANGE=(low, high) 时；为 None 时直接 a_used = a
2) 缩放偏移：q_raw    = q_default + ACTION_SCALE * a_used
3) 软限位：  q_target = clip(q_raw, q_soft_min, q_soft_max)
4) PD 控制： tau      = Kp * (q_target - q) - Kd * dq
```

其中 `a_used` 也会作为下一策略步观测中的 `last_action`。

#### 1. `ACTION_CLIP_RANGE`（当前默认 `None`）

- **作用**：对 Actor 网络输出的原始动作做显式硬裁剪的区间。
- **为什么默认设为 `None`（而不是 `(-1.0, 1.0)`）**：
  - **避免过早卡死关节行程与 PD 发力空间**：若硬裁剪为 `(-1.0, 1.0)` 且 `ACTION_SCALE = 0.5 rad`，则每个关节目标角被限制在 `q_default ± 0.5 rad`（约 ±28.6°）内。平地低速行走虽可勉强覆盖，但在大步幅、膝/髋深屈或抗扰恢复时容易触顶；同时位置 PD 往往需要给出超前目标位置来瞬间输出较大扭矩，过窄的动作裁剪会间接限制峰值力矩。
  - **减少无界高斯策略的截断偏差**：RSL-RL / Isaac Lab 常见的 PPO Actor 输出无界高斯分布 $\mathcal{N}(\mu, \sigma^2)$（最后一层不经过 `tanh`），训练初期噪声标准差常接近 `1.0`。如果裁剪为 `[-1, 1]`，即使均值 $\mu = 0$ 也会有约 31.7% 的采样动作落在区间外被削平——环境实际执行截断后的动作，而 PPO 用未截断采样计算 `log_prob`，容易造成边界饱和与梯度失真。
  - **对齐常见工程实践**：许多人形/四足 RL 项目默认不启用硬动作裁剪（设为 `None`），或设为很大范围（如 `±10` / `±100`，仅用于防数值爆炸），真正的可达范围与安全约束交由软关节限位 `soft_joint_pos_limits` 以及力矩、限位、动作变化率惩罚共同控制。
- **后续实验计划**：通过 `build_g1_flat_policy_io_contract(action_clip_range=...)` 保留该参数的可配置性，后续将对 `None`、`(-1.0, 1.0)`、`(-10.0, 10.0)`、`(-100.0, 100.0)` 等取值做对照实验，剖析其对训练收敛速度、动作边界饱和率、`action_std` 演化及步态质量的影响。由于 `clip_range` 参与计算契约 `digest()`，不同实验组的 checkpoint 会自动隔离。

#### 2. `ACTION_SCALE`（当前默认 `0.5 rad`）

- **作用**：将无量纲策略输出 `a_used` 映射为相对默认关节角 `q_default` 的目标位置偏移（单位 `rad`），直接决定网络输出的控制灵敏度与增益。
- **写死标量 vs 基于电机参数逐关节计算**：
  - **写死标量（当前基线采用）**：类似 H1 早期基线做法，所有 23 个受控关节统一使用固定标量 `0.5 rad`。优点是结构简单、自由度少，适合 Phase 1 先把观测、仿真、PPO 与评估整条链路跑通。
  - **基于电机数据逐关节计算（如 `unitree_rl_mjlab` 的 G1 做法）**：G1 不同部位选用的电机规格差异较大（如髋/膝与踝/手臂电机的转子惯量、减速比与峰值力矩不同）。通常先由电机反射惯量、目标自然频率 $\omega_n$ 和阻尼比 $\zeta$ 推导各关节 PD 参数 $K_p, K_d$，再按
    $$\text{action\_scale}_i = \alpha \cdot \frac{\tau_{\max, i}}{K_{p, i}}$$
    （常见 $\alpha = 0.25$）逐关节计算缩放系数，使 `action = 1.0` 在各关节上都大致对应同一比例的峰值力矩（例如 25%），从而把大小电机的控制灵敏度拉齐。
- **后续实验计划**：当前项目先按写死标量 `0.5 rad` 与固定 PD 参数推进基线；后续将针对“基于电机参数计算 PD 参数与逐关节 `action_scale`”开展专门对比实验（届时可将 `action_math` 与 `ActionSpec.scale` 扩展支持 23 维按关节顺序排列的向量），对比两种方案对训练稳定性、力矩分布和实机迁移性的影响。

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

1. **第 2 步（动作换算 `action_math`）**：使用 `ACTION_DTYPE`、`ACTION_CLIP_RANGE`（默认 `None`，若显式指定 `(low, high)` 则先裁剪）和 `ACTION_SCALE`（`0.5 rad`），对真实 `[N, 23]` 张量执行 `float32` 转换、可选裁剪、`q_target = q_default + scale * action` 和软关节限位。
2. **G1 资产与关节解析**：在加载 G1 模型时，以 `CONTROLLED_JOINT_NAMES` 和 `LOCKED_HAND_JOINT_NAMES` 作为唯一名称来源（配合 `preserve_order=True`）解析关节索引，解析结果与契约不一致时立即中止环境创建。
3. **观测拼接模块**：按 `G1_FLAT_POLICY_IO_CONTRACT.actor_observation.slices` 和 `critic_observation.slices` 依次拼接 78 维 Actor 张量和 81 维 Critic 张量。
4. **实验清单与 Checkpoint 恢复**：训练启动时将 `G1_FLAT_POLICY_IO_CONTRACT.to_dict()` 或 `G1_FLAT_POLICY_IO_CONTRACT.digest()` 写入 `manifest.json`；续训和评估前先比对指纹，契约有变即拒绝加载旧权重或优化器状态。
