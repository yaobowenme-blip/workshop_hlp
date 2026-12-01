# 第 0 步 · 最小 Python 工程

## 实现了什么

在 `workshop_hlp/` 建立了可安装、可测试的 Python 工程。此后 G1 的关节、动作和观测契约都可以放进同一个 `humanoid_learning` 包，供后续模块导入。

- [pyproject.toml](../pyproject.toml) 声明包信息、Python 版本、构建方式和开发工具。
- [src/humanoid_learning/__init__.py](../src/humanoid_learning/__init__.py) 提供最小的可导入包和版本号 `0.1.0`。
- [tests/test_import.py](../tests/test_import.py) 导入包并检查版本。
- [uv.lock](../uv.lock) 记录 uv 解出的依赖版本，供后续安装复用。

## 怎么实现的

uv 读取 `pyproject.toml`，用 Python 3.12 创建本工程的 `.venv`，再通过 `uv_build` 安装本地包。开发组里的 pytest 用来跑测试，Ruff 用来检查代码和格式。

安装名是 `humanoid-learning`，代码里用 `import humanoid_learning`。源码放在 `src/` 下，本地开发使用可编辑安装。虚拟环境保存到本工程源码的映射，修改 Python 文件后下次运行即可读到更新。

## 怎么测试的

在 `workshop_hlp/` 下使用 Python 3.12.16 和 uv 0.13.6 完成验证。本次为 uv 指定了临时缓存目录。

- `uv sync --group dev --python 3.12 --no-python-downloads` 构建并安装了项目，开发环境中的 pytest 为 8.4.2，Ruff 为 0.11.13。
- `uv run --locked --offline pytest -q` 返回 `1 passed`。测试执行了真实导入，并确认版本为 `0.1.0`。
- `uv lock --check --offline` 通过，确认 `uv.lock` 和项目配置一致。
- `uv run --no-sync ruff check src tests` 和 `uv run --no-sync ruff format --check src tests` 都通过。
- 从 `/tmp` 用本工程的 `.venv/bin/python -I` 导入模块，断言 `humanoid_learning.__file__` 指向 `workshop_hlp/src/humanoid_learning/__init__.py`，通过。

在本工程（`workshop_hlp/` 目录）中可以用下面两条命令复现安装和测试。

```bash
uv sync --locked --group dev
uv run --locked pytest -q    # 在项目锁定好的 Python 虚拟环境中执行自动化测试
```

也可以只单独运行 `test_import.py`，并用 `-v` 查看具体执行了哪些测试函数：

```bash
uv run --locked pytest -v tests/test_import.py
```

### 测试命令与运行机制说明

1. **`uv run --locked pytest -q` 拆解**
   - `uv run`：直接使用当前项目 `.venv` 中的解释器与工具，无需手动激活虚拟环境。
   - `--locked`：强制要求当前环境严格匹配 `uv.lock`；若 `pyproject.toml` 与锁文件不一致则直接报错，避免测试时悄悄改动依赖。
   - `pytest`：Python 测试框架，负责自动发现并执行测试用例。
   - `-q`：精简输出模式（`.` 表示通过、`s` 表示跳过、`F` 表示失败）。输出末尾仍会汇总非 passed 项的原因，是因为 [pyproject.toml](../pyproject.toml) 中配置了 `addopts = "-ra"`。
2. **`tests/test_import.py` 测什么（冒烟测试）**
   - 冒烟测试（Smoke Test）指在做详细、耗时的测试前，先做一次最快的基础“通电检查”，确认最核心的链路能跑通、不会一启动就报错。
   - [tests/test_import.py](../tests/test_import.py) 是本工程最基础的打包/安装冒烟测试：它不测算法逻辑，只验证在 `src/` 布局下 `import humanoid_learning` 能正常导入，且版本号 `humanoid_learning.__version__ == "0.1.0"` 来自真实的包入口 [__init__.py](../src/humanoid_learning/__init__.py)。
3. **`pytest` 自动发现规则与 `pyproject.toml` 的分工**
   - 文件里并没有 `if __name__ == "__main__":`，测试函数由 `pytest` 自动发现并调用。
   - **命名约定是 `pytest` 框架内置的默认规则**（无需写入 `pyproject.toml` 就会生效）：文件名匹配 `test_*.py` 或 `*_test.py`、函数名以 `test_` 开头、类名以 `Test` 开头（且无 `__init__`）及其中的 `test_*` 方法。
   - **`[tool.pytest.ini_options]` 负责补充或覆盖配置**：本工程的 [pyproject.toml](../pyproject.toml) 中只配置了 `testpaths = ["tests"]`（指定扫描目录）和 `addopts = "-ra"`（附加默认参数），未覆盖命名规则，因此直接沿用 `pytest` 默认约定（如需自定义，可用 `python_files`、`python_classes`、`python_functions` 覆盖，但工程上通常沿用默认约定）。

## 需要掌握什么

1. `pyproject.toml` 表达依赖要求，`uv.lock` 记录已解析的具体版本，`.venv` 是本机实际安装的环境。
2. 工程的调用入口是 Python 包。下一步定义的关节和观测契约会通过这个包提供给测试、仿真和训练代码。
3. 本步验收的是项目能安装、包能导入、测试能执行（冒烟测试先保证基础链路能跑通）。张量顺序、仿真和训练各有自己的验收。
4. `pytest` 按内置命名约定自动发现测试用例，`pyproject.toml` 的 `[tool.pytest.ini_options]` 用于指定扫描路径和默认选项，而不是必须手工声明命名规则。

## 容易出错的地方

1. **在错误的目录运行测试**：参考工程（仓库根目录）和本工程（`workshop_hlp/`）都提供 `humanoid_learning`。如果在仓库根目录执行 `uv run --locked pytest -q`，跑的是参考工程的测试套件——因为根目录纯 Python `.venv` 不含 `torch`、`isaaclab`、`gymnasium` 且未设置 `HLP_ACCEPTANCE_RUN`，会输出类似 `14 passed, 6 skipped` 的结果（对参考工程纯 Python 环境而言正常，但并不是本工程的测试）。验证本工程前请先确认位于 `workshop_hlp/` 目录，若导入报错或怀疑读到了另一套实现，可用下面的命令查看导入来源：

```bash
uv run --locked python -c 'import humanoid_learning; print(humanoid_learning.__file__)'
```

在本工程运行时，预期路径以 `workshop_hlp/src/humanoid_learning/__init__.py` 结尾。

2. **直接用 `python` 执行测试文件**：直接运行 `python tests/test_import.py` 只会定义 `test_package_can_be_imported` 函数而不会调用它，屏幕不会有任何输出；必须通过 `pytest` 驱动执行。
