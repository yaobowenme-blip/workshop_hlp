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

在本工程中可以用下面两条命令复现安装和测试。

```bash
uv sync --locked --group dev
uv run --locked pytest -q
```

## 需要掌握什么

1. `pyproject.toml` 表达依赖要求，`uv.lock` 记录已解析的具体版本，`.venv` 是本机实际安装的环境。
2. 工程的调用入口是 Python 包。下一步定义的关节和观测契约会通过这个包提供给测试、仿真和训练代码。
3. 本步验收的是项目能安装、包能导入、测试能执行。张量顺序、仿真和训练各有自己的验收。

## 容易出错的地方

参考工程和本工程都提供 `humanoid_learning`。若导入报错，或读到了另一套实现，先确认运行命令所在的目录和 Python 解释器，再用下面的命令查看导入来源。

```bash
uv run --locked python -c 'import humanoid_learning; print(humanoid_learning.__file__)'
```

在本工程运行时，预期路径以 `workshop_hlp/src/humanoid_learning/__init__.py` 结尾。
