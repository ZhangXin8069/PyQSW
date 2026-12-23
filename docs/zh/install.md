# 安装与排错

## 从 PyPI 安装

```bash
pip install pyqsw
```

PyQSW `0.1.0` 需要 Python 3.9 或更高版本；数值接口运行时需要 NumPy。

## 验证安装

```bash
python -m pyqsw --json
python -c "import pyqsw; print(pyqsw.__version__)"
```

## 从源发行包构建

```bash
python -m build --sdist
python -m twine check dist/pyqsw-0.1.0.tar.gz
```

## 排错

- 若 `python -m pyqsw` 输出版本不对，确认当前解释器与安装 `pyqsw` 的环境一致
  （`python -m pip show pyqsw`）。
- `0.1.0` 为预览版本，PyQCU/PyQCD 覆盖尚不完整（见核心功能），缺少高级功能属预期
  状态，不是安装失败。原生 SW 后端使用随包 `make.sh` 在源码树外构建；未构建时仍可使用
  纯 Python/NumPy 路径。
