# 安装与排错

## 从 PyPI 安装

```bash
pip install pyqsw
```

PyQSW `0.0.1` 需要 Python 3.9 或更高版本，无第三方运行时依赖。

## 验证安装

```bash
python -m pyqsw --json
python -c "import pyqsw; print(pyqsw.__version__)"
```

## 从源发行包构建

```bash
python -m build --sdist
python -m twine check dist/pyqsw-0.0.1.tar.gz
```

## 排错

- 若 `python -m pyqsw` 输出版本不对，确认当前解释器与安装 `pyqsw` 的环境一致
  （`python -m pip show pyqsw`）。
- 当前为占位版本，缺少物理功能属预期状态，不是安装失败。
