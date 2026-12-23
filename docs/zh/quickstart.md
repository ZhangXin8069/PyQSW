# 快速开始

## 安装软件包

```bash
pip install pyqsw
```

## 检查安装

```bash
python -m pyqsw
python -m pyqsw --json
pyqsw --version
```

这些命令会输出版本号、安装位置与 `preview` 状态。收缩计算可使用 `pyqsw.einsum`，Wilson dslash/求解器可使用 `pyqsw.qsw`。

## 包含内容

`0.1.0` 预览版本发布 `pyqsw` 包（含 `pyqsw.einsum`、`pyqsw.qsw` 与诊断命令行），
源发行包同时包含 `cpp/einsum` 与 `cpp/qsw` 原生 C 源码。测试位于 `pyqsw/testing/`，
文档源文位于 `docs/en/` 与 `docs/zh/`，二者属于源码仓库，不随源发行包发布。
