# PyQSW

[English](README.md) | **中文**

PyQSW 是一个格点 QCD 项目，目标是将 PyQCU（多 rank）、PyQCD（主要为
`pyqcd.einsum`，单 rank）以及本地参考实现（`refer/BlendingSystem`）移植到
`switp`（神威 SW 计算环境）。SW 计算环境开发指南为本地保密目录
`refer/sw-docs/`（仅本地保留、不对外发布）。本库整体形式继承
`refer/git-rep/PyQCU`。

> **预览版本 `0.1.0`。** PyQSW 包含单 rank `pyqsw.einsum` 移植与
> `cpp/einsum` 神威 SW 从核原生后端（LDM/DMA 分块收缩与 C++ greedy 规划器），
> 以及 `pyqsw.qsw` 移植与 `cpp/qsw` 神威 SW 从核后端：Wilson/Clover/Legacy-MG
> 两级 wide 33-point 求解器（v8 SIMD、fine64/coarse_c64 混合精度、多 RHS
> 批量/分块）、3D Laplacian、Gauss SU(3) 规范场生成、Stout 涂抹、Clover
> 构造/求逆/Dslash/Dirac/BiCGStab，以及 SW-MPI local/global rank 通信与扩展
> ghost halo。PyQCU 兼容层（`pyqsw.api`、`cann`、`dslash`、`lattice`、
> `smear`、`solver`、`tools`、`production`、`torch`、`qsw.mrhs`）对齐上游公共
> 导出与调用签名；Torch 参考后端通过上游公开契约（含多 rank MPI 用例）。
> `python -m pyqsw --selftest` 以独立残差校验 Torch 与 SW 原生两层。真实
> L24/L32 LIME 生产已在 48 核组（point/wall/laplace、MG/mixed、v8）验证。
> 剩余边界：strict-MG 与 CUDA/KUPL 后端为 N/A；本地参考工作流及重配额 L16/L48
> 生产对比待配额。

## 致谢

PyQSW 的仓库形式与打包约定继承自 ZhangXin8069 的
[PyQCU](https://gitlab.itp.ac.cn/ZhangXin8069/PyQCU)（MIT）。公开参考仓库以
submodule 固定在 `refer/git-rep/` 下：`PyQCU` 与 `PyQCD`；上游 URL、固定提交与
致谢见 [`refer/git-rep/README.md`](refer/git-rep/README.md)。

## 安装

```bash
pip install pyqsw
```

需要 Python 3.9 或更高版本；数值接口运行时需要 NumPy。

## 检查安装

```bash
python -m pyqsw
python -m pyqsw --json
pyqsw --version
python -m pyqsw --selftest
```

## 文档

* English — https://pyqsw.readthedocs.io/en/latest/
* 中文 — https://pyqsw.readthedocs.io/zh-cn/latest/

两个站点均由 Sphinx 从 `docs/en/` 与 `docs/zh/` 构建；按语言的 Read the Docs
配置分别为 `docs/en/.readthedocs.yaml` 与 `docs/zh/.readthedocs.yaml`。

## 代码托管

| 平台 | 角色 | URL |
|---|---|---|
| Gitee | 国内发布 | https://gitee.com/zhangxin8069/PyQSW |
| GitHub | 国外发布镜像 | https://github.com/ZhangXin8069/PyQSW |

## 许可证

MIT。见 [LICENSE](LICENSE)。

---

## 开发者内容

* `pyqsw/` — 包与命令行入口，含 `pyqsw/einsum/`（单 rank `pyqcd.einsum` 移植）与 `pyqsw/qsw/`（单 rank 与 MPI 多 rank `pyqcu.qcu` 移植，含 Wilson、Laplacian、Stout、Gauss、Clover 与 multigrid 入口）。
* `cpp/einsum/`、`cpp/qsw/` — 神威 SW64 主从混合原生后端（`swgcc -mdynamic -shared`）。
* `pyqsw/testing/` — 不随源发行包发布的测试（`test_placeholder`、`test_einsum`、`test_qsw`、`test_pyqcu_compat`）。
* `docs/en/`、`docs/zh/` — Read the Docs 双语 Sphinx 源文。
* `skills/` — 项目技能（`form`、`pyqsw-env-switp`）。
* `refer/git-rep/` — 固定的公开参考 submodule；`refer/` 其余内容仅在本地保留，
  不对外发布。
* `logs/` — 任务日志与阶段报告。
