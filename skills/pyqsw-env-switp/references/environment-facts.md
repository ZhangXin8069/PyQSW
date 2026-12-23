# switp 环境实测事实

> 凭据一律以占位符指代（`<switp-login-id>`、`<switp-host>`、`<switp-password>`），
> 禁止写入明文 id/IP/password。每条记录必须附实际命令、退出码、关键输出与日期；
> 禁止填入推测值或把本地保密开发指南原文抄入本文件。

## 登录与访问尝试

### 2026-12-23 — JumpServer SSH 网关密码认证被拒（旧凭据）

- 日期/节点：2026-12-23，JumpServer SSH 网关（`<switp-login-id>@<switp-host>`）。
- 操作：SSH 连接网关并只读探测认证方法；输入 `<switp-password>`（不记录明文）尝试密码认证
  （原始登录 id 与小写变体各一次）。
- 关键输出：
  - `Remote protocol version 2.0, remote software version JumpServer`
  - `Authentications that can continue: password,publickey`
  - 两次密码尝试均返回 `Permission denied (password,publickey)`；未进入主机。
- 结论：网关网络可达；阻塞发生在网关密码认证，非端口/网络/host-key 问题。当前无可用
  公钥认证密钥，未尝试公钥。

### 2026-12-23 — 通过已有 screen 会话 `75946.sw` 进入登录节点（兜底方案）

- 会话内有已建立的 SSH 进程到 JumpServer（非本技能新建）；前台最初为远端 `top`
  （画面刷新导致 screen 注入闸门不通过），发送单个 `q` 退出 `top` 后恢复提示符
  `[switp@sw_hpc_186 ~]$`，闸门通过。
- 通过 screen `logfile/log on` + 逐行 `stuff` 注入只读命令，读取 `/tmp` 外壳 scratch 日志
  （本地 `data/tmp/sw_probe*.log`）并清理控制序列；未建立新 SSH/SCP/SFTP 通道。
- 备注：screen 保活脚本需要 `flock`；本机 macOS 默认无 `flock`，已用 conda-forge
  `util-linux` 在本地 qcu 环境提供 `flock` 后启动/停止保活脚本。

## 登录节点实测（`sw_hpc_186`，2026-12-23）

| 项目 | 实测值 | 证据（命令 / 输出） |
|---|---|---|
| 主机名 | `sw_hpc_186.qd.sw` | `hostname` |
| 操作系统 | CentOS Linux 7.7.1908 (Core) | `cat /etc/redhat-release`；`/etc/os-release` 为 CentOS Linux 7 (Core) |
| 内核/架构 | `Linux 3.10.0-862.14.4.el7.sw.x86_64 x86_64` | `uname -srm` |
| CPU | 4 vCPU；Intel Xeon Processor (Skylake, IBRS)，2200 MHz；1 thread/core；KVM 虚拟机 | `nproc`=4；`lscpu` |
| 内存 | 约 7.5 GiB（7878436 KiB） | `top` 首屏 |
| 用户/工作目录 | `switp`；`/home/export/base/shisuan/switp`（GPFS/NFS，800T 总量/749T 可用） | `id -un`；`pwd`；`df -h .`（地址与导出路径不记录） |
| Python | `/usr/bin/python` = Python 2.7.5；`python3` 未找到 | `python --version`；`command -v python`；`python3 --version` |
| GCC/G++/Gfortran | `gcc (GCC) 4.8.5 20150623 (Red Hat 4.8.5-39)`（/usr/bin） | `gcc --version`；`command -v gcc g++ gfortran ...` |
| MPI | `mpicc/mpicxx/mpif90/...` 位于 `/usr/sw/mpi/mpi_current/bin`；`mpirun` 未找到 | `command -v ...`；`mpicc -show` 输出以 `swgcc -mhybrid ... -lmpi -lpthread ... -lswverbs_ft_perf -lswutils -lswtm -lm ...` 开头 |
| CMake/Make | cmake 3.23.0-rc3（`/usr/sw/cmake-3.23.0-rc3-linux-x86_64/bin`）；make `/usr/bin/make` | `command -v ...` |
| SW 编译器路径 | `swgcc/swg++/swgfortran/sw9gcc` = `/usr/sw/swgcc/swgcc710-tools-SEA-1307/usr/bin/*`；`swacc`/`swafort` = `/usr/sw/SACA/bin_for_SACA/*`；`swaCC` = `/usr/bin/swaCC`；`ccc` = `/usr/sw/ccc/ccc-install-9A/bin/ccc`；`sw7gcc` 仅见 `/usr/sw/swgcc/swgcc710-tools-599/usr/bin/sw7gcc`（非默认 PATH） | `command -v ...`；`ls /usr/sw/SACA/bin_for_SACA`；`find /usr/sw/swgcc /usr/sw/SACA -maxdepth 4 ...` |
| SW 编译器版本 | `swgcc -dumpversion`=`7.1.0`；`-dumpmachine`=`sw_64sw6a-sunway-linux-gnu`；`swacc -v`/`swaCC -v`/`swafort -v`=`swacc version 2.7.0(svn 725,acc_test at acc-dev,Aug 17 2021 22:54:53)` 及 `runtime_host`/`runtime_slave` 2.7.0；`ccc -dumpversion` 返回 `no input file!`（未取得版本，需源文件输入） | 只读版本探测（screen 会话 75946.sw）；2026-12-23 09:18 复查队列仍 `These nodes are not inition.`/`No match record found!` |
| 缺失命令（默认 PATH） | `python3`、`mpirun`、`module`、`sbatch`、`squeue`、`srun`、`nvcc`、`swcc` | `command -v ...` |
| `/usr/sw` 目录 | `bin`、`swgcc`、`swclang`、`llvm`、`SACA`、`ccc`、`mpi`、`mcore`、`penv`、`swpython`、`swpython-3.8.10`、`swpython-3-10`、`swpytorch113`、`cmake-3.23.0-rc3-linux-x86_64`、`MATLAB`、`ostools` 等 | `ls /usr/sw` |
| PATH（关键段） | `/usr/sw/cpucs:/usr/sw/ccc/ccc-install-9A/bin:/usr/sw/swgcc/...:/usr/sw/SACA/bin_for_SACA:/usr/sw/mpi/mpi_current/bin:/usr/bin:/bin:/usr/sw/bin:/usr/sw/ostools:/usr/sw/mcore:/usr/sw/penv/bin:/usr/sw/cmake-3.23.0-rc3-linux-x86_64/bin:...:/home/export/base/shisuan/switp/bin` | `echo $PATH` |
| LD_LIBRARY_PATH（关键段） | `/usr/sw/ccc/...:/usr/sw/swgcc/.../lib_for_gcc/lib:/usr/sw/llvm/swclang7.0/9a/lib/:/usr/sw/mpi/mpi_current/lib/single_dynamic:/usr/sw/lib` | `echo $LD_LIBRARY_PATH` |
| 作业命令 | `bsub`=`/usr/sw/SACA/bin_for_SACA/bsub`（symlink -> `/usr/sw/bin/bsub`）；`qload`=`/usr/sw/bin/qload`；`bjobs`、`bkill`、`bqueues`=`/usr/sw/bin/*` | `command -v ...`；`file` |
| `bsub` 版本 | `COMMAND-1.0(release1 build1301 for sw cluster)` | `bsub -V` |
| 队列/节点状态 | 2026-12-23 09:25 复查：`qload -w` 与 `qload -w -l` 输出 `These nodes are not inition.`；`bqueues` 与 `bjobs` 输出 `No match record found!` | 只读探测；当前未发现可见队列，无作业记录/未提交作业 |

## 计算节点接入（来自本地 `refer/sw-docs`，文档记载、待实测）

- `神威众核编程指南-1.pdf`（p11–p13）：众核程序需用 `bsub` 提交到计算节点运行；
  示例：
  `bsub -b -I -o out.log -q <队列名> -shared -n 1 -cgsp 64 -share_size 14000 ./exe`
  - `-I` 为交互式作业提交（不加为后台提交）；`-q` 指定队列；`-n` 主核进程数；
    `-cgsp` 每核组从核数；`-share_size` 主存大小（MB）；`-shared` 非独占。
  - 资源查询命令：`qload -w`（`QUEUE_NAME`/`CONFIG`/`IDLE`/`IDLEMPE`）。
- `SWPython使用说明.pdf`（p1–p2）：使用 Python/TensorFlow 前先
  `source /usr/sw/swpython/swpython/use-swpython`（或 `setenv-swpython`），再用
  `bsub -q <队列名> -shared -akernel -n <mpe_num> -cgsp 64 -I python3 xx.py` 提交；
  文档示例队列名如 `q_sw_expr`（`SW环境依赖库移植操作手册-1.pdf` p3）。
- `swpytorch113使用手册_241118.pdf`（p1）：需先 source 对应
  `setenv-swpython`/`setenv-swpytorch` 并设置 `STASK_MALLOC_CROSS`/`BA_SIZE_GB`，
  再用 `bsub -I -akernel -b -q <队列名> -J <作业名> -N 1 -cgsp 64 -host_stack 1024 ... python3 <程序>`。
- 上述命令均来自本地保密指南摘录，**尚未在 switp 实测**；当前 `qload`/`bqueues`
  无可见队列，待获得可用队列后再验证。

## 密钥登录可行性（分析，未改动任何配置）

- 当前路径为 SSH 到 JumpServer 网关（`<switp-host>` 的 SSH 端口）后由网关转发到目标机。
  JumpServer 侧认证方法为 `password,publickey`；把本地公钥写入目标机
  `~/.ssh/authorized_keys` 只能影响目标机 sshd，**不能绕过 JumpServer 网关的密码认证**。
- 若要免密，需要 JumpServer 侧配置公钥（账户/密钥设置）或存在可直接到达目标机的网络与
  sshd 公钥授权；这两者均属于安全配置/网页侧动作，本技能不在 screen 会话中新建 SSH 通道、
  不传输密钥、不修改 `authorized_keys`；未经明确授权不执行。

## 经验记录模板

```text
- 日期/节点:
- 目标:
- 命令:
- 退出码:
- 关键输出:
- 结论与适用条件:
- 未验证项:
```
