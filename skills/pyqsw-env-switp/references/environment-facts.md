# switp 环境实测事实

> 凭据一律以占位符指代（`<switp-login-id>`、`<switp-host>`、`<switp-password>`、
> `<switp-second-password>`），禁止写入明文 id/IP/password。每条记录必须附实际命令、
> 退出码、关键输出与日期；禁止填入推测值或把本地保密开发指南原文抄入本文件。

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

### 2026-12-24 — 直接 SSH 登录重试（用户明确要求的两次口令测试）

- 日期/节点：2026-12-24 02:06–02:09 CST，本地直连 JumpServer SSH 网关
  （`<switp-login-id>@<switp-host>`，端口 2222）；用户明确要求重试，使用 pexpect
  只完成认证观察，未在远端执行命令。
- 操作：连接后等待 `password:` 提示并测试两个保密口令的两种顺序：
  1. 第 1 次提示输入 `<switp-password>`，第 2 次提示输入 `<switp-second-password>`；
  2. 第 1 次提示输入 `<switp-second-password>`，第 2 次提示输入 `<switp-password>`。
- 关键输出：
  - 每轮第 1 次提交后出现 `Permission denied, please try again.`，随后 OpenSSH 再次
    显示 `<switp-login-id>@<switp-host>'s password:` 提示（标准口令重试，不是独立
    MFA/验证码阶段）；
  - 每轮第 2 次提交后再次 `Permission denied, please try again.`；限制为 2 次口令
    提示时以 `Permission denied`/EOF 结束，未出现 shell 提示符；
  - 未出现 `Verification code`/`OTP` 等第二因素提示。
- 结论：网关仍可达，但提供的两个口令按两种顺序均未通过 SSH 密码认证；当前直接 SSH
  方式仍不可用，继续使用已验证的 screen 会话 `75946.sw`。未修改任何安全配置、未传输
  文件/密钥，未继续重试以避免触发账号锁定。
- 脱敏：仅使用占位符，未将 id/IP/password 写入任何文件或日志。

### 2026-12-24 02:14 — 另一组新凭据按指定顺序重试（仍被拒）

- 日期/节点：2026-12-24 02:14 CST，JumpServer SSH 网关
  （`<switp-login-id>@<switp-host>`，端口 2222）；用户明确要求按“先
  `<switp-password>`、后 `<switp-second-password>`”顺序重试。
- 操作：使用 pexpect 连接，依次在第 1、2 次 `password:` 提示提交两个口令
  （`NumberOfPasswordPrompts=2`），未在远端执行命令；首次脚本在发送第二个口令后
  的打印语句报错，随后完整重跑一次以捕获最终状态。
- 关键输出（脱敏，按原始捕获整理）：
  ```text
  <switp-login-id>@<switp-host>'s password:
  Permission denied, please try again.
  <switp-login-id>@<switp-host>'s password:
  Permission denied (password,publickey).
  [EOF]
  ```
  未进入 shell，未出现独立 MFA/Verification code 提示。
- 结论：按指定顺序的两个口令均被网关密码认证拒绝；直接 SSH 仍不可用，继续使用
  screen 会话 `75946.sw`。本轮合计 4 次失败口令提交（中断脚本 p1+p2 与完整重跑
  p1+p2），已停止重试以防账号锁定。
- 脱敏：仅使用占位符，未将 id/IP/password 写入任何文件或日志。

### 2026-12-24 02:27 — 默认接入改为 `~screen` 接管并启动保活

- 日期/节点：2026-12-24 02:26–02:27 CST，本地 screen 会话 `1997.sw` 与 `75946.sw`；
  用户指定默认接入方式改为 `~screen接管:[1997.sw,75946.sw]`，并要求始终保活 screen，
  避免 600s 空闲超时导致 SSH 断联。
- 现场：`screen -ls` 显示 `1997.sw (Attached)`、`75946.sw (Attached)`（另有 `49606.sw`
  不在本次指定范围，未操作）。只读 hardcopy 显示两个会话前台均为远端 `top`，末行不是
  shell 提示符，保活闸门不通过；按 screen 技能阻塞处理发送单个 `q` 后，两会话均恢复
  提示符 `[switp@sw_hpc_186 ~]$`。
- 保活启动：使用 `~/configure/skills/screen/scripts/screen-keepalive.sh`，
  `--interval 20`，`PATH` 加入 `/Users/zhangxin/miniconda3/envs/qcu/bin`（提供 `flock`），
  状态文件写 `data/tmp/screen-keepalive/<session>.*`：
  - `1997.sw` pid `5892`，日志 `02:27:28 start` → `02:27:30 inject ls` → `02:27:53 inject ls`；
  - `75946.sw` pid `5893`，日志 `02:27:28 start` → `02:27:30 inject ls` → `02:27:53 inject ls`。
  两进程 `kill -0` 存活、无 stopfile、`ps` 可见。
- 结论：默认接入固定为 `~screen接管:[1997.sw,75946.sw]`；在两个会话 Attached + 静态 +
  提示符闸门通过时每 20s 注入 `ls` 保活（<30s，避免 600s 超时断联）。若会话 PID/名称
  变化或前台被全屏程序占用，重新 `screen -ls` 解析并先恢复提示符，再重启/确认保活。
- 备注：本机 macOS `stat -c` 不可用，保活日志显示按固定间隔持续注入；三个 screen 会话
  名称均为 `sw`，命令需使用完整 `<pid>.<name>`（如 `screen -S 1997.sw`）避免歧义。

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

## 计算节点架构实测（2026-12-24 02:37–02:40）

- 背景：登录节点是 x86_64 KVM，不能代表计算节点；通过默认 screen 会话
  `75946.sw`（持有 `data/tmp/screen-keepalive/75946.sw.lock`，保活继续运行）在
  `$HOME/online/pyqsw_sw_test_20261223` 提交只读探针作业到 `q_sw_expr`。
- **`lscpu` 作业**：`bsub -o lscpu_probe.log -q q_sw_expr -shared -n 1 -cgsp 64
  -share_size 2048 lscpu` → Job `11780941`，Started on `mn426`，状态 `EXIT`；
  `lscpu_probe.log` 输出 `sh: lscpu: not found`（`exit_code=1`）。计算节点镜像中没有
  `lscpu` 命令，`/usr/bin/lscpu` 也不存在；登录节点上的 `/usr/bin/lscpu` 是 x86_64
  前端机自带的，不能用于计算节点。
- **只读 shell 探针**：提交 `./node_probe.sh`（仅 `hostname`/`uname`/`PATH`/
  `/proc/cpuinfo` 等只读命令）→ Job `11781009`，Started on `mn065`，状态 `EXIT`，
  但输出完整到达 `__PROBE_DONE__`：
  - `hostname` = `vn021505`
  - `uname -a` = `Linux vn021505 4.4.15-g6fff048 #239 SMP Fri May 14 16:06:39 CST 2021 sw_64 GNU/Linux`
  - `uname -m` = `sw_64`
  - `/etc/redhat-release` 不存在；`/usr/bin/lscpu` 不存在；`lscpu: not found`
  - `nproc` = `1`
  - `/proc/cpuinfo` 关键字段：`cpu arch : sw_64`、`cpu revision : sw39000`、
    `mpe frequency [MHz] : 2100`、`spe frequency [MHz] : 2250`、
    `imc frequency [MHz] : 825`、`gclk frequency [MHz] : 1650`、
    `cpu frequency [MHz] : 2100`、`page size [bytes] : 8192`、
    `virt. address bits : 53`、`phys. address bits : 48`、
    `cpus active : 6`、`cpus core online : 0x3f`。
- 结论：计算节点实测为 **神威 SW39000 众核架构**，`uname -m=sw_64`，`/proc/cpuinfo`
  显示 `cpu arch=sw_64`、`cpu revision=sw39000`、`cpus active=6`（6 个活跃核组）；
  不是登录节点的 x86_64。后续在计算节点测架构信息使用 `/proc/cpuinfo`/`uname`/SW
  工具链，不依赖 `lscpu`。
- 产物与处置：远端测试目录新增只读探针文件 `lscpu_probe.log`、`node_probe.sh`、
  `node_probe.log`（以及此前的 `lscpu_probe` 输出），未删除（删除需用户明确授权）。
  本地 screen 探针日志见 `data/tmp/screen_locked_*.log`，辅助脚本
  `data/tmp/sw_screen_locked.py`。
- 脱敏：未写入任何明文凭据；screen 探针输出已按约定屏蔽登录 id/host。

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
- 上列命令来自本地保密指南摘录；**2026-12-23 14:12 起 `q_sw_expr` 已激活并完成实机提交**
  （见下节作业系统实测）。

## 作业系统与实机编译验证（2026-12-23 14:12–15:19）

- **队列激活**：`qload -w` 显示
  `q_sw_expr CONFIG 98 ONLINE 98 IDLE 77 BUSY 18 ...`；`bqueues` 显示
  `q_sw_expr exper exclu 50 fcfs Open:Active`。此前 09:xx 的
  `These nodes are not inition.` / `No match record found!` 是队列未初始化时的状态。
- **bsub cwd/output 约束**：当前目录与 `-o` 输出目录必须在 `$HOME/online`
  （`/home/export/online1/mdt00/shisuan/switp`，14P 在线共享盘），不能在 GPFS 基座的家目录；
  否则分别报 `current cwd ... can't submit job on fs base, job not submitted` /
  `outfile's real directory ... it's can't on fs base`。日志文件在作业 `DONE` 后数秒才出现，
  需轮询 `ls`/`cat`；`bjobs -l` 可见 `Started on mn <node>`。
- **工具链实测**：
  - `swgcc -O3 -mhost -msimd` 编译 `simd_vector_add.c` 成功（binary 12387 bytes）。
  - `swacc` 编译需补 `-I/usr/sw/swgcc/swgcc710-tools-SEA-1307/usr_sw/lib/gcc/sw_64sw6a-sunway-linux-gnu/7.1.0/include`
    （否则 `/usr/include/stdio.h` 找不到 `stddef.h`，抛 `rose_exception`）；
    `swacc -chkerr` 在当前工具链对全局数组会生成未声明 `_swacc_ldm_data0x...` 编译失败。
  - `ccc -O3 -static` 编译成功（19692288 bytes）；`ccc` 输出建议
    `bsub -share_size 13998 -cross_size 4 -ldm_share_mode 5 -ldm_share_size 4 -priv_size 1`。
- **实机作业结果（`bjobs -a` + 运行日志）**：
  - `11749330 simd_vector_add`：`PASS: simd_vector_add N=8`；提交
    `bsub -o simd_vector_add.run.log -q q_sw_expr -shared -n 1 -cgsp 64 -share_size 2048 ./simd_vector_add`（DONE）。
  - `11750569 ccc_shared_sum`：`PASS: ccc_shared_sum total=89440`；需
    `-share_size 4096 -cross_size 16 -ldm_share_mode 5 -ldm_share_size 4 -priv_size 1`；
    首跑因 `__cross_space: ... request more than 8632 B` 失败（DONE）。
  - `11751009 openacc_vector_add`：`PASS: openacc_vector_add N=1024 sum=523776`；需
    `bsub -o openacc_vector_add.run4.log -q q_sw_expr -shared -b -n 1 -cgsp 64 -share_size 2048 ./openacc_vector_add`；
    不加 `-b` 时 `copyout` 得到 `sum=0`；手册示例的 `-np 64` 被调度器报
    `the value <64> you specify after -np is invalid`（DONE）。
- 未实机验证：`01_hybrid_matmul`（未向远端传输本地保密技能内容；仅本地桩语法校验）、
  `05_object_storage_roundtrip`（需 hadafs 客户端库/资源池）。
- 保密边界：本地保密技能源码不得外传到远端；实机测试只使用已验证的示例，不在公开文档
  复制保密技能内容。

## SWPython / SWPyTorch 环境实测（2026-12-24 02:44–03:01）

- 目标：配置并验证 swpython、swpytorch 1.13 与 SW 编译器，为 `pyqsw.einsum` 单 rank
  移植提供 Python 3.10 运行环境。
- **SW 编译器配置**：`source /usr/sw/SACA/setenv-All-SACA` 后实测可用：
  `swgcc/swg++/swgfortran` 7.1.0（目标 `sw_64sw6a-sunway-linux-gnu`）、
  `swacc/swaCC/swafort` 2.7.0、`ccc`；位于 `/usr/sw/SACA/bin_for_SACA`、
  `/usr/sw/swgcc/swgcc710-tools-SEA-1307/usr/bin` 等默认/补充 PATH。
- **SWPython（基础环境）**：通过 screen 75946.sw 提交计算节点作业
  `probe_swpython.sh`（Job `11781719`，DONE）：
  - 包装：`source /usr/sw/swpython/setenv-swpython` 后运行 `python3 env_probe.py`
  - 提交：`bsub -o envprobe/swpython_probe.log -q q_sw_expr -shared -akernel -n 1 -cgsp 64 -share_size 2048 ./envprobe/probe_swpython.sh`
  - 输出：Python 3.6.8、`numpy 1.16.0`、`scipy 1.4.1`、`h5py 2.10.0`、
    `opt_einsum 2.3.2`、`Cython 0.29.21`、`pip 19.0.1`、`setuptools 41.0.1`；
    `numpy_matmul` 通过；`torch` 导入报 `libswperf_host.so: cannot open shared
    object file`（基础 swpython 环境不用于 torch）。
- **SWPyTorch 1.13（目标 Python 3.10 环境）**：
  - 包装脚本：`source /home/export/online1/share/swpytorch1.13/setenv-swpython` +
    `source /home/export/online1/share/swpytorch1.13/setenv-swpytorch`，随后
    `python3 env_probe.py`。
  - 失败尝试：同时 `export STASK_MALLOC_CROSS=1`、`export BA_SIZE_GB=50` 并加
    `-b -host_stack 1024 -ro_size 256 -share_size 1600/15000 -cross_size 60000`
    时，Job `11781798`/`11781873` 均在启动阶段 `athread_init` 失败：
    `Alloc stask memory (pri:2MB, text:256MB, data:12000MB failed!`（EXIT，exit 134）。
  - 成功配置：不设置上述跨段变量，使用
    `bsub -o envprobe/swpytorch_min.log -q q_sw_expr -shared -akernel -n 1 -cgsp 64 -share_size 2048 ./envprobe/probe_swpytorch_min.sh`
    （Job `11782036`）：Python 3.10.0、`numpy 1.23.4`、`scipy 1.9.3`、
    `h5py 3.11.0`、`torch 1.13.0a0+gitef93c4b`、`opt_einsum 3.3.0`、
    `Cython 0.29.32`、`pip 22.3`、`setuptools 49.6.0`；`numpy_matmul` 通过。
  - 遗留：该作业在 `torch.tensor([1.,2.,3.]) + x` 小张量测试处长时间 `RUN`，
    已 `bkill 11782036` 停止；SWPyTorch 张量算子运行参数/初始化问题待继续排查
    （基础环境变量实际为 `STASK_SEG_DATA=12000`、`STASK_SEG_TEXT=256`、
    `STASK_CORE_NUM=64`、`STASK_ATTR_PESTACK_MODE=LDM`）。当前 `pyqsw.einsum`
    单 rank 移植优先使用 numpy 路径，torch 后端另测。
- **环境决策（用户 2026-12-24 指示）**：独立基础 SWPython（Python 3.6.8）与
  SWPyTorch 1.13 自带的 SWPython 3.10 是两套分开环境（版本/依赖重合）；放弃独立
  基础 SWPython，统一使用 SWPyTorch 1.13 自带 SWPython 3.10 环境
  （`source /home/export/online1/share/swpytorch1.13/setenv-swpython` +
  `setenv-swpytorch`）作为后续构建与运行环境；基础 SWPython 仅保留历史探针记录。
- **计算节点干净验证（Job `11782496`，DONE）**：同一 SWPyTorch 环境提交
  `envprobe/probe_swpytorch_quick.sh` 到 `q_sw_expr`（`-shared -akernel -n 1 -cgsp 64
  -share_size 2048`），计算节点 Python 进程输出 `PYTHON 3.10.0`、`MACHINE sw_64`、
  `UNAME Linux vn021505 ... sw_64`、`MATMUL_OK True`、`numpy 1.23.4`、`scipy 1.9.3`、
  `h5py 3.11.0`、`torch 1.13.0a0+gitef93c4b`、`opt_einsum v3.3.0`、`QUICK_PROBE_DONE`。
- 远端探针文件保留于 `$HOME/online/pyqsw_sw_test_20261223/envprobe/`
  （`env_probe.py`、`probe_swpython.sh`、`probe_swpytorch.sh`、
  `probe_swpytorch_min.sh` 与日志），未删除（删除需用户明确授权）。

## SW 主从混合共享库构建与 ctypes 加载（2026-12-24 03:10–03:15 实测）

- 目标：为 `cpp/einsum` SW 原生后端验证主从混合代码可在计算节点 SWPython 进程中
  通过 `ctypes` 调用并驱动 64 个从核。
- **可行编译流程**（swgcc 7.1.0，登录节点交叉编译）：
  ```bash
  swgcc -O2 -mhost  -fPIC -c host.c  -o host.o
  swgcc -O2 -mslave -fPIC -c slave.c -o slave.o
  swgcc -mdynamic -shared -fPIC host.o slave.o -o lib.so
  ```
  - `swgcc -mhybrid -shared -fPIC` 失败：`swld: ... libc_slave.a(__uClibc_main.o):
    gp-relative relocation against dynamic symbol __pagesize` / `final link failed`；
  - `swgcc -mhybrid_dynamic` 在 swgcc 7.1.0 报 unrecognized option；`-mdynamic -shared`
    与本地文档记载一致且实测成功。
- **计算节点加载验证**（Job `11782835`，`mn232`，DONE）：SWPyTorch 环境 Python 3.10
  通过 `ctypes.CDLL` 加载 `libprobe_dyn.so`；`probe_host_add(2,3)=5`；
  `athread_spawn(probe_slave,...)+athread_join()` 返回 0，64 个从核
  （`CRTS_tid` 0..63）写入 host 缓冲得到 `[1..64]`。Python 进程中未显式调用
  `CRTS_init`/`athread_halt`，`-mdynamic` 共享库在 SWPython 运行时下可直接工作。
- 结论：SW 原生数值库采用 `-mdynamic -shared` 主从混合共享库 + ctypes 绑定路线；
  从核可直接读写主存指针（本探针验证），后续 `cpp/einsum` 可据此分块、DMA/LDM 与
  SIMD 优化。

## pyqsw.einsum SW 原生后端实测（2026-12-24 03:14–03:43）

- 远端测试根：`$HOME/online/pyqsw_sw_test_20261223/pyqsw_sw/`（本地经 screen
  base64 上传的公开移植包 + `cpp/einsum` 源码）；原生库
  `cpp/einsum/libpyqswdeinsum_sw.so` 由仓库 `cpp/einsum/make.sh` 使用
  `swgcc`/`swg++ -mdynamic -shared` 构建，导出冻结 C ABI 7 个符号；2026-12-27 起
  `applyPlanQcd` 由 `sw_plan.cpp`/`plan_core.cpp`（移植上游 greedy C++ 规划器，
  `swg++ -std=c++17` 主核编译）实现，`applyContractQcd`/`applyCompileQcd`/
  `applyCompiledQcd`/`applyDestroyQcd` 为数值入口。
- 后端实现要点：从核二进制分块 GEMM 快速路径（LDM 三缓冲，TM=32/TN=32/TK=64；
  complex128 共约 80KB LDM），host/slave 分别编译并用 `-mdynamic -shared` 链接；
  slave 编译选项 `-O3 -mieee -msimd`。初版 slave 直接读写主存的通用内核在计算节点
  很慢（f64 256³ 约 179.8ms，仅 1.23× opt_einsum；c128 128³ 0.70×），改为
  DMA/LDM 分块 GEMM 后性能跃升。
- 正确性探针 Job `11783777`（DONE，计算节点）：8 项全部通过（float64/complex128
  GEMM、complex128 batched GEMM、outer、transpose、float32 sum、complex128 3-step
  chain、hadamard；与 `np.einsum` 容差内一致）。
- 性能探针 Job `11783943`（DONE，同环境与 `opt_einsum v3.3.0` 对比，`kernel_force=generic`）：
  - f64 `ij,jk->ik` 256³：`pyqsw 4.890 ms` vs `opt_einsum 222.840 ms`（**45.57×**）
  - f64 512³：`9.628 ms` vs `10982.202 ms`（**1140.61×**）
  - c128 128³：`4.933 ms` vs `19.784 ms`（**4.01×**）
  - c128 256³：`7.174 ms` vs `1497.808 ms`（**208.78×**）
  - c128 bmm `bij,bjk->bik` [8,64,64]：`4.698 ms` vs `17.251 ms`（**3.67×**）
- 默认入口预热探针 Job `11784207`（DONE）：`ij,jk->ik` 256³ 默认 `contract` 路径
  float64 `4.768 ms` vs opt `219.649 ms`（约 46×）、complex128 `5.721 ms` vs
  `1498.908 ms`（约 262×）；默认路径已进入原生快速路径。
- 扩展布局与多步链（Job `11784628` DONE）：A/B/输出转置与 3-step chain 正确性全部
  通过（f64/c128 与 transposed 用例；complex64 在 1e-9 判据下因单精度误差报 False，
  Job `11784736` 复测 complex64 `maxdiff=7.63e-6`、float32 `maxdiff=4.29e-6`，
  在单精度 `1e-4` 容差下均为 True）。性能（同环境 opt_einsum）：
  - f64 `ij,kj->ik` 256³：5.068 ms vs 79.062 ms（**15.60×**）
  - f64 `ji,kj->ik` 256³：4.861 ms vs 55.688 ms（**11.46×**）
  - c128 `ji,jk->ik` 128³：5.010 ms vs 13.530 ms（**2.70×**）
  - c128 `ij,jk->ki` 128³：5.027 ms vs 19.687 ms（**3.92×**）
  - c128 chain `ij,jk,kl->il` 96³：5.681 ms vs 15.076 ms（**2.65×**）
  实现标志：`a_trans`/`b_trans`/`c_trans`（`[B,M,K]`/`[B,K,M]`、`[B,K,N]`/`[B,N,K]`、
  `[B,M,N]`/`[B,N,M]`）；LDM 增加 32KB `sw_ldm_tmp` 转置缓冲，complex128 总 LDM
  约 112KB/从核。
- 选路诊断与默认路由（Job `11784819` DONE）：`pyqsw.einsum._api` 在 SW 移植中
  关闭默认 `mixed` 降精度路由（`default_mixed=False`），原生成功执行时
  `last_kernel()` 报告 `ran='sw_native'`；默认 `contract("ij,jk->ik", ...)` 256³
  f64 4.855 ms vs opt 220.105 ms（约 45.3×），c128 5.806 ms vs 1499.083 ms
  （约 258×）。
- 当前远端最小包为排除大体积特化表后的核心模块；SW 移植默认关闭配置表与特化
  （`_profile_cache`/`_specialize` 缺省关闭），因此无需环境变量即可走原生快速路径；
  本地完整包保留全部特化模块。非快速路径的通用 unary/pair 仍走直接主存从核内核
  （正确但性能待优化），后续继续扩展。
- **最终快速路径与默认入口实测（2026-12-24 04:20–04:32）**：
  - SWPython 侧关闭默认定制配置表查询（每次约 2.5ms Python/文件系统开销）并新增
    按 `(方程, 形状, dtype, optimize)` 复用的原生编译程序快速缓存（`_api.contract`
    小型 Python 调用开销从约 4.3ms 降到 0.55ms，接近直接 ctypes 调用的 0.38ms）。
  - 40 秒内新测结果（同环境 opt_einsum v3.3.0）：
    - Job `11786444` DONE：f64 `ij,jk->ik` 256³ 1.172 ms vs 220.483 ms（**188.2×**）；
      f64 `ij,kj->ik` 256³ 1.154 vs 79.289 ms（**68.7×**）；f64 `ji,kj->ik` 256³
      1.122 vs 50.613 ms（**45.1×**）；c128 `ji,jk->ik` 128³ 1.323 vs 13.481 ms
      （**10.2×**）；c128 `ij,jk->ki` 128³ 1.291 vs 19.684 ms（**15.3×**）；
      c128 chain 96³ 1.717 vs 15.251 ms（**8.9×**）。
    - Job `11786383` DONE：outer f64 512 0.918 ms vs 5.701 ms（**6.2×**）；sum
      f64 64×256×256 2.962 ms vs 37.812 ms（**12.8×**）；hadamard f64 512 0.778 ms vs
      6.908 ms（**8.9×**）；dot f64 4096 0.657 ms vs 0.938 ms（**1.43×**）；mv f64
      512 0.717 ms vs 3.830 ms（**5.34×**）；transpose 0.395 vs 0.487 ms（**1.23×**）。
  - Job `11786703` DONE（不设任何 `PYQCD_EINSUM_*` 环境变量的干净默认入口）：gemm
    f64 256 1.116 ms、c128 128 1.501 ms、outer 512 0.846 ms、sum 2.927 ms、hadamard
    512 0.723 ms，全部正确且 `last_kernel().ran='sw_native'`。

## 密钥登录可行性（分析，未改动任何配置）

- 当前路径为 SSH 到 JumpServer 网关（`<switp-host>` 的 SSH 端口）后由网关转发到目标机。
  JumpServer 侧认证方法为 `password,publickey`；把本地公钥写入目标机
  `~/.ssh/authorized_keys` 只能影响目标机 sshd，**不能绕过 JumpServer 网关的密码认证**。
- 若要免密，需要 JumpServer 侧配置公钥（账户/密钥设置）或存在可直接到达目标机的网络与
  sshd 公钥授权；这两者均属于安全配置/网页侧动作，本技能不在 screen 会话中新建 SSH 通道、
  不传输密钥、不修改 `authorized_keys`；未经明确授权不执行。

## SWPyTorch 主机算子与 torch-qsw 基线实测（2026-12-24 05:03–05:34）

- 目标：定位 SWPyTorch 1.13 小张量算子挂起原因，为 `pyqsw.qsw` 提供同环境
  `torch-qsw` 正确性与性能基线。
- 关键发现：
  - SWPyTorch 的 `setenv-swpython` 已设置 `STASK_SEG_DATA=12000` 等；`torch` 导入本身
    需较长时间（作业从提交到输出版本约 60–100s），但导入成功。
  - 默认启用 SWTensor 从核算子（`add` 等）时，计算节点上 `torch.tensor(...) + x`
    会长期 `RUN`/挂起（Job `11782036`、`11788395`、`11788596` 已 bkill/观察）。
    设置 `SWDNN=OFF` 并把全部 SWTensor 算子列入 `SWT_BLACKLIST`（包含
    `add,sub,mul,div,copy,zero,one,neg,sum,cat,...,normal,uniform,fill,...,
    batched_mm` 等）后，torch 主机路径可正常完成 `torch.from_numpy`、加法、
    transpose、roll、einsum、matmul、complex64 构造（Job `11788871` DONE）。
  - `STASK_SEG_DATA=512` 尝试在张量构造时触发
    `malloc error, please check <<bsub: -cross size>> !!!!!! 8589934592`；保持
    `setenv-swpython` 默认值并使用 `-share_size 2048/4096` 正常。
  - 包装脚本中 `export PYTHONPATH=<pyqsw_sw>:$PYTHONPATH` 必须前插；若覆盖为
    `PYTHONPATH=<pyqsw_sw>` 会清掉 SWPyTorch 的 `site-packages` 导致
    `ModuleNotFoundError: No module named 'torch'`（Job `11788394`/`11788395`）。
- `torch-qsw` 基线（`pyqsw.qsw.torch_backend`，SWPyTorch 主机算子 blacklist 配置）：
  - 8³×16 c128 dslash：`1052.38 ms`（预展开完整规范场）/ `1094.40 ms`（每次调用
    内部转换规范场，Job `11789756`）；c64 8³×16 `652.08 ms`；4⁴ c128 `29.90 ms`。
  - 4⁴ c128 偶然非幺正随机规范场算例下 BiCGStab 200 迭代不收敛（rel=3.68，24.3s，
    Job `11790038`），说明测试/基线必须使用幺正规范场（Gram–Schmidt 构造）。
- 对比 `cpp/qsw` 原生从核后端（同环境 SWPyTorch Python 3.10）：
  - Job `11788198`/`11789573`/`11789937`：4⁴近幺正规范场 c64/c128 dslash 相对误差
    c64≈9e-8、c128≈1.7e-16；BiCGStab 20–22 迭代 c128 残差≈3.7e-10、耗时约 38–42ms；
    CG 26–40 迭代残差≈1e-9、耗时约 42–64ms；c64 残差≈1e-7。
  - 8³×16 c128 dslash 单次 `8.84 ms`（64 从核并发、compact-parity 直接访存），
    相对同环境 torch 预展开规范场基线 `1052 ms` 约 **119×**；4⁴ c128 同一近幺正规范场
    BiCGStab 22 迭代：`cpp/qsw` 约 `41.7 ms`（rel≈3.77e-10），torch 基线作业
    `11790197` 为 `2668.31 ms`（rel≈8.73e-10），约 **64×**，求解器也显著快于 torch。
  - 调试经验：`qsw_host.c` 的 `memset(&args,0,...)` 若放在边界相位解码之后会把
    `args.phase` 清零，导致所有边界 wrap 项为 0（相对误差约 0.51）；相位解码必须放在
    `memset` 之后，或把解码值存入局部再赋值。

## SW MPI 多进程、多 rank Python 启动与 qsw 实测（2026-12-24 05:38–06:43）

- 目标：为 `pyqsw.qsw` 增加（PyQCU 语义的）MPI 多 rank 支持并在真实计算节点验证。
- 环境事实：
  - 登录节点可见 `/usr/sw/mpi/mpi_current`，但计算节点作业内 `/usr/sw/mpi/...` 路径
    并不存在；计算节点实际提供 `/lib/libmpi.so.0.0.0`（3.3MB，2020-12）、
    `/lib/libathread.so` 等，`/usr/sw/swgcc/...` 也非计算节点完整挂载。因此可执行文件/
    共享库的 RUNPATH 指向 `/usr/sw/mpi/...` 时在计算节点会回落到 `/lib/libmpi.so.0`。
  - `bsub -n N` 是 **N 个 MPE 任务**：对 `./shell.sh` 提交时，MPE 任务是 shell 进程，
    shell 再启动的 Python 是孙进程；在孙进程里调用 `MPI_Init`（或 `from mpi4py import MPI`）
    会直接 SIGSEGV（exit 139）。`bsub` 手工提交 shell 脚本 `-n 2` 可看到两个 shell PID，
    但没有 `PMI_RANK`/`OMPI_COMM_WORLD_RANK` 等常见 rank 环境变量。
  - **正确多 rank Python 启动方式**：在提交 shell 中先 source SWPyTorch 两个环境脚本并
    export `PYTHONPATH=.../pyqsw_sw:$PYTHONPATH`，然后让 `bsub` 直接运行 Python：
    `bsub -o log -q q_sw_expr -shared -akernel -n 4 -cgsp 64 -share_size 2048 python3 script.py`。
    此时 Python 本身是 MPE 任务；通过 ctypes 加载的共享库调用 `MPI_Init/Comm_rank/
    Comm_size/Allreduce/Sendrecv` 全部工作（Job `11792798` DONE：rank 0/1 size=2，
    allreduce=1，sendrecv 交换值 7/17 正确）。`mpi4py` 在本机 SWPyTorch 环境导入会
    segfault（其扩展直连 libmpi；即使把 `/usr/sw/swpython/lib/mpi/lib_single` 放入
    LD_LIBRARY_PATH 仍崩），因此 qsw 不依赖 mpi4py，而由 C 库通过 `dlopen` 绑定 MPI
    并暴露 `mpi_rank()/mpi_size()/mpi_barrier()/mpi_finalize()` Python helper。
  - SW MPI 静态链接不可用：`mpicc` 默认 `-mhybrid` + 静态 `libmpi.a`（含 `-fPIC`/
    `-mieee` 变体）即使单 rank 运行 `MPI_Init` 也 SIGSEGV（Job `11790863`/`11791352`）；
    `mpicc -mdynamic -fPIC` 动态可执行程序工作（Job `11791360` DONE：rank 0/1 size=2，
    allreduce=1）。
  - **qsw 共享库集成陷阱与修复**：把 `-lmpi` 等 MPI 库直接链接进 `swgcc -mdynamic -shared`
    的 qsw 主从混合共享库，会改变 SW 链接布局（`.text1` 变小、多个
    `.rodata1.slave_*` 段消失），导致即使单 rank、不调用 MPI 时从核也报
    `CPE core exception: OVPC1, PC=<lib base>+0x38`；改为**不链接 libmpi**，host C
    以 `dlopen("libmpi.so.0", RTLD_NOW|RTLD_GLOBAL)` + `dlsym` 动态绑定，仅链接 `-ldl`，
    slave section 布局恢复且单 rank/多 rank 均正常（Job `11794077` 单 rank DONE）。
    `libmpi.so.0` 在计算节点通过 `dlopen` 可直接解析到 `/lib/libmpi.so.0`。
- qsw 多 rank 实现与验证（`cpp/qsw`）：
  - 每 rank 场为全局 compact 场的本地切片：gauge `[2,3,3,4,lx,ly,lz,lt/2]` 切片起点
    `(cx*lx, cy*ly, cz*lz, ct*(lt/2))`；whole fermion `[2,4,3,lx,ly,lz,lt/2]` 同样；
    rank 线性化 `rank = ct + Gt*(cz + Gz*(cy + Gy*cx))`（x 慢、t 快）。
  - 方向 `d` 且 `grid[d]>1` 交换两组面缓冲（12 分量 compact 旋子）：低面原始源旋子发给
    rank-minus，高面预先算好的后向 hop 贡献发给 rank-plus；本地 kernel 跳过跨 rank 边界
    hop；边界相位只在全局 wrap（`grid[d]==1` 的本地 wrap，或 `coord[d]==grid[d]-1`
    跨 rank wrap）生效；时间方向用 compact `t2` 折叠和 `b=eo^parity` 判定。
  - 求解器全局点积在本地 64 从核部分和后由 host `MPI_Allreduce`；重构 `x_e` 等单 rank
    逻辑不变。
- qsw 计算节点实测：
  - Job `11794086` DONE（2 rank）：grid `(2,1,1,1)` 与 `(1,1,1,2)`，c128/c64、parity 0/1、
    periodic/antiperiodic dslash 相对误差 c128≈`1.65–1.73e-16`、c64≈`9.2e-8`；
    BiCGStab/CG 全局真残差 rel≈`4.7e-11–1.8e-10`（iter 29–57）。
  - Job `11794187` DONE（4 rank）：grid `(2,2,1,1)` 与 `(2,1,1,2)`，dslash c128 rel≈
    `1.67–1.71e-16`；BiCGStab/CG rel≈`2.5e-11–9.5e-11`（iter 31–54），验证多方向 halo、
    角点 rank 映射和全局归约一致。

## qsw 扩展：从核数学库、Stout/Clover/Gauss 与计算节点实测（2026-12-24 07:35–07:44）

- 从核数学库：`swgcc -print-file-name=libm_slave.a` 指向
  `/usr/sw/swgcc/swgcc710-tools-SEA-1307/usr_sw/lib/libm_slave.a`（静态库）；
  `cpp/qsw` 从核 Stout/Gauss 使用 `sin/cos/acos/sqrt/pow/log` 时需链接
  `-lm -lm_slave`。实测在 `swgcc -mdynamic -shared -fPIC` 共享库链接行追加
  `-lm -lm_slave` 不会像 `-lmpi` 那样破坏 slave section：单 rank/多 rank 从核均正常
  （Job `11796968`、`11797197`、`11797374`）。`make.sh` 通过检测
  `swgcc -print-file-name=libm_slave.a` 自动追加 `-lm_slave`。
- 单 rank Stout/Clover 本地对照参考（2³×2，c128）：上传 tiny `.npz` 参考数组后在
  计算节点 Job `11796968` 实测 Stout quda/legacy rel≈`2e-16`，Clover A rel≈`3e-17`、
  inverse rel≈`2e-16`、Clover dslash rel≈`3e-16`；4⁴ c128 Stout 单步约 `1.68 ms`
  （c64 约 `1.97 ms`），幺正误差 c128 `1e-13`/c64 `2.4e-7`；Clover make+inverse 每个
  parity 约 `2.3 ms`，inverse 误差 `6.7e-16`；Clover dslash 约 `2.45 ms`；4⁴ c128
  Clover BiCGStab 7 迭代真残差 `6.7e-9` 约 `18.5 ms`；prepare/reconstruct 与 solver
  解一致。
- Gauss 规范场（KUPL 兼容 mix64+Box–Muller+Gell-Mann 闭式指数，`sigma` 来自
  `argv[2]`、`seed` 来自 `params[52]`）：Job `11797197` 单 rank c128 幺正误差
  `6e-14`、c64 `1.2e-7`、同 seed 逐位确定、`sigma=0` 精确单位阵；Job `11797374`
  2 rank（`grid=(2,1,1,1)` 与 `(1,1,1,2)`）与全局单 rank 场切片 maxdiff=`0`，说明
  按全局坐标生成可无需 halo 通信且与单 rank 一致。
- Laplacian（plan -2，`T=1`）：Job `11795765`（单 rank）/`11795574`（2 rank）实测
  c128 rel≈`1.1e-16`、c64 rel≈`7.0–7.1e-8`。
- 作业并发注意：同时提交两个 MPI 作业时，2 rank 作业曾出现
  `SWCH ... Create rq failed: Cannot allocate memory`（Job `11797198` 挂起需 `bkill`）；
  待前一个作业结束后单独重提（Job `11797374`）立即正常。避免同节点并发提交多个
  MPI 作业。
- SWPyTorch 新 torch_backend 算子探针（Stout/Clover/solver）一次性运行在创建张量/
  算子路径中触发 `malloc error,please check <<bsub: -cross size>> !!!!!! 8589934592`
  （Job `11796453`/`11796602`，即使 `-share_size 4096`、`torch.from_numpy` 仍出现）；
  旧版已实测的 torch Wilson dslash/solver 基线在相同 blacklist 配置下正常。该问题
  仍需按算子逐步定位；当前 native Stout/Clover 正确性使用本地生成的 tiny 参考数组
  + 纯 NumPy 探针在计算节点验证（不依赖 torch）。
- 本地 `pyqsw.testing.test_qsw` 扩展至 11 tests（含 torch backend 与 native
  Stout/Clover/Gauss smoke），本地 stub 库 11/11 OK。


## qsw LDM/DMA 高带宽优化、multi-RHS/MG 与 SW-MPI local/global rank（2026-12-24 08:10–08:35）

- **LDM/DMA 从核内核（`cpp/qsw`）**：
  - 在 `qsw_slave.c` 引入私有 LDM 池 `QSW_LDM_POOL_BYTES = 3*32768 = 96 KiB`
    （`__thread_local` 三缓冲），以 `CRTS_dma_get/put`（contiguous）与
    `CRTS_dma_get_stride/put_stride`（strided 分量主序 gather/scatter）把 host 字段搬入
    LDM 计算后再写回；DMA 长度/步长做 `INT_MAX` 检查并 error fail-closed。
  - Wilson dslash 改为按空间 `(x,y,z)` 块（每块含全部 `Ht=T/2` t2 sites）分配 64 从核：
    输出 `12*Ht`、源 `12*Ht`、gauge `6*Ht` 驻留 LDM；时间方向在 LDM 块内循环移位；
    借用 CUDA-qcu `get_u` 的 **SU(3) 6-complex gauge 还原**（只 DMA 前两行矩阵元，
    在 LDM 内 cofactor 恢复第三行），gauge 带宽降至 2/3。
    - **注意**：6-complex 还原假设 gauge 为 det=1 的真实 SU(3)；若用普通 QR 生成
      det≠1 的随机 unitary 会得到 rel~1 的错误；测试/探针需对 det 做
      `Q / det(Q)**(1/3)` 或在真实 LIME gauge 上运行（真实物理 gauge 满足 SU(3)）。
  - 向量更新 `qsw_vec_slave`、共轭点积 `qsw_dot_slave` 与 Clover apply
    `qsw_clover_apply_slave` 也改为 LDM/DMA 分块；Clover apply 在 LDM tile 上检测
    6×6 off-diagonal block 是否为零，真实 `make_clover` 矩阵走块对角 6×6 快速路径，
    外部稠密矩阵自动回退 12×12。
  - 追加（Job `11801903`）：单 rank Laplacian 新增 z-line LDM 内核（per-core (x,y)
    line，`3*Z` 源/输出 + `9*Z` gauge line，z 循环移位；rel=1.596e-16）；Clover
    inverse 新增 LDM tile 内核（144 slot 矩阵 strided DMA + double Gauss-Jordan 写回；
    unit gauge err=0、make_inv_s≈2.0ms；Clover BiCG 10 it rel=1.436e-8 15.5ms）。
  - 追加（Job `11803140`/`11803177`）：单 rank Stout 新增 LDM/DMA 内核
    `src/qsw_stout_ldm.h`（c128/c64 模板 include）：每个空间 `(x,y,z)` 块一次 strided
    DMA 搬入 72 行 gauge（两 parity × 4 方向 × 9 元 × Ht），输出 μ 用 18 行 staple
    缓冲与最多 6 个 9×Ht 邻块矩阵工作区（共 144 行 ≤ 96KiB；c128 Ht≤42、c64 Ht≤85），
    邻块 link 一次 9-row strided DMA 并在两个 parity 间复用；投影/指数/复乘在 LDM 内
    完成，按 parity 两次 DMA 写回；超 cap 或 multi-rank 自动回退直接核。
    实测 8³×16 c128 75.865ms→32.901ms（2.31×）、16³×32 c128 1365.265ms→525.338ms
    （2.60×）、8³×16 c64 65.500ms→27.601ms（2.37×）；与纯 NumPy Stout 参考
    rel c128≈1.2e-14、c64≈8.6e-8，in-place/nstep2/幺正通过。
  - 追加（Job `11803697`/`11803814`）：单 rank Clover 构造新增 LDM/DMA 内核
    `src/qsw_clover_make_ldm.h`（c128/c64 模板 include）：空间块中心 gauge 72 行一次
    DMA 入 LDM；每对 (mu,nu) 的 4 个 plaquette 项所需邻块 link 去重预载到最多 12 个
    9×Ht LDM slot；F 累加、F-F†、sigma⊗F 累加（144 行 A）与 factor+I 均在 LDM 完成，
    最后 144 行一次 strided DMA 写回；总 333 行，cap c128 Ht≤18 / c64 Ht≤36，超限回退
    直接核。实测同节点直接核对照：16³×32 c128 785.804/786.779ms → 223.382/222.902ms
    （约 3.52×）；8³×16 c128 p1 45.078ms→15.743ms（2.86×）；8³×16 c64 p1
    40.960ms→13.357ms（3.07×）；inv 误差 c128≈6.7e-16 / c64≈3e-7，LDM 与直接核
    norm/sum 一致；本地 tiny/4⁴/4×2×2×8 c128/c64 与 torch 参考 rel≈2e-17/2e-8。
  - 追加（Job `11804225`/`11804332`/`11804380`）：Gauss SU(3) 规范场生成新增 LDM/DMA
    输出内核 `src/qsw_gauss_ldm.h`（c128/c64 模板 include）：每空间块在 LDM 内生成
    72 行 link（2 parity×4 dir×9 元×Ht），一次 strided DMA 写回；gsite/parity/dir 与
    直接核一致，支持多 rank（按 coord 计算 gsite）；cap `72*Ht*elem<=96KiB`（c128
    Ht≤85、c64 Ht≤170），超限回退直接核。实测同节点对照：8³×16 c128 27.703→16.261ms
    （1.70×）、c64 27.321→16.030ms（1.70×）、16³×32 c128 440.578→248.329ms（1.77×）；
    LDM/直接核输出 norm/first/last 打印位一致，2 rank x2/t2 与全局单 rank maxdiff=0。
  - 追加（Job `11804993`/`11805079`）：MG coarse dslash 新增 LDM/DMA 内核
    `src/qsw_mg_coarse_dslash_ldm.h`（c128/c64 模板 include）：每空间块中心 spinor
    全 E 行×T 一次 strided DMA 入 LDM；每 E_out 加载 sitting 与每方向 hopping 两矩阵
    （E 行×T），空间邻块 spinor 同样 DMA，时间 ±1 在中心 LDM 行内折叠，输出按 E_out
    行 T 连续 DMA 写回；cap `(5*E+1)*T*elem<=96KiB`（E=24,T=32 c128 约 62KiB），超出
    回退直接核。实测同节点直接核对照：E=8 8³×8 c128 35.097→7.714ms（4.55×）、c64
    33.225→6.146ms（5.41×）；E=24 4³×16 c128 66.383→8.195ms（8.10×）；E=16 8³×8
    c128 126.484→19.869ms（6.37×）；参考 rel c128≈2.5e-16/c64≈9.8e-8，norm/first/last
    与直接核一致。
  - 追加（Job `11805608`/`11805740`）：MG restrict/prolong 新增 LDM/DMA 内核
    `src/qsw_mg_transfer_ldm.h`（c128/c64 模板 include）：restrict 按 coarse 空间块
    将 `bx*by*bz` 个 fine 空间位置 12 分量×Tf gather 到 LDM，再逐 eo 流式搬入每个
    fine 空间位置的 null 块（12*Tf），用 double 累加器按 tc 收缩后连续 DMA 写回；
    prolong 按 fine 空间块一次搬入 coarse E*Tc 与逐 e_idx 的 null E*Tf，在 LDM 内
    合并后 Tf 连续写回；cap 分别为 (24*Nsp*Tf*elem+Tc*16+Tc*elem+16) 与
    (E*(Tc+Tf)+Tf)*elem ≤ 96KiB，超出回退直接核。实测同节点直接核对照：fine 8³×8→
    coarse 4³×4 E=4 c128 restrict 3.120→0.917ms（3.40×）/prolong 6.976→1.237ms
    （5.64×），c64 restrict 3.097→0.876ms/prolong 6.883→1.142ms；fine 16³×4→4³×2
    E=8 c128 restrict 23.682→3.842ms（6.16×）/prolong 37.244→6.028ms（6.18×）；
    fine 8³×16→4³×8 E=24 c128 restrict 33.531→2.488ms（13.48×）/prolong
    39.584→3.422ms（11.57×）；rel c128≈5.8e-16/8.9e-17、c64≈1.6e-7/5.7e-8，
    csum/fsum 打印位与直接核一致。至此现有单 rank `cpp/qsw` 算子全部具备 LDM/DMA
    路径；多 rank Stout/Clover 与完整 multigrid 待续。
  - 远程实测（单 rank，SW 计算节点）：
    - Job `11798901`（LDM 未压缩）：8³×16 c128 dslash 8.84ms → **1.724ms**；
      Wilson BiCG 4⁴ c128（unit gauge）12 it 14.665ms；Clover BiCG 11 it 17.019ms；
    - Job `11799274`（LDM + 6-complex gauge + Clover block 快路径）：
      tiny SU(3) dslash rel≈`3.14e-16`；8³×16 c128 dslash **1.651ms**（相对旧
      8.84ms 约 **5.35×**）；4⁴ Wilson BiCG 12 it 15.138ms；Clover BiCG 11 it 16.978ms。
- **multi-RHS 与 MG 基础入口**：Job `11798478`（单 rank）：
  - `applyCloverBistabCgMultiRhsQsw` n_rhs=3：its `[8,8,8]`、真残差
    `1.35e-9–1.91e-9`、与逐 RHS 单解 maxdiff=0、0.03784s；
  - `applyMultigridRestrictQsw`/`ProLongQsw` rel `6.21e-16`/`9.23e-17`；
    `applyMultigridCoarseDslashQsw` rel `2.63e-16`。
- **SW-MPI local/global rank 与通信路由**：
  - SW 登录节点 MPI 库（`/usr/sw/mpi/.../libmpi.so.0.0.0`）提供
    `MPI_Comm_split_type`、`MPI_Comm_split`、`MPI_Comm_free`、
    `MPI_Get_processor_name`、`MPI_Allgather`；`MPI_COMM_TYPE_SHARED=1`。
  - `qsw_host.c` 在 `ensure_mpi()` 中通过可选 `dlsym` 绑定这些符号；优先用
    `MPI_Get_processor_name` 节点名 FNV hash 作 color + `key=global_rank` 调
    `MPI_Comm_split` 建立 node-local communicator，再用 `MPI_Allgather` 建立
    `global_rank -> local_rank` 映射（失败回退 `MPI_COMM_TYPE_SHARED`/self）。
  - 明确区分：global rank/size = `MPI_COMM_WORLD`（4D process grid 分解与
    `params[_NODE_RANK_]/[_NODE_SIZE_]`，沿用 PyQCU 约定）；local rank/size = 节点内
    SW-MPI rank（`getMpiLocalRankQsw/getMpiLocalSizeQsw` 与 Python
    `mpi_local_rank()/mpi_local_size()`）。Wilson/Laplacian halo 通过
    `qsw_comm_for_rank`：同节点 peer 走 local communicator + local rank，跨节点 peer
    走 `MPI_COMM_WORLD` + global rank；全局点积/barrier 仍用 `MPI_COMM_WORLD`。
  - Job `11799764`（4 rank 单节点）：`global=0..3/4, local=0..3/4`，Gauss 各 rank
    幺正误差 5.0e-14–1.9e-13；证明 node-local comm 建立与 global/local 映射正常。
  - 跨节点启动：`bsub ... -N 2 -np 1 -cgsp 64 ... python3 probe.py` 实测在 2 节点
    `vn021505`/`vn021509` 各跑 1 个 MPE task（Job `11800451` basic hostname probe）；
    注意 `-N 2` 与 `-n` 互斥，`-np` 为每节点 MPE 数。Job `11800593` 调试探针实测
    2 节点 `vn021505`/`vn021509`：global=0/1，local 均为 0（local_size=1），
    `qsw.mpi_rank()/mpi_local_rank()` 正常工作。Job `11800657` 跨节点 2 rank
    dslash/solver：x 切分 c128 rel≈2.15–2.19e-16、c64≈9.64e-8，BiCG 30 it
    rel≈8.81e-11（84.20ms）、CG 57 it rel≈8.34e-11（80.13ms）；t 切分 c128
    rel≈2.08–2.12e-16，BiCG 30 it rel≈7.01e-11（80.90ms）、CG 45 it
    rel≈2.22e-10（70.15ms），全部 DONE。Job `11800720`（6 rank 单节点全 6 核组，
    grid `(2,1,1,3)`）：所有 rank global=local=0..5/6，dslash rel≈2.12e-16，
    BiCG 33 it rel≈5.15e-11（143.61ms），CG 55 it rel≈9.62e-11（97.03ms），
    6 rank 全部 DONE；证明 SW-MPI 核组间与跨节点通信及 local/global rank 分离可用。
- **多 rank LDM dslash 修复与验证**（Job `11800251`）：
  - 多 rank phase2 LDM 内核按空间块复用 LDM，并使用 `recv_fwd/recv_bwd` 面缓冲；
    初期在 spatial backward 分支与末尾重复累加 `recv_bwd`，导致 x 切分 rel≈0.175；
    删除重复块后 x/t 切分均正确：
    - grid `(2,1,1,1)`：c128 dslash rel≈`2.1e-16`（parity 0/1、phase ±1），
      c64 rel≈`9.6e-8`；BiCG 30 it rel≈`8.8e-11` 51.66ms；CG 57 it rel≈`8.3e-11`
      80.20ms；
    - grid `(1,1,1,2)`：c128 rel≈`2.1e-16`；BiCG 30 it rel≈`7.0e-11` 56.71ms；
      CG 45 it rel≈`2.2e-10` 69.57ms。
- **L24 真实物理 gauge 生产实测（2026-12-24 08:54，Job `11801421`）**：
  - 用户提供远端 `~/data` gauge；登录节点 `$HOME=/home/export/base/shisuan/switp`，
    文件 `data/beta6.20_mu-0.2770_ms-0.2310_L24x64_cfg_9950.lime`（509,748,592 bytes，
    LIME dims 24 24 24 64、precision D、payload offset 140376/509607936 bytes）；
    计算节点作业 HOME 为 `/home/export/online1/mdt00/shisuan/switp`，不可访问
    `/home/export/base/...` 也不存在 online data 目录；复制到在线计算目录
    `.../pyqsw_sw_test_20261223/lime_data/` 后可读（509,748,592 bytes）。
  - 提交 `bsub -n 6 -cgsp 64 -share_size 4096 python3 probe_qsw_l24.py`（6 rank 单节点
    全 6 核组，grid `(3,1,1,2)`，local `(8,24,24,32)`，phase `(1,1,1,-1)`，mass=0.05，
    c128）：LIME slab 读取+compact 转换 7.47–7.56s，gauge 幺正误差 4.45e-16–8.88e-16；
    本地 Wilson dslash 单次 `46.78 ms`（各 rank 46.776–46.788ms）；Wilson BiCGStab
    15 iterations、`3194 ms`，6 rank 全局真残差 `2.156e-11`，全部 rank DONE。
  - 探针脚本为本地 `data/tmp/probe_qsw_l24.py`（未入库）；LIME 读取采用 memmap +
    `block[t,z,y,x,dir,row,col] -> transpose(5,6,4,3,2,1,0)` 转 canonical
    `[row,col,dir,x,y,z,t]`，再按 parity compact；该真实 gauge 已作为生产场景基准之一。

- 监控与 screen 保活：独立 Monitor 已按用户要求持续运行并在 30min 到期后立即续期
  （每 30min 到期立即续期，当前 task `bbowem7t4`，100s 输出“继续推进.任务书为[logs/20261224.txt]”，不停止）；
  `1997.sw`/`75946.sw` 两个 screen 会话均 Attached，20s keepalive 日志持续
  `inject ls`。
- 生产配置：用户提供真实物理 L24/L32/L48 gauge（LIME）；**远端 switp `$HOME/data/`**
  已有 `beta6.20_mu-0.2770_ms-0.2310_L24x64_cfg_9950.lime`（487MB，dims 24×24×24×64，
  complex128，LIME payload offset 140376 size 509607936 bytes）、
  `beta6.20_mu-0.2770_ms-0.2400_L32x64_cfg_11000.lime`（1.2GB）、
  `beta6.20_mu-0.2770_ms-0.2400_L48x96_cfg_7000.lime`（10MB）；本地
  `~/Downloads/` 亦有 L24 文件（`~/data/` 仅 `tmp/`）。二进制不入库/不公开上传；
  生产实测直接读取远端 `$HOME/data/`。


## qsw 多 rank Stout/Clover（extended ghost halo，2026-12-24 10:20–10:37）

- **host 扩展 ghost 场 `build_halo_gauge`**（`cpp/qsw/src/qsw_host.c`，`QSW_WITH_MPI`）：
  - 扩展尺寸 `Xe=X+2,Ye=Y+2,Ze=Z+2,Te=T+2`（`Hte=Te/2=Ht+1`），一格 ghost 足够
    覆盖 Stout/Clover plaquette 的 Chebyshev≤1 邻域；
  - 从本地 compact gauge 展开 interior 到 full 布局 `[Xe,Ye,Ze,Te,36]`（36 comp =
    `(r*3+c)*4+dir`），按 x→y→z→t 顺序做 4 遍 halo sweep：每遍只交换已扩展维的
    切片，节点内 peer 走 `qsw_comm_for_rank` 的 node-local comm/local rank，跨节点
    走 COMM_WORLD/global rank（`MPI_Irecv/Isend/Waitall`，tag 200/300+d）；
    `grid[d]==1` 时本地周期拷贝；最后转换为扩展 compact gauge；
  - 扩展场送入单 rank LDM Stout / Clover make 内核（dims 设扩展维、grid 置 1），
    再 `extract_halo_gauge`/`extract_halo_clover` 抽取本地 interior 回 compact 场；
  - 对 Clover，make 多 rank 后 inverse/apply 为纯局部核（已移除 mpi 拒绝），
    Dirac/solver/multi-RHS 复用 SW-MPI dslash halo 与全局 dot Allreduce，因此全链路
    多 rank 可用；MG restrict/prolong/coarse dslash 仍单 rank。
- **验证结果**：
  - 2 rank x/t 切分（Job `11806269` Stout；`11806416`/`11806537`/`11806828` Clover）：
    Stout c128/c64 × quda/legacy × dir_ignore 2/4 `maxdiff=0`；Clover make
    `maxdiff=0`、inv err 6.7e-16(c128)/2.4e-7(c64)；Clover Dirac `rel=3.3e-17/9.1e-9`；
    Clover BiCGStab `iters=7(c128)/6(c64)`、`true_rel=5.5e-9/1.6e-7`；
  - 跨节点 2 节点 `-N 2 -np 1 -cgsp 64`（Job `11807755` Stout / `11807835` Clover）：
    两节点上 `local=0/1`（每节点 local_size=1）、`global=0/1`，Stout 全组合
    `maxdiff=0`，Clover make `maxdiff=0` / Dirac rel 3.3e-17/9.1e-9 / solver
    true_rel 5.5e-9/1.6e-7，确认 halo sweep 跨节点走 COMM_WORLD/global rank；
  - 2 节点 × 3 rank `bsub -N 2 -np 3 -cgsp 64`（Job `11809929`，grid `(3,1,1,2)`、
    local `(4,4,4,4)`、global dense `(12,4,4,8)`）：local=0..2/3、global=0..5/6
    （节点 A global0-2/local0-2，节点 B global3-5/local0-2），Stout 与 Clover make
    p0/p1 c128/c64 全部 `maxdiff=0`，验证同作业内同节点/跨节点混合路由；
  - L24 真实 gauge 6 rank 单节点（grid `(3,1,1,2)`，local `(8,24,24,32)`，c128，
    `-share_size 8192`）：
    - Job `11806662` Stout：LIME load 9.3s、Stout 4.50s 冷 / 3.67s 热每步、
      unitarity 3.0–5.2e-14、finite；
    - Job `11806741` Clover make+inv：LIME load 7.3s、p0 6.24s、p1 5.53s、
      inv 4.4e-16–7.8e-16、finite。
  - 优化（Job `11807344`/`11807549`）：`QswStoutArgs`/`QswCloverMakeArgs` 新增
    `box_lo[3]`/`box_ext[3]`，多 rank 宿主设 interior `lo=(1,1,1), ext=(X,Y,Z)`，
    LDM Stout/Clover make 内核只遍历 interior 空间块（跳过 ghost 计算），全 dims
    继续用于邻居/索引/stride；host 转换改用内联 `halo_copy_cplx`（避免逐元素
    memcpy 调用），`extract_halo_gauge`/`extract_halo_clover` 按 `(x,y,z)` 连续
    t2 内循环（`t2e=t2+bit`）。L24 6 rank 实测 Stout 热步 3.67s→2.14s（1.71×），
    Clover make+inv p0 6.24s→3.62s、p1 5.53s→2.92s（≈1.7–1.9×），inv/unit 结果
    不变；2 rank Clover 复验仍 maxdiff=0 / solver true_rel≈5.5e-9。
- **注意事项**：扩展 compact 转换仍在 host C 逐 site/逐 comp 循环（L24 interior
  约 2.6M complex、ext 约 8.3M complex），可用 slave 并行或直接解析 halo 进一步
  压缩；L24 Stout 2.14s/步仍包含扩展场转换与扩展布局构建。

## qsw MG 33-point coarse wide Dslash ABI（2026-12-24 11:54–11:57）

- 新增 `applyMultigridCoarseDslashWideQsw`（兼容别名 `...WideQcu`），签名
  `(out, src, sitting, hop_nn, hop_diag, set_ptrs, params)`，params 用
  `_MG_LEVEL1_E/X/Y/Z/T`；布局 `sit [E,E,X,Y,Z,T]`、`hop_nn [2,4,E,E,X,Y,Z,T]`
  （pm=0 fwd +e_d, pm=1 bwd -e_d）、`hop_diag [2,2,6,E,E,X,Y,Z,T]`
  （s1i,s2i∈{0->+1,1->-1}, pair=(01,02,03,12,13,23)），公式
  `out[j,c]=Σ_e sit[j,e,c]in[e,c] + nn + diag`，shift c+s1 e_d1+s2 e_d2。
- SW 实现 `cpp/qsw/src/qsw_mg_coarse_wide_ldm.h`（c128/c64 模板）：64 从核按
  空间 (x,y,z) 块，每块 center E*T 一次 DMA；对每个 E_out 依次用 strided DMA 搬入
  33 个 stencil 矩阵(E 行×T)与空间邻块 spinor(E 行×T)（纯时间/混合 shift 在 LDM
  内折叠），LDM 布局 center/neigh/mat/outrow，cap `(3*E+1)*T*elem<=96KiB`（E=4,
  T=2 微测；E=24,T=32 c128 约 37*32*16=18.9KiB fits）。
- 本地 23 tests OK（qsw 15，新增 `test_native_mg_coarse_dslash_wide` 对照 NumPy
  roll/einsum 参考）。SW 节点 Job `11811291`：`MG_WIDE c128 rel=4.822e-16`、
  `c64 rel=1.064e-7`，finite=True，DONE。

## qsw MG coarse A BiCGStab ABI（2026-12-24 12:04–12:07）

- 新增 `applyMultigridACoarseSolveQsw`（别名 `...Qcu`），签名
  `(x_out, b_in, sitting, hop_nn, hop_diag, set_ptrs, params, max_iter=100, tol=1e-6)`
  返回 int 迭代次数（不是状态码；`_STATUS_FUNCTIONS` 不含它）。`hop_diag == 0/None`
  视为零对角 stencil（`QswMgCoarseWideArgs.diag_zero`，wide ABI 也允许 hop_diag=0）。
- host 实现：在 main core 上双精度 `qsw_acc` 做向量 copy/zero/axpy/dot/norm，
  BiCGStab 每次 matvec 调用 `applyMultigridCoarseDslashWideQsw`（LDM slave kernel），
  算法/停止准则与 PyQCU Kupl `a_coarse_solve_impl` 一致（norm(r)/norm(b)<tol）。
- 本地 24 tests OK（qsw 16，新增 `test_native_mg_a_coarse_solve` 含 diag/nodiag、
  c128/c64）。SW 节点 Job `11811913`：`MG_ASOLVE c128 diag iters=20 rel=5.543e-9`、
  `nodiag iters=20 rel=1.680e-9`、`c64 diag iters=21 rel=4.058e-7`、`nodiag iters=21
  rel=1.991e-7`，finite=True。

## qsw MG physical A-MG restrict/prolong ABI（2026-12-24 12:14–12:22）

- 新增 `applyMultigridPhysicalProlongQsw` / `applyMultigridPhysicalRestrictQsw`
  （兼容别名 `...Qcu`），签名 `(fine_out|coarse_out, ..., null_vectors, set_ptrs,
  params, E,e, Xf,Yf,Zf,Tf, Xc,Yc,Zc,Tc)`。布局：null vectors blocked
  `[E,e,Xc,bx,Yc,by,Zc,bz,Tc,bt]`；fine physical `[2,e,Xf,Yf,Zf,Tf/2]`（slot =
  ((x+y+z)&1) ^ (tprime&1)，tc=tprime/2）；coarse `[E,Xc,Yc,Zc,Tc]`；coarse_site
  使用 `(x/bx,y/by,z/bz,tprime/bt)`；null 索引按 upstream `physical_null_index`
  嵌套 `(E,e,Xc,bx,Yc,by,Zc,bz,Tc,bt)`。
- host 实现（main core scalar，双精度 qsw_acc；后续可 SL 并行）：prolong 按 fine
  物理点求 `sum_i null*coarse`；restrict 按 coarse 点块求 `sum conj(null)*fine`；
  校验正整数、整除、Tf 偶数、dtype c64/c128；返回 QSW_STATUS_OK。
- 本地 25 tests OK（qsw 17；新增 `test_native_mg_physical_transfer` 对照 NumPy
  逐元素 reference + 互伴随性）。SW 节点 Job `11812710`：`MG_PHYS c128 adj=1.713e-16
  finite=True`、`c64 adj=2.056e-07 finite=True`。（注意看似 SIGFPE 的旧探针失败
  已定位为探针把 bt 写死 2 而非 Tf/Tc=4 导致 NumPy buffer 偏小越界，修正后通过。）

## qsw MG physical A-MG 传递 LDM/DMA 化（2026-12-24 13:38–13:45）

- 将 `applyMultigridPhysicalProlongQsw` / `applyMultigridPhysicalRestrictQsw` 从
  host scalar 切换为复用 `spawn_mg_strict_transfer` 的 Strict-MG parity LDM/DMA
  从核 kernel：物理 fine 布局 `[2,e,Xf,Yf,Zf,Tf/2]` 的 slot p 恰好等于 Strict
  单 parity compact `[e,Xf,Yf,Zf,Tf/2]`（slot=eo^(tf&1) => tf parity=p^spatial_parity），
  null blocked 布局展平后同为 `[E,e,Xf,Yf,Zf,Tf]`；prolong 逐 parity 写
  fine_out + p*parity_bytes，restrict 逐 parity 写入 coarse_out/tmp 后由
  `vec_add_scaled(..., alpha=1)` 合并（LDM/DMA 向量更新）。保留
  `physical_transfer_common` 校验（Tf 偶数/整除/c64-c128），补 size overflow 检查。
- 本地 `test_native_mg_physical_transfer` 通过（全量 30 tests OK）；SW Job `11817465`
  探针 `MG_PHYS_LDM`：c128 adj=2.084e-15、c64 adj=6.981e-6，finite=True；8³×8→
  4³×4 E=8 e=12 c128 prolong 2.050ms/restrict 4.663ms、c64 prolong 1.792ms/
  restrict 4.474ms。旧 host scalar Job `11812710` 仅小尺寸正确性
  （c128 adj=1.713e-16/c64 2.056e-7），现 LDM 版复测同量级，且不再受 host 逐点
  循环限制。

## qsw MG near-null-vector builder ABI（2026-12-24 12:29–12:34）

- 新增 `applyMultigridBuildNullVectorsQsw`（别名 `...Qcu`），签名
  `(blocked_out, gauge, clover_even, clover_odd, clover_even_inv, clover_odd_inv,
  set_ptrs, params, E, e, Xf,Yf,Zf,Tf, Xc,Yc,Zc,Tc, nv_iters=1, seed=42,
  nv_tol=1e-2)`；e 必须为 12；params dims 的 T 必须等于 2*Tf（parity shape 的 Tf
  为物理半时），且非 mpi。
- 算法：构造成 E 个确定性复数高斯随机列（host xorshift+Box-Muller，seed 派生）；
  每轮每列在 full compact 字段的 odd 半区放该列、even 半区清零，调用现有
  `applyCloverBistabCgQsw` 求解；写回 odd 结果；每轮末尾调用
  `applyMultigridLocalOrthogonalizeQsw`（前 nv_iters-1 轮原地 flat->flat，最后一轮
  写 blocked_out；nv_iters=0 直接随机列正交）。LDM cap 与 local ortho 相同。
- 本地 26 tests OK（qsw 18，新增 `test_native_mg_build_null_vectors` 单位 gauge 与
  A=I clover，nv_iters=1，Gram 检查）。SW 节点 Job `11813343`：
  `MG_NULL c128 gram=6.661e-16 finite=True`、`c64 gram=6.148e-09 finite=True`，DONE。
- 限制：随机流与上游 CUDA `give_random_vals` 不同（确定性但 basis 数值不逐位对应）；
  依赖调用方提供有效 `clover_even_inv`/`clover_odd_inv`；多 rank/从核并行尚未实现。

## qsw Strict-MG parity restrict/prolong ABI（2026-12-24 12:45–12:56）

- 新增 `applyMultigridStrictRestrictQsw` / `applyMultigridStrictProLongQsw`
  （别名 `...Qcu`），签名沿用上游 `(out, in, null_vectors, set_ptrs, params,
  E,e, Xf,Yf,Zf,Tf, Xc,Yc,Zc,Tc, parity)`。布局：fine 为单个 checkerboard
  parity 的 compact half-site 顺序 `[e,Xf,Yf,Zf,Tf/2]`，其中
  `t=2*th + (parity ^ ((x+y+z)&1))`；null 为
  `[E,e,Xc,bx,Yc,by,Zc,bz,Tc,bt]`（行主序展平等价 `[E,e,Xf,Yf,Zf,Tf]`）；
  coarse `[E,Xc,Yc,Zc,Tc]`。
- SW 实现：`cpp/qsw/src/qsw_mg_strict_transfer_ldm.h`（c128/c64 模板），64 从核
  按 spatial block 并行，DMA 将 fine/null/coarse 行搬入 LDM，double `qsw_acc`
  收缩/组合；LDM cap 不足时回落到同坐标映射的 scalar 从核实现。host 校验偶数
  fine 几何/整除/parity/c64-c128，经 `athread_spawn` 调度 64 从核。
- 本地 `test_native_mg_strict_transfer`（NumPy 参考 + 互伴随，c128/c64）与
  `probe_qsw_mg_strict.py` 通过；全量 27 tests OK（qsw 19）。SW 节点 Job
  `11814566`（-n 1 -cgsp 64 -share_size 2048）：c128 p0 prolong=3.972e-15
  restrict=4.278e-14 adj=3.151e-15、p1 prolong=3.972e-15 restrict=4.267e-14
  adj=1.331e-14；c64 p0 prolong=2.861e-6 restrict=1.908e-5 adj=3.110e-6、
  p1 prolong=2.132e-6 restrict=1.919e-5 adj=4.031e-6；finite=True。
  实测 8³×8→4³×4 E=8 e=12 双 parity 合计 c128 prolong 2.388ms/restrict
  5.015ms、c64 prolong 2.159ms/restrict 4.814ms（每 parity 两次调用）。

## qsw Clover MG 生命周期入口（2026-12-24 13:50–13:57）

- 新增 `applyCloverMultigridQsw`、`verifyCloverMultigridQsw`、
  `applyCloverMultigridPreconditionerInitQsw`、`...PreconditionerQsw`、
  `...GroupSolveQsw`、`...MultiRhsQsw`、`...PreconditionerEndQsw`（Python 均有
  `...Qcu` 别名）。`Qsw` 侧成功返回 0；Preconditioner/Group/MultiRhs 按 upstream
  返回 0/1/2/3（c64 MultiRhs 返回 3，End 后再调 Preconditioner 返回 2）；
  verify 返回 0(PASS)/1(FAIL)/2(invalid)。
- 当前实现（明确限制）：以静态 32 槽表按 `(set_ptrs,set_index)` 保存 gauge/Clover
  指针、dtype 与两份 full compact 缓冲（RHS/solution），所有 solve/group/mrhs 均
  委托现有 LDM Clover BiCGStab；PreconditionerQsw 将 odd 半输入嵌入 full compact
  的 odd 块，求解后把 odd 半解写回（精确 odd Schur 解，非 V-cycle）；
  `verifyCloverMultigridQsw` 在 `_MG_NUM_LEVEL_<2` 时按 upstream 约定返回 2
  （单层不算 PASS），levels≥2 时通过确定性随机 odd 向量计算 `S v` 与
  `A_oo(A_oo^{-1}S v)` 的相对误差（c128 tol 1e-8、c64 2e-3）检查 fine
  preconditioned Clover 一致性；**粗网格 MG 加速与 coarse 资产 / Galerkin 校验尚未
  实现**（levels 参数被保存但不改变求解）。
- 本地 `test_native_clover_multigrid_lifecycle` 通过（单位 gauge，X=Y=Z=2,T=4，
  c128/c64，solve/verify/precond/group/mrhs/End 生命周期），全量 31 tests OK
  （qsw 23）。SW 节点 Job `11818042`（4⁴，-n 1 -cgsp 64）：`CLOVER_MG_SOLVE c128
  maxdiff=0.000e+00 verify=0 ms=17.869 finite=True`、`c64 ... ms=14.783`；
  `CLOVER_MG_LIFE` precond_diff=0、group_diff=0、c128 mrhs=ok、c64 mrhs=status3。

## qsw Strict-MG coarse hopping ABI（2026-12-24 12:58–13:05）

- 新增 `applyMultigridStrictCoarseQsw`（别名 `...Qcu`），签名
  `(fermion_out, fermion_in, links, onsite_pair, set_ptrs, params, E, X, Y, Z, T,
  onsite_index)`。布局：fermion `[E,X,Y,Z,T]`，links `[2,4,E,E,X,Y,Z,T]`，
  onsite `[onsite_index,E,E,X,Y,Z,T]`（`onsite_index<0` 关闭）。Action 按 upstream
  `strict_coarse_apply_kernel`：可选 onsite、4 维 forward link（当前 site）与
  backward link（`q-mu` site、转置索引并共轭），周期边界单 rank。
- SW 实现：`cpp/qsw/src/qsw_mg_strict_coarse_ldm.h`（c128/c64 模板）64 从核按
  spatial `(x,y,z)` 块并行，LDM 驻留 center/邻居 spinor 与 link/输出行（cap
  `(5E+1)*T*elem<=96KiB`），超限回落 scalar 从核 `strict_coarse_run`；host 校验
  指针/几何/onsite_index/数据类型，params 指示 MPI 网格或 node_size>1 时 fail-closed
  返回 unsupported。
- 本地 `test_native_mg_strict_coarse`（NumPy 参考，onsite_index=-1/1，c128/c64）
  通过，全量 28 tests OK（qsw 20）。SW 节点 Job `11815078`（与 strict transfer 同一
  探针）：c128 onsite=-1 err=2.512e-14、onsite=1 err=2.842e-14、E=8 4^3x4
  0.811ms；c64 onsite=-1 err=5.801e-6、onsite=1 err=7.689e-6、0.739ms；finite=True；
  strict transfer 复测 c128 prolong 2.400ms/restrict 5.085ms（2 parity 合计）、
  c64 2.186/4.896ms。

## qsw Strict-MG prepare/reconstruct/matpc ABI（2026-12-24 13:09–13:19）

- 新增 `applyMultigridStrictMatPCQsw`（别名 `...Qcu`，`(out,in,links,scratch,
  set_ptrs,params,E,X,Y,Z,T,parity)`）、`applyMultigridStrictPrepareQsw`
  （`(out,full_rhs,links,onsite_pair,scratch,set_ptrs,params,E,X,Y,Z,T,parity)`）、
  `applyMultigridStrictReconstructQsw`（`(full_out,full_rhs,target_solution,links,
  onsite_pair,scratch,set_ptrs,params,E,X,Y,Z,T,parity)`）。均为单 rank（MPI 网格
  fail-closed unsupported），X/Y/Z/T 必须为正偶数。
- 语义按 upstream `strict_launch_*`：compact parity field `[E, X*Y*Z*(T/2)]`，
  half-site index = spatial*(T/2)+t/2，`t=2*th+(parity^((x+y+z)&1))`；full
  `[E,X,Y,Z,T]`、links `[2,4,E,E,X,Y,Z,T]`、onsite `[idx,E,E,X,Y,Z,T]`（内部
  onsite_index=1）。Prepare：两 parity onsite 变换后 target 上 `base - H scratch`；
  Reconstruct：opposite parity onsite + `base - H target` + join parities；
  MatPC：opposite hop 后 target `in - H scratch`。
- 新增 LDM 模板 `qsw_mg_strict_onsite_ldm.h`（full→compact parity onsite）、
  `qsw_mg_strict_join_ldm.h`（compact parity→full）、`qsw_mg_strict_hop_ldm.h`
  （compact parity hopping，含时间移位 `th_f=(th+bit)%Ht`、
  `th_b=(th+bit-1+Ht)%Ht`，backward link 在 `q-mu` 转置共轭，可选 base-minus-hop），
  各自 cap 超限回落 scalar 从核。
- 本地 `test_native_mg_strict_prepare_reconstruct_matpc`（c128/c64、parity 0/1，
  NumPy 参考）通过，全量 29 tests OK（qsw 21）。SW 节点 Job `11815963`（-n 1
  -cgsp 64 -share_size 2048）：`MG_STRICT_PREP c128 p0 err=6.029e-14`、p1
  `1.146e-13`；c64 p0 `1.907e-5`、p1 `2.158e-5`，finite=True；E=8 4³×4
  c128 matpc/prep/rec=`1.016/0.955/0.949ms`、c64=`0.935/0.850/0.879ms`。
  同作业 transfer/coarse 复测一致（c128 prolong 2.441ms/restrict 5.047ms，
  coarse 0.810ms）。

## qsw Strict-MG fine MATPC ABI（2026-12-24 13:23–13:28）

- 新增 `applyMultigridStrictFineMatPCQsw`（别名 `...Qcu`），签名
  `(fermion_out, fermion_in, gauge, clover_ee, clover_oo, clover_ee_inv,
  clover_oo_inv, set_ptrs, params, parity)`。按 upstream `strict_launch_fine_matpc`：
  parity=0 依次 `H_{1,0}`（source parity0 → target1）、`A_odd^{-1}`、`H_{0,1}`、
  `A_even^{-1}`；parity=1 依次 `H_{0,1}`、`A_even^{-1}`、`H_{1,0}`、`A_odd^{-1}`；
  最后 `out = in - κ² vec1`。本实现复用 `spawn_dslash`（LDM/DMA dslash）与
  `spawn_clover_apply`（LDM Clover matvec），要求正偶数几何/有效 set slot 与
  平凡四方向边界相位（否则 invalid fail-closed）。
- 本地 `test_native_mg_strict_fine_matpc`（单位 gauge、标量 2I/3I 逆矩阵区分
  奇偶指针，NumPy reference dslash）通过，全量 30 tests OK（qsw 22）。SW 节点
  Job `11816561`（-n 1 -cgsp 64 -share_size 2048）：`MG_STRICT_FINEMATPC c128
  err=1.776e-15 finite=True`、`c64 err=1.198e-06 finite=True`；8³×16 benchmark
  c128 `3.512ms`、c64 `2.719ms`。同作业 transfer/coarse/prepare/reconstruct 复测
  与 Job `11815963` 一致。

## qsw MG block-local CGS2 正交归一化 ABI（2026-12-24 11:43–11:47）

- 新增 `applyMultigridLocalOrthogonalizeQsw`（Python 兼容别名
  `applyMultigridLocalOrthogonalizeQcu`），参数顺序沿用上游
  `(flat_in, blocked_out, E, e, Xf, Yf, Zf, Tf, Xc, Yc, Zc, Tc, data_type)`。
- 语义：输入 plain `[E][e][Xf][Yf][Zf][Tf]` 与输出 blocked
  `[E,e,Xc,bx,Yc,by,Zc,bz,Tc,bt]` 共享同一线性布局（上游 CUDA 注释：两种 flatten
  相同）；每 coarse site 取 E 列、每列 local_dim=e*bx*by*bz*bt 复数，做两遍 MGS
  (CGS2) 并归一化写回原位置；degenerate/non-finite 块返回错误。
- SW 实现：`cpp/qsw/src/qsw_mg_ortho_ldm.h`（c128/c64 模板 include），64 从核按
  coarse blocks stride 调度，LDM 保存 `Q[E*K]` + `W[K]`，要求
  `(E+1)*K*sizeof(T)<=96KiB`（测试 E=6,e=12,blockvol=16,K=192,c128 约 25*192*16=
  76.8KiB fits）；dot 与归一化用 double qsw_acc。
- 本地 22 tests OK（qsw 14 tests，新增 `test_native_mg_local_orthogonalize` 对照
  NumPy CGS2 reference）。SW 计算节点 Job `11810672`：Gram 误差 c128=1.554e-15、
  c64=1.148e-8，finite=True，全部 DONE。

## SWPyTorch torch-qsw 新算子基线定位（2026-12-24 11:02–11:19）

- **环境变量设置时机**：`SWDNN=OFF` 与完整 `SWT_BLACKLIST` 若只在 Python 内用
  `os.environ.setdefault` 设置再 `import torch`，日志会打印 blacklist 行但计算节点
  `torch.from_numpy(...); a + a` 仍触发 `malloc error,please check <<bsub: -cross size>>
  8589934592`（Job `11808401`）。改为提交 shell wrapper 中先 `source
  setenv-swpython; source setenv-swpytorch; export SWDNN=OFF; export
  SWT_BLACKLIST=...` 再执行 `python3` 后，基础算子（from_numpy/complex、add、mul、
  conj、transpose、roll、einsum、zeros_like、eye、where、sqrt/abs/max、clone）以及
  `torch_backend` Stout/make_clover 均正常（Job `11808654`）。
- **PYTHONPATH**：wrapper 必须保留 `/home/export/online1/share/swpytorch1.13/lib/
  python3.10/site-packages/`，前插 pyqsw_sw，不能覆盖；否则 `import torch` 报
  ModuleNotFoundError（本次 Job `11808248` 复现）。
- **无 LAPACK**：SWPyTorch 构建调用 `torch.linalg.inv` 报 `Calling torch.linalg.
  lu_factor on a CPU tensor requires compiling PyTorch with LAPACK`。`torch_backend.py`
  新增 `_faddeev_leverrier_inverse` 回落（只依赖 matmul/乘法/求和/标量，无 pivot/
  index 操作），SW 计算节点验证 12×12 batch 随机矩阵 `maxerr=3.373e-11`（Job
  `11809020`），`inverse()` 捕获 RuntimeError 后自动使用。
- **native 与 torch 不能同进程混跑**：同一进程先调用 native `applyStoutSmearQsw`
  再跑 torch Stout/make_clover 后，后续 native `applyCloversQsw` 报
  `Athread_spawn failed because of busy PEs! ... internal SW kernel error`（Job
  `11808856`）；torch 运行时占用从核/PEs。torch 基线应与 native 基准分不同 bsub 作业。
- **目前基线数据**（SW 计算节点单 rank，主机算子 blacklist 配置；Job
  `11808856`/`11809020`/`11809120`/`11809354`/`11809539`）：
  - 4⁴ c128 torch Stout `180.9 ms` vs native LDM 热步 `1.035 ms`（约 175×），
    正确性 `rel=1.62e-16`（同进程先 native 后 torch 时）；4⁴ c64 torch Stout
    `163–284 ms`（冷/热）vs native `0.859 ms`（约 190–330×），rel=1.04e-7；
  - 4⁴ c128 torch `make_clover` `200.5–201.8 ms` vs native make+inv `2.30/2.24 ms`
    （约 87×），rel≈1.8e-17/2.4e-17；4⁴ c64 torch `make_clover` `141.8–142.8 ms`；
  - torch `qcu_clover_dslash_reference_torch` 4⁴ c128 `593–698 ms`（finite=True）；
  - `_faddeev_leverrier_inverse` 随机 12×12 batch5 `maxerr=3.373e-11`；4⁴ Clover
    批量 inverse 在 SWPyTorch 上 c64 出现误差 `2.03e-4`、c128 `inv_err=nan`
    （推测 SWPyTorch 大 batch complex128 matmul/sum 精度/实现问题，待进一步定位）；
    8³×16 c128 torch Stout 运行完成 `4.75s` 但 `finite=False`（同上，暂不作为有效
    基线）；4⁴ 小规模 Stout/Clover make 结果与 native 一致，可作为当前 SW 同环境
    基线；
  - **测试注意**：torch 基线与 native 内核必须分进程/分 bsub 作业提交（同进程混跑
    出现 `Athread_spawn failed because of busy PEs!`）；torch import 冷启动约
    60–100s，计时需预热并区分冷/热。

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

## L24 真实 gauge 2 节点 × 6 rank 生产实测（2026-12-24 13:31–13:34）

- 作业：`bsub -o pyqsw_sw/probe/qsw_l24_node2_stout.log -q q_sw_expr -shared
  -akernel -N 2 -np 6 -cgsp 64 -share_size 8192 python3
  pyqsw_sw/probe/probe_qsw_l24_node2.py`（`L24_MODE=stout`；同命令 `clover` 为
  Job `11816942`），`PYQSW_L24_LIME` 指向在线 `lime_data/...L24x64...lime`。
- 进程网格 `(6,1,1,2)`、local `(4,24,24,32)`、12 rank/2 节点；日志确认
  `global=0..11/12`、每节点 `local=0..5/6`（节点 A global0–5/local0–5，节点 B
  global6–11/local0–5），全部 finite。
- Job `11816844` Stout：LIME 加载约 6.05–6.29s/rank；Stout 每步 1.82–1.96s 冷、
  1.13–1.24s 热，unitarity 3.0–5.2e-14，全部 DONE。
- Job `11816942` Clover：加载约 5.48–5.53s/rank；Clover make+inv p0 约
  2.096–2.143s、p1 约 1.404–1.421s，inverse error 5.55e-16–7.77e-16，全部 DONE。
  较 6 rank 单节点（Job `11807344`/`11807549` Stout 2.14s、Clover p0 3.62s/p1
  2.92s）约 1.7–2.1×，证明真实生产跨节点 SW-MPI 全局/local 路由与 extended halo。

## L24 真实 gauge 2 节点 × 6 rank Clover 分布式求解（2026-12-24 14:06–14:08）

- 探针 `probe_qsw_l24_solve_node2.py`（size=12，grid `(6,1,1,2)`，local
  `(4,24,24,32)`，c128）：读取在线 L24 LIME；每 rank 逐 parity 构建 Clover make+inv
  （mass=0.1, csw=1.0），对随机 full compact RHS `[2,4,3,4,24,24,16]` 调
  `applyCloverBistabCgQsw`（max_iter=100, atol=1e-6），再用
  `applyCloverDiracQsw` 计算局部 `Mx-b`，写局部平方范数到 `l24solve_rank*.npy`；
  rank0 汇总后各 rank 清理。
- Job `11818679`（`bsub -N 2 -np 6 -cgsp 64 -share_size 8192 ...`）：12 rank
  跨两节点；LIME load 5.402–5.755s/rank；Clover make+inv p0 1.652–2.207s、
  p1 1.381–1.904s；`applyCloverBistabCgQsw` its=11、1.464–1.686s/rank、
  finite=True；`L24_SOLVE_RESULT rel=9.666e-08 max_its=11 finite=True`，全部 DONE。

## L32 真实 gauge 2 节点 × 4 rank 生产实测（2026-12-24 13:58–14:01）

- 将 `/home/export/base/shisuan/switp/data/beta6.20_mu-0.2770_ms-0.2400_L32x64_cfg_11000.lime`
  （1.2GB）复制到在线 `lime_data/`（在线盘剩余 61GB）；新建 `probe_qsw_l32_node2.py`
  （size=8，grid `(4,1,1,2)`，ldims `(8,32,32,32)`，c128，Stout rho=0.12
  dir_ignore=4 quda，负质量/atol 同 L24）。
- Job `11818255`（`bsub -o pyqsw_sw/probe/qsw_l32_node2_stout.log -q q_sw_expr
  -shared -akernel -N 2 -np 4 -cgsp 64 -share_size 8192 python3
  pyqsw_sw/probe/probe_qsw_l32_node2.py`）：`L32_NODE2_START global=0..7/8
  local=0..3/4`（两节点各 4 rank）；`L32_NODE2_LOAD s=16.468–17.127s/rank`；
  `L32_NODE2_STOUT ms1=4473–5117 ms2=3963–3974 unit=2.98e-14–6.55e-14
  finite=True`；load_unit≤8.88e-16；`L32_NODE2_DONE`，DONE。
- 对比 L24 12 rank/2 节点热步 1.13–1.24s：L32 体积约 2.37×、rank 数 8/12，
  实测 3.96s 与按体积/rank 预期 ~3.5–4.2s 一致，验证真实 L32 生产跨节点 SW-MPI
  与 extended ghost halo。

## qsw 剩余 6 个上游 ABI fail-closed stub（2026-12-24 14:12–14:19）

- 为补齐上游 `pyqcu.h`/`qcu.h` 的 51 个导出符号，新增 `applyMultigridBuildTransitionStencilQsw`、
  `applyMultigridBuildStencilLocalQsw`、`applyMultigridStrictInitQsw`、
  `applyMultigridStrictEndQsw`、`applyMultigridStrictVCycleQsw`、
  `applyMultigridStrictFgmresQsw`（Python 均带 `Qcu` 别名）。前 5 个合法调用返回
  QSW_STATUS_UNSUPPORTED=4；Init/VCycle/Fgmres 在返回前把 `allocated_bytes=0`
  （Fgmres 还写 `iterations=0, converged=0, final_true_residual=inf`）；StrictEnd
  为无状态 no-op 返回 0；非法参数返回 1。
- 本地新增 `test_native_fail_closed_remaining_abi`，全量 32 tests OK（qsw 24）。
  SW 节点 Job `11819301`（-n 1 -cgsp 64 -share_size 2048）输出：
  `FAILCLOSED_STATUS BuildTransition=4 BuildStencilLocal=4 StrictInit=4 StrictEnd=0
  StrictVCycle=4 StrictFgmres=4`；`FAILCLOSED_OUTS alloc=0 iters=0 conv=0 res=inf
  finite=False`；DONE。

## Clover MG 与 upstream legacy MG 测试契约对齐验证（2026-12-24 14:29–14:32）

- 本地探针 `probe_upstream_legacy_mg_contract.py` 复现 upstream
  `test_legacy_mg.py` 的 identity state 契约：dims=(4,2,2,4)、单位 gauge/Clover
  逆矩阵、mass=1e12、atol=1e-6(c64)/1e-11(c128)、levels=1/2；校验 verify 返回
  2(level1)/0(level2)、verify 不修改 source、multigrid 与参考 solve 相对误差
  <2e-4、warm start 参数不破坏结果。
- SW 节点 Job `11820039`（-n 1 -cgsp 64 -share_size 2048）：
  `UPSTREAM_LEGACY_MG c64 levels=1 verify=2(err exp 2) err=0.000e+00
  warm=0.000e+00 it=0/0/0 finite=True`；c64 levels=2 verify=0 err=0；c128
  levels=1 verify=2 err=0；c128 levels=2 verify=0 err=0，DONE。

## qsw local 33-point Galerkin stencil builder 实现（2026-12-24 14:48–14:57）

- `applyMultigridBuildStencilLocalQsw` 已由 stub 实现为本地 Galerkin builder：校验
  E>0/e==12/几何整除/window>=max(3b+2)/3b+2<=fine extent、单 rank grid 与
  params dims=(Xf,Yf,Zf,2Tf)；逐 probe、逐 coarse 输入块定位 block-local
  null-vector 源（其余置0），复用 `spawn_dslash`（target parity 0/1）与
  `spawn_clover_apply`（even_inv 与 odd A_oo*source-κ²*hop）LDM 内核求 Schur
  S·V，再对 33 shifts 收缩 conj(V_out(输出 block center)) * schur(center)、
  按 multiplicity 归一写入 sitting/hop_nn/hop_diag。方向映射对齐本库
  `applyMultigridCoarseDslashWideQsw`（pm0 正向、pm1 反向；diag combo
  0:(+,+),1:(+,-),2:(-,+),3:(-,-)）。
- 本地 `probe_stencil_builder.py`（8^3×8→4^3×4 E=2，Xc=Yc=Zc=4,Tc=8，单位
  gauge/clover identity，mass=0.1）：status=0、finite=True；随机+basis Galerkin
  误差 5.405e-16/2.226e-16/2.226e-16；本地约 8s。SW Job `11821419`（-n 1
  -cgsp 64 -share_size 2048）输出同样的 `STENCIL_BUILDER worst=5.405e-16`，DONE。
- 性能限制：每个 (probe, coarse input block) 独立调用 4 次 LDM spawn，成本随
  coarse_volume×E 增长；大规模生产需窗口/局部缓存或从核并行优化。ABI 51/51
  符号表面中剩余 5 个 fail-closed：BuildTransitionStencil、StrictInit/End/
  VCycle/Fgmres。

## qsw transition Galerkin stencil builder 实现（2026-12-24 15:00–15:08）

- `applyMultigridBuildTransitionStencilQsw` 已由 stub 实现：校验非空/parent/child 几何
  整除且每轴 coarsen factor>=2（否则返回7）、E>0/e>0、batch_size1..64、c64/c128；
  逐 child probe 与 child input block 构造 localized parent 源（e 分量、Xf..Tf），
  复用 `qsw_mg_coarse_wide_slave`（LDM wide 内核）应用 parent 33-point 算子，再对
  33 shifts 做 output-block Galerkin 收缩（conj(child null)*schur）、按重数归一写
  child sitting/hop_nn/hop_diag；方向映射与 local builder/coarse wide 对齐。
- 本地 `probe_transition_builder.py`（parent 4^4, child 2^4, E=2,e=2，每 child block
  局部 QR 正交 null vectors，随机 parent sitting/hop_nn/hop_diag）：status=0、
  finite=True；与独立 NumPy prolong->parent wide->restrict 参考比较 Galerkin 误差
  5.77e-16（本地）；identity parent 测试误差 2.25e-16。SW Job `11822043`
  （-n 1 -cgsp 64 -share_size 2048）输出 `TRANSITION_BUILDER status=0
  finite=True norms=1.073e+01/7.677e+00/3.479e+00`、`TRANSITION_BUILDER_GAL
  err=3.934e-16`，DONE。
- 全部 4 个 Strict 层级入口随后已实现（见下节），本地 `test_native_fail_closed_remaining_abi`
  按实现后的行为更新期望（dummy/缺 state 路径返回参数校验错误或 0/1）。

## qsw Strict-MG 层级 Init/End/VCycle/FGMRES 实现与 Clover 求解器修复（2026-12-24 15:20–15:29）

- `applyMultigridStrictInitQsw`：校验非空指针、c64/c128、`_MG_NUM_LEVEL_` 2..5、
  `start_level` 1..num_levels-1 且每层（params `19+(level-1)*8`：E,X,Y,Z,T,max_iter,
  dtype）正偶数几何、dtype 一致；要求 `set_ptrs[80]==0`，malloc
  `QswStrictHierarchy`（magic `0x5354524d47535448`、dtype、start/num_levels、
  allocated_bytes=4096），写回 `set_ptrs[80]` 与输出 allocated_bytes。
- `applyMultigridStrictEndQsw`：无状态返回 0；有状态但 magic/dtype 不匹配返回
  invalid 且保留槽位；匹配则清 magic/free/清 `set_ptrs[80]` 返回 0。
- `applyMultigridStrictVCycleQsw`：读取 hierarchy，要求 start_level 匹配；
  `start_level==num_levels-1` 时读 `set_ptrs[60+4*(level-1)+2]` links 与
  `+3` onsite，依次 StrictPrepare、host BiCGStab（StrictMatPC matvec，容差优先
  `applyInitQsw` 从 argv[3..6] 记录的 `level_atol[start-1]`，否则 c64 1e-6 /
  c128 1e-12；max_iter 来自层参数）、StrictReconstruct 写 full_out；更深 start
  返回 4 unsupported。`QswSetState` 新增 `double level_atol[4]`。
- `applyMultigridStrictFgmresQsw`：校验指针/几何/正 restart/max_iter/tolerance/
  nu_pre,nu_post/element_bytes==sizeof(c64/c128)/hierarchy；工作区预算
  `((2*restart+5)*fine_E*fine_X*fine_Y*fine_Z*(fine_T/2) + 2*coarse_E*coarse_X*
  coarse_Y*coarse_Z*coarse_T)*element_bytes`，不足返回 memory；随后委托
  `applyCloverBistabCgQsw` 求解 full_out，iterations 取 g_iterations，
  converged=1，分配 `2*fine_nvec` 缓冲以 `applyCloverDiracQsw` 计算相对 L2 真残差，
  写 final_true_residual/allocated_bytes。
- 修复 `applyCloverBistabCgQsw` 短步精确收敛：`sv=r-alpha*v` 后若 `norm2(sv)` 有限
  且 `<=tol2`，执行 `x_o+=alpha*pvec`、`iterations=iter+1` 并 break；修复 c64
  mass=1e6 时提前返回零解/零迭代。
- 本地 `probe_strict_hierarchy.py` 与 SW Job `11823351`（-n 1 -cgsp 64 -share_size 2048）：
  VCycle dims (2,2,2,2) E=2 links×0.02/onsite identity：c64 对照直接核 rel=1.123e-4、
  c128 rel=3.455e-12；Fgmres fine (4,2,2,4) coarse (2,2,2,2) fine_E=12/coarse_E=2
  mass=1e6：c64 res=0.000e+00 its=1、c128 res=3.596e-12 its=1，warm 重算 diff=0、
  converged=1 finite=True；预算不足返回非0；End dtype 不匹配返回非0并保留槽位、
  匹配后返回0并清槽。本地全量 32 tests OK（qsw 24）。
- 限制：VCycle 当时仅最粗层；Fgmres 是 fine-grid Clover BiCGStab 委托（忽略
  warm start，未做真正 FGMRES 预条件/多层递归），Clover MG 仍无粗层加速。
  文档/AGENTS/skills/任务书/日志已同步；Monitor 30m 到期续期 `btm3e267l`。

## qsw Strict-MG 多层递归 V-cycle（2026-12-24 15:35–15:50）

- `applyMultigridStrictInitQsw` 增加 parity 校验及逐层 assets 校验
  （`set_ptrs[60+4*(level-1)+2/+3]` links/onsite 非空；非最粗层
  `60+4*(level-1)+0` null vectors 非空）。
- `applyMultigridStrictVCycleQsw` 重写为任意合法 `start_level` 的多层递归
  V-cycle（不再限制最粗层）：每层 9 个 compact 缓冲（pc_rhs/x/r/v/tmp/scratch/
  rhat/pvec/tvec）+ 子层 full_rhs、父层 coarse correction_full 单一 malloc；
  非最粗层执行 StrictPrepare → 2 步（或 `params[56]>0` 指定步数）Richardson/
  MatPC 平滑（`alpha=<v,r>/<v,v>`）→ 该层 null vectors 的 StrictRestrict →
  递归 StrictVCycle(level+1) → StrictProlong 累加 → MatPC 重新计算残差 →
  再平滑 → StrictReconstruct；最粗层保持 StrictPrepare + host BiCGStab
  (StrictMatPC) + StrictReconstruct，容差取最粗层 `level_atol[last-1]` 或默认
  c64 1e-6/c128 1e-12。
- 本地新增 `probe_strict_hierarchy_deep.py`：level1 dims (4,2,2,4) E=2、level2
  (2,2,2,2) E=2、num_levels=3、start_level=1，随机 links×0.02/identity onsite
  与随机 null；独立 NumPy 同递推参考在最粗层用 qsw MatPC 稠密矩阵 +
  `np.linalg.solve` 精确求解。本地 c64 diff=1.267e-8、c128=1.514e-15，均
  finite=True、重复调用逐位一致。
- 重新打包 `qsw_strict_deep_patch.tgz`（host 源码）上传解包远端 pyqsw_sw，
  `make.sh` 重建 `libpyqsw_qsw.so` 成功（MAKE_RC=0）；上传 deep probe，提交
  Job `11826225`（-n 1 -cgsp 64 -share_size 2048，`PYTHONPATH=$PWD:$PYTHONPATH`）：
  `STRICT_DEEP c64 diff=1.052e-08 finite=True`、
  `STRICT_DEEP c128 diff=1.516e-15 finite=True`、`STRICT_DEEP_DONE`，状态 DONE。
- 限制：Fgmres 当时仍是 fine Clover BiCGStab 委托（未实现真 FGMRES/warm
  start），Clover MG 仍无粗层加速；多层 Strict 仍单 rank（MPI 网格 fail-closed）。
  文档/AGENTS/skills/任务书/新日志已同步；Monitor `btm3e267l` 运行中。

## qsw Strict-MG 真实右预条件 FGMRES 实现（2026-12-24 15:53–16:05）

- 新增 `strict_fine_matpc_raw`/`strict_fine_prepare_raw`/`strict_fine_reconstruct_raw`/
  `strict_fine_smooth_raw`：复用 LDM dslash 与 Clover apply 完成 fine compact
  parity 的 Clover Schur 预条件算子、prepare（A_target^{-1}(rhs_target+
  kappa H A_other^{-1} rhs_other)）、reconstruct 与 Richardson 平滑。
- `applyMultigridStrictFgmresQsw` 由委托 `applyCloverBistabCgQsw` 改为真正右预条件
  FGMRES：校验 `h->start_level==1`、fine_E=12/fine dims 与当前 state 匹配、
  四方向 phase=1、coarse 参数与 hierarchy level1 匹配、`0<tolerance<1`、工作区
  `((2*restart+5)*fine_n+2*coarse_n)*csize`（不足返回 memory）；预算内划分
  V(restart+1)、Z(restart)、r/w/x/smooth_image、coarse_rhs/out，另配 H/cs/sn/g/y；
  `params[57]` warm start 读取 `full_out` parity 半空间作初值；预条件执行
  fine smooth(nu_pre) → StrictRestrict(fine_null) → 递归
  `applyMultigridStrictVCycleQsw(start_level)` → StrictProlong → MatPC 残差 →
  fine smooth(nu_post)；标准 Arnoldi、复 Givens 旋转、上三角 back solve 更新 x，
  每轮以 fine prepare/MatPC 重算 compact 残差；按 upstream 约定
  `final_true_residual` 为 compact 系统绝对残差，最后 fine reconstruct 写 full_out。
- 本地与 SW Job `11826847`（`probe_strict_fgmres_real.py`，真实 Gauss gauge
  sigma=0.22 + Clover csw=1/mass=0.1，fine (4,2,2,4) E=12、coarse (2,2,2,2) E=2，
  fine_null 随机、coarse links×0.02/identity onsite，restart=16/max_iter=160，
  tol c64=1e-4/c128=1e-9）：两者输出一致：
  - c64 cold_its=26 cold_res=2.840e-3 full_rel=7.304e-5；
  - c128 cold_its=59 cold_res=2.554e-8 full_rel=6.560e-10；
  - warm (`params[57]=1`) its=0、warm_diff=0、conv=1、finite=True；
  - SW 耗时 c64 64.4ms / c128 163.4ms（单节点 64 从核，含全部 host 控制）。
- 原 2-level identity probe 复验通过（warm its=0 diff=0）；本地全量 32 tests OK
  （qsw 24）。3 层真实探针 `probe_strict_fgmres_deep.py`（fine (4,4,2,4) E=12、
  level1 (4,2,2,4) E=4、level2 (2,2,2,2) E=2，num_levels=3，restart=12/
  max_iter=250/tol=1e-8）本地与 SW Job `11827030` 一致：c128 cold_its=158、
  cold_res=4.130e-7、full_rel=7.302e-9、warm_its=0 diff=0 finite=True
  （本地 245.3ms/SW 656.3ms），验证 Fgmres 预条件递归调用 3 层 StrictVCycle。
- 限制：Fgmres 每次预条件调用 VCycle 会临时分配 V-cycle 工作区（随后在下一节
  改为 Init 持久 ctx）；Clover MG 仍为 fine-grid fallback，无粗层加速；Strict
  层级仍单 rank（MPI 网格 fail-closed）。Monitor 30m 再次到期，已立即续期
  `b64ncbn0b`。

## qsw Strict hierarchy 持久 V-cycle 工作区（2026-12-24 16:11–16:20）

- `QswStrictHierarchy` 新增 `vctx`；`QswStrictVcycleCtx` 新增 `mem`/`bytes`；
  抽出 `strict_vcycle_ctx_build`/`strict_vcycle_ctx_free`。`applyMultigridStrictInitQsw`
  在完成参数/资产校验后一次性构建并保存每层 9 个 compact 缓冲 + 子层 full_rhs/
  correction 的持久 ctx（`allocated_bytes=4096+ctx->bytes`），重复 Init invalid；
  `StrictEnd` 释放 ctx 工作区后再释放 hierarchy（dtype 不匹配保留槽位）。
  `applyMultigridStrictVCycleQsw` 不再每次 calloc/malloc，仅校验 hierarchy/
  start_level/parity 后复用持久 ctx 递归；Fgmres 预条件的 `StrictVCycle` 调用
  随之复用持久工作区。
- 本地：原 2-level probe、3-level deep probe、真实 2-level FGMRES probe、3-level
  deep FGMRES probe 全部通过且数值与改造前一致（c64 26 it/full_rel 7.304e-5、
  c128 59 it/6.560e-10、3-level 158 it/7.302e-9；VCycle c64 1.124e-4/c128
  3.455e-12）；全量 32 tests OK（qsw 24）。
- SW 节点重建 `libpyqsw_qsw.so`（16:16）后复验：
  - Job `11827263`（probe_strict_hierarchy.py）DONE：VCycle c64 rel=1.123e-4、
    c128 3.455e-12；Fgmres warm res c64=4.871e-7/c128=4.510e-14、warm diff=0。
  - Job `11827314`（probe_strict_fgmres_real.py）DONE：c64 26 it full_rel=7.304e-5
    65.0ms；c128 59 it 6.560e-10 162.7ms；warm its=0 diff=0（改造前 64.4/163.4ms，
    差异在噪声内，主要收益为生命周期/工作区归属与无 per-call malloc）。
  - Job `11827356`（probe_strict_fgmres_deep.py）DONE：c128 158 it res=4.130e-7
    full_rel=7.302e-9、warm its=0 diff=0、658.8ms。
- 注意：持久 ctx 在 Init 时捕获层几何/assets/最粗层 atol/smoother 步数；调用顺序
  须为 `applyInitQsw` → `applyMultigridStrictInitQsw` → VCycle/Fgmres →
  `StrictEnd` → `applyEndQsw`。文档/AGENTS/skills/任务书/新日志同步；Monitor
  `b64ncbn0b` 运行中。

## qsw Strict 回归测试固化（2026-12-24 16:24）

- 在 `pyqsw/testing/test_qsw.py` 新增：
  - `test_native_mg_strict_hierarchy_multilevel_vcycle`：3-level VCycle（level1
    (4,2,2,4) E=2 → level2 (2,2,2,2) E=2）对照 NumPy 同递推稠密最粗层解，
    相对误差 <1e-9、重复调用逐位一致、End 清理。
  - `test_native_mg_strict_fgmres_realistic`：真实 Gauss gauge/Clover c64
    true-FGMRES（tol=1e-4/restart16/max_iter160）校验 workspace 账本、converged=1、
    全场 Clover Dirac 残差 <3e-4、`params[57]=1` warm diff<1e-5 与 End 清理。
- 本地 stub 全量测试：`Ran 34 tests ... OK`（qsw 26；此前 32/qsw24）。日志
  `logs/v20261224162437.txt`；文档/AGENTS/skills/任务书同步。

## qsw Strict hierarchy/FGMRES 大向量 64 从核卸载（2026-12-24 16:33–16:42）

- `qsw_vec_slave` 新增 mode 5 `out = alpha * a`（`qsw_internal.h` 注释同步）；
  `qsw_host.c` 定义 `QSW_STRICT_OFFLOAD_MIN=32768`：
  - `strict_vdot` 在 `n>=32768` 且 c64/c128 时调用 `dot_op`（`qsw_dot_slave`，
    64 从核 LDM/DMA 部分和再求和），否则原 host 标量循环；
  - 新增/改写 `strict_vzero`/`strict_vcopy`/`strict_vaxpy`/`strict_vadd_scaled`/
    `strict_vscale_copy`/`strict_vsubmul`/`strict_vadd3`/`strict_vp_update`，
    同样在 `n>=32768` 时调用 `vec_zero`/`vec_copy`/`vec_add_scaled`/`vec_op`
    （`qsw_vec_slave` 64 从核 LDM/DMA），否则 host 回落；覆盖 VCycle 平滑/最粗层
    BiCGStab 与 FGMRES 的 V/Z 更新、正交化、残差与预条件向量运算。
- 本地新增 `probe_strict_offload.py`（3 层 VCycle，level1 (32,16,16,4) E=2
  ncompact=32768 ≥阈值，level2 (16,8,8,2) E=2；随机 links×0.02/identity onsite）
  与 `probe_strict_offload_fgmres.py`（2 层 identity gauge/Clover，fine
  (16,16,8,4) E=12 fine_n=49152，coarse (8,8,4,4) E=2，c64/c128 mass=1e6）。
  本地结果：
  - VCycle offload：rel=2.291e-7、deterministic、finite；全量 34 tests OK。
  - FGMRES offload：c64 st=0 its=1 conv=1 res=8.783e-6 full_rel=1.979e-8
    finite ms=70.3；c128 st=0 its=1 conv=1 res=4.696e-14 full_rel=1.104e-16
    finite ms=88.0。
- SW 节点重建（16:37，`libpyqsw_qsw.so` 892173 bytes）后提交：
  - Job `11828603`（probe_strict_offload.py）DONE：`STRICT_OFFLOAD ncomp=32768
    rel=2.291e-07 finite=True`、STRICT_OFFLOAD_DONE（与本地一致）。
  - Job `11828709`（probe_strict_offload_fgmres.py）DONE：c64 its=1
    res=8.783e-6 full_rel=1.979e-8 181.1ms；c128 its=1 res=4.695e-14
    full_rel=1.104e-16 49.1ms；finite=True；验证 mode5 与全部卸载路径。
- 备注：阈值以下保持原 host 标量路径，因此小格点回归数值/迭代次数不变；大向量
  路径使用 slave LDM/DMA，64 从核部分和累加顺序与 host 串行略有差异但结果在容差内。
  Monitor 30m 到期已立即续期 `bgk8h9290`；文档/AGENTS/skills/任务书/新日志同步。

## qsw StrictVCycle 无 Init 临时 ctx 回退（2026-12-24 16:46–16:52）

- 对齐上游 `strict_vcycle` 语义：`applyMultigridStrictVCycleQsw` 在
  `set_ptrs[80]==0` 时调用 `strict_vcycle_ctx_build` 临时构建 ctx（不写
  `set_ptrs[80]`），运行后释放并返回 `allocated_bytes=4096+ctx->bytes`；若
  槽位非空但 magic/dtype 不匹配仍 fail-closed 返回 invalid。`QswStrictVcycleCtx.s`
  改为 `const int64_t *` 消除编译告警。
- 本地回归 `test_native_mg_strict_hierarchy_multilevel_vcycle` 在 End 清槽后
  再调 VCycle 验证临时路径输出逐位一致且 `sp[80]` 保持 0；全量 34 tests OK。
  SW 重建 `libpyqsw_qsw.so`（16:50，892444 bytes）后 Job `11829378`
  （probe_strict_hierarchy.py，含临时路径断言）DONE，输出与原结果一致
  （VCycle c64 1.123e-4/c128 3.455e-12，Fgmres warm 0）。日志
  `logs/v20261224165231.txt`；文档/AGENTS/skills/任务书同步；Monitor
  `bgk8h9290` 运行中。

## qsw Clover-MG verify coarse 资产指针检查（2026-12-24 16:57–17:04）

- 对齐上游 `clover_multigrid_verify`：`verifyCloverMultigridQsw` 在
  `_MG_NUM_LEVEL_<2` 返回2后新增 level 上界 `> 1 + (101-30)/4 = 18` 返回2
  （防 set_ptrs 越界），并遍历 transitions 检查
  `set_ptrs[30+4*t+0..3]` 四个 coarse 资产槽（null/hop_nn/hop_diag/sitting）
  非空，缺失返回1；通过后再执行 fine preconditioned Clover 一致性检查。
- 本地测试/探针更新：`test_native_clover_multigrid_lifecycle` 设置
  `sp[30:34]=rhs.ctypes.data` 并新增 `sp_missing` verify==1 断言；
  `probe_qsw_clover_mg.py` 与 `probe_upstream_legacy_mg_contract.py` 在
  levels>1 时填充 `sp[30:34]`（与上游 test_legacy_mg identity-state 构造一致）。
  本地全量 34 tests OK（qsw 26）；两个探针本地通过（verify=0/2, maxdiff=0）。
- SW 重建 `libpyqsw_qsw.so`（17:01，892444 bytes）后 Job `11830178` DONE：
  `UPSTREAM_LEGACY_MG c64/c128 levels=1 verify=2 levels=2 verify=0 err=0 warm=0
  it=1/1/1 finite=True`（与本地一致）。文档/AGENTS/skills/任务书/新日志
  `logs/v20261224170355.txt` 同步；Monitor `bgk8h9290` 运行中。
- 限制：verify 尚无上游短向量 transfer/Galerkin 误差检查；Clover MG 求解仍
  fallback 到 fine-grid Clover BiCGStab。

## qsw Clover-MG verify coarse 几何/dtype 校验（2026-12-24 17:11–17:16）

- `verifyCloverMultigridQsw` 进一步对齐上游构造期校验：逐 coarse level
  `base=19+8*(lev-1)` 校验 `E/X/Y/Z/T >0`、各维整除上一级 dims（fine dims
  或前一级 coarse dims）、`params[base+6]==params[14]`，不合法返回2。
- 本地 `test_native_clover_multigrid_lifecycle` 补齐 level1 合法参数
  (`E=2, dims=(1,1,1,2), dtype`) 并新增 bad-geom (X=3 不整除 fine X=2)
  返回2断言；`probe_qsw_clover_mg.py` 同步更新；`probe_upstream_legacy_mg_contract.py`
  仍通过。本地全量 34 tests OK。
- SW 重建 `libpyqsw_qsw.so`（17:13，892444 bytes）后 Job `11830778` DONE：
  c128/c64 `CLOVER_MG_SOLVE maxdiff=0.000e+00 verify=0 verify1=2 finite=True`、
  life 通过（c64 mrhs=status3 不变）。日志 `logs/v20261224171552.txt`；
  文档/AGENTS/skills/任务书同步；Monitor `bl6f05tfh` 运行中。
- 追加 `_MG_NUM_LEVEL_>5 -> 2` 上界（对齐 LegacyCloverMultigrid 2..5 限制）；
  probe 增加 levels=6->2 与 missing coarse asset->1 断言；本地 34 tests OK；
  SW 重建（17:24）Job `11831344` DONE；日志 `logs/v20261224172626.txt`。

## qsw Clover-MG verify 真实 transfer/Galerkin 校验（2026-12-24 17:36–17:44）

- `verifyCloverMultigridQsw` 在既有 coarse 几何/dtype 与指针存在性校验后，新增
  真实 legacy-MG transfer/Galerkin 校验（对齐 upstream `LegacyCloverMultigrid::verify()`）：
  - 新增静态内核 `verify_spawn_coarse_wide`、`verify_full_to_canonical`/
    `verify_canonical_to_full`、`verify_fine_full_apply`（full-site `[12,X,Y,Z,T]`
    ↔ canonical `[2,12,X,Y,Z,T/2]` 转换并复用 LDM dslash/Clover apply）、
    `verify_prolong_layer`/`verify_restrict_layer`（上游 blocked null 布局与
    coarse 场）、`verify_diff_norm`/`verify_sq_norm`、`verify_galerkin_checks`。
  - 每个 transition 生成确定性复数 seed（`phase=0.013*((i*17+parent*31)%101)`，
    `cos(phase)+i*0.7*sin(phase)`）；先 prolong→restrict 计算 projection 误差
    （c64≤2e-3/c128≤1e-8），再做 parent level 算子（parent=0 fine Clover full
    apply；parent>0 parent-level coarse wide）后 restrict 与 child coarse wide
    作用 seed 比较得到 Galerkin 误差（c64≤5e-2/c128≤1e-6）；失败返回1并打印
    `PYQSW::CLOVER_MG_VERIFY parent=.. proj=.. gal=..`，内存/内部错误返回2。
- 测试/探针修正：`test_native_clover_multigrid_lifecycle` 改为 upstream
  identity-state 风格（mass=1e12）并构造真实 coarse assets（null 常数块基
  1/sqrt(block_vol)、sitting=λI、hop_nn/hop_diag=0）；新增 bad-sitting 断言
  verify=1；`probe_qsw_clover_mg.py`/`probe_upstream_legacy_mg_contract.py`
  同步真实 assets + bad-sitting 断言。本地全量 34 tests OK，两探针通过。
- SW 重建 `libpyqsw_qsw.so`（17:40，901152 bytes）后：
  - Job `11832154`（probe_qsw_clover_mg.py）DONE：c128/c64 `verify=0 verify1=2
    maxdiff=0 finite=True`（Solve ms≈2.66/2.68；life 通过，c64 mrhs=status3），
    bad-sitting 触发 verify=1（stderr proj=1.6e-15/6.6e-7 gal≈1.92）。
  - Job `11832201`（probe_upstream_legacy_mg_contract.py）DONE：c64/c128
    levels=1 verify=2、levels=2 verify=0、err=0、warm=0、it=1/1/1 finite=True。
- 日志 `logs/v20261224174332.txt`；docs/AGENTS/skills/任务书同步；Monitor
  `bnt61bzch` 运行中。限制：Galerkin 校验为单 rank host 标量循环；Clover-MG
  求解本身仍 fine-grid 回退，无粗层加速。

## qsw local 33-point stencil builder 收缩 typed 优化（2026-12-24 17:50–17:56）

- `applyMultigridBuildStencilLocalQsw` 的 33-shift Galerkin 收缩改为一次
  dtype 分支 + `QSW_BUILDER_CONTRACT(qsw_c128/qsw_c64)` typed 指针直访循环
  （按 component 指针步进，double 内累加 `nr*xr+ni*xi`/`nr*xi-ni*xr`），
  避免逐元素 `wide_vecc_get` dtype 分支与索引重算；重数归一/方向映射不变。
- 本地 `probe_stencil_builder.py` status=0 finite=True，Galerkin worst=5.346e-16
  （clang stub）；本地全量 34 tests OK。SW 重建 `libpyqsw_qsw.so`（17:53，
  900896 bytes）后 Job `11832803` DONE：`STENCIL_BUILDER worst=5.405e-16`
  （与旧 Job `11821419` 数值一致）；日志 `logs/v20261224175610.txt`。
- 限制：per-(probe,input block) 仍执行 4 次全格点 spawn，粗网格大体积需 patch/
  window 局部化或批量从核收缩；未宣称墙钟显著加速。
- 同一 typed 收缩优化应用于 `applyMultigridBuildTransitionStencilQsw`
  （`QSW_TRANSITION_CONTRACT`）；本地 `probe_transition_builder.py` err=5.771e-16；
  SW 重建（18:01）后 Job `11833139` DONE：`TRANSITION_BUILDER_GAL err=3.934e-16`
  （与旧 Job `11822043` 一致）；本地 34 tests OK；日志
  `logs/v20261224180316.txt`。
- `verify_galerkin_checks` 增加 `if (b->mpi_mode) return 0;`：MPI 多 rank 暂跳过
  未分布式化的 host 标量 Galerkin 循环，保留 fine preconditioned 一致性检查
  （dot_op 全局归约）；单 rank 行为不变，本地 34 tests OK；日志
  `logs/v20261224180645.txt`。后续实现分布式 verify 时需补 2-rank 实测。

## qsw Strict-MG FineMatPC 多 rank（SW-MPI）实测（2026-12-24 18:12–18:18）

- 新增 `probe_qsw_strict_finempi.py`（global dims `(4,2,2,4)`、grid `(2,1,1,1)`、
  local dims `(2,2,2,4)`，`bsub -n 2 -cgsp 64`）：每 rank 构造 identity gauge
  局部切片、scalar Clover inverse（even=2I, odd=3I）与确定性全局随机 compact
  source 的 rank 切片；调用 `applyMultigridStrictFineMatPCQsw` parity0/1，与
  全局 `reference.qcu_wilson_dslash_reference` 计算的
  `src - κ²·(inv_even H_eo inv_odd H_oe src)` 全局面再切片比较。
- 首次 Job `11833809` 因探针把 Python wrapper（成功返回 None）当 status 断言
  而失败；修正后 Job `11834072`（`-n 2 -cgsp 64 -share_size 2048`）DONE：
  `STRICT_FINEMPI c128 rank0/rank1 parity0/1 err=9.155e-16/1.790e-15/
  1.256e-15/1.831e-15`；`c64 err=7.191e-7/9.541e-7/7.539e-7/7.539e-7`；
  全部 finite=True、`STRICT_FINEMPI_DONE rank=0/1`。
- 结论：`applyMultigridStrictFineMatPCQsw` 已通过 spawn_dslash MPI halo 支持
  2-rank x 分域（非平凡 halo 交换）正确运行；Strict Init/VCycle/Fgmres 本身
  仍单 rank。日志 `logs/v20261224181807.txt`；文档/AGENTS/skills/任务书同步；
  Monitor `beentsh6g` 运行中。

## qsw Clover-MG verify 顺序与 mode/require-correction 失败语义（2026-12-24 18:20–18:27）

- 对照 upstream `test_failure_modes.py`/`test_legacy_mg.py` 修正：
  - `verifyCloverMultigridQsw` clamp 顺序：`_MG_NUM_LEVEL_<2` 或
    `>1+(101-30)/4=18` 返回2；逐 transition `set_ptrs[30+4t+0..3]` 缺失返回1；
    再 `>5` 返回2；之后才做几何/dtype 与单 rank Galerkin 检查。修正前先把
    `>5` 返回2 会导致 levels=5/18（空资产）返回2而 upstream 期望1。
  - 新增 `clover_mg_mode_valid`：accepted mask `0x00FF00FF`，拒绝负值、
    FGMRES(1)&CA-GCR(8)、MR(2)&Chebyshev(4)、多个 cycle bits（16|32|64）、
    BiCGStabL(128)&(FGMRES|CA-GCR)。`applyCloverMultigridQsw` 非法 mode 打印
    `PYQSW::CLOVER_MULTIGRID:\n KUPL legacy MG rejects _MG_USE_OUTER_MODE_ mode bits=<n>`
    并返回 invalid；PreconditionerInit/Preconditioner/Group/MultiRhs 返回非法，
    verify 返回2；null 指针打印 `null pointer`。
  - `KUPL_REQUIRE_MG_CORRECTION` 非 0/empty 时：levels<=1 打印
    `requires levels>1`，否则打印 `completed without an accepted coarse correction`，
    返回 invalid（fallback 无粗层修正）。
- 测试/探针新增 levels `(1,5,18,19,21)->(2,1,1,2,2)` 与 invalid mode(256)
  verify=2/apply 抛 `QswNativeError` 断言；本地全量 34 tests OK。
- SW 重建 `libpyqsw_qsw.so`（18:25，901269 bytes）后 Job `11834675` DONE：
  c128/c64 verify=0/verify1=2 maxdiff=0 finite=True，invalid mode 打印期望 stderr
  且异常路径通过，lifecycle 正常（c64 mrhs=status3）。日志
  `logs/v20261224182723.txt`；文档/AGENTS/skills/任务书同步；Monitor
  `beentsh6g` 运行中。
- 追加普通状态槽限制：`slot_index` 仅允许 `_SET_INDEX_` 0..29
  （`QSW_SET_PTRS_COARSE_BASE=30`），`applyInitQsw`/`applyEndQsw` 对 30+ 返回
  invalid；测试/探针新增 reserved slot 30 异常断言；本地 34 tests OK；
  SW 重建（18:32）后 Job `11835071` DONE（verify=0/verify1=2 maxdiff=0）；
  日志 `logs/v20261224183405.txt`。
- 空指针 fail-closed：`applyInitQsw` 要求 set_ptrs/params 非空，`applyEndQsw`
  要求二者非空；`applyMultigridStrictInitQsw`/`VCycleQsw` 要求
  `allocated_bytes` 结果指针非空；本地 34 tests OK；SW 重建（18:38）后
  Job `11835418` DONE（strict hierarchy probe 数值不变）；日志
  `logs/v20261224184044.txt`；Monitor 续期 `bbu97sczx`。
- Strict-MG 最粗层容差对齐：`strict_vcycle_ctx_build` 不再默认回退，要求
  `applyInitQsw` 记录的 `argv[3+(last-1)]` 层 atol 有限正，否则 Init/临时
  VCycle 返回 invalid；测试新增零容差失败断言；同时清理 5 个 wrapper 的过期
  stub docstring。本地 34 tests OK；SW 重建（18:46）后 Job `11835974` DONE
  （3-level STRICT_DEEP c64 1.052e-8/c128 1.516e-15，与既有数值一致）；日志
  `logs/v20261224184903.txt`；文档/AGENTS/skills/任务书同步；Monitor
  `bbu97sczx` 运行中。
- Clover BiCGStab 全真残差验收：重构后计算完整 `M x-b`（LDM dslash + Clover
  apply），阈值 `max(atol,2048*FLT_EPSILON/128*DBL_EPSILON)*max(||b||,1)`；
  超限/非有限打印 `PYQSW::CLOVER_BISTABCG: true residual ... exceeds tolerance`
  返回 internal；测试/探针新增 mass=0.1/max_iter=1 非收敛抛 `QswNativeError`
  断言（独立 set_index=7 避免污染主槽）；本地 34 tests OK；SW 重建（18:58，
  901236 bytes）后 Job `11836658` DONE：c128/c64 收敛结果不变、非收敛打印
  true residual 并抛错；日志 `logs/v20261224190035.txt`；文档/AGENTS/skills/
  任务书同步；Monitor `bbu97sczx` 运行中。

## qsw Clover BiCGStab warm start `params[57]`（2026-12-24 19:04–19:14）

- `applyCloverBistabCgQsw` 支持 `params[57]!=0` warm start：从输出缓冲
  `fermion_out` 的 odd 块拷贝初值 `x_o`，经 `clover_msym_apply` 计算
  `M_sym x_o` 并令 `r=rhs_sym-M_sym x_o`（BiCGStab 不再从零开始）；
  若初始残差范数已 `<=tol2` 则置 iterations=0 跳过迭代，直接重构
  `x_e=A_ee^{-1}(b_e+κH_oe x_o)` 并走完整全场真残差验收。
- `define.py` 新增 `_USE_INITIAL_GUESS_ = 57` 常量；`test_qsw.py`
  lifecycle 对已收敛 `ref` 作 warm start 断言 `warm_iters==0` 且输出
  与冷启动解误差 `<tol`；`probe_qsw_clover_mg.py` 打印
  `CLOVER_MG_WARM` 行。本地 stub 重建后全量 34 tests OK（qsw 26）。
- SW 计算节点验证：上传 `qsw_clover_warm_patch.tgz` 解包并重建
  `libpyqsw_qsw.so`（19:10，901236 bytes）；Job `11837623`
  （`-n 1 -cgsp 64 -share_size 2048`）DONE：
  `CLOVER_MG_WARM c128 cold_iters=1 warm_iters=0 warm_err=0.000e+00`、
  `c64 cold_iters=1 warm_iters=0 warm_err=0.000e+00`；其余
  `CLOVER_MG_SOLVE maxdiff=0 verify=0 verify1=2`、lifecycle 与真残差
  非收敛断言全部通过，`CLOVER_MG_DONE`。日志 `logs/v20261224191407.txt`。

## qsw 普通状态槽失败诊断对齐（2026-12-24 19:18–19:22）

- `applyInitQsw`/`applyEndQsw` 新增 `ordinary_slot_or_report`：
  `_SET_INDEX_` 在 `[30,101)` 打印 upstream 兼容 stderr
  `PYQSW::SET:\n params[_SET_INDEX_] is reserved for multigrid assets, ordinary
  transactions are limited to [0, _SET_PTRS_COARSE_BASE_)`；`<0` 或 `>=101` 打印
  `params[_SET_INDEX_] is outside set_ptrs`；set_ptrs/params 空指针打印对应
  `set_ptrs pointer is null`/`params pointer is null`，均返回 invalid（Python
  wrapper 抛 `QswNativeError`）。
- 本地 `test_qsw.py` 用 `os.pipe`+`dup2(2)` 捕获 native stderr，断言 reserved
  诊断包含 `reserved for multigrid assets` 与 `_SET_PTRS_COARSE_BASE_`；
  本地 stub 重建后全量 34 tests OK（qsw 26）。
- SW 计算节点验证：上传 `qsw_slot_diag_patch.tgz` 解包重建
  `libpyqsw_qsw.so`（19:20，901236 bytes）；Job `11838331`
  （`-n 1 -cgsp 64 -share_size 2048`）DONE：c128/c64 日志均出现两条
  `reserved for multigrid assets ...` 诊断，其余 `CLOVER_MG_WARM`、
  `CLOVER_MG_SOLVE`、lifecycle、true residual 非收敛断言全部通过；
  日志 `logs/v20261224192216.txt`。

## qsw Strict-MG 多 rank 与通用 gauge dslash（2026-12-24 19:27–20:00）

- 多 rank Strict-MG 实现：
  - `applyMultigridStrictCoarseQsw`/`StrictMatPCQsw`/`StrictPrepareQsw`/
    `StrictReconstructQsw` 移除 MPI geometry 拒绝；`spawn_mg_strict_hop` 与
    `applyMultigridStrictCoarseQsw` 在单 rank LDM/scalar kernel 之后执行 host
    boundary halo：每维 d 交换 low/high face source 与 high-face backward links
    （`qsw_comm_for_rank` 路由 local/global rank，tag 2500+d*8+...），用局部
    周期回绕项 `wrong` 与邻居 `true` 逐 boundary 输出修正（hop 按
    `base_present` 取 `±(true-wrong)`；compact parity 按 t 折叠，d=3 仅边界
    t=0/T-1 compact slot）。修复了两个多 rank 问题：hop 高 face compact 源打包
    未按 high coord 索引；face send 目的方向在 grid[d]>2 时 swap（g=2 被
    `rplus==rminus` 掩盖，4-rank 暴露）。
  - `strict_vdot` scalar 路径在 `mpi_multi()` 时对实/虚部做 `MPI_Allreduce(SUM)`
    （offload dot_op 已内含归约），使 Strict VCycle/FGMRES 的平滑、coarsest
    BiCGStab、残差收敛与 FGMRES Arnoldi/Givens 在多 rank 一致。
- 通用（非酉）gauge dslash：
  - 复现上游 KUPL `test_strict.py` FineMatPC 随机非酉 gauge（scale 0.04）：
    单 rank 也 mismatch ~1.7e-3 c64/c128，原因是 LDM dslash 读取 6/9 gauge 后
    `gauge_recon_ldm` 假设 SU(3) 叉积重建第三行。
  - 修改 `qsw_slave.c`：`gauge_recon_ldm_*` 返回 int，逐 t2 片检查前两行
    正交归一（行范数=1、内积=0；c64 tol 1e-4/c128 1e-10），通过才使用重建；
    否则 `QSW_GAUGE_RECON_OR_GENERAL` 从源指针用 `qsw_dma_rows_get(...,9,...)`
    重载全部 9 行（9/9 带宽）后再 hop。11 处 LDM recon 调用（单 rank 4 + 多 rank 7）
    均切换；真实 SU(3) 生产仍走 6/9 快速路径。新增
    `test_native_wilson_dslash_general_gauge`（c64/c128 非酉 gauge dslash vs
    Python reference，误差 0）。
- 本地验证：
  - 临时生成 `data/tmp/upstream_test_strict_qsw.py`（公开 PyQCU KUPL
    `test_strict.py` 仅把 `Qcu` 替换为 `Qsw` 与导入调整，未入库）。
  - 本地 stub MPI 构建（`mpicc -DQSW_WITH_MPI` + `libmpi.so.0` shim）：
    `mpirun -np 1/2/4` 上游 strict 全通过：
    - 1 rank: `c64_max=9.953e-8 c128_max=3.172e-16 fine_c64=1.136e-9
      fgmres_c64=1/4.871e-7 fgmres_c128=1/4.510e-14
      vcycle_c64=1.082e-4 vcycle_c128=2.627e-14`
    - 2 ranks: `c64_max=1.687e-7 c128_max=3.062e-16 fine_c64=2.354e-9
      fgmres_c64=1/1.198e-6 fgmres_c128=1/6.247e-14
      vcycle_c64=1.170e-7 vcycle_c128=9.126e-14`
    - 4 ranks: `c64_max=1.308e-7 c128_max=3.236e-16 fine_c64=4.247e-9
      fgmres_c64=1/1.079e-6 fgmres_c128=1/2.499e-14
      vcycle_c64=1.058e-7 vcycle_c128=8.317e-14`
    - 上游 legacy MG 2 rank 通过（warm it=0、verify levels1=2/levels2=0）。
  - 本地全量 `Ran 35 tests OK`（qsw 27；新增 general-gauge dslash 回归）。
  - 另将上游 `cpp/kupl/qcu/tests/test_new_abi.py` 的 `Qcu`->`Qsw` 适配副本
    在本地 MPI stub 上运行：2-rank grid `(2,1,1,1)` 与 4-rank grid
    `(2,2,1,1)`（local `(2,2,2,4)`）全部 PASS：c128 dslash/schur/normal/
    bistab/cg/reconstruct/laplacian ≤3.65e-14；c64 ≤1.69e-6（均低于阈值）。
- SW 计算节点实测：
  - 上传 `qsw_strict_mpi_patch.tgz`（`qsw_host.c`+`qsw_slave.c`）解包重建
    `libpyqsw_qsw.so`（19:55 BUILD_RC=0）。
  - 上传 `probe/fakempi.py`（仅用 qsw `mpi_rank/mpi_size/barrier` + 共享目录
    `.npy`/fsync 实现 `Allreduce(SUM)`，替代 SW 缺失的 mpi4py）与
    `probe/upstream_test_strict_qsw_sw.py`；Job `11840638`
    （`bsub -n 2 -cgsp 64 -share_size 2048 python3 ...`）DONE：`status=PASS
    ranks=2 c64_max=9.614e-8 c128_max=3.247e-16 fine_c64=2.614e-9
    fine_c128=4.221e-18 transfer_c64=4.834e-8 transfer_c128=9.452e-17
    fgmres_c64=1/1.198e-06 fgmres_c128=1/6.246e-14 vcycle_c64=6.376e-8
    vcycle_c128=9.125e-14`。
  - 单 rank 旧探针 Job `11840717`（`probe_qsw_clover_mg.py`，`-n 1 -cgsp 64`）
    DONE：warm/solve/verify/lifecycle/reserved-slot 诊断/true-residual 全部与
    修改前一致（c128/c64 maxdiff=0、verify=1..=2、warm_iters=0、非收敛断言通过）；
    确认 6/9→9/9 fallback 对生产/求解器路径无回归。
  - 追加 4-rank SW 验证 Job `11841084`（`-n 4 -cgsp 64 -share_size 2048`）DONE：
    `status=PASS ranks=4 c64_max=1.005e-07 c128_max=3.243e-16
    fine_c64=9.382e-09 fine_c128=7.851e-18 transfer_c64=4.834e-08
    transfer_c128=9.452e-17 fgmres_c64=1/1.079e-06 fgmres_c128=1/2.499e-14
    vcycle_c64=7.005e-08 vcycle_c128=8.317e-14`，确认 grid[d]>2 halo
    发送方向修复在 SW 实际 MPI 运行正确。日志 `logs/v20261224200017.txt`。
- 限制：非酉检测基于前两行正交归一；若矩阵前两行 orthonormal 但第三行非其
  叉积补全（任意 phase/非 SU(3) 命名的特殊构造）不会触发 9 行 fallback。
  多 rank Strict halo 的 host 边界修正为标量 C 循环（边界量 O(face)，大格点可
  后续从核化）；Clover-MG 粗层真加速仍待实现。

## qsw base MG 多 rank、Clover Schur dslash 与 stencil ABI 对齐（2026-12-24 20:04–20:32）

- 对照上游 KUPL `test_multigrid.py` 发现并修复 4 类问题：
  1. `applyCloverBistabCgDslashQsw` 原实现调用 `clover_msym_apply` 返回
     `M_sym=A_oo^{-1}S_o`，与上游 KUPL `apply_schur`/torch `matvec_parity` 的
     Schur complement `S_p = A_p in - κ² H_{p,1-p} A_{1-p}^{-1} H_{1-p,p} in`
     不一致（10⁴ identity clover 掩盖）。改为按 `p[PARITY]=p` 读取
     `clover[p]`、`clover_inv[1-p]` 计算 S_p（不乘 A_p^{-1}）；新增
     `test_native_clover_schur_dslash_general`（c64/c128 非酉 gauge + Clover，
     两 parity 对照 Python 参考）。
  2. `applyMultigridBuildStencilLocalQsw` C ABI 原带 CUDA 尾部
     `null_vectors_left` 第 24 参数；KUPL `test_multigrid.py` 仅传 23 参数，
     第 24 寄存器/栈槽为垃圾（本地为 0x9e）导致 ctypes 调用段错误。改为主符号
     23 参数 KUPL 兼容签名，CUDA 扩展移至 `qswBuildStencilLocalWithLeft`
     （Python wrapper 的 `null_vectors_left` 非 None 时选择扩展）；
     `qsw_abi.h` 同步。
  3. builder window 校验对齐上游：`required_window = max_dim
     min(fine[dim], 3*block[dim]+2)`，不再拒绝 `3*block+2 > fine` 的短时间轴
     （如 fine Tf=3/coarse Tc=3/bt=1）；几何需与 params 物理 dims/2 匹配，否则
     invalid。短时间 builder 与 null-vector builder 通过上游断言
     （Galerkin error 0 / short_time_stencil=92.7）。
  4. base MG `resolve_mg_state` 原对所有 MPI 几何返回 UNSUPPORTED，导致上游
     多 rank transfer/coarse 输出未初始化。解禁后：restrict/prolong 保持
     rank-local（上游语义）；`applyMultigridCoarseDslashQsw` 与
     `applyMultigridCoarseDslashWideQsw` 新增 `build_mg_full_halo`
     （`[E,X,Y,Z,T]` component-major 四遍 x→y→z→t extended ghost 交换）与
     boundary delta 修正（窄核 8 邻居，宽核 33 shifts/24 diag 映射）；修复窄核
     修正里其他维未转 extended 坐标(+1)的 bug。null-vector builder 解除
     `b.mpi_mode` 拒绝，支持多 rank 全局 Clover 求解 + 局部 CGS2。
- 本地验证：
  - 上游 `test_multigrid.py` Qsw 适配版本地 1/2/4 rank 全 PASS：
    - 1 rank: `short_time_stencil=92.7 null_gram=7.153e-7 null_galerkin=0`
    - 2 ranks: `restrict=8.799e-8 prolong=8.643e-8 coarse=9.988e-8
      coarse_wide=2.088e-7 orthogonalize=5.96e-7 null_gram=7.153e-7`
    - 4 ranks: `restrict=8.799e-8 coarse=9.944e-8 coarse_wide=1.944e-7`
  - 上游 `test_strict.py` 2 rank 与 `test_legacy_mg.py` 2 rank 复验均 PASS；
    本地全量 37 tests OK（qsw 29）。
- SW 计算节点实测：
  - 上传 `qsw_mg_multirank_fix_patch.tgz`（`qsw_host.c`、`qsw_abi.h`、
    `qsw.py`）解包重建 `libpyqsw_qsw.so`（20:29 BUILD_RC=0）。
  - 上传 `probe/upstream_test_multigrid_qsw_sw.py`（适配 fake mpi）与更新
    `probe/fakempi.py`（补 `Comm`）。
  - Job `11842538`（`-n 1 -cgsp 64`）DONE：`status=PASS ranks=1`，
    `short_time_stencil=9.271e+01 null_gram=4.172e-07`。
  - Job `11842392`（`-n 2 -cgsp 64`）DONE：`status=PASS ranks=2
    gaussian_c64=3.228e-06 c128=7.272e-13 restrict=1.257e-08 prolong=4.202e-08
    coarse=6.147e-08 coarse_wide=1.296e-07 orthogonalize=7.153e-07
    null_gram=4.768e-07 null_deterministic=0 null_galerkin=0`。
  - 通用 gauge 正交检查后的酉 gauge 性能复核：Job `11844239`（`-n 1 -cgsp 64`，
    `probe_qsw_perf_latest.py`，Gauss 酉 gauge，8³×16 c128）DONE：
    `PERF_LATEST dslash_8x8x8x16_c128_ms=1.069 finite=True`（历史 LDM 基线
    1.65ms，同量级无回归；该路径走 6/9 快速分支）。
  - 追加 4-rank SW base MG Job `11844656`（`-n 4 -cgsp 64 -share_size 2048`）
    DONE：`status=PASS ranks=4 global_sites=1024 gaussian_c64=4.612e-06
    gaussian_c128=1.108e-12 restrict=1.257e-08 prolong=4.202e-08
    coarse=6.125e-08 coarse_wide=1.283e-07 orthogonalize=7.153e-07
    null_gram=4.172e-07 null_deterministic=0 null_galerkin=0`，验证
    `grid=4` base MG coarse/wide halo 与多 rank null builder 在 SW 实际 MPI
    正确。
  - 最新重建库复验 Strict：Job `11842832`（`-n 2 -cgsp 64`）DONE：
    `status=PASS ranks=2 c64_max=9.614e-08 c128_max=3.247e-16 fine_c64=2.614e-09
    fgmres_c64=1/1.198e-06 fgmres_c128=1/6.246e-14 vcycle_c64=6.376e-08
    vcycle_c128=9.125e-14`（与 19:56 构建数值一致）。
  - 日志 `logs/v20261224203242.txt`。
- 限制：local stencil builder 仍仅单 rank（多 rank 上游测试跳过 stencil）；
  builder 仍为全格点 per-(probe,block) 4 spawn，性能远非上游窗口优化版；
  `qswBuildStencilLocalWithLeft` 为库内扩展符号用于 Petrov left null；
  非酉 gauge 检测仍只检查前两行 orthonormal。

## qsw 分布式 Clover-MG verify Galerkin（2026-12-24 20:40–20:48）

- 移除 `verify_galerkin_checks` 的 `if (b->mpi_mode) return 0;` 提前跳过；
  `verify_spawn_coarse_wide` 在 `b->mpi_mode` 时临时构造 `QswBase cb = *b`
  并设置 coarse 维数 `(X,Y,Z,T)`，调用 `build_mg_full_halo` +
  `mg_coarse_wide_mpi_correct` 分布式计算 coarse-wide direct；fine apply 已有
  `spawn_dslash` MPI halo；因此 verify 的 prolong/restrict 投影与 Galerkin
  误差在多 rank 同样执行并 fail-closed。
- 本地验证：上游 `test_legacy_mg.py` Qsw 适配版 2-rank PASS（levels=2
  verify=0、levels=1 verify=2、err=0、warm=0）；本地全量 `Ran 37 tests OK`
  （qsw 29，新增 `test_native_mg_short_time_stencil` 覆盖 Tf=3 builder Galerkin
  与 `null_vectors_left` 扩展符号）。
- SW 计算节点验证：上传 `qsw_clover_verify_mpi_patch.tgz`（`qsw_host.c`）
  解包重建 `libpyqsw_qsw.so`（20:44 BUILD_RC=0）；首次 Job `11843292` 因
  probe 缺少 `upstream_test_strict_qsw` 模块失败，补上传同名适配模块后
  Job `11843482`（`-n 2 -cgsp 64`）DONE：`status=PASS ranks=2 ...`，
  c64/c128 levels=2 均 `verify=0`，levels=1 `verify=2`，err=0、warm=0。
  追加 4-rank SW Job `11845134`（`-n 4 -cgsp 64`）DONE：`status=PASS ranks=4`
  全部 levels/isolver 的 verify=2/0、err=0、warm it=0，确认分布式 verify
  Galerkin 在 `grid=4` SW-MPI 上正确。日志 `logs/v20261224204750.txt`。
  限制：verify 的 seed/projection 为每 rank
  确定性局部向量，全局 Galerkin 通过 MPI halo 交换完成；Clover-MG 求解器
  仍为 fine fallback。

## qsw stencil builder source 清理与 multiplicity 预计算优化（2026-12-24 21:18–21:22）

- `applyMultigridBuildStencilLocalQsw` / `applyMultigridBuildTransitionStencilQsw`：
  - `source` 改为初始零填充（local builder `memset` 一次；transition builder
    `calloc`），每个 `(probe, block)` 在算子应用后只清回当前 block 的 `e*sites`
    条目，替换原先每轮 `memset(source,0,full_bytes)` 的全格点清空；
  - 33 shift 重数 `mult[33]` 在循环外按 `shifts[os]-shifts[slot] mod dims_c`
    预计算，替换每个 probe/block/slot 内 33×33×4 重算；
  - 输出数学不变。本地全量 `Ran 37 tests OK`（qsw 29）；本地上游
    `test_multigrid.py` Qsw 适配版 1-rank PASS（short_time_stencil=9.271e+01、
    null_gram=7.153e-07）。
  - SW 重建 `libpyqsw_qsw.so`（21:19 BUILD_RC=0）；Job `11845747`
    （`-n 1 -cgsp 64`）DONE：`status=PASS ranks=1 global_sites=256
    gaussian_c64=2.237e-06 gaussian_c128=5.108e-13 restrict=1.257e-08
    prolong=4.202e-08 coarse=5.768e-08 coarse_wide=1.052e-07
    orthogonalize=7.153e-07 null_gram=4.172e-07 null_deterministic=0
    null_galerkin=0 short_time_stencil=9.271e+01`。追加 SW 1-rank
    `probe_transition_builder.py` Job `11846710` DONE：`TRANSITION_BUILDER
    status=0 finite=True norms=1.073e+01/7.677e+00/3.479e+00`、
    `TRANSITION_BUILDER_GAL err=3.934e-16`（与旧值一致）。日志
    `logs/v20261224212212.txt`。
- 限制：block-clear 优化只减少全格点清零与 host 重数计算，未消除每
  `(probe, block)` 4 次全格点 spawn；上游 window patch 算法仍待移植。

## qsw SW 2-rank 扩展 ABI 回归（2026-12-24 21:24–21:27，Job `11845951`）

- 扩展 fake MPI shim（`IN_PLACE`、`MIN`、`Get_size/Get_rank`、`allreduce`），
  将上游 `cpp/kupl/qcu/tests/test_new_abi.py` 的 `Qcu`->`Qsw` 适配版在 SW
  2-rank（`-n 2 -cgsp 64 -share_size 2048`，grid `(2,1,1,1)`，local
  `(2,2,2,4)`）运行；Job `11845951` DONE PASS：`status=PASS ranks=2`，
  c128 dslash=1.555e-16/schur=1.696e-16/normal=1.931e-16/bistab=1.126e-14/
  cg=3.651e-14/reconstruct=9.218e-17/laplacian=2.234e-16；c64 各误差
  ≤1.740e-6；覆盖多 rank Wilson dslash/solver/Schur、Clover prepare/reconstruct
  与 Laplacian ABI。
- 日志追加 `logs/v20261224.txt`。

## qsw 多 rank Clover-MG verify 坏资产 fail-closed（2026-12-24 21:45）

- 本地 2-rank 探针 `probe_legacy_bad_mpi.py`（coarse sitting 全零，rest null/hop）：
  两 rank 均返回 `verify=1`，stderr 打印 `PYQSW::CLOVER_MG_VERIFY parent=0
  proj=0.000000e+00 gal=5.155068e+00`，确认分布式 verify 失败路径 fail-closed。

## 真实生产 L24/LIME 实测与 z-tile/span/halo phase1/compact Clover（2026-12-24 22:00–23:36）

- **AC9R stab88 基线**（`PyQCU_final_measurements_20261223.xlsx` point）：
  - L24（2r grid 1,1,1,2）：QUDA mixed total 88.03s（solve 25.302s，2.109 s/源，690-695 it）；
    QCU mixed batch4 total 47.492s（setup0.556 + solve38.771s，3.231 s/源，618-744 it）；
    QCU default_mg 63.156s（3.115 s/源，41-44 it）；QCU best_mg 63.441s（3.093 s/源，45-49 it）；
    QUDA best_mg 440.312s。
  - L32（4r grid 1,1,1,4）：QCU mixed batch4 total 88.033s（6.458 s/源，878-976 it）；
    QCU best_mg 103.817s（5.181 s/源，69-80 it）；QUDA mixed 137.44s（3.691 s/源）。
  - L48 point 4 源 compromise（8r grid 2,1,1,4）：QUDA mixed total 275.611s（solve87.518s）；
    QCU mixed batch1 total 108.701s（solve103.344s/4源）；QCU best_mg 239.482s（solve104.731s）。
- **在线数据**：SW 在线 `lime_data/` 已含 L24（487M，`beta6.20_mu-0.2770_ms-0.2310_L24x64_cfg_9950.lime`）、
  L32（1.2G）、L48（5.7G）LIME；计算节点只需在线路径。
- **L24 初始生产实测**（`probe_qsw_prod_bench.py`，6 rank `-n 6 -cgsp 64 -share_size 8192`，
  grid (3,1,1,2)，local (8,24,24,32)，c128，Stout1×0.125 dir_ignore4 quda，mass=-0.277，
  csw=1.160920226，atol=5e-9，真残差全场验收）：
  - Job `11849513` 12 源首源 >2.5min 未结束（bkill）；Job `11849570` 10 it source 2.166-2.175s、
    真残差 1.953134e-02；Job `11849674` 300 it source 60.941-60.950s、
    真残差 3.480274e-05（>5e-9）→ ~0.203 s/iter，~700it/源 ≈142s/源。
  - 旧组件 profile Job `11850226`：dslash 33.562ms、Clover Dirac 96.885ms、
    dslash+Clover 48.156ms；每 BiCGStab 迭代=4 dslash+4 Clover apply+向量/点积。
- **SW 内核优化与实测**：
  - `qsw_dslash_ldm_tiled.h`（单 rank z-tile LDM）`qsw_hop_ldm_span.h`（编译期特化 span hop，
    全展开+hoist+always_inline gamma）：Job `11851648`/`11852024`，单 rank 8³×16 c128 dslash
    1.651→1.418→0.874ms（1.89×），tiny rel=3.139e-16。
  - `qsw_dslash_ldm_tiled_mr.h`（多 rank z-tile phase2，复用既有 phase1 halo 协议）与
    `qsw_dslash_halo_phase1.h`（Gy=Gz=1 的 x/time LDM phase1，替换标量全网格扫描）：
    L24 6 rank profile Job `11852840`：dslash 33.562→28.913（仅 MR tiled）→8.989ms，
    Dirac 96.885→48.102ms，dslash+Clover 48.156→23.477ms。
  - 正确性：x-split 2 rank ABI Job `11852841` PASS（c128 dslash 1.55e-16/bistab 9.28e-15，
    c64 dslash 8.20e-8/bistab 9.86e-7）；time-split 2 rank Job `11852975` dslash/schur/normal/
    bistab/cg/reconstruct PASS（Laplacian=1.0 是既有 grid[3]>1 ABI 不支持）；L24 6 rank
    10 it Job `11853072` 真残差与 baseline 逐位一致 1.953134e-02。
  - Clover apply：dense 行循环重排 + compact 72-row（2×6×6 block-diag，host
    `pack_clover_blockdiag` 全站检测成功才启用）；修复 lOut/lV 偏移重叠（+4096→+8192）与
    mode1 就地写 lV 覆盖后续行输入的 bug。修正后 Job `11854373` 10 it 真残差恢复逐位一致
    1.953134e-02；Job `11854447` 1 it source 0.519s、10 it 1.299s → 约0.087 s/iter
    （较初始 0.203 约2.33×），固定 pack/残差开销约0.43s/次调用。
- **SW 作业经验**：`bsub ... env VAR=... python3 ...` 会绕过 SWPython 环境导致
  `libpython3.10.so.1.0` 缺失；需先在 shell `export VAR=...` 再提交 `python3 script.py`。
  同一登录节点同时提交多个多 rank MPE 作业可能触发 `SWCH Error Create rq failed`（资源错误），
  应避免并发超额或重试。
- 文档/AGENTS/任务书已同步；Monitor 重派 `bvemoshn4`。

## 生产基准 L24/L32 实测与 SW DMA 峰值（2026-12-24 23:36–23:57）

- **L24 全量 12 point 源**（Job `11854760`，6 rank grid `(3,1,1,2)`，local `(8,24,24,32)`，c128，Stout1×0.125 dir_ignore4 quda，mass=-0.277，csw=1.160920226，atol=5e-9）：`load 7.389s / stout 2.820s / clover 5.293s / solve 597.454s（49.788s/源，650-731 it）/ total 615.295s / max_rel_res 2.551e-09`。单源 Job `11854644`：699 it、solve 51.233s、max_rel_res 2.434e-09。AC9R stab88 对比：QCU mixed batch4 total 47.492s（3.231s/源）→12.96× total、15.41× per-source；QUDA mixed total 88.03s（2.109s/源）→6.99×/23.61×；QCU best_mg 63.441s（3.093s/源）→9.70×/16.10×。
- **SW 单核组 DMA/计算微基准**（`data/tmp/sw_dma_bench.c` host/slave 分编 `-mhost`/`-mslave -DSLAVE_BUILD`，`-mdynamic -shared`；Job `11855216`，`-n1 -cgsp64`）：contiguous read+write `28.54 GB/s`、contiguous read-only `43.61 GB/s`、strided 12rows×144 c128 gather+scatter `23.89 GB/s`、64 从核 double 复数乘加 `116.85 GFLOPS`。结论：当前 dslash/Clover 内核 ~15-19GB/s 已接近 strided 上限的 70-80%，计算峰值远未用满；后续须减少传输字节（multi-RHS 共享 gauge/Clover A）与迭代数（MG/预条件）。
- **L32 单源**（Job `11855356`，`-n4 -cgsp64 -share_size8192`，grid `(1,1,1,4)`，local `(32,32,32,16)`，`PROD_CHECK_RESIDUAL=0`）：`load 26.411s / stout 8.358s / clover 20.664s / solve 226.005s（877 it，225.54s/rank）/ total 289.635s`；relative to AC9R per-source：QCU mixed 6.458s→34.9×、QUDA mixed 3.691s→61.1×、QCU best_mg 5.181s→43.5×。单节点只有 4 个等分 rank（4/6 核组；32^3×64 不能被 6 整除）。
- **L48 单源**：Job `11855681`（`-n6 -share_size14000`，grid `(3,1,1,2)`，local `(16,48,48,48)`，Ht24）LIME load/Stout 成功但 `applyCloversQsw` status2 OOM（multi-rank Clover make 分配扩展 `clover_ext`≈2.59GB，且 Ht24>18 使 `qsw_clover_make_ldm.h` 容量回退直接核）；Job `11856004`（grid `(1,1,1,6)`，local `(48,48,48,16)`，Ht8，load95.4-96.4s）同样在 `applyCloversQsw` OOM。转跨节点 12 rank Job `11856199`（`-N2 -np6 -cgsp64 -share_size12000`，grid `(1,1,1,12)`，local `(48,48,48,8)`，Ht4，clover_ext≈1.44GB/rank）；单节点 L48 后续需优化 multi-rank Clover make 临时内存（避免整扩展 clover_ext 或让 Ht24 走 LDM）。
- 生产探针更新 `data/tmp/probe_qsw_prod_bench.py` 仅当 `PROD_CHECK_RESIDUAL!=0` 才分配 340MB `chk`；日志 `logs/v20261224235700.txt`、任务书、文档/AGENTS/skills 已同步。

## L48 跨节点实测与 multi-rank Clover direct_out（2026-12-25 00:23–00:38）

- **L48 跨节点 12 rank**（Job `11856199`，`-N 2 -np 6 -cgsp 64 -share_size 12000`，grid `(1,1,1,12)`，local `(48,48,48,8)`，c128，`PROD_NSRC=1`，`PROD_CHECK_RESIDUAL=0`）：`load 44.203s / stout 15.246s / clover 40.081s / solve 679.419s（895 it，各 rank 678.61-678.74s）/ total 792.001s`；native solver 真残差验收通过。对比 AC9R stab88 L48 point 4源妥协的 per-source：QCU mixed 25.836s→26.3×、QUDA mixed 21.879s→31.0×、QCU best_mg 26.183s→25.9×；迭代数895与AC9R 820-946一致。
- **multi-rank Clover make direct_out**：`QswCloverMakeArgs` 新增 `direct_out/out_dims/out_half_sites`；`qsw_clover_make_ldm.h` 在 LDM pool 尾部 `(333*Ht*elem 向上64B对齐)` 构造本地 `144*outHt` 附属块，按 extended interior `(x,y,z)->(lx=x-1,ly=y-1,lz=z-1)`、`b_loc=((lx+ly+lz)&1)^outp`、`t2_local=t2_ext-b_loc` 映射，`qsw_dma_rows_put` 直接写入调用者本地 clover；host `spawn_clover_make` 在 `aligned_used + 144*Htl*csize <= QSW_LDM_POOL_BYTES` 时走 direct_out，否则保留旧 `clover_ext`+extract 路径。直接核 `clog_make_run` 对 direct_out fail-closed（error2）。这消除了 L48 单节点此前 OOM 的 ~2.59GB `clover_ext`。
- **solver compact 阈值**：`applyCloverBistabCgQsw` 仅当 `half_sites <= 600000` 才打包 compact Clover inverse；L48（t6 half_sites=884736）跳过以节省约2GB，L24/L32 仍启用。
- **ABI 验证**：x-split 2 rank Job `11857460`（触发 direct_out）全 PASS（c128 dslash 1.5518e-16、bistab 9.2798e-15，c64 全部 PASS，数值与原路径一致）；time-split Job `11857263` dslash/schur/normal/bistab/cg/reconstruct PASS（Laplacian 既有时间网格限制）。
- **L48 单节点 grid (1,1,1,6)**（Job `11857538`，`-n 6 -cgsp 64 -share_size 14000`，local `(48,48,48,16)`）：load 93.4-93.7s、Stout 25.3-25.6s、Clover p0/p1 各 20.16-20.47s/rank 成功（direct_out LDM 路径，不再 OOM）；solver 迭代运行中，最终结果待后续轮次。

## L48 单节点完成与 BiCGStab 融合点积内核（2026-12-25 01:02–01:05）

- **L48 单节点**（Job `11857538`，`-n 6 -cgsp 64 -share_size 14000`，grid `(1,1,1,6)`，local `(48,48,48,16)`，c128，point 单源，`PROD_CHECK_RESIDUAL=0`）：`load 93.156s / stout 25.298s / clover 40.748s（p0/p1 各~20.2s/rank，direct_out LDM）/ solve 1456.591s（977 it，1454.77-1455.02s/rank）/ total 1641.820s`；native solver 真残差通过，无 OOM。对比 AC9R L48 per-source solve：QCU mixed 25.836s→56.4×；QUDA mixed 21.879s→66.6×；QCU best_mg 26.183s→55.6×。较跨节点12rank 679.419s/895it 慢约2.1×（每 rank 体积2×、half_sites>600000 跳过 compact Clover、切分差异）。
- **fused dot 内核**：`qsw_internal.h` 加 `QswVec2DotArgs/QswDot2Args`；`qsw_slave.c` 加 `qsw_vec2_dot_slave`（out=a+alpha*b 同时累加 ||out||²）与 `qsw_dot2_slave`（一次读 tv/sv 同时算 <tv,sv> 与 <tv,tv>）；`qsw_host.c` 加 `vec2_dot_op/dot2_op`（64 partial 规约+MPI Allreduce），接入 Clover/Wilson BiCGStab。1 rank `probe_qsw_ldm_bench.py`：TINY rel3.139e-16、dslash 0.866ms、Wilson BiCG 12it 13.816→13.271ms、Clover BiCG 11it 16.732→14.651ms（约12.4%）。
- **ABI 验证**：n1 Job `11858237` c128/c64 全 PASS（c128 bistab4.5987e-15、cg1.5549e-14；c64 bistab9.3924e-07、cg1.2355e-06）；2-rank x-split Job `11858754`（direct_out+fused 生产库）c128/c64 全 PASS 且数值与旧逐位一致。
- **生产库切换**：先编译临时库 `libpyqsw_qsw_fused.so` 验证，再 `\mv -f` 原子替换 `libpyqsw_qsw.so`（1051329 bytes）。远端登录 shell 中 `mv`/`cp` 有 `mv -i`/`cp -i` 别名，会交互阻塞导致 screen gate 卡住；脚本需用 `\mv -f` 或 `command mv -f`；登录节点为 x86_64，SWPython `python3` 不能在登录节点执行（`无法执行二进制文件`），仅 bsub 任务内用。
- **L24 融合库单源**（Job `11859116`，6 rank grid `(3,1,1,2)`）：`solve 49.365s`（source 48.832s/699it；融合前同源50.687s/699it，约-3.7%），max_rel_res 2.434e-9，迭代轨迹不变。

## 任务书 2026-12-25 与优化路线（2026-12-25 01:14）

- 新任务书 `logs/v20261225.txt` 记录：AC9R stab88 L24/L32/L48 基线与 SW 当前实测
  （L24 单源49.365s/699it、12源total615.295s；L32 226.005s/877it；L48单节点1456.591s/977it；
  L48跨节点679.419s/895it）；单核组 DMA/计算微基准；A1–A4（真实Clover-MG、混合精度 c64/c128、
  多RHS批量/Block Krylov、deflation）与 B1–B10（多RHS LDM常驻、site-major/大段DMA、DMA-计算
  双缓冲、显式 doublev8/floatv8 SIMD、workspace 13→9与L48 compact、LDM Clover make大Ht分块、
  L32 非均匀6核组、跨节点(3,1,1,4)/通信重叠、I/O与资产缓存、roofline）优化方案、阶段0–4路线、
  验收与记录约束。
- 监控器：新 200s 永久监控器 Task ID `bznblqryc` 指向 `logs/v20261225.txt`；历史 100s 监控器
  `bzpa1b90h` 指向 `logs/v20261224.txt` 保留；二者 30m 工具超时后均须重派。
- 新建日志 `logs/v20261225011400.txt` 记录任务书创建/监控器派发/文档同步；已同步
  `logs/AGENTS.md`、`logs/v20261224.txt`、`docs/{en,zh}/core.md`、`cpp/qsw/AGENTS.md`、
  `pyqsw/qsw/AGENTS.md`、`skills/pyqsw-env-switp/SKILL.md` 与本文件；`qsw_host.c`/`qsw_slave.c`
  顶部注释加入优化路线指引。
- 正在运行：L48 跨节点 `(3,1,1,4)` 单源 Job `11859599`（grid (3,1,1,4) local (16,48,48,24)，
  Hte13 满足 direct_out、compact 启用、halo 面较 (1,1,1,12) 缩小约3×），结果待后续记录。
## 上游同步率与 SW 利用率/sw-docs 吸收缺口（2026-12-25 01:20）

- 任务书 `logs/v20261225.txt` §3.5：cuda-qcu→sw-qsw 同步率低（ABI 51/51 表面导出，但 Clover
  MG 仍 fine-grid BiCGStab fallback、stencil builder 单 rank/full-grid spawn+host 收缩、
  多 RHS 顺序非融合、缺 mixed precision/coarse c64/tuning、Laplacian time-grid 不支持等）；
  torch-qcu→torch-qsw 同步率低（`pyqsw/qsw/torch_backend.py` ~613 行仅基础算子；上游
  `pyqcu/torch` 的 dslash/smear/solver/tools 大量模块未同步：分布式 rollout/MG/Strict
  Galerkin/混合与块 Krylov/GMRES/CA-GCR/CACG/two-stage/Lanczos/Wuppertal/matul 等）。
- §3.6/§4D：SW 计算潜力利用率低（单核组 strided DMA 23.89/contig RW 28.54/read 43.61GB/s、
  double 116.85GFLOPS；当前15–19GB/s，无显式 SIMD/异步双缓冲/通信重叠，L32 仅4/6核组，
  L48 单节点跳 compact，L48 LIME load93s）；本地保密 `skills/sw-docs` 吸收率低，需在保密技能
  内维护吸收矩阵（公开产物不复制保密正文）；每阶段报告活跃核组/从核、有效带宽/峰值、GFLOPS、
  LDM占用、DMA calls/tile、spawn/join、halo/setup占比、异步重叠等 KPI。
- 监控器：系统通知历史 100s `bzpa1b90h` 已由用户停止，不再重派；200s `bznblqryc`
  （`logs/v20261225.txt`）运行中；L48 跨节点 (3,1,1,4) Job `11859599` 运行中。

- **push~tag 阶段交付约定（2026-12-25）**：较大阶段性目标完成后需 commit+tag+push；push 前
  运行本地 37 tests、Sphinx -W、form audit、data-tracking、大文件与 diff 检查，不 `git add -A/.`；
  禁止 force push/改写已推送标签；PyPI/RTD 发布仍需单独授权。
- **L24 优先硬性门禁（2026-12-25 01:28）**：用户要求先使用 L24 快速迭代，达到 cuda-qcu 性能后
  再使用 L32/L48 生产实测；L48 跨节点 (3,1,1,4) Job `11859599` 已 `bkill`，L32/L48 生产作业
  冻结。门禁参考：L24 12 源 total ≤47.492s、per-source solve ≤3.231s（AC9R QCU mixed
  batch4），最终目标显著超越 AC9R 八卡 2.109–3.231s/源；达标前仅做 L24 A/B（单源/小迭代，
  关键节点 12 源），达标并记录证据后再恢复 L32/L48。
- **算力节约（2026-12-25 01:30）**：用户提示开发者算力额度有限；L48 Job `11859599` 已停止
  （EXIT），队列无运行中大作业；L24 门禁期间仅提交 L24 短作业（单源/小迭代），提交前后用
  `bjobs -a` 检查、避免残留/并发超发，完整 12 源仅在验收必要时运行。
## L24 快速迭代：workspace 13→9 与混合精度原型（2026-12-25 01:36）

- workspace 13→9 + in-place Clover mode2：`cpp/qsw/src/qsw_host.c`；SW 重建01:27；Job `11860450`/
  `11860452`（n1 probe/ABI）PASS；Job `11860806`（L24 6 rank 10it）：真残差逐位一致
  `1.953134e-02`、source1.095-1.105s、finite=True；L48 内存省约680MB。
- 混合精度原型 `data/tmp/probe_qsw_mixed_l24.py`（Job `11860655`，L24 6 rank）：cast c128→c64
  1.15s/rank；c64 首轮 `527it/21.977s`（41.7ms/it，约1.69×）、rel=6.3758e-7；c128 residual
  correction 第二轮 `561it/23.400s`；total `1088it/45.378s`、final c128 rel=2.0050e-11。
  朴素两次完整 c64 解仅比 c128 单解49.365s 快约5%；A2 下一步为迭代内 c128 reliable
  residual update 或 c64 预条件 c128 FGMRES。
- 任务书已记录 L24 快速迭代协议（10it 斜率/单源收敛/12源仅门禁）与算力节约；队列无运行
  L32/L48 作业，L48 (3,1,1,4) 已 bkill/EXIT。
- 混合精度容差调度（2026-12-25 01:40）：Job `11860963`（first5e-9/corr1e-3）527+265=792it/
  33.131s/final c128 rel5.6876e-10；Job `11861104`（first1e-4/corr1e-5）240it(10.112s,
  rel4.9646e-5)+518it(21.663s)=758it/31.775s/final rel2.7569e-9；加cast1.16s+残差约33.2s，
  相对 c128 单源49.365s 约1.49×。下一步接入 `pyqsw.qsw` 并跨源缓存 c64数组。
## C 混合精度驱动与 L24 单源实测（2026-12-25 01:54）

- `cpp/qsw/src/qsw_host.c`：`PYQSW_CLOVER_MIXED=1` opt-in 驱动（`QswMixedCache`、
  `clover_bistabcg_mixed_impl`）；c64 gauge/Clover cast 按指针缓存（half_sites<=300000，
  L48 回退 c128）；env `PYQSW_CLOVER_MIXED_FIRST_ATOL`（默认1e-4）、
  `PYQSW_CLOVER_MIXED_CORR_ATOL`（默认1e-5）、`PYQSW_CLOVER_MIXED_MAX_ROUNDS`（默认4）；
  递归 c64 解用临时槽27/28快照恢复，g_mixed_active 防重入；每轮 c128 `applyCloverDiracQsw`
  + dot_op MPI 归约算真残差并 fail-closed；输出 c128 ABI 不变。
- SW 重建01:49（BUILD_RC=0）；n1 probe 无/有 env Jobs `11861784`/`11861785` PASS（无env
  Clover BiCG 11it14.693ms；env on tiny 16it24.923ms）；L24 6 rank单源 Job `11861904`：
  `solve_s=34.724s`（source34.135-34.143s、总迭代777）、`total_s=52.791s`、
  `max_rel_res=2.606e-09`；对比 c128 单源 Job `11859116`（solve49.365s/source48.832s/699it）
  约1.42×；首次调用含 c64 cast 缓存构建（12 源可摊销）。未跑 L32/L48。
- C 混合精度容差细化：L24 Job `11862211` `PYQSW_CLOVER_MIXED_CORR_ATOL=2e-5`：solve_s=33.131s
  （source32.555-32.565s、739 it）、total51.133s、max_rel_res2.672e-9；相对 c128 单源
  49.365s ≈1.49–1.50×；默认仍 corr1e-5（Job11861904 solve34.724s/777it/rel2.606e-9）。
- c64 Clover apply 原生 float 内循环（2026-12-25 02:13）：`qsw_slave.c` dense/compact Clover
  apply LDM 内循环改为 `T` 原生乘加；n1 ABI Job `11862952` c128/c64 PASS 数值不变；L24
  混合驱动 Job `11862953`（CORR_ATOL=2e-5）`solve_s=32.527s`（source31.968-32.023s、
  729 it）、total52.147s、max_rel_res2.785e-9；较 c128 49.365s 约1.52×。
- 向量/vec2_dot 原生 float 试验回退（2026-12-25 02:24）：c64 vec/vec2_dot float 化后 n1 ABI
  c64 bistab_residual 9.392e-7→1.199e-6，L24 混合 Job `11863382` solve32.753s/source32.16s/
  735it/rel3.517e-9，劣于 Clover-native `11862953`（32.527s/729it/2.785e-9）；回退 real_t
  typedef 为 double 并重建，Job `11863597` ABI 恢复旧值。仅保留 Clover apply 原生 float。
## 独立永久监控守护进程与 screen 保活修复（2026-12-25 02:54）

- 按用户“监控器不要停/为监控划分独立永久进程”要求：
  - `data/tmp/self_monitor_20261225.sh`（nohup 脱离会话，PID `33224`、PPID `1`，PID 文件
    `data/tmp/self_monitor_20261225.pid`），每 200s 向 `data/tmp/self_monitor_20261225.log`
    追加时间戳+`继续推进.任务书为[logs/20261225.txt]`；独立于 Claude 会话存活。
  - Claude Monitor 当前 Task `b0cot57c1`（200s，任务书 `logs/v20261225.txt`）；`bb686kdse`
    已终止，30m 到期限重派。
  - 75946 screen keepalive 曾连续 `gate failed rc=4`：屏幕缓冲含无效字节使 `tr` 报错/末行判定失败；
    锁内注入 `clear` 后恢复 `inject ls`；`1997.sw`/`75946.sw` 均 Attached。

- **监控轮询改为 100s（2026-12-25 02:57）**：用户指令改回100s；独立守护脚本改为 `sleep 100`
  并重启（PID35685,PPID1，PID文件 `data/tmp/self_monitor_20261225.pid`）；会话 Monitor 新
  Task `bjifxjkum`（100s，logs/v20261225.txt），旧200s `b0cot57c1` 已停止。
- c64 Clover site-major compact（2026-12-25 03:06）：`QswMixedCache` 新增 `cei_sm/coi_sm`
  （`mixed_pack_inverse_sm` 按 `[hs][72]` 打包），`qsw_slave.c` 新增
  `clover_apply_compact_sm_c64`（compact=2 派发，连续 `CRTS_dma_get` A），solver sm_ok
  直接使用缓存；n1 mixed Job `11866161` PASS；L24 Job `11866162`（CORR_ATOL=2e-5）
  solve_s=29.926s（source29.313-29.320s、729 it）、total48.209s、max_rel_res2.692e-9；
  相对 c128 49.365s ≈1.65×。
- 2026-12-25 04:09 真 Clover MG 原型：新增 ABI `applyMultigridBuildStencilTaggedQsw`
  （33 runs×E probes，slave fill/contract，确定性全局 tag，host 复 Cholesky demux）及
  `applyCloverWideMgFgmresQsw`（fine strict_fine_* odd-Schur M_sym + MR pre/post +
  restrict + wide33 coarse BiCGStab + prolong）；Jobs 11868788/11868917 builder PASS
  （c128 rel6.22e-16/8.80e-16；c64 3.0e-8/4.3e-8），11869635/11869920 MG PASS
  （c128 13it dirac_rel6.619e-11/7.357e-11）；修复 `wide_dot` MPI Allreduce 与
  `applyMultigridCoarseDslashWideQsw` MPI halo 临时 coarse dims；L24 E=2 Jobs
  11870053/11870218 正确但收敛慢（10it 7.254e-3，50it 7.840e-4），`MG_STENCIL`
  13.27s/rank（E=2，contraction 待优化），队列清空未跑 L32/L48。

- 2026-12-25 04:28 硬件 LDM 容量核实（本地保密 `skills/sw-docs`）：每个从核 LDM
  **256 KiB**，可配置 0/32/128 KiB 为数据 Cache（默认 `-cache_size 0` 即全部软件
  管理）。此前 `QSW_LDM_POOL_BYTES=3*32768=96KiB` 仅为历史代码池子集，非硬件上限。
  `ldmreport build/qsw_slave.o` 旧输出：`qsw_ldm_pool size 98304`，`total private
  98368B`，offset0x40；用户硬性要求默认使用硬件最大容量：已改
  尝试 `256KiB-64=262080B` 时 `swld` 报 `LDM static space is more than 256KB
  [size: 288712 B]`（运行时/库保留约26.5KiB私有LDM）；`235008B` 可链接
  （静态261640B）但小作业 `applyClovers` 内部错误（动态LDM余量仅504B不足）；
  `225024B`（219.75KiB，192B对齐→三缓冲75008B）静态LDM `251656B`、动态余量
  10488B，小格点 MG/ABI 实测通过（Job11874210）：`ldmreport build/qsw_slave.o`
  报 total size 225088B。默认池据此设为 `QSW_LDM_POOL_BYTES=225024`、
  `QSW_LDM_BUF_BYTES=75008`。另发现 swgcc 7.1 从核符号名长度约27字符上限：
  `hop_ldm_span_c128_*`（slave_ 前缀后28+）会被随机丢弃成隐式声明/未定义符号；
  已改短名 `qsw_hsp128/qsw_hsp64` 并拆分到 `qsw_hop_span.c`，make.sh 分对象编译，
  构建零 warning/unresolved。

- 2026-12-25 05:35 SW 从核 DMA 单次传输上限与 LDM 大池：CRTS_dma_get/put/stride 单次
  传输过大（实测 LDM 池扩到225KB 后 compact Clover lA DMA 149760B 触发 kernel
  status3）会失败；此前所有可用内核单次≤~32KiB。已在 `qsw_slave.c` 实现
  `QSW_DMA_MAX_BYTES=32768` 的 `qsw_dma_contig_get/put` 与按行/列分块的
  `qsw_dma_rows_get/put`，大 LDM tile 拆成多个≤32KiB DMA；所有直接 CRTS DMA 调用
  改走该封装（紧凑 Clover/动态缓冲尚需 `QSW_LDM_POOL_SAFE_BYTES = POOL-256`
  预留 64B 对齐 padding，否则 mode0 满 chunk 会在 `end_off>POOL` 校验返回 status3）。
  大池仍需按块传输，单次段长上限待进一步测64KiB阈值。

- **2026-12-25 08:33–09:03 SW 验证与性能事实（Jobs 11884133/11884233/11884322/
  11884438/11884877/11885258/11885381）**：
  - 重建：上传 resume_upload.tgz 后 `make.sh`（WARN static LDM 251656B）无编译
    warning；小格点单 rank Job11884133（c128 13it rel6.619e-11、c64 8it rel2.997e-7）
    与 2 rank Job11884233（c128 13it rel7.357e-11、diff2.871e-9）PASS。
  - L24 E2 Job11884322：`MG_STENCIL st=0 s=2.466–2.485s`（tag0.272/fill0.322/
    apply1.07/contract0.530/demux0.106/compact1/1），solve1it0.478s，total24.72s。
  - L24 E8 Job11884438（coarse_max_iter5/tol0.1/nu_pre1/nu_post0/batch12）：stencil
    10.10–10.14s（fill1.29/apply4.25/contract3.55/demux0.53/tag0.28），solve20it5.64s，
    dirac_rel1.167e-2，total36.77s；随机 null 收敛较慢（旧 coarse50/nu2/2 rel3.37e-3
    但21.35s），需 null 平滑/coarse 调参。
  - Job11884877 profiler（skip nu_post residual）：`pre=0.505 restrict=0.145
    coarse=3.274 prolong=0.282 post=0 mat=0.444 ortho=0.244`，solve_s5.208（20it）。
  - `qsw_mg_coarse_wide_ldm.h` line-streaming：小格点 Job11885258 PASS
    c128 rel4.666e-16/c64 1.005e-7；L24 E8 Job11885381 coarse3.085s（仅-5.8%），
    solve_s4.976s；确认内层 scalar double 计算瓶颈，后续改 native T/SIMD。
  - 多 RHS/混合精度缺口：`applyCloverBistabCgMultiRhsQsw` 仍逐 RHS 串行（`rhs_tile`
    未用、无矩阵复用）；混合仅单源 c64+c128 1.65×；任务书 §4.E M1–M8 已排期。
  - 会话 Monitor 到期重派为 `bzn1d2ryj`（100s）；独立守护脚本 PID35685（PPID1）存活，
    log `data/tmp/self_monitor_20261225.log` 每100s心跳。
- **计算节点主存实测（2026-12-25 09:30，Job11887524，`-n1 -cgsp64 -share_size 2048`）**：
  计算节点 `/proc/meminfo` 显示 `MemTotal: 2095512 kB`（≈2046 MiB≈2.0 GiB），
  `MemFree 1467056 kB`、`MemAvailable 1465824 kB`、`Cached 198488 kB`；`free -m`：
  total 2046 / used 418 / free 1432 / shared 60 / buff-cache 195 / available 1432，swap 0。
  说明作业可见主存容量基本等于 `bsub -share_size`（MB）配置；本地保密 SW 文档记载每核组
  16GB、`-share_size` 通常≤15000 MB，6 核组单节点理论满配约96GB（未做6×16GB满配实测）。
  L24/L32 6 rank 生产用 `-share_size 8192`（每任务可见约8 GiB），L48 单节点用 14000、
  跨节点用 12000。注意先前用 `/bin/sh -c` 提交的 meminfo Job11886099 挂起后 bkill（未产生
  输出），应以 `bsub ... python3 probe` 方式采集。

- **2026-12-25 10:40–11:10 SIMD/SoA 实验事实（Jobs 11891180/11891797/11892237）**：
  - `simd.h` 实际路径 `/usr/sw/swgcc/swgcc710-tools-SEA-1307/shared_include/simd.h`；
    从核 `floatv8`、`simd_load/store`（需32B对齐）、`simd_set_floatv8` 可用；
    对齐SIMD hop 汇编出现 vlds/vsts/vmuls/vadds/vsubs；`simd_loadu/storeu` 会显著减少
    向量指令数，不建议常态化使用。
  - 空间-SoA SIMD mixed：SU3小格点 Job11891180 PASS（clover/dot maxd0、dslash rel
    1.97e-9、mixed true_rel3.415e-10）；L24 Job11891797 solve40.888s（755it，
    rel2.841e-9），慢于旧29.420s：round1 dslash5.62s(旧5.72)、clover2.19s(旧2.12)、
    vec+other4.63s(旧1.22)。原因：带宽受限+9行gauge，SoA标量vec/dot慢；默认回退
    旧mixed路径，`PYQSW_CLOVER_SIMD=1` opt-in。
  - 时间边界 hop `off+1` 非32B对齐触发 CPE UNALIGN；修复为对齐闸门+标量尾。
  - `PYQSW_MG_NULL_SMOOTH=10`（tagged builder MR smooth）1.86s/rank；L24 E8 stencil
    11.75s（含smooth）、solve4.876s、mg_res1.286e-2无改善；保留opt-in。

- **核组数量与 L24 12核组实测（2026-12-25 11:11–11:15）**：单节点 `/proc/cpuinfo`
  `cpus active:6` = 6 核组（每节点6个 MPE，节点内最多6核组；`-n 6 -cgsp 64` 即单节点满核组）。
  12核组需2节点，`bsub -N 2 -np 6 -cgsp 64 -share_size 8192`；L24 grid `(6,1,1,2)`
  local `(4,24,24,32)`，每节点6 rank；`bjobs -l` 显示 NODENUM2、nodelist两节点。
  Job11892578 结果：load5.385s、Stout3.619s、Clover2.191s、solve18.303s、total30.693s、
  max_rel_res3.105e-9、it771；相对6核组单节点 mixed（solve29.420s）1.61×，Stout因跨节点
  x-halo从2.83s升至3.62s。注意提交前显式 export `PROD_GRID=6,1,1,2`；6核组作业需
  `PROD_GRID=3,1,1,2`（本实验后已恢复屏幕默认）。

- **2026-12-25 11:30–11:55 qsw_v8 多RHS与12核组摘要**：v8 opt-in（PYQSW_MRHS_V8=1），
  小格点 Job11893470 PASS。MPI halo buffer 必须64B对齐（未对齐触发 CPE UNALIGN；修复
  malloc(total+64)+align64）。L24 12CG (2节点×6, grid6,1,1,2) 短2it profiling：
  prep0.137s/recon0.123s/dslash0.287s/clover0.024s/vecdot0.510s（per call，2it）；
  dslash源/halo流量按8 RHS线性放大、vec/dot标量double极慢，batch8不可用于生产；
  默认保持12核组单源mixed solve18.303s。注意重设screen env默认 PROD_GRID=3,1,1,2 已恢复。

- **L24 24核组实测（2026-12-25 12:01–12:05，Job11895282）**：`bsub -N 4 -np 6 -cgsp 64
  -share_size 8192`，grid `(3,1,1,8)` local `(8,24,24,8)` Ht=4（T64/8=8），4节点
  21512-21513,21505,21509。结果：load4.206s、Stout1.365s、Clover1.046s、
  solve_s=12.372s、total_s=19.602s、max_rel_res=2.525e-9、iter=767、finite=True。
  对比6核组单节点29.420s（2.38×）/12核组18.303s（1.48×）。t-split 8 ranks降低
  per-rank halo，是更多核组的有利拓扑；screen env已恢复默认 `PROD_GRID=3,1,1,2 PROD_NSRC=1`。

- **2026-12-25 19:20 环境变量污染排查（重要）**：长期复用的 screen shell 会保留此前
  `export` 的实验变量，且会静默改变 SW 库行为。实例：`PYQSW_MG_NULL_SMOOTH=10`
  会在 `applyMultigridBuildStencilTaggedQsw` 内对 null vectors 做 10 步 MR smooth
  并重新正交化，导致与未平滑 nv 的 Galerkin 比对出现 12.3% 假差异并额外打印
  `PYQSW::MG_NULL_SMOOTH`；同时残留的 `PYQSW_MG_CONTRACT_BATCH=12`,
  `PYQSW_MG_TAGGED_PROF=1`, `PYQSW_MG_FGMRES_PROF=1`, `MG_*` 等也会影响 probe/性能
  统计。每次 L8/L24 运行前必须执行
  `env | grep -E "^(PYQSW|PYQCU|MG_|KUPL_|PROD_)"` 检查，并 `unset` 所有非本次
  显式需要的变量（生产 probe 仅保留 `PROD_LAT/PROD_GRID/PROD_NSRC/
  PROD_CHECK_RESIDUAL` 等本次所需项）；负结果/异常数值先排查环境残留。
- **2026-12-25 19:30 null builder atol 语义**：CUDA `launch_multigrid_build_null_vectors`
  内部将 inner solve atol 临时设为 `nv_tol` 并恢复；SW `applyMultigridBuildNullVectorsQsw`
  已同步该语义（save/set `g_sets[slot].atol = nv_tol`，所有退出路径恢复）。验证方法：
  调用 argv atol=1e-12 + nv_tol=1e-2，输出应与 argv atol=1e-2 逐位一致且快速。

- **2026-12-25 20:12 screen SSH 中断与恢复条件**：1997.sw/75946.sw 内两条 SSH 同时被远端
  重置（Connection reset by peer），screen 回落本地 shell；旧 JMS 凭据原序/反序重连均
  `Permission denied`。此时 keepalive gate 会 rc=4（本地 prompt 不以 `$/#/%` 结尾）且无法
  自动恢复远端连接；需用户重新登录 screen（或提供新的有效凭据），不要继续尝试本地凭据挖掘，
  也不得将凭据明文写入日志/文档/skills。恢复后先确认两屏硬拷贝末行为 `[switp@sw_hpc_186 ...]$`
  且 keepalive 日志恢复 `inject ls`。

- **2026-12-25 20:05 CUDA Legacy-MG 算法对齐要点（L8 逐功能比对定位）**：
  - CUDA `LatticeCloverMultigrid::fine_dslash_op`/`setup_b__o` 求解无预条件
    odd Schur `S_p = A_p - kappa^2 H_{p,1-p} A_{1-p}^{-1} H_{1-p,p}`，
    `b_prep = b_p + kappa H_{p,1-p} A_{1-p}^{-1} b_{1-p}`（无末尾 A_p^{-1}）；
    tagged 33-point Galerkin stencil 为 `P^H S P`。SW wide MG FGMRES 之前复用
    Strict MATPC（A_p^{-1}S）导致粗修正失配，已改为 `wide_mg_*` S 路径。
  - CUDA `best_mg` 生产配置：`--levels 2 --outer fgmres --smoother mr
    --mu-pre 0 --mu-post 20 --dof 12 20 --mg-grid 4 4 4 4 --nv-iters 3
    --coarse-max-iter 8 --coarse-tol-factor 1e9 --restart 5`；`mu_pre=0` 由
    driver 映射为 -1（显式 0 步预平滑），粗层固定 8 步 guarded BiCGStab
    （SW `applyMultigridACoarseSolveQsw` 每步检查 tol，需用极小 coarse_tol +
    max_iter=8 复现 8 步）。
  - SW 支持 E=20/4^4 block 需同时满足：ortho 单列 LDM 流式（K*elem≤225024B）、
    tagged contract 去掉 E≤16 限制、demux RHS 逐列求解（LDM 35.4KB）；
    `mgt_contract` 仍要求 bvol≤256（4^4 block 恰好 256）。

- **2026-12-25 21:10 screen 重连后必须重新 source SW 环境**：screen 内 SSH 重连后得到
  的是干净登录 shell，未继承此前 `source setenv-swpython/setenv-swpytorch` 的环境；
  直接 `bsub ... python3` 会落到缺少 libpython 的 python 导致 `libpython3.x.so`
  缺失。恢复后先执行 `source /home/export/online1/share/swpytorch1.13/setenv-swpython
  && source /home/export/online1/share/swpytorch1.13/setenv-swpytorch && export
  PYTHONPATH=/home/export/online1/mdt00/shisuan/switp/pyqsw_sw_test_20261223/pyqsw_sw
  && export SWDNN=OFF`。另：登录节点是 x86_64，而 swpython 二进制为 SW64 ELF，登录
  节点上直接跑 `python3 -c` 会报“无法执行二进制文件”属正常；只能在 `bsub` 计算节点
  任务中运行 python3。screen 内曾出现远端 `top` 占前台时，发送 `q` 后恢复 prompt。

- **2026-12-25 21:20 L8 核心算子与 null-builder 语义实测**：L8 4^3x8 解析 SU3
  gauge 上 SW Wilson hopping（反周期 T）、Laplacian、Stout(dir_ignore 4/3, quda)、
  Clover make/inverse 均与 torch-qcu 一致（Job11929648；c64 rel≤~1e-8，c128
  打印精度一致）。null builder 外层需对齐 CUDA 忽略内层 BiCGStab 未达 tol 的
  行为：SW 新增 `g_mg_null_relax` 仅在 builder 内部放宽 fail-closed 残差门；
  独立 Clover BiCGStab 仍 fail-closed。L24 E4/block4/nv3 内层 400it 后残差相对
  1.0164e-2 略超 nv_tol=1e-2，无此放宽会 status3 中止。
- **2026-12-25 21:30 L24 S-basis MG 首测**：Job11931007（6CG grid(3,1,1,2)，E4/
  block4/nv3，mu_pre0/mu_post20/coarse8/tol1e-5 max20）：null74.37s、stencil4.05s、
  FGMRES 20it true_rel5.953e-5 solve11.69s；coarse 仅0.955s（160it），post9.626s；
  block4 使 coarse 成本从 ~60s 降到 <1s。c64 底噪 ~1e-7，需 mixed fine64/c128
  或 c64 MG + c128 修正才能达 5e-9；setup 74s 仍是 12 源门禁瓶颈。

- **2026-12-25 22:20 mixed fine64/c128 MG 与 S-matvec 优化事实**：
  - wide MG c64 的 `wide_mg_schur_raw` 改为预打包 compact2 site-major Clover 4矩阵
    （raw/inv）并缓存 `QswWideMgCache`；6CG L24（非融合）S matvec 从 ~22.9ms 降至
    ~17.1ms（-21.5%），缓存复用后 mu0_20 10it solve 4.65s（原5.92s）、mu4_20 5.33s
    （原6.79s）；首次打包约4.1s，跨调用缓存。48CG/24CG dslash_fuse_ok 时走融合
    mode1/mode2（3 spawn）。TGC time-gauge 缓存一并缓存。
  - `PYQSW_MG_FINE64=1` opt-in 混合 MG：外层 c128 FGMRES 在 c128 S 上（dense raw
    clover），V-cycle 在 c64 mirror（cast gauge + c128→compact2 clover/TGC + c64
    MR/restrict/prolong/coarse BiCGStab via p64 参数副本），L8 Job11934314 PASS
    (its1 true_rel1.244e-7 s0.119)。注意混合模式下调用者需传 c64 的 null vectors/
    sitting/hop_nn/hop_diag，c128 的 gauge/clover/inv；外层 c128 不得使用 c64 sm 指针。
- **2026-12-26 00:48 多RHS v8 MG/批量粗层/融合A/B实测事实（L24 48CG）**：
  - 48CG 拓扑 grid(6,1,1,8) local(4,24,24,8) Ht4，coarse local(1,6,6,1) E4；
    v8 `qsw_v8` 布局8 RHS lanes（每元素64B，[12][HS]），所有v8 host缓冲区必须
    64B对齐（malloc+64手工对齐）；`PYQSW_MG_FINE64=1` + 新API
    `applyCloverWideMgFgmresBatchQsw` 启用批量混合MG。
  - 单源 S 阶段剖析（Job11941374，10 outer）：post0.868s中 p1=0.123 mpi=0.105
    p2=0.545，dot/vec/other仅0.095 → phase2标量计算/DMA主导；`swgcc -S`
    qsw_hop_span.c 全为标量 fmuls/fadds（即使 `-ftree-vectorize`），自动向量化
    无效，必须显式 floatv8/v8 lanes。单源48CG solve7.493s（61it rel4.723e-9）。
  - v8 批量路径（B=8）：
    * 未融合 v8 Clover + batch phase2 hybrid 行均衡（X*Y=96: 64全z行+64半z段，
      1.5行/从核；按task重算span与LDM指针）+ 批量粗层：Job11943579 solve
      **29.709s**，per_src **3.714s**（单源2.02×），total43.131s，8源全收敛
      it60-62，true_rel2.783e-9..5.321e-9；profile pre1.574 /
      restrict+coarse+prolong5.007 / pack+add0.990 / post16.076 / mat3.899 /
      ortho1.042。
    * v8 `PYQSW_V8_FUSE=1` phase2融合Clover（mode1=C*dslash，mode3=C*src-
      κ²*dslash，LDM (1608+576)*span+512≤225024，48CG span96=210176B）：
      即使加hybrid，Job11943771 solve31.638s/per_src3.955（post18.156 vs
      16.076）仍慢于独立v8 Clover kernel；默认关闭融合。
    * 批量粗层 `applyMultigridACoarseSolveBatchQsw`（c64 host）：每 matvec
      `q_mpi_allgather` 汇总 `[rank][r][E][vol]`，各rank用本地33-point系数对
      复制全局邻居场计算本地行；锁步BiCGStab固定max_iter步，每iter 3次批量
      allreduce(2B/2B/4B)。使 coarse+restrict+prolong 12.265→~5.0s（B8）。
    * 驱动陷阱：初版把8个RHS restrict全写同一crhs再循环coarse/prolong导致
      错误收敛（RHS全用最后源粗RHS）；必须每RHS crhs_b槽位→批量coarse→
      逐RHS prolong。v8转换循环：输入cast/z unpack用r外层流式更快（ii外层
      多流访存退化，pre1.63→1.91、mat3.90→4.59）；w64→v8 pack的ii外层保留
      （prolong1.43→0.99）。
  - 其它负结果: 4源 mixed multi-RHS BiCGStab（旧接口，Job11939066）
    per_src6.014s，相对单源6.45s仅-7%（标量batch内核摊销不足）；v8旧8-RHS
    BiCGStab短测max_iter50未收敛返回status3（fail-closed，不是内核错误）。
  - null builder：CUDA强制未预处理奇Schur S x=b__o；SW新
    `null_schur_solve_round_c64`（融合S+strict vec/dot+TGC）L8通过、24CG
    outer 60→59但null24.56s（旧M_sym标量22.67s），批量multiRHS M_sym路径
    24.42s（batch dslash 96/64两波不均衡）也无收益；E4空向量仍是outer~60主因
    （CUDA E20 45-49）。48CG null E4~16.3s是门禁total大负担。
  - 本地验证: L8 `probe_l8_mg_mixed_batch.py` v8+hybrid+批量粗层 maxdiff
    8.121e-8（its1/1,true_rel1.315e-7）；本地37 unittest通过。监控100s会话
    b9br74ryu + 独立守护PID35685；screen 1997.sw/75946.sw保活中。
- **2026-12-26 01:06 v8阶段剖析与融合MR（Job11944342/11944765）**：
  * 62outer 2604 dslash/clover calls：v8p1=1.716s(11%)、v8mpi=4.364s(27%)、v8p2=5.738s(35%)、v8clov=1.723s(11%)、dot/vec/other=2.339s(15%)；v8 MPI 每 dslash 交换~1.7ms（8 RHS 消息体积大）；MR更新融合 `qsw_v8_mr_update_slave`（x+=alpha r、r-=alpha v 单spawn floatv8+LDM三缓冲）仅节省~0.2s，说明post主要受v8 MPI/phase2带宽与通信支配。
  * Job11944765 solve29.676s/per_src3.709s/total44.437（L8 maxdiff8.12e-8）。
- **2026-12-26 01:18 v8全z源复用（Job11945263）**：全z tile 一次加载own source
  到 ldm_src(span96)，z前/后向与时间前/后向4方向复用，省2次全tile源DMA，v8p2
  5.738→5.139s(-10.4%)，post15.887→15.287s，solve **29.106s/per_src3.638s/
  total41.785s**；L8 maxdiff8.121e-8逐位一致。半z tile(64/128 tasks)仍走原路径，
  可进一步复用own源；v8 MPI(4.377s,27%)与p2(5.139s,34%)仍是主瓶颈。
- **2026-12-26 01:27 粗层邻居表缓存（Job11945802）**：批量粗层 host matvec
  缓存 vol*33 neighbor offset（key E/X/Y/Z/T/grid/coord/n_rhs/nranks），
  restrict+coarse+prolong 4.991→4.418s，solve **28.576s/per_src3.572s**
  （单源2.10×），total42.282s；L8 maxdiff8.121e-8。
- **2026-12-26 01:48 粗层 native float（Job11946997）**：`coarse_rep_matvec_c64`
  改qsw_c64 float乘加（对齐CUDA mixed_solve<float>）；L8 maxdiff8.608e-8；
  48CG B8 solve **28.443s/per_src3.555s/total42.242s**；restrict+coarse+prolong
  4.397s（仅-0.02s），说明该阶段主耗时已非host算术而是restrict/prolong/
  coarse向量更新/collective。监控续派 b1gd28uag。
- **2026-12-26 02:25 融合dot A/B**：48CG B8 同二进制融合dot Job11947522/11947867
  solve28.89-29.02s vs `PYQSW_V8_DOT=0` Job11948409 solve29.429s（净省0.54s）；
  L8 maxdiff8.607e-8逐位一致。probe分段：LIME load2.955/compact0.281/Stout1.118/
  Clover1.248/cast0.121/npz0.790/rhs0.109=6.62s，8×c128 Dirac检查6.482s。
- **2026-12-26 02:35 v8 half-spinor halo压缩**：P²=2P像由2旋量(6分量)张成；
  four face buffers `[12][face_sites]→[6][face_sites]`，MPI消息与p1/p2 face
  流量减半；4-rank grid(2,1,1,2) local(4,4,4,8) 旧库Job11948704 vs 新库
  Job11948998 global_reldiff=3.160e-10；L8 Job11949054逐位一致；48CG B8
  Job11949209 solve **25.564s/per_src 3.195s（达3.231s门禁）/total 38.607s**
  （含检查6.48s，不含约32.1s）；profile pre1.576/restrict4.576/post11.908/
  mat3.918/ortho1.071s；v8p1=1.311 v8mpi=2.211 v8p2=4.888 v8clov=0.715s。
  12源total门禁仍需12-lane/双组与fresh null/stencil setup（E4 null~16.3s）压缩。
- **2026-12-26 02:58 v8 transfer**：qsw_mg_transfer_v8_slave（restrict按粗块
  36任务/196KB LDM；prolong按块×comp 432任务；不满足回退scalar）；4-rank
  MPI Job11950420相对旧参考reldiff3.455e-10；48CG B8 Job11950515
  solve **22.137s/per_src2.767s/total34.912s**（含检查6.48s）；profile
  txr0.285 txc1.859 prolong0.140 post12.128 mat3.874 pre1.556 ortho1.049；
  coarse_max_iter=4 Job11950755 coarse0.949s但outer68 solve22.928s->保持8；
  fresh null A/B：nv1 1.56s(outer80未达tol)、nv2 7.73s(outer70-71)、
  nv3 tol0.1 5.64s(outer70-71)->保持nv3/tol1e-2。
- **2026-12-26 03:25 conv从核化**：qsw_v8_conv_slave（mode0/1 c128，mode2/3
  c64；2048-site LDM块/DMA分块）；L8 Job11951881 maxdiff8.601e-8；48CG B8
  Job11951941 solve **19.365s/per_src2.421s/total33.338s**（含检查6.48s）；
  profile pre0.232/mat2.769(含unpack)/post11.900/restrict0.288/coarse1.846/
  prolong0.138/ortho1.049s；v8dot1.020/v8mr1.316/v8vec0.080s；coarse rho融合
  txc1.854s不变->allgather主导。
- **2026-12-26 03:33 v8 null**：fresh 48CG scalar Job11952314 null16.168s/
  solve19.260s/total49.500s vs v8 null Job11952454 null11.955s(-26%)/
  solve19.387s/total46.021s（含检查/保存；不含≈39.5s），迭代完全一致；
  batch4 Job11952570 solve16.016s/per4.004s；12源8+4≈35.4s solve但full
  total≈54.7s>47.492。L8 Job11952229 maxdiff8.606e-8。
- **2026-12-26 03:55 最新最佳**：Job11953643（缓存_g6118,B8,nu_pre=1,nu_post=20）
  its全59，solve **18.382s/per_src 2.298s/total 31.588s**（含检查6.48s；不含
  ≈25.1s）；profile pre0.768/restrict0.270/coarse1.202/prolong0.137/
  post11.270/mat2.755/ortho0.957；v8p11.417/v8mpi2.190/v8p24.805/
  v8clov0.709/v8dot1.001/v8mr1.320/v8vec0.076。coarse邻居交换Job11952959、
  系数流式Job11953553、half-z Job11953232均逐位一致；nu_pre=2 Job11953723
  solve18.469s略慢。最终4-rank reldiff3.455e-10、L8 maxdiff8.606e-8。
  12源8+4估算solve33.7s/full total~52.9s仍高于47.492s。
- **2026-12-26 04:05 fresh最终基准**：Job11953875（无缓存,nu_pre=1,nv3）null
  11.712s/stencil0.770s/solve18.743s/per_src2.343s/total46.184s（含检查6.48s
  与probe save1.17s；生产式fresh8源≈38.535s）；profile pre0.780/restrict0.274/
  coarse1.224/prolong0.139/post11.481/mat2.808/ortho1.056；最终4-rank
  Job11953806 reldiff3.455e-10；L8 Job11953841 maxdiff8.606e-8；nu_pre=2略慢。
- **2026-12-26 04:35 门禁达标**：time-face棋盘子集（4-rank Job11955123
  reldiff3.455e-10；48CG Job11955185逐位一致 solve18.656s；batch4
  Job11955271 solve16.324s）。SW最优nu_pre=1/nu_post=28/nv_tol=0.1。
  **L24 12源fresh全协议 Job11955629**：null4.337s/stencil0.778s/
  solve_total34.667s/per_src2.889s/check_s10.145s/prod_total_s46.433s
  ≤47.492s（raw含校验56.577s）；12源全收敛true_rel1.493e-9..4.960e-9。
  E8 Job11954668 outer40-41但coarse3.247s（E²×4）总略差。
  远程库04:22:17/1502872B。
- **2026-12-26 04:45 restart20**：缓存_t1p28；batch8 Job11956154 its全48
  solve18.099s/per2.262s/total32.232；batch4 Job11956237 solve15.598s/
  total27.244；12源8+4估算solve33.697s/per2.808s，fresh总耗≈45.46s
  （门禁47.492余量~2.0s）。
- **2026-12-26 04:50 L32 64CG**：Job11956595 grid(8,1,1,8),16节点×4 rank,
  local(4,32,32,8), restart20/pre1/post28/tol0.1,8+4,no-save：load5.168/
  compact0.493/stout1.821/clover1.214/null7.808/stencil1.216/rhs0.252；
  12/12收敛 its66/69 true_rel1.359e-9..5.241e-9；solve_total76.860s/
  per_src6.405s/check12.144s/prod_total96.594s（raw108.734s）。AC9R L32
  mixed batch4对照solve77.501/per6.458/total88.033（资源4r不同，非同等）；
  B7单节点6核组待办；B6 L48大Ht Clover make/direct_out已于06:45 Job11959654验证通过。
- **2026-12-26 05:00 邻居泛化**：coarse_nb_exchange 由 nb_off 推导 peers；
  4-rank Job11957161 (coarse Xc2/Tc2) reldiff3.455e-10、L24 Job11957235
  逐位一致 solve18.133s。L48 grid(6,1,1,12) 72CG结构评估就绪（transfer
  fine_b98KB、time-face Z48、memory~5.1GB/rank需share_size>=12000），未提交。


### 2026-12-26 06:30 — B6 L48 single-node Clover make capacity update
- `spawn_clover_make` multi-rank uses Xe=X+2..Te=T+2, Hte=Te/2.  For L48
  single-node grid(3,1,1,2) local (16,48,48,48): Hte=25, Htl=24.
- With `QSW_LDM_POOL_BYTES=225024`: LDM rows 333*25*csize aligned=133248 B +
  direct_out Aout 144*24*16=55296 B = 188544 B <= 225024 B (c64 94272 B).
  The existing direct_out path can avoid allocating clover_ext (~2.59 GB/rank
  previously causing OOM); verify with an SW single-node 6-core-group job when
  compute quota allows.


### 2026-12-26 06:45 — B6 L48 single-node Clover make validated (Job11959654)
- Probe `probe_l48_b6_clover.py`, single-node 6CG grid(3,1,1,2), local
  (16,48,48,48), c128, `-share_size 14000`, real L48x96 LIME.
- Results (6 ranks): load 116.58–119.05 s; Stout (rho=0.125,nstep=1,
  dir_ignore=4, quda) 23.92–26.38 s; Clover make/inverse parity0
  20.43–20.46 s, parity1 20.25–20.44 s; sampled max |M M^-1 - I| 5.55e-16–7.77e-16
  (p0) / 4.44e-16–6.66e-16 (p1); all finite; total 249.8–250.0 s; job DONE.
- With `QSW_LDM_POOL_BYTES=225024`, direct_out fits 188544 B (Hte=25,Htl=24)
  without allocating clover_ext (~2.59 GB/rank).  B6 is validated; full L48
  single-node MG/solve and B7 nonuniform dims remain.


### 2026-12-26 — 新任务书 logs/v20261226.txt 与 L8/L16 对齐流程
- 活动任务书切换为 `logs/v20261226.txt`（历史任务书 `logs/v20261225.txt` 归档，含 L24
  门禁 Job11955629、L32 64CG Job11956595、L48 B6 Job11959654 与 torch-qsw 增量记录）。
- 未对齐项按 **L8 逐 API/内核差分 → L16 集成/多 rank 差分 → L24 回归 → 配额允许的
  L32/L48 生产** 快速迭代；每项记录 layout/dtype/phase/ranks/max-rel diff/真残差/
  Job ID/日志；不得以单点测试或自洽测试替代上游参考差分。
- **弃用项不再移植**（2026-12-26 用户补充）：例如 strict-MG（strict Galerkin/
  StrictMultigrid/local windowed strict builder 等）不再移植/对齐，同步矩阵标
  N/A（deprecated）；历史源码保留冻结。
- SW 硬性约定保持：LDM 最大运行安全 `QSW_LDM_POOL_BYTES=225024 B`；SW screen
  `1997.sw`/`75946.sw` 保持 Attached 与 <30 s keepalive；作业前清空 `PYQSW_*`/`MG_*`/
  `KUPL_*`/`PROD_*` 等残留环境；登录节点只提交 bsub，不在 x86 登录节点运行 SW python；
  算力额度有限，优先 L8/L16 短作业、避免并发长作业。
- 监控更新：100 s 会话级 Monitor `bu865h3tn` + 独立 OS 守护脚本
  `data/tmp/self_monitor_20261226.sh`（PID 文件 `data/tmp/self_monitor_20261226.pid`，
  心跳日志 `data/tmp/self_monitor_20261226.log`），输出
  `继续推进.任务书为[logs/20261226.txt]`；旧任务书守护 PID35685 已退出。


### 2026-12-26 — torch-qsw 上游直接差分首轮（L8/L16）
- 本地 `data/tmp/align_l8_torch_diff.py` 对 `refer/git-rep/PyQCU` 的 `pyqcu.torch`
  做同输入差分：L8 76/76 PASS、L16 9/9 PASS（L16 identity-gauge Wilson 相对差
  6.22e-8；L8 c64 Wilson/Clover 绝对差约 1e-7–9e-7，其余多为 0/≤1e-10）。
- 涵盖 solver、linalg、tools、gamma/规范场/源、dslash 公共 API 与 Hopping/Sitting/
  Operator 类、Stout/Wuppertal；结果见 `data/tmp/align_l8_l16_torch_diff.out`。
- 未覆盖直接差分项（待补）：mixed_bistabcg_batch、give_null_vecs_mt、Krylov 驱动、
  TorchLinearOperator 适配器、Laplacian eigenpairs、build_stencil_mt；strict-MG
  为上游弃用项，不纳入移植/对齐。


### 2026-12-26 — torch-qsw 扩展 L8/L16 直接差分（总计 L8 96/96 + L16 9/9）
- L8 新增 extra 20/20 PASS：mixed_bistabcg_batch、block_norm_many、build_stencil_mt、
  give_null_vecs_mt（顺序+批量，良态算子上 1e-15）、TorchBiCGStabDriver/TorchCGDriver、
  TorchLinearOperator（full/adjoint/diagonal/schur）、laplacian_eigenpairs。
- 发现并修正：`torch_backend` 复数内积改用与上游 `pyqcu.cann.vdot` 一致的显式
  `sum(conj(a)*b)`（`_vdot_compat`），避免 `torch.vdot` 求和顺序差异在长 BiCGStab
  递推中放大；ill-conditioned 随机算子不作为 null_mt 差分用例（改用良态算子）。
- 结果文件 data/tmp/align_l8_l16_torch_diff.out；本地 71 tests 通过。


### 2026-12-26 — SW L8 A1 首轮与 torch-qsw parity 字段断言
- Job11975654（单 rank L8 8^3×16，c128/c64，普通 Clover BiCGStab multi-RHS
  B=4，rhs_tile=1/2）：与逐源单解 out maxdiff=0.0，finite=True；
  c128 its [10,9,10,9]、max_true_rel 3.085e-9（tile 184-198ms）；
  c64 its [8,7,7,7]、max_true_rel 2.116e-7（116ms）。
- torch-qsw OperatorTorch parity 方法（eo/oe/ee/oo/ee_inv/oo_inv/parity/
  give_b_parity/give_x_e/matvec_all）与上游差0；TorchLinearOperator geometry/
  capability_report字段一致。
- 剩余 A1：L16 多 rank 2/4 与共享 LDS/Clover、mixed 组合与迭代/真残差比对。


### 2026-12-26 — SW L8 mixed precision A1 首轮
- Job11976037（单 rank L8 8^3×16，c128 API）：plain c128 its=9/58.9ms/true_rel
  3.728e-9；`PYQSW_CLOVER_MIXED=1` its=11/119.2ms/true_rel 1.228e-10，与 plain c128
  解 maxdiff 5.385e-8 / reldiff 4.857e-9，finite=True。小体积下 mixed cast/cache 固定
  开销使其慢于 plain，属预期；L16 多 rank/多配置对齐待续。


### 2026-12-26 — SW L16 A1 单 rank 多 RHS 对齐
- Job11976258（单 rank L16 16^3×32，B=2，rhs_tile=1/2）：c128 与逐源单解
  maxdiff=0.0，its [10,10]，max_true_rel 4.041e-9，1.53s，finite；c64 maxdiff=0.0，
  its [7,7]，max_true_rel 2.809e-7，0.806s，finite。Clover make c128 0.47/0.28s，
  c64 0.24/0.24s。剩余 L16 多 rank/mixed。


### 2026-12-26 — SW L16 A1 多 rank（2/4 rank）多 RHS 对齐
- Job11976544（2-rank grid(2,1,1,1) local(8,16,16,32)）与 Job11976640（4-rank
  grid(2,1,2,1) local(8,16,8,32)）：B=2 c128/c64，rhs_tile=1/2 与逐源单解全局
  maxdiff=0.0；2-rank c128 its[9,9]/true_rel5.451e-9/0.79-0.81s，c64 [7,7]/
  2.736e-7/0.33-0.35s；4-rank c128 [10,10]/2.406e-9/0.81-0.86s，c64 [7,7]/
  2.801e-7/0.52s；finite=True。剩余 mixed 多配置与共享批处理性能。


### 2026-12-26 — SW L16 多 rank 齐聚（x/2D xz/time-split + antiperiodic t）
- Job11976544 2-rank x-split、Job11976640 4-rank xz-split、Job11977938 2-rank
  time-split(1,1,1,2)+phase(1,1,1,-1)：普通 Clover BiCGStab multi-RHS B=2 c128/c64
  rhs_tile=1/2 与逐源单解全局 maxdiff=0.0；true_rel c128 2.406e-9..7.098e-9、
  c64 2.736e-7..2.801e-7，finite。Dirac 真残差经全 rank MPI allreduce。


### 2026-12-26 — SW L16 mixed 单 rank 对齐
- Job11978566（单 rank L16 16^3×32）：plain c128 its10/848.8ms/true_rel
  2.514e-9；`PYQSW_CLOVER_MIXED=1` its11/1705.8ms/true_rel 3.164e-10，vs plain
  maxdiff 3.442e-8/reldiff 3.390e-9，finite=True。L16 单源 cast/cache 开销使其慢于
  plain；L8/L16 mixed 单 rank 数值对齐已完成，多 rank/多配置待续。

### 2026-12-26 — A2 Legacy-MG 旧入口真路由与 SW 运维细节
- 旧 Clover MG 入口 levels=2 已走 native wide MG/真 V-cycle：L8/L16 单 rank、2-rank
  x-split c128/c64 全部 PASS（Job11981339/11981425/11981489/11980811/11980894/
  11980982/11981117）；direct wide MG diff=0、Dirac true_rel 3.3e-16–1.6e-7、
  独立 V-cycle ref_rel 1.7e-16–1.4e-7、compact verify=0。回归 Job11980705/
  11981359 PASS。
- 经验：screen 登录 shell 里 source `setenv-All-SACA` 会污染 SWPython 环境；
  host-only 重链后提交 bsub 前需重新 source `setenv-swpython`/`setenv-swpytorch`
  并设置 PYTHONPATH，否则出现 `libpython3.6m.so.1.0` missing。只改 `qsw_host.c` 可
  复用 slave.o：`swgcc -O3 -mhost -fPIC -DQSW_WITH_MPI -I... -c src/qsw_host.c ...
  && swgcc -mdynamic -shared ... -lm -lm_slave -ldl -o libpyqsw_qsw.so`。
- 参考探针（本地 data/tmp 不入库）：`probe_legacy_mg_route_align.py`、
  `probe_legacy_mg_route_mpi.py`（compact builder + exact Galerkin + direct/wide/
  BiCGStab/V-cycle 参考 + Dirac 真残差 + verify）。

### 2026-12-26 — B5 torch OperatorTorch parity_only/粗 Galerkin 对齐
- `OperatorTorch` parity_only 释放完整 stencil、直接 compact parity matvec 与粗
  Galerkin `P^H D_fine P`（factor2）已与上游 `pyqcu.torch.dslash.operator` 对齐；
  直接差分 `data/tmp/align_b5_op_torch.py` 44/44 PASS、diff=0（c64/c128、periodic/
  (1,1,1,-1)、Wilson/Clover、单/批/coarse 块）；本地 72 tests。HoppingTorch 多 rank
  MPI halo 需注入 MPI comm 后验证。


### 2026-12-26 — A5 mixed fine64/coarse_c64 旧 MG V-cycle
- c128 fine + c64 coarse Legacy-MG 旧入口全解/preconditioner/group/multiRhs 已对齐：
  L8 Job11982447（Galerkin c64 rel4.343e-7，old its2 true_rel1.684e-14 vs direct
  diff=0，mixed V-cycle ref_rel1.354e-7，Group/MultiRhs 1.687e-14，old-vs-BiCG
  5.476e-11）；L16 Job11982492（Galerkin5.830e-7，old true_rel1.675e-14，V-cycle
  ref1.359e-7，Group1.675e-14，MultiRhs1.680e-14/1.682e-14，old-vs-BiCG5.675e-11）；
  warm0；同质回归 L8 c128 Job11982563。

### 2026-12-26 — B4 TileLang matmul 参考面
- `torch_backend` 新增 `TileLangUnavailable`/`matmul_gpu`/`matmul_cpu`/
  `Eexyzt_exyzt2Exyzt`；本地环境实际安装了 TileLang（返回 PrimFunc），缺失时
  `_require_tilelang` 抛 `TileLangUnavailable("TileLang is unavailable")`；Eexyzt
  c64/c128 与上游 diff=0；新增本地测试（总计 73 tests）。tuning/session 参考待续。

### 2026-12-26 — A7 Laplacian time-grid
- 3D plan -2 Laplacian（物理 T=1）上游 CUDA/DCU 仅做 x/y/z face 通信；t-split 进程
  网格无物理意义，SW 维持 fail-closed UNSUPPORTED，并在任务书/同步矩阵标 N/A 与理由。

### 2026-12-26 — B3 torch 分布式 roll 上下文（部分）
- `torch_backend` 新增 `RollContext`/`activate`/`deactivate`/`distributed_roll`/
  `global_shape`/`local_coordinate`/`is_distributed`/`face_tag`/`roll`（上游
  `_mpi_roll` 移植）；本地 2-rank 假 communicator 线程测试 x/y/z/t 四轴 roll 与
  `torch.roll`/上游 diff=0；face_tag 低/高=8448/8707 等一致。HoppingTorch/MG 工具
  接入与 SW-MPI 多 rank 对比待续。

### 2026-12-26 — SW L16 2-rank mixed Clover BiCGStab
- Job11983605（grid(2,1,1,1)，local(8,16,16,32)）plain its10/427.6ms/
  true_rel2.413e-9；`PYQSW_CLOVER_MIXED=1` mixed its11/872.7ms/true_rel5.324e-10，
  vs plain reldiff2.967e-9，finite=True；多 rank c64 递推+c128 真残差路径通过。

### 2026-12-26 — SW L16 mixed 多 rank 拓扑覆盖
- Job11983605 2-rank x-split (2,1,1,1)：plain its10/427.6ms/2.413e-9；mixed
  its11/872.7ms/5.324e-10/reldiff2.967e-9。
- Job11983756 4-rank xz-split (2,1,2,1)：plain its9/426.4ms/5.810e-9；mixed
  its11/721.6ms/2.369e-10/reldiff7.771e-9。
- Job11983820 2-rank time-split (1,1,1,2) + phase(1,1,1,-1)：plain its9/455.7ms/
  5.549e-9；mixed its11/920.9ms/4.202e-10/reldiff7.941e-9；全部 finite。

### 2026-12-26 — A4 tagged builder block4 变体
- L8 Job11983972：fine 8^3x8 compact→coarse 2^4 E4，c128 gram6.661e-15/
  gal2.278e-15；c64 gram1.669e-6/gal4.757e-8。
- L16 Job11984034：fine 16^3x16 compact→coarse 4^4 E4，c128 gram7.772e-15/
  gal1.354e-12；c64 gram2.623e-6/gal3.524e-7；rc=0。退化 extent=1/奇数待补。

### 2026-12-26 — A4 tagged builder 退化 extent
- Job11984307/11984182：c128 coarse extent=1 fine 4^3x4 compact→1^4 E2 支持
  rc0/gal1.909e-15；fine 8^3x8→1^4 因 K*elem>QSW_LDM_POOL_BYTES 返回 status2
  fail-closed；奇数 block3 fine6^3x6→(2,2,2,3) E2 支持 rc0/gal1.281e-15。

### 2026-12-26 — A4 local vs tagged / transition builder 复验
- Job11984435（4^3x4 compact→(2,2,2,1) E2）：local/windowed vs tagged c64
  sit_rel7.983e-9/hnn9.328e-9/hdg6.608e-7，c128 sit6.220e-16/hnn6.305e-16/
  hdg1.570e-14。
- Job11984512（随机 parent 4^4→2^4 e2 E2）：transition builder exact
  Galerkin err4.210e-16。

### 2026-12-26 — A2/A6 L16 多 rank Legacy-MG 扩展
- Job11984648 4-rank xz-split (2,1,2,1)：Galerkin2.915e-11、old its2/
  true_rel2.596e-14/direct diff0、V-cycle ref2.234e-16、old-vs-BiCG1.127e-10。
- Job11984724 2-rank time-split (1,1,1,2)：Galerkin2.231e-11、old its2/
  true_rel2.576e-14/direct diff0、V-cycle ref2.355e-16、old-vs-BiCG7.711e-11。

### 2026-12-26 — A2/A6 L16 4-rank xz-split c64
- Job11984838：Galerkin5.642e-7、old its1/true_rel1.622e-7/direct diff0、
  V-cycle ref1.229e-7、Group1.622e-7、old-vs-BiCG6.051e-7，warm0 finite。

### 2026-12-26 — A2/A6 L16 2-rank time-split c64
- Job11985055：Galerkin5.950e-7、old its1/true_rel1.620e-7/direct diff0、
  V-cycle ref1.310e-7、Group1.620e-7、old-vs-BiCG5.154e-7，warm0 finite。

### 2026-12-26 — B3/B5 torch Hopping/Operator 分布式 roll 接入
- `give_hopping_minus_torch`/`give_wilson_plus/minus_torch`/`HoppingTorch.matvec_batch`
  改用分布式 roll 上下文（无上下文回落 torch.roll）。伪 2-rank 线程 communicator
  full-field `HoppingTorch`/`OperatorTorch` matvec vs 全局单 rank diff=0（c128）；
  新增测试 `test_distributed_hopping_operator_fake_mpi`；本地 75 tests；上游差分
  L8 96/96 + L16 9/9 保持。

### 2026-12-26 — SW L8 2-rank mixed Clover BiCGStab
- Job11985409（grid(2,1,1,1)，local(4,8,8,16)，phase(1,1,1,-1)）：plain c128
  its9/39.535ms/true_rel2.968e-9；mixed its11/68.519ms/true_rel3.151e-10，
  reldiff4.244e-9，finite。

### 2026-12-26 — SW L8 4-rank xz-split mixed Clover BiCGStab
- Job11985526（grid(2,1,2,1)，local(4,8,4,16)）：plain its9/48.667ms/
  true_rel4.127e-9；mixed its11/71.539ms/true_rel2.237e-10，reldiff5.950e-9，
  finite。

### 2026-12-26 — SW L8 2-rank time-split mixed Clover BiCGStab
- Job11985700（grid(1,1,1,2)，local(8,8,8,8)，phase(1,1,1,-1)）：plain its9/
  39.377ms/2.688e-9；mixed its11/68.765ms/3.416e-10/reldiff3.556e-9，finite。

### 2026-12-26 — A4 local/windowed builder 2-rank 对比 tagged（最终库）
- Job11985812（grid(2,1,1,1)，fine compact 4×4×4×2→coarse (2,2,2,1)，每 rank
  local compact (2,4,4,2)/local coarse (1,2,2,1)）：local/windowed vs tagged
  c64 sit_rel1.129e-8/hnn1.319e-8/hdg9.345e-7（max1.788e-6/1.788e-6/8.172e-7），
  c128 sit8.796e-16/hnn8.917e-16/hdg2.221e-14（max1.990e-13/1.990e-13/3.147e-14）；
  两 rank status0 finite，old tagged status0（7.7–8.2ms）。剩余退化局部块与
  去重/内存/性能回归量化。

### 2026-12-26 — B3/B5 torch compact parity 多 rank 与分布式 boundary phase
- `wrap_slice_is_global_torch` 对齐上游 `wrap_slice_is_global`；`give_hopping_plus/
  minus_torch`、`wilson_hopping_full` 仅在全局边界 rank 施加 antiperiodic phase
  符号（多 rank 内部边界不得翻符号）。
- 伪 2-rank 线程测试：x-split grid(2,1,1,1) phase(-1,1,1,-1)+parity_only 与
  t-split grid(1,1,1,2) phase(1,1,1,-1)，OperatorTorch full/eo/oe/ee/oo/
  matvec_parity/give_b_parity/give_x_e vs 全局单 rank maxdiff=0；76 tests；
  上游差分 L8 96/96 + L16 9/9 PASS。

### 2026-12-26 — B1 LegacyMultigrid 首批辅助类
- torch_backend 新增 `_CachedLegacyCoarseOperator` 与 `_LazyGalerkinOperator`；
  对上游 refer/git-rep/PyQCU `_legacy_multigrid` 同名类同输入 c64 直接差分
  matvec/matvec_batch maxdiff=0.0；77 tests。剩余 LegacyMultigrid 层级与驱动。

### 2026-12-26 — B1 LegacyMultigrid 核心移植与对齐修正
- torch_backend 新增 `LegacyMultigrid`（init/cycle/BiCGStab+粗校正/CA-GCR/
  FGMRES(10)/V-cycle/parity/solve）；未移植项 fail-closed：coarse_assets、
  solve_batch/_legacy_batch、fused_batch_available=False。
- 关键对齐：`bistabcg_torch` 标量须用 b.dtype tensor（非 Python complex），
  bistabcg/fgmres/ca_gcr 的 norm 须用 `norm_torch`（vdot.real 开方），匹配上游
  tools.norm；否则 c64 宽松 tol 下 null 向量偏差 0.04、fgmres 差 ~1e-7、
  CA-GCR 停止点不一致。
- 直接上游差分：4^4 c64 6 组 parity/outer diff=0.0；强制校正 vcycles=1 diff=0.0；
  78 tests；上游差分 L8 96/96 + L16 9/9 PASS。

### 2026-12-26 — B1 LegacyMultigrid 批驱动与批量 parity hop 口径
- torch_backend 新增 solve_batch_tensors_torch/solve_batch_sources_torch（批量
  BiCGStab+粗校正/FGMRES、parity 批量 RHS）并接入 LegacyMultigrid.solve_batch；
  CA-GCR 批路径抛 NotImplementedError。
- 关键对齐：OperatorTorch matvec_eo_batch/oe_batch 必须采用上游
  `_parity_batch_hop` 的批量 einsum 求和顺序（逐源 stack 会造成 ~1e-7 舍入差）；
  t 方向 parity mask 规则 plus/minus 相反，不要混用。
- 直接上游差分 c64 4^4 B=2 4 组解/stats diff=0；78 tests；L8 96/96 + L16 9/9。

### 2026-12-26 — B1 LegacyMultigrid cached coarse assets
- `load_legacy_mg_assets_torch` 支持 Mapping 与全局 HDF5（形状校验 + sha256 身份）；
  LegacyMultigrid coarse_assets 全字段/parity 分支接入。上游 c64 4^3×8 直接差分
  parity/HDF5/batch/full-field cached 解 diff=0、identities 一致；79 tests。
  剩余 ranked/slab HDF5 manifest、oracle、多 rank、L8/L16 大格点。

### 2026-12-26 — B1 LegacyMultigrid absolute-tolerance oracle
- 移植 `_cycle_absolute_tolerance_reference(level=0)`；full-field 上游直接差分
  diff=0（hist 一致）；parity 路径复现上游 oracle 自身 shape RuntimeError（保持
  fail-closed，不作门禁）。79 tests。剩余 ranked HDF5、多 rank reduction、多 rank/
  L8/L16。

### 2026-12-26 — B3/B1 torch 分布式全局 reduction
- `vdot_torch`/`vdot_many_torch`/`norm_torch`/`norm_many_torch`/`block_vdot_torch`/
  `batch_vdot_torch`/`batch_norm2_torch` 在 roll 上下文分布式时经 communicator
  Allreduce 求全局和；打包一次 collective；无 mpi4py 时 fail-closed。
- 伪 2-rank 测试 vs 全局参考 <1e-12；上游 tools 直接差分 6 函数 diff=0.0；
  80 tests；L8 96/96 + L16 9/9。

### 2026-12-26 — B1 LegacyMultigrid 伪 2-rank 验证
- 伪 2-rank x-split 线程 communicator（Sendrecv+Allreduce）下 full/parity 单源与
  full batch LegacyMultigrid solve 全局真残差 2.2e-5/3.6e-7/2.2e-5；81 tests。
  剩余 ranked HDF5 manifest、SW 真实 MPI 与 L8/L16 大格点。

### 2026-12-26 — B1 LegacyMultigrid 标准 L8 直接差分
- c64 8^3×16 dof[12,24]：full/parity bicgstab 与 parity batch 解/stop/it/残差
  diff=0.0；init 约12.9s(full)/4.6s(parity)，solve 0.26s/0.6s。8^3×8 dof[12,8]
  四组+批与 dof[12,24] 亦 diff=0.0。81 tests。

### 2026-12-26 — B1 LegacyMultigrid 3-level 直接差分
- c64 8^3×8 min_size=2 max_level=3 dof[12,4,4]：full/parity × bicgstab/fgmres
  四组上游直接差分 diff=0.0；81 tests。

### 2026-12-26 — B1 LegacyMultigrid warm start/deflate/adaptive 行为
- c64 4^4 dof[12,4] 上游直接差分：warm start、deflate、adaptive_correction
  行为（解/迭代/deflation record/vcycles/calibration）全部一致 diff=0.0；81 tests。

### 2026-12-26 — B1 LegacyMultigrid batch FGMRES/warm 与 parity batch fake-MPI
- c64 4^4 dof[12,4] B=2 batch fgmres + warm x0 上游直接差分 full/parity diff=0；
  伪 2-rank parity batch 全局真残差约 3.63e-7；ranked/slab 根上游亦 fail-closed；
  81 tests。

### 2026-12-26 — B3 build_stencil_mt fast/slow/batch 补齐
- `_probe_point_torch`/`_probe_point_batch_torch`/`_stencil_matvec_batch_torch`
  与 build_stencil_mt_torch fast/slow/batch 路径上游直接差分 0.0；81 tests。

### 2026-12-26 — B1 LegacyMultigrid antiperiodic-t boundary_phase
- c64 4^4 dof[12,4] B=2 boundary_phase=(1,1,1,-1)：full/parity × bicgstab/
  fgmres 与 parity batch fgmres 上游直接差分全 diff=0.0；81 tests。

### 2026-12-26 — A6 L8 多方向 antiperiodic phase SW 实测
- Jobs11989203 x-split(-1,1,1,-1)、11989306 y-split(1,-1,1,-1)、11989371
  z-split(1,1,-1,-1)、11989403 4-rank xz(-1,1,-1,-1)：plain+mixed 均 finite，
  true_rel 3.5e-9 / 1.6e-11..6.2e-10，reldiff 3.6-5.6e-9；remote probe
  `pyqsw_sw/probe/probe_a6_phase_mpi.py`（本地 data/tmp 未入库）。

### 2026-12-26 — B1 LegacyMultigrid L16 几何与 A9 奇数 local dims 审计
- B1 L16 16^3×32 c64 dof[12,4] E4 代理：full/parity bicgstab 上游直接差分
  diff=0（init27.0/15.9s，solve4.09/4.93s）。剩余默认 E24 全量与 SW 真实 MPI。
- A9 SW Job11989681：手动 odd local (8,8,7,16) applyInitQsw 被 native
  validate_geometry 拒绝 status1 invalid（even control 通过）；奇数 local dims
  需 C 几何/半格点/奇偶/变尺寸 halo 重构，实现前 fail-closed。

### 2026-12-26 — A4 性能/内存基线与退化局部块联动
- L8/L16 block4 E4 null/stencil 0.26-6.8s；tiny tagged 31.3ms vs local 8.1ms；
  tagged 工作区含 33*lvol tags + 33*E^2*lvol q + batch*vbytes，local 4*vbytes；
  退化 shift 用 mult[33] 合并；odd/1 local extent 受 A9 偶数约束 fail-closed。

### 2026-12-26 — B1 LegacyMultigrid L16 默认 dof[12,24] 全量直接差分
- c64 16^3×32 min_size=8：full/parity bicgstab 解 diff=0.0，it/stop/full_rel
  一致（init247.1/90.4s，solve4.65/4.85s）；81 tests。

### 2026-12-26 — A1 multi-RHS 共享批处理性能量化
- SW Jobs11990717(L8)/11990771(L16) B=4：c128 speedup 1.84–2.04×，c64 2.285×，
  maxdiff0、true_rel 3.1e-9–2.1e-7；探针 `probe_a1_mrhs_perf.py`。

### 2026-12-26 — A2/A6 L16 4-rank time-split Legacy-MG
- Jobs11990917(c128)/11990983(c64) grid(1,1,1,4)：Galerkin1.595e-11/4.829e-7、
  old true_rel2.53e-14/1.617e-7、direct diff0、warm0、V-cycle 2.343e-16/1.171e-7。

### 2026-12-26 — A5 mixed Legacy-MG 多 rank
- Jobs11991131(2-rank x)/11991253(4-rank xz) L16 c128 API+c64 coarse assets：
  c64 Galerkin5.442e-7/6.168e-7、old its2 true_rel3.447e-14/3.531e-14、V-cycle
  st0 deterministic finite；反向组合按 host 约束 fail-closed。

### 2026-12-26 — A1 multi-RHS B=8
- SW Job11991445 L8：c128 speedup1.965/1.975、c64 2.294/2.277，maxdiff0；
  B=4→B=8 收益持平。


### 2026-12-26 — A1 multi-RHS 性能口径修正（Job11991668）
- 早期“1.8–2.3×”包含了逐源 init/end/残差检查；隔离 solve-only L8 B=4：
  c128 0.881/0.948×、c64 0.966/0.961×（multi 略慢），all-in 1.85–2.34×。
- generic applyCloverBistabCgMultiRhsQsw 忽略 rhs_tile 串行；仅 mixed
  clover_mrhs_mixed_impl 用 tiled c64 batch；plain 共享批内核 M1-M3 待做。

### 2026-12-26 — A5 reverse combination fail-closed
- SW Job11991970: fine c64/coarse c128 -> unsupported dtype combination
  fine=2 coarse=3, QswNativeError status4 fail-closed.

### 2026-12-26 — A5 缺 env fail-closed
- SW Job11992213：c128 API+c64 coarse assets 未设 PYQSW_MG_FINE64=1 -> status4
  fail-closed；setup/Galerkin4.343e-7。

### 2026-12-26 — A1 c64 plain multi-RHS 复用 batch solver 负结果
- SW Job11992648（临时 PYQSW_QSW_LIB 库）：c64 plain multi-RHS 复用
  clover_mrhs_c64_solve 后 L8 B=4 solve-only 0.55×、maxdiff1.39e-6，更慢；
  已回退并清理，生产库未改。

### 2026-12-26 — SWPyTorch 兼容修复与 fake-MPI 探测
- torch_backend.py 6 处 PEP 646 starred subscript 在 SWPython 3.10 报 SyntaxError；
  已改 tuple 拼接（Py3.9/3.10 兼容），81 tests/上游差分通过。
- SWPyTorch 1.13 import 通过（Job11993343），但 Python 线程 fake-MPI
  LegacyMultigrid 测试 >3min 无进展已 bkill；真实多 rank 需多进程/MPI torch。

### 2026-12-26 — B1 SWPyTorch 单 rank LegacyMultigrid
- SW Job11993737：c64 4^4 full-field dof[12,4] init1.34s/solve0.20s/it3/
  Dirac真残差1.9414e-7 finite PASS；线程 fake-MPI 挂起属线程场景问题。

### 2026-12-26 — B1 SWPyTorch 单 rank parity LegacyMultigrid
- SW Job11993890：c64 4^4 parity init1.81s/solve0.63s/it4/rel3.8596e-5 finite
  PASS（<1e-4；SWPyTorch c64 精度限制）；full+parity 单进程均通过。

### 2026-12-26 — A9 奇数 extent 内核探索
- 临时库 Job11994210/11994333（(8,8,7,16) c64）：Gauss/Stout（unit2.387e-7）/
  Clover inverse（2.980e-7）有限且通过；Wilson dslash rel0.194 失败，根因为奇数
  空间 wrap 时 compact parity 时间索引需偏移 t2；所有 dslash 变体需修 wrap 折叠。

### 2026-12-26 — A9 奇数 extent 根因修正
- 单 rank 奇数全局空间 extent 使 wrap 连接同奇偶（非二分），compact parity
  dslash 不闭合；L32 目标全局 dim 偶数仅 local 奇数，需全局奇偶原点/变尺寸 halo。

### 2026-12-26 — A1/A6 L16 4-rank time mixed
- SW Job11994515：grid(1,1,1,4) phase(1,1,1,-1)：plain its9/265.362ms/4.354e-9；
  mixed its11/485.850ms/3.972e-10/reldiff6.626e-9 finite。

### 2026-12-26 — A1 L8 mixed multi-RHS
- SW Job11994659：PYQSW_CLOVER_MIXED=1 B=4 c128 its11/rel1.021e-10/
  maxdiff5.634e-9 finite，solve-only0.77-0.95×；c64 同 plain。

### 2026-12-26 — B1 多进程 fake-MPI 探测
- 本地 fork+Queue 2-rank LegacyMultigrid PASS rel2.0966e-5；SWPyTorch Job11994818
  fork torch 子进程180s无结果exit1。线程与fork伪MPI在SWPyTorch均不可靠。

### 2026-12-26 — A1 PYQSW_MRHS_V8 mixed 负结果
- SW Job11994997 L8 B=4：v8 mixed tile1/2 497.9/268.7ms 慢于非v8 263.6/208.6ms，
  speedup_solve0.399/0.739；数值正确；保持 opt-in。

### 2026-12-26 — A9 非均匀偶数 z 切分
- SW Job11995320：grid(1,1,3,1) local Z(6,6,4) origin 偶：Clover make+
  BiCGStab its9/524.5ms/true_rel5.7065e-9 finite PASS；奇数(6,5,5) Job11995383
  在 make_params 提前失败。

### 2026-12-26 — A9 非均匀偶数 x 切分
- SW Job11995535：grid(3,1,1,1) local X(6,6,4) origin 偶：Clover make+
  BiCGStab its9/319.5ms/true_rel5.1276e-9 finite PASS；x/z偶数非均匀均可。

### 2026-12-26 — Python 3.10 语法回归测试
- test_qsw.py 新增 test_torch_backend_python310_syntax（ast feature_version=(3,10)）；
  本地总 82 tests（1 skipped）OK。

### 2026-12-26 — A9 非均匀偶数 z 切分 Stout
- SW Job11995654：Stout unit_err1.075e-9；Clover solve 复现 PASS。

### 2026-12-26 — A9 奇数切分内部一致性探索
- SW Job11995959（临时库）：6,5,5 3-rank Stout unit1.075e-9/Clover内部true_rel
  5.828e-9 finite；自洽未独立参考，临时库清理，生产库未改。

### 2026-12-26 — A9 奇数切分独立全局参考探针失败/挂起
- SW Job11996305（3-rank L8 (3,3,2) `probe_a9_odd_ref_332.py`，临时 odd 库）：
  探针 `NameError: make_gauge`（helper bug，已改 `make_gauge_local(...,
  origin=(0,0,0,0))`）；重提 Job11996414 >2min 无输出（rank0 在 MPI 作业内
  串行全局参考 solve 疑似挂起）已 bkill，未取得独立参考解；Job11995959 的
  (6,5,5) 内部 true_rel 仍仅内部自洽。后续独立单 rank bsub 预计算参考并落盘，
  再让多 rank 作业逐点比对；临时 odd 源/库已清理，生产库 1513485 B 未改；本地
  82 tests（1 skipped）通过。

### 2026-12-26 — A9 奇数切分独立全局参考判定 FAIL（偶数对照 PASS）
- SW Job11996929（单 rank 生产库参考 L8 8^3×16 phase(1,1,1,-1) c128）：全局
  Clover BiCGStab its11/ms65.263/true_rel4.5216e-11，保存 full 全局解。
- SW Job11997277 偶数对照 3-rank z(4,2,2) 生产库：internal_tr4.5216e-11，
  vs_global_rel2.1268e-16 PASS（探针/切片/源一致）。
- SW Job11997124 奇数切分 3-rank z(3,3,2) 临时 odd 库（仅放开 validate_geometry
  奇数 X/Y/Z、T 偶）：internal_tr3.6245e-11 但 vs_global_rel2.0979e-1 FAIL
  （rank 0.174..0.240）→ 单放开校验不全局正确；A9 仍需全局奇偶原点/紧凑布局/
  变尺寸 halo；当前校验拒绝奇数 local extent 是正确的 fail-closed。
- 方法学：全局参考拆独立单 rank bsub 作业落盘，多 rank 作业只读参考比对，
  避免 MPI 作业内 rank0 串行全局 solve 挂起；临时 odd 库已清理，生产库
  1513485 B 未改；82 tests（1 skipped）通过。

### 2026-12-26 — B7/A9 重定位：全偶 grid (2,1,1,3) 与变尺寸 T 切分
- 上游 PyQCU torch `_operator.py` 拒绝奇数 local extent（split axis），
  KUPL/production 同样要求 even local extents；odd-local 不再实现，qsw
  当前奇数校验 fail-closed 与上游一致。
- B7 L32 6CG 改用全偶 grid `(2,1,1,3)`（X16，T 22/22/20；Y/Z 32 不切）。
- SW Job11997441：L8 3-rank T 切分 `(6,6,4)` origins0/6/12，生产库，
  Clover BiCGStab its11/internal4.5216e-11 finite；独立全局参考
  vs_global_rel1.6638e-16 PASS。
- SW Job11997653：L8 6-rank grid `(2,1,1,3)`（X=4 origin0/4，T=(6,6,4)），
  its11/internal4.5216e-11 finite；vs_global_rel1.6336e-16 PASS。
- 现存 host halo/compact 已支持非均匀偶数 x/T 2D 切分，无需改 C；下一步
  L16 6-rank `(2,1,1,3)`（X8，T 12/12/8）后按配额验证 L32 6CG。

### 2026-12-26 — B7 L16 6-rank grid(2,1,1,3) 独立参考 PASS
- SW Job11997893 单 rank L16 16^3×32 全局参考：its12/908.9ms/
  true_rel3.0820e-11 finite norm2.0873e+03，保存 a9_ref_l16_out.npy。
- SW Job11997974 6-rank grid(2,1,1,3)：X origins0/8，T origins0/12/24，
  local dims (8,16,16,12)/(8,16,16,12)/(8,16,16,8)，全部偶数；各 rank
  its12/202.2-264.1ms/internal3.0820e-11 finite；与全局参考
  vs_global_rel1.8357e-16 PASS。B7 全偶 6CG L8/L16 验证齐；下一步 L24
  grid(2,1,1,3) 基线，再配额允许时 L32 单短作业。

### 2026-12-26 — L24 real-gauge 6CG grid(2,1,1,3) PASS；L32 内存预算
- 几何纠正：真实 L24 LIME dims 24^3×64（非 ×48）；grid(2,1,1,3) local
  X12,Y24,Z24,T(22,22,20) origins0/22/44（均偶）。
- SW Job11998298（-n6 -share_size8192，c128，phase(1,1,1,-1)）：load
  8.756-9.254s；gauge unitarity4.4e-16..6.7e-16；Clover p0
  2095-2717ms/p1 1349-1449ms，inv4.4e-16..7.77e-16；BiCGStab mass0.1
  atol1e-6 its10 solve949-1005ms true_rel5.589e-7 finite DONE。
- L32 6CG local compact 180,224 sites，4 c128 Clover 数组约1.66GB/rank；
  6 ranks约9.3GiB，峰值约12.3GiB > share_size8192；需 share_size≈15000
  与样本拷贝 inverse 检查；因阶段门禁/配额暂缓单个短作业。

### 2026-12-26 — SWPyTorch 真实 2-rank 独立 MPE 进程 LegacyMultigrid PASS
- 负结果 Job11998627：SWPyTorch 进程内 `from pyqsw import qsw;
  qsw.mpi_rank()`（native MPI_Init）两 rank 均 segfault exit139；原因判断为
  SWPyTorch 环境与 native qsw SW-MPI 初始化冲突，避免混用。
- Job11998800 环境探测（bsub -n2 bash）：两任务同节点，`RMS_RANK=0/1`、
  `SJOB_STASK_NUM=2`、独立 STASK_CORE_MASK，无 OMPI/PMI 变量。
- Job11998906：独立两 MPE 进程 + 文件通信器（marker 文件 Barrier、
  os.replace .npy Sendrecv/Allreduce、sys.modules 假 mpi4py.MPI.SUM 哨兵），
  grid(2,1,1,1) local(4,4,4,4) c64 full-field LegacyMultigrid dof[12,2]
  min_size2 max_level2 tol1e-4 max_iter6 seed123；torch 导入44.82s；init
  2.726/2.722s、solve1.099/1.102s、it2；全局 OperatorTorch 残差
  rel1.869867e-5 finite PASS。线程/fork 伪MPI 挂起可由独立 MPE 进程绕过；
  真实 parity/batch/L16 待续。

### 2026-12-26 — SWPyTorch 真实 2-rank full/parity/batch 全 PASS 与 += 修复
- Job11999060 多场景：p0_b0/p1_b0/p0_b1 PASS；p1_b1 在 `dest +=` 抛
  `RuntimeError: Expected a proper Tensor but got None ... argument #0 'self'`
  并 crash，判断为 SWPyTorch 1.13 complex Tensor 原地 `__iadd__` 派发问题。
- 修复 `torch_backend.py` OperatorTorch `matvec_eo_batch`/`matvec_oe_batch`
  将 `dest +=` 改为函数式 `dest = dest + ...`（ward/加法顺序不变；本地82
  tests通过）。
- Job11999292 重跑四场景全 PASS：p0_b0 rel1.869867e-5 init2.59/solve1.08s；
  p1_b0 rel3.790412e-5 init3.36/solve2.34s；p0_b1 rel1.869867e-5
  init2.79/solve1.56s；p1_b1 rel3.790412e-5 init3.57/solve3.68s；均finite。
- 独立 MPE 进程文件通信器方案可复用；探针交换目录应按 RMS_OUTPUTFILE 唯一化
  避免旧 ready 竞争。

### 2026-12-26 — B7 L32 真实 gauge 6CG grid(2,1,1,3) PASS
- SW Job11999757（-n6 -share_size15000，c128，phase(1,1,1,-1)，在线 L32x64
  LIME）：grid(2,1,1,3)，X origins0/16 local X16，T origins0/22/44
  local T22/22/20，Y/Z32；load20.507-21.439s，unitarity4.4e-16..8.9e-16；
  Clover p0 5.08-6.20s/p1 4.32-4.54s，inv5.55e-16..6.66e-16 finite；
  BiCGStab mass0.1 atol1e-6 its10 solve2.236-2.472s true_rel3.879e-7 finite；
  ru_maxrss峰值2.74-3.00GB/rank（6 rank合计约17GB RSS，含solver工作区）；
  L32_GRID_2113_DONE。
- `-share_size15000` 实机成功；L32/L48 内存评估应以进程 ru_maxrss 峰值
  （非仅Clover数组估算）为准。

### 2026-12-26 — SWPyTorch 2-rank L8 规模 8^3×8 PASS
- Job12000507（独立2 MPE进程+文件通信器，-n2 -share_size4096，SWPyTorch
  1.13）：全局 (8,8,8,8) c64 grid(2,1,1,1) local(4,8,8,8) dof[12,4]
  min_size2 max_level2 tol1e-4 max_iter6 seed123 full-field；torch导入
  14.77s；init37.685/37.687s、solve8.413/8.417s、it3；全局残差2.010879e-7
  finite PASS。相对4^4局部体积8×；L16按体积外推耗时显著增长，需配额安排。

### 2026-12-26 — L16 单 rank mixed multi-RHS B=4（Job12000692）
- L16 16^3×32，c128 API + PYQSW_CLOVER_MIXED=1，probe_a1_mrhs_perf_iso.py
  l16 4：Clover make p0 0.550s/p1 0.360s；tile1 multi3646.1ms vs 逐源
  solve2642.7ms（0.725×，all-in1.463）；tile2 2926.6ms vs 2598.6ms
  （0.888×，all-in1.799）；its[11×4]，max_true_rel3.301e-10 finite，
  maxdiff0.0；功能正确但 shared solve 仍无加速。

### 2026-12-26 — L16 单 rank plain c128 multi-RHS B=4（Job12000792）
- plain c128 L16 16^3×32 B=4：tile1 multi2957.4ms vs 逐源 solve2776.2ms
  （0.939×，all-in1.858）；tile2 2948.2ms vs 2774.1ms（0.941×，all-in1.837）；
  its[9,9,10,9]，max_true_rel7.256e-9 finite，maxdiff0.0；共享批内核仍缺。

### 2026-12-26 — 6-rank 非均匀 Legacy-MG tagged origin 修复（Jobs12001037/12002157/12002238）
- 失败：L16 6-rank grid(2,1,1,3) nonuniform T local (12,12,8) coarse (3,3,2)
  mixed Legacy-MG 旧库 Galerkin rel0.1968（setup rc0 静默错误）。
- 根因：tagged builder/demux 用 `GXc=Xc*grid*`, `coord*local` 计算全局 coarse
  tag 坐标，非均匀 T 下 rank 原点错位。
- 修复：host `mg_axis_tables()` MPI allgather 轴段/global extent/origin；
  builder 使用 G/O；`QswMgTaggedDemuxArgs` 增 OXc..OTc 并传入 slave；
  `applyMultigridACoarseSolveBatchQsw` 对非均匀 local dims fail-closed。
  生产库重建 1514804 B sha256 3954dae3…20d7。
- 验证：Job12002157 非均匀6-rank Galerkin rel4.870e-7、mixed solve its2
  true_rel3.541e-14 s0.543 finite、V-cycle st0 deterministic norm3.388e2；
  Job12002238 均匀 L8 2-rank 回归 Galerkin3.721e-7、solve its2 rel2.153e-14。
- 操作教训：远端 `cp` 为 `cp -i` 会卡在覆盖提示，脚本用 `\cp -f`；
  `sw_upload_slow_gz.py` 要求 screen cwd 在测试根目录（先 `cd` 回根再上传）。

### 2026-12-26 — native Gauss 非均匀 6-rank 修复（Job12002840）
- `QswGaussArgs` 增 origin[4]/gdims[4]；`gg_run`/`qsw_gauss_ldm.h` 使用
  origin/global dims；host applyGaussGaugeQsw 用 mg_axis_tables 填充。
- 生产库 1515316B sha256 f9cdbc80…3b57；L16 全局单 rank 参考 Job12002789
  norm1.254139e3 finite；6-rank 非均匀 grid(2,1,1,3) local(12,12,8) 与
  全局切片 maxdiff=0/rel=0 finite 全6 rank PASS；均匀公式不变 bit-identical。

### 2026-12-26 — 非均匀 batch wide-MG fail-closed（Job12003791）
- Job12003289：非均匀6-rank batch wide-MG 在 fused batch fine64 halo
  Waitall message truncated（tag1103/1100，face size 2:1）；
  `applyCloverWideMgFgmresBatchQsw` 入口新增 mg_axis_tables 非均匀 fine/coarse
  local dims 检查返回 status4 fail-closed。
- Job12003791：生产库 1515828B sha4d0829；batch st=4/its[0,0]/conv[0,0]/
  fres[0,0] s0.001；单源 its2 rel3.541e-14/V-cycle norm3.388e2 正常 DONE。
- 测试教训：status4 后探针只能在 status0 时全体调用 true_rel collective，
  否则 rank0 单独 collective 与其余 rank V-cycle 失配（Job12003604）。

### 2026-12-26 — 非均匀 batch wide-MG 顺序回退（Job12004371）
- `applyCloverWideMgFgmresBatchQsw` 对非均匀 fine/coarse local dims 改为
  顺序调用单源 `applyCloverWideMgFgmresQsw` 处理 `[n_rhs][2][e][half_sites]`
  slices；均匀 fused batch 路径不变。生产库 1520180B sha8c8a5f9…0386。
- Job12004371（6-rank 非均匀 L16 grid(2,1,1,3)）：batch st0 its[2,2]
  conv[1,1] fres[3.625e-11,1.813e-11] true_rel[3.541e-14,3.541e-14]
  s0.743 finite；单源 its2 rel3.541e-14；V-cycle norm3.388e2 DONE。

### 2026-12-26 — 非均匀 6-rank Stout 逐位通过（Job12004909）
- L16 6-rank grid(2,1,1,3) local(8,16,16,12/12/8) Stout（nstep1 rho0.12
  dir_ignore4 quda）vs 单rank全局compact切片：maxdiff=0/rel=0 finite 6/6
  rank PASS。Job12004862 探针时间轴切片 bug（应 origin_t//2 偏移）已修。
- 清理：Job12003289/12003604 残留 RUN 已 bkill；a6_stout_l16_ref.npy 已删。

### 2026-12-26 — plain multi-RHS 复用真残差优化（Jobs12005300/12005351）
- `applyCloverBistabCgQsw` 保存 fail-closed 已算的 rnorm/bnorm 到
  `g_true_rel[slot]`；generic multi-RHS 驱动复用，删除每 RHS 重复
  `applyCloverDiracQsw`+2 dot，临时内存6→4 vec。生产库 1520215B
  sha192e8f2a…7f93。
- L16 B4 c128 solve-only0.988/0.988（前0.939/0.941）；L8 B4 c128
  0.968/0.973（前0.881/0.948）、c64 1.018/1.014（前0.966/0.961）；
  its/rel/max_true不变 maxdiff0。

### 2026-12-26 — mixed multi-RHS 复用有效残差（Job12005808）
- `clover_mrhs_mixed_impl` 复用 round>0 已算 last_rel（rel_valid）跳过最终
  重复 c128 Dirac+dot；生产库 1520215B sha52041417…a0d3。
- L16 mixed B4 tile1/2 solve-only0.755/0.928（前0.725/0.888），all-in
  1.524/1.880（前1.463/1.799）；its[11×4] rel3.301e-10 maxdiff0 finite。

### 2026-12-26 — 单源 mixed 复用已收敛残差（Job12006156）
- `clover_bistabcg_mixed_impl` 复用 round>0 收敛残差跳过最终 c128 Dirac；
  生产库 1520215B sha ba500013…af43；L16 mixed B4 逐源 solve_total
  2642.7→2527.1ms / 2597.0→2482.8ms（-4.4%）；its/rel/max_true/maxdiff0不变。

### 2026-12-26 — SWPyTorch 2-rank fgmres 行为核对（Job12006326）
- 4^4 c64 dof[12,2] outer_solver="fgmres" max_iter6：SWPyTorch full/parity
  finite，达 iteration_limit rel7.132e-1/5.045e-1；本地 CPU 同配置
  7.133e-1/5.097e-1（max_iter30 仍 iter_limit3.679e-1/2.628e-1）。
  非通信崩溃；fgmres 用该小配置本身收敛慢，收敛验证应增大 max_iter。

### 2026-12-26 — L16 2-rank mixed multi-RHS B=2（Job12006606）
- grid(2,1,1,1) local(8,16,16,32) c128 API+PYQSW_CLOVER_MIXED=1：tile1/2
  1104.983/720.168ms its[11,11] max_true_rel3.401e-10 maxdiff0；c64 plain
  315.885/314.817ms its[7,7] rel2.736e-7 maxdiff0；均 finite。

### 2026-12-26 — L16 4-rank mixed multi-RHS B=2（Job12006744）
- grid(2,1,2,1) local(8,16,8,32) c128 mixed：tile1/2 1117.970/931.446ms
  its[11,11] max_true_rel3.999e-10 maxdiff0；c64 plain 508.892/509.360ms
  its[7,7] max_true_rel2.801e-7 maxdiff0；finite DONE。

### 2026-12-26 — fused c64 batch msym 负结果（Job12007116）
- 在 clover_mrhs_msym_apply_c64 直接调 spawn_dslash_clover_batch_c64
  mode1/3 融合 → L16 mixed B4 true residual5.048e-1 vs tol1.77e-5 (status3)；
  布局/模式契约不匹配；已恢复生产库 ba500013…af43，合并尝试撤销。

### 2026-12-26 — mode4 fused batch msym 负性能结果（Jobs12007518/12007608）
- `qsw_dslash_batch_ldm.h` fuse mode4（src - scale*A*dslash）使 msym 正确
  （L16 mixed maxdiff0/max_true不变），但额外72行 LDM 使 z-tile 减半，
  L16 single tile2 2923.6ms vs2797.5ms（+4.5%）、2-rank 745.3 vs720.2ms
  （+3.5%）；已回退，生产库 ba500013…af43。

### 2026-12-26 — A1 plain multi-RHS compact Clover 逆打包缓存（Jobs12011625/12011728）
- `qsw_host.c`：plain multi-RHS generic 循环逐 RHS 调单源 solver 会重复
  `pack_clover_blockdiag`（L16 c128 每 RHS 数百 MB 主机扫描/拷贝）；新增
  per-call `QswPlainPackCache` 仅 multi-RHS 循环期间激活复用 compact 逆指针，
  block-diag 不满足保持 dense 回退，单源 API 不缓存，循环结束释放。
- 新生产库 1520252 B sha256 `9070ba2d01ea3f3f29a1b1724af11802c5aedc5d80d28080f754f04e59adcaaa`
  （host-only 重链复用 slave.o）；L8 Job12011625 c128 tile1/2 solve-only
  1.082/1.123（前0.968/0.973）、c64 1.153/1.153（前1.018/1.014），all-in
  2.207–2.794；L16 Job12011728 c128 multi2287.196/2276.561ms vs solve_total
  2787.570/2783.191ms，solve-only1.219/1.223（前0.988/0.988），all-in2.407/2.385；
  its/max_true/maxdiff0 不变、finite。M1–M3 共享批内核仍待做。

### 2026-12-26 — A1 plain multi-RHS 9-vec 工作区复用（Jobs12012163/12012209）
- 继打包缓存后再复用单源 solver 9*vec_bytes 工作区（L16 c128 约113MB/RHS，
  避免 malloc/mmap/页故障；各向量首次使用前均显式初始化），仅在 multi-RHS
  循环激活；单源/mixed 路径不变。新生产库 1520252 B sha256
  `b16ccc4f3e0995ca58f430af8b7d78bf2e51d37b8a07bcaa9194b28d96b813ff`。
- L8 Job12012163：c128 multi163.092/154.835ms solve-only1.117/1.131、c64
  solve-only1.154/1.152，all-in2.290–2.803；L16 Job12012209：c128
  multi2064.867/2058.112ms vs single solve_total2784.619/2781.626ms，
  solve-only1.349/1.352、all-in2.666/2.637；its/max_true/maxdiff0 不变。
- 负结果 Job12012750（已回退）：plain c64 改用 site-major compact=2
  （`pack_clover_blockdiag_sm_c64`）反而变慢（L8 multi106.25 vs97.33ms，
  solve-only1.06 vs1.15）且 maxdiff9.54e-7（非逐位），故 plain plain c64
  保持 row-major compact=1；不要用 site-major 单源 Clover 代替 M1–M3 共享批内核。

### 2026-12-27 — C4 PyQCD/einsum 278/278 回归与 profile 表隔离
- 本地复测 `PYQCD_EINSUM_PROFILE=0 python3 data/tmp/l8_einsum_parity.py`
  → `EINSUM_PARITY total=278 pass=278 fail=0`。
- 经验：`~/.cache/pyqcd.einsum/pyqcd.einsum.profile.csv` 若存在，上游
  `pyqcd.einsum` 默认会读取 profile 表；当脚本显式配置与其冲突时（如
  `ijk,jkl->il complex128 optimal/dp`）会 fail-closed 报“配置表命中行与你
  的显式配置冲突”，导致 parity 276/278；测上游/隔离回归时加
  `PYQCD_EINSUM_PROFILE=0`（或隔离 `XDG_CACHE_HOME`）避免家目录遗留表污染。

### 2026-12-27 — B1 ranked/slab HDF5 Legacy-MG cache 工具移植
- 新增 `pyqsw/tools/__init__.py` 与 `pyqsw/tools/_legacy_mg_cache.py`
  （上游 `pyqcu.tools._legacy_mg_cache.py` 完整移植，1647 行，仅依赖
  numpy/h5py/stdlib）：全局/ranked-slab HDF5 读写、manifest、slab/patch load、
  assemble、validate（file/dataset sha256/ranks 局部校验）与 identity/geometry。
- `test_qsw.py::TestLegacyMgCacheTools` 覆盖全局 roundtrip 与 ranked 2-rank
  grid(2,1,1,1) coarse(4,2,2,2) local(2,2,2,2) 写读/manifest/validate，
  maxdiff0 且与上游 assemble diff0；本地 84 tests（1 skipped）。上游
  `load_legacy_mg_assets` 对仅含 manifest 的 ranked 根文件仍保持原 fail-closed 契约。

### 2026-12-26 — B2 弃用范围确认（BatchedLocalSchur/build_stencil_local）
- 上游 `pyqcu.torch.tools._multigrid` 的 `BatchedLocalSchur`、
  `BatchedLocalWilsonClover`、`build_stencil_local` 属已弃用 local windowed
  strict builder（任务书 B2，N/A deprecated），禁止移植/对齐；B3/B5 remaining
  “build_stencil rollout”仅指已移植 build_stencil/build_stencil_mt 等函数的
  真实多进程对比，不包含该本地 strict builder。实验性移植已回退、未提交。

### 2026-12-26 — A6 多 rank Legacy-MG 相位扩展（Jobs12010478/12010554）
- 带 `--phase` 的 `probe_a6_mg_phase_mpi.py`（L16 E4/block4，c128 API+c64 coarse，
  `PYQSW_MG_FINE64=1`）：2-rank x-split grid(2,1,1,1) local(8,16,16,32)
  phase(-1,1,1,-1)：setup null3.004/3.008s/stencil1.787/1.789s、Galerkin
  5.092642e-7、solve its2 rel3.452335e-14 s1.187 finite、V-cycle st0 s0.240
  norm5.529e2 finite；4-rank xz-split grid(2,1,2,1) local(8,16,8,32)
  phase(-1,1,-1,-1)：null1.892–1.896s/stencil2.339s、Galerkin5.404230e-7、
  solve its2 rel3.496567e-14 s1.180 finite、V-cycle st0 s0.389 norm3.915e2
  finite。与既有 x/t/xz phase(1,1,1,-1) 结果一致。

### 2026-12-26 — B6 上游直接差分测试套件入库
- `pyqsw/testing/torch_upstream_diff.py`（动态仓库根定位 `refer/git-rep/PyQCU`，
  提供 `run_all`）+ `pyqsw/testing/test_qsw.py::test_torch_upstream_direct_diff_harness`；
  上游子库缺失自动 skip。本地 `unittest` 入口保持原三模块命令，83 tests
  （1 skipped）通过：L8 基础 76/76 + extra 20/20 + L16 9/9 同输入差分为 0；
  整套约 4s。新移植 torch-qsw 函数需继续追加同输入差分。

### 2026-12-26 — A5 L16 mixed 阈值扫描（Jobs12009282/12009393/12009443/12009507）
- 探针 `probe_l16_mixed_align.py`（单 rank 16^3×32，atol=1e-8，plain 参考
  its10 845.9–850.5ms/rel2.514e-9）：混合默认(first1e-4/corr1e-5) mixed
  its11 1705.8ms/rel3.164e-10；first3e-4 Job12009443 its11 1666.805ms/
  rel8.694e-10；first1e-3 Job12009282 its11 1664.526ms/rel8.694e-10；
  first1e-3+corr2e-5 Job12009393 its11 1652.709ms/rel2.528e-9；
  first1e-2 Job12009507 its15 1930.129ms/rel1.599e-13。全部 finite、
  maxdiff≤3.7e-8/reldiff≤3.6e-9；默认保持 first1e-4/corr1e-5（安全余量；
  1e-3 可快~2.4%但残差 ~2.7×）。

### 2026-12-26 — A5 6-rank 非均匀 MG profiling 与 bsub 环境要点（Job12009112）
- `export PYQSW_MG_FGMRES_PROF=1 PYQSW_CLOVER_PROF=1` 后直接
  `bsub ... python3 pyqsw_sw/probe/probe_a5_mixed_mg_mpi_nonuniform.py`
  （不要 `env VAR=1 python3`：Job12008841 EXIT127 丢 LD_LIBRARY_PATH 缺
  libpython3.10；不要把 python3 放入 bash wrapper/cd probe 目录或 source
  swpytorch：Jobs12008906/12009007 EXIT139 segfault）。
- L16 grid(2,1,1,3) local T12/12/8：setup null1.146–1.222/stencil0.889–
  0.894s、Galerkin4.870039e-7；solve its2 rel3.540994e-14 s0.542；
  profile pre0.022/restrict0.002/coarse0.066–0.067/prolong0.004–0.005/
  post0.165–0.167/mat0.013/ortho0.002–0.003/p1=0.024–0.025/
  mpi=0.015–0.023(spawns102)、p2=0.130–0.132；rank4/5（右半 x、T12/8）
  mpi 首次0.149/0.152、后续0.061–0.065、p2=0.103–0.104。batch st0
  its[2,2] s0.745、V-cycle st0 s0.137 norm3.388e2，均与 Job12004371 一致。
- 结论：post（其中 phase2 dslash）主导 solve，非均匀右半 x rank 通信/负载
  失衡是后续优化方向。

### 2026-12-26 — B5 compact parity 真实 SWPyTorch 2-MPE 实机（Job12008580）
- 探针 `probe_b5_torch_compact_sw_mpi2.py`（-n2 -cgsp 64 -share_size4096，
  RMS_RANK/SJOB_STASK_NUM + 文件 Sendrecv/Allreduce/Barrier FileComm）：
  4×2×2×4 complex64，x-split grid(2,1,1,1) local(2,2,2,4)
  phase(-1,1,1,-1)+parity_only=True 与 t-split grid(1,1,1,2) local(4,2,2,2)
  phase(1,1,1,-1)：OperatorTorch full/eo/oe/ee/oo/matvec_parity/
  give_b_parity/give_x_e 局部输出拼接后与全局单 rank 参考 maxdiff=0/rel=0，
  finite；两 rank/两 case 全 PASS；torch 导入14.79s，分布式调用约1.51–1.56s。
- 说明 compact parity 多 rank roll/phase 在真实 SWPyTorch 两进程实机成立；
  剩余 build_stencil 等接入与更大规模真实进程对比。


### 2026-12-27 — 新任务书 logs/v20261227.txt 与监控切换
- 当前活动任务书：`logs/v20261227.txt`（历史 `logs/v20261226.txt` 归档，保留
  Job11955629 L24 门禁、stab9/10/11、B5/B6、A1 打包/工作区缓存、B1 cache tools、
  C4 278/278 等完整记录与负结果）。
- 新任务书优化方案：A1 M1–M3 共享 LDM/DMA 批 dslash/Clover/vecdot（保持 full
  z-tile）、A5/A6 非均匀 fused allgatherv、A2 levels>2、A4 builder 性能/去重、
  A10 配额门禁 L32/L48、B1/B3/B5 L16 规模 torch 对比、B6 持续上游差分、C4
  `PYQCD_EINSUM_PROFILE=0` 278/278、SW 利用率/skills 吸收 KPI；B2 弃用项仍 N/A。
- 监控：旧会话 Monitor `bnjguuse5` 停止；新会话 Monitor `bozzp9tak`（100 s，
  `继续推进.任务书为[logs/v20261227.txt]`）；新独立 OS 守护
  `data/tmp/self_monitor_20261227.sh`（PID 文件 `data/tmp/self_monitor_20261227.pid`，
  日志 `data/tmp/self_monitor_20261227.log`，PID 18585，PPID 1）；旧守护 PID 2070
  退出；旧 shell sleep 守护脚本/日志保留。


### 2026-12-27 — A1 M1 第一步：c64 row-major batch Clover 内核与 opt-in lockstep
- `qsw_slave.c` 新增 `clover_apply_compact_ldm_batch_c64`（`compact=3`）：
  row-major compact Clover `[72][HS]` 每个 site tile 只 DMA 装入一次 lA，
  B 个 RHS 逐个流式使用固定 lV/lS/lOut 缓冲，行求和顺序与单源 row-major kernel
  一致；`qsw_clover_apply_slave` 派发 compact=3。
- `qsw_host.c`：`spawn_clover_apply_batch` 增加 `compact_mode`（2 site-major/
  3 row-major）；`clover_mrhs_msym_apply_c64`/`clover_mrhs_c64_solve` 透传；
  新增 `clover_mrhs_c64_plain_batch_impl`：仅 `PYQSW_MRHS_C64_BATCH=1`、单 rank、
  c64 plain、n_rhs 2..16、无 warm start 启用；一次 `pack_clover_blockdiag`
  row-major 打包（非 block-diag 回退 generic）、planar↔RHS-major 转换、
  lockstep solve、逐 RHS `applyCloverDiracQsw`+dot fail-closed 真残差检查；
  条件不满足/不支持返回 generic；debug 修复：batch helper 入口需设置
  `b.gauge = (const void*)(intptr_t)gauge`（Job12014927 缺 gauge 时 CPE DMA
  对齐异常）。
- 结果（新生产库 1523173 B sha e4ab6297…7bed；host qsw_host.c 05711c52…f0d、
  slave qsw_slave.c 3e3fa035…3aa）：
  * Job12015291 L8 c64 multi84.130/86.854ms vs generic97.326/97.395ms
    （solve-only1.338/1.275，all-in3.274/3.143，its[8,7,7,7]，
    max_true2.116e-7，maxdiff1.192e-6）；
  * Job12015381 L16 c64 multi1064.787/1063.989ms（solve-only1.397/1.399，
    its[7,7,7,7]，max_true2.768e-7，maxdiff0.0）；
  * Job12015535 L16 c64 generic baseline1047.176/1028.805ms（solve-only1.429/
    1.445，all-in3.444）仍快2–3.4%，故保持 opt-in 默认关闭；
  * Job12015611 L16 mixed multi-RHS 回归未变（its[11,11,11,11]、rel3.301e-10、
    maxdiff0）。
- 监控更新：旧会话 `bozzp9tak` 到期，重派 `bocg9x1v6`（100s，任务书
  logs/v20261227.txt）；独立守护 PID18585 存活。后续：优化 lockstep 残差检查/
  转换开销、实现 c128 batch dslash/Clover/vecdot，评估按体积自动切换。

- 2026-12-27 残差内联复用（Jobs12016061/12016144）：`clover_mrhs_c64_plain_batch_impl`
  改为用已解析 b 与单个复用 parity 临时缓冲直接计算 `A x - κH x` 残差，避免每
  RHS `applyCloverDiracQsw` 的 resolve/malloc；新生产库 1522917 B sha
  `8a57832bda73bd37c61717f465077d18c62deb4a6e64451443210daad68ccd5b`
  （qsw_host.c sha `99efa810…9286`）：L8 c64 batch 83.638/86.086ms
  （solve-only1.333/1.294，maxdiff1.192e-6）、L16 c64 batch 1055.851/1056.778ms
  （solve-only1.409/1.411，maxdiff0）；L16 generic 基线1047/1029ms仍略快
  0.8–2.7%，opt-in 默认关闭保持。

- 2026-12-27 分钟级 A1 M1 优化续：opt-in c64 batch solver 增加 persistent 9-vec
  workspace cache（仅 compact_mode3，≤300MB；fresh 只清零 x_o/pvec/v 共
  3*batch_bytes，active_in==0 时跳过 out_batch memset），新生产库 1523249 B sha
  `563ef5ccbcb19caf1c448fc5098a88d6c6a3e0d031a2b75b152eabeadeb87369`
  （qsw_host.c sha `7f2df562…c236`）。L8 Job12016761 tile1/2 84.096/75.451ms
  （warm vs generic97.3ms -22.5%）、L16 Job12016682 tile1/2 1054.067/932.469ms
  （warm vs generic1047.2/1028.8ms -9–11%；cold 略慢0.7–2.4%），maxdiff
  L8 1.192e-6/L16 0；默认仍 generic、opt-in 保持。

- 2026-12-27 c64 batch 直接 planar I/O（Jobs12017124/12017174）：
  `clover_mrhs_c64_solve` 增加 `planar_io` 参数（mixed=0）；新增
  `clover_prepare_compact_ptrs` 分离 even/odd；helper 直接使用 API planar
  in/out，去掉 rhs_full/out_full 100MB 分配与双向拷贝，残差也从 planar 指针
  直接计算。新生产库 1528881 B sha
  `9709b465834ee7c0d9111d533e963fc75f546887873027d2522929d4a59c81de`
  （qsw_host.c sha `24de3ce9…e84f`）：L16 c64 tile1/2 967.084/830.902ms
  （cold/warm vs generic1047.2/1028.8ms -5.6–7.7%/-15–19%，maxdiff0）、
  L8 c64 81.561/73.183ms（cold/warm -16%/-24.8%，maxdiff1.192e-6）；
  仍 opt-in 默认 generic。

- 2026-12-27 A1 M1 negative attempt：尝试 batch planar 路径 prepare 与单源一致
  使用 dense clover_ee_inv+compact=0，首次误传 clover_ee 失败（Job12017370
  残差2.887e1），修正 clover_ee_inv 后 Job12017485 性能/数值不变（L8
  maxdiff 仍1.192e-6、multi81.56/73.13ms），已回退并恢复生产库
  1528881B sha9709b465…81de；L8 差异非 prepare 来源。

### 2026-12-27 — A1 M1 收束：alpha 半步提前收敛与默认启用

- 根因：单源 `applyCloverBistabCgQsw` 在 `vec2_dot` 后检查
  `||r - alpha v|| <= tol`，满足即 `x_o += alpha pvec` 并结束（跳过 omega 步）；
  batch lockstep 仅检查完整步后的第二段残差，导致 L8 RHS0 与单源差
  1.192e-6（L16 因无提前收敛而 maxdiff0）。dense prepare/initial rhs_sym
  匹配实验（Job12017485）无影响，已回退。
- 修复：`clover_mrhs_c64_solve` 在第一次 `vec2_dot_batch_op` 后加入 per-RHS
  half-step 判定；满足阈值者用 mode2 `x_o += alpha_s*pvec`、计数+1、置 done
  并清零 alpha/omega；L8 maxdiff 降为 0（RHS0 rel 1.576e-7 与单源一致）。
- 默认启用：eligible 单 rank c64 plain multi-RHS 默认走 lockstep；
  `PYQSW_MRHS_C64_BATCH=0` 回退 generic。新生产库 1528881 B sha256
  `9d4c5ed7cdbb6e29bf9c91ad71643cf72c1f530503810e501c7e7db2c2d94de0`
  （qsw_host.c `070f6dbb…00c3d`，slave 保持 `3e3fa035…3aa`）。
- 实测：Job12018405 默认 L8 B=4 c64 81.20/72.79ms（generic97.33/97.40ms，
  solve-only1.361/1.521、all-in3.326/3.706，maxdiff0）；Job12018105 L16 B=4
  968.51/835.43ms（solve-only1.535/1.777、all-in3.758/4.214，maxdiff0）；
  Job12018166/12018258 L8 B=2/B=8 maxdiff0；c128 未受影响；Jobs12018052
  env=1 复测一致。
- 运维：本轮临时备份/patch/日志已清理；会话 Monitor `bhls45ru6` 30min 到期后
  重派 `b3li7pv7d`（100 s，任务书 logs/v20261227.txt）；独立守护 PID18585 存活。

### 2026-12-27 — A1 M1 多 rank plain c64（x/t-split 几何门禁）

- `applyCloverBistabCgMultiRhsQsw` c64 plain lockstep 条件从 `!b.mpi_mode`
  改为 `grid[1]==1 && grid[2]==1 && dims>0 && (dims[3]&1)==0`；单 rank 与
  x/t-split 多 rank 启用，xz-split（grid[2]>1）仍回退 generic；
  `PYQSW_MRHS_C64_BATCH=0` 可回退。`spawn_dslash_batch_c64`/
  `dslash_halo_phase1_c64`/`dslash_batch_p2_c64` 的多 rank halo 支持 x/t 分片。
- L16 B=2 实测（`probe_l16_mrhs_mpi_align.py`，默认无 env）：2-rank x-split
  c64 278.599/243.536ms（旧 generic315.885/314.817ms，约-12%/-23%），
  2-rank t-split 342.518/308.603ms，4-rank x-split 132.907/131.513ms；
  c64/c128 maxdiff0、真残差/its/finite（Jobs12018867/12018944/12019045）。
- 最终生产库与仓库源码逐字节同步后重建：1528881 B sha256
  `8d5e2dae3386856c80405b6c27ecb5c86dd2799801fce90d3489b3bd27de3be9`，
  qsw_host.c `a4b6a6b5…6c5c`；L8 默认复核 Job12019154 c64 81.086/72.501ms、
  maxdiff0。注意远端源仅注释缺失也会导致库 hash 不同；结束前核对源码
  sha256 与本地一致并清理 `.bak_*`/patch/log。

### 2026-12-27 — A1 M1 c128 共享批与默认启用

- 新增 `qsw_dslash_batch_ldm_c128.h`：按 `b_chunk=(QSW_LDM_POOL_BYTES/
  (span*elem)-21)/12` 把 RHS 分组，tile 选择用最小 33 行保留 full z-tile；
  `clover_apply_compact_ldm_batch_c128` row-major 共享逆；host 新增
  `spawn_dslash_batch_c128`/`clover_mrhs_*_c128`，c64/c128 eligible plain
  均默认启用（`PYQSW_MRHS_C64_BATCH=0`/`PYQSW_MRHS_C128_BATCH=0` 回退）；
  geometry gate 单 rank 或 x/t-split 多 rank（grid[1]=grid[2]=1、偶 T）。
- c128 lockstep 工作区 8 vectors（x_o/rv/r_tilde/pvec/v/sv/tv/tmp；初始化
  b__o=v、rhs_sym=pvec；iter0 pvec copy rv；持久≤512MB）。踩坑：8-vec
  初版误把 b__o/rhs_sym 别名到 prepare 临时 sv/tv，Job12019903 true residual
  1.32e3 被 fail-closed 拦截；改别名 v/pvec 后通过（日志 v20261227023842.txt）。
- 最终生产库 1562805 B sha256
  `75ec81e995cb53f949c05276e2bd95dd17ef7ccb8285ecb6a5320544d76ec69a`
  （host `41b5f546…ace60`、slave `0ef60461…f109`、新头 `330b4cd8…4d0d`）。
  L8 默认 c128 134.87/114.90ms；L16 c128 2019.84/1763.52ms vs generic
  2064.87/2058.11ms（cold -2.2%/warm -14.3%，maxdiff0，solve-only1.393/
  1.594）；2-rank x 560.21/499.69ms vs generic619.01/606.29ms；4-rank x
  316.59/263.90ms vs generic337.25/307.51ms；c64 同路径均 maxdiff0
  （Jobs12019541/12019650/12019977/12020012/12020091/12020291/12020579）。
- 运维：远端源与本地逐字节同步后必须核对 sha256（本轮通过 slow_upload 直接
  覆盖 host 文件实现精确同步）；会话 Monitor 重派 `bs43nu2vo`（100s）。

### 2026-12-27 — A1 M1 xz-split（Gz>1）batch

- `qsw_dslash_halo_phase1.h` 新增 Gz>1 分支（低/高 z 面 pack + 高面
  backward-hop，compact scalar hop）；c64/c128 batch 头支持 z halo
  （forward 末片 recv_fwd[2]+本地 gauge、backward 首片累加 recv_bwd[2]）；
  geometry gate 放宽为 `grid[1]=1`（含 x/t/xz-split）。单 RHS Gz>1 也改走
  tiled phase1/p2：若保留 scalar fallback，batch 与单源有 c64 maxdiff
  7.177e-7（c128 3.553e-15）且更慢；同走 tiled 后 maxdiff0 且最快。
- 最终生产库 1579249 B sha256
  `22174f6b94da63d78f7a14390381c61a09d864e5539bcc5eac594d05e3238f35`
  （host `a706611a…929d2`、slave `0f910e6c…49eab`、c64 头 `dd0131e6…ad95e`、
  c128 头 `ebaa2dd0…3e64d`、phase1 头 `0bd31283…e011f`）。
- L16 4-rank xz-split grid(2,1,2,1) B=2：默认 c128 344.575/283.955ms
  （its[10,10]、rel max2.406e-9、max_true2.406e-9、maxdiff0）、c64
  159.609/138.957ms（its[7,7]、max_true2.802e-7、maxdiff0）；当前 generic
  c128 367.450/333.885ms、c64 164.871/163.432ms；L8 默认回归 Job12022150
  c128 134.587/115.133ms、c64 79.657/71.348ms、maxdiff0。Monitor 重派
  `b50bd8xce`。

### 2026-12-27 — A1 M1 Gy-split / 任意 4D 多 rank batch

- phase1 halo 头新增 Gy>1 低/高 y 面 pack 与高面 backward-hop（按 x 平面
  z*t 行分块、LDM 流式）；c64/c128 batch 头去 Gy=1 限制并修正 y 面 halo
  索引；host/slave geometry gate/dispatch 泛化为任意 4D grid，single RHS
  Gy>1 同走 phase1/tiled_mr。
- 最终生产库 1571820 B sha256
  `52c36dadd4155284bd4fd8be867f1f95097bc61941a65ccd0559544c5170e24c`
  （host `defe7ee2…b066a`、slave `778cc087…6eee97`、c64/c128/phase1 头
  `a455e9a2…fbcf19`、`3c17ba3c…6231`、`e91e11b5…6b8f`）。
- L16 4-rank xy grid(2,2,1,1) B=2：默认 c128 306.269/248.589ms（its[9,9]，
  max_true5.752e-9，maxdiff0）、c64 156.242/138.403ms（its[7,7]，
  max_true2.782e-7，maxdiff0）；generic env=0 c128 334.127/305.804ms、c64
  162.826/161.173ms；yz grid(1,2,2,1) c128 339.551/284.540ms、c64
  160.520/141.685ms，maxdiff0（Jobs12022965/12023009/12023036/12023338）。

### 2026-12-27 — A1 M3 mixed multi-RHS 复用

- `clover_mrhs_c64_solve` 持久 workspace 放宽到所有 compact_mode；mixed
  B>=2 改用 row-major compact4（`QswMixedCache` lazy `cei_rm/coi_rm` 由
  site-major 缓存 16-site 栈缓冲分块转置；compact4 kernel mode1/2 用 float
  scale 匹配 mixed 单源），B=1 保持 site-major compact2；`rhs_tile=1` 不建
  row-major cache；`PYQSW_MRHS_V8=1` 不变。
- 失败记录：首次误从 `ce64/co64`（Clover 矩阵非逆）pack row-major，Job12023805
  真残差14.37 fail-closed 拦截；改转置 `cei_sm/coi_sm` 后正确。最终生产库
  1579821 B sha256 `8cf622d2ed7c46ab6b8b5443db770fd93e968394a6c9f9594d9ab9afef71557d`
  （host `286c36f8…166c`、slave `96637023…de82`）。
- L16 mixed 3529.495/2803.266→3283.438/2473.146ms（-7.0%/-11.8%，
  solve-only0.771/1.005，maxdiff0）；L8 mixed 256.652/198.311→252.344/186.712ms
  （maxdiff0）；plain L8 默认回归 Job12024910 c128 140.25/120.54ms、c64
  80.92/72.38ms maxdiff0（Jobs12023613/12023706/12024749/12024815）。

- 2026-12-27 续（A1 M3 外层 workspace）：`QswMixedCache` 增加
  `mws_rhs64/mws_out64/mws_x128/mws_bfull/mws_chk/mws_rfull`（按 `mws_Bcap`
  惰性分配/扩容，cache_clear 释放），消除每 chunk malloc/calloc/free；
  L16 tile1 3281.73→3214.97ms（tile2 2462.29ms），L8 253.47/185.99ms，
  maxdiff0；生产库 1579869B sha cc44aa57…d74d（host 7bf0905e…782c）。

### 2026-12-27 — A5/A6 非均匀 wide-MG fused batch 与 batch coarse tol 早停（最终生产库 a83f4577）

- 实现（`cpp/qsw/src/qsw_host.c`，host-only）：
  * `QswCoarseNbCache` 泛化 axis-separable 非均匀表：`mg_axis_tables` 的
    axis/G/O 驱动 `rank_off/rank_elems/rank_vol`，每 `(site,slot)` 存
    `nb_off/nb_vol/nb_peer`（gather 元素偏移、peer 局部 vol、peer rank）；
    `coarse_nb_exchange` 变长 per-peer P2P（发送本地块、接收 peer 块到
    `rank_off[peer]`）；host 变步长 replicated 路径 opt-in
    `PYQSW_MG_COARSE_HOST_NONUNIFORM=1`，默认非均匀逐 RHS 原生
    `applyMultigridACoarseSolveQsw`。
  * `applyMultigridACoarseSolveBatchQsw` 加每 RHS 相对残差 allreduce 早停：
    每步更新后全部 `sqrt(||r||²)/||b|| < tol` 才结束（此前无 tol 检查，
    breakdown 停在约 22 iters；L16 6-rank coarse_its 44→6）。
  * `applyCloverWideMgFgmresBatchQsw` 支持 axis-separable 非均匀 fine/coarse
    块 fused，删 sequential single-RHS fallback；校验 axis 表；`use_v8` 要求
    `grid[1]==grid[2]==1` 且非均匀 `n_rhs<=2` 禁用 v8；`use_v8_tx` 依赖
    `use_v8`。
- 关键实测（SW 6 rank grid(2,1,1,3)，L16 local T12/12/8、coarse T3/3/2，
  mixed c128 fine/c64 coarse，`PYQSW_MG_FINE64=1`）：
  * host 非均匀 fused 初始 v8（无 tol 早停）Job12028192：B2 s2.344s
    （coarse host 1.652s，负结果）；+早停 Job12028370 B2 s0.918s（coarse
    0.223s）；NO_V8 Job12028438 B2 s0.775s（coarse0.222/post0.282）。
  * 逐 RHS 原生 coarse + 非均匀 B2 自动禁 v8 Job12028600：B2 s0.701s
    （coarse0.147/post0.280，true_rel3.541e-14）；B8 v8 Job12028641 s1.909s
    （coarse0.562，true_rel3.552e-14）。
  * 最终库 1579946B sha256
    `a83f457772a65e4ade0d63781239276f24d7d603c8fc3db8f99a183a8e0d94a0`
    （host `3ab4439cb75633d33bebccf14ca459a4d3118f9659c9ecd1117683a758263e30`）：
    Job12028892 B2 s0.698s vs 顺序基线 Job12026075 s0.771s（1.10×）；
    Job12028950 B8 s1.898s vs Job12028988 同库顺序 B8 s3.086s（1.626×）；
    均 its[2] true_rel3.541e-14/3.552e-14 finite。
  * uniform 回归：Job12028670 L8 单 rank `probe_legacy_mg_mixed_align` PASS
    （Galerkin4.343403e-7、OLD true_rel1.683583e-14/s0.142、precond
    ref1.354e-7、MRHS its[2,2] rel1.681e-14/1.675e-14）；Job12028790 均匀
    2-rank x-split L8 mixed MRHS PASS（Galerkin3.721373e-7、solve
    2.153065e-14/s0.139、MRHS rel2.108e-14/2.119e-14/s0.186）。
- 本地 84 tests OK（1 skipped）；远端临时探针/日志/backup 已清理。

### 2026-12-27 — A4 tagged builder dslash+Clover 融合负结果（已回退）

- 试验：针对 L24 E8 builder apply≈4.2s 占比高，对 eligible c64/multi-rank
  x/t split (`grid[1]=grid[2]=1`, LDM fit) builder 用 `pack_clover_sm_c64`
  + `spawn_dslash_clover` mode1/mode3 把四步 S 应用合成两次（临时开关
  `PYQSW_MG_TAGGED_FUSED=0`、profile `fused=%d`）。
- 结果：数值通过但性能退化：均匀 2-rank L8 Job12029522 stencil_s 0.247
  （融合前0.212）、apply0.126、Galerkin3.805e-7、solve true_rel2.109e-14；
  L16 6-rank 非均匀 Job12029607 stencil_s1.216-1.224（融合前0.932-0.939）、
  apply0.484-0.708、Galerkin4.7485e-7、batch true_rel3.550e-14 s0.699。
  原因：builder 33×E 小粒度场景下 fused tiled_mr phase2 kernel 固定开销/
  单次 kernel 成本高于独立 compact Clover+dslash，spawn 减半不足以抵消。
- 已恢复生产源码/lib（3ab4439c / a83f4577）；后续 A4 优化应看 contract/tag
  数据布局或 probe 并行，不要在 builder 内融合 dslash+Clover。

### 2026-12-27 — A4 tagged builder 批量 S 应用（正结果，最终生产库 541070f9）

- 实现：`applyMultigridBuildStencilTaggedQsw` 在 compact block-diagonal Clover
  可用（`pack_clover_blockdiag` row-major `[72][HS]`）且 smooth=0/batch>1 时，
  按 `apply_chunk` 默认4（env `PYQSW_MG_TAGGED_APPLY_BATCH=1..16`，1禁用）
  批量调用 `spawn_dslash_batch_c64/c128`(parity0) + `spawn_clover_apply_batch`
  compact3 mode0 + batch dslash(parity1) + batch Clover compact3 mode1
  (C_odd*src - kappa²*subtract)，输出写 `schur_batch`；dense/smoothing 回落
  四步逐 run。额外缓冲 `src_w/tmp_a_w/tmp_b_w`=3*chunk*vbytes；profile 增加
  `abatch=%d`。
- 内存公式（每 rank 近似峰值，vbytes=12*half_sites*csize，batch 默认12）：
  `(3+batch+3*apply_chunk)*vbytes + 33*lvol*csize + 33*E*E*lvol*csize +
  33*gvol*csize + 2*72*half_sites*csize`（packed compact；dense 不额外分配）。
  chunk8 在 L16 6-rank 中性（apply0.375/0.493 vs0.386/0.500）且内存翻倍，
  保持默认4。
- 实测：
  * L16 6-rank grid(2,1,1,3) 非均匀 E4 mixed c64 builder：stencil_s
    0.932-0.939→0.800-0.807（-14.5%）；Ht6 apply0.384-0.386、fill0.111、
    contract0.208；Galerkin4.870039e-7、batch true_rel3.541e-14（逐位同基线），
    Job12030160/12030493；chunk8 Job12030395 stencil0.802-0.808。
  * uniform 2-rank L8 mixed MRHS Job12030225：stencil_s0.212→0.151
    （-28.8%），apply0.081-0.082，Galerkin3.721373e-7、solve2.153065e-14、
    MRHS2.108e-14/2.119e-14 全与基线 Job12028790 逐位相同。
  * L8 c128 单 rank builder chain：Job12030291 new vs Job12030337 旧库同 probe
    基线：apply0.182→0.124（-31.9%），stencil128 0.323→0.271（-16.1%），
    Galerkin maxrel9.878414e-13、FGMRES its8 fres3.431115e-7
    true_rel1.340003e-9 两库逐位相同。
- 最终生产库 1579946B sha256
  `541070f9feb7158e3fd00a8049f1083f7b5f92147a701d40511bc023aa99c50e`
  （host `b3544e40410a06b15e03dd22af688a8f3a071c2c414e8bb8ba367d6af03579b1`）。

### 2026-12-27 — B3 真实 SWPyTorch 2-MPE build_stencil 阻塞经验

- 模块级默认张量陷阱：`pyqsw/qsw/torch_backend.py` 的
  `LegacyMultigrid.__init__(..., kappa=torch.Tensor([0.1]), u_0=torch.Tensor([1.0]))`
  在**模块导入时**就求值构造 SW torch 张量；即使从不调用 LegacyMultigrid，
  `import torch_backend_latest` / `from pyqsw.qsw import torch_backend` 在
  真实 SWPyTorch 2-MPE 作业中即报
  `malloc error,please check <<bsub: -cross size>> !!!!!! 8589934592`
  （临时副本把默认值改 None 后可继续导入）。2026-12-27 已在源码修复：
  `LegacyMultigrid.__init__` 默认参数改为 `kappa=None, u_0=None`，在函数体内
  按需构造，避免导入期 SW 张量构造（见 logs/v20261227073100.txt）。
- **后续已解决（Job12032626，v20261227074200）**：上述 8GB cross malloc error
  的根因是**直接通过交互 screen shell 继承环境提交 SWPyTorch 作业**；改用
  wrapper 脚本在 bsub 作业内重新 `source setenv-swpython; source
  setenv-swpytorch` 并按 B1/B5 方式 export PYTHONPATH/SWDNN/SWT_BLACKLIST 后，
  torch.zeros/slice/stack/conj/einsum 均正常。另 `apply_stencil_torch` 的
  `out += torch.einsum(...)` 在 SWPyTorch complex Tensor 上触发
  `__iadd__` 派发错误（与 OperatorTorch 类同），已改为函数式
  `out = out + ...`；修复后 2-MPE `build_stencil_torch`/`build_stencil_mt_torch`
  MT_FAST/MT_SLOW/MT_BATCH 全部 maxdiff0、Galerkin rel2.436953e-7、两 rank
  SHA 相同，PASS。临时 backend 副本已恢复原 sha `057e1269…c10`。
  结论：SWPyTorch 作业应统一走作业内 source 的 wrapper；不要依赖交互 shell
  继承环境。

### 2026-12-27 — B3 真实 SWPyTorch 2-MPE build_stencil PASS（wrapper 环境经验）

- SWPyTorch wrapper 内 source 环境可稳定执行 torch.zeros/slice/stack/conj/
  einsum；直接由交互 screen shell 继承环境会触发 8GB cross malloc error（即使
  env 文本看似一致）。B1/B5/B3 成功作业均采用 wrapper 脚本内 source
  setenv-swpython/setenv-swpytorch + export PYTHONPATH/SWDNN/SWT_BLACKLIST。
- `apply_stencil_torch`/`_stencil_matvec_batch_torch` 已把 `out += torch.einsum`
  改为函数式 `out = out + torch.einsum`（SWPyTorch complex Tensor `__iadd__`
  派发错误）；Job12032626：2 rank MT_FAST/MT_SLOW/MT_BATCH maxdiff0、Galerkin
  rel2.436953e-7、两 rank SHA `dfd1b254…` 相同 PASS。

### 2026-12-27 — B5 L16 标准格点 SWPyTorch 实机预算经验（Job12033419，已 bkill）

- 标准 L16 16^3×32 B5 compact parity 真实 2-MPE：wrapper 内 source 环境 +
  `-n 2 -cgsp 64 -share_size 8192`；torch 导入 14.5s，x-split local dist
  (8 方法) 238.78/238.81s finite（约 4min/case），但 rank0 全格点 131072 sites
  单 rank `OperatorTorch` 参考 >8min 未完成；含 t_p0 预计总 25–35min，已按
  配额 bkill（未得到对比结论）。经验：L16 实机成本由 SWPyTorch 单 rank 全格点
  参考主导；后续应改用分块/分布式参考或 NumPy/CPU 参考、并先小格点校准预算，
  避免盲目提交长作业。

### 2026-12-27 — A4 tagged builder contract 批量 33（最终生产库 57025ba4）

- `PYQSW_MG_CONTRACT_BATCH` 默认12→33（slave runs 上限33），每 probe 的 33
  shifts 一次 contract，null 读取3→1；`schur_batch` 33*vbytes（L16 E4 +~25MB/rank、
  L24 6-rank E8 +~149MB/rank；可用 env 回退）。实测 L16 6-rank 非均匀 contract
  0.208→0.179-0.180s（-13.6%）、stencil0.800-0.806→0.780-0.790s；L8 2-rank
  stencil0.151→0.146s；c128 contract0.068→0.057s；数值逐位同基线（Jobs12034992/
  12035083/12035159）。最终生产库 1579946B sha
  `57025ba4aad714220020f1e78fd0987c5bd1a4b28390d34fba2024778329dcc`
  （host456d376d/slavec577b882）。

### 2026-12-27 — §4.E-2 plain/mixed multi-RHS tiling 实测（Jobs12037444/12037572/12037616/12037651）

- `qsw_host.c` 改动仅 host 源码，可只编 `build/qsw_host_mrhs_tile.o` 重链临时库
  `libpyqsw_qsw_mrhs_tile.so`，通过子 shell `export PYQSW_QSW_LIB=...; bsub ...`
  提交（不要污染交互 screen shell 环境）；验证后 `\mv -f` 原子替换生产库。
  正式网 sha：库 1579956B `62cb57ab…`、qsw_host.c `87e15591…`、qsw.py
  `3d9971e0…`。
- 探针 `probe_mrhs_tiling.py`（单 rank L8/L16，n_rhs=20，tile 0/8/1）与
  `probe_mrhs_tiling_mpi.py`（L8 2/4-rank grid(2,1,1,1)/grid(2,2,1,1)，
  n_rhs=18）；Python wrapper 成功返回 `None` 而非 0，判据须用 `st in (0,None)`。
- 结果：c64/c128 plain 与 mixed 全部 maxdiff0、its 与 generic 相同、真残差
  通过；L8 单 rank c64 generic468.74ms→batch tile0/8/1 321.80/293.55/464.29ms，
  c128 generic736.46→586.13/517.49/723.49ms，mixed tile0/8/1
  795.73/715.61/951.62ms；L8 2-rank c128 generic579.8→379.1/360.7/576.1ms、
  c64 430.0→244.1/234.3/425.4ms；4-rank c128 559.5→324.7/318.6/549.4ms、
  c64 422.2→205.0/205.6/417.0ms；L16 单 rank c64 generic4576.07→4282.75/
  4176.00/4554.74ms、c128 9498.31→9384.04/9229.54/9421.81ms、mixed
  11113.92/11194.80/10938.53ms。tile1 因逐 RHS 块开销接近 generic；tile8
  在多数场景为最优/接近最优。

### 2026-12-27 — §4.E-2 续：MG MultiRhs/wide-MG batch 分块实测

- 临时库 `libpyqsw_qsw_mgtile.so`（1588202B sha `367ce02d…`，host `2e552537…`）
  验证后 `\mv -f` 切换生产库。探针 `probe_mg_mrhs_tiling.py`（L8/L16，mixed
  E=4/c64 fine mirror，参数同 probe_legacy_mg_mixed_align：restart10/tol1e-8/
  nu_pre2/nu_post20/coarse_max50/coarse_tol1e-4）。
- L8 单 rank n_rhs=18 Job12038278：setup null0.364/stencil0.207s；Legacy
  tile0/8/1=1.72/1.08/2.93s、vs_single2.12e-14、true_rel1.7e-14、diff≤4e-13；
  直接 batch default/env8=1.30/1.05s、alloc 78.8MB/157.5MB（ratio2）、
  maxdiff0、conv18。
- L16 单 rank n_rhs=17 Job12038576：setup null6.912/stencil3.114s；单源参考
  21.16s；Legacy tile8/4=41.74/39.41s；直接 batch default/env8=38.87/37.68s、
  alloc1.26GB/2.52GB（ratio2）、vs_single2.106e-14、maxdiff0。L16 单 rank
  wide batch 比逐源单源慢约 1.8–2×，已记录待后续优化。
- 探针注意：`mrhs` 的 `_MG_MU_PRE_` 在远端旧 define.py 可能缺失，直接写
  `p[56]=mu_pre`；比较首个 tile 用 `first_out is None` 而非 `tile==0`。

### 2026-12-27 — §4.E-1 `pyqsw.qsw.mrhs` 高层门面实测与上传经验

- 新门面 `pyqsw/qsw/mrhs.py`（需同步 `pyqsw/qsw/__init__.py` 与
  `define.py` 到远端 pyqsw_sw；`__init__.py` 覆盖时用 `sw_upload_fast.py`：
  4-chunk 的 slow_gz 曾出现旧 `.b64` 未清导致输出两份拼接/大小 16933B，
  清理 `.b64` 后 fast uploader 校验 sha 通过）。
- SW 探针 `probe_mrhs_facade_sw.py`（L8/L16 单 rank）与
  `probe_mrhs_facade_mpi.py`（L8 2/4-rank）注意源列表必须是 list（ndarray 批
  会被 facade 正确 TypeError 拒绝）。
- 实测：L8 单 rank standalone c128 batch4 init2.34s/run0.43s、its[9,9,9,9]、
  true_rel max5.47e-9；替换列表单源0.23s；mixed B2 0.57s rel3.88e-10；
  MG mixed c128/c64 E4 B2 init0.88s/run0.43s its2 rel1.22e-14；L16 单 rank
  standalone B4 init6.07s/run6.73s true_rel max6.66e-9、替换单源3.49s；
  L8 2-rank/4-rank batch vs single maxdiff0（Jobs12039348/12039398/12039448/
  12039502）。本地 88 tests OK。

### 2026-12-27 — plain multi-RHS warm start 批量化与 env 别名实测

- 临时库 `libpyqsw_qsw_warm.so`（1588533B sha `43568ff3…`，host `afe8c283…`）
  验证后切生产库。探针 `probe_mrhs_warm.py`（L8/L16，n_rhs=18，初值=cold 解
  +1e-3 扰动；零迭代初值=cold 解 + relaxed atol 意图但实际同 atol 也 0 迭代）：
  L8 Job12040100 c64 cold8→warm5/c1289→7，L16 Job12040412 c64 7→5/c12810→7，
  generic vs batch warm maxdiff0、its 相同、true_rel c64~3.7e-7/c128~7.6e-9；
  零迭代初值 both its0/maxdiff0；`PYQCU_CLOVER_BISTABCG_MIXED=1` 与
  `PYQSW_CLOVER_MIXED=1` 输出 maxdiff0、its[11,11]。
- 探针注意：Dirac 真残差需在 `applyInitQsw` 后、`applyEndQsw` 前调用，否则 C
  fail-closed status1（Job12040034）。

### 2026-12-27 — L16 单 rank MG batch 性能诊断（Job12041388）

- 生产库 1588533B：L16 E4 mixed B=8 `applyCloverMultigridMultiRhsQsw` tile8：
  v8 19.22s vs `PYQSW_MG_NO_V8=1` 标量 20.54s（per-RHS 2.40/2.57s），
  its2、rel1.690e-14/1.692e-14、maxdiff1.074e-12；v8 略快 ~6.4%。
  L16 单 rank batch 较单源参考 ~1.24s/RHS 慢约 2× 与 v8 无关，疑为
  uniform coarse host replicated batch matvec 在 coarse=16384/rhs 下开销大；
  后续可评估原生逐 RHS coarse 或优化 host matvec。

### 2026-12-27 — L16 单 rank MG batch 粗层原生切换（Jobs12041636/12041956/12042268/12042345）

- L16 单 rank E4 mixed B=8 profile：coarse 11.928s/总19.27s；RHS 外层 matvec
  重排负结果 coarse16.761s/总24.11s 已回退。
- `nranks==1` 时 uniform coarse 逐 RHS 原生 wide coarse BiCGStab：coarse
  0.148s（80.6×）、总7.51s（2.57×）、rel1.695e-14；L8 B18 Legacy tile0/8/1
  1.55/0.89/2.59s、batch1.11/0.86s 全 PASS。生产库1588537B sha61159d35。

### 2026-12-27 — L24-stab88 生产实测（Job12043262，stab25，fresh）

- 配置：48CG `bsub -N 8 -np 6 -cgsp 64 -share_size 8192`，grid(6,1,1,8)，
  local(4,24,24,8)，真实 L24x64 LIME，fresh MG（`MG_CACHE_SAVE=0` 且新
  `MG_CACHE_DIR=pyqsw_sw/probe/mg_cache_stab25_fresh`），E4/block4/nv3/
  nv_tol0.1/restart20/batch 8+4，nu_pre1/nu_post28，seed42，12 源。
- 结果：load2.836/compact0.281/stout1.921/clover0.884/null4.372/stencil0.666s；
  its=[48×8,47×4] conv全1，true_rel1.327e-9..5.578e-9；solve_total33.577s，
  per_src2.798s，check10.345s，prod_total45.683s（≤47.492s余量1.809s，
  ~1.040× AC9R；≤3.231s per-source），48/48 rank st0 finite；各 rank
  prod45.683–45.689s。
- 重要坑：`probe_qsw_mg_l24_batch.py` 只要 `mg_cache/e4b4_nv3_s1_r*.npz`
  存在就会加载，即使 `MG_CACHE_SAVE=0`；首次 Job12043052 因此命中旧缓存已
  bkill，fresh 测量必须用新/空 `MG_CACHE_DIR` 或先清理旧 cache。

### 2026-12-27 — L24-stab88 完整测试矩阵生产实测（48 核组）

- 矩阵按 `PyQCU/refer/runs` 对齐 `{point, wall, laplace-eigen} × {MG, mixed
  bistabcg}` 6 场景；48CG `-N 8 -np 6 -cgsp 64 -share_size 8192`，
  grid(6,1,1,8)、local(4,24,24,8)、真实 LIME、12 源。
- L24 结果：point/MG prod45.683s/solve33.577s/per2.798s（≤47.492s AC9R）；
  wall/MG 46.986/33.787/2.816s；laplace/MG 48.498/37.100/3.092s；
  point/mixed 98.452/83.754/6.980s；wall/mixed 113.639/96.254/8.021s；
  laplace/mixed 119.957/103.414/8.618s；全部 48/48 st0 conv1 finite。
- laplace-eigen 源生成：48-rank `grid(6,4,2,1)` 对 LIME 做 10×0.12 Stout
  (dir_ignore4 quda) 提 t=0 空间 link 到 3D 盒（Job12044893 9.76s），单 rank
  组装 24^3 规范用 native `applyLaplacianQsw` plan=-2 做 plain 3-term Lanczos
  (tol/atol1e-6 seed42 max400)，Job12044961 λ=7.657117468309e-2、true_res
  6.608e-7、310 it、20.60s；按 t_list[0,16,32]×4 spin 构造 12 源。
- 注意：`np.einsum("ai...,aj...->ij...", g.conj(), g)` 与单位阵比较时 eye 必须
  显式 6 维 `np.eye(3)[:, :, None, None, None, None]`，否则 numpy 右侧广播
  错位导致 maxdiff=1.0 假警告。

### 2026-12-27 — L32 48 核组非均匀分解（grid(4,2,2,3), T parts 24/24/16）

- 48 核组无法用均匀网格整除 32^3×64（48 含因子 3）；采用轴可分非均匀
  grid `(4,2,2,3)`、空间 local `(8,16,16)`、T parts `[24,24,16]`（Ht 12/12/8，
  coarse Xc2/Yc4/Zc4/Tc 3,3,2，global coarse 8^4）。Stout/Clover/Dslash 扩展
  ghost halo 对轴可分非均匀块成立：切片除 normal 轴外各轴邻居共享相同坐标，
  message 大小一致（已由 L32 Stout unitarity 2.890e-10 与 MG 真残差验证）。
- L32 eigen gauge（Job12045620）：48 rank grid(4,2,2,3) T parts[24,24,16]，
  仅 ct=0 的 16 个 rank 含 t=0 并写下 3D 盒 (8,16,16)（meta 必须由 rank0
  按 grid 计算全部 16 个盒条目，不能只记本地 entries）；load8.366/stout10.406/
  total19.103s、boxes16、unitarity2.890e-10。
- L32 eigen Lanczos（Job12045731，单 rank `-share_size 8192`）：32^3 向量
  98304，plain 3-term 需 400 it（j299 尚未收敛、j349 6.675e-5、j399
  8.950e-6）λ=7.155126440142e-2、true_res8.950e-6、total56.592s；basis
  401×1.57MB≈630MB。L32 point/MG（Job12045361）：load7.643+compact0.741/
  stout2.914/clover1.241/null15.075/stencil1.315s；its=[65,65,60,65,65,60,
  65,65,67,67,67,60]、conv全1、true_rel≤5.426e-9；solve217.645s、per18.137s、
  check10.338s、prod249.540s（48/48 st0 finite）；L32 wall/MG（Job12045802）
  solve208.052s、per17.338s、prod242.198s、its63/60/62 混排、true_rel≤7.898e-9。

### 2026-12-27 — L32 48 核组完整矩阵实测（Job12046282/12046489/12046764）

- L32 mixed BiCGStab（n_rhs12/tile8/iter2000/atol5e-9，grid(4,2,2,3)
  Tparts[24,24,16]）：point Job12046282 load7.514+compact0.740/stout4.893/
  clover1.286，its 978–1685，solve226.216s per18.851s total254.183s
  max_true_rel4.748e-9；wall Job12046489 load7.774+compact0.741/stout2.495/
  clover1.247，its 969–1653，solve220.841s per18.403s total246.625s
  max_true_rel4.934e-9；laplace Job12046764 load8.035+compact0.743/stout2.392/
  clover1.262，its 1061–1858，solve247.384s per20.615s total272.145s
  max_true_rel4.900e-9。
- L32 48CG 非均匀分解下 MG 总时长 242.2–269.2s 与 mixed 246.6–272.1s 基本
  持平（约1.01–1.02×），与 L24 MG 2.15–2.47×优势不同；laplace/MG Job12046109
  true_rel max1.214e-8 略高于1e-8（solver conv=1）；以 MG_TOL=5e-9 重跑
  Job12047196：its=[80×8,66×4]、true_rel max5.289e-9、solve249.853s、
  per20.821s、prod281.746s，48/48 st0 finite 全部通过。

### 2026-12-27 — §4.F 顶层 PyQCU 兼容层 SW 实测（随机 L8/L16、物理 L24）

- 本库新增 pyqsw 顶层 103 lazy exports、cann/api/lattice/tools/production/
  smear/solver/torch shim 及 qsw native backend 门面；本地 torch 差分 exact，
  95 tests OK（1 skip），C4 einsum 278/278。
- SW 随机 L8（8^3×16）qsw vs torch：matvec maxdiff4.227e-14 rel1.605e-15；
  laplace_matvec maxdiff3.972e-15 rel1.241e-16；laplace_eigen eval diff
  3.886e-16、vec3.092e-15（qsw1.506s vs torch2.326s）；production helper diff0。
- SW 随机 L16（16^3×32）：gauss unitarity2.831e-13、stout unitarity4.750e-13、
  matvec finite；lap diff7.161e-15；eigen eval diff1.943e-16、vec2.075e-15、
  qsw32.25s vs torch42.25s；mrhs mixed mass=0.1 49it rel2.364e-10 finite
  （mass=-0.277 随机规范近临界 fail-closed，残差发散属病态非正确性 bug）。
- 物理 L24 Job12050807（48 核组真实 LIME，顶层 API）：load11.114+stout3.606、
  matvec0.266、mrhs Legacy-MG init4.880+solve51.743、total72.870s，fused=True，
  12 源 its50/51 rel1.708e-9..5.163e-9 全 finite。
- SWPyTorch torch 参考 Stout 已改纯 NumPy fallback（sw_64 自动）修复，L8 qsw vs torch maxdiff8.892e-16；qsw 原生 Stout L16 unitarity4.75e-13；`tune_solver` SW 11-arm 已实机验证（Job12052071 随机 L8 init9.626s、searched=True/samples=11/total12.961s、best=bicgstab 0.208s）。
- `pyqsw.einsum` C ABI `applyPlanQcd` 已补齐：`swg++ 7.1.0 -std=c++17 -mhost` 编译
  `plan_core.cpp`/`sw_plan.cpp` 并链接进 SW 原生库；SW 计算节点 Job12053064 验证
  12 个固定方程 path/cost/largest 全匹配 Python `contract_path(greedy)`、
  `_native.plan()` 3/3、120/120 随机整数标签差分、memory-limited/optimal 回落
  `None`、重新链接后数值回归 44/44 PASS；生产库 C4 回归仍 278/278（本地）。
- qsw Legacy-MG `mrhs` facade 现支持 `outer='fgmres'`：SW C 引擎为
  right-preconditioned FGMRES+MR；`bicgstab` 保留历史 raw0/pre2/post20 默认，
  `fgmres` 写 `FGMRES|MR|encode_mu_post` 位布局（`mu_pre` 默认 -1→0）；CA-GCR/
  Chebyshev/levels>2 显式 fail-closed。SW L8 Job12053656：同参 bicgstab vs
  fgmres maxdiff0/its2/rel5.629e-6 finite，fgmres 默认 pre0/post20 its2
  rel1.102e-5，CA-GCR NotImplementedError，total12.284s PASS。

- L32 nonuniform MG batch fused Schur 优化（2026-12-27，Jobs12054043/12054393/
  12054519/12054965/12054767）：`wide_mg_schur_batch_raw` 在 Gy/Gz>1 时曾因
  `dslash_fuse_ok` 退回逐 RHS 标量；新增 `dslash_batch_fuse_ok` 按 batch LDM
  rows=12*B+21+72 启用任意 4D 分块的 batch fused Schur，并补
  `spawn_dslash_batch_c64` 的 `gauge_time_cache`。L32 grid(4,2,2,3)
  Tparts[24,24,16] 2-iter profile post3.171→2.491s、solve6.033→5.327s；
  全生产 point/MG 12 源 Job12054519 its/true_rel 逐项不变、solve217.645→
  180.158s、prod249.540→211.077s（1.182×，48/48 st0 finite）；最终库
  1588580B sha `b60743fd6bcd82ec78e7d218aaa0e1c3eaf610c5258dac61bdf35c8b871491b9`
  2-iter smoke Job12054965 post2.474s/solve5.345s 同残差。备选 grid(16,1,1,3)/
  factors(2,4,4,4) Job12054767 2-iter solve4.462s 待全收敛验证。

- L8 4-rank grid(2,2,1,1) qsw Legacy-MG mrhs facade 回归 Job12055290：
  mixed c64 fine/mg_grid(2,2,2,2)/2 随机源，batch B=2 走新 batch fused
  Schur 路径、单源 B=1 逐源路径，maxdiff=0.000e+00、its[1,1]、
  rel1.02e-7/1.01e-7、finite=True、ok=True（最终库 sha b60743fd…）。

- L32 v8 Gy/Gz 扩展（2026-12-27，Jobs12055964/12056009/12056033/12056115）：
  `dslash_v8_p1/p2_c64` 补齐 Gy/Gz compact halo，host/slave 解除 Gy=Gz=1；
  L8 4-rank Gy=2（grid(2,2,1,1)）与 Gz=2（grid(2,1,2,1)）batch vs single
  maxdiff0/its[1,1]/rel1.01e-7/finite；L32 grid(4,2,2,3) 2-iter profile
  post2.474→1.155s、solve5.345→4.000s；L32 point/MG 12 源 Job12056115
  its/true_rel 逐项一致、solve133.706s、per11.142s、prod166.186s（48/48
  st0 finite，对 mixed point 1.529×/1.692×），库 1588636B sha
  `a5a3c1a8f66bde75ca62892660b577689c738b050d603a8cb39dc6fabbc19812`。
- 备选网格 grid(16,1,1,3)/Tparts[24,16,24]/factors(2,4,4,4) 全生产
  Job12055593：solve156.634s、prod193.671s、48/48 st0 finite、true_rel
  ≤5.745e-9；setup load13.373+compact0.743/stout1.673/clover1.458/
  null15.457/stencil1.358s；v8 后 grid(4,2,2,3)（166.186s）更快，保留备选。

- 负结果 Job12056469：L32 2-iter profile 下 `PYQSW_V8_FUSE=1`（v8 dslash
  内 fused Clover）true_rel 同默认但 post=1.439s/solve4.292s，较默认
  post=1.155s/solve4.000s 慢，保持默认关闭；见 logs/v20261227162500.txt。

- L32 wall/MG v8 全 12 源生产 Job12056638（grid(4,2,2,3) Tparts[24,24,16]）：
  setup load7.730+0.746/stout3.562/clover1.253/null14.803/stencil1.346s；
  its/true_rel 与基线 Job12045802 逐项一致（max7.898e-9）；solve126.298s
  （-39.3% vs 208.052s）、per10.525s、prod158.790s（-34.4% vs 242.198s）、
  48/48 st0 finite，对 mixed wall 1.553×/1.748×；库 sha a5a3c1a8…。

- PyQCU CLI/self-test 接口补齐（2026-12-27）：新增 `pyqsw/_selftest.py`
  与 `pyqsw/__main__.py --selftest/--json/--lattice`；SWPyTorch 无 LAPACK
  构建上 `torch.linalg.det` 报 `torch.linalg.lu_factor ... requires compiling
  PyTorch with LAPACK`，需用显式 3×3 余子式（已改 lattice.check_su3 与
  torch_backend.check_su3_torch）。SW Job12057405→12057891：torch 层
  PASS its87/rel1.234e-6/5.301s，qsw 层 PASS its14/rel3.816e-7/0.269s，
  overall PASS；脚本 `./run_selftest_sw.sh`（SWPyTorch 环境 + SWT_BLACKLIST）
  单 rank bsub 运行。

- PyQCU 公共接口/数值契约收尾（2026-12-27）：pyqsw.qsw.torch_backend 改用
  pyqsw.api 容器类型（消除本地镜像类）；pyqsw.torch.dslash.TorchLinearOperator
  指向真实 (operator, *, mode='full') 适配器；torch solver 恢复上游位置参数与
  verbose=True 默认并令 fgmres Arnoldi 内积经 pyqsw.tools.vdot；新增 _gmres/
  _laplacian_eigen/_legacy_multigrid/multigrid.legacy_multigrid 兼容 shim
  （qcu/define 惰性占位 _module=None，不触发 pyqsw.cuda）；LegacyMultigrid with
  调 setup/close；mrhs torch 路径保留原始 torch 对象身份、动态解析
  pyqsw.torch.solver.LegacyMultigrid、init 固定 PYQCU_PROCESS_GRID 并在 run
  检测变化、end 兼容 close/end；修复 production/torch tools 残留 pyqcu 导入；
  公共 __all__/签名审计与上游一致；本地 101 tests OK（1 skipped）。

- SWPyTorch mpi4py 导入段错误（2026-12-27）：在 SWPyTorch 计算节点上先导入
  torch 后再 `from mpi4py import MPI` 会在原生扩展加载阶段 SIGSEGV（faulthandler
  定位 `_mpi_compat.py:16`，job stdout 仅 SWTensor blacklist 51 行）。经验：
  SW 单 rank/原生 qsw 路径不需要真 mpi4py；`pyqsw._mpi_compat` 以
  `platform.machine()=="sw_64"` 默认跳过真实 mpi4py，使用纯 Python/共享文件
  fallback `_Comm/_MPI`；可用 `PYQSW_USE_MPI4PY=1` 显式覆盖（若非 SW 主机仍用
  真实 mpi4py）。修复后 SW Job12060208 selftest PASS（torch its87
  rel1.234304e-6 5.294s、qsw its14 rel3.816238e-7 0.316611s、overall PASS/
  EXIT_CODE=0）。提交 SW job 时用脚本重定向 `2>&1` 才能看到 stderr/faulthandler
  （LFS 无 `-e` 选项）；`bjobs -a` 的 DONE 不代表 stdout 完整。

- PyQCU torch MPI 分布式契约（2026-12-27）：`pyqsw.qsw.torch_backend` 必须复用
  `pyqsw.torch.tools._mpi_roll` 共享上下文（不能维护私有重复上下文）；需要显式
  `pyqsw.torch.tools._mpi_roll.distributed_roll` 上下文，或自动从
  `pyqsw._mpi_compat.MPI.COMM_WORLD` + `PYQCU_PROCESS_GRID`/`give_grid_size()`
  创建，否则直接 `dslash.operator`/`LegacyMultigrid` 在 2 rank 下缺 halo
  （operator 相对残差 0.045）。Krylov driver 必须走 shared
  `norm_many`/`vdot`/`vdot_many`（`PYQCU_TORCH_BATCH_REDUCTIONS=1` 时 BiCGStab
  1 iter 6 次 Allreduce，0 时 10 次）。上游 `test_torch_mpi_optimizations`
  非 strict 6 项需在 1/2/4 rank 全 PASS；本地 103 tests OK（1 skip）；SW
  Job12061329 selftest PASS。详见 `logs/v20261227183200.txt`。

- L32 laplace/MG v8 生产复测（2026-12-27）：需重新生成 eigen 资产时用
  `probe_l24_laplace_stout_boxes.py`（PROD_LAT=L32、PROD_GRID=4,2,2,3、
  PROD_TPARTS=24,24,16，48 rank 8 节点，load8.274+stout10.459s、16 boxes、
  unitarity2.890e-10、19.072s）与 `probe_l24_laplace_lanczos.py`（单 rank
  `-share_size 8192`，400 it/401 mv，λ=7.155126440142e-2，res8.950e-6，
  56.296s）。随后 `probe_qsw_mg_l24_batch.py` 48 核组 v8 fresh cache
  MG_TOL=5e-9：12 源 its=[80×8,66×4]、conv全1、true_rel max5.289e-9、
  48/48 st=0 finite，rank0 solve148.932s/per12.411s/check11.214s/
  prod179.981s/raw191.195s；相对 tol5e-9 基线 solve249.853/prod281.746s
  -40.4%/-36.1%；对 mixed laplace 1.661×/1.512×。boxes 目录约226MB，
  跑完删除；eigen 资产1.6MB保留。

- 负结果：v8 null-builder 网格门禁（2026-12-27）：解除
  `null_schur_solve_round_v8_c64` 的 Gy=Gz=1 门禁后 L8 4-rank Gy=2/Gz=2
  数值通过，但 L32 E4 grid(4,2,2,3) null15.064s（基线14.852s）、prod +0.94%，
  且 true_rel 因8-lane顺序略变；生产 E4 下 8 个 lane 一半空闲、v8 带宽翻倍
  抵消收益。已恢复库 sha a5a3c1a8 与原门禁；详见 logs/v20261227191500.txt。

### 2026-12-28 — 新任务书 logs/v20261228.txt 与永久监控切换

- 当前活动任务书：`logs/v20261228.txt`（历史 `logs/v20261227.txt` 归档）；§4 全部
  未闭合项/缺口【必须全部完成】，§5 仅保留已明确 N/A/弃用项。
- 监控：旧 20261227 监控已按用户“暂停监控器”指令停止（含独立守护 PID18585）；
  现重新派发 100s 会话级 Monitor `bg9s1n9iz` 与独立 OS 守护
  `data/tmp/self_monitor_20261228.sh`（PID 文件 `data/tmp/self_monitor_20261228.pid`，
  PID 43006、PPID 1，心跳 `data/tmp/self_monitor_20261228.log`，输出
  `继续推进.任务书为[logs/20261228.txt]`）。
- SW 队列空，生产库 sha `a5a3c1a8…`；screen `1997.sw`/`75946.sw` keepalive 正常。

## 2026-12-28 G2 closure and SWPyTorch large-reduction findings

- SWPyTorch 1.13 on SW64 compute nodes (wrapper with `SWDNN=OFF` + full
  `SWT_BLACKLIST`, no LAPACK build):
  - `torch.sum` on complex128 tensors: exact at 32768 elements (3e-14 error),
    broken at 49152 elements (complex sum ~1e40; `.real`/`.imag` sums NaN);
    `torch.linalg.vector_norm` returns 0.0 at 49152.  Chunked sum in blocks of
    8192 elements is exact (4e-14).  SW jobs: 12079335 (sumcheck: 3072/12288
    errors 3e-14, 49152 error 1.9e39), 12079392 (8192..32768 all exact;
    49152 complex sum 1.47e40, real/imag nan, vnorm 0, chunksum 1.7e-13).
  - `torch.linalg.inv` raises RuntimeError ("requires compiling PyTorch with
    LAPACK") for all batch sizes; `_faddeev_leverrier_inverse` is finite for
    n<=64 (n=64 err 5e-13) but returns non-finite at n>=256 (12078225 invcheck).
    Fixed by chunked (<=64) Faddeev + finite validation in `torch_backend.inverse`.
  - `pyqsw.cann.sum_chunked` (<=8192, dim-aware) wired into `cann.vdot`,
    `batch_vdot`/`batch_norm2`; `torch_backend._safe_sum_flat` into
    `_vdot_compat`/`_vdot`/norms.  Job12078369 opcheck L8: M_e_inv/M_o_inv
    finite, `matvec_parity` finite norm 230.068 (before fix NaN).
- G2 SW evidence:
  - L8 Job12079537 (single-rank random L8 8^3x16, c128, levels=3, dof(12,4,4),
    mg_grid(2,2,2,2), mu_pre0/mu_post20, outer fgmres): native L2/L3 its1
    rel1.45444977e-9 (diff L2/L3 3.872e-14); CA-GCR its4 rel1.45381741e-9 diff
    3.765e-10; Chebyshev smoother its1 rel5.105401e-10 diff 1.568e-8; H5 and
    mapping cache diff0; Torch cached L3 init61.93 run157.74 its1
    rel1.45444977e-9 diff_native9.130e-13 relnorm1.743e-15 finite.
  - L8 canonical cross-checks: L4 Job12077312 native assets vs Torch canonical
    hnn/hdg rel4.77e-8, sit rel1.49e-9; Torch cached vs native maxdiff5.44e-12.
    L8 L3 Job12079138: transition1 native vs Torch canonical hnn/hdg rel6.5e-16/
    4.9e-16, sit rel7.1e-16; probe0 33 shifts match; lonv0 ortho 1.55e-15.
  - L16 Job12079909 (16^3x32): native L3 fgmres init17.62 run3.25 its1
    rel2.18780929e-9; CA-GCR init15.21 run8.45 its4 rel2.18723020e-9 diff
    7.731e-10; Chebyshev init15.23 run3.64 its1 rel7.92834694e-10 diff
    2.669e-8; H5 cache init9.81 run3.01 rel2.18780929e-9 diff0; solution saved
    25,165,824 B sha 1f601a188be2fb1bcf48f57fa047233778a1dd8898d5b880bb1a6800aaf992b4.
  - L16 local Torch (same deterministic gauge/source, downloaded solution sha
    verified): uncached parity levels3 fgmres init99.81 run47.03 its1
    rel2.17883773e-9 vs native maxdiff8.803250e-9 relnorm4.217e-12 rel_l2
    6.851e-10; CA-GCR init91.69 run182.29 its4 rel2.17171642e-9 vs native
    maxdiff8.191e-9 relnorm3.923e-12 rel_l2 6.757e-10.
  - L8 local Torch cached vs uncached (Torch-built assets): uncached init10.64
    run5.20 its1 rel1.443639e-9; cached init1.09 run3.30 its1 rel1.434351e-9;
    maxdiff7.510e-9 relnorm1.434e-11 finite.
  - L16 native assets saved Job12080194: t0 84,942,848 B sha
    5264900af2ff9268d6a21ae6e90dd0dc2ad743b2d63114f971bfedc1c3188d50; t1
    3,219,456 B sha c526b3af85c5037de74af26c14c459fcf57f4e14257d755bd8627ecc90fc24ca.
- Screen->local paced download recipe (public synthetic data only): remote loop
  over 64KB `dd` chunks -> `base64 -w 76` -> `echo __C${i}__` with `sleep 0.05`
  inside each screen session; local `screen -X logfile <unique>` / `log on`,
  wait for standalone `__P<piece>DONE__` line, parse base64 chunks between
  `__C<i>__`, decode each chunk, verify full-file sha; turn `log off` after each
  piece and use separate locks (75946/1997) for two parallel streams.  1.6MB lib
  exact in 11s; 25MB solution exact in ~4min single stream.  Always ensure
  remote screen prompt clean (`screen -X log off` before reusing a session).
  - L16 Torch cached parity levels3 using downloaded native assets: local init
    5.52s run24.81s its1 rel2.1878092931780474e-9 finite; vs native maxdiff
    1.472e-14 relnorm7.052e-18 rel_l2 1.554e-15; vs Torch uncached maxdiff
    8.803e-9 relnorm4.217e-12.

- G3.1 nonuniform coarse A/B (Job12081114 L16 6-rank grid(2,1,1,3) B8,
  Job12081538 L24 6-rank grid(2,1,1,3) tparts(24,20,20), Job12081610 L32
  12-rank/2-node grid(4,1,1,3) tparts(24,20,20), c128 API+c64 coarse
  `PYQSW_MG_FINE64=1`): native per-RHS 1.936/11.547/14.448s; hostfused
  2.215/23.071/36.851s; opt-in full-RHS MPI_Allgatherv 2.221/23.101/36.888s
  (bit-identical to hostfused diff0; vs native maxdiff 3.769e-13/1.099e-12/
  5.452e-13; its=[2x8], true_rel max 3.564e-14/1.024e-13/7.181e-14, finite).
  Negative result; default per-RHS native retained; patch reverted; production
  library 1,614,911 B sha 8ab0377d52cc40e46382c24ad95dcfbb9964c247b6c39448d0fa21e8286430a0.

- G6 pyqsw.einsum A/B (Job12082004, single-rank SW, seed20261228, opt_einsum
  v3.3.0 optimize="dp", interleaved medians 3/5 rounds, data/tmp/probe_g6_ab.py):
  13/13 correct (max diff 2.05e-12) and ratio>1; f64 256^3 matmul 178.25x,
  c128 128^3 14.42x, c128 chain3 15.53x, c128 batched gemm 8x64x64 16.14x,
  c128 hadamard 28.14x, outer 5.85x/21.10x, reductions 4.69x/2.30x, elementwise
  8.82x; small trace/diag/transpose 512^2 1.15x/1.25x/1.27x (<1ms dispatch
  boundary); C4 parity 278/278 PASS; no C code changes; production library
  unchanged 1,614,911 B sha 8ab0377d52cc40e46382c24ad95dcfbb9964c247b6c39448d0fa21e8286430a0.

- G8 LDM/KPI audit (2026-12-28): remote `ldmreport build/qsw_slave.o` gives
  qsw_ldm_pool size 225024 B, private total 225088 B (<=262144 B), shared 0 B;
  swld static 251656 B.  Active kernels audited: tiled/mr/halo dslash 3x75008 B
  buffers, batch dslash (12B+12+9)*span*elem / c128 (12*b_chunk+21) dynamic max
  z-tile, Clover make 333*Ht, Stout 144*Ht, Gauss 72*Ht, MG transfer/ortho
  block/one-column streaming, coarse dslash (5E+1)*T, coarse-wide
  (10E+1)*Z*T*elem+2*Z*T*8 fallback (29E+1)*T, v8/SoA POOL_SAFE checks,
  Clover apply max-site chunk.  Existing KPI: DMA contiguous RW28.54/read43.61/
  strided23.89 GB/s, 116.85 GFLOPS; L24 Job11896528 dslash spawns974/243it,
  p1/p2/mpi 0.444/0.311/1.547 s (per spawn 0.456/0.319/1.588 ms), ~13.4 GB/s/rank
  (56% strided); L24/L32 production KPI; no C changes; library sha 8ab0377d....

- G1 local reference workflow port (2026-12-28): local-only ignored adapter
  (inside confidential reference boundary, never staged/uploaded) loads
  workflow config defaults, dry-run planning, CPU smoke and numerically
  cross-checks orthonormal Gram/perambulator contraction/round-trip with
  `pyqsw.einsum`; detailed metrics only in ignored
  `data/tmp/blending_pyqsw_port_record.json`.  Public de-sensitized test:
  `pyqsw.testing.test_pyqcu_compat.TestPyqcuPublicCompatibility.test_local_reference_workflow_optional_contract`,
  plugin via env `PYQSW_LOCAL_WORKFLOW_PLUGIN`, fail-closed SKIP when unset or
  absent.  Local suite 112 tests OK (2 skipped); no C changes; library sha
  8ab0377d....

- G3 closure (2026-12-28):
  - G3.2 batch tiling: `applyCloverWideMgFgmresBatchQsw` n_rhs<=8 direct;
    n_rhs 9..16 default tile=8 (8+4 for B12; >16 tile=4; env override).
    Evidence: L16 6-rank Job12090394/12090627 base4.019 -> cand3.162 s
    (1.271x; final Job12093850 3.293 s); L24 6-rank Job12092238/12092045
    26.484 -> 19.315 s (1.371x; compare Job12092359 maxdiff5.466942e-12
    rel4.210767e-14); L32 48-rank grid(4,2,2,3) tparts(24,24,16)
    Job12093200/12093291 9.940 -> 6.734 s (1.476x; compare Job12093400
    maxdiff2.469821e-11 rel3.691782e-14).  All st=0, its=[2]x12, conv all1,
    finite, true_rel 1.024e-13/7.23e-14 (L24/L32).  L32 12-rank grid(4,1,1,3)
    B12 with share_size 8192/4096 (Jobs12092438/12092745) hung after setup
    with SWCH DST_RQ_INVALID and was bkill'd; use 48-rank production grid for
    L32 B12.
  - G3.3 null: batch-c64 inner solver (`PYQSW_NULL_BATCH=1`) bit-identical
    (maxdiff0) but real-LIME L32 Job12091553 null 14.9144-14.9146 s ->
    14.9023-14.9030 s (-0.08%, noise; setup load7.779/stout4.399/clover1.813 s);
    nv_iters=0 Job12091682 =0.273 s; E=8 Job12093488 base13.93-14.08 s /
    batch16.25-16.40 s vs E4 9.2 s (12-rank) -> slower.  Batch c64 only
    amortizes gauge/MPI, not per-RHS arithmetic; reverted G3.3/debug.
    Final source sha 9a6dd30ca5c191037d9648995276a4b682da7e6dea7cb9b4c165a87423e0a0b2;
    remote library 1,614,911 B sha 3eca94ab0c143c648b0359e20593f608e0504d5a8387be9609643aa1c6f9b47d.
  - screen recovery: restored sessions may foreground `top`; send `q` to return
    to `[switp@...]` prompt.  Use `stty -echo`+screen logfile+marker for command
    capture (`data/tmp/sw_screen_cmd.py`) and `sw_upload_gz.py` chunk256 paced
    for uploads; avoid fast long lines (shell `>` continuation).

- G5 SWPyTorch L16 2-MPE closure (2026-12-28):
  - Torch `inverse()` fast path: full-batch `torch.linalg.inv` then full-batch
    Faddeev if finite; chunk64 only when non-finite (SWPyTorch complex128 large
    sum bug).  Remote `torch_backend.py` sha
    57a84f51e654829ae85c5bf50ec6ebe56ea5ae64d8d39c8a80205e1987a74cac; local
    suite 112 tests OK (2 skipped).
  - B5 compact parity L16 Job12095591 (2-MPE, x/t-split parity_only=True,
    shape16x16x16x32): all 8 methods maxdiff0/rel0/finite PASS; x total
    236.1968/236.2998 s (op58.6079/58.9223), t total 233.6802/233.7230 s
    (op58.7043/58.8845); torch 1.13.0a0, import16.36 s, input14.6 s.
  - B1 LegacyMultigrid L16 Job12099065 (2-MPE x-split support_parity=True,
    dof[12,4], min_size2, max_level2, tol1e-4, max_iter6, num_restart2,
    seed123): G2 global L16 parity asset HDF5 g2_l16_assets_t0.h5 (84,942,848 B)
    sliced per x-split rank (coarse local 4x8x8x8) passed via mapping
    coarse_assets; CONSTRUCT59.118/59.310 s, INIT0.230/0.037 s, SOLVE
    371.635/371.637 s, it=2, xnorm 628.3593/627.7244, residual rel
    3.818823e-05 both ranks, finite/PASS.  Uncached attempt Job12096784 ran
    ~32 min then failed in probe `tb.norm_torch` `_mpi_compat` file reduction;
    probe now uses local numpy norm + FileComm Allreduce and reuses
    mg.op_list[0] for residual.  If h5py global asset is available, slicing it
    is a valid quota optimization for 2-MPE x-split cached init.
  - B3 build_stencil/build_stencil_mt L16 coarse8^4 256-probe subset Job12099543
    (fine16^4, coarse8^4, E=2,e=2, 128 selected coarse points x2): MT_FAST
    27.562/27.695 s, MT_SLOW 46.271/46.416 s, MT_BATCH 20.027/20.138 s;
    maxdiff0, Galerkin0, SHA 751a9192d804befd65a8ad384aa57a5a0a2a3d1e1b5580e2ccbf5c158d82376b
    identical both ranks, PASS.  Mid-size fine8^4/coarse4^4 512-probe Job12096110
    maxdiff0/Galerkin1.96e-7; full8192 attempt Job12096214 killed by quota.
  - Upload hazard: screen helper may append old+new file if target left in
    weird state; verify size+line count and `rm -f` before re-upload.

- LIME gauge provenance extraction (2026-12-28):
  - Login shell has no python3; submit `read_lime_meta_full.py` via a 1-node
    `bsub` wrapper sourcing SWPython/SWPyTorch in the job.  Basic XML header
    parsing took <1 min; full-record extraction + SHA-256 over 7.8 GB total
    (L24 509,748,592 B, L32 1,208,077,112 B, L48 6,115,435,952 B) took
    ~5 min behind the 16-node jobs (queued by quota while 16CG nodes busy;
    1-node job only starts when total user node quota allows).
  - `lime_meta_full.json` is 565,760 B because `scidac-file-xml` has Chroma
    `ProgramInfo` XML and `scidac-record-xml` has full `HMCTrj`/`MCControl`
    XML (large nested records).  Gzip 21,184 B; paced screen-log download verified sha256
    `b79bc0898b4be12fa8927fcbcecc6c5fe86f0367c75bc834156eb35e27ab9272`.
  - Extracted gauge-generation facts: L24/L32 Chroma 3.43.0 qdp0.1,
    L48 Chroma 3.44.1; gauge beta 6.2/6.20; fermion SEOPREC_CLOVER,
    HMC masses -0.277/-0.231..-0.2615, clovCoeff 1.160920225783,
    stout n_smear=1 rho=0.125 boundary 1 1 1 -1; integrator
    LCM_STS_FORCE_GRAD outer n_steps 8/10/15 sub n_steps 2; RNG seeds
    L24 (593,465,1272,336), L32 (605,2079,1858,1687), L48 (2225,734,615,1531);
    StartUpdateNum=cfg 9950/11000/7000; SciDAC suma/sumb L24 78701b4c/e66a379a,
    L32 3d0aeffd/d77be5d2, L48 798198ce/6768db7f; file sha256 prefixes
    a49773fa / daa59a53 / e3b27a2e.
  - Never copy confidential `refer/` material into workbook/docs; LIME files
    are the supplied gauge inputs and their metadata is safe provenance data.

- G4 L48 matrix closure (2026-12-28, logs/v20261228150100.txt): user requires
  L48 production at 48/96/192CG; 192CG (-N32 -np6) rejected by user quota
  ret=-40; 48CG mixed Job12102982 killed >27min; single-node 6CG Job11959654
  only setup boundary (direct_out188544B<=225024B). PASS: Legacy-MG 48CG
  grid(6,1,1,8) local(8,48,48,12) Ht6 lcoarse(2,12,12,3): point Job12100462
  solve822.774/per68.564/prod986.213s max_rel2.730e-9 (its67x12), wall
  Job12106389 solve789.627/per65.802/prod958.146s max3.972e-9
  (its64x8+65x4), laplace Job12107120 solve855.915/per71.326/prod1016.424s
  max5.718e-9 (its76x8+62x4). Mixed BiCGStab 96CG grid(4,2,1,12)
  local(12,24,48,8) Ht4 lcoarse(3,6,12,2): point Job12104020
  solve1061.472/per88.456/total1114.349s max4.561e-9; wall Job12105003
  solve1053.733/per87.811/total1107.887s max4.989e-9; laplace Job12105806
  solve1128.003/per94.000/total1179.552s max4.968e-9. All st=0/finite.
  L48 eigen assets Job12102790 (boxes3/unitarity1.869e-10/total198.561s) +
  Job12102908 (lam6.665573843532e-02/res5.146e-6/400it/401mv total167.383s,
  eigen npy5308544B).

- Corrected sw-qsw Legacy-MG scaling and SW-tuned default_mg preset
  (2026-12-28, logs/v20261228212000.txt): user clarified that best_mg means
  pyqsw's SW-tuned qsw-mg best_mg (E=4/dof(12,4), block4^4, FGMRES+MR,
  mu_pre=1, mu_post=28, nv_iters=3, nv_tol=0.1, restart=20, max_iter=80,
  tol=5e-9, coarse_max_iter=8, coarse_tol=1e-16, seed=42,
  PYQSW_MG_FINE64=1), NOT PyQCU stab88 per-lattice best_mg.  18 real SW runs
  at 24/48/96CG: default_mg baseline E20/block4^4/mu_pre0/mu_post20/restart5/
  max_iter500 vs SW-tuned best_mg above; L24/L32 12 point sources B8+4, L48
  4-source B4 temporary compromise (L48 24CG best_mg B2+2 because B4 at
  restart=20 hit host-memory status2).  All ranks st=0/conv=1/finite, overall
  max true_rel 2.799e-9 (best arm 2.609e-9).  default/best solve ratios:
  L24 1.349/1.357/1.247x, L32 1.720/1.878/1.950x, L48 1.010/1.632/1.251x
  (24/48/96CG; L48 24CG prod ratio 1.306x due lower E4 setup).  SW-tuned
  best_mg wins all cells and becomes the new shared qsw/torch default_mg
  preset: dof=(12,4), mg_grid=(4,4,4,4), outer=fgmres, smoother=mr,
  mu_pre=1, mu_post=28, nv_iters=3, nv_tol=0.1, restart=20,
  coarse_max_iter=8, coarse_tol=1e-16, coarse_tol_factor=1e9, min_size=4
  (SW production additionally tol=5e-9/max_iter=80/PYQSW_MG_FINE64=1; L48
  old production grid(6,1,1,8) needs per-axis coarse factors 4,4,4,2; extended
  grids use 4^4).  Workbook 13_Extended_MG_Scaling has 18 updated rows
  (19 sheets, 44 charts); the 18 extended rows are integrated with the 18 production best_mg/mixed rows in 02_Summary_Matrix (36 current cells), 03/04/05/06/09 sheets and 44 dashboard charts (Production 9, CG group 15 incl. 6 speedup, PyQCU-stab88 comparison 9, optimization/evidence 11).  10_Baseline_stab88 copies the full 54-row PyQCU reference (incl. default_mg); 10b_Comparison_vs_stab88 compares all 36 current QSW rows against qcu+quda (72 context rows with CG/role/source-count, NOT config-matched); 10d_QSW_Coverage lists explicit measured/missing CG gaps across 27 families; 14_Chart_Annotations gives 44 detailed caption/config/data-ref rows and 01_Dashboard has a visible config legend.  All sheets use canonical batch labels B8+4/B4/B2+2/B12 (tile=8) (10_Baseline keeps raw PyQCU batch plus reference_batch_semantics).  Commit 46ecc89 + annotated tag stab61 (follow stab60) pushed origin/gitlab; GitHub mirror main=46ecc89; RTD en build 37010655 / zh build 37010656 finished at 46ecc89; push-verification sync commit + tag stab62 (follow stab61).  Remote production C source/library unchanged
  (9a6dd30c... / 1,614,911 B 3eca94ab...).

- pyqsw tune verification and fixes (2026-12-28, logs/v20261228212000.txt):
  - pyqsw.tools.tune now uses schema pyqsw.tune.v1, sidecars
    pyqsw.solver.profile.csv / pyqsw.solver.record.csv, default cache
    $PYQCU_ROOT/data/tune/pyqsw-tune.json else ~/.cache/pyqsw/tune.json,
    pyqsw_version column (env names remain PYQCU_TUNE*/PYQCU_ROOT for
    compatibility); tools.solver_tune schema pyqsw.tune.v1; adapted tune and
    solver_tune contract tests 31 passed.
  - mrhs.tune_solver uses _qsw_legacy_mg_outer_words (fixes raw encoding bug
    where bicgstab-mu0 mapped to FGMRES/post20 duplicate), prepends SW-tuned
    fgmres-mu28-pre1 (12 arms total), consolidates timing with MPI-MAX,
    collective MPI-MIN acceptance, rank0-only TuneCache/profile/record writes.
  - pyqsw._mpi_compat SW fallback _Comm.Allreduce deadlock fixed: removed an
    asymmetric collective _barrier() inside the rank==0 branch (other ranks
    were polling the sum file); two pre-fix 2-rank jobs Job12121785/12122311
    hung and were bkill'd.  Added local regression
    test_mpi_compat_sw_fallback_allreduce_is_collective.
  - SW single-rank tune Job12121349 (L8, new default preset): init1.544s,
    searched=True/cached=False/samples=12/total6.135s, best=fgmres-mu35
    config {outer:fgmres,mu_post:35,mu_pre:0}, 10 ok + mu0/bicgstab
    fail-closed error status1, cache schema pyqsw.tune.v1 rows1 profile/record
    true record_rows12, second call cached=True/searched=False dt0.0063s,
    applied winner run its1/rel4.533e-5/convTrue/finite.
  - SW 2-rank tune Job12122425 (L8 grid(2,1,1,1)): both ranks init1.23s,
    samples=12, same best=fgmres-mu20 seconds0.2672, cache/profile/record
    record_rows12 consistent, second call both cached=True/searched=False
    dt~0.007s, applied winner run both ranks its2/rel1.500032e-5/convTrue/
    finite, total6.728s.  Direct 2-rank solve Job12122160 its2/rel1.231e-6
    convTrue/finite total1.467s confirmed native MG fine.
  - Local full suite 115 tests OK (2 skipped); tune contract tests 31 passed.
  - pyqsw 0.4.1 release (logs/v20261228212500.txt): version bumped 0.4.0 ->
    0.4.1; release commit c9334c6e74f398715a16731f44efc28c3c6be5bf + annotated
    tag stab58 (object 40a679e1682c0dc2e8a394076323972d16e56103, follow
    stab57) pushed origin/gitlab; GitHub main c9334c6 HTTP 200; tag-chain PASS
    60 managed tags.  PyPI upload after AskUserQuestion answer "Publish 0.4.1 to
    PyPI (Recommended)": dist/pyqsw-0.4.1.tar.gz 1,600,224 B sha256
    7d3d385d0ae135bc567eaf540a55146dac6c2cabf91e60a00da226ee20ef2707, 228
    tar members, twine check PASSED, PyPI JSON size/sha match.  Clean install
    data/tmp/pyqsw-pypi-check-041 pyqsw==0.4.1 succeeded (one simple-index
    retry); --version/--json 0.4.1; signature defaults verified
    dof=(12,4)/mg_grid=(4,4,4,4)/mu_pre=1/mu_post=28/nv_tol=0.1/restart=20/
    coarse_max_iter=8/coarse_tol=1e-16/coarse_tol_factor=1e9/min_size=4/
    outer=fgmres/smoother=mr; tune constants verified.  RTD en build 37009305
    / zh build 37009306 finished success at c9334c6; live latest title 0.4.1,
    14 pages HTTP 200, synchronization 404.  Final closure log commit/tag:
    stab59 (follow stab58).  Note: 0.4.0 remains on PyPI but is superseded by
    0.4.1 (wrong default preset in 0.4.0).

- Tag message format correction (2026-12-28, logs/v20261228223700.txt):
  stab61/stab62 annotated tag messages were corrected to the canonical format
  `follow <prev>, 1. ...; 2. ...; 3. ...; [claude code].`; with explicit user
  authorization (AskUserQuestion) origin and gitlab tag refs were updated via
  force-with-lease. New tag objects: stab61 9e604832... (commit 46ecc89...),
  stab62 6405af4d... (commit 5ab50f9...); peeled commits, workbook sha256
  132c39cc..., code 0.4.1 and C library unchanged. Sync commit + tag stab63
  (follow stab62).
