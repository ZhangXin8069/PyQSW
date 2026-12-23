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
  `swgcc -mdynamic -shared` 构建，导出冻结 C ABI 7 个符号（`applyPlanQcd` 为
  fail-closed 规划桩，规划仍由 Python `_plan_py.py` 完成；`applyContractQcd`/
  `applyCompileQcd`/`applyCompiledQcd`/`applyDestroyQcd` 为数值入口）。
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
