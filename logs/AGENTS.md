# Agent 日志索引

## 2026-12-23-form-refer-submodules - final - 2026-12-23 07:19:26 +0800
- 主任务: PyQSW 形式继承 PyQCU、在 refer/git-rep 加入 PyQCU/PyQCD 参考子库并隔绝 refer 保密本地资料
- 日志文件: logs/v2026122307.txt
- 文件大小: 8900 bytes
- 触发原因: 任务完成
- 关键内容: 新增 PyQCU/PyQCD 参考 submodule，继承 PyQCU 仓库形式与 form 约定，建立 refer 保密隔离与 pyqsw-env-switp 技能骨架；审计与交付闸门全部通过。
- 验证: path, size, required sections, conflict markers
- 批次状态: complete
## 2026-12-23-positioning-update - final - 2026-12-23 07:26:20 +0800
- 主任务: 补充 PyQSW 定位：PyQCU 多 rank、PyQCD（pyqcd.einsum）单 rank、refer/BlendingSystem 移植到 switp，开发指南为 refer/sw-docs
- 日志文件: logs/v2026122307-2.txt
- 文件大小: 5383 bytes
- 触发原因: 任务完成
- 关键内容: 将精确移植定位（PyQCU 多 rank、PyQCD pyqcd.einsum 单 rank、refer/BlendingSystem、switp、refer/sw-docs）同步到根规则、README、refer 说明、form 技能、pyqsw-env-switp 与任务文档；审计全部通过。
- 验证: path, size, required sections, conflict markers
- 批次状态: complete
## 2026-12-23-placeholder-framework - final - 2026-12-23 07:36:53 +0800
- 主任务: 按 PyQCU 形式搭建 PyQSW 占位框架，准备发布占位 PyPI 包 pyqsw 与占位 Read the Docs 双语站点
- 日志文件: logs/v2026122307-3.txt
- 文件大小: 9617 bytes
- 触发原因: 任务完成
- 关键内容: 新增占位包 pyqsw 与打包配置、双语 RTD 站点与本地 form 审计包装器；sdist/twine、单测、Sphinx -W 与全部审计通过；未对外发布。
- 验证: path, size, required sections, conflict markers
- 批次状态: complete
## 2026-12-23-publish-0.0.1 - final - 2026-12-23 07:45:20 +0800
- 主任务: 提交并推送 PyQSW 占位发布、创建 stab0 标签，发布 pyqsw 0.0.1 到 PyPI 与双语 Read the Docs 站点
- 日志文件: logs/v2026122307-4.txt
- 文件大小: 8238 bytes
- 触发原因: 任务完成
- 关键内容: 提交 afd89e2 并推 Gitee/GitHub、创建 stab0；PyPI 发布 pyqsw-0.0.1.tar.gz 并复验安装；RTD 英文与中文构建成功且 16 页全 200。
- 验证: path, size, required sections, conflict markers
- 批次状态: complete
## 2026-12-23-switp-login-attempt - general - 2026-12-23 07:57:47 +0800
- 主任务: 尝试 switp JumpServer SSH 登录并记录脱敏环境经验
- 日志文件: logs/v20261223075747.txt
- 文件大小: 1461 bytes
- 触发原因: 一般记录
- 关键内容: JumpServer 网关可达但密码认证被拒（Permission denied (password,publickey)），未进入主机；已按脱敏占位写入 skills/pyqsw-env-switp。
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress
## 2026-12-23-switp-env-probe - general - 2026-12-23 08:24:00 +0800
- 主任务: 通过 screen 75946.sw 完成 switp 登录节点只读环境探测，记录计算节点接入参考与密钥登录可行性，并用 conda 安装 flock
- 日志文件: logs/v20261223082400.txt
- 文件大小: 4203 bytes
- 触发原因: 一般记录
- 关键内容: 登录节点实测：CentOS 7.7 KVM 4 vCPU x86_64、gcc 4.8.5、mpicc/mpicxx 于 /usr/sw/mpi/mpi_current/bin、python 2.7.5、无 python3/mpirun/module；qload/bqueues 无可见队列；文档记载 bsub -I；flock 经 conda-forge util-linux 安装。
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress
## 2026-12-23-distill-sw-docs - general - 2026-12-23 08:53:36 +0800
- 主任务: 在本地将 refer/sw-docs 提炼为继承其保密属性的本地技能 skills/sw-docs
- 日志文件: logs/v20261223085336.txt
- 文件大小: 3605 bytes
- 触发原因: 一般记录
- 关键内容: 本地生成 skills/sw-docs（SKILL.md+AGENTS.md+11 份 references，聚焦架构/实例/接口，剔除 GUI）；已用 .gitignore 第 9 节隔绝且不进入公开索引，未入库未推送任何技能内容。
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress

## 2026-12-23-sw-docs-examples-monitor - general - 2026-12-23 09:01:37 +0800
- 主任务: 补齐 skills/sw-docs 上手文档与可复制的注释化开发实例，并派发 200s 本 agent 自轮询监控
- 日志文件: logs/v20261223090137.txt
- 文件大小: 3708 bytes
- 触发原因: 一般记录
- 关键内容: 新增 quickstart 与 assets/examples（01 混合矩阵乘+构建/提交脚本、02 SIMD、03 OpenACC、04 并行C），任务书落盘 logs/v20261223.txt，调度 ScheduleWakeup 200s 自轮询。
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress
## 2026-12-23-switp-swgcc-toolchain - general - 2026-12-23 09:11:31 +0800
- 主任务: 按任务书继续推进：确认 switp SW 编译器工具链可用性与版本并写入环境技能
- 日志文件: logs/v20261223091131.txt
- 文件大小: 2686 bytes
- 触发原因: 一般记录
- 关键内容: screen 75946.sw 只读确认 swgcc/swg++/swgfortran/sw9gcc、swacc/swaCC/swafort、ccc 可用；swgcc 7.1.0 sw_64sw6a-sunway-linux-gnu，swacc 2.7.0；环境与队列仍未实测提交。
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress
## 2026-12-23-switp-real-compile-tests - general - 2026-12-23 15:22:49 +0800
- 主任务: 在 switp 实机工具链与队列上验证 sw-docs 开发实例并记录环境经验
- 日志文件: logs/v20261223152249.txt
- 文件大小: 4321 bytes
- 触发原因: 一般记录
- 关键内容: switp q_sw_expr 已 Open:Active；实机验证 02 SIMD、04 并行C、03 OpenACC 均 PASS；记录 bsub 在线目录、swacc include、OpenACC -b、ccc cross_size 等约束；01/05 未实机。
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress
## 2026-12-24-update-reference-submodules - general - 2026-12-24 02:01:50 +0800
- 主任务: 更新 refer/git-rep 参考子库至上游最新提交
- 日志文件: logs/v20261224020150.txt
- 文件大小: 2051 bytes
- 触发原因: 一般记录
- 关键内容: PyQCU 子库 fast-forward 1eb30a2f → 404fc2d9（2026-12-24，main），PyQCD 已是最新 69aa7d9e 无变化；同步 README 固定提交，子库工作树保持上游状态。
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress
## 2026-12-24-switp-ssh-retry - general - 2026-12-24 02:09:17 +0800
- 主任务: 按用户提供的新凭据重新尝试 switp JumpServer 直接 SSH 登录
- 日志文件: logs/v20261224020917.txt
- 文件大小: 2758 bytes
- 触发原因: 一般记录
- 关键内容: JumpServer 网关可达；两个保密口令按两种顺序填入两次 password 提示均被拒（Permission denied），未进入主机；继续使用 screen 75946.sw；结果已脱敏写入 skills/pyqsw-env-switp。
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress
## 2026-12-24-switp-ssh-retry-2 - general - 2026-12-24 02:14:33 +0800
- 主任务: 按用户新提供的凭据和指定口令顺序再次尝试 switp JumpServer 直接 SSH 登录
- 日志文件: logs/v20261224021433.txt
- 文件大小: 2750 bytes
- 触发原因: 一般记录
- 关键内容: 按先主口令、后第二口令的顺序提交，两次提示后均被拒（Permission denied (password,publickey)）并 EOF，未进入主机；已脱敏写入 skills/pyqsw-env-switp。
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress
## 2026-12-24-switp-screen-keepalive - general - 2026-12-24 02:28:00 +0800
- 主任务: 将 pyqsw-env-switp 默认接入方式改为 ~screen 接管 [1997.sw,75946.sw]，并始终保活 screen 防 600s 断联
- 日志文件: logs/v20261224022800.txt
- 文件大小: 3025 bytes
- 触发原因: 一般任务
- 关键内容: 两个 screen 会话均已 Attached；清除远端 top 恢复提示符后启动两路 20s 后台保活并验证注入 ls；技能与日志已同步。
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress
## 2026-12-24-switp-compute-node-arch - general - 2026-12-24 02:41:22 +0800
- 主任务: 在 switp 计算节点实测 lscpu 与架构信息
- 日志文件: logs/v20261224024122.txt
- 文件大小: 3475 bytes
- 触发原因: 用户询问计算节点 lscpu 结果
- 关键内容: 计算节点无 lscpu 命令（Job 11780941 EXIT，sh: lscpu: not found）；只读探针 Job 11781009 输出 uname -m=sw_64，/proc/cpuinfo 显示 cpu arch=sw_64、cpu revision=sw39000、cpus active=6。
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress
## 2026-12-24-switp-env-and-taskbook - general - 2026-12-24 03:02:16 +0800
- 主任务: 建立 2026-12-24 任务书、配置 SWPython/SWPyTorch/SW 编译器并启动 100s 自轮询监控
- 日志文件: logs/v20261224030216.txt
- 文件大小: 2864 bytes
- 触发原因: 用户指令
- 关键内容: 任务书 logs/v20261224.txt 已建立并派发 100s 监控；SW 编译器激活可用，基础 SWPython 计算节点验证通过，SWPyTorch 1.13 Python 3.10 可启动并完成 numpy 运算，跨段变量组合会触发 athread_init 失败、torch 小张量算子待排查。
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress
## 2026-12-24-pyqsw-einsum-sw-backend - general - 2026-12-24 03:44:07 +0800
- 主任务: 移植单 rank pyqcd.einsum 到 pyqsw.einsum，并实现 cpp/einsum SW 从核原生后端及性能验证
- 日志文件: logs/v20261224034407.txt
- 文件大小: 4183 bytes
- 触发原因: 用户指令与 100s 任务书监控
- 关键内容: 完成 pyqsw/einsum 核心移植与 cpp/einsum SW 主从混合共享库；计算节点 Job 11783777 8 项正确性全部通过；Job 11783943 性能 f64 256³ 45.6×、512³ 1140.6×，c128 128³ 4.0×、256³ 208.8×，c128 bmm 3.67×；预热默认入口 Job 11784207 约 46×/262×。
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress
## 2026-12-24-pyqsw-einsum-layouts-docs - general - 2026-12-24 03:59:08 +0800
- 主任务: 扩展 pyqsw.einsum SW 从核 GEMM 转置布局/多步链，补测试与文档并验证默认路由
- 日志文件: logs/v20261224035908.txt
- 文件大小: 4014 bytes
- 触发原因: 任务书 100s 监控与用户性能要求
- 关键内容: 实现 a/b/c 转置布局与多步链从核 GEMM 快速路径；Job 11784628 转置/多步链数值正确且 2.65×–15.6× 加速；complex64/float32 容差 Job 11784736 通过；默认路由 Job 11784819 报告 last_kernel=sw_native 且 45×/258×；新增单测与 AGENTS/README/docs 更新。
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress
## 2026-12-24-pyqsw-einsum-fastpaths - general - 2026-12-24 04:33:10 +0800
- 主任务: 优化 pyqsw.einsum SW 路径：关闭默认 profile/特化开销、编译程序快速缓存、elementwise/outer/dot/unary 从核内核及最终性能验证
- 日志文件: logs/v20261224043310.txt
- 文件大小: 4386 bytes
- 触发原因: 任务书 100s 监控与用户性能要求
- 关键内容: Python 侧默认入口开销 4.3ms→0.55ms；新增 elementwise/outer/split-K dot/unary 归约从核 LDM/DMA 内核；计算节点最终实测 f64 GEMM 256³ 188×、outer 6.2×、sum 12.8×、hadamard 8.9×、mv 5.3×、dot 1.4×；无环境变量默认入口全部正确且 sw_native。
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress
## 2026-12-24-pyqsw-qsw-wilson-solvers - general - 2026-12-24 05:35:21 +0800
- 主任务: 开展 pyqsw.qsw（pyqcu.qcu 的 SW 移植）：实现 cpp/qsw 从核 Wilson dslash 与奇偶 Schur BiCGStab/CG 求解器并验证相对 torch-qsw 性能
- 日志文件: logs/v20261224053521.txt
- 文件大小: 8120 bytes
- 触发原因: 用户指令与任务书 100s 监控：完成 pyqsw.einsum 后开展 pyqsw.qsw
- 关键内容: 修复 host 相位被 memset 清零 bug；实现 c64/c128 Wilson dslash、奇偶 Schur BiCGStab/CG、Schur 伴随入口与迭代 getter；计算节点验证 dslash rel c64≈9e-8/c128≈1.7e-16，4⁴ c128 BiCG 22 it 41.7ms（rel≈3.8e-10）对比同环境 torch 基线 2668ms（约 64×），8³×16 c128 dslash 8.84ms 对比 torch 1052ms（约 119×）；确认 SWPyTorch 主机算子需 SWDNN=OFF+全量 SWTensor blacklist。
- 验证: 本地 test_qsw 5 tests OK（stub 库 5/5）；远端 Job 11788198/11789573/11789756/11789937/11790038/11790197 均 DONE；form/data/diff/凭据/Sphinx 检查待本批次最终复跑。
- 批次状态: in-progress
## 2026-12-24-pyqsw-qsw-multirank - general - 2026-12-24 06:49:12 +0800
- 主任务: 为 pyqsw.qsw 实现并验证 MPI 多 rank 支持（四维进程网格、rank-local compact 场与 halo/全局归约）
- 日志文件: logs/v20261224064912.txt
- 文件大小: 8881 bytes
- 触发原因: 用户询问“pyqsw.qsw的多rank支持呢?”并要求参考 skills/sw-docs
- 关键内容: 实现 cpp/qsw 四维 halo（低面原始源旋子+高面后向 hop 贡献）、边界相位全局 wrap 语义、MPI 全局点积与 qsw mpi helpers；确认 SW 多 rank Python 必须由 bsub 直接作为 MPE 任务启动，且共享库须用 dlopen 绑定 libmpi（直接链接会破坏 slave section）；2/4 rank 计算节点实测 dslash c128 rel≈1.7e-16、c64≈9.2e-8，BiCGStab/CG 真残差 rel≈2.5e-11–1.8e-10 全部通过。
- 验证: 本地全量 13 tests OK（无 SW 库 skip 1；stub test_qsw 5/5）；远端 Job 11794077/11794086/11794187 DONE；form 审计 errors=0、数据边界/diff/Sphinx -W 均通过。
- 批次状态: in-progress
## 2026-12-24-publish-0.1.0 - final - 2026-12-24 07:00:50 +0800
- 主任务: 提交并推送 PyQSW 0.1.0 预览版，创建 stab1 标签并发布到 PyPI 与双语 Read the Docs
- 日志文件: logs/v20261224070050.txt
- 文件大小: 6386 bytes
- 触发原因: 用户指令“先push~tag并发布”
- 关键内容: 提交 fc44498（113 files），创建 stab1（follow dev0）并推 GitLab/Gitee，GitHub 镜像同步；PyPI 发布 pyqsw-0.1.0.tar.gz（866633 bytes，sha256 650fcf69…）并干净安装复验；RTD 英文/中文构建 36903649/36903650 success，16 页 HTTP 200。
- 验证: 提交前本地 13 tests OK（skip 1）、form 审计 PASS、数据边界/大文件/diff/Sphinx -W 通过；推送后四端 hash 一致、PyPI JSON/安装通过、RTD 16 页 200。
- 批次状态: complete
## 2026-12-24-pyqsw-qsw-clover-stout-gauss - general - 2026-12-24 07:47:42 +0800
- 主任务: 继续推进 pyqsw.qsw 的 cuda-qcu/torch-qcu 迁移：补充 3D Laplacian、Stout、Gauss、Clover 与 torch 参考并完成 SW 计算节点实测
- 日志文件: logs/v20261224074742.txt
- 文件大小: 11242 bytes
- 触发原因: 0.1.0 发布后按任务书继续推进 cuda-qcu/torch-qcu 迁移
- 关键内容: Laplacian 单/多 rank（Job 11795765/11795574，c128 rel≈1.1e-16）；Stout 单 rank（从核 libm 链接 -lm -lm_slave；Job 11796968 4⁴ c128 ~1.68ms/step）；Clover 单 rank 全链路（A=I+T、求逆、Dslash、Dirac、BiCGStab 7 it 真残差 6.7e-9 ~18.55ms）；Gauss 单/多 rank（Job 11797197/11797374，2 rank 与全局单 rank maxdiff=0）；torch backend 补齐 Wilson/Clover 求解器、Clover 构造与 Stout 参考；本地 19 tests OK，form/数据边界/Sphinx -W/diff 检查通过；改动未自动提交/推送。
- 验证: path, size, required sections, conflict markers；本地 19 tests OK（stub），form audit PASS，data tracking exit 0，Sphinx en/zh -W exit 0，diff check PASS；远端 Job 11795574/11795765/11796968/11797197/11797374 DONE。
- 批次状态: in-progress
## 2026-12-24-pyqsw-qsw-ldm-swmpi-resources - general - 2026-12-24 08:43:04 +0800
- 主任务: 推进 sw-qsw 高带宽高资源利用率：LDM/DMA 从核内核、cuda-qcu 经验、SW-MPI local/global rank 核组间与跨节点通信、multi-RHS/MG 基础入口
- 日志文件: logs/v20261224084304.txt
- 文件大小: 13481 bytes
- 触发原因: 用户要求 sw-qsw 算子高性能高带宽并充分利用 LDM/cuda-qcu 经验、充分利用 SW 计算节点资源、使用 SW-MPI 实现核组间通信与跨节点通信并划分 local/global rank，同时更新任务书/文档/日志/技能与永久监控
- 关键内容: 96KiB/从核 LDM 池+CRTS DMA 实现 Wilson dslash 单/多 rank、向量、点积、Clover apply（SU3 6-complex gauge 还原、Clover 6x6 block-diag 快路径）；8³×16 c128 dslash 8.84ms→1.651ms（约5.35×）；新增 multi-RHS Clover 求解与 MG restrict/prolong/coarse dslash；建立 SW-MPI node-local communicator 与 local/global rank API 及 halo 路由；4/6 rank 单节点与 2 rank 跨节点实测全部通过（6 rank 全核组 global=local=0..5/6）；本地 test_qsw 12 tests OK；更新文档/AGENTS/skills/任务书与 L24 生产配置记录；Monitor 续期 b6526nz1l。
- 验证: path, size, required sections, conflict markers；本地 19 tests OK（qsw 12）、form audit PASS、data tracking exit 0、Sphinx -W exit 0、diff PASS；远端 Job 11798478/11798901/11799274/11799764/11800251/11800451/11800593/11800657/11800720 均 DONE。
- 批次状态: in-progress
## 2026-12-24-pyqsw-qsw-stout-ldm - general - 2026-12-24 09:27:48 +0800
- 主任务: 为 sw-qsw 单 rank Stout 涂抹实现 LDM/DMA 高带宽从核内核并完成 SW 计算节点正确性与同节点直接核性能对照
- 日志文件: logs/v20261224092748.txt
- 文件大小: 7253 bytes
- 触发原因: 任务书 100s 监控与用户高性能高带宽 LDM/cuda-qcu 经验要求
- 关键内容: 新增 qsw_stout_ldm.h 模板化 c128/c64 LDM 内核（中心 gauge 72 行一次 strided DMA、staple/邻块矩阵驻留 LDM、投影/指数 LDM 内完成）；SW Job 11803140/11803177 同节点实测 8³×16 c128 75.865ms→32.901ms（2.31×）、16³×32 c128 1365.265ms→525.338ms（2.60×）、c64 65.500ms→27.601ms（2.37×），与 NumPy 参考 rel c128≈1.2e-14/c64≈8.7e-8，in-place/nstep2/幺正通过；更新文档/技能/任务书，Monitor 续期 b7e12en34，1997.sw 恢复保活。
- 验证: 本地 20 tests OK（skip 1）、stub native 回归通过；远端 Job 11803140/11803177 DONE；form/数据边界/大文件/diff/Sphinx -W 检查见收尾步骤。
- 批次状态: in-progress
## 2026-12-24-pyqsw-qsw-clover-make-ldm - general - 2026-12-24 09:40:19 +0800
- 主任务: 为 sw-qsw 单 rank Clover 构造实现 LDM/DMA 高带宽从核内核并完成 SW 计算节点正确性与同节点直接核性能对照
- 日志文件: logs/v20261224094019.txt
- 文件大小: 6422 bytes
- 触发原因: 任务书 100s 监控与 sw-qsw 高带宽 LDM 化推进
- 关键内容: 新增 qsw_clover_make_ldm.h 模板化 c128/c64 LDM 内核（中心 gauge 72 行一次 DMA、plaquette 邻块去重预载 W≤12 矩阵、F 累加/F-F†/sigma⊗F/144 行 A 驻留 LDM、一次 DMA 写回，总 333 行，cap c128 Ht≤18/c64 Ht≤36）；SW Job 11803697/11803814 同节点实测 16³×32 c128 785.804/786.779ms→223.382/222.902ms（3.52×）、8³×16 c128 p1 45.078→15.743ms（2.86×）、c64 p1 40.960→13.357ms（3.07×），inv c128≈6.7e-16/c64≈3e-7；本地 torch 对照 rel c128≈2e-17/c64≈2e-8；更新文档/技能/任务书，监控 b7e12en34。
- 验证: 本地 20 tests OK（skip 1，待最终回归）、stub native 通过；远端 Job 11803697/11803814 DONE；form/数据边界/大文件/diff/Sphinx -W 检查见收尾步骤。
- 批次状态: in-progress
## 2026-12-24-pyqsw-qsw-gauss-ldm - general - 2026-12-24 09:52:20 +0800
- 主任务: 为 sw-qsw Gauss SU(3) 规范场生成实现 LDM/DMA 输出内核并完成 SW 计算节点直接核对照与 2 rank 一致性验证
- 日志文件: logs/v20261224095220.txt
- 文件大小: 5410 bytes
- 触发原因: 任务书 100s 监控与 sw-qsw 高带宽 LDM 化推进
- 关键内容: 新增 qsw_gauss_ldm.h（模板化 c128/c64；空间块 LDM 内生成 72 行 link 后一次 strided DMA 写回，cap c128 Ht≤85/c64 Ht≤170，支持多 rank）；Job 11804225/11804332/11804380 实测 8³×16 c128 27.703→16.261ms（1.70×）、c64 27.321→16.030ms（1.70×）、16³×32 c128 440.578→248.329ms（1.77×）；输出与直接核打印位一致，2 rank x2/t2 拼装 maxdiff=0；更新文档/技能/任务书，75946 清除缓冲恢复保活，Monitor b7e12en34。
- 验证: 本地 20 tests OK（skip 1，最终回归待跑）、stub Gauss 确定性/幺正通过；远端 Job 11804225/11804332/11804380 DONE；form/数据边界/大文件/diff/Sphinx -W 检查见收尾步骤。
- 批次状态: in-progress
## 2026-12-24-pyqsw-qsw-mg-coarse-ldm - general - 2026-12-24 10:06:12 +0800
- 主任务: 为 sw-qsw MG coarse dslash 实现 LDM/DMA 高带宽从核内核并完成 SW 计算节点正确性与同节点直接核性能对照
- 日志文件: logs/v20261224100612.txt
- 文件大小: 5629 bytes
- 触发原因: 任务书 100s 监控与 sw-qsw 高带宽 LDM 化推进
- 关键内容: 新增 qsw_mg_coarse_dslash_ldm.h（模板化 c128/c64；空间块中心 spinor、sitting/hopping 与邻块 spinor E 行×T DMA 入 LDM，时间 ±1 在 LDM 折叠，cap (5E+1)*T*elem<=96KiB）；SW Job 11804993/11805079 同节点实测 E=8 8³×8 c128 35.097→7.714ms（4.55×）、c64 33.225→6.146ms（5.41×）、E=24 4³×16 c128 66.383→8.195ms（8.10×）、E=16 8³×8 c128 126.484→19.869ms（6.37×）；NumPy 参考 rel c128≈2.5e-16/c64≈9.8e-8，norm/first/last 与直接核一致；更新文档/技能/任务书，Monitor 续期 bncsq889x，75946 清理恢复保活。
- 验证: 本地 20 tests OK（skip 1，最终回归待跑）、stub MG coarse 多尺寸/c128/c64 通过；远端 Job 11804993/11805079 DONE；form/数据边界/大文件/diff/Sphinx -W 检查见收尾步骤。
- 批次状态: in-progress
## 2026-12-24-pyqsw-qsw-mg-transfer-ldm - general - 2026-12-24 10:16:31 +0800
- 主任务: 为 sw-qsw MG restrict/prolong transfer 实现 LDM/DMA 高带宽从核内核并完成 SW 计算节点正确性与同节点直接核性能对照
- 日志文件: logs/v20261224101631.txt
- 文件大小: 6810 bytes
- 触发原因: 任务书 100s 监控与 sw-qsw 高带宽 LDM 化收尾（MG restrict/prolong）
- 关键内容: 新增 qsw_mg_transfer_ldm.h（模板化 c128/c64；restrict 按 coarse 空间块 gather fine 12 分量×Tf、逐 eo 流式 null 12×Tf、double qsw_acc 累加后连续写回；prolong 按 fine 空间块加载 coarse E×Tc 与逐 e_idx null E×Tf 后写回；cap 检查超限回退）；SW Job 11805608/11805740 同节点实测 c128 8³×8→4³×4 E=4 restrict 3.120→0.917ms（3.40×）/prolong 6.976→1.237ms（5.64×），E=24 8³×16→4³×8 restrict 33.531→2.488ms（13.48×）/prolong 39.584→3.422ms（11.57×）；rel c128≈5.8e-16/8.9e-17、c64≈1.6e-7/5.7e-8，checksum 与直接核一致；现有单 rank 算子全部 LDM/DMA 化；更新文档/技能/任务书，75946 清理恢复保活，Monitor bncsq889x。
- 验证: 本地 20 tests OK（skip 1，待最终回归）、stub MG transfer 多配置/c128/c64 通过；远端 Job 11805608/11805740 DONE；form/数据边界/大文件/diff/Sphinx -W 检查见收尾步骤。
- 批次状态: in-progress
## 2026-12-24-pyqsw-qsw-multirank-stout-clover - general - 2026-12-24 10:39:49 +0800
- 主任务: 为 sw-qsw 实现多 rank Stout 与 Clover 全链路 host extended ghost halo，并在 SW 计算节点完成 2 rank 正确性与 L24 真实 gauge 6 rank 生产验证
- 日志文件: logs/v20261224103949.txt
- 文件大小: 8458 bytes
- 触发原因: 任务书 100s 监控与多 rank Stout/Clover fail-closed 缺口补齐
- 关键内容: 新增 qsw_host.c build_halo_gauge/extract_halo_gauge/extract_halo_clover（(X+2,Y+2,Z+2,T+2) 一格 ghost，x/y/z/t 四遍 MPI halo sweep，local/global comm 路由），复用单 rank LDM Stout/Clover make 内核，放开 Clover inverse/apply/Dirac/solver/multiRhs mpi；2 rank x/t 验证 Stout maxdiff=0、Clover make maxdiff=0、Dirac rel≤9.1e-9、solver true_rel 5.5e-9(c128)/1.6e-7(c64)（Job 11806269/11806416/11806537/11806828）；L24 6 rank grid (3,1,1,2) Stout 4.50s冷/3.67s热每步（unit≈3–5e-14）、Clover make+inv p0 6.24s/p1 5.53s（inv≈4–8e-16）（Job 11806662/11806741）；同步文档/README/AGENTS/skills/任务书，Monitor 续期 br1cwomwj。
- 验证: 本地 20 tests OK（stub native 路径待最终回归）、远端 SW 编译通过；Job 11806269/11806416/11806537/11806828/11806662/11806741 DONE；form/数据边界/大文件/diff/Sphinx -W 待收尾复跑。
- 批次状态: in-progress
## 2026-12-24-pyqsw-qsw-halo-opt - general - 2026-12-24 10:50:13 +0800
- 主任务: 优化多 rank Stout/Clover extended ghost halo（interior-only LDM 遍历 + 内联/连续 t2 host 转换），复验 2 rank 正确性与 L24 6 rank 性能
- 日志文件: logs/v20261224105013.txt
- 文件大小: 5252 bytes
- 触发原因: 任务书 100s 监控与 L24 多 rank Stout/Clover 性能优化
- 关键内容: 新增 QswStoutArgs/QswCloverMakeArgs box_lo/box_ext，LDM 内核仅遍历 interior 空间块；host halo_copy_cplx 替代逐元素 memcpy，extract_halo_gauge/clover 连续 t2 内循环（t2e=t2+bit）；2 rank Clover 复验 maxdiff=0、Dirac rel≤9.1e-9、solver true_rel 5.5e-9/1.6e-7；L24 6 rank Stout 4.50/3.67s→2.98/2.14s（1.71×）、Clover make+inv p0 6.24→3.62s/p1 5.53→2.92s（1.7–1.9×），inv/unit 不变；Job 11807344/11807549/11807464；更新文档/技能/任务书，75946 清理恢复保活，Monitor br1cwomwj。
- 验证: 本地 20 tests OK（stub native，待最终复跑）；远端构建与 Job 11807344/11807549/11807464 DONE；form/数据边界/大文件/diff/Sphinx -W 检查见收尾步骤。
- 批次状态: in-progress
## 2026-12-24-pyqsw-qsw-multinode-stout-clover - general - 2026-12-24 10:56:15 +0800
- 主任务: 使用 2 节点 `-N 2 -np 1` 验证多 rank Stout/Clover extended halo 跨节点 SW-MPI 通信（local/global rank 路由）
- 日志文件: logs/v20261224105615.txt
- 文件大小: 3455 bytes
- 触发原因: 任务书 100s 监控与跨节点 Stout/Clover 实测
- 关键内容: Job 11807755（Stout）与 11807835（Clover）两节点 local=0/1、global=0/1；Stout 全组合 maxdiff=0；Clover make maxdiff=0、inv 6.7e-16/2.4e-7、Dirac rel 3.3e-17/9.1e-9、solver true_rel 5.5e-9/1.6e-7 与单节点一致；更新文档/技能/任务书，75946 清理恢复保活，Monitor br1cwomwj。
- 验证: 远端 Job 11807755/11807835 DONE；本地 20 tests OK 与 form/数据边界/diff/Sphinx -W 见收尾检查。
- 批次状态: in-progress
## 2026-12-24-pyqsw-qsw-torch-baseline - general - 2026-12-24 11:26:56 +0800
- 主任务: 定位并修复 SWPyTorch torch-qsw 新算子基线阻塞（环境变量时机/PYTHONPATH/无 LAPACK/PE 冲突），完成 Stout/Clover 同环境 torch 基线与 native 对照
- 日志文件: logs/v20261224112656.txt
- 文件大小: 7681 bytes
- 触发原因: 任务书 100s 监控与 torch-qsw 新算子 SW 同环境基线补齐
- 关键内容: env SWDNN/SWT_BLACKLIST 需在 shell wrapper export 后再启动 Python；PYTHONPATH 保留 swpytorch site-packages；SWPyTorch 无 LAPACK，torch_backend.inverse 增加 Faddeev-LeVerrier 回落（SW maxerr 3.37e-11，新增单测，全量 21 tests OK）；native 与 torch 从核进程不能混跑（busy PEs）；4⁴ c128 torch Stout 181ms vs native 1.035ms（~175×，rel1.6e-16）、c64 163ms vs 0.859ms（~190×）、make_clover 201ms vs native make+inv 2.3ms（~87×）；8³×16 torch Stout 4.75s finite=False 记为 SWPyTorch 大 batch complex128 限制；Job 11808401/11808654/11809020/11809120/11809354/11809539；更新文档/技能/任务书，75946 恢复保活，Monitor bvmo7psx4。
- 验证: 本地 21 tests OK（skip1 默认无 SW 库）；远端作业结果如上；form/数据边界/大文件/diff/Sphinx -W 待收尾复跑。
- 批次状态: in-progress
## 2026-12-24-pyqsw-qsw-multinode-np3 - general - 2026-12-24 11:32:06 +0800
- 主任务: 使用 2 节点 × 3 rank（`-N 2 -np 3 -cgsp 64`）验证多 rank Stout/Clover 同节点 local comm 与跨节点 global comm 混合路由
- 日志文件: logs/v20261224113206.txt
- 文件大小: 2880 bytes
- 触发原因: 任务书 100s 监控与跨节点混合通信实测
- 关键内容: Job 11809929 grid (3,1,1,2) local (4,4,4,4) global dense (12,4,4,8)；6 rank 分两节点 local=0..2/3、global=0..5/6；Stout 与 Clover make p0/p1 c128/c64 全部 maxdiff=0；更新文档/技能/任务书，Monitor bgtn7bypz。
- 验证: 远端 Job 11809929 DONE；本地 21 tests OK 与 form/数据边界/diff/Sphinx -W 见收尾检查。
- 批次状态: in-progress
## 2026-12-24-pyqsw-qsw-mg-ortho - general - 2026-12-24 11:47:19 +0800
- 主任务: 移植 PyQCU applyMultigridLocalOrthogonalizeQcu 到 pyqsw.qsw（SW 从核 LDM 块局部 CGS2），补 Python 绑定/测试与 SW 计算节点验证
- 日志文件: logs/v20261224114719.txt
- 文件大小: 5271 bytes
- 触发原因: 任务书 100s 监控与完整 multigrid ABI 补全推进
- 关键内容: 新增 QswMgOrthoArgs、qsw_mg_ortho_ldm.h（c128/c64，64 从核 LDM Q[E*K]+W[K]，两遍 MGS，cap (E+1)*K*elem<=96KiB）、host ABI applyMultigridLocalOrthogonalizeQsw 与 Python 别名 Qcu；本地 NumPy 参考测试，全量 22 tests OK（qsw 14）；SW Job 11810672 Gram 误差 c128=1.554e-15/c64=1.148e-8；更新文档/技能/任务书，Monitor bgtn7bypz。
- 验证: 本地 22 tests OK（stub native，无 SW skip1）；远端 make.sh 构建成功、Job 11810672 DONE；form/数据边界/diff/Sphinx -W 见收尾检查。
- 批次状态: in-progress
## 2026-12-24-pyqsw-qsw-mg-wide-dslash - general - 2026-12-24 11:58:04 +0800
- 主任务: 移植 PyQCU applyMultigridCoarseDslashWideQcu 33-point coarse MG 算子到 pyqsw.qsw SW 从核 LDM/DMA，补 Python 绑定/测试并完成 SW 节点验证
- 日志文件: logs/v20261224115804.txt
- 文件大小: 4609 bytes
- 触发原因: 任务书 100s 监控与完整 multigrid ABI 补齐
- 关键内容: 新增 QswMgCoarseWideArgs、qsw_mg_coarse_wide_ldm.h（c128/c64，center/neigh/mat/outrow LDM，8 nn +24 diag shift，cap (3E+1)*T*elem<=96KiB）、host ABI applyMultigridCoarseDslashWideQsw 与 Python Qcu 别名；本地 NumPy 参考测试，全量 23 tests OK（qsw 15）；SW Job 11811291 rel c128=4.822e-16、c64=1.064e-7；更新文档/技能/任务书，Monitor bgtn7bypz。
- 验证: 本地 23 tests OK（stub native，无 SW skip1）；远端 make.sh 构建成功、Job 11811291 DONE；form/数据边界/diff/Sphinx -W 见收尾检查。
- 批次状态: in-progress
## 2026-12-24-pyqsw-qsw-mg-acoarse-solve - general - 2026-12-24 12:08:11 +0800
- 主任务: 移植 applyMultigridACoarseSolveQcu（coarse A BiCGStab）到 pyqsw.qsw，复用 SW LDM wide Dslash，补绑定/测试与 SW 节点验证
- 日志文件: logs/v20261224120811.txt
- 文件大小: 3970 bytes
- 触发原因: 任务书 100s 监控与完整 multigrid ABI 链补齐
- 关键内容: QswMgCoarseWideArgs diag_zero / wide 允许空 hop_diag；host wide_vecc 向量算术与 BiCGStab、返回迭代数；Python Qsw/Qcu 包装；本地 test_native_mg_a_coarse_solve，全量 24 tests OK（qsw 16）；SW Job 11811913 c128 diag/nodiag 20 it rel=5.543e-9/1.680e-9、c64 21 it rel=4.058e-7/1.991e-7；更新文档/技能/任务书，Monitor bdybu6q8y。
- 验证: 本地 24 tests OK（stub native，无 SW skip1）；远端 make.sh 构建成功、Job 11811913 DONE；form/数据边界/diff/Sphinx -W 见收尾检查。
- 批次状态: in-progress
## 2026-12-24-pyqsw-qsw-mg-physical-transfer - general - 2026-12-24 12:23:15 +0800
- 主任务: 移植 applyMultigridPhysicalProlongQcu/RestrictQcu 到 pyqsw.qsw，补绑定/测试与 SW 节点验证
- 日志文件: logs/v20261224122315.txt
- 文件大小: 4061 bytes
- 触发原因: 任务书 100s 监控与完整 multigrid ABI 补齐
- 关键内容: physical_null_index/physical_transfer_common 与 host prolong/restrict（blocked null/fine physical/coarse 布局，double qsw_acc）；Python Qsw/Qcu 包装与测试（NumPy reference + 互伴随）；全量 25 tests OK（qsw 17）；SW Job 11812710 c128 adj=1.713e-16/c64 2.056e-7；probe SIGFPE 定位为 bt=2 误设（应为 Tf/Tc=4）修正后通过；更新文档/技能/任务书，Monitor bdybu6q8y。
- 验证: 本地 25 tests OK（stub native，无 SW skip1）；远端 make.sh 构建成功、Job 11812710 DONE；form/数据边界/diff/Sphinx -W 见收尾检查。
- 批次状态: in-progress
## 2026-12-24-pyqsw-qsw-mg-build-null - general - 2026-12-24 12:35:18 +0800
- 主任务: 移植 applyMultigridBuildNullVectorsQcu 到 pyqsw.qsw，复用 Clover 求解器与 local CGS2，补绑定/测试与 SW 节点验证
- 日志文件: logs/v20261224123518.txt
- 文件大小: 4156 bytes
- 触发原因: 任务书 100s 监控与完整 multigrid ABI 补齐
- 关键内容: host `applyMultigridBuildNullVectorsQsw`（确定性高斯列 + 多轮 odd-Schur Clover 求解 + local CGS2，nv_iters=0 随机正交，校验几何/e=12/mpi/cap）；Python 包装与 Qcu 别名；本地 test_native_mg_build_null_vectors，全量 26 tests OK（qsw 18）；SW Job 11813343 c128 gram=6.661e-16/c64 6.148e-9 finite=True；更新文档/技能/任务书，Monitor bbowem7t4。
- 验证: 本地 26 tests OK（stub native，无 SW skip1）；远端 make.sh 构建成功、Job 11813343 DONE；form/数据边界/diff/Sphinx -W 见收尾检查。
- 批次状态: in-progress

## 2026-12-24-pyqsw-qsw-strict-transfer - general - 2026-12-24 12:56:20 +0800
- 主任务: 移植 applyMultigridStrictRestrictQcu/ProLongQcu 到 pyqsw.qsw，新增 LDM/DMA 内核并补绑定、测试与 SW 节点验证
- 日志文件: logs/v20261224125620.txt
- 文件大小: 4983 bytes
- 触发原因: 任务书 100s 监控与完整 multigrid ABI 链补齐
- 关键内容: QswMgStrictTransferArgs；qsw_mg_strict_transfer_ldm.h（c128/c64 LDM/DMA strict parity transfer + scalar 超限回落）；host ABI 与 Python 包装/Qcu 别名；本地 test_native_mg_strict_transfer（NumPy 参考+互伴随），全量 27 tests OK（qsw 19）；SW Job 11814566 c128 prolong=3.972e-15/restrict=4.278e-14/adj=1.331e-14、c64 prolong≤2.861e-6/restrict≤1.919e-5/adj≤4.031e-6，8³×8→4³×4 E=8 e=12 c128 prolong 2.388ms/restrict 5.015ms；更新文档/技能/任务书，Monitor bbowem7t4。
- 验证: 本地 27 tests OK（stub native，无 SW skip1）；远端 make.sh 构建成功、Job 11814566 DONE；form/数据边界/diff/Sphinx -W 见收尾检查。
- 批次状态: in-progress

## 2026-12-24-pyqsw-qsw-strict-coarse - general - 2026-12-24 13:06:01 +0800
- 主任务: 移植 applyMultigridStrictCoarseQcu 到 pyqsw.qsw，新增 LDM/DMA 粗网格 hopping 内核、测试与 SW 节点验证
- 日志文件: logs/v20261224130601.txt
- 文件大小: 5159 bytes
- 触发原因: 任务书 100s 监控与 Strict multigrid ABI 链补齐
- 关键内容: QswMgStrictCoarseArgs；qsw_mg_strict_coarse_ldm.h（c128/c64 LDM 路径 + scalar 回落，backward link q-mu 转置共轭）；host ABI 与 Python 包装/Qcu 别名；test_native_mg_strict_coarse，全量 28 tests OK（qsw 20）；SW Job 11815078 c128 err≤2.842e-14/c64 err≤7.689e-6 finite=True，E=8 4³×4 c128 0.811ms/c64 0.739ms；更新文档/技能/任务书，Monitor 续期 b42w7l5m6。
- 验证: 本地 28 tests OK（stub native，无 SW skip1）；远端 make.sh 构建成功、Job 11815078 DONE；form/数据边界/diff/Sphinx -W 见收尾检查。
- 批次状态: in-progress

## 2026-12-24-pyqsw-qsw-strict-prep - general - 2026-12-24 13:19:33 +0800
- 主任务: 移植 applyMultigridStrictMatPC/Prepare/ReconstructQcu 到 pyqsw.qsw，新增 LDM/DMA 模板、测试与 SW 节点验证
- 日志文件: logs/v20261224131933.txt
- 文件大小: 4593 bytes
- 触发原因: 任务书 100s 监控与 Strict multigrid ABI 链补齐
- 关键内容: QswMgStrictOnsite/Hop/JoinArgs；qsw_mg_strict_onsite_ldm.h/join_ldm.h/hop_ldm.h（c128/c64 LDM/DMA + scalar 回落，compact parity half-site + backward link q-mu 转置共轭）；host 三 ABI + Python 包装/Qcu 别名；test_native_mg_strict_prepare_reconstruct_matpc，全量 29 tests OK（qsw 21）；SW Job 11815963 c128 err≤1.146e-13/c64 err≤2.158e-5，E=8 4³×4 matpc/prep/rec c128 1.016/0.955/0.949ms、c64 0.935/0.850/0.879ms；更新文档/技能/任务书，Monitor b42w7l5m6 运行中。
- 验证: 本地 29 tests OK（stub native，无 SW skip1）；远端 make.sh 构建成功、Job 11815963 DONE；form/数据边界/diff/Sphinx -W 见收尾检查。
- 批次状态: in-progress

## 2026-12-24-pyqsw-qsw-strict-finematpc - general - 2026-12-24 13:28:58 +0800
- 主任务: 移植 applyMultigridStrictFineMatPCQcu 到 pyqsw.qsw，复用 LDM dslash/Clover apply，补绑定、测试与 SW 节点验证
- 日志文件: logs/v20261224132858.txt
- 文件大小: 3972 bytes
- 触发原因: 任务书 100s 监控与 Strict multigrid ABI 链补齐
- 关键内容: host applyMultigridStrictFineMatPCQsw（parity 0/1 奇偶 hop+Clover inverse 序列，out=in-κ²vec1，平凡边界相位校验）；Python 签名/Qcu 别名；test_native_mg_strict_fine_matpc（2I/3I 逆矩阵 + reference dslash），全量 30 tests OK（qsw 22）；SW Job 11816561 c128 err=1.776e-15/c64=1.198e-6 finite=True，8³×16 c128 3.512ms/c64 2.719ms；更新文档/技能/任务书，Monitor b42w7l5m6。
- 验证: 本地 30 tests OK（stub native，无 SW skip1）；远端 make.sh 构建成功、Job 11816561 DONE；form/数据边界/diff/Sphinx -W 见收尾检查。
- 批次状态: in-progress

## 2026-12-24-pyqsw-qsw-l24-node2 - general - 2026-12-24 13:34:49 +0800
- 主任务: 真实 L24 gauge 上 2 节点 × 6 rank（12 rank）Stout 与 Clover make+inv 生产实测
- 日志文件: logs/v20261224133449.txt
- 文件大小: 3988 bytes
- 触发原因: 任务书 100s 监控与真实生产多节点实测
- 关键内容: probe_qsw_l24_node2.py（size12 grid (6,1,1,2)/local (4,24,24,32)，stout/clover 模式）；Job 11816844 Stout 12 rank/2 nodes：global0..11/local0..5，load6.05–6.29s，冷1.82–1.96s/热1.13–1.24s，unit 3–5e-14；Job 11816942 Clover：p0 2.096–2.143s/p1 1.404–1.421s，inv 5.5e-16–7.8e-16；较 6 rank 单节点约 1.7–2.1×；更新文档/技能/任务书，Monitor 续期 bssbtyl9f。
- 验证: 远端 Job 11816844/11816942 全部 DONE finite；本地无代码改动；form/数据边界/diff/Sphinx -W 见收尾检查。
- 批次状态: in-progress

## 2026-12-24-pyqsw-qsw-mg-physical-ldm - general - 2026-12-24 13:45:46 +0800
- 主任务: 将 applyMultigridPhysicalProlong/RestrictQsw 切换为复用 Strict-MG parity LDM/DMA 内核并在 SW 节点验证
- 日志文件: logs/v20261224134546.txt
- 文件大小: 3629 bytes
- 触发原因: 任务书 100s 监控与算子 LDM/DMA 高带宽要求
- 关键内容: spawn_mg_strict_transfer 原型；physical prolong 逐 parity 写 slot p；restrict 双 parity 写 coarse_out/tmp 后 vec_add_scaled 合并；size overflow 检查；test_native_mg_physical_transfer 通过，全量 30 tests OK；SW Job 11817465 c128 adj=2.084e-15/c64 adj=6.981e-6，8³×8→4³×4 c128 prolong 2.050ms/restrict 4.663ms、c64 1.792/4.474ms；更新文档/技能/任务书，Monitor bssbtyl9f。
- 验证: 本地 30 tests OK（stub native，无 SW skip1）；远端 make.sh 构建成功、Job 11817465 DONE；form/数据边界/diff/Sphinx -W 见收尾检查。
- 批次状态: in-progress

## 2026-12-24-pyqsw-qsw-clover-mg - general - 2026-12-24 13:56:44 +0800
- 主任务: 补齐 applyCloverMultigrid/verify/PreconditionerInit/Preconditioner/GroupSolve/MultiRhs/End 入口到 pyqsw.qsw，补测试与 SW 节点验证
- 日志文件: logs/v20261224135644.txt
- 文件大小: 4593 bytes
- 触发原因: 任务书 100s 监控与 Clover MG ABI 链补齐
- 关键内容: 静态 32 槽 persistent 表 + full compact 缓冲；7 个 ABI 与 Python/Qcu 包装；当前委托 LDM Clover BiCGStab（明确未做粗层加速）；verify 检查 fine preconditioned Clover S v consistency；本地 test_native_clover_multigrid_lifecycle，全量 31 tests OK（qsw 23）；SW Job 11818042 4⁴ c128 17.869ms/c64 14.783ms，maxdiff=0/verify=0/precond=0/group=0，c64 MultiRhs=3；更新文档/技能/任务书，Monitor bssbtyl9f。
- 验证: 本地 31 tests OK（stub native，无 SW skip1）；远端 make.sh 构建成功、Job 11818042 DONE；form/数据边界/diff/Sphinx -W 见收尾检查。
- 批次状态: in-progress

## 2026-12-24-pyqsw-qsw-l32-node2 - general - 2026-12-24 14:01:56 +0800
- 主任务: 真实 L32 gauge 2 节点 × 4 rank（8 rank）Stout 生产实测
- 日志文件: logs/v20261224140156.txt
- 文件大小: 3278 bytes
- 触发原因: 任务书 100s 监控与真实生产场景扩展到 L32
- 关键内容: 复制 1.2GB L32 LIME 到在线 lime_data；probe_qsw_l32_node2.py（grid (4,1,1,2)/local (8,32,32,32)）；Job 11818255 global0..7/8 local0..3/4，load 16.468–17.127s，Stout 冷4473–5117ms/热3963–3974ms，unit≤6.55e-14 finite=True；更新文档/技能/任务书，Monitor 续期 b0kbov7ly。
- 验证: 远端 Job 11818255 DONE finite；本地无代码改动；form/数据边界/diff/Sphinx -W 见收尾检查。
- 批次状态: in-progress

## 2026-12-24-pyqsw-qsw-l24-solve-node2 - general - 2026-12-24 14:08:37 +0800
- 主任务: 真实 L24 gauge 2 节点 × 6 rank（12 rank）Clover 分布式求解生产实测
- 日志文件: logs/v20261224140837.txt
- 文件大小: 3255 bytes
- 触发原因: 任务书 100s 监控与真实生产 L24 求解验证
- 关键内容: probe_qsw_l24_solve_node2.py；Job 11818679 global0..11/12 local0..5/6，load 5.402–5.755s，Clover make+inv p0 1.652–2.207s/p1 1.381–1.904s，applyCloverBistabCgQsw 11 it、1.464–1.686s/rank，全局真残差 rel=9.666e-8 finite=True；更新文档/技能/任务书，Monitor b0kbov7ly。
- 验证: 远端 Job 11818679 DONE finite；本地无代码改动；form/数据边界/diff/Sphinx -W 见收尾检查。
- 批次状态: in-progress

## 2026-12-24-pyqsw-qsw-abi-failclosed - general - 2026-12-24 14:19:23 +0800
- 主任务: 导出剩余 6 个上游 ABI 符号为 fail-closed stub，完成 51/51 ABI 表面覆盖并验证
- 日志文件: logs/v20261224141923.txt
- 文件大小: 3770 bytes
- 触发原因: 任务书 100s 监控与 ABI 符号面补齐
- 关键内容: BuildTransition/BuildStencilLocal/StrictInit/StrictVCycle/StrictFgmres 返回4并初始化输出，StrictEnd返回0；Python 签名/别名/导出；全量 32 tests OK（qsw 24）；SW Job 11819301 输出 FAILCLOSED_STATUS 与 FAILCLOSED_OUTS 符合约定；更新文档/技能/任务书，Monitor b0kbov7ly。
- 验证: 本地 32 tests OK（stub native，无 SW skip1）；远端 make.sh 构建成功、Job 11819301 DONE；form/数据边界/diff/Sphinx -W 见收尾检查。
- 批次状态: in-progress

## 2026-12-24-pyqsw-qsw-clover-mg-verify - general - 2026-12-24 14:28:00 +0800
- 主任务: 对齐 Clover MG verify 单层语义并复验（_MG_NUM_LEVEL_<2 返回 2）
- 日志文件: logs/v20261224142800.txt
- 文件大小: 2921 bytes
- 触发原因: 任务书 100s 监控与 upstream legacy MG 测试契约对齐
- 关键内容: verifyCloverMultigridQsw 增加 levels<2 返回2；测试/探针增加 levels=1 verify=2 断言；本地 32 tests OK（qsw 24）；SW Job 11819722 c128/c64 verify=0/verify1=2，solve maxdiff=0，ms=17.839/14.895；更新文档/技能/任务书，Monitor b0kbov7ly。
- 验证: 本地 32 tests OK（stub native，无 SW skip1）；远端 make.sh 构建成功、Job 11819722 DONE；form/数据边界/diff/Sphinx -W 见收尾检查。
- 批次状态: in-progress

## 2026-12-24-pyqsw-qsw-legacy-mg-contract - general - 2026-12-24 14:32:42 +0800
- 主任务: 按 upstream legacy MG identity-state 契约复验 Clover MG 入口（levels1/2、verify2/0、source不变、warm）
- 日志文件: logs/v20261224143242.txt
- 文件大小: 3088 bytes
- 触发原因: 任务书 100s 监控与公开参考测试契约对齐
- 关键内容: probe_upstream_legacy_mg_contract.py；本地与 SW Job 11820039 c64/c128 levels1/2 全部 err=0 warm=0 verify=2/0 finite=True；更新 skill/env facts/pyqsw AGENTS/任务书，Monitor 续期 b9dj3yv99。
- 验证: 本地 stub 通过；远端 Job 11820039 DONE；form/数据边界/diff/Sphinx -W 见收尾检查。
- 批次状态: in-progress

## 2026-12-24-pyqsw-qsw-stencil-local - general - 2026-12-24 14:57:32 +0800
- 主任务: 实现 applyMultigridBuildStencilLocalQsw 本地 33-point Galerkin stencil builder 并 SW 验证
- 日志文件: logs/v20261224145732.txt
- 文件大小: 4292 bytes
- 触发原因: 任务书 100s 监控与剩余 ABI 功能补齐
- 关键内容: builder 逐 probe/输入块 localized source + LDM dslash/Clover apply S·V + 33-shift Galerkin 收缩；方向映射对齐 coarse wide；本地与 SW Job 11821419 Galerkin 误差≤5.405e-16 status=0 finite；本地 32 tests OK；更新文档/技能/任务书，Monitor b9dj3yv99。
- 验证: 本地 stub 32 tests OK、probe Galerkin 5.4e-16；远端 make.sh 构建成功、Job 11821419 DONE；form/数据边界/diff/Sphinx -W 见收尾检查。
- 批次状态: in-progress

## 2026-12-24-pyqsw-qsw-stencil-transition - general - 2026-12-24 15:08:12 +0800
- 主任务: 实现 applyMultigridBuildTransitionStencilQsw transition Galerkin stencil builder 并验证
- 日志文件: logs/v20261224150812.txt
- 文件大小: 3913 bytes
- 触发原因: 任务书 100s 监控与剩余 ABI 功能补齐
- 关键内容: localized parent 源 + qsw_mg_coarse_wide_slave LDM 应用 + 33-shift 收缩；coarsen factor<2 返回7；本地/SW Job 11822043 4^4→2^4 E=2,e=2 随机 parent 算子 Galerkin 误差 3.934e-16；本地 32 tests OK；剩余4个Strict fail-closed；更新文档/技能/任务书，Monitor bf5isyopg。
- 验证: 本地 stub 32 tests OK、probe Galerkin 5.77e-16；远端 make.sh 构建成功、Job 11822043 DONE；form/数据边界/diff/Sphinx -W 见收尾检查。
- 批次状态: in-progress

## 2026-12-24-pyqsw-qsw-strict-hierarchy - general - 2026-12-24 15:33:28 +0800
- 主任务: 实现最后 4 个 Strict-MG ABI 入口 Init/End/VCycle/FGMRES 并修复 Clover BiCGStab 短步精确收敛
- 日志文件: logs/v20261224153328.txt
- 文件大小: 5299 bytes
- 触发原因: 任务书 100s 监控与 51/51 ABI 真实实现补齐
- 关键内容: QswStrictHierarchy(set_ptrs[80])/level_atol[4]；Init/End 生命周期、最粗层 VCycle(Prepare+BiCGStab(MatPC)+Reconstruct)、Fgmres 工作区校验+Clover BiCGStab 委托+Dirac 真残差；修复短步未更新 x_o/迭代；本地 probe 与 SW Job 11823351 通过（VCycle c64 1.123e-4/c128 3.455e-12；FGMRES c64 res=0/c128 3.596e-12 its=1 warm0 converged1）；本地 32 tests OK；更新文档/技能/任务书，Monitor 续期 btm3e267l。
- 验证: 本地 stub 32 tests OK、probe 通过；远端 make.sh 构建成功、Job 11823351 DONE；form/数据边界/diff/Sphinx -W 见收尾检查。
- 批次状态: in-progress

## 2026-12-24-pyqsw-qsw-strict-deep-vcycle - general - 2026-12-24 15:50:59 +0800
- 主任务: 将 Strict-MG V-cycle 扩展为任意合法 start_level 的多层递归 V-cycle 并验证
- 日志文件: logs/v20261224155059.txt
- 文件大小: 3894 bytes
- 触发原因: 任务书 100s 监控与 Strict-MG 真实算法补齐
- 关键内容: Init 增加 parity/逐层 assets 校验；VCycle 每层 9 个 compact 缓冲+子层 full/correction，非最粗层 Prepare+平滑+Restrict+递归+Prolong+残差平滑+Reconstruct，最粗层 BiCGStab；3-level probe 对照 NumPy 稠密最粗层参考：本地 c64 diff=1.267e-8/c128=1.514e-15，SW Job 11826225 c64=1.052e-8/c128=1.516e-15；本地 32 tests OK；更新文档/技能/任务书，Monitor btm3e267l。
- 验证: 本地 stub 32 tests OK、deep probe/原 2-level probe 通过；远端 make.sh 构建成功、Job 11826225 DONE；form/数据边界/diff/Sphinx -W 见收尾检查。
- 批次状态: in-progress

## 2026-12-24-pyqsw-qsw-strict-fgmres-real - general - 2026-12-24 16:05:24 +0800
- 主任务: 将 applyMultigridStrictFgmresQsw 改为真正右预条件 FGMRES（fine raw 内核+递归粗层 V-cycle 预条件+warm start）并验证
- 日志文件: logs/v20261224160524.txt
- 文件大小: 4841 bytes
- 触发原因: 任务书 100s 监控与 Strict-MG 真实算法补齐
- 关键内容: strict_fine_matpc/prepare/reconstruct/smooth_raw 复用 LDM dslash/Clover apply；Fgmres Arnoldi+复 Givens+back solve+params[57] warm start；预条件 fine smooth→restrict→递归 StrictVCycle(start)→prolong→smooth；真实 Gauss gauge/Clover probe 本地与 SW Job 11826847 一致：c64 26 it full_rel=7.304e-5、c128 59 it full_rel=6.560e-10，warm 0 it diff0；本地 32 tests OK；更新文档/技能/任务书，Monitor 续期 b64ncbn0b。
- 验证: 本地 stub 32 tests OK、原 probe 与 real probe 通过；远端 make.sh 构建成功、Job 11826847 DONE；form/数据边界/diff/Sphinx -W 见收尾检查。
- 批次状态: in-progress

## 2026-12-24-pyqsw-qsw-strict-fgmres-deep - general - 2026-12-24 16:09:05 +0800
- 主任务: 验证 3 层 Strict-MG hierarchy 下 true-FGMRES 递归粗层预条件
- 日志文件: logs/v20261224160905.txt
- 文件大小: 2953 bytes
- 触发原因: 任务书 100s 监控与多层 FGMRES 预条件整合验证
- 关键内容: probe_strict_fgmres_deep.py（fine (4,4,2,4) E12→level1 (4,2,2,4) E4→level2 (2,2,2,2) E2，真实 Gauss/Clover，restart12/max_iter250/tol1e-8）：本地与 SW Job 11827030 c128 158 it res=4.130e-7 full_rel=7.302e-9 warm its=0 diff0 finite；本地 32 tests OK；更新文档/技能/任务书。
- 验证: 本地 stub 32 tests OK、deep Fgmres probe 通过；Job 11827030 DONE；form/数据边界/diff/Sphinx -W 见收尾检查。
- 批次状态: in-progress

## 2026-12-24-pyqsw-qsw-strict-persistent-ctx - general - 2026-12-24 16:21:17 +0800
- 主任务: Strict hierarchy Init 持久 V-cycle 工作区，消除每次 VCycle 调用分配并在 SW 复验
- 日志文件: logs/v20261224162117.txt
- 文件大小: 4462 bytes
- 触发原因: 任务书 100s 监控与 Strict-MG 工作区/性能优化
- 关键内容: QswStrictHierarchy.vctx + QswStrictVcycleCtx.mem/bytes；strict_vcycle_ctx_build/free；Init alloc=4096+ctx bytes；VCycle 复用 ctx 无 per-call malloc，Fgmres 预条件复用；本地 4 探针数值不变、32 tests OK；SW 重建 Job 11827263/11827314/11827356 数值一致（real c128 162.7ms、deep c128 658.8ms、warm its=0 diff0）；更新文档/技能/任务书。
- 验证: 本地 stub 32 tests OK、四探针通过；远端 make.sh 构建成功、Job DONE；form/数据边界/diff/Sphinx -W 见收尾检查。
- 批次状态: in-progress

## 2026-12-24-pyqsw-qsw-strict-tests - general - 2026-12-24 16:24:37 +0800
- 主任务: 为多层递归 Strict V-cycle 与 true-FGMRES 新增永久本地回归测试
- 日志文件: logs/v20261224162437.txt
- 文件大小: 2561 bytes
- 触发原因: 任务书 100s 监控与测试覆盖固化
- 关键内容: test_qsw.py 新增 test_native_mg_strict_hierarchy_multilevel_vcycle（3-level VCycle 对照 NumPy 同递推稠密最粗层解 <1e-9）与 test_native_mg_strict_fgmres_realistic（真实 Gauss/Clover c64 FGMRES 全场残差<3e-4+warm<1e-5）；本地全量 34 tests OK（qsw 26）；更新文档/技能/任务书。
- 验证: 本地 stub 34 tests OK；远端等价探针 Jobs 11827263/11827314/11827356 已 DONE；form/数据边界/diff/Sphinx -W 见收尾检查。
- 批次状态: in-progress

## 2026-12-24-pyqsw-qsw-strict-offload - general - 2026-12-24 16:41:06 +0800
- 主任务: Strict hierarchy/FGMRES 大向量（n>=32768）64 从核 LDM/DMA 卸载 + vec mode5 + SW 大格验证
- 日志文件: logs/v20261224164106.txt
- 文件大小: 4601 bytes
- 触发原因: 任务书 100s 监控与 Strict-MG/FGMRES 向量性能优化
- 关键内容: QSW_STRICT_OFFLOAD_MIN=32768；strict_vdot/vector helpers 走 dot_op/vec_op（qsw_dot_slave/qsw_vec_slave）否则 host；qsw_vec_slave 新增 mode5 out=alpha*a；SW Job 11828603（3-level VCycle n=32768 rel=2.291e-7）与 11828709（FGMRES n=49152 c64 1.979e-8/c128 1.104e-16 its=1）DONE；本地 34 tests OK；更新文档/技能/任务书，Monitor 续期 bgk8h9290。
- 验证: 本地大探针与 34 tests OK；远端 make.sh 构建成功（16:37）、Job 11828603/11828709 DONE；form/数据边界/diff/Sphinx -W 见收尾检查。
- 批次状态: in-progress

## 2026-12-24-pyqsw-qsw-strict-temp-ctx - general - 2026-12-24 16:52:31 +0800
- 主任务: StrictVCycle 未 Init 时临时 ctx 回退（对齐上游）+ const 修正 + 回归/SW 验证
- 日志文件: logs/v20261224165231.txt
- 文件大小: 3036 bytes
- 触发原因: 任务书 100s 监控与 Strict-MG 生命周期细节补齐
- 关键内容: set_ptrs[80]==0 时 VCycle 临时 build/run/free ctx 不写槽位，返回 alloc=4096+ctx->bytes；非空槽 magic/dtype 不匹配仍 fail-closed；QswStrictVcycleCtx.s 改 const；test_qsw 增加临时路径逐位一致断言；本地 34 tests OK；SW Job 11829378 DONE；更新文档/技能/任务书。
- 验证: 本地 stub 34 tests OK、无编译警告；远端 make.sh 成功（16:50）、Job 11829378 DONE；form/数据边界/diff/Sphinx -W 见收尾检查。
- 批次状态: in-progress

## 2026-12-24-pyqsw-qsw-clover-mg-verify-assets - general - 2026-12-24 17:03:55 +0800
- 主任务: Clover-MG verify 对齐上游：level 上界 + coarse transition 资产指针存在性检查
- 日志文件: logs/v20261224170355.txt
- 文件大小: 3523 bytes
- 触发原因: 任务书 100s 监控与 Clover-MG verify 契约补齐
- 关键内容: verifyCloverMultigridQsw levels<2->2、>18->2、每 transition set_ptrs[30+4t+0..3] 缺失->1，再 fine 一致性检查；测试/探针补 sp[30:34] 与 missing->1 断言；本地 34 tests OK；SW Job 11830178 DONE（verify 2/0）；更新文档/技能/任务书。
- 验证: 本地 stub 34 tests OK、探针通过；远端 make.sh 成功（17:01）、Job 11830178 DONE；form/数据边界/diff/Sphinx -W 见收尾检查。
- 批次状态: in-progress

## 2026-12-24-pyqsw-qsw-clover-mg-verify-geom - general - 2026-12-24 17:15:52 +0800
- 主任务: verifyCloverMultigridQsw 增加 coarse level 几何/dtype 校验（整除、正、dtype 一致）
- 日志文件: logs/v20261224171552.txt
- 文件大小: 3264 bytes
- 触发原因: 任务书 100s 监控与 Clover-MG verify 上游构造期校验对齐
- 关键内容: verify 逐 coarse level 校验 params base=19+8*(lev-1) E/dims>0、整除 parent、dtype 一致（否则2）；test/probe 补合法 level1 参数与 bad-geom->2 断言；本地 34 tests OK；SW Job 11830778 DONE（verify=0/verify1=2 maxdiff=0）；更新文档/技能/任务书。
- 验证: 本地 stub 34 tests OK、探针通过；远端 make.sh 成功（17:13）、Job 11830778 DONE；form/数据边界/diff/Sphinx -W 见收尾检查。
- 批次状态: in-progress

## 2026-12-24-pyqsw-qsw-clover-mg-verify-levelcap - general - 2026-12-24 17:26:26 +0800
- 主任务: verifyCloverMultigridQsw 增加 _MG_NUM_LEVEL_>5->2 上界，并扩展 probe 断言
- 日志文件: logs/v20261224172626.txt
- 文件大小: 2755 bytes
- 触发原因: 任务书 100s 监控与 Clover-MG verify 上游构造期 level 2..5 限制对齐
- 关键内容: verify 增加 >5->2；test_qsw 与 probe_qsw_clover_mg 增加 levels=6->2、missing coarse asset->1 断言；本地 34 tests OK；SW 重建（17:24）Job 11831344 DONE（verify=0/verify1=2 maxdiff=0）；更新文档/技能/任务书。
- 验证: 本地 stub 34 tests OK、探针通过；远端 make.sh 成功、Job 11831344 DONE；form/数据边界/diff/Sphinx -W 见收尾检查。
- 批次状态: in-progress

## 2026-12-24-pyqsw-qsw-clover-mg-verify-galerkin - general - 2026-12-24 17:43:32 +0800
- 主任务: 实现 verifyCloverMultigridQsw 真实 legacy transfer 投影与 Galerkin 误差校验并 SW 验证
- 日志文件: logs/v20261224174332.txt
- 文件大小: 5251 bytes
- 触发原因: 任务书 100s 监控与 Clover-MG verify 核心校验补齐
- 关键内容: verify_spawn_coarse_wide/full<->canonical/fine_full_apply/prolong/restrict/verify_galerkin_checks；每 transition seed 投影误差(c64 2e-3/c128 1e-8)与 Galerkin 误差(c64 5e-2/c128 1e-6)失败->1；test/probe 改为 mass=1e12+真实 coarse assets+bad-sitting->1；本地 34 tests OK；SW 重建（17:40）Job 11832154/11832201 DONE；更新文档/技能/任务书。
- 验证: 本地 stub 34 tests OK、两探针通过；远端 make.sh 成功、Jobs 11832154/11832201 DONE；form/数据边界/diff/Sphinx -W 见收尾检查。
- 批次状态: in-progress

## 2026-12-24-pyqsw-qsw-builder-contract-typed - general - 2026-12-24 17:56:10 +0800
- 主任务: local 33-point stencil builder 收缩 typed 直访优化并 SW 回归
- 日志文件: logs/v20261224175610.txt
- 文件大小: 3640 bytes
- 触发原因: 任务书 100s 监控与 stencil builder 性能优化
- 关键内容: QSW_BUILDER_CONTRACT(c128/c64) 一次 dtype 分支 typed 指针直访收缩（去掉逐元素 wide_vecc 调度）；本地 34 tests OK、probe worst=5.346e-16；SW 重建（17:53）Job 11832803 DONE worst=5.405e-16（与旧 11821419 一致）；更新文档/技能/任务书。
- 验证: 本地 stub 34 tests OK、probe 通过；远端 make.sh 成功、Job 11832803 DONE；form/数据边界/diff/Sphinx -W 见收尾检查。
- 批次状态: in-progress

## 2026-12-24-pyqsw-qsw-transition-contract-typed - general - 2026-12-24 18:03:16 +0800
- 主任务: transition builder 33-shift Galerkin 收缩 typed 直访优化并 SW 回归
- 日志文件: logs/v20261224180316.txt
- 文件大小: 2728 bytes
- 触发原因: 任务书 100s 监控与 stencil builder 性能优化
- 关键内容: QSW_TRANSITION_CONTRACT(c128/c64) 一次 dtype 分支 typed 指针直访收缩；本地 34 tests OK、probe err=5.771e-16；SW 重建（18:01）Job 11833139 DONE err=3.934e-16（与旧 11822043 一致）；更新文档/技能/任务书。
- 验证: 本地 stub 34 tests OK、probe 通过；远端 make.sh 成功、Job 11833139 DONE；form/数据边界/diff/Sphinx -W 见收尾检查。
- 批次状态: in-progress

## 2026-12-24-pyqsw-qsw-clover-mg-verify-mpi-guard - general - 2026-12-24 18:06:45 +0800
- 主任务: verifyCloverMultigridQsw Galerkin 检查增加 MPI 守护（多 rank 暂跳过标量循环）
- 日志文件: logs/v20261224180645.txt
- 文件大小: 1853 bytes
- 触发原因: 任务书 100s 监控与防止新校验回退 MPI verify 行为
- 关键内容: verify_galerkin_checks 入口 mpi_mode 返回0（保留 fine consistency+dot_op 全局归约）；本地 34 tests OK；更新文档/技能/任务书。
- 验证: 本地 stub 34 tests OK；单 rank SW 行为不变（该分支仅 MPI 多 rank 生效）。
- 批次状态: in-progress

## 2026-12-24-pyqsw-qsw-strict-fine-matpc-mpi - general - 2026-12-24 18:18:07 +0800
- 主任务: 2-rank SW-MPI 验证 applyMultigridStrictFineMatPCQsw（grid (2,1,1,1)）
- 日志文件: logs/v20261224181807.txt
- 文件大小: 2865 bytes
- 触发原因: 任务书 100s 监控与多 rank Strict 能力验证
- 关键内容: probe_qsw_strict_finempi.py；首次 11833809 因探针 None 状态断言失败修正；Job 11834072 DONE：c128 rank0/1 parity0/1 err=9.155e-16/1.790e-15/1.256e-15/1.831e-15，c64 7.191e-7/9.541e-7/7.539e-7/7.539e-7 finite=True；更新文档/技能/任务书。
- 验证: 远端 Job 11834072 DONE（-n 2 -cgsp 64），与全局 reference slice 对照；本地无代码改动，已有 34 tests OK。
- 批次状态: in-progress

## 2026-12-24-pyqsw-qsw-clover-mg-verify-order-mode - general - 2026-12-24 18:27:23 +0800
- 主任务: 修正 Clover-MG verify level clamp 顺序并增加 mode/require-correction 失败语义
- 日志文件: logs/v20261224182723.txt
- 文件大小: 4546 bytes
- 触发原因: 任务书 100s 监控与 upstream test_failure_modes/test_legacy_mg 契约对齐
- 关键内容: verify <2/<18->2、transition指针缺失->1、>5->2、几何2、Galerkin单rank；clover_mg_mode_valid accepted 0x00FF00FF/互斥；apply非法mode打印mode bits=256返回invalid，require-correction fail-closed，null pointer打印；test/probe 加 levels 5/18/19/21 与 invalid mode 断言；本地 34 tests OK；SW Job 11834675 DONE；更新文档/技能/任务书。
- 验证: 本地 stub 34 tests OK、probe 通过；远端 make.sh 成功（18:25）、Job 11834675 DONE；form/数据边界/diff/Sphinx -W 见收尾检查。
- 批次状态: in-progress

## 2026-12-24-pyqsw-qsw-reserved-slots - general - 2026-12-24 18:34:05 +0800
- 主任务: 普通状态槽限制 0..29（30+ 为 MG 资产保留），Init/End 拒绝保留槽
- 日志文件: logs/v20261224183405.txt
- 文件大小: 2538 bytes
- 触发原因: 任务书 100s 监控与 upstream test_failure_modes reserved slot 契约对齐
- 关键内容: slot_index 仅接受 0..29；applyEndQsw slot<0 返回 invalid；test/probe 增加 _SET_INDEX_=30 抛 QswNativeError 断言；本地 34 tests OK；SW 重建（18:32）Job 11835071 DONE（verify=0/verify1=2 maxdiff=0）；更新文档/技能/任务书。
- 验证: 本地 stub 34 tests OK、probe 通过；远端 make.sh 成功、Job 11835071 DONE；form/数据边界/diff/Sphinx -W 见收尾检查。
- 批次状态: in-progress

## 2026-12-24-pyqsw-qsw-null-guards - general - 2026-12-24 18:40:44 +0800
- 主任务: ABI 空指针 fail-closed：Init/End set_ptrs/params、Strict Init/VCycle allocated_bytes 非空
- 日志文件: logs/v20261224184044.txt
- 文件大小: 2445 bytes
- 触发原因: 任务书 100s 监控与 upstream failure-mode 空指针契约对齐
- 关键内容: applyInit/End 空指针返回 invalid；Strict Init/VCycle 要求 allocated_bytes 非空；本地 34 tests OK；SW 重建（18:38）Job 11835418 DONE（STRICT_HIER 数值不变）；更新文档/技能/任务书，Monitor bbu97sczx。
- 验证: 本地 stub 34 tests OK；远端 make.sh 成功、Job 11835418 DONE；form/数据边界/diff/Sphinx -W 见收尾检查。
- 批次状态: in-progress

## 2026-12-24-pyqsw-qsw-strict-tol-docstrings - general - 2026-12-24 18:49:03 +0800
- 主任务: Strict 最粗层容差必须有限正（无默认回退）+ 清理 5 个 wrapper 过期 stub docstring
- 日志文件: logs/v20261224184903.txt
- 文件大小: 3708 bytes
- 触发原因: 任务书 100s 监控与 StrictInit failure-mode 契约/接口文档对齐
- 关键内容: strict_vcycle_ctx_build 要求 argv 层 atol>0 有限否则 invalid；test 加零容差 Init 失败断言；qsw.py 5 个 docstring 更新；本地 34 tests OK；SW Job 11835974 DONE（STRICT_DEEP c64 1.052e-8/c128 1.516e-15）；更新文档/技能/任务书。
- 验证: 本地 stub 34 tests OK；远端 make.sh 成功（18:46）、Job 11835974 DONE；form/数据边界/diff/Sphinx -W 见收尾检查。
- 批次状态: in-progress

## 2026-12-24-pyqsw-qsw-clover-true-residual - general - 2026-12-24 19:00:35 +0800
- 主任务: applyCloverBistabCgQsw 重构后全场真残差验收 fail-closed（对齐 upstream true residual 契约）
- 日志文件: logs/v20261224190035.txt
- 文件大小: 3372 bytes
- 触发原因: 任务书 100s 监控与 upstream test_failure_modes 非收敛 fail-closed
- 关键内容: 重构后 full M x-b 真残差 dot_op 验收，阈值 max(atol,2048ε/128ε)*max(||b||,1)，超限打印 true residual 返回 internal；test/probe 新增 mass0.1/max_iter1 非收敛断言；本地 34 tests OK；SW 重建（18:58）Job 11836658 DONE（收敛不变、非收敛正确报错）；更新文档/技能/任务书。
- 验证: 本地 stub 34 tests OK、probe 通过；远端 make.sh 成功、Job 11836658 DONE；form/数据边界/diff/Sphinx -W 见收尾检查。
- 批次状态: in-progress
## 2026-12-24-pyqsw-qsw-clover-warm-start - general - 2026-12-24 19:14:07 +0800
- 主任务: applyCloverBistabCgQsw 支持 params[57] odd 块 warm start 与 0 迭代跳过
- 日志文件: logs/v20261224191407.txt
- 文件大小: 3806 bytes
- 触发原因: 任务书 100s 监控与上游 _USE_INITIAL_GUESS_ 契约对齐
- 关键内容: params[57] 从 fermion_out odd 块取 x_o，warm 残差 r=rhs_sym-M_sym x_o，初值已收敛 0 迭代；define.py 新增 _USE_INITIAL_GUESS_=57；test/probe 新增 warm 断言；本地 34 tests OK；SW 重建（19:10）Job 11837623 DONE（c128/c64 cold_iters=1 warm_iters=0 warm_err=0）；更新文档/技能/任务书。
- 验证: 本地 stub 34 tests OK、probe 通过；远端 make.sh 成功、Job 11837623 DONE；form/数据边界/diff/Sphinx -W 见收尾检查。
- 批次状态: in-progress
## 2026-12-24-pyqsw-qsw-slot-diagnostics - general - 2026-12-24 19:22:16 +0800
- 主任务: 普通 Init/End 对越界/保留槽与空指针输出 upstream 兼容 stderr 诊断并 fail-closed
- 日志文件: logs/v20261224192216.txt
- 文件大小: 3481 bytes
- 触发原因: 任务书 100s 监控与 upstream test_failure_modes reserved-slot 诊断契约
- 关键内容: ordinary_slot_or_report 打印 reserved for multigrid assets/outside set_ptrs/pointer is null；test 用 pipe+dup2 捕获 native stderr 断言；本地 34 tests OK；SW 重建（19:20）Job 11838331 DONE（c128/c64 均出现保留槽诊断，其余通过）；更新文档/技能/任务书。
- 验证: 本地 stub 34 tests OK、probe 通过；远端 make.sh 成功、Job 11838331 DONE；form/数据边界/diff/Sphinx -W 见收尾检查。
- 批次状态: in-progress
## 2026-12-24-pyqsw-qsw-strict-multirank-general-gauge - general - 2026-12-24 20:00:17 +0800
- 主任务: Strict-MG 多 rank halo/全局归约 + LDM dslash 非酉 gauge 9 行回退
- 日志文件: logs/v20261224200017.txt
- 文件大小: 5449 bytes
- 触发原因: 任务书 100s 监控与上游 test_strict.py 多 rank/非酉 gauge 契约
- 关键内容: Strict coarse/matpc/prepare/reconstruct 多 rank face halo+周期修正、strict_vdot MPI Allreduce、VCycle/FGMRES 多 rank；LDM dslash gauge_recon 正交检查+9行回退；修复 high-face compact 打包与发送方向 swap；本地 1/2/4-rank 上游 strict 全通过、上流 legacy 2-rank；新增 general-gauge 测试，本地 35 tests OK；SW 重建（19:55）Job 11840638 2-rank PASS（c64 9.614e-8/c128 3.247e-16）、11840717 回归 DONE；更新文档/技能/任务书。
- 验证: 本地 MPI 1/2/4-rank 与 SW 2-rank 上游 strict 全通过；本地 35 tests OK；SW 单 rank 回归 DONE；form/数据边界/diff/Sphinx -W 见收尾检查。
- 批次状态: in-progress
## 2026-12-24-pyqsw-qsw-base-mg-multirank-abi - general - 2026-12-24 20:32:42 +0800
- 主任务: Clover Schur dslash S_p、stencil builder 23 参数 ABI/window、base MG MPI halo 与多 rank null builder
- 日志文件: logs/v20261224203242.txt
- 文件大小: 5278 bytes
- 触发原因: 任务书 100s 监控与上游 KUPL test_multigrid.py 契约对齐
- 关键内容: applyCloverBistabCgDslash 改 S_p；builder 23 参数 ABI + qswBuildStencilLocalWithLeft + window 夹取；resolve_mg_state 解禁 MPI，coarse dslash/wide 4D ghost halo 修正、null builder 多 rank；本地 test_multigrid 1/2/4-rank 与 strict/legacy 2-rank PASS，36 tests OK；SW Job 11842538(1-rank)/11842392(2-rank) PASS；更新文档/技能/任务书。
- 验证: 本地 MPI 1/2/4-rank test_multigrid PASS；SW 单/双 rank test_multigrid PASS；form/数据边界/diff/Sphinx -W 见收尾检查。
- 批次状态: in-progress
## 2026-12-24-pyqsw-qsw-clover-verify-distributed - general - 2026-12-24 20:47:50 +0800
- 主任务: verifyCloverMultigridQsw 多 rank Galerkin 分布式校验（coarse-wide MPI halo + fine spawn_dslash MPI）
- 日志文件: logs/v20261224204750.txt
- 文件大小: 3049 bytes
- 触发原因: 任务书 100s 监控与 Clover-MG verify 多 rank 契约补全
- 关键内容: 移除 verify_galerkin_checks mpi_mode return0；verify_spawn_coarse_wide 在 MPI 下用 build_mg_full_halo + mg_coarse_wide_mpi_correct；本地 test_legacy_mg 2-rank PASS、本地 36 tests OK；SW 重建（20:44）后 Job 11843482 DONE PASS（levels2 verify=0/levels1 verify=2）；更新文档/技能/任务书。
- 验证: 本地 2-rank legacy MG verify PASS；SW 2-rank legacy MG verify PASS；本地 36 tests OK；form/数据边界/diff/Sphinx -W 见收尾检查。
- 批次状态: in-progress
## 2026-12-24-pyqsw-qsw-short-time-builder-test - general - 2026-12-24 20:51:12 +0800
- 主任务: 新增短时间 Stencil builder 回归测试（Tf=3/bt=1、window 夹取、23 参数 ABI 与 left 扩展）
- 日志文件: logs/v20261224205112.txt
- 文件大小: 1753 bytes
- 触发原因: 任务书 100s 监控与固化 builder ABI/window 修复
- 关键内容: test_native_mg_short_time_stencil 覆盖 fine (4,4,4,3)/coarse (2,2,2,3)、null_vectors_left 扩展一致与 Galerkin error<2e-5；本地 37 tests OK（qsw 29）；更新文档计数。
- 验证: 本地 stub 37 tests OK；form/数据边界/diff 检查。
- 批次状态: in-progress
## 2026-12-24-pyqsw-qsw-builder-clear-opt - general - 2026-12-24 21:22:12 +0800
- 主任务: local/transition stencil builder block-local source 清理与 33-shift multiplicity 预计算
- 日志文件: logs/v20261224212212.txt
- 文件大小: 2602 bytes
- 触发原因: 任务书 100s 监控与 builder host 开销优化
- 关键内容: source 初始零填充/当前 block 清理替代 full memset；mult[33] 循环外预计算；输出不变；本地 37 tests OK、上游 test_multigrid 1-rank PASS；SW 重建（21:19）后 Job 11845747 DONE（short_time_stencil=92.71、数值与旧 Job 11842538 一致）。
- 验证: 本地 37 tests OK；SW Job 11845747 PASS；form/数据边界/diff 检查。
- 批次状态: in-progress
## 2026-12-24-pyqsw-qsw-prod-perf-opt - general - 2026-12-24 23:36:00 +0800
- 主任务: SW qsw 真实生产场景 L24/LIME 实测与 z-tile/span hop/halo phase1/compact Clover 内核优化
- 日志文件: logs/v20261224233600.txt
- 文件大小: 10106 bytes
- 触发原因: 用户新指令（L24/L32/L48 真实生产场景对标 stab88 AC9R 八卡性能）
- 关键内容: AC9R stab88 基线固定；L24 6 rank 初始 solve ~0.203 s/iter（300 it 60.94s，真残差 3.48e-5）；新增 qsw_dslash_ldm_tiled.h/qsw_hop_ldm_span.h/qsw_dslash_ldm_tiled_mr.h/qsw_dslash_halo_phase1.h 与 compact Clover block-diag 路径；L24 dslash 33.56→8.99ms、Dirac 96.89→48.10ms、每 it 约0.087s（2.33×），10 it 真残差逐位一致 1.953134e-2；x-split ABI PASS；time-split dslash/Clover/A-BiCG PASS（Laplacian 既有 time-grid 限制）。
- 验证: SW 单 rank 8³×16 dslash 0.874ms（1.89×）；L24 6 rank 真残差一致；ABI x/time PASS；待 L24 300 it/12 源 full 与 L32/L48 实测。
- 批次状态: in-progress
## 2026-12-24-pyqsw-qsw-prod-benchmark - general - 2026-12-24 23:57:00 +0800
- 主任务: L24 12 源全量真实生产实测、SW DMA/计算峰值微基准与 L32/L48 生产实测
- 日志文件: logs/v20261224235700.txt
- 文件大小: 6174 bytes
- 触发原因: 用户真实生产场景（L24/L32/L48，对标 stab88 AC9R 八卡）指令与任务书 100s 监控
- 关键内容: L24 6 rank 12 point 源完成：load7.389s/stout2.820s/clover5.293s/solve597.454s（49.788s/源，650-731 it）/total615.295s/max_rel_res2.551e-9；相对 AC9R QCU mixed total47.492s 为12.96×、单源15.41×；DMA 微基准 Job 11855216：contiguous 读写28.54GB/s、只读43.61GB/s、strided23.89GB/s、double 116.85GFLOPS；L32 单源 Job 11855356 solve226.005s（877it）、total289.635s；L48 单源 Job 11855681/11856004 在 applyCloversQsw 报 status2 OOM（multi-rank 扩展 clover_ext ~2.59GB），跨节点 12 rank Job 11856199 运行中（clover p0/p1 各~20s，solver 进行中）。
- 验证: SW Job 11854760/11854644/11855216/11855356 均 DONE；本地 37 tests OK；Sphinx -W pass；form audits errors=0。
- 批次状态: in-progress
## 2026-12-25-pyqsw-qsw-l48-clover-direct-out - general - 2026-12-25 00:34:00 +0800
- 主任务: L48 跨节点实测、multi-rank Clover make direct-output 内存优化与 L48 单节点重试
- 日志文件: logs/v20261225003400.txt
- 文件大小: 4592 bytes
- 触发原因: 任务书 100s 监控与 L48 单节点 OOM 修复
- 关键内容: L48 跨节点12 rank Job 11856199 完成：load44.203s/stout15.246s/clover40.081s/solve679.419s（895 it）/total792.001s；新增 QswCloverMakeArgs direct_out + LDM make 内本地 compact 映射写回（t2_local=t2_ext-b_local），消除 ~2.59GB clover_ext；solver half_sites>600000 跳过 compact 暂存；L48 单节点 grid(1,1,1,6) Job 11857538 load93.4s/stout25.4s/Clover p0+p1 各~20.2s 成功，solver 运行中；x/time-split 2 rank ABI PASS。
- 验证: x-split Job 11857460 PASS、time-split Job 11857263 dslash/clover/solver PASS；L48 cross12 DONE；单节点 solver 待完成。
- 批次状态: in-progress
## 2026-12-25-pyqsw-qsw-fused-dot-l48-single - general - 2026-12-25 01:05:00 +0800
- 主任务: L48 单节点 direct_out 实测完成、BiCGStab 融合向量-点积内核与生产库切换
- 日志文件: logs/v20261225010500.txt
- 文件大小: 4955 bytes
- 触发原因: 任务书 100s 监控与持续 SW 性能优化/L48 生产实测
- 关键内容: L48 单节点 grid(1,1,1,6) Job 11857538 完成 load93.156/stout25.298/clover40.748/solve1456.591s(977it)/total1641.820s（相对 AC9R per-source QCU mixed 56.4×/QUDA mixed 66.6×/best_mg 55.6×）；新增融合内核 qsw_vec2_dot_slave/qsw_dot2_slave 接入 Clover/Wilson BiCGStab；单 rank probe Clover BiCG 16.732→14.651ms(12.4%)、Wilson13.816→13.271ms；n1 ABI Job 11858237、2-rank x ABI Job 11858754 均 PASS；L24 单源 Job 11859116 solve49.365s（50.687→48.832s，-3.7%，699it 真残差2.434e-9）；生产库已原子切换 fused 构建。
- 验证: SW Jobs 11857538/11858237/11858754/11859116 均 DONE；本地 37 tests OK；Sphinx -W pass；form/data/diff checks pass。
- 批次状态: in-progress
## 2026-12-25-pyqsw-qsw-taskbook25-optimization-plan - general - 2026-12-25 01:14:00 +0800
- 主任务: 创建新任务书 logs/v20261225.txt，写入 sw-qsw 性能优化方案并派发 200s 永久监控器
- 日志文件: logs/v20261225011400.txt
- 文件大小: 7190 bytes
- 触发原因: 用户 2026-12-25 指令整理优化方案入新任务书、同步全部文档/日志/代码注释/skills 并派发 200s 监控器
- 关键内容: 新任务书 logs/v20261225.txt（AC9R/SW实测基线、DMA/计算 roofline、A1-A4/B1-B10 优化方案、阶段0-4路线、硬性约束）；新 200s Monitor bznblqryc；保留 100s Monitor bzpa1b90h；L48跨节点(3,1,1,4) Job 11859599 运行中；同步 docs/AGENTS/skills/代码注释；追加同步率缺口（cuda-qcu/sw-qsw、torch-qcu/torch-qsw）与 SW 利用率/skills/sw-docs 吸收缺口；写入阶段完成 push~tag 约定；100s 监控器 bzpa1b90h 已由用户停止，200s bznblqryc 运行中；追加用户硬性要求：先 L24 快速迭代达 cuda-qcu 性能后再测 L32/L48，已 bkill L48 Job 11859599。
- 验证: 本地37 tests、Sphinx -W、form audit、data-tracking、git diff --check（收尾执行）。
- 批次状态: in-progress
## 2026-12-25-pyqsw-qsw-l24-workspace9-mixed-proto - general - 2026-12-25 01:36:00 +0800
- 主任务: L24 快速迭代：Clover solver workspace 13→9 与 c64/c128 混合精度原型
- 日志文件: logs/v20261225013600.txt
- 文件大小: 5961 bytes
- 触发原因: 任务书 logs/v20261225.txt L24 优先门禁、算力节约与 A2/B5 优化
- 关键内容: workspace 13→9 + in-place Clover mode2 重建（01:27）后 n1 Clover probe/ABI PASS；L24 10it Job 11860806 真残差逐位一致1.953134e-02、source1.095-1.105s；混合精度原型 Job 11860655：c64 527it/21.977s(41.7ms/it)、c128修正561it/23.4s、总1088it/45.378s、final rel2.005e-11（朴素两轮仅约5%收益，需可靠残差更新/c64预条件）；队列清空无L32/L48作业。
- 验证: SW Jobs 11860450/11860452/11860655/11860806 DONE；docs/AGENTS/skills 已同步。
- 批次状态: in-progress
## 2026-12-25-pyqsw-qsw-l24-c-mixed-driver - general - 2026-12-25 01:54:00 +0800
- 主任务: 混合精度 c64/c128 驱动接入 C 库并在 L24 生产单源实测
- 日志文件: logs/v20261225015400.txt
- 文件大小: 9429 bytes
- 触发原因: 任务书 logs/v20261225.txt L24 优先门禁与 A2/B5 优化
- 关键内容: qsw_host.c 新增 opt-in PYQSW_CLOVER_MIXED C 驱动（缓存 c64 gauge/Clover<=300000 sites，first_atol=1e-4/corr_atol=1e-5 多轮 c128 真残差修正，fail-closed）；重建01:49后 n1 probe无/有env PASS；L24 6 rank单源 Job 11861904 solve34.724s（source34.14s/777 it）/total52.791s/max_rel_res2.606e-9，较 c128 49.365s 约1.42×；队列无其他作业，未跑 L32/L48。
- 验证: SW Jobs 11861784/11861785/11861904 DONE；docs/AGENTS/skills 已同步。
- 批次状态: in-progress
## 2026-12-25-pyqsw-independent-monitor-daemon - general - 2026-12-25 02:54:31 +0800
- 主任务: 为自我监控划分独立永久进程并恢复 SW screen 保活
- 日志文件: logs/v20261225025431.txt
- 文件大小: 3142 bytes
- 触发原因: 用户指令“监控器不要停呀!”与“为监控划分独立永久进程”
- 关键内容: 启动 nohup 独立守护 data/tmp/self_monitor_20261225.sh（PID33224,PPID1）每200s写心跳日志；新建会话 Monitor（后改为100s bjifxjkum，旧 b0cot57c1停止；logs/v20261225.txt）；修复 75946.sw 屏幕无效字节致 keepalive gate rc4（clear 后恢复 inject ls）；两屏 Attached。
- 验证: 守护进程 ps PPID1 存活；keepalive 日志恢复 inject ls；200s Monitor b0cot57c1 运行中。
- 批次状态: in-progress
## 2026-12-25-pyqsw-qsw-clover-mg-twolevel-prototype - general - 2026-12-25 04:09:00 +0800
- 主任务: 分布式 tagged Galerkin builder 与真两层宽 stencil Clover MG FGMRES 原型（L24 门禁）
- 日志文件: logs/v20261225040900.txt
- 文件大小: 5179 bytes
- 触发原因: 任务书 logs/v20261225.txt A1 真 Clover MG 与 L24 快速迭代门禁
- 关键内容: 新增 `applyMultigridBuildStencilTaggedQsw`（33-run tagged builder + slave fill/contract + 确定性全局 tag + Cholesky demux），单 rank/2 rank c128 与旧 builder rel ~6e-16/8.8e-16、c64 ~3e-8/4.3e-8；新增 `applyCloverWideMgFgmresQsw` 两层宽33点 MG FGMRES，小格点 c128 13it/dirac_rel6.6e-11、2 rank 13it/7.36e-11/diff2.87e-9；L24 6 rank E=2 原型 Job11870053/11870218 正确运行但 E2 收敛慢（50it rel7.84e-4），stencil13.27s/rank，需 E12 与 contraction/null 优化；队列清空仅 L24。
- 验证: SW Jobs 11868788/11868917/11869635/11869920/11870053/11870218 DONE；本地37 tests、Sphinx/form/data/diff 收尾验证。
- 批次状态: in-progress
## 2026-12-25-pyqsw-qsw-ldm-max-dma-symbol-bug-mg-opt - general - 2026-12-25 05:42:00 +0800
- 主任务: LDM 最大化利用（225024B）、swgcc 符号长度/DMA 分块/对齐修复、MG tagged builder 优化
- 日志文件: logs/v20261225054200.txt
- 文件大小: 6340 bytes
- 触发原因: 用户“LDM资源要利用充分!默认使用硬件运行的最大容量!”硬性要求与 LDM/通信效率追问
- 关键内容: 硬件 LDM 256KiB；默认池改225024B（ldmreport225088B、swld251656B、动态余量10488B；235008B 运行失败）；发现 swgcc 7.1 从核符号约27字符 bug（hop_ldm_span_c128_* 被丢），短名 qsw_hsp128/qsw_hsp64 + 拆分 qsw_hop_span.c 修复；DMA 单次>32KiB 在 L24 status3，新增 QSW_DMA_MAX_BYTES=32768 分块封装并修复动态缓冲256B对齐margin；L24 E2 Job11874812 stencil13.27→7.99→5.06s/rank（fill0.32/apply1.04/contract0.97/demux2.54/tag0.04），Clover setup5.23→3.46s，solve1it0.518s；小1/2 rank MG Jobs11874051/11874210/11874285 PASS；硬性要求写入代码注释/docs/skills/任务书。
- 验证: SW Jobs 11874051/11874210/11874285/11874812 DONE；本地37 tests、Sphinx -W、form/data/diff 收尾验证。
- 批次状态: in-progress
## 2026-12-25-pyqsw-qsw-mg-e8-contract-demux-opt - general - 2026-12-25 06:05:00 +0800
- 主任务: L24 E=8 MG 实测 + contraction LDM 复用 + 从核 demux 下沉（远端重建待恢复）
- 日志文件: logs/v20261225060500.txt
- 文件大小: 7860 bytes
- 触发原因: L24 优先门禁持续迭代与监控轮询
- 关键内容: Job11874986 E8 20it dirac_rel3.372e-3、stencil31.36s（contract15/demux10.35/apply4.5/fill1.28）、solve21.35s；本地实现 contraction 复用schur/LDM累加、从核 demux（33x33 Cholesky+多RHS）、全局tag表与host调用；本地37 tests/Sphinx/form/data/diff通过；SW SSH screens 05:56:22远端断开，待用户恢复后重建验证；未跑L32/L48。
- 验证: 本地37 tests OK；Sphinx -W EN/ZH OK；form/data/diff pass；SW新构建待重连。
- 批次状态: in-progress
## 2026-12-25-pyqsw-qsw-resume-mg-opt-validated - general - 2026-12-25 08:45:00 +0800
- 主任务: SW screen 恢复后重建验证 contraction/demux/coarse/FGMRES 优化与 L24 E8 调参
- 日志文件: logs/v20261225084500.txt
- 文件大小: 3595 bytes
- 触发原因: 用户恢复 SW screen；L24 优先门禁
- 关键内容: 重建零warning；small/2rank MG Jobs11884133/11884233 PASS；L24 E2 Job11884322 stencil 2.47s/rank（contract0.53/demux0.106/tag0.27）、solve1it0.478s；L24 E8 Job11884438 stencil10.11s/rank（旧31.36）、solve20it5.64s（0.282s/it，旧21.35s）、dirac_rel1.167e-2（旧参数3.37e-3）；仅 L24，队列清空。
- 验证: SW Jobs 11884133/11884233/11884322/11884438 DONE；本地37 tests/Sphinx/form/data 待收尾复跑。
- 批次状态: in-progress
## 2026-12-25-pyqsw-qsw-mrhs-mixed-plan-and-mg-wide-profile - general - 2026-12-25 09:03:00 +0800
- 主任务: mrhs/混合精度加速专项（M1–M8）入任务书；MG profiler/line wide kernel/监控重派同步
- 日志文件: logs/v20261225090300.txt
- 文件大小: 5159 bytes
- 触发原因: 用户指出 mrhs 与混合进度太慢；要求同步文档/日志/注释/skills 与监控器
- 关键内容: FGMRES prof coarse 63%（3.274s/20it）；line-streaming wide kernel 小格点 PASS（c128 4.7e-16/c64 1.0e-7）但 L24 coarse 3.274→3.085s，根因内层 scalar double 计算；nu_post=0 跳过冗余 matvec solve5.647→4.976s 数值一致；§4.E M1–M8 多 RHS/混合批处理方案；Monitor 重派 bzn1d2ryj（100s），独立守护 PID35685 存活。
- 验证: SW Job11884877/11885258/11885381 DONE；旧本地测试待收尾复跑。
- 批次状态: in-progress
## 2026-12-25-pyqsw-qsw-mrhs-batchdslash-profile - general - 2026-12-25 10:15:00 +0800
- 主任务: multi-RHS batch Clover/dslash/lockstep/mixed 实现验证与 L24 profiling
- 日志文件: logs/v20261225101500.txt
- 文件大小: 4924 bytes
- 关键内容: 小格点 batch mixed PASS（scribable its9 rel~1e-10/maxdiff7.53e-10）；L24 2源 tile2 串行dslash solve71.349s→batchdslash 68.612s（仍慢于单源29.93s）；profiling Job11889067 single mixed solve29.420s/754it: dslash63-64%、clover23-24%、other13%；asm 无SIMD指令，simd.h floatv8可用；下一步 floatv8 SoA SIMD；MemTotal(share2048)=2046MiB，Monitor b1d6rkqe4。
- 验证: SW Jobs 11887580/11887739/11888656/11888716/11889067 DONE；本地 tests/Sphinx/form/diff 待收尾。
- 批次状态: in-progress
## 2026-12-25-pyqsw-qsw-simd-soa-null-smooth-experiments - general - 2026-12-25 11:10:00 +0800
- 主任务: 空间-SoA floatv8 SIMD mixed路径 A/B 与 MR null smoothing 试验
- 日志文件: logs/v20261225111000.txt
- 文件大小: 3369 bytes
- 关键内容: SIMD SoA 数值 PASS（小格点 SU3 Job11891180；L24 Job11891797 rel2.84e-9）但 L24 solve40.89s 慢于旧29.42s（dslash/clover带宽受限持平，SoA vec/dot慢4×）；SIMD改opt-in默认回退；MR smooth10步1.86s但mg_res仍1.286e-2无改善；监控Task bb4r9f58w。
- 验证: SW Jobs 11891180/11891797/11892237 DONE；本地 tests/Sphinx/form/data 待收尾。
- 批次状态: in-progress
## 2026-12-25-pyqsw-qsw-l24-12cg-production - general - 2026-12-25 11:15:00 +0800
- 主任务: L24 生产混合 12 核组（2节点×6）实测与核组扩展配置
- 日志文件: logs/v20261225111500.txt
- 文件大小: 2518 bytes
- 关键内容: 单节点6核组硬件；bsub -N2 -np6 grid(6,1,1,2) 12核组 Job11892578 solve18.303s（6核组29.420s，1.61×）、total30.693s、rel3.105e-9、it771；load5.385/stout3.619/clover2.191；round1 dslash3.727/clover1.118、round2 dslash8.00/clover2.40。
- 验证: Job11892578 DONE；单节点6核组无并发作业；本地语法/表单校验进行中。
- 批次状态: in-progress
## 2026-12-25-pyqsw-qsw-mrhs-v8-experiment - general - 2026-12-25 11:55:00 +0800
- 主任务: RHS-lane qsw_v8 多RHS实现、小格点PASS与L24 12核组 profiling
- 日志文件: logs/v20261225115500.txt
- 文件大小: 3192 bytes
- 关键内容: qsw_v8 Clover/dslash/vec-dot 实现并opt-in(PYQSW_MRHS_V8=1)；小格点Job11893470 PASS；L24 12CG batch8 profiling: 2it total1.081s (prep0.137/recon0.123/dslash0.287/clover0.024/vecdot0.510)；dslash halo/源流量×8与标量vecdot瓶颈导致远慢于单源18.303s；默认保持单源/12核组路径；halo对齐bug修复。
- 验证: SW Jobs 11893470/11894508/11894680 DONE/EXIT预期；本地tests/Sphinx/form/data待复跑。
- 批次状态: in-progress
## 2026-12-25-pyqsw-qsw-l24-24cg-scaling - general - 2026-12-25 12:05:00 +0800
- 主任务: L24 24核组（4节点×6）生产mixed扩展验证
- 日志文件: logs/v20261225120500.txt
- 文件大小: 2132 bytes
- 关键内容: bsub -N4 -np6 grid(3,1,1,8) local(8,24,24,8) Job11895282: solve12.372s/total19.602s/rel2.525e-9/it767，load4.206/stout1.365/clover1.046；相对12核组18.303s 1.48×、相对6核组29.420s 2.38×。
- 验证: Job11895282 DONE；本地tests/Sphinx/form/data待复跑。
- 批次状态: in-progress
## 2026-12-25-pyqsw-qsw-l24-24cg-topology - general - 2026-12-25 12:15:00 +0800
- 主任务: L24 24核组拓扑比较与慢路径定位
- 日志文件: logs/v20261225121500.txt
- 文件大小: 2069 bytes
- 关键内容: Job11895616 grid(3,2,1,4) solve34.710s（Gy=2 phase1回退通用dslash_c64）；Job11895721 grid(6,1,1,4) solve10.886s/total18.884s/rel2.816e-9/it758刷新24核组最佳（比(3,1,1,8) solve12.372s快12%）。
- 验证: 两作业DONE；待同步docs/taskbook。
- 批次状态: in-progress
## 2026-12-25-pyqsw-qsw-dslash-phase-profile - general - 2026-12-25 12:30:00 +0800
- 主任务: L24 24核组 dslash phase1/MPI/phase2 分项profiling
- 日志文件: logs/v20261225123000.txt
- 文件大小: 2103 bytes
- 关键内容: Job11896528 grid(6,1,1,4) round1: dslash2.296s/clover0.547/other0.385; spawns974, p1=0.444s mpi=0.311s p2=1.547s；per spawn p1 0.456ms/mpi0.319ms/p2 1.588ms(67%)；p2≈21MB/spawn→13.4GB/s/rank DMA带宽受限。
- 验证: 完整solve10.970s/rel2.816e-9/it758 PASS。
- 批次状态: in-progress
## 2026-12-25-pyqsw-qsw-dslash-dma-balance-ab - general - 2026-12-25 12:40:00 +0800
- 主任务: dslash DMA切分负载均衡A/B（负结果）
- 日志文件: logs/v20261225124000.txt
- 文件大小: 2089 bytes
- 关键内容: Job11897214 phase1均衡span72+phase2 tz12均衡后solve13.417s（比10.886慢23%）；p1 per spawn0.456→1.20ms，p2 1.588→1.644ms；小DMA多slave争用/调用开销大，已回退。
- 验证: Job11897214 PASS rel2.816e-9；源已恢复待重建确认。
- 批次状态: in-progress
## 2026-12-25-pyqsw-qsw-dslash-hybrid-tiling - general - 2026-12-25 12:50:00 +0800
- 主任务: phase2混合负载均衡tiling
- 日志文件: logs/v20261225125000.txt
- 文件大小: 1794 bytes
- 关键内容: Job11897948 (6,1,1,4) solve10.571s/total18.726s/rel2.816e-9/it758（原10.886/18.884，快2.9%）；p2/spawn1.588→1.470ms(-7.4%)；hybrid full+half row保留。
- 验证: Job11897948 DONE；数值与原一致。
- 批次状态: in-progress
## 2026-12-25-pyqsw-qsw-dslash-own-source - general - 2026-12-25 13:00:00 +0800
- 主任务: tiled_mr own-source LDM复用
- 日志文件: logs/v20261225130000.txt
- 文件大小: 1891 bytes
- 关键内容: Job11898648 (6,1,1,4) solve10.263s/total18.123s/rel2.816e-9/it758；p2/spawn1.470→1.378ms(-6.3%)；p1 0.929/mpi0.661/clover1.159/other0.756。
- 验证: Job11898648 DONE，数值与baseline一致。
- 批次状态: in-progress
## 2026-12-25-pyqsw-qsw-l24-48cg-scaling - general - 2026-12-25 13:05:00 +0800
- 主任务: L24 48核组（8节点×6）生产mixed扩展
- 日志文件: logs/v20261225130500.txt
- 文件大小: 2085 bytes
- 关键内容: Job11898802 grid(6,1,1,8) solve7.484s/total14.406s/rel2.855e-9/it766；相对24CG solve10.263s快1.37×；round2 p1=0.900/mpi0.468/p2=1.938/clover0.602；p1随核组不降。
- 验证: Job11898802 DONE finite。
- 批次状态: in-progress
## 2026-12-25-pyqsw-qsw-phase1-span256 - general - 2026-12-25 13:10:00 +0800
- 主任务: phase1 x面span cap256 A/B
- 日志文件: logs/v20261225131000.txt
- 文件大小: 1268 bytes
- 关键内容: Job11899120 48CG round2 p1 0.900→0.643s(0.306ms/spawn)，solve7.484→7.081s(-5.4%)；数值一致。
- 验证: Job11899120 DONE finite rel2.855e-9。
- 批次状态: in-progress
## 2026-12-25-pyqsw-corr-atol-sweep - general - 2026-12-25 13:15:00 +0800
- 主任务: mixed corr_atol扫描
- 日志文件: logs/v20261225131500.txt
- 文件大小: 1677 bytes
- 关键内容: Job11899222 corr1.5e-5 solve9.627s/it738/rel2.831e-9；Job11899329 corr5e-5 solve9.116s/it690/rel3.504e-9（atol5e-9通过）。
- 验证: 两作业DONE。
- 批次状态: in-progress
## 2026-12-25-pyqsw-async-dma-phase1-neg - general - 2026-12-25 13:20:00 +0800
- 主任务: phase1异步DMA批量gather负结果
- 日志文件: logs/v20261225132000.txt
- 文件大小: 1570 bytes
- 关键内容: Job11899647 异步phase1 p1=0.647s(0.308ms/spawn)与同步0.643s持平；solve7.283s vs7.081s；已回退async代码。
- 验证: Job11899647 PASS rel2.855e-9；回退重建中。
- 批次状态: in-progress
## 2026-12-25-pyqsw-qsw-l24-48cg-corr5 - general - 2026-12-25 13:25:00 +0800
- 主任务: 48核组+CORR_ATOL=5e-5测试
- 日志文件: logs/v20261225132500.txt
- 文件大小: 1303 bytes
- 关键内容: Job11900138 solve6.450s/total11.879s/rel3.589e-9/it693；round2 dslash2.629(p1.550/mpi.413/p2 1.663)/clover.518/other.515。
- 验证: Job11900138 DONE finite PASS。
- 批次状态: in-progress
## 2026-12-25-pyqsw-clover-register-tiling - general - 2026-12-25 13:35:00 +0800
- 主任务: Clover apply寄存器分块优化
- 日志文件: logs/v20261225133500.txt
- 文件大小: 1514 bytes
- 关键内容: Job11900710 48CG+corr5 round2 msym_clover0.518→0.468s(-9.7%)，total3.662→3.600s；solve6.486s/rel3.589e-9/it693逐位一致。
- 验证: Job11900710 DONE finite。
- 批次状态: in-progress
## 2026-12-25-pyqsw-corr7-boundary - general - 2026-12-25 13:40:00 +0800
- 主任务: 48核组 CORR_ATOL=7e-5边界
- 日志文件: logs/v20261225134000.txt
- 文件大小: 1164 bytes
- 关键内容: Job11900975 solve6.402s/it685/rel4.018e-9（<5e-9余量1.24×）；仅比5e-5省8it；推荐5e-5。
- 验证: Job11900975 PASS finite。
- 批次状态: in-progress
## 2026-12-25-pyqsw-hop-unroll2 - general - 2026-12-25 13:50:00 +0800
- 主任务: hop循环unroll2 A/B
- 日志文件: logs/v20261225135000.txt
- 文件大小: 1082 bytes
- 关键内容: Job11901510 solve6.430s/round2 total3.589s vs3.600s，p2 1.660 vs1.662，残差3.589e-9/it693一致；收益噪声内，保留pragma。
- 验证: Job11901510 PASS finite。
- 批次状态: in-progress
## 2026-12-25-pyqsw-corr5-nsrc2-robust - general - 2026-12-25 13:55:00 +0800
- 主任务: 48CG corr5两源鲁棒性
- 日志文件: logs/v20261225135500.txt
- 文件大小: 1193 bytes
- 关键内容: Job11901861 nsrc2 solve12.912s/6.456s每源/rel3.589e-9/it670-693/total19.433s；两源PASS；12源外推total~83s vs门禁47.492s。
- 验证: Job11901861 DONE finite。
- 批次状态: in-progress
## 2026-12-25-pyqsw-l24-96cg-saturation - general - 2026-12-25 14:00:00 +0800
- 主任务: L24 96核组扩展饱和
- 日志文件: logs/v20261225140000.txt
- 文件大小: 1548 bytes
- 关键内容: Job11902071 16节点 solve5.995s/total10.070s/it683/rel3.351e-9；比48CG solve仅快7.6%；p1/other固定不降，p2降27%，clover降43%；48CG为最佳性价比，不再扩核组。
- 验证: Job11902071 DONE finite。
- 批次状态: in-progress
## 2026-12-25-pyqsw-norm-check-skip - general - 2026-12-25 14:05:00 +0800
- 主任务: vec2dot norm Allreduce周期化A/B
- 日志文件: logs/v20261225140500.txt
- 文件大小: 1435 bytes
- 关键内容: Job11902581 NCHK8 solve6.410s/it696/rel3.129e-9；round2 other0.489 vs0.515(-5%)、total3.553 vs3.600；收益小，默认保持1/PYQSW_NORM_CHECK opt-in。
- 验证: Job11902581 DONE finite PASS。
- 批次状态: in-progress
## 2026-12-25-pyqsw-mg-e8-convergence-80it - general - 2026-12-25 14:15:00 +0800
- 主任务: L24 E8 MG 80迭代收敛评估
- 日志文件: logs/v20261225141500.txt
- 文件大小: 1533 bytes
- 关键内容: Job11902970 单节点6 ranks：stencil11.8s、solve18.88s/80it、dirac_rel2.42e-3（conv0），coarse占64%；随机null粗空间弱，到1e-9需~400it不可行。
- 验证: Job11902970 DONE finite。
- 批次状态: in-progress
## 2026-12-25-pyqsw-dslash-clover-fusion - general - 2026-12-25 14:25:00 +0800
- 主任务: dslash phase2+Clover apply融合
- 日志文件: logs/v20261225142500.txt
- 文件大小: 1560 bytes
- 关键内容: Job11903742 48CG+corr5 solve6.248s(-3.7%)/it693/rel3.589e-9；round2 total3.484s、msym_clover0.464→0、p2 1.662→2.015、dslash+clover3.061→2.961。
- 验证: Job11903742 PASS finite逐位一致。
- 批次状态: in-progress
## 2026-12-25-pyqsw-fusion-24cg-validate - general - 2026-12-25 14:30:00 +0800
- 主任务: 融合路径24CG容量/数值验证
- 日志文件: logs/v20261225143000.txt
- 文件大小: 958 bytes
- 关键内容: Job11903946 24CG融合solve8.511s vs9.116s(-6.6%)、rel3.504e-9/it690逐位一致；LDM占用198144B/LDM池225024B通过。
- 验证: Job11903946 PASS finite。
- 批次状态: in-progress
## 2026-12-25-pyqsw-fusion-nchk8-combined - general - 2026-12-25 14:35:00 +0800
- 主任务: fusion+NCHK8组合测试
- 日志文件: logs/v20261225143500.txt
- 文件大小: 1065 bytes
- 关键内容: Job11904121 48CG+corr5融合路径+NCHK8 solve6.208s/total12.220/rel3.129e-9/it696；round2 3.424s。
- 验证: Job11904121 PASS finite。
- 批次状态: in-progress
## 2026-12-25-pyqsw-vec2dot-x-fusion-neg - general - 2026-12-25 14:50:00 +0800
- 主任务: vec2dot(r)+x update融合负结果
- 日志文件: logs/v20261225145000.txt
- 文件大小: 1281 bytes
- 关键内容: Job11905274 solve6.301s/other0.512 vs基线0.520/6.248s；spawn开销可忽略，已回退。
- 验证: Job11905274 PASS rel3.589e-9/it693一致；回退源码已上传待重建。
- 批次状态: in-progress
## 2026-12-25-pyqsw-phase1-time-gauge-cache - general - 2026-12-25 15:15:00 +0800
- 主任务: phase1 time high gauge缓存
- 日志文件: logs/v20261225151500.txt
- 文件大小: 1391 bytes
- 关键内容: Job11906597 48CG+corr5+fusion solve6.095s(-2.4%)/it693/rel3.589e-9；p1 0.548→0.484s，round2 3.368s。
- 验证: Job11906597 PASS finite逐位一致。
- 批次状态: in-progress
## 2026-12-25-pyqsw-tgc-nchk8-best - general - 2026-12-25 15:20:00 +0800
- 主任务: TGC+fusion+NCHK8组合最佳
- 日志文件: logs/v20261225152000.txt
- 文件大小: 899 bytes
- 关键内容: Job11906806 solve6.014s/total12.677s/rel3.129e-9/it696；round2 3.317s。
- 验证: Job11906806 PASS finite。
- 批次状态: in-progress
## 2026-12-25-pyqsw-tgc-24cg-validate - general - 2026-12-25 15:25:00 +0800
- 主任务: TGC 24CG验证
- 日志文件: logs/v20261225152500.txt
- 文件大小: 828 bytes
- 关键内容: Job11906976 24CG solve8.375s vs8.511(-1.6%)/rel3.504e-9/it690逐位一致。
- 验证: Job11906976 PASS finite。
- 批次状态: in-progress
## 2026-12-25-pyqsw-v8-vecdot-simd - general - 2026-12-25 15:40:00 +0800
- 主任务: v8 vec/dot floatv8 SIMD化
- 日志文件: logs/v20261225154000.txt
- 文件大小: 1353 bytes
- 关键内容: Job11907761小格点3RHS PASS（diff6.66e-12）；Job11907907 24CG 2it profile vecdot0.133/2it、dslash0.072、clover0.011，仍以vecdot为主，v8保持opt-in。
- 验证: 小格点PASS；L24 maxiter2状态3为预期fail-closed。
- 批次状态: in-progress
## 2026-12-25-pyqsw-v8-vecdot-lowreg - general - 2026-12-25 15:50:00 +0800
- 主任务: v8 vec_run低寄存器重写
- 日志文件: logs/v20261225155000.txt
- 文件大小: 1040 bytes
- 关键内容: Job11908613小格点PASS diff6.198e-12；Job11908680 L24 24CG 2it vecdot0.133→0.126(-5%)、total0.340s。
- 验证: 小格点PASS，L24 profile status0。
- 批次状态: in-progress
## 2026-12-25-pyqsw-l24-48cg-12src-production - general - 2026-12-25 16:00:00 +0800
- 主任务: L24 48CG 12源生产门禁实测
- 日志文件: logs/v20261225160000.txt
- 文件大小: 1389 bytes
- 关键内容: Job11909032 solve78.533s(6.544s/源)/total84.990s/rel4.461e-9/it638-1073/finite=True；对门禁47.492s为1.79×；12源全部fail-closed通过。
- 验证: Job11909032 DONE。
- 批次状态: in-progress
## 2026-12-25-pyqsw-tol-swap-neg - general - 2026-12-25 16:05:00 +0800
- 主任务: 容差互换负结果
- 日志文件: logs/v20261225160500.txt
- 文件大小: 761 bytes
- 关键内容: Job11909380 first5e-5/corr1e-4 solve6.719s/it724 vs first1e-4/corr5e-5 solve6.095/693；更慢，保持原设置。
- 验证: Job11909380 PASS rel2.749e-9。
- 批次状态: in-progress
## 2026-12-25-pyqsw-funroll-loops - general - 2026-12-25 16:15:00 +0800
- 主任务: slave -funroll-loops编译选项A/B
- 日志文件: logs/v20261225161500.txt
- 文件大小: 911 bytes
- 关键内容: Job11909852 solve6.088s/round23.355s/other0.482 vs0.513；数值逐位一致，保留。
- 验证: Job11909852 PASS finite。
- 批次状态: in-progress
## 2026-12-25-pyqsw-tol-f15c30 - general - 2026-12-25 18:35:00 +0800
- 主任务: first1.5e-4/corr3e-5容差A/B（负/中性）
- 日志文件: logs/v20261225183500.txt
- 文件大小: 884 bytes
- 关键内容: Job11918127 solve6.164s/round2470it/rel4.680e-9边缘；不如first1e-4/corr5e-5（6.088s/451it/3.589e-9），不采用。
- 验证: Job11918127 PASS finite。
- 批次状态: in-progress
## 2026-12-25-pyqsw-mg-null-builder-and-porting-directive - general - 2026-12-25 19:00:00 +0800
- 主任务: MG inverse-iteration null初测与逐功能移植/L8比对新指令
- 日志文件: logs/v20261225190000.txt
- 文件大小: 1488 bytes
- 关键内容: Job11918797 E4/nv1 null builder MG20it rel1.737e-2；用户要求按cuda-qcu/pyqcd逐一功能移植并在L8用kupl/torch数值比对；任务书新增总纲与MG逐组件审计清单。
- 验证: Job11918797 DONE finite；phase1草稿已回退。
- 批次状态: in-progress
## 2026-12-25-pyqsw-l8-mg-ortho-restrict-prolong-diff - general - 2026-12-25 18:55:00 +0800
- 主任务: L8 MG local_ortho/restrict/prolong逐功能数值比对
- 日志文件: logs/v20261225185500.txt
- 文件大小: 2027 bytes
- 关键内容: Job11919377 vs pyqcu.torch L8 c64：ortho/coarse/prol norms/projections一致到c64舍入(~1e-7相对)，Gram7.15e-7 vs8.35e-7，PASS。
- 验证: Job11919377 DONE。
- 批次状态: in-progress
- `v20261225190500.txt` — L8 宽 33-point 粗网格算子 `applyMultigridCoarseDslashWideQsw` 对比 torch `apply_stencil`：norm 2.3973340996e+02 vs 2.3973340943e+02 (rel 2.2e-9)，投影差 ~1.7e-7，Job 11919622，PASS。
- `v20261225191000.txt` — L8 c128 `applyMultigridLocalOrthogonalizeQsw`/`RestrictQsw`/`ProLongQsw` 对比 torch 参考：norm/proj 在 12 位打印精度一致，Gram maxerr 1.554e-15，Job 11919927，PASS。
- `v20261225191500.txt` — L8 基础粗 dslash `applyMultigridCoarseDslashQsw` 对比 torch `apply_stencil(hop_nn, diag=0, sit, v)`：norm 1.2410844220e+02 vs 1.2410844197e+02 (rel 1.8e-9)，Job 11920090，PASS。
- `v20261225192000.txt` — L8 粗层 BiCGStab `applyMultigridACoarseSolveQsw` 对比 CUDA 同算法参考：it=4 一致，解范数相对差 1.64e-8，AX 1.91e-8，Job 11920312，PASS。
- `v20261225193000.txt` — L8 null-vector 构建器+tagged 33-run stencil builder 干净环境比对：精确 Galerkin P^H S P 相对差 3.93e-7，NULL_GRAM 7.153e-7；发现并清理远程残留 PYQSW_MG_NULL_SMOOTH=10 等环境变量（曾致 12% 假差异）；builder 内 atol=nv_tol 对齐补丁。
- `v20261225193500.txt` — L8 MG 全链路：builder atol=nv_tol 补丁验证（argv atol=1e-12 结果与1e-2逐位一致），wide FGMRES 5it true_rel7.555e-7 与 BiCG 差1.016e-6，Job 11921320，PASS。
- `v20261225194000.txt` — L8 c128 MG 全链路 PASS：NULL Gram 1.998e-15，Galerkin 相对差 1.048e-12，FGMRES 7it true_rel2.973e-9，Job 11921498。
- `v20261225194500.txt` — L8 MG 收敛对比（mass-0.277/csw1.1609/反周期）：BiCG 8it/rel1.55e-7；FGMRES 4it/rel1.40e-7 (E4/E8,p2q2)，Job 11921577，PASS。
- `v20261225195000.txt` — L8 `applyMultigridPhysicalProlongQsw`/`RestrictQsw` 对比 CUDA 公式参考：c64 norm rel≤8.3e-8、adj 9.5e-7 vs1.4e-6；c128 打印精度一致、adj 1.776e-15，Job 11922699，PASS。
- `v20261225200500.txt` — 发现并修复 wide MG FGMRES 用 MATPC 算子/粗 stencil 为 S 的错配（新增 wide_mg_* S-basis 路径）；重写 ortho kernel 为单列 LDM 流式支持 E20/4^4 block；核对 CUDA best_mg 配置 mu_pre0/mu_post20/coarse8。
- `v20261225204000.txt` — PyQCD/PyQSW einsum 本地 278/278 逐 API 数值一致（specialize_enabled 缺省差异已记）；SW 两 screen SSH 20:12 被重置、旧凭据重连 Permission denied，远端验证受阻待用户恢复。
- `v20261225204500.txt` — 本地 C harness 验证流式 ortho（c128 Gram 1.332e-15，in-place maxdiff0）；37 本地测试/形式/Sphinx 检查通过；SW 远端复测待 screen 恢复。
- `v20261225205500.txt` — 离线准备 Wilson/Laplacian/Stout/Clover L8 对拍脚本与 torch-qcu 参考摘要，待 SW screen 恢复后运行。
- `v20261225211000.txt` — SW screen 恢复（top 退出），L8 E20/block4 S-basis 全链路 PASS：GAL 4.783e-8，FGMRES CUDA配置1it true_rel1.66e-7；Job11926114。
- `v20261225212000.txt` — L8 Wilson/Laplacian/Stout/Clover 核心算子 vs torch-qcu PASS（c128 打印精度一致，c64 ~1e-8）；null builder 内层残差门与 CUDA 差异修复(g_mg_null_relax)。
- `v20261225213000.txt` — L24 S-basis E4/block4/nv3 Job11931007：null74.37s/stencil4.05s，FGMRES20it true_rel5.953e-5 solve11.69s（post9.63/coarse0.955），total108.2s；粗层成本大降，待tune/mixed MG。
- `v20261225213500.txt` — L24 MG sweep Job11931336：BiCG 200it/rel1.016e-4/7.37s；MG mu0_20 10it/rel6.005e-4/5.93s，mu4_20 4.41e-4/6.79s；开发 compact2/fused S matvec 优化并重编。
- `v20261225215000.txt` — L24 compact2 S-matvec：数值与原路径一致，post/S 22.9→17.3ms(-24%)，但每调用重打包4.3s致变慢；新增 QswWideMgCache+TGC 缓存并重编。
- `v20261225220500.txt` — L24 compact2/TGC 缓存复测：S matvec -21.5% (mu0_20 4.65s/mu4_20 5.33s)，首次打包4.1s已缓存；混合 fine64/c128 MG 实现并重编中。
- 追加: mixed MG L8 首测 st=3 定位为外层 c128 误用 c64 sm 指针；已修复（仅 !mix64 设置外层 sm），重编验证中。
- `v20261225222000.txt` — L8 mixed fine64/c128 MG PASS (Job11934314 its1 true_rel1.244e-7 s0.119)。
- `v20261225223000.txt` — L8 E扫描全达c64底噪；L24 24CG Job11934624：null22.67s/stencil1.30s，c64 MG 10it solve2.7s(6CG 4.65s的1.72×)；cache_g6114保存。
- `v20261225223200.txt` — L24 6CG mu_post 扫描 Job11934849：post2/4/6/10/15/20 10it solve(含首打包)/rel 对应 5.65(纯1.6)/1.88/2.23/2.91/3.98/4.63s 与 1.31e-2/6.12e-3/4.00e-3/2.06e-3/1.04e-3/6.01e-4；post4 效率高，待长跑验证尾部。
- `v20261225223800.txt` — L24 6CG 混合长跑 Job11935228：post4/6/20 在 max80 分别为 rel2.591e-5(20.51s)/3.870e-6(21.99s)/4.358e-9(61it,31.52s conv1)；post20 达标。
- `v20261225224200.txt` — L24 24CG 混合长跑 Job11935439：60it conv1 rel4.663e-9 solve11.180s（post7.610/coarse1.572/mat0.569/pre0.307/ortho0.207/prolong0.206）；监控器续派 b9jffxpmd。
- `v20261225230500.txt` — 模式3融合S+L8批量null验证；24CG E4全量 Job11937324 solve10.888s/post7.200/null24.42；48CG Job11937536 solve7.493s/total31.814s，profile post5.103/coarse1.175；MR融合实现已入代码。
- `v20261225232000.txt` — MR步融合无显著收益（48CG solve7.591s post5.296 vs 5.103）；发现CUDA空向量求解器为未预处理S并实现null_schur_solve_round_c64；监控续派b1fn0fuah。
- `v20261225232500.txt` — CUDA对齐奇偶Schur融合null验证：L8通过；24CG E4 null24.559s(stencil1.328) solve10.869/59it rel5.523e-9 total47.44；outer仅-1，null慢8%。
- `v20261225233400.txt` — 48CG post10/12/20长扫(post20 61it7.493s最优)；4源mixed BiCGStab Job11939066 per_src6.014s(无明显batch收益)；实现batch S fusion+wide batch FGMRES驱动待构建验证。
- `v20261226000100.txt` — L8批量MG与单源逐位一致(maxdiff0,its1/1)；修复batch粗RHS覆盖bug；48CG 4源batch Job11940836 per_src6.312s(单源1.19×)，profile post16.086/coarse等5.49/mat1.89；汇编确认hop全标量无SIMD。
- `v20261226001000.txt` — 48CG S阶段剖析 Job11941374: post0.868中p2=0.545(63%)/p1=0.123/mpi=0.105；接入floatv8 8-RHS v8 S+MR路径待构建验证。
- `v20261226001600.txt` — v8 SIMD 8-RHS批量MG构建+L8验证 Job11942022(its1/1,true_rel1.316e-7,maxdiff8.04e-8)；48CG B=8 Job11942025已提交；监控续派bvezz7svs。
- `v20261226002200.txt` — 48CG v8 B8 Job11942025: per_src4.750s(单源1.58×)，profile pre1.667/restrict+coarse12.265/post16.548/mat3.909；实现批量粗层replicated allgather+lockstep BiCGStab待验证。
- `v20261226003000.txt` — L8批量粗层通过(maxdiff8.12e-8)；48CG B8+批量粗层 Job11942562 per_src3.831s(solve30.65s,total43.75s)，coarse等12.27→4.97s；转换循环局部性优化待构建。
- `v20261226003500.txt` — 转换循环ii外层反退化(solve30.65→31.20s,per_src3.901)；实现v8 phase2融合Clover(mode1/3,LDM210176B@48CG span96)，构建待测。
- `v20261226004200.txt` — v8融合Clover S退化(post16.53→18.65,solve31.20→33.57)因tile不均衡；实现v8 phase2 hybrid均衡+PYQSW_V8_FUSE开关+回退部分转换循环，构建中。
- `v20261226004600.txt` — v8 hybrid未融合 48CG B8 Job11943579 per_src3.714s(solve29.709s,total43.131,单源2.02×)，profile post16.076/coarse5.007/pre1.574/mat3.899；L8通过；融合+hybrid测试中。
- `v20261226004800.txt` — v8 fused+hybrid仍慢(post18.156 vs16.076,per_src3.955)；当前最佳48CG B8未融合+hybrid+批量粗层 Job11943579 solve29.709/per_src3.714；监控续派b9br74ryu。
- `v20261226005600.txt` — 48CG B8 v8剖析 Job11944342(10outer): post2.621s分解 v8mpi0.712(27%)/v8p2 0.937(35%)/v8clov0.285/p1 0.270/dotvec0.417；实现v8 MR更新融合内核构建中。
- `v20261226010600.txt` — v8 MR融合 Job11944765 solve29.676s/per_src3.709s post15.880(-0.2s)；62outer剖析 v8p2=5.738/v8mpi=4.364/v8clov=1.723/v8p1=1.716/dotvec2.339；本轮收尾。
- `v20261226011800.txt` — v8全z自身源复用成功 Job11945263 solve29.106s/per_src3.638s/total41.785s（v8p2 5.738→5.139,post15.887→15.287）；L8通过maxdiff8.12e-8；监控续派b3jmba578。
- `v20261226012700.txt` — 粗层邻居索引表缓存 Job11945802 solve28.576s/per_src3.572s/total42.282s(restrict4.418,-0.57s)；L8通过maxdiff8.12e-8。
- `v20261226013400.txt` — v8 phase1 TGC尝试 Job11946302失败已回退重建；恢复最优版本(solve28.576s/per_src3.572s)。
- `v20261226014800.txt` — 粗层matvec原生float Job11946997 solve28.443s/per_src3.555s/total42.242s；L8 maxdiff8.61e-8；监控续派b1gd28uag。
- `v20261226022500.txt` — v8 Clover融合dot2验证：L8通过maxdiff8.61e-8；48CG Job11947522/11947867 solve28.89-29.02s（逐位一致）；同二进制A/B PYQSW_V8_DOT=0 Job11948409 solve29.429s，融合dot净收益-0.54s；restrict 4.40→5.40为重编布局效应待查；耗时细分（LIME2.96/Stout1.12/Clover1.25/cache0.79/检查6.48s）；监控续派b133spkiu。
- `v20261226023500.txt` — v8 halo半旋量压缩成功：4-rank replica Job11948998 reldiff3.16e-10、L8通过、48CG Job11949209 solve25.564s/per_src3.195s（首次达3.231s门禁）/total38.607s；v8mpi4.372→2.211/v8p11.674→1.311/v8p25.208→4.888/post14.877→11.908；12源total仍需12-lane与null/setup压缩。
- `v20261226024800.txt` — fresh null/stencil A/B：nv1 null1.56s但outer80未达tol；nv2 null7.73s/stencil0.76 outer70-71 solve28.76s；nv3 tol0.1 null5.64s同样70-71；保持nv3/1e-2。
- `v20261226025800.txt` — v8批量restrict/prolong（8RHS共享null、去unpack/pack与16scalar spawn）：L8通过maxdiff8.61e-8、4-rank MPI reldiff3.455e-10、48CG Job11950515 solve22.137s/per_src2.767s/total34.912s；txr0.285/coarse1.859/txp0.040；post12.128/mat3.874。
- `v20261226032500.txt` — host分块转换+coarse rho融合+从核v8转换内核：L8 Job11951881通过maxdiff8.60e-8；48CG Job11951941 solve19.365s/per_src2.421s/total33.338s；pre0.232/mat2.769/post11.900；v8dot1.016/v8mr1.322/v8vec0.080；coarse1.85非allreduce主导。
- `v20261226033300.txt` — v8批量null builder：L8 Job11952229通过maxdiff8.61e-8；fresh 48CG scalar Job11952314 null16.168s/solve19.260s/per2.407s/total49.500s vs v8 null Job11952454 null11.955s(-26%)/solve19.387s/per2.423s/total46.021s（同迭代同质量残差）；不含检查约39.5s。
- `v20261226034500.txt` — coarse邻居点对点交换 Job11952959 solve19.022s/per2.378s/total33.287s，iter/residual逐位一致；coarse1.846→1.342s(-27%)；null代数rnorm/half-z源复用/coarse系数流式循环构建中。
- `v20261226035500.txt` — half-z源复用(v8p2 4.893→4.815,逐位一致)/coarse系数流式matvec(1.336→1.222)/nu_pre=1最佳Job11953643 solve18.382s/per_src2.298s/total31.588s(its全59)；nu_pre=2 Job11953723 solve18.469s(略差)；12源8+4全协议仍约52.9s>47.492。
- `v20261226040500.txt` — 最终验证：4-rank Job11953806 reldiff3.455e-10、L8 Job11953841通过maxdiff8.606e-8；fresh全协议8源 Job11953875（nu_pre=1+null代数rnorm）null11.712s/stencil0.770s/solve18.743s/per2.343s/total46.184s（含检查6.48与save1.17；生产式≈38.535s）；12源8+4估算≈53.0s>47.492缺口5.5s。
- `v20261226041000.txt` — nu_pre=1下nu_post扫描：post20 18.382s/59it、post24 18.112s/50-51it、post28 Job11954272 **17.572s/per_src2.197s/total30.185s/45it(新最佳缓存)**、post32 18.267s/40-43it（变慢）；12源估算≈50.9s。
- `v20261226043500.txt` — time-face棋盘子集打包(Gt=2 4-rank Job11955123 reldiff3.455e-10；batch8 solve18.656/batch4 16.324)；**L24 12源 fresh全协议门禁 Job11955629：null4.337/stencil0.778/solve_total34.667s/per_src2.889s≤3.231/prod_total_s46.433s≤47.492（raw含校验10.145s=56.577s），12源全收敛true_rel1.493e-9..4.960e-9 达标**；E8/post扫描/tol0.1 A/B记录。
- `v20261226044500.txt` — 门禁后调参 MG_RESTART=20：batch8 Job11956154 its全48 solve18.099s/per2.262s（vs restart10 18.656）；batch4 Job11956237 solve15.598s；12源8+4 solve≈33.697s/per2.808s/fresh总耗≈45.46s（余量~2.0s）。
- `v20261226045000.txt` — 门禁后L32 64核组(16节点×4, grid(8,1,1,8))首次批量MG Job11956595：null7.808s/stencil1.216s，12源全收敛its 66/69 true_rel1.359e-9..5.241e-9，solve_total76.860s/per_src6.405s/check12.144s/prod_total96.594s；验证所有v8优化在64rank/L32体积可用；L32单节点6核组B7与L48 B6待做。
- `v20261226050000.txt` — coarse邻居交换泛化（扫描nb_off推导实际对端rank，支持任意局部coarse维度/切分）；4-rank Job11957161(本地coarse Xc2/Tc2) reldiff3.455e-10逐位一致，L24 Job11957235逐位一致solve18.133s；支持L32 grid(8,1,1,4)/L48 grid(6,1,1,12)粗层稀疏交换，L48 72CG适配评估未提交。
- `v20261226050500.txt` — torch-qsw同步增量：torch_backend新增mr_torch（对齐pyqcu.torch.solver.mr；本地torch良态复算子真残差相对8.79e-13）；docs同步矩阵更新。
- `v20261226051000.txt` — torch-qsw同步增量：torch_backend新增fgmres_torch（对齐pyqcu.torch.solver.fgmres；本地torch复算子真残差7.42e-12/预条件5.92e-12；新增test_fgmres_torch_reference，本地39 tests通过）；docs同步矩阵更新。
- `v20261226051500.txt` — torch-qsw同步增量：torch_backend新增cacg_torch/multishift_cg_torch/multishift_cg_true_residuals_torch；本地torch CACG rel3.13e-15、multishift真残差2.45e-11/6.99e-11/7.86e-11；新增test_cacg_and_multishift_torch_reference，本地40 tests通过。
- `v20261226052000.txt` — torch-qsw同步增量：新增bistabcg_torch/bistabcg_history_torch/solve_two_stage_torch；本地torch冒烟BiCGStab rel2.29e-12、history len13、two-stage final rel8.78e-11；新增test_bistabcg_and_two_stage_torch_reference，本地41 tests通过。
- `v20261226052500.txt` — torch-qsw同步增量：torch_backend新增tr_lanczos_torch（厚重启Hermitian Lanczos/Wu-Simon重启/atol零模下界；本地torch 24维本征值差3.7e-15、周期4^3 Laplacian零模1.3e-15/第一激发2.0；新增test_tr_lanczos_torch_reference，本地42 tests通过）；更正v052000行数笔误（当时1107行，现1255行）。
- `v20261226053000.txt` — torch-qsw同步增量：torch_backend新增ca_gcr_torch（块GCR/右预条件/幂基两次MGS/复数Gram降秩重试/真残差统计；本地torch 24维复算子真残差相对9.44e-13/6块24方向；新增test_ca_gcr_torch_reference，本地43 tests通过）。
- `v20261226053500.txt` — torch-qsw同步增量：torch_backend新增mixed_bistabcg_torch（sloppy c64分块+高精度真残差刷新/handover/breakdown回退；本地torch 24维复算子独立真残差相对1.41e-11/12it/2refreshes；新增test_mixed_bistabcg_torch_reference，本地44 tests通过）。
- `v20261226054000.txt` — torch-qsw同步增量：torch_backend新增block_vdot_torch/block_bicgstab_torch（block/diagonal变体、SVD降秩、锁定/残差替换/零RHS修复；本地torch 4 RHS HPD真残差≤9.8e-11 block及≤4.7e-11 diagonal；新增test_block_bicgstab_torch_reference，本地45 tests通过）。
- `v20261226054500.txt` — torch-qsw同步增量：新增batch_vdot_torch/batch_norm2_torch/_batched_bicgstab_torch/mixed_bistabcg_batch_torch（活跃块chunk/handover/高精度回退/报告；本地torch 4 RHS真残差相对≤7.9e-11/零RHS正确标注zero_or_initial；新增test_mixed_bistabcg_batch_torch_reference，本地46 tests通过）；监控重派bmbj9h8ry。
- `v20261226055000.txt` — torch-qsw同步增量：新增local_orthogonalize_torch/restrict_torch/prolong_torch/批量版本/block_norm_many_torch与MixedPrecisionVCycle_torch/LegacyCyclePreconditioner_torch（冒烟：块正交2.2e-16、restrict/prolong≤9.3e-8/4.8e-8、batch一致、恒等V-cycle误差0；新增test_mg_tools_and_mixed_vcycle_torch_reference，本地47 tests通过）。
- `v20261226055500.txt` — torch-qsw同步增量：新增laplacian_eigenpairs_torch/plain Lanczos辅助（4³色Laplacian最低4对[0,0,0,2]真残差≤5.6e-15/正交3.8e-15、highest12、反周期x 0.5857864376；默认atol1e-8；新增test_laplacian_eigenpairs_torch_reference，本地48 tests通过）。
- `v20261226060000.txt` — torch-qsw同步增量：新增Eexyzt_exyzt2Exyzt_torch与单rank wuppertal_smear_torch（U=I常量场保持7.8e-15、随机相位与显式参考一致、dtype错误拒绝；新增test_wuppertal_and_onsite_einsum_torch_reference，本地49 tests通过）。
- `v20261226060500.txt` — torch-qsw同步增量：新增vdot_torch/vdot_many_torch/norm_torch/norm_many_torch/PAIRS/SIGN/apply_stencil_torch（33点粗算子单源误差0/批量差2.9e-6；新增test_linalg_and_stencil_torch_reference，本地50 tests通过）。
- `v20261226061000.txt` — torch-qsw同步增量：新增build_stencil_torch（33点Galerkin stencil构建器/快速probe；2色粗2⁴细4⁴对restrict(matvec(prolong))相对误差4.9e-16、extent1拒绝；新增test_build_stencil_torch_reference，本地51 tests通过）。
- `v20261226061500.txt` — torch-qsw同步增量：新增give_null_vecs_torch（逐列v-A^-1Av/可选正交/normalize/custom回调/verbose诊断；dof2 c64 Gram对角1/非对角5.6e-9；新增test_give_null_vecs_torch_reference，本地52 tests通过）。
- `v20261226062000.txt` — torch-qsw同步增量：新增Gell-Mann/generate_gauge_field_torch/check_su3_torch（c64/c128通过SU3检查、同种子逐位可复现、不同种子差0.59、扰动拒绝；新增test_gauge_field_generator_torch_reference，本地53 tests通过）。
- `v20261226062500.txt` — torch-qsw同步增量：新增point/wall/volume/z2/momentum/fermion_source_torch（范数/相位/Z2可复现/dispatch一致；新增test_lattice_sources_torch_reference，本地54 tests通过）。
- `v20261226063000.txt` — B6容量复核：225024B LDM池下L48单节点grid(3,1,1,2) Clover make direct_out需188544B(c128)/94272B(c64)≤225024B，可避开clover_ext OOM；待SW单节点6CG job验证；B7非均匀local dims仍待代码。
- `v20261226063500.txt` — torch-qsw更正：_gell_mann_torch改为complex64常量构造再转dtype（对齐上游c64/c128），Hermitian/迹误差0，54 tests通过。
- `v20261226064000.txt` — torch_backend顶部docstring同步；上传L48 B6 setup-only probe并提交SW单节点6CG Job11959654(grid(3,1,1,2),Hte25,direct_out)LIME+Stout+Clover逆校验，结果待记录；本地54 tests通过。
- `v20261226064500.txt` — B6验证通过 Job11959654：L48单节点6CG grid(3,1,1,2) local(16,48,48,48) c128真实LIME，load116.6-119.0s/stout23.9-26.4s/clover p0 20.43-20.46s p1 20.25-20.44s，抽样M*M^-1-I≤7.77e-16，finite，total249.8-250.0s，direct_out(188544B≤225024B)无OOM，B6关闭。
- `v20261226065500.txt` — torch-qsw同步增量：make_clover/add_I/cut_I/inverse/give_clover上游参数兼容+give_clover_ee/oo_torch+stout_smear_full_torch；新增test_clover_stout_api_parity_torch_reference，本地55 tests通过。
- `v20261226070000.txt` — torch-qsw同步增量：新增build_stencil_mt_torch（单rank顺序参考；与build_stencil_torch逐位一致；测试扩展至55 tests通过）。
- `v20261226071500.txt` — torch-qsw同步增量：新增_bistabcg_batch_torch/give_null_vecs_mt_torch（顺序+批量分块逆迭代近零空间；dof2 c64列norm=1；新增test_give_null_vecs_mt_torch_reference，本地56 tests通过）。
- `v20261226072000.txt` — torch-qsw同步增量：新增gamma_torch/gamma5_torch/gamma_gamma_torch（gamma5²=I/厄米/六乘积验证；新增test_gamma_constants_torch_reference，本地57 tests通过）。
- `v20261226073000.txt` — torch-qsw同步增量：新增normalize_boundary_phase_torch/give_wilson_torch/give_wilson_eo/oe_torch（eo/oe与full投影逐位一致，with_I关系与边相位冲突检查；新增test_wilson_hopping_api_torch_reference，本地58 tests通过）。
- `v20261226074000.txt` — torch-qsw同步增量：新增give_hopping_plus/minus_torch（四方向收缩=Wilson hopping差≤2.4e-7；U_head面一致；新增test_hopping_matrices_torch_reference，本地59 tests通过）。
- `v20261226075000.txt` — torch-qsw同步增量：新增_eo_mask_torch/give_wilson_plus_torch/give_wilson_minus_torch（四方向求和=Wilson hopping≤2.4e-7、face一致、parity mask一致；测试扩展，本地59 tests通过）。
- `v20261226080000.txt` — torch-qsw同步增量：新增SittingTorch（I+Clover matvec/batch/支持宇称扇区及逆；matvec误差0、batch差3e-8、逆残差≤3.6e-7；新增test_sitting_torch_reference，本地60 tests通过）。
- `v20261226081500.txt` — torch-qsw同步增量：新增oooxyzt2poooxyzt/poooxyzt2oooxyzt_torch布局转换（往返精确、out复用、mask一致、报错校验；新增test_parity_layout_torch_reference，本地61 tests通过）。
- `v20261226083000.txt` — torch-qsw同步增量：新增HoppingTorch类（M_plus/minus与宇称列表/matvec/batch/eo/oe/parity_only；matvec差2.4e-7、batch差2.7e-7、eo/oe一致；新增test_hopping_torch_reference，本地62 tests通过）。
- `v20261226084500.txt` — torch-qsw同步增量：新增OperatorTorch细格点算子类（canonical/flat matvec、batch、eo/oe/ee/oo及逆、Schur辅助、matvec_all；全部一致性验证；新增test_operator_torch_reference，本地63 tests通过）。
- `v20261226090000.txt` — torch-qsw覆盖快照与sync表更新（63 tests；列明已覆盖solver/tools/dslash单rank类与剩余分布式/Legacy-Strict/接口适配缺口）。
- `v20261226091500.txt` — 监控器bhynw300m到期重派bcdf4m29y(100s)；screens Attached/PID35685存活/队列空/63 tests。
- `v20261226093000.txt` — torch-qsw同步增量：新增ResidualScope/LatticeGeometry/BackendCapabilities镜像与TorchLinearOperator适配器（full/schur/apply/adjoint/diagonal/capability；64 tests通过）。
- `v20261226094500.txt` — torch-qsw同步增量：新增HDF5存取与HierarchicalTensor/Cache/offload/reload（往返与层级切换验证；新增test_hierarchical_cache_and_h5_torch_reference，本地65 tests通过）。
- `v20261226100000.txt` — torch-qsw同步增量：新增apply_strict_links_torch/strict_galerkin_memory(+colored)_model_torch（链接应用差0、内存字段验证；新增test_strict_galerkin_links_and_models_torch_reference，本地66 tests通过）。
- `v20261226101500.txt` — torch-qsw同步增量：新增StrictGalerkinResultTorch（assets/apply_raw/preconditioned/MATPC/cache_payload；验证一致；新增test_strict_galerkin_result_torch_reference，本地67 tests通过）。
- `v20261226103000.txt` — torch-qsw同步增量：新增build_strict_galerkin_torch单rank构建器（Galerkin关系相对误差4.0e-16/support leakage0/错误路径；新增test_build_strict_galerkin_torch_reference，本地68 tests通过）。
- `v20261226104500.txt` — torch-qsw同步增量：新增build_strict_galerkin_colored_torch（与site-batch blocks/apply_raw一致、cols8/calls8、预算/参数错误；新增test_build_strict_galerkin_colored_torch_reference，本地69 tests通过）。
- `v20261226110000.txt` — torch-qsw同步增量：新增SolveStatus/CGOperator/SolverControl/BiCGStabControl/CGControl/SolveResult与TorchBiCGStabDriver/TorchCGDriver（BiCGStab7it/CG16it/热启动0it；新增test_krylov_drivers_torch_reference，本地70 tests通过）。
- `v20261226111500.txt` — 修正docs/en|zh/synchronization.md顶部行数4415→5821并补覆盖清单。
- `v20261226113000.txt` — 监控器bcdf4m29y到期重派beayumqoj(100s)；screens Attached/PID35685存活/队列空/70 tests。
- `v20261226114500.txt` — torch-qsw阶段检查点（5821行/70 tests/关键提交链/剩余缺口与B6状态）。
- `v20261226120000.txt` — 监控器beayumqoj到期重派btrx6e8uq(100s)；screens Attached/PID35685存活/队列空/70 tests。
- `v20261226123000.txt` — torch-qsw同步增量：新增FGMRESControl镜像与restart校验测试，70 tests通过。
- `v20261226130000.txt` — 监控器btrx6e8uq到期重派b9gzs3nub(100s)；screens Attached/PID35685存活/队列空/70 tests。
- `v20261226131500.txt` — torch-qsw同步增量：新增MRHSControl API镜像与校验测试（70 tests通过）。
- `v20261226133000.txt` — torch-qsw同步增量：新增Coarsen/MR/Cycle/Strict/Legacy multigrid配置镜像与测试，71 tests通过。
- `v20261226140000.txt` — 监控器b9gzs3nub到期重派bb8mjwaxs(100s)；screens Attached/PID35685存活/队列空/71 tests。
- `v20261226143000.txt` — 监控器bb8mjwaxs到期重派b6sf6puo7(100s)；screens Attached/PID35685存活/队列空/71 tests。
- `v20261226150000.txt` — 监控器b6sf6puo7到期重派bbvjxstkk(100s)；screens Attached/PID35685存活/队列空/71 tests。
- `v20261226153000.txt` — 监控器bbvjxstkk到期重派bp1puw88a(100s)；screens Attached/PID35685存活/队列空/71 tests。
- `v20261226160000.txt` — 监控器bp1puw88a到期重派bprtnce7u(100s)；screens Attached/PID35685存活/队列空/71 tests。
- 新任务书 `logs/v20261226.txt` — 承接 `logs/v20261225.txt`；未对齐项 L8/L16 快速迭代对齐、优化方案汇总、Strict-MG 等弃用项 N/A、监控更新 bu865h3tn/PID2070。
- `v20261226163000.txt` — 建立新任务书 logs/v20261226.txt；L8/L16 未对齐项对齐计划、优化方案汇总、Strict-MG 弃用/N/A、docs/skills/code comments 同步；监控更新 bu865h3tn+独立守护PID2070（旧35685退出）。
- `v20261226164500.txt` — L8/L16 torch-qsw上游直接差分首轮（L8 76/76、L16 9/9 PASS；harness data/tmp/align_l8_torch_diff.py）；stab2本地tag注释格式修正（远端待授权）；文档/任务书/skills同步，71 tests。
- `v20261226170000.txt` — L8/L16扩展直接差分 L8 96/96（原76+extra20）+L16 9/9 PASS；新增_vdot_compat对齐上游复数显式求和；null_mt用良态算子；71 tests通过；docs/skills/任务书同步。
- `v20261226171500.txt` — SW L8 A1 Job11975654（普通Clover BiCGStab multi-RHS c128/c64 vs单解 maxdiff0，true_rel 3.085e-9/2.116e-7，finite）；torch-qsw OperatorTorch parity/LinearOperator字段全一致；总计L8 96/96+L16 9/9；71 tests通过。
- `v20261226173000.txt` — SW L8 A1 mixed Job11976037：plain its9/58.9ms/rel3.728e-9；mixed its11/119.2ms/rel1.228e-10，vs plain maxdiff5.385e-8/reldiff4.857e-9，finite；小体积cast开销慢于plain；71 tests。
- `v20261226174500.txt` — 监控器bu865h3tn到期重派bukowgh0v(100s，任务书logs/v20261226.txt)；PID2070存活/队列空/71 tests。
- `v20261226180000.txt` — SW L16 A1 single-rank Job11976258：B2 rhs_tile1/2 vs单解 maxdiff0；c128 its10 rel4.041e-9/1.53s；c64 its7 rel2.809e-7/0.806s；finite；71 tests。
- `v20261226181500.txt` — SW L16 A1 multi-rank 2/4 rank Job11976544/11976640：B2 c128/c64 rhs_tile1/2 与逐源单解全局 maxdiff0；2-rank true_rel5.451e-9/2.736e-7，4-rank 2.406e-9/2.801e-7；finite；71 tests。
- `v20261226182000.txt` — SW L16 time-split+antiperiodic-t Job11977938：2-rank grid(1,1,1,2) B2 rhs_tile1/2 vs单解 maxdiff0；c128 its9/true_rel7.098e-9/0.87-0.89s；c64 its7/2.787e-7/0.39-0.41s；finite；A6多rank齐聚。
- `v20261226182500.txt` — SW L16 mixed Job11978566：plain its10/848.8ms/rel2.514e-9；mixed its11/1705.8ms/rel3.164e-10，vs plain maxdiff3.442e-8/reldiff3.390e-9，finite；71 tests。
- `v20261226183500.txt` — A2旧Clover MG lifecycle代码核查：旧applyCloverMultigrid*/Preconditioner/Group/MultiRhs显式转fine BiCGStab/MultiRhs；真MG为WideMgFgmres；任务书标待确认上游弃用/N-A或改真MG。
- `v20261226184000.txt` — A2上游确认：applyCloverMultigridQcu为CUDA Legacy-MG活跃入口（非弃用）；修正任务书A2为必须补真MG路由（复用WideMg内核），不再标N/A；71 tests。
- `v20261226123200.txt` — A2旧Clover MG入口真Legacy-MG路由：applyCloverMultigrid*/Preconditioner/Group/MultiRhs走wide MG+真V-cycle/planar MultiRhs打包；verify支持compact+full-time双布局；L8/L16单/2 rank c128/c64 Job11981339/11981425/11981489/11981545/11980894/11980982/11981117 PASS（Galerkin9.2e-13–5.6e-7、direct diff0、Dirac true_rel3.3e-16–1.6e-7、独立BiCG 3.3e-11–5.1e-7、V-cycle ref1.7e-16–1.4e-7、compact verify0）；回归Job11980705/11981359 PASS；71 tests。
- `v20261226124300.txt` — B5 torch OperatorTorch parity_only释放与粗Galerkin分支对齐：直接上游差分44/44 PASS diff=0（c64/c128 periodic/antiperiodic Wilson/Clover）；本地72 tests；HoppingTorch MPI halo待补；A2提交a260127/stab3已推送。
- `v20261226125300.txt` — A5 mixed fine64/coarse_c64 Legacy-MG旧入口V-cycle实现与L8/L16对齐：c64镜像缓存+pre/restrict/coarse/prolong/post；Job11982447 L8（Galerkin4.343e-7、old true_rel1.684e-14、V-cycle ref1.354e-7、Group/MRHS1.687e-14、old-vs-BiCG5.476e-11）与Job11982492 L16（5.830e-7、1.675e-14、1.359e-7、1.680e-14、5.675e-11）PASS；同质回归Job11982563 PASS；72 tests。
- `v20261226125800.txt` — B4 TileLang matmul参考面：TileLangUnavailable/matmul_gpu/matmul_cpu/Eexyzt alias；本地TileLang返回PrimFunc、缺失fail-closed、Eexyzt diff0；新增测试，73 tests；tuning/session待续。
- `v20261226130200.txt` — A7 Laplacian time-split核查：上游3D plan -2 T=1仅x/y/z通信，SW grid[3]!=1 fail-closed保持，标N/A并同步任务书/同步矩阵/skills。
- `v20261226130700.txt` — A8 tuning/cache/runtime审计：CUDA QcuSession/block-size/autotune cache无SW对应项标N/A；SW内部缓存与env开关默认/fail-closed审计完成；任务书/同步矩阵同步。
- `v20261226130800.txt` — B3部分：torch_backend移植mpi_roll(RollContext/activate/deactivate/distributed_roll/global_shape/local_coordinate/face_tag/roll)；假2-rank线程四轴roll vs torch.roll/上游diff0；新增测试，74 tests。
- `v20261226131200.txt` — B3分布式roll上下文+apply_stencil接入；monitor b6fje6a2w到期重派b3loz0upu(100s)；PID2070存活/队列空/74 tests。
- `v20261226131600.txt` — A1 L16 2-rank mixed Clover BiCGStab Job11983605：plain its10/427.6ms/rel2.413e-9；mixed its11/872.7ms/rel5.324e-10，reldiff2.967e-9，finite=True。
- `v20261226132000.txt` — A1 L16 mixed Clover BiCGStab多rank：Job11983605 2-rank x、Job11983756 4-rank xz、Job11983820 2-rank time-split+phase；plain its9-10/426-456ms/rel2.4-5.8e-9，mixed its11/722-921ms/rel2.4-5.3e-10/reldiff3-8e-9，finite。
- `v20261226132600.txt` — A4 tagged builder block4 L8/L16：Job11983972 c128 gram6.661e-15/gal2.278e-15、c64 gram1.669e-6/gal4.757e-8；Job11984034 c128 gram7.772e-15/gal1.354e-12、c64 gram2.623e-6/gal3.524e-7；rc0。
- `v20261226133100.txt` — A4 tagged builder退化extent：extent1 fine4^3x4→1^4支持rc0/gal1.909e-15；8^3x8因LDM容量status2 fail-closed；odd block3 fine6^3x6→(2,2,2,3)支持rc0/gal1.281e-15。
- `v20261226133600.txt` — A4 local vs tagged Job11984435（c64 sit7.983e-9/hnn9.328e-9/hdg6.608e-7；c128 sit6.220e-16/hnn6.305e-16/hdg1.570e-14）；transition builder Job11984512 exact Galerkin4.210e-16；status0 finite。
- `v20261226134300.txt` — A2/A6 L16多rank Legacy-MG：Job11984648 4-rank xz（Galerkin2.915e-11/old rel2.596e-14/direct0/ref2.234e-16/old_vs_BiCG1.127e-10）；Job11984724 2-rank time（2.231e-11/2.576e-14/0/2.355e-16/7.711e-11）；monitor重派bdjwgx03j。
- `v20261226134600.txt` — A2/A6 L16 4-rank xz-split c64 Job11984838：Galerkin5.642e-7/old its1 rel1.622e-7/direct0/V-cycle1.229e-7/old_vs_BiCG6.051e-7。
- `v20261226134900.txt` — A2/A6 L16 2-rank time-split c64 Job11985055：Galerkin5.950e-7/old its1 rel1.620e-7/direct0/V-cycle1.310e-7/old_vs_BiCG5.154e-7。
- `v20261226135500.txt` — B3/B5 torch Hopping/Operator接入分布式roll上下文：伪2-rank communicator full-field matvec vs全局单rank diff0；新增测试，75 tests；上游差分L8 96/96+L16 9/9保持。
- `v20261226135700.txt` — A1 L8 2-rank mixed Clover BiCGStab Job11985409：plain its9/39.535ms/2.968e-9；mixed its11/68.519ms/3.151e-10/reldiff4.244e-9，finite。
- `v20261226140100.txt` — A1 L8 4-rank xz-split mixed Clover BiCGStab Job11985526：plain its9/48.667ms/4.127e-9；mixed its11/71.539ms/2.237e-10/reldiff5.950e-9，finite。
- `v20261226140400.txt` — A1 L8 2-rank time-split mixed Clover BiCGStab Job11985700：plain its9/39.377ms/2.688e-9；mixed its11/68.765ms/3.416e-10/reldiff3.556e-9，finite。
- `v20261226141000.txt` — A4 local/windowed builder 2-rank vs tagged Job11985812：c64 sit_rel1.129e-8/hnn1.319e-8/hdg9.345e-7、c128 sit8.796e-16/hnn8.917e-16/hdg2.221e-14；双rank status0 finite；old tagged status0。
- `v20261226141630.txt` — B3/B5 compact parity 伪2-rank（x-split phase(-1,1,1,-1)+parity_only、t-split phase(1,1,1,-1)）full/eo/oe/ee/oo/parity/give_b/give_x maxdiff0；新增 wrap_slice_is_global_torch 并在 give_hopping_plus/minus 与 wilson_hopping_full 仅全局边界翻界 phase 符号（修复 t-split 误翻）；76 tests；上游差分 L8 96/96+L16 9/9 PASS。
- `v20261226141800.txt` — B1首批辅助类：torch_backend `_CachedLegacyCoarseOperator`/`_LazyGalerkinOperator` 移植；对上游同名类 matvec/matvec_batch diff0（c64）；新增单测，77 tests；B1标部分完成，剩余LegacyMultigrid层级/循环/驱动。
- `v20261226142800.txt` — B1 LegacyMultigrid核心移植（init/cycle/BiCGStab+粗校正/CA-GCR/FGMRES/V-cycle/parity/solve）；修正bistabcg/fgmres/ca_gcr norm/标量口径；上游直接差分6组+强制校正组解/stop/it全diff0；78 tests；剩余coarse_assets/solve_batch/oracle/多rank/L8L16。
- `v20261226143300.txt` — B1 LegacyMultigrid批驱动移植（solve_batch_tensors/sources，BiCGStab/FGMRES，CA-GCR批抛错）；OperatorTorch批量 parity hop改为上游_parity_batch_hop口径；上游c64 4^4 B2 4组解/stats全diff0；78 tests；剩余coarse_assets/oracle/多rank/L8L16。
- `v20261226143800.txt` — B1 coarse_assets：load_legacy_mg_assets_torch（Mapping/全局HDF5+sha身份+形状校验）接入LegacyMultigrid；上游c64 4^3x8 parity cached/HDF5/batch与full-field cached bicgstab+fgnres解diff0、identities一致；79 tests；剩余ranked HDF5/oracle/多rank/L8L16。
- `v20261226144030.txt` — B1 LegacyMultigrid `_cycle_absolute_tolerance_reference` 回归oracle移植；full-field上游diff0（hist一致），parity复现上游oracle自身shape RuntimeError；79 tests；剩余ranked HDF5/多rank reduction/多rank/L8L16。
- `v20261226144330.txt` — B3/B1 torch多rank全局reduction（vdot/vdot_many/norm/norm_many/block_vdot/batch_vdot/batch_norm2经roll上下文Allreduce）；伪2-rank vs全局参考<1e-12、与上游tools直接差分6函数diff0；80 tests；monitor重派b4go98pd6/PID2070存活。
- `v20261226144548.txt` — B1 LegacyMultigrid伪2-rank验证：full/parity单源与full batch solve全局真残差2.2e-5/3.6e-7/2.2e-5；覆盖roll halo+Allreduce+parity batch hop；81 tests；上游差分L8 96/96+L16 9/9保持。
- `v20261226145032.txt` — B1 LegacyMultigrid标准L8 8^3x16 c64 dof[12,24]上游直接差分：full/parity bicgstab及parity batch解/stop/it/残差全diff0（init12.9/4.6s,solve0.26/0.6s）；8^3x8 dof8/24也diff0；81 tests；剩余ranked HDF5/SW真实MPI/L16。
- `v20261226145211.txt` — B1 LegacyMultigrid 3-level（8^3x8 min_size2 max_level3 dof[12,4,4]）full/parity×bicgstab/fgmres上游直接差分解/stop/it/残差全diff0；81 tests；剩余ranked HDF5/SW真实MPI/L16。
- `v20261226145347.txt` — B1 LegacyMultigrid warm start/deflate/adaptive行为上游直接差分：full/parity warm解/it一致、deflate record/vcycles一致、adaptive bicgstab/fgmres it/stop一致，全部diff0；81 tests。
- `v20261226145551.txt` — docs/en|zh/core.md追加2026-12-26 torch-qsw状态更新（B1/B3/B4/B5已完成项、L8/3-level diff0、Strict-MG N/A）；form审计通过。
- `v20261226145858.txt` — B1补强：batch fgmres/warm（full/parity B2）上游直接差分解/it/rel全diff0；伪2-rank parity batch全局真残差3.63e-7；ranked/slab根上游亦fail-closed；81 tests。
- `v20261226150136.txt` — 同步矩阵 torch-qcu→torch-qsw 表头及5行状态/证据更新（roll/全局reduction/B1缓存批驱动/3-level/L8 diff0、TileLang面、Strict-MG N/A）；SW screens存活队列空。
- `v20261226150603.txt` — B3 build_stencil_mt fast/slow/batch补齐（_probe_point_torch/_probe_point_batch_torch/_stencil_matvec_batch_torch）；上游三路径diff0、本地互差<1e-12；81 tests；剩余真实SW-MPI。
- `v20261226150748.txt` — 同步矩阵 SW 表9行状态/证据更新（A1 multi-RHS/mixed、A2/A5 MG lifecycle/mixed V-cycle、A4 builder、null builder、A8 tuning N/A、多rank halo）；form审计通过。
- `v20261226151008.txt` — B1 LegacyMultigrid antiperiodic-t boundary_phase直接差分：full/parity×bicgstab/fgmres及parity batch解/it/stop/rel全diff0；81 tests；剩余SW真实MPI/L16。
- `v20261226152223.txt` — A6 L8多方向phase：Job11989203 x-split(-1,1,1,-1)、11989306 y-split(1,-1,1,-1)、11989371 z-split(1,1,-1,-1)、11989403 4-rank xz(-1,1,-1,-1) plain+mixed正确/真残差3.5e-9/1.6e-11..6.2e-10 finite。
- `v20261226152710.txt` — B1 LegacyMultigrid L16几何16^3×32 c64 dof[12,4]直接差分：full/parity bicgstab解diff0、it/stop/全残差一致（init27.0/15.9s,solve4.09/4.93s）；81 tests；剩余默认E24/SW真实MPI。
- `v20261226152740.txt` — A9前置审计SW Job11989681：手动params odd local (8,8,7,16) applyInitQsw被validate_geometry拒绝status1 invalid，even control ACCEPT；A9需C几何/奇偶/变尺寸halo重构。
- `v20261226153153.txt` — A4性能/内存基线量化：L8/L16 block4 null_s/stencil_s（0.26-6.8s）与tiny tagged31.3ms vs local8.1ms；工作区内存模型与mult[33]去重审计；退化局部块联动A9偶数约束fail-closed。
- `v20261226153338.txt` — 任务书A9补充四步实现拆解（几何/奇偶偏移/变尺寸halo/LDM内核偶数假设清理/L8L16→L32验收顺序）；未改代码。
- `v20261226153551.txt` — B1 LegacyMultigrid antiperiodic phase单测断言补充（parity finite+full_rel<1e-5）；81 tests OK。
- `v20261226153902.txt` — A9 SW Job11990257 2-rank odd local (4,8,7,16) applyInitQsw status1 invalid fail-closed（两rank）。
- `v20261226154240.txt` — B1 LegacyMultigrid L16默认dof[12,24]全量直接差分：full/parity bicgstab解diff0、it/stop/full_rel一致（init247.1/90.4s,solve4.65/4.85s）；81 tests；剩余SW真实MPI torch。
- `v20261226154447.txt` — 里程碑标签stab4创建并推送origin/gitlab（59文件+6202/-164，81 tests/Sphinx通过）；tag-chain origin PASS，gitlab既有stab2注释对象差异备注。
- `v20261226155002.txt` — A1 multi-RHS性能量化SW Jobs11990717(L8)/11990771(L16) B=4：c128 speedup1.84-2.04、c64 2.285-2.289，maxdiff0/true_rel3.1e-9..2.1e-7 finite。
- `v20261226155543.txt` — A2/A6 L16 4-rank time-split Legacy-MG Jobs11990917(c128)/11990983(c64)：Galerkin1.595e-11/4.829e-7、old true_rel2.53e-14/1.617e-7、direct diff0、warm0、V-cycle2.343e-16/1.171e-7、Group/MRHS一致。
- `v20261226160249.txt` — A5 mixed Legacy-MG多rank SW Jobs11991131(2-rank x)/11991253(4-rank xz)：c64 Galerkin5.44e-7/6.17e-7、old its2 true_rel3.45e-14/3.53e-14、V-cycle st0 deterministic finite。
- `v20261226160432.txt` — 同步矩阵SW行补充A1 multi-RHS B4 speedup、A6 4-rank time-split Legacy-MG、A5 mixed 2/4-rank证据与reverse fail-closed；form通过。
- `v20261226160657.txt` — A1 multi-RHS B=8 SW Job11991445 L8：c128 speedup1.965/1.975、c64 2.294/2.277，maxdiff0/rel6.785e-9/2.8e-7 finite；与B4收益接近。
- `v20261226161232.txt` — A1多RHS性能口径修正SW Job11991668：隔离solve-only c128 0.881/0.948、c64 0.966/0.961（all-in含init/检查1.85-2.34）；plain generic串行无共享批内核，M1-M3待做。
- `v20261226161452.txt` — 同步矩阵 Clover BiCGStab/multi-RHS状态行口径同步（plain multi-RHS仍串行，Job11991668修正）。
- `v20261226162010.txt` — A5反向c64-fine/c128-coarse SW Job11991970：unsupported dtype combination fine=2 coarse=3，QswNativeError status4 fail-closed。
- `v20261226162526.txt` — A5缺PYQSW_MG_FINE64 env SW Job11992213：mixed coarse c64 requires...，QswNativeError status4 fail-closed；setup/Galerkin4.343e-7。
- `v20261226163531.txt` — A1 c64 plain multi-RHS复用现有batch solver负结果 Job11992648：solve-only 0.548-0.557×、maxdiff1.39e-6、更慢；已回退并清理临时库，生产库未改。
- `v20261226165432.txt` — SWPyTorch兼容修复：torch_backend 6处PEP646 starred subscript改Py3.9/3.10兼容（py_compile通过，81 tests/差分保持）；Job11993030语法错误暴露，Job11993343 import通过但fake-MPI线程测试>3min无进展已bkill，需多进程真实MPI torch。
- `v20261226165929.txt` — B1 SWPyTorch单rank LegacyMultigrid SW Job11993737：c64 4^4 dof[12,4] init1.34s/solve0.20s/it3/rel1.9414e-7 finite PASS；线程fake-MPI仍不可靠。
- `v20261226170243.txt` — B1 SWPyTorch单rank parity LegacyMultigrid SW Job11993890：c64 4^4 init1.81s/solve0.63s/it4/rel3.8596e-5 finite PASS；full+parity均通过，线程fake-MPI仍不可靠。
- `v20261226170333.txt` — core.md补充SWPyTorch单rank LegacyMultigrid full/parity验证（Jobs11993737/11993890）与线程fake-MPI限制说明；Sphinx通过。
- `v20261226171327.txt` — A9奇数extent临时库SW Jobs11994210/11994333：Gauss/Stout/Clover通过（unit2.387e-7/inv2.980e-7），Wilson dslash rel0.194失败；根因奇数Z wrap parity fold需t2偏移；已回退清理。
- `v20261226171417.txt` — A9奇数extent根因修正：单rank奇数全局extent wrap连接同奇偶（非二分），compact parity块不闭合；A9 L32全局dim偶数仅local奇数，需全局奇偶原点/变尺寸halo。
- `v20261226171656.txt` — A1/A6 L16 4-rank time-split mixed Clover BiCGStab SW Job11994515：plain its9/265.362ms/4.354e-9；mixed its11/485.850ms/3.972e-10/reldiff6.626e-9 finite。
- `v20261226172049.txt` — A1 L8 B4 mixed multi-RHS SW Job11994659：c128 its11 rel1.021e-10/maxdiff5.634e-9 finite，speedup_solve0.768/0.949，all-in1.55/1.91；c64同plain；共享批solve仍无加速。
- `v20261226172813.txt` — B1多进程fake-MPI：本地fork+Queue通过rel2.0966e-5；SWPyTorch Job11994818 fork子进程180s无结果Exit1，判断SW运行时fork+torch不兼容，需独立进程/真实MPI。
- `v20261226173035.txt` — A1 PYQSW_MRHS_V8=1 mixed multi-RHS SW Job11994997 L8 B4：tile1/2 497.9/268.7ms 比非v8 263.6/208.6ms更慢，speedup_solve0.399/0.739；数值正确（rel1.021e-10/maxdiff5.621e-9）；维持opt-in。
- `v20261226173230.txt` — 任务书§3.2/§3.3基线同步（torch_backend 8821行/81 tests、新功能与差分清单、SWPyTorch单rank、生产库1513485B/临时库清理）。
- `v20261226173948.txt` — A9非均匀偶数z切分3-rank SW Job11995320(6,6,4)通过：Clover make+BiCGStab its9/524.5ms/true_rel5.7065e-9 finite；奇数6,5,5 Job11995383在define.make_params Valueerror提前失败并bkill。
- `v20261226174141.txt` — A9非均匀偶数x切分3-rank SW Job11995535(6,6,4)通过：Clover make+BiCGStab its9/319.544ms/true_rel5.1276e-9 finite；x/z偶数非均匀均可。
- `v20261226174248.txt` — 新增test_torch_backend_python310_syntax（ast feature_version3.10）；本地总82 tests（1 skipped）OK；任务书基线计数更新。
- `v20261226174648.txt` — A9非均匀偶数z切分Stout SW Job11995654：finite unit_err1.075e-9；Clover solve复现its9/529.622ms/5.7065e-9。
- `v20261226175304.txt` — A9奇数切分6,5,5临时库SW Job11995959：Stout unit1.075e-9、Clover内部true_rel5.828e-9 finite；自洽未独立参考验证，已回退清理，生产库未改。
- `v20261226180503.txt` — A9 独立全局参考探针失败/挂起：Job11996305 NameError make_gauge（已修 helper），Job11996414 3-rank 内串行全局 solve >2min 无输出已 bkill；未得独立参考，临时库清理/生产库未改；82 tests。
- `v20261226181715.txt` — A9 独立参考判定：Job11996929 单rank参考its11/rel4.5216e-11；Job11997277 偶切分(4,2,2) vs全局2.13e-16 PASS；Job11997124 奇切分(3,3,2)内部自洽但vs全局0.2098 FAIL；临时库清理/生产库未改；82 tests。
- `v20261226182527.txt` — B7/A9重定位：上游要求even local extents，odd-local不实现；全偶grid(2,1,1,3)；Job11997441 L8 T切分(6,6,4) vs全局1.664e-16 PASS；Job11997653 L8 6-rank (2,1,1,3) vs全局1.634e-16 PASS。
- `v20261226183049.txt` — B7 L16 6-rank grid(2,1,1,3)：Job11997893 全局参考its12/rel3.082e-11；Job11997974 6-rank local(8,16,16,12/12/8) 各rank its12/internal3.082e-11，vs全局1.836e-16 PASS；B7 L8/L16验证齐；82 tests。
- `v20261226183708.txt` — L24真实gauge 6CG grid(2,1,1,3) Job11998298：load8.8-9.3s、Clover p0 2.1-2.7s/p1 1.35-1.45s、solve its10 0.95-1.01s、rel5.589e-7 finite；修正L24为24^3×64/T(22,22,20)；L32 6CG内存~12.3GiB暂缓、需share_size~15000。
- `v20261226185156.txt` — B1 SWPyTorch真实2-rank独立MPE进程LegacyMultigrid Job11998906：torch导入44.8s、init2.72s、solve1.10s/it2、全局真残差1.8699e-5 finite PASS；Job11998627 native qsw MPI segfault，改用RMS_RANK/SJOB_STASK_NUM+文件通信器；82 tests。
- `v20261226190110.txt` — B1 SWPyTorch真实2-rank多场景全PASS：Job11999060 parity-batch在dest+=遇SWPyTorch complex __iadd__错误；torch_backend改函数式加法；Job11999292 p0_b0/p1_b0/p0_b1/p1_b1全PASS(rel1.87e-5/3.79e-5)，82 tests。
- `v20261226190353.txt` — 里程碑标签stab5创建并推送origin/gitlab（target2207348，stab4..stab5 35commits）：B7/A9全偶6CG L8/L16/L24验证、B1 SWPyTorch真实2-rank全PASS与+=修复、82 tests/Sphinx/form通过。
- `v20261226191049.txt` — B7 L32真实gauge 6CG grid(2,1,1,3) Job11999757 PASS：load20.5-21.4s、Clover p0 5.08-6.20s/p1 4.32-4.54s、solve its10 2.236-2.472s、rel3.879e-7 finite、peak RSS2.74-3.00GB/rank；B7 L8/L16/L24/L32全齐。
- `v20261226191234.txt` — 里程碑标签stab6创建并推送origin/gitlab（target5831f18，tag对象719fc78b）：B7 L32真实gauge 6CG完成、B1 SWPyTorch 2-rank全PASS、82 tests/Sphinx/form通过。
- `v20261226191424.txt` — parity batch函数式加法修复后本地L8上游直接差分96/96 PASS（76/76+20/20）；82 tests；队列空。
- `v20261226191630.txt` — 任务书A6归档6-rank非均匀x/T证据（Jobs11997653/11997441/11997974/11998298/11999757）；巡检队列空/screens/守护/monitor存活。
- `v20261226191831.txt` — 会话monitor到期重派bi57c9vhi；任务书§7更新当前队列空/生产库1513485B/最近Job11999757 DONE；守护PID2070与screens存活。
- `v20261226192505.txt` — B1 SWPyTorch真实2-rank L8规模8^3×8 Job12000507 PASS：local(4,8,8,8) dof[12,4]，import14.8s/init37.7s/solve8.4s/it3/全局残差2.011e-7 finite；Job12000438 wrapper文件名bug EXIT2已修；82 tests。
- `v20261226192853.txt` — A1/A5 L16单rank mixed multi-RHS B4 Job12000692：tile1/2 multi3.646/2.927s vs逐源2.643/2.599s，speedup_solve0.725/0.888、all-in1.463/1.799，its11×4 rel3.301e-10 maxdiff0 finite。
- `v20261226193120.txt` — A1 L16单rank plain c128 B4 Job12000792：tile1/2 multi2.957/2.948s vs逐源2.776/2.774s，speedup_solve0.939/0.941、all-in1.858/1.837，its[9,9,10,9] rel7.256e-9 maxdiff0 finite。
- `v20261226200401.txt` — 非均匀6-rank Legacy-MG修复：Job12001037 Galerkin rel0.1968失败→mg_axis_tables allgather origins+demux O*+batch fail-closed；Job12002157生产库Galerkin4.870e-7/solve3.541e-14/Vcycle deterministic PASS，Job12002238均匀L8回归PASS；生产库1514804B sha3954dae3。
- `v20261226200624.txt` — 里程碑标签stab7创建并推送origin/gitlab（target885799d，tag对象0b5197f）：非均匀Legacy-MG tagged origins修复+生产库1514804B验证Job12002157/12002238、82 tests/Sphinx/form通过。
- `v20261226201952.txt` — native Gauss非均匀多rank修复：QswGaussArgs origin/gdims+mg_axis_tables；Job12002789全局参考norm1.254e3；Job12002840 6-rank非均匀maxdiff0/rel0 finite；生产库1515316B sha f9cdbc80；82 tests。
- `v20261226204116.txt` — 非均匀batch wide-MG fail-closed：Job12003289 halo message truncated审计；入口mg_axis_tables guard返回status4；Job12003791生产库1515828B sha4d0829 batch st4/单源3.541e-14/Vcycle正常DONE；82 tests。
- `v20261226205040.txt` — 非均匀batch wide-MG顺序单源回退 Job12004371：batch st0 its[2,2] conv[1,1] true_rel3.541e-14 s0.743 finite；生产库1520180B sha8c8a5f9；单源/Vcycle正常；82 tests。
- `v20261226210112.txt` — 队列清理（bkill残留12003289/12003604）+ L16非均匀6-rank Stout Job12004909：vs全局compact切片maxdiff0/rel0 finite 6/6 PASS；Job12004862探针切片bug已修；82 tests。
- `v20261226211251.txt` — A1 plain multi-RHS复用g_true_rel去重复Dirac：生产库1520215B sha192e8f2a；L16 c128 solve-only0.988/0.988(all-in1.953/1.928)，L8 c128 0.968/0.973 c641.018/1.014；its/rel/maxdiff0不变；82 tests。
- `v20261226211554.txt` — 里程碑标签stab8创建并推送origin/gitlab（target75881ca，tag对象8badd7d）：非均匀MG/Gauss/Stout全栈支持+A1 plain multi-RHS真残差复用优化；82 tests/Sphinx/form通过。
- `v20261226212341.txt` — A1/A5 mixed multi-RHS复用有效残差优化 Job12005808：生产库1520215B sha52041417；L16 mixed B4 tile1/2 solve-only0.755/0.928(all-in1.524/1.880)，its11×4 rel3.301e-10 maxdiff0；82 tests。
- `v20261226213203.txt` — 单源mixed复用已收敛残差 Job12006156：生产库1520215B sha ba500013；L16 mixed逐源solve_total -4.4%，multi绝对值不变，its/rel/maxdiff0不变；82 tests。
- `v20261226214043.txt` — B1 SWPyTorch真实2-rank fgmres Job12006326：full/parity finite达iteration_limit rel0.7132/0.5045，本地CPU同配置0.7133/0.5097一致；非通信崩溃；配置需更大max_iter；未改代码。
- `v20261226214530.txt` — A1/A5 L16 2-rank mixed multi-RHS B2 Job12006606：c128 tile1/2 1105/720ms its11 rel3.401e-10 maxdiff0；c64 plain 315.9/314.8ms its7 rel2.736e-7 maxdiff0；finite。
- `v20261226214810.txt` — A1/A5 L16 4-rank mixed multi-RHS B2 Job12006744：c128 tile1/2 1118/931ms its11 rel3.999e-10 maxdiff0；c64 plain 508.9/509.4ms its7 rel2.801e-7 maxdiff0；finite。
- `v20261226215830.txt` — A1 fused c64 batch msym负结果 Job12007116：true residual0.5048失败status3；判定布局/模式不匹配，已恢复生产库ba500013/源码，82 tests。
- `v20261226221030.txt` — A1 mode4 fused batch msym负性能结果 Jobs12007518/12007608：数值正确但tile2慢4.5%/3.5%（额外72行LDM使z-tile减半）；已回退生产库ba500013/源码，82 tests。
- `v20261226221221.txt` — B1同步矩阵状态标签对齐：真实两进程full/parity/batch与L8规模证据、fgmres一致性；L16规模待补；纯文档。
- `v20261226221456.txt` — A5/A2 L16 4-rank mixed MG回归 Job12007767：Galerkin6.168090e-7、its2 rel3.531188e-14、Vcycle norm3.913e2，与Job11991253一致；82 tests。
- `v20261226221719.txt` — docs/core.md双语晚间接管状态汇总：B7 L8/L16/L24/L32、非均匀MG/Gauss/Stout、multi-RHS残差复用、生产库ba500013；纯文档/Sphinx通过。
- `v20261226221901.txt` — 里程碑标签stab9创建并推送origin/gitlab（targetd0bbc18，tag对象a687c00）：mixed残差复用优化+L16 mixed 2/4rank对齐+fgmres核对+MG回归+负实验记录；82 tests/Sphinx/form通过。
- `v20261226222500.txt` — 最新生产库 L24 真实 gauge 6CG grid(2,1,1,3) 回归 Job12008078：its10、rel5.589e-7 finite，与 Job11998298 一致；生产库 ba500013；无源码改动。
- `v20261226223150.txt` — B5 真实 SWPyTorch 2-MPE compact parity 实机 Job12008580：x/t-split 8 方法 vs 全局单 rank maxdiff=0/rel=0 finite，两 case PASS；torch 导入14.79s；无源码改动。
- `v20261226224340.txt` — A5 6-rank 非均匀 L16 MG profiling Job12009112：solve its2 rel3.540994e-14 s0.542，post0.165–0.167/p2 0.130–0.132/coarse0.066–0.067，rank4/5 mpi 偏高；env/wrapper 提交负结果。
- `v20261226225014.txt` — A5 L16 mixed 阈值扫描 Jobs12009282/12009393/12009443/12009507：默认/3e-4/1e-3/+corr2e-5/1e-2 数值与性能对比，全部 finite；默认保持 first1e-4/corr1e-5。
- `v20261226230422.txt` — B6 上游差分套件入库 `pyqsw/testing/torch_upstream_diff.py` + unittest（83 tests，L8 76+20、L16 9 全 PASS）；无 C++/生产库改动。
- `v20261226231132.txt` — A6 多 rank Legacy-MG 反周期相位扩展 Jobs12010478/12010554：L16 2-rank x-split phase(-1,1,1,-1) 与 4-rank xz-split phase(-1,1,-1,-1) Galerkin/solve/V-cycle 全 PASS。
- `v20261226231856.txt` — B2 弃用范围审计：BatchedLocalSchur/build_stencil_local（N/A deprecated）实验性移植已回退未提交；工作树恢复，本地 83 tests；澄清 B3/B5 remaining 仅指已移植工具多进程对比。
- `v20261226233224.txt` — A1 plain multi-RHS compact Clover 逆打包缓存 Jobs12011625/12011728：L16 c128 solve-only1.219/1.223（前0.988）、L8 c64 1.153、c128 1.082/1.123，maxdiff0；新生产库1520252B sha9070ba2d。
- `v20261226233604.txt` — 里程碑标签 stab10 创建并推送 origin/gitlab（target b41c67b，tag对象 ba0a7a1，tag message follow stab9 三点格式）；C++/文档/测试/日志同步。
- `v20261226234335.txt` — A1 plain multi-RHS 工作区复用 Jobs12012163/12012209：L16 c128 solve-only1.349/1.352（multi2064.9/2058.1ms）、L8 c128 1.117/1.131、c64 1.154，maxdiff0；新生产库1520252B sha b16ccc4f。
- `v20261226234921.txt` — 优化后生产库（b16ccc4f）L24 真实 gauge 6CG 回归 Job12012476：LOAD7.806–7.839s、Clover p0 2128.7–2284.6ms/p1 1386.8–1484.3ms、solve its10 952.8–1015.4ms、rel5.589e-7 finite，与 Job12008078 一致无回归。
- `v20261226235030.txt` — 里程碑标签 stab11 创建并推送 origin/gitlab（target 5700bb6，tag对象4655646）：plain multi-RHS 工作区复用（L16 solve-only1.349/1.352）+ L24 回归 Job12012476 无回归，tag message follow stab10 三点格式。
- `v20261226235713.txt` — A1 c64 plain multi-RHS site-major compact 负结果 Job12012750：L8 c64 变慢106.25 vs97.33ms 且 maxdiff9.537e-7，已回退恢复生产库 b16ccc4f/源码。
- `v20261227000411.txt` — B1 `pyqsw/tools/_legacy_mg_cache.py` 完整移植（上游1647行）：全局/ranked-slab HDF5 读写/manifest/patch/validate；TestLegacyMgCacheTools roundtrip/上游 diff0，本地 84 tests。
- `v20261227000842.txt` — 新增 pyqsw.tools 后 sdist 验证：python3 -m build --sdist rc0，tar 含 pyqsw/tools/{__init__,_legacy_mg_cache}.py，twine check pyqsw-0.1.0 PASSED；未发布 PyPI/RTD。
- `v20261227001125.txt` — C4 PyQCD/einsum 本地回归 `PYQCD_EINSUM_PROFILE=0`：278/278 PASS；记录家目录 profile.csv 污染致 276/278 的经验。

- 新任务书 `logs/v20261227.txt` — 承接 `logs/v20261226.txt`；下一阶段优化方案（A1 M1–M3 共享批内核、A5/A6 非均匀 fused allgatherv、A2 levels>2、A4 builder、A10 配额门禁 L32/L48、B1/B3/B5 L16 实机对比、B6 持续差分、C1–C4、SW 利用率 KPI）；B2 弃用项 N/A；监控更新 bozzp9tak + 独立守护 PID18585（旧 2070/旧会话 bnjguuse5 退出）。
- `v20261227002051.txt` — 建立新任务书 logs/v20261227.txt 并同步 docs/core/synchronization、skills、代码注释、AGENTS；旧任务书加交接指针；新会话 Monitor bozzp9tak、独立守护 PID18585；84 tests/Sphinx/form 通过。
- `v20261227004945.txt` — A1 M1 第一步：c64 row-major batch compact Clover 内核(compact=3)+`PYQSW_MRHS_C64_BATCH=1` opt-in lockstep：L8 c64 multi84.13/86.85ms vs generic97.33/97.40ms（-13.6%，maxdiff1.192e-6）、L16 c64 1064.79/1063.99ms（solve-only1.397/1.399，maxdiff0）但 L16 generic1047/1029ms 仍略快；L16 mixed回归Job12015611未变；新生产库1523173B sha e4ab6297；monitor bocg9x1v6。
- `v20261227005826.txt` — A1 M1 c64 batch 残差检查内联复用：L8 batch83.638/86.086ms（generic97.33/97.40）、L16 1055.851/1056.778ms（generic1047/1029仍略快0.8–2.7%），保持 opt-in；新生产库1522917B sha8a57832（host99efa810）；Jobs12016061/12016144。
- `v20261227010913.txt` — A1 M1 c64 batch 工作区缓存+零化精简 Jobs12016545/12016682/12016761：L8 tile1/2 84.096/75.451ms（warm -22.5% vs generic97.3）、L16 1054.067/932.469ms（warm -9–11%，cold略慢0.7–2.4%），maxdiff L8 1.192e-6/L16 0；新生产库1523249B sha563ef5cc；默认仍 generic/opt-in。
- `v20261227011807.txt` — A1 M1 c64 batch 直接 planar I/O Jobs12017124/12017174：L16 tile1/2 967.084/830.902ms（cold -5.6–7.7%/warm -15–19% vs generic1047/1029，maxdiff0）、L8 81.561/73.183ms（-16%/-24.8%，maxdiff1.192e-6）；新生产库1528881B sha9709b465；仍 opt-in。
- `v20261227012651.txt` — A1 M1 排查负结果：dense prepare 匹配单源不能消除 L8 maxdiff1.192e-6（Job12017370误传/12017485无改善），已回退恢复生产库9709b465/1528881B。
- `v20261227014809.txt` — A1 M1 收束：补齐单源 alpha 半步提前收敛匹配后 L8 maxdiff1.192e-6→0；eligible 单 rank plain c64 lockstep 默认启用（`PYQSW_MRHS_C64_BATCH=0` 回退 generic），L8 B=4 81.20/72.79ms、L16 968.51/835.43ms、B=2/B=8 maxdiff0，c128 未受影响（Jobs12018052/12018105/12018166/12018258/12018405）；新生产库1528881B sha9d4c5ed7（host070f6dbb）。
- `v20261227020505.txt` — A1 多 rank plain c64 扩展：几何门禁 grid[1]=grid[2]=1 + 偶 T，L16 2-rank x/t-split 与 4-rank x-split c64 maxdiff0/真残差（2-rank x 278.60/243.54ms vs generic315.89/314.82ms；Jobs12018867/12018944/12019045）；最终生产库1528881B sha8d5e2dae（host a4b6a6b5，逐字节同步）；L8复核Job12019154。
- `v20261227023842.txt` — A1 M1 c128 共享批内核与默认启用：新增 qsw_dslash_batch_ldm_c128.h（full z-tile RHS 分块）、c128 batch Clover、8-vec 持久工作区（≤512MB）与 c128 lockstep；c64/c128 单 rank 与 x/t-split 多 rank 默认启用（env=0 回退）；L8 默认 c128 134.87/114.90ms、L16 2019.84/1763.52ms（vs generic2064.87/2058.11）、2-rank x 560.21/499.69ms、4-rank x 316.59/263.90ms，maxdiff0；生产库1562805B sha75ec81e9（host41b5f546/slave0ef60461/头330b4cd8）；Jobs12019541/12019650/12019903(负测试)/12019977/12020012/12020091/12020291/12020579。
- `v20261227024900.txt` — c64/c128 默认启用回归：`PYQSW_CLOVER_MIXED=1` 时 c128 仍走 mixed（its11、max_true4.376e-10、maxdiff0，Job12021049）；`PYQSW_MRHS_C64_BATCH=0`/`PYQSW_MRHS_C128_BATCH=0` 回退 generic 生效（c128 165.22/159.15ms、c64 98.46/99.29ms，maxdiff0，Job12021116）。
- `v20261227032700.txt` — A1 M1 xz-split batch：phase1 Gz halo（compact hop）、c64/c128 batch z halo、geometry gate grid[1]=1；L16 4-rank xz 默认 c128 344.58/283.96ms、c64 159.61/138.96ms vs generic 367.45/333.89、164.87/163.43，maxdiff0/真残差（Jobs12022558/12022045/12022003/12021482）；单 RHS Gz>1 同走 tiled；L8 回归 Job12022150；生产库1579249B sha22174f6b（host a706611a/slave 0f910e6c/头 dd0131e6,ebaa2dd0,0bd31283）。
- `v20261227034600.txt` — A1 M1 Gy-split/任意 4D 网格 batch：phase1 加 Gy halo、batch 头去 Gy=1 限制、dispatch/gate 泛化；L16 4-rank xy grid(2,2,1,1) 默认 c128 306.27/248.59ms、c64 156.24/138.40ms vs generic 334.13/305.80、162.83/161.17，maxdiff0；yz grid(1,2,2,1) maxdiff0（Jobs12022965/12023009/12023036/12023338）；最终生产库1571820B sha52c36dad（host defe7ee25/slave778cc087/头a455e9a2,3c17ba3c,e91e11b5）。
- `v20261227042504.txt` — A1 M3 mixed multi-RHS 复用：c64 solver persistent workspace 对所有 compact_mode 生效；mixed B>=2 用 row-major compact4（16-site 分块转置缓存 cei_rm/coi_rm、float scale 匹配单源）、B=1 用 site-major compact2；L16 mixed 3529.50/2803.27→3283.44/2473.15ms（-7%/-11.8%，maxdiff0），L8 256.65/198.31→252.34/186.71ms（maxdiff0），plain L8 回归 maxdiff0；最终生产库1579821B sha8cf622d2（host286c36f8/slave96637023）；Jobs12023613/12023706/12024749/12024815/12024910。
- `v20261227043200.txt` — 当前生产库 L24 真实 gauge 6CG 回归 Job12025214：LOAD7.77–8.24s、Clover p0 1935–2285/p1 1192–1290ms、solve 958–1013ms its10、rel5.589e-7 finite，与 Job12012476 一致无回归；生产库1579821B sha8cf622d2。
- `v20261227043700.txt` — mixed 残差 matvec 复用 rfull scratch 去每 RHS malloc（中性）：L16 3281.73/2477.40ms、L8 252.70/186.04ms，maxdiff0 持平；最终生产库1579869B shaf81f83f0（host5ecbc396，其余同stab16）；Jobs12025456/12025516。
- `v20261227044700.txt` — mixed multi-RHS 外层 mws_* workspace 缓存（QswMixedCache，按 chunk 容量惰性分配/复用）：L16 tile1 3281.73→3214.97ms（再-2.0%）、tile2 2462.29ms，L8 253.47/185.99ms，均 maxdiff0；最终生产库1579869B shacc44aa57（host7bf0905e）；Jobs12025864/12025902。
- `v20261227045300.txt` — A5/A6 非均匀 batch MG 顺序回退回归 Job12026075：Galerkin4.870039e-7、single solve its2 true_rel3.540994e-14、batch st0 its[2,2] true_rel3.541e-14 s0.771、V-cycle deterministic；与历史一致无回归；生产库1579869B shacc44aa57。
- `v20261227045700.txt` — mixed multi-RHS 2-rank x-split L16 回归 Job12026163：c128 mixed 1084.39/721.04ms its[11,11] maxdiff0、c64 plain batch 245.07/245.06ms maxdiff0（较历史315.89/314.82ms ~22% 提速）；生产库1579869B shacc44aa57。
- `v20261227050500.txt` — B5 真实 SWPyTorch 2-MPE compact parity 扩至 8x4x4x8（1024 sites，16×）：x-split/t-split 共16/16方法 maxdiff0/rel0 finite，x_p1 ~2.00s、t_p0 ~2.01s，SUMMARY PASS（Job12026434）；临时探针/日志清理。
- `v20261227051800.txt` — A5/A6 非均匀 fused batch 试验：绕过 fallback + coarse 逐 RHS 单源 fallback 后 Job12026751 功能通过（its[2,2]、true_rel3.552e-14、s0.824s）但慢于现有顺序 fallback 0.771s（无 fused halo 收益），已回退实验并重链生产库1579869B sha ccef3c1b；L8 smoke Job12026914 maxdiff0。
- `v20261227052400.txt` — B5 真实 SWPyTorch 2-MPE compact parity 标准 L8 8x8x8x16（8192 sites）PASS：x_p1 12.78–12.79s、t_p0 12.63–12.63s，16/16 maxdiff0/rel0 finite，torch导入14.19s（Job12027130）；临时探针清理。
- `v20261227053000.txt` — B1 真实 SWPyTorch 2-MPE LegacyMultigrid 标准 L8 8x8x8x16（8192 sites）PASS：init71.64s、solve10.98s its2、rel1.927607e-5 finite（Job12027333）；临时探针清理。
- `v20261227060900.txt` — A5/A6 非均匀 axis-separable fused batch + batch coarse tol 早停/逐 RHS 原生 coarse：B2 0.698 vs 顺序0.771（1.10×）、B8 1.898 vs 3.086（1.626×），true_rel3.541e-14/3.552e-14；uniform L8 单 rank/2-rank MRHS 回归 PASS；生产库1579946B sha a83f4577；Jobs12028192/12028370/12028438/12028600/12028641/12028892/12028950/12028988/12028670/12028790。
- `v20261227062800.txt` — A4 tagged builder dslash+Clover 融合试验负结果：L8 2-rank stencil0.247 vs0.212、L16 6-rank无均匀1.216-1.224 vs0.932-0.939（数值通过），已回退；生产库恢复1579946B sha a83f4577（Jobs12029522/12029607）。
- `v20261227064200.txt` — A4 tagged builder 批量 S 应用（abatch=4）：L16 6-rank非均匀 stencil0.932-0.939→0.800-0.807（-14.5%，Galerkin/true_rel逐位同基线）、L8 2-rank 0.212→0.151（-28.8%）、L8 c128 0.323→0.271（-16.1%，全部数值同基线）；最终生产库1579946B sha541070f9（host b3544e40）；Jobs12030160/12030225/12030291/12030337/12030395/12030493。
- `v20261227064900.txt` — A4 批量 builder 单 rank c64 回归 Job12030813：abatch=4、stencil0.216 vs0.212、Galerkin4.343403e-7/OLD true_rel1.683583e-14/MRHS逐位同基线；生产库541070f9不变。
- `v20261227072600.txt` — B3 真实 SWPyTorch 2-MPE build_stencil 尝试：模块默认参数 torch.Tensor 导入期 8GB malloc error（临时 patch 后绕过），build_stencil 运行期仍同一 8GB malloc error（扩展 SWT_BLACKLIST 无效），B3 实机证据保持未完成；无生产改动，临时文件清理。
- `v20261227073100.txt` — SWPyTorch 导入期默认张量修复：LegacyMultigrid.__init__ 的 kappa/u_0 torch.Tensor 默认参数改为 None 并在函数内构造；84 tests OK（上游差分通过）；B3 build_stencil 运行期阻塞仍在（v20261227072600）。
- `v20261227074200.txt` — B3 真实 SWPyTorch 2-MPE build_stencil/build_stencil_mt PASS：wrapper 内 source env 避免直接继承 shell 的 8GB malloc error；apply_stencil 函数式加法修复；MT_FAST/SLOW/BATCH maxdiff0、Galerkin rel2.436953e-7、两 rank SHA 相同（Job12032626）；C 生产库不变。
- `v20261227075400.txt` — A4 tagged builder 批量 fill 试验（Job12033085）：fill0.111→0.104、stencil0.799-0.800 与0.800-0.806 基本中性（数值逐位同），已回退；生产库恢复541070f9（host b3544e40/slave96637023）。
- `v20261227081500.txt` — B5 compact parity L16 标准尝试 Job12033419 因单 rank 全格点参考开销预计总 25–35min 而 bkill（x_p1 dist 238.78/238.81s finite，无 CASE 对比）；临时探针清理，生产库不变，记录后续优化参考策略。
- `v20261227084700.txt` — A4 builder contract 批量12→33（33 runs 一次收缩）：L16非均匀 contract0.208→0.179-0.180（-13.6%）stencil0.800-0.806→0.780-0.790；L8 2-rank contract0.033→0.028（-15.2%）stencil0.151→0.146；c128 contract0.068→0.057（-16.2%）；数值逐位同基线；生产库1579946B sha57025ba4（host456d376d/slavec577b882）；Jobs12034992/12035083/12035159。
- `v20261227091900.txt` — L24 真实 gauge 6-rank MG batch smoke（Job12036624，stab19）：stencil3.618–3.620s/rank（tag0.017/fill0.618/apply1.643/contract1.008/demux0.011）、solve2.815–2.819s、st0 finite ranks一致（max_iter2 smoke 未收敛预期）；无错误。
- `v20261227094500.txt` — 用户新增“补齐与 cuda-qcu 缺口”任务，写入任务书 §4.E 与 §9 第0项：高层 mrhs facade、C ABI rhs_tile/任意 n_rhs/warm batch、混合精度全功能、session/report 与 ABI 审计；无代码改动。
- `v20261227095353.txt` — 补齐 §4.E-2 plain/mixed multi-RHS `rhs_tile` 分块与任意 n_rhs：plain c64/c128 chunk lockstep（逆矩阵一次打包、全局 planar stride 直读写）、mixed c128 取消 n_rhs<=16；L8 单 rank 与 2/4-rank、L16 单 rank B=18/20 全部 maxdiff0/its 相同/真残差通过；生产库 1579956B sha62cb57ab（host87e15591，qsw.py3d9971e0）；Jobs12037444/12037572/12037616/12037651。

- `v20261227101700.txt` — 补齐 §4.E-2 Legacy-MG MultiRhs/wide-MG batch 任意 n_rhs+rhs_tile 分块：mixed_coarse 按 tile 打包调用 wide batch、直接入口 n_rhs>16 新增分块 wrapper（默认 tile4，env `PYQSW_MG_MRHS_TILE`）；L8 单 rank B=18（tile0/8/1、batch default/env8）与 L16 单 rank B=17（tile8/4、batch default/env8）全部 vs_single≈2e-14/maxdiff0/true_rel通过；生产库 1588202B sha367ce02d（host 2e552537，qsw.py 51ad0db9）；Jobs12038278/12038576（12038413 探针 bug）。

- `v20261227104000.txt` — 补齐 §4.E-1 `pyqsw.qsw.mrhs`/`MRHS`/`dirac_mrhs` 四阶段门面 + 报告面（qsw 原生 standalone/mixed/MG 与 torch backend 路由、严格校验、引用保留/列表替换、mrhs_batch 分组、report scope/tile/granularity/stop_reasons；本地 88 tests OK）；SW L8/L16 单 rank 与 L8 2/4-rank 全部 PASS（Jobs12039348/12039398/12039448/12039502）。

- `v20261227105500.txt` — 补齐 §4.E-2/3 plain multi-RHS warm-start 批量化（初值 odd 块、初始收敛 0 迭代冻结、generic serial 初值修复、mixed 仍 cold 路由）+ 上游 env 别名（PYQCU_CLOVER_BISTABCG_MIXED/PYQCU_MG_FINE64/PYQCU_MG_COARSE_C64）；L8/L16 单 rank B=18 generic vs batch warm maxdiff0/its 降低/零迭代/alias 全部 PASS（Jobs12040100/12040412）；生产库 1588533B sha43568ff3（host afe8c283）。

- `v20261227110000.txt` — §4.E-5 ABI 行为面审计：补齐 3 个缺失头文件声明后 header QSW_API 64 == ctypes _SIGNATURES 64；逐组审计 Init/End/Wilson/Clover/multi-RHS/MG/Legacy-MG/Strict(N/A)/扩展/CUDA(N/A) 行为与 fail-closed 口径，列出未闭合项（非均匀默认 fused、levels>2/非FGMRES outer、facade coarse_assets/上游差分、L16 batch 性能）；无二进制变更（1588533B sha43568ff3）。

- `v20261227110700.txt` — L16 单 rank MG batch 性能诊断 Job12041388：B=8 v8 19.22s vs scalar 20.54s（its2、rel≈1.69e-14、maxdiff1.07e-12），确认 batch 慢于单源参考 1.24s/RHS 非 v8 且疑为 host replicated coarse；生产库不变。

- `v20261227112500.txt` — L16 单 rank MG batch 性能闭合：单 rank uniform coarse 改走原生逐 RHS `applyMultigridACoarseSolveQsw`，coarse 11.93→0.148s（80.6×）、batch 19.27→7.51s（2.57×，per-RHS0.94s 优于单源1.24s）；L8 B=18 全项 PASS；负结果 RHS 外层循环重排 16.76s 已回退；生产库 1588537B sha61159d35（host fe777641）；Jobs12041388/12041636/12041956/12042268/12042345。

- `v20261227113000.txt` — §4.E per-RHS active mask/收敛冻结审计（plain done[r]、mixed active[r]、wide-MG conv/est_done、coarse batch tol allreduce 路径均齐全）；facade coarse_assets 与上游 native 拒绝口径一致；无生产库变更。

- `v20261227113500.txt` — torch facade Legacy-MG 移除 levels>2 限制（透传 max_level/dof 给 torch_backend.LegacyMultigrid）、修复 batch=1 逐源 MG report relative_residual/converged；新增 levels=3 tiny 测试，本地 89 tests OK（1 skipped）；无生产库变更。

- `v20261227114000.txt` — mrhs facade 上游差分校验测试（加载参考 pyqcu._mrhs）：有效 give 属性/引用一致 + 15 类非法输入异常类型一致；本地 90 tests OK（1 skipped）；无生产库变更。

- `v20261227114500.txt` — torch facade levels=1 support_parity 路由到 LegacyMultigrid（对齐上游），mixed_precision 组合校验补齐 ValueError；新增测试，本地 91 tests OK（1 skipped）；mrhs.py 同步远端，无生产库变更。

- `v20261227114253.txt` — sw-qsw L24-stab88 生产实测 Job12043262（当前生产库 stab25，48CG grid(6,1,1,8)，fresh MG_CACHE_DIR）：load2.836+compact0.281/stout1.921/clover0.884/null4.372/stencil0.666s；12 源 its 48×8+47×4 全收敛 true_rel1.327e-9..5.578e-9；solve_total33.577s/per_src2.798s/check10.345s/prod_total45.683s≤47.492s（余量1.809s，vs AC9R 1.040×）；48/48 rank st0 finite；首次 Job12043052 因旧 mg_cache 自动加载被 bkill 并重跑，记录 fresh 测量坑。

- `v20261227122100.txt` — L24-stab88 完整矩阵生产实测（48CG grid(6,1,1,8)，真实 LIME）：point/wall/laplace-eigen × MG/mixed 共 6 场景全部通过；MG prod_total 45.683/46.986/48.498s、solve 33.577/33.787/37.100s、per_src 2.798/2.816/3.092s；mixed solve 83.754/96.254/103.414s、total 98.452/113.639/119.957s；laplace-eigen 由 48-rank 10×0.12 Stout 提 t=0 空间规范 + 单 rank native Laplacian plain Lanczos 求最低本征对（λ=7.657117468309e-02，true_res=6.608e-7，310 it）；L32 48CG 非均匀 grid(4,2,2,3) tparts[24,24,16] 探针已扩展并提交 Job12045361。

- `v20261227124200.txt` — L32 48 核组非均匀 grid(4,2,2,3) T parts[24,24,16] 实测：eigen Stout boxes Job12045620（load8.366/stout10.406/boxes16/unitarity2.89e-10）+ Lanczos Job12045731（λ7.155126440142e-2，res8.950e-6，400 it）；MG point Job12045361 solve217.645s per18.137s prod249.540s，wall Job12045802 solve208.052s per17.338s prod242.198s，laplace Job12046109 solve236.709s per19.726s prod269.178s（all 48/48 st0 conv1 finite；laplace max_true_rel1.214e-8 略高于1e-8）；point mixed Job12046282 运行中。

- `v20261227124800.txt` — 非均匀 coarse host/native A/B 收尾（Job12043594，L16 grid(2,1,1,3) T parts(12,12,8) 6 rank B=8）：native 逐 RHS 1.884s/true_rel3.553e-14 vs hostfused 2.152s/3.564e-14，maxdiff3.769e-13；默认保持 native，host fused opt-in。

- `v20261227125900.txt` — L32 48 核组完整矩阵收束：point/wall/laplace-eigen × MG/mixed 共 6 场景；MG prod_total 249.540/242.198/269.178s、solve 217.645/208.052/236.709s；mixed total 254.183/246.625/272.145s、solve 226.216/220.841/247.384s、max_true_rel≤4.934e-9；MG 与 mixed 总时长基本持平（1.01–1.02×）；laplace/MG 原 true_rel max1.214e-8 略高于1e-8，MG_TOL=5e-9 Job12047196 重跑得 max5.289e-9/solve249.853s/prod281.746s 全部通过；生产库不变1588537B sha61159d35。

- 2026-12-27 13:17 — 用户新增“先用随机L8/L16与物理L24补齐 PyQCD.einsum 与 PyQCU 全功能/全接口/全数值缺口并更新任务书”任务（§4.F 最高优先）；开始补齐顶层 API、tools、production、native laplace_eigen、mrhs 全接口与 C ABI/einsum 缺口。

- `v20261227144300.txt` — §4.F 顶层 PyQCU 全接口/全数值兼容层：新增 pyqsw/cann/api/lattice/tools/production/smear/solver/torch shim 与五大四阶段门面 + qsw native backend，顶层 103 lazy exports 对齐；本地 4^4/L8 torch 差分 exact，mrhs torch 四组合 diff0/报告 key 一致，95 tests OK(1 skip)；SW 随机 L8/L16 qsw vs torch matvec/lap/eigen diff ~1e-14/1e-15/1e-15，L16 mrhs mixed mass0.1 PASS 49it/rel2.36e-10；物理 L24 顶层 production+stout+matvec+mrhs Legacy-MG 12 源 Job12050807 total72.870s/solve51.743s rel≤5.163e-9 all finite；剩余 applyPlanQcd C ABI、SWPyTorch torch Stout NaN、tune_solver 实机验证待续。

- `v20261227144300.txt` — §4.F 顶层 PyQCU 全接口/全数值兼容层：新增 pyqsw/cann/api/lattice/tools/production/smear/solver/torch shim 与五大四阶段门面 + qsw native backend，顶层 103 lazy exports 对齐；本地 4^4/L8 torch 差分 exact，mrhs torch 四组合 diff0/报告 key 一致，95 tests OK(1 skip)；SW 随机 L8/L16 qsw vs torch matvec/lap/eigen diff ~1e-14/1e-15/1e-15，L16 mrhs mixed mass0.1 PASS 49it/rel2.36e-10；物理 L24 顶层 production+stout+matvec+mrhs Legacy-MG 12 源 Job12050807 total72.870s/solve51.743s rel≤5.163e-9 all finite；剩余 applyPlanQcd C ABI、SWPyTorch torch Stout NaN、tune_solver 实机验证待续。

- `v20261227145400.txt` — §4.F 收尾：qsw Legacy-MG `tune_solver` 实机 L8 11-arm 搜索 searched=True/samples=11/best=bicgstab 0.208s（Job12052071）；L16 mrhs mixed mass0.1 49it rel2.364e-10 PASS（Job12051557）；L16 mass=-0.277 随机近临界 fail-closed 说明。

- `v20261227145700.txt` — SWPyTorch torch 参考 Stout 改用 NumPy fallback（sw_64 自动触发）；SW 随机 L8 Job12052360 qsw vs torch Stout maxdiff8.892e-16、all finite，matvec4.227e-14/lap3.972e-15/eigen3.886e-16/vec3.092e-15/prod0 全 PASS；仅剩余 applyPlanQcd C ABI 与既有 C 性能边界。

- `v20261227151000.txt` — §4.F `applyPlanQcd` C ABI 闭合：移植上游 C++ greedy 规划器（`cpp/einsum/src/{plan_core.cpp,sw_plan.cpp}` + `include/einsum_plan.h`），`make.sh` 用 `swg++ -std=c++17 -mhost` 主核编译并链接；本地临时 dylib 500 随机差分匹配 Python greedy；SW 计算节点 Job12053064 固定 12 例/`_native.plan` 3/3/随机 120/120/数值回归 44/44 全 PASS；C4 278/278 保持；仅余既有 C 性能边界。

- `v20261227152500.txt` — qsw Legacy-MG facade `outer='fgmres'` 支持：新增 `_qsw_legacy_mg_outer_words` 编码（bicgstab 历史 raw0 默认保留；fgmres 写 FGMRES|MR|encode_mu_post；CA-GCR/Chebyshev/levels>2 fail-closed）；本地新增单测；SW L8 Job12053656 同参 bicgstab/fgmres maxdiff0/its2/rel5.629e-6 finite、fgmres 默认 its2 rel1.102e-5、CA-GCR NotImplementedError，total12.284s PASS。

- `v20261227155400.txt` — L32 48CG 非均匀 MG 性能优化：根因 `dslash_fuse_ok` 限制 Gy/Gz=1 使 post-smoothing 退回逐 RHS 标量；新增 `dslash_batch_fuse_ok` 启用任意 4D 分块 batch fused Schur + `gauge_time_cache`；2-iter profile post3.171→2.491s/solve6.033→5.327s；全生产 point/MG 12 源 Job12054519 its/true_rel 不变、solve217.645→180.158s(-17.2%)、prod249.540→211.077s(-15.4%,1.182×)、48/48 st0 finite，反超 mixed point 1.204×；最终库 1588580B sha `b60743fd…` smoke Job12054965 同残差；备选 grid(16,1,1,3)/factors(2,4,4,4) Job12054767 2-iter solve4.462s 待全收敛。

- `v20261227160000.txt` — L32 batch fused Schur 优化多 rank 门禁：L8 4-rank grid(2,2,1,1) mrhs qsw Legacy-MG（mixed c64 fine, mg_grid(2,2,2,2), 2 随机源）Job12055290 batch B=2 vs 单源 B=1 maxdiff=0.000e+00、its[1,1]、rel1.02e-7/1.01e-7、finite=True、ok=True；最终库 sha b60743fd…。

- `v20261227162500.txt` — L32 v8 Gy/Gz 扩展 + 备选 grid 全验证：`qsw_simd_v8_ldm.h` 补 Gy/Gz compact halo，host/slave 解除 Gy=Gz=1；L8 4-rank Gy=2/Gz=2 Jobs12055964/12056009 batch vs single maxdiff0/its1/rel1e-7；L32 2-iter profile Job12056033 post2.474→1.155s/solve5.345→4.000s；全生产 point/MG 12 源 Job12056115 its/true_rel 逐项一致、solve133.706s(-25.8% vs 无 v8)/per11.142s/prod166.186s(-21.3%)、48/48 st0 finite、对 mixed 1.529×；库 1588636B sha a5a3c1a8…；备选 grid(16,1,1,3) 全生产 Job12055593 solve156.634s/prod193.671s/48 st0 finite/true_rel≤5.745e-9 保留备选。

- `v20261227164100.txt` — L32 wall/MG v8 全 12 源生产验证 Job12056638：setup load7.730+0.746/stout3.562/clover1.253/null14.803/stencil1.346s；its=[63,63,60,60,60,63,63,63,62,60,62,62] 与基线一致、conv全1、true_rel 逐项一致（max7.898e-9）；solve126.298s（基线208.052s，-39.3%）、per10.525s、check10.932s、prod158.790s（基线242.198s，-34.4%）、raw169.722s，48/48 st0 finite；对 mixed wall（246.625/220.841s）1.553×/1.748×；库 sha a5a3c1a8…。

- `v20261227171200.txt` — §4.F PyQCU CLI/self-test 接口补齐：新增 `pyqsw/_selftest.py`（torch/qsw 层、独立残差、lattice/MPI/rank 契约）并重写 `pyqsw/__main__.py`（`--selftest`、`collect()`、qsw/einsum 后端状态、保留 legacy `--json`/`--version`）；修复 SWPyTorch 无 LAPACK 的 `check_su3` det（显式 3×3 余子式）；本地 98 tests OK（1 skip）；SW Job12057405→12057891 复测 PASS（torch its87 true_res1.234e-6；qsw its14 true_res3.816e-7；overall PASS）。

- `v20261227172300.txt` — 上游 `test_mrhs_batch_backends` torch 契约测试移植：`test_mrhs_batch_backends_matches_upstream_contract`（outer=fgmres/smoother=mr/mu_pre0/mu_post20，standalone/MG batch vs single 独立残差/相对差/报告字段全 PASS）；本地完整套件 99 tests OK（1 skipped）。

- `v20261227180000.txt` — PyQCU 公共接口/数值契约收尾 + SW mpi4py 兼容：torch_backend 改用 pyqsw.api 类型、TorchLinearOperator 门面、torch solver 上游签名/vdot、_gmres/_laplacian_eigen/_legacy_multigrid shim、LegacyMultigrid with、mrhs torch 身份/动态解析/PYQCU_PROCESS_GRID/close-end、production 残留 pyqcu 导入修复；SW mpi4py after-torch segfault 由 `_mpi_compat` sw_64 fallback 修复（PYQSW_USE_MPI4PY 覆盖）；SW Job12060208 selftest PASS（torch its87 rel1.234e-6 5.294s；qsw its14 rel3.816e-7 0.317s；overall PASS/EXIT0）；本地 102 tests OK（1 skipped）。

- `v20261227183200.txt` — PyQCU torch MPI 分布式契约收尾：torch_backend 复用 shared `_mpi_roll` 上下文并自动 MPI halo 上下文包装 Hopping/Operator，LegacyMultigrid MPI COMM_WORLD+give_grid_size，归约回退 MPI COMM_WORLD，BiCGStab/CG driver 用 shared norm_many/vdot/vdot_many/norm；上游 torch MPI 测试本地 1/2/4 rank 非 strict 6 项全 PASS；本地 103 tests OK（1 skipped）；SW Job12061329 selftest PASS（overall PASS/EXIT0）。
- `v20261227183200.txt` — PyQCU torch MPI 分布式契约收尾（shared `_mpi_roll`/自动 MPI halo 上下文/驱动 global 归约）；上游 torch MPI 测试本地 1/2/4 rank 非 strict 6 项全 PASS；本地 103 tests OK（1 skip）；SW Job12061329 selftest PASS。

- `v20261227185000.txt` — L32 48 核组 laplace/MG v8 全 12 源生产复测：Job12061561 Stout boxes（16 boxes/unit2.89e-10）、Job12061617 Lanczos（λ7.155e-2/res8.95e-6/56.296s）、Job12061681 fresh MG_TOL=5e-9（its=[80×8,66×4]、true_rel max5.289e-9、48/48 st=0 finite，solve148.932s/prod179.981s 较基线 -40.4%/-36.1%，对 mixed 1.661×/1.512×）；L32 48 核组矩阵闭合，队列空。

- `v20261227191500.txt` — 负结果：解除 v8 null-builder Gy/Gz 门禁对 L32 E4 无收益（null15.064 vs14.852s、prod181.671 vs179.981s +0.94%），已恢复生产库 a5a3c1a8 与原门禁；L8 Gy/Gz 4-rank 数值通过；源码未改。

- `v20261227194000.txt` — §4.F 收尾后 SW 随机 L8/L16 顶层门面回归：L8 Job12063853（GAUSS finite、STOUT8.892e-16、MATVEC4.227e-14、LAP3.972e-15、EIG eval3.886e-16/vec3.092e-15、PROD0）与 L16 Job12064007（GAUSS unitarity2.831e-13、STOUT4.750e-13、MATVEC finite、LAP7.161e-15、EIG qsw32.23s vs torch42.21s eval diff1.943e-16/vec2.075e-15）均与 §4.F 基线一致无回归；L16 mrhs mass=-0.277 近临界阶段按配额 bkill；源码/生产库未改。

- `v20261227200400.txt` — PyQSW 0.2.0 发布：用户指令暂停监控器并 push~tag并发布；停止 session monitor 与独立守护 PID18585；版本同步 0.1.0→0.2.0；提交 68915b9 + 附注标签 stab44（follow stab43）推送 origin/gitlab + GitHub 镜像；sdist 1,569,223B sha 9697f650…；twine PASS 并上传 PyPI（JSON 200/clean install 0.2.0）；RTD en/zh 构建 36984535/36984536 success at 68915b9，2×10 页 HTTP 200；本地 103 tests OK。

- `logs/v20261228.txt` — 当前活动任务书（2026-12-28）：§4 全部未闭合项/缺口标【必须全部完成】（G1 BlendingSystem 工作流、G2 native Legacy-MG levels>2/CA-GCR/Chebyshev/coarse_assets、G3 非均匀 fused/混合性能/L32 null、G4 L48 全矩阵、G5 真实 SWPyTorch L16 B1/B3/B5、G6 einsum C 性能边界、G7 私有模块与测试 harness、G8 LDM KPI 审计）；§5 strict-MG/CUDA/KUPL 等 N/A 保留；监控重派 100s Monitor bg9s1n9iz + 独立守护 PID43006；旧 20261227 任务书归档。

- `v20261227230300.txt` — 建立新任务书 logs/v20261228.txt（缺口全量收束【必须全部完成】）；旧任务书交接；监控重派 Monitor bg9s1n9iz + 独立守护 self_monitor_20261228.sh PID43006（PPID1）；docs/core/synchronization/AGENTS/skills/torch_backend 注释/AGENTS 同步；0.2.0 发布基线保持。

- `v20261227233500.txt` — 任务书 logs/v20261228.txt G7 收口（本地无配额）：补齐非 strict 私有 solver/dslash 模块路径 shim（公共入口身份一致；`_laplacian_eigen_mpi` 真实域分解 Lanczos 单/2-rank 4^3 通过）；strict `_multigrid_core`/`_strict_galerkin` 可导入但 fail-closed N/A；LegacyMultigrid hook 契约修复+本地测试；CLI `--version` 对齐 `pyqsw <version>`、collect 显式 N/A kupl/cuda 字段；新增 `pyqsw/testing/simple/` 最小 fixture、DCU/NPU TileLang 入口与 `test_matmul`；适配上游 test_lime_slab(3P)/worker(3P)/failure(2rank×3P)/multigrid_api(4P4S)/cli_selftest(25P2S)/api_contract(6P1S)/mg_cache_reuse2(11P5S)/tilelang(6P)；本地完整套件 107 tests OK(1 skipped)；SW 队列无作业/生产库 sha a5a3c1a8… 不变；会话监控到期重派 b701xqg0z，独立守护 PID43006 存活；队列下一项 G2。

- `v20261228022300.txt` — 任务书 G2 原生 qsw Legacy-MG 扩展收口：cpp/qsw 动态 transfer `e`+通用多级上下文（levels2..5 递归 V-cycle、通用 coarse apply/BiCGStab、FGMRES/CA-GCR、MR/Chebyshev、CA-GCR block_dim bits24..31）与新 `applyMultigridBuildTransitionNullVectorsQsw` ABI；mrhs 全局/ranked/mapping coarse_assets 与 `_legacy_mg_cache` transition 形状/identity/校验；Torch backend SWPyTorch 大 complex sum（32768 精确/49152 ~1e40、real NaN、vector_norm0）与无 LAPACK 分块 Faddeev inverse 修复；L8 Job12079537（L3 fgmres/ca-gcr/cheb/cache diff0，Torch cached L3 diff9.130e-13 relnorm1.743e-15）、L16 Job12079909（L3 fgmres/ca-gcr/cheb/cache diff0，本地 Torch uncached vs native maxdiff8.803e-9 relnorm4.217e-12、Torch CA-GCR maxdiff8.191e-9 relnorm3.923e-12、Torch cached L16 native assets vs native maxdiff1.472e-14 relnorm7.052e-18）；本地 111 tests OK（1 skipped）；生产库 sha63dc2bbe…；队列下一项 G3。

- `v20261228024200.txt` — G3.1 非均匀 coarse 全 RHS fused allgatherv 实验收口（L16 6-rank Job12081114 / L24 6-rank Job12081538 / L32 12-rank 2-node Job12081610）：MPI_Allgatherv 变长全 RHS fused 路径与 hostfused 逐位一致 diff0，vs native maxdiff3.769e-13/1.099e-12/5.452e-13，its/true_rel/finite 一致；耗时全慢于默认逐 RHS 原生（L16 2.221 vs1.936s +14.7%、L24 23.101 vs11.547s 2.00×、L32 36.888 vs14.448s 2.55×），负结果回退补丁；恢复 G2 源码库 1,614,911B sha 8ab0377d…（同源 e87a74eb Job12081245 native L8 12/12 PASS）。

- `v20261228030200.txt` — G6 pyqsw.einsum SW native vs opt_einsum 代表性 A/B（Job12082004，单 rank，13 例，seed20261228/dp/交错中位数，3/5 rounds）：全部正确 diff≤2.05e-12 且比值>1；GEMM/chain/batch/outer/elementwise/reduction 2.30–178.25×（f64 256³178.25×、c128 128³14.42×、chain3 15.53×、bmm16.14×），trace/diag/transpose 小算子1.15–1.27×（<1ms 开销边界记录）；历史生产 GEMM 45–1141× 保持；C4 278/278 PASS；无 C 代码改动。

- `v20261228030800.txt` — G8 SW LDM/资源利用 KPI 审计：远程 ldmreport qsw_ldm_pool225024B/private225088B≤256KiB（swld251656B）；逐项审计 active LDM 内核（dslash tiled/batch/mr/halo、Clover make/apply、Stout、Gauss、MG transfer/ortho/coarse/wide/tagged/v8/SoA）池占用/动态 tile/回退/几何约束；汇总 DMA 28.54/43.61/23.89GB/s、116.85GFLOPS、L24 Job11896528 spawns974/p1/p2/MPI占比及 L24/L32 生产 KPI；无 C 代码改动，生产库 sha8ab0377d…。

- `v20261228031100.txt` — G1 本地参考工作流端口接入与去敏回归：本地保密 adapter（忽略不入库）配置加载/dry-run/CPU smoke 与 pyqsw.einsum 独立 Gram/perambulator 数值交叉校验 PASS（误差记录仅存 data/tmp/blending_pyqsw_port_record.json）；公开新增可选测试 test_local_reference_workflow_optional_contract（env PYQSW_LOCAL_WORKFLOW_PLUGIN 缺失 SKIP）；本地完整套件 112 tests OK（2 skipped）；保密审计通过无 refer staged/上传；无 C 改动，生产库 sha8ab0377d…。

- `v20261228100600.txt` — G3 收口：G3.2 大规模 batch tiling（`applyCloverWideMgFgmresBatchQsw` n_rhs<=8 直通；n_rhs 9..16 默认 tile=8 分块走 v8/fused，n_rhs>16 tile=4）；L16 6-rank Job12090394/12090627 base4.019→cand3.162s（1.271×）、最终库 Job12093850 3.293s；L24 6-rank Job12092238/12092045 26.484→19.315s（1.371×），compare Job12092359 maxdiff5.466942e-12 rel4.210767e-14；L32 48-rank 生产网格 grid(4,2,2,3) Job12093200/12093291 9.940→6.734s（1.476×），compare Job12093400 maxdiff2.469821e-11 rel3.691782e-14；its/conv/true_rel/finite 保持；G3.3 批量 c64 null 内层求解候选（PYQSW_NULL_BATCH=1）逐位 maxdiff0 但 L32 真实 LIME Job12091553 base14.9144-14.9146s vs batch14.9023-14.9030s（-0.08%），E=8 Job12093488 base13.93-14.08s/batch16.25-16.40s 较 E4 9.2s 更慢，nv_iters=0 Job12091682 0.273s 表明内层 S matvec 主导，判定负结果回退 G3.3/debug；最终源码仅保留 G3.2 sha9a6dd30c…，生产库1,614,911B sha3eca94ab…；详见 `logs/v20261228100600.txt`。

- `v20261228115500.txt` — G5 真实 SWPyTorch L16 标准规模 2-MPE 多进程对比收口：B5 compact parity L16 Job12095591 x/t 两分布式路径 8/8 方法 maxdiff0/rel0/finite PASS（x total236.2s op58.6s、t total233.7s op58.7s）；B1 LegacyMultigrid L16 Job12099065 用 G2 原生全局 L16 parity assets 按 x-split 切片（construct59.1s、init0.04-0.23s、solve371.64s、it2、rel3.818823e-5 双 rank 一致、finite/PASS）；B3 build_stencil/build_stencil_mt L16 coarse8^4 256 probes（fine16^4 coarse8^4 E2 selected128×2）Job12099543 MT_FAST27.56-27.70/MT_SLOW46.27-46.42/MT_BATCH20.03-20.14s，maxdiff0/Galerkin0/SHA751a9192…/双 rank PASS；附带 Torch `inverse()` 快速路径修复（整批 linalg.inv/整批 Faddeev 有限优先，非有限才 chunk64）；本地 112 tests OK（2 skipped）；C 库保持 G3.2 sha3eca94ab…。

- `v20261228150100.txt` — G4 L48 全矩阵完成（48CG Legacy-MG + 96CG mixed，12 源 point/wall/laplace）：point/MG Job12100462 solve822.774s/per68.564s/prod986.213s（its67×12/max rel2.730e-9）；wall/MG Job12106389 solve789.627s/per65.802s/prod958.146s（its64×8+65×4/max3.972e-9）；laplace/MG Job12107120 solve855.915s/per71.326s/prod1016.424s（its76×8+62×4/max5.718e-9）；point/mixed Job12104020 solve1061.472s/per88.456s/total1114.349s（max4.561e-9）；wall/mixed Job12105003 solve1053.733s/per87.811s/total1107.887s（max4.989e-9）；laplace/mixed Job12105806 solve1128.003s/per94.000s/total1179.552s（max4.968e-9）；全部 st=0/finite；L48 eigen Job12102790/12102908；LIME full Chroma XML/HMC/SHA256/SciDAC checksum Job12105727/12106248 写入 docs/PyQSW_final_measurements_20261228.xlsx（21 runs/16 sheets/9 charts）；192CG 配额拒绝 ret=-40、48CG mixed Job12102982 bkill、单节点 6CG Job11959654 setup 边界；docs RTD 七页对齐与版本 0.3.0。

- `v20261228151200.txt` — 0.3.0 发布验证：release commit ade47b1 + 附注 tag stab49 推送 Gitee/GitLab、GitHub 镜像 main=ade47b1；PyPI 0.3.0 上传成功（auto-mode 首次拦截后经 AskUserQuestion 用户明确授权“Publish 0.3.0 to PyPI”；sdist 1,598,254B sha256 53a99e6b…，PyPI JSON size/sha 匹配，干净安装 0.3.0 成功）；RTD en build37002175/zh build37002176 finished success at ade47b1，线上中英文各七页 14 页 HTTP200 标题 0.3.0、synchronization 404；本地 112 tests OK(2 skipped)、Sphinx -W/form/data/diff/twine 通过；G4 L48 全矩阵/工作簿/七页文档收口；生产库 sha3eca94ab… 不变；SW 队列空、screen/daemon 存活；本收尾日志提交+附注 tag stab50 (follow stab49)。

- `v20261228154200.txt` — 0.3.0 工作簿 PyQCU stab88 参考数据核对修正：原 baseline 手工摘录 L48 source_count 错误（QCU 4 非1；QUDA 4/2/1 非12）且数值截断；改为直接读取 PyQCU stab88 工作簿 36 行 best_mg+mixed_bicgstab 精确复制（36/36 行 7 列 0 差异）；修复 comparison 表 laplace→laplace-eigen 映射（36 行补齐）、L48 total 比值仅在 source_count 对齐时给出、per-source 用精确 solve/source_count；同步 00_README/11_Evidence_Notes；工作簿修正提交+附注标签 stab51（follow stab50）。

- `v20261228154700.txt` — 0.3.0 工作簿图表修复与扩展：原 9 图表 Reference 误指向 01_Dashboard 空单元格（应为 12_Chart_Data）导致数据区空/图表不可见；修复 data_ws 引用、类别 StrRef 与轴位置，扩展至 20 个性能对照图（L24/L32/L48 solve/per-source/total、L32 baseline-vs-v8+speedup、L48 setup stages、G2 native-vs-Torch、G3.2 A/B+speedup、G5 L16、G6 target/small、G8 DMA、LDM budget）；82 refs 全部非空；工作簿 180,822B；提交+附注标签 stab52（follow stab51）推送 origin/gitlab。

- `v20261228155200.txt` — 澄清 sw-qsw Legacy-MG ≠ PyQCU stab88 best_mg：核对 15_QCU_Config 与 SW runner（best_mg dof[12,20]/mg_grid[4,4,4,4]/mu_pre0/mu_post16-8-6/coarse_c64=1/fine64=1-1-0/CUDA2-4-8 ranks vs sw-qsw E=4/block4/mu_pre1/mu_post28/PYQSW_MG_FINE64=1/tol1e-8-5e-9/max_iter80/restart20/coarse8/tol1e-16/nv3/nv_tol0.1/seed42/SW64 48CG）；工作簿新增 10c_MG_Config_Comparison、更新 10b/README/Evidence notes 标注 NOT config-matched；提交+附注标签 stab53（follow stab52）推送。

- `v20261228192500.txt` — sw-qsw Legacy-MG 扩展测试组实测（default_mg/best_mg × L24/L32/L48 × 24CG/48CG/96CG，18 runs）：L24/L32 12 源 point B8+4、L48 4 源 point B4 临时折中；E=20/block4^4/FGMRES+MR/tol5e-9/restart5/max_iter500/coarse8/tol1e-16/nv3/nv_tol0.1/seed42/PYQSW_MG_FINE64=1；全部 st0/conv1/finite/max true_rel2.799e-9。L24 基本持平（best/default solve 0.982–1.021×）；L32 default 更快（best/default solve 1.281–1.352×、prod1.217–1.274×）；L48 default 更快（solve 1.254/1.278/1.384×@24/48/96CG、prod1.148–1.166×；L48 24CG best Job12117144 solve1324.782s/per331.196s/prod1908.315s/its[61,61,60,60]）；通用最优 default_mg 参数组已设为 `pyqsw.mrhs`/`pyqsw.qsw.mrhs`（qsw/torch）新默认预设（dof12,20/mg_grid4^4/fgmres/mr/mu_pre0/mu_post20/nv_tol0.1/restart5/coarse_max_iter8/coarse_tol1e-16/coarse_tol_factor1e9）；工作簿 17 表 26 图表（13_Extended_MG_Scaling 18 行 + 6 扩展图）；远程生产库未改 sha3eca94ab…。

- `v20261228194000.txt` — 扩展实测与 default_mg 预设固化收尾：代码默认签名（`pyqsw/qsw/mrhs.py`、`pyqsw/_mrhs.py`）改为 dof(12,20)/mg_grid(4,4,4,4)/FGMRES+MR/mu_pre0/mu_post20/nv_tol0.1/restart5/coarse_max_iter8/coarse_tol1e-16/coarse_tol_factor1e9/min_size4；Torch mixed 路径防 outer 硬限制并对齐上游；兼容测试显式 legacy/new 配置+新增默认预设断言；工作簿重建 196,801B/17 表/26 图（26/26 引用非空）；docs/README/AGENTS/skills/任务书同步；本地 113 tests OK（2 skipped）、默认预设 Torch 4x4x4x8 smoke finite、Sphinx -W en/zh、form/data/diff/large-file 全通过；commit 6c167bf + 附注标签 stab54（follow stab53）已推送 origin/gitlab、GitHub 镜像 main=6c167bf HTTP200；tag-chain PASS 56 managed tags；SW 队列空、screen 保活；远程库未改 sha3eca94ab…。

- `v20261228195500.txt` — PyQSW 0.4.0 发布验证：版本同步 0.3.0→0.4.0（pyproject/__init__/Sphinx conf/overview/install/README/docs）；README、supplement 0.4.0 发行说明、core 参数表+quickstart 示例+`_mrhs.py` docstring 同步新 default_mg 预设和扩展实测；release commit 16c5ac1 + 附注标签 stab56（follow stab55，tag 对象 dd96d314…）推送 origin/gitlab，GitHub 镜像 main=16c5ac1 HTTP200；PyPI 0.4.0 上传成功（auto-mode 首次拦截后经 AskUserQuestion 用户明确选择“Publish 0.4.0 to PyPI (Recommended)”），sdist 1,599,274B sha256 b6038018526635d4c7946d5a03bb0f810bf4d653a41e709b0f4b0a59332cd83f/228 members/twine check PASSED，PyPI JSON size/sha 匹配，干净安装 0.4.0 与 inspect.signature(pyqsw.mrhs.give) 新默认预设验证通过；RTD en build37007311/zh build37007312 finished success at 16c5ac1，中英文七页14页 HTTP200、标题0.4.0、synchronization 404；本地 113 tests OK（2 skipped）、Sphinx -W、form/data/diff/large-file 全通过；远程生产库 sha3eca94ab… 不变。注：0.4.0 的 default_mg 预设随后被用户更正并以 0.4.1 修正。

- `v20261228212000.txt` — SW-tuned best_mg 扩展重测与 pyqsw tune 修复：按用户更正 best_mg=SW tune 得到的 qsw-mg 自身配置（E4/dof12,4/block4^4/FGMRES+MR/mu_pre1/mu_post28/restart20/max_iter80/tol5e-9/coarse8/tol1e-16/nv3/nv_tol0.1/seed42/PYQSW_MG_FINE64=1），重跑 L24/L32/L48 × 24/48/96CG 共 9 best_mg run（L24/L32 12 源 B8+4；L48 4 源 B4，L48 24CG best B2+2 内存适配），全部 rank st0/conv1/finite；SW-tuned best/default solve L24 1.349–1.357×/L32 1.720–1.950×/L48 1.010/1.632/1.251×；设为 qsw/torch 新 default_mg 预设 dof(12,4)/mg_grid4^4/fgmres/mr/mu_pre1/mu_post28/restart20/coarse8/tol1e-16/factor1e9/min_size4；修复 pyqsw.tools.tune pyqsw.tune.v1 schema/pyqsw.solver.*.csv/pyqsw-tune.json/pyqsw_version、solver_tune schema；修复 mrhs.tune_solver SW outer编码/前置fgmres-mu28-pre1共12臂/多rank MPI-MAX+集体验收+rank0缓存；修复 _mpi_compat SW fallback Allreduce collective 死锁；SW 单 rank Job12121349（best fgmres-mu35/samples12/cache hit/应用run finite）与 2 rank Job12122425（两 rank 同 best fgmres-mu20/cache hit/应用run finite 一致）PASS；本地 115 tests OK（2 skipped）、tune契约 31 passed；工作簿 13_Extended 18行更新；远程库 sha3eca94ab… 不变。

- `v20261228212500.txt` — PyQSW 0.4.1 发布验证：修正 0.4.0 默认预设为 SW-tuned qsw-mg best_mg，扩展重测、工作簿/文档/supplement 0.4.1/core/quickstart/auxiliary自动调优章节与 docstring 同步；release commit c9334c6 + 附注标签 stab58（follow stab57，tag 对象 40a679e1…）推送 origin/gitlab，GitHub 镜像 main=c9334c6 HTTP200；PyPI 0.4.1 上传成功（auto-mode 经 AskUserQuestion 用户选择“Publish 0.4.1 to PyPI (Recommended)”），sdist 1,600,224B sha256 7d3d385d0ae135bc567eaf540a55146dac6c2cabf91e60a00da226ee20ef2707/228 members/twine check PASSED，PyPI JSON size/sha 匹配，干净安装0.4.1+新默认签名+dof(12,4)/mu_pre1/mu_post28/tune命名验证通过；RTD en build37009305/zh build37009306 success at c9334c6、线上中英文七页14页 HTTP200 标题0.4.1、synchronization 404；本地115 tests OK（2 skipped）、Sphinx -W/form/data/diff/large-file全通过；0.4.0 保留但已被0.4.1取代。

- `v20261228215000.txt` — 实测工作簿整合 default_mg（旧, pre-stab58）与 best_mg 及图表更新：按用户“像 PyQCU-stab88 一样汇总、整合 default_mg(旧,stab58前)/best_mg、更新图表数据、不要过时数据”；02_Summary_Matrix 36 当前 cell = 9 default_mg(旧扩展) + 9 best_mg(SW-tuned扩展) + 9 best_mg(生产 wall/point/laplace) + 9 mixed_bicgstab；旧 legacy_mg 统一为 best_mg 并补齐 L32/mixed 缺失配置字段；03/04/05/06/09 明细整合 39 行（含 3 行明确历史 pre-v8 baseline）；07 新增 9 行扩展对比且 G7 112→115 tests；10c 增加 old default_mg 第5列、10b 0.4.1+best_mg；12/01_Dashboard 更新为 29 图（17 表），9 生产图用 best_mg 现测值、9 扩展图（solve/per-source/total × L24/L32/L48 ×24/48/96CG，default_mg old vs SW best_mg）用最新重测数据 + L32 v8/L48 setup/G2/G3.2/G5/G6/G8/LDM；全部 val/cat 引用 0 bad；工作簿 220,523B/17表/29图；docs supplement/AGENTS/skills/任务书同步；代码/0.4.1 不变，C 库 sha3eca94ab… 不变；提交+附注标签 stab60（follow stab59）推送。

- `v20261228222000.txt` — 实测工作簿去歧义与补全对比/图组/图注：按用户反馈统一全簿批次记号为 B8+4/B4/B2+2/B12 (tile=8)（02 批次、10b our_batch、13 raw、G3.2 标签、10c/README/图例；10_Baseline 保留 raw 并加 reference_batch_semantics；无裸 8+4/2+2/B12）；10_Baseline 36→54 行全参考（含 default_mg）；10b 40→72 行（全部 36 当前 QSW 行 × qcu/quda，含 CG/role/batch/source_count/aligned-only ratio，全标 NOT config-matched）；新增 10d_QSW_Coverage 27 家族显式 CG 缺口；修复 10c 重复第 6 列并补全 old default_mg；图表 29→44（生产 9 + CG group 15 含 6 speedup + PyQCU 对比 9 含所有当前 QSW CG 组 vs qcu/quda + evidence 11），每图标题/01_Dashboard 可见图例/新 14_Chart_Annotations 44 行（配置/源数/硬件/边界/数据引用）；工作簿 262,971B sha 132c39cc… /19 表 /44 图 /0 bad refs；docs/README/AGENTS/skills/任务书同步；代码/0.4.1/C 库不变；提交+附注标签 stab61（commit 46ecc89…，tag 对象 9e604832…，follow stab60）推送 origin/gitlab（远端 main/tag 一致、GitHub 镜像 main=46ecc89、RTD en 37010655/zh 37010656 finished at 46ecc89）；push 验证日志/状态同步提交+附注标签 stab62（follow stab61）推送。

- `v20261228223700.txt` — 修正 stab61/stab62 附注标签消息格式：按用户“最近两次 tag-message 格式错误”反馈，将两标签消息改为 `follow <prev>, 1. ...; 2. ...; 3. ...; [claude code].`（去掉 tag 名前缀并补 `[claude code].`）；用户授权后 force-with-lease 更新 origin/gitlab；stab61 新 tag 对象 9e604832…（commit 46ecc89…），stab62 新 tag 对象 6405af4d…（commit 5ab50f9…）；同步文档/日志/skills 旧 hash 引用；代码/0.4.1/工作簿/C 库不变；sync 提交+附注标签 stab63（follow stab62）推送。

- `v20261229130200.txt` — `~form` 形式治理审计与稳定交付：审计顶层目录/根入口/命名/AGENTS/标签边界/docs/logs/data/子库/技能索引全合规；本地 form-audit PASS（2 技能目录，2 豁免）、form-audit.test PASS、data-tracking exit0、snapshot verify exit0、git diff --check exit0；整改 AGENTS 快速验证改本地包装器、测试入口补 test_pyqcu_compat/115 tests、form-section 同步 check 最新、skills/AGENTS 更新 env 技能描述、skills/form/SKILL 更新 0.4.1 状态与验证入口、新增 docs/form_audit_pyqsw_20261229.md；功能复现 115 tests OK/2 skipped、pyqsw --json 0.4.1、sdist 0.4.1+twine PASSED、sdist forbidden=0、Sphinx -W EN/ZH PASS；历史旧标签格式差异仅记录不改写；提交+规范附注标签 stab64（follow stab63）推送 origin/gitlab；代码/0.4.1/工作簿/C 库不变。

- `v20261229133700.txt` — `~form` 复跑与 docs 索引整改：通用审计新增 DOC_INDEX_MISSING 发现 3 个 tracked docs 文件未在 docs/AGENTS.md 索引；新增文档索引表（含 3 个 md 与最终工作簿），根 AGENTS 托管块同步 docs 索引规则（form-agents-sync --check 最新）、skills/form/SKILL 补规则、form audit doc 追加补审；复跑 form-audit PASS（2 技能目录，2 豁免）、form-audit.test PASS、data-tracking exit0、git diff --check exit0、本地 115 tests OK（2 skipped）、pyqsw --json 0.4.1、暂存后大文件闸门通过；提交+规范附注标签 stab65（follow stab64）推送 origin/gitlab；代码/0.4.1/工作簿/C 库不变。

- `v20261229143600.txt` — `~form[新版]` 12 维覆盖审计与整改：`.gitignore` 精确 release 白名单（去 `!*.yaml`）；docs 每侧补 4 guide 脚本至 15 文件、修 aux fence assert、双语围栏字节同步、SW-only block skip、新增 docs_examples 门（ok10/skip12/fail0）、Sphinx -W EN/ZH；新增随包正式测试端口 `pyqsw/test/`（--list 6 cases/--check PASS/--quick 5 PASS 1 SKIP）；`pyqsw-env-switp/SKILL.md` 1261→240 行拆出 measurement-history.md；双语 README 补用户契约；根 AGENTS 托管块同步 docs 15 文件/正式测试/历史注释与 logs 例外；C ABI 65/65+7/7、tag-chain PASS 67、sdist 233 members/twine PASSED/forbidden0/SOURCES 无 /home/；115 tests OK（2 skipped）；提交+规范附注标签 stab66（follow stab65）推送 origin/gitlab；代码/0.4.1/工作簿/C 库不变。
