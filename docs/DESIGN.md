# GPU Turbo 0.3.9 设计

> 本文说明此版本的行为。实际部署版本、权限和可用资源以目标节点为准。安装客户端不会升级节点。操作入口见 [README](../README.md)，各平台接入见 [PLATFORMS](PLATFORMS.md)。

## 0. 从哪里开始

计算节点负责排队、资源授予、运行与记账。工作站通过 SSH 查询或提交实验。管理员显式维护节点程序和策略。

| 要解决的问题 | 入口 | 影响范围 |
|---|---|---|
| 当前工作站的命令会做什么 | `gtb capabilities --json` | 只读本机程序能力，无需配置节点 |
| 离线查看最近一次观测 | `gtb status --cached --json` | 只用本机缓存，不联系节点。用采样时间判断是否过期 |
| 任务为什么排队 | `gtb why ID` | 查询已有任务，另取当前资源样本 |
| 上次投递是否得到确认 | `gtb pending [--project PROJECT]` | 只列本机记录。核对请求号、目标和涉及的全部作业 |
| 确需重发或推进本地依赖 | `gtb retry REQUEST` | 仅处理指定原请求。数组的一次请求可能包含多个作业 |
| 刷新本机缓存 | `gtb pump` | 读取状态和事件。不会补投、搬迁、部署或回写策略 |
| 维护节点 | `gtb install --admin` 另装 `gtb-admin` | 仅供有管理权限的人操作，命令及作用见 §10 |

0.3.0 的普通查询允许更新工作站的快照、游标和会话记录。查询不会在计算节点启动服务、提交任务、改策略或更新程序。**旧客户端仍按旧逻辑工作**，排查时先确认命令实际指向的版本。

## 1. 目标与非目标

| # | 现象 | 根因 | 对策 |
|---|---|---|---|
| P1 | 两个 agent 同时看到“空卡”同时起任务，OOM | 看 nvidia-smi 到显存真正被占之间有窗口，没有预留 | 每机一个授予者，授予即记账，事务化 |
| P2 | 强调“最大化用算力”后 agent 仍闲置大量算力 | 串行习惯、只盯一台机器、整卡独占、等任务时空转、卡空了忘记接着用、没人告诉它有空卡 | §2 |
| P3 | 卡被占着不干活 | 服务忘关、任务挂死、预留不用 | 认领 TTL、idle-timeout、空转事件 |
| P4 | 不知道谁在用哪张卡、用了多少 | 没有账本 | 每卡租户表 + 租约账本（记卡） |
| P5 | 共享机器上有别人的进程 | 不受控 | 只观测、绝不触碰；按驱动实报的可用显存加余量挤卡 |

GTB 不抢占、驱逐其他用户的任务，不做源码快照，也不协调不同 Unix 账号的队列。显存按租约记账，仅开启 `mps_mem_limit` 且满足 §8.5 条件时由 MPS 限制单个客户端的用量。

## 2. 利用率驱动（P2，一等目标）

调用方选择可用主机、提出资源需求和依赖，控制端根据快照选择初始目标，节点按实况授予资源。

1. **批量与依赖**。`gtb submit` 支持 `--array`、`-f jobs.jsonl`、`--after`。节点已接收的同机依赖自动推进。仅保存在工作站的 `held` 请求要显式推进（§9.3）。
2. **并行度由调度器定**：`--gpus 1-4` 表示“给多少用多少”，授予时取当下能给的最大值，实际卡数经环境变量下发。
3. **选择主机**。控制端在可选机器的快照上模拟分发。排队后其他节点空闲不触发搬迁（§8.4）。
4. **默认共卡；不知道多大就先占后让**：声明了 `--vram` 按声明记账；没声明的先用画像，没有画像就拿走一张卡当时的全部可用显存，稳定后把预留缩到实测峰值附近（§6.4）。
5. **授予即启动**：batch 任务自带命令，卡空出来直接起。只有 reserve 需要 agent 认领，认领有 TTL。
6. **空槽和事件**。通过 `gtb capacity` 查看可用资源，通过 `gtb wait` 和 `gtb events` 等待、读取事件。宿主不会因安装本版而注册钩子。
7. **占而不用自动回收**：§6.6。
8. **公平但不留空**：同优先级内按项目轮转，工作守恒（§7.1）。
9. **账本暴露浪费**：`gtb report` 给出“队列为空时的空闲 GPU 小时”“预留显存 vs 峰值显存”，任务结束事件带 `reserved / peak` 和下次该填的 `--vram`。

## 3. 架构

| 组件 | 负责的状态与操作 |
|---|---|
| `kernel/` | 纯函数，计算可用量、选卡顺序和调度结果。控制端用于模拟，节点作最终决定 |
| `controller/` | 通过 SSH 查询和投递，保留本机请求、事件游标、任务位置和快照 |
| `node/query.py` | 读取已运行节点的状态。兼容旧节点的路径见 §8.3 |
| `node/rpc.py` | 节点的请求入口。实验写操作与管理操作分别校验 |
| `node/daemon.py` | 每台节点由唯一调度进程持锁，循环探测、核账、授予资源。SQLite 保存权威记录 |
| `node/supervisor.py` | 每次运行由单独的监督进程管理，写启动和退出记录 |
| `controller/admin.py` | 管理员单独调用的部署、策略与服务维护命令 |

工作站离线时，节点已接收的任务仍可运行。各工作站不共享待发目录，更换工作站前要核对原端请求和节点回执。

## 4. 硬不变量（每条都要有测试）

- **I1 单一授予者**：每台机器只有一个 daemon（持有 `daemon.lock` 的 flock）。只有 daemon 授予。一次授予是一个 `BEGIN IMMEDIATE` 事务，以 `state='queued'` 为条件更新，影响 0 行就跳过；batch 任务的 run 记录在同一事务里创建；预留量从提交那一刻起计入。真实 GPU 只对应一个状态目录：`GPU_TURBO_HOME` 只有在同时指定了假 `nvidia-smi`（测试）时才允许改。
- **I2 容量**：授予时对每张被选的卡 `free(g) >= need`，其中
  `free(g) = memory.free(g) − Σ_lease max(0, reserved − observed) − margin(g)`。
  `memory.free` 取驱动实报值（不是 total − used，驱动自己还保留几百 MiB）；容量每卡实时读，不按型号写死。
- **I3 只会多算**：归不到 lease 的显存都已经体现在 `memory.free` 里，同时该 lease 的 `observed` 记 0，预留全额再扣一次。探测顺序固定为“进程 → 整卡 → 进程”，每个进程的 `observed` 取前后两次读数的较小值：进程在两次读数之间无论是增长还是释放，都不会让可用量被高估。
- **I4 绝不碰不是自己起的进程**：supervisor 只向**自己的直接子进程**发信号（它是 subreaper，孤儿子孙会过继给它，逐轮收割）。supervisor 已死时，只在用户显式 cancel 时处理遗留进程，由 daemon 执行（daemon 唯一会发信号的路径）：经 pidfd 打开 → 核对 environ 中本次 run 的 nonce → `pidfd_send_signal`；拿不到 pidfd 就只报告不杀。rpc 进程从不发信号。同 uid 不等于归属（`ucloud`、`me` 是多人共用账号）。
- **I5 主机策略**。卡号范围、卡数、保留空卡和共卡限制由节点生效策略决定（§9.1）。优先级不能绕过限制。大文件目录用主机策略指定的 `scratch`。
- **I6 写操作幂等**。每个写请求携带 `req_id`，同一节点在回执保留期内按该编号重放原结果。已存在的作业编号仍会触发 `duplicate`。各节点独立去重，两端分别新建同名作业会获得不同编号。可重试的操作及边界见 §9.3。
- **I7 lease 一定会结束**：run 的进程全部消失、显式释放、认领超时三者之一。supervisor 死了而进程还在 → orphaned，继续记账直到进程消失。
- **I8 任务不丢**：被接受的任务要么处于可见的非终态，要么进入终态；事件至少投递一次。
- **I9 有序**：排序键见 §7.1。任务因缺 GPU 放不下、而同一轮里排在它后面的**占 GPU 的**任务却被授予，称为“被越过”（纯 CPU 任务的授予不算）；从首次被越过起超过 `starvation_after_s` 仍未启动的任务成为饥饿任务：排在同优先级所有任务之前，并独占它的排空卡，其他任何任务不得落在这些卡上。每台机器同一时刻至多一个饥饿任务（最早入队者）。饥饿任务需要的 CPU 与内存同样受保护：排在它后面的任务不得把可用 CPU / 内存压到它的需求以下。大小相同的积压任务彼此不构成越过，不会因为等得久而变成饥饿任务。
- **I10 崩溃安全**：daemon 在任意点崩溃，重启后经 reconcile 恢复一致。一个 run 的命令最多被执行一次：supervisor 拿到 `run.lock` 后先确认 `started.json` 与 `exit.json` 都不存在（否则直接退出），再原子写 `started.json`，然后 exec；有 `started.json` 就永不补起。
- **I11 保留既有迁移链**。每次迁移使用新的后继编号。查询可沿既有记录定位作业，不发起或代为完成迁移（§8.4）。

## 5. 数据模型

### 5.1 Job

```jsonc
{
  "id": "j-3k9x2m7q",
  "prev": null,                      // 搬迁前的 id（每跳换新 id）
  "group": "g-8f2c1a0b",             // 数组/批次，可为 null
  "array_index": 3,
  "name": "sweep-lr3e-4",
  "project": "demo-proj",
  "profile": "demo-proj/sweep-lr",     // 画像键；默认 project + "/" + name 去掉末尾数字；没给 name 时用“命令里的数字替换成 # 后的哈希”
  "owner": {"session": "…", "agent": "claude-code", "controller": "my-mac"},
  "kind": "batch",                   // batch | reserve
  "command": "python train.py --lr 3e-4",
  "variants": {                      // 每台可选机器上的落地方式；非 floating 只有一项
    "3090": {"cwd": "/data/me/demo-proj", "setup": "source …/activate llm", "env": {}}
  },
  "after": [],                       // 依赖的 job id（宿主机上只含同机依赖；跨机依赖由 controller 持有，见 §9.3）
  "res": {
    "gpus": [1, 1],                  // [min, max]；[0, 0] = 纯 CPU
    "vram_mib": null,                // null 或 0 按历史估值，缺少历史时见 §6.4
    "fixed_vram": false,             // true = 全程保留指定的每卡显存
    "exclusive": false,              // 整张干净卡，之后也不许别人进
    "light": false,                  // 计算轻（常驻服务），优先合卡
    "mps": true,                     // false = 不走主机的每卡 MPS（§8.5）；只在开启 MPS 的主机上有作用
    "cpus": 8,
    "fixed_cpus": false,             // true = 全程保留指定核数
    "mem_mib": 32000,
    "fixed_mem": false               // true = 全程保留指定主机内存
  },
  "tags": ["fp8"],                   // 主机标签约束（全部满足）
  "priority": 50,                    // low=20 normal=50 high=80
  "time_limit_s": null,
  "idle_timeout_s": null,
  "retries_oom": 2,
  "claim_ttl_s": 600,                // 仅 reserve
  "enqueued_at": 1796462400.0        // 首次入队时间，搬迁和重试都保留
}
```

### 5.2 状态机

```
held ──依赖全部 succeeded──► queued          依赖以非成功的最终终态结束 ──► cancelled(dep_failed)   （oom 后重排不是终态）
queued ──grant──► starting ──started.json──► running ──► succeeded | failed | oom | timeout | cancelled | lost
queued ──► cancelled
queued ──migrate_out──► migrating ──migrate_done──► moved          （迁出方终态，带去向与后继 id）
running ──supervisor 死、进程仍在──► orphaned ──进程消失──► lost
oom 且可重试 ──► queued（新 run，保留 enqueued_at）
reserve：queued ──grant──► granted ⇄ running（每次 exec 一个 run）──► released | expired
```

节点端的 `held` 已有目标和前驱记录。工作站也用 `held` 表示尚未选定目标的待发请求。两者的接续方法见 §9.3。

### 5.3 Run 与 Lease

- **run** = 一次命令执行（batch 的每次尝试、reserve 的每次 exec）：`(run_id, job_id, n, command, nonce, state, started_at, ended_at, exit_code, reason)`。
- **lease** = 任务在一张卡上的记账：`(job_id, gpu_uuid, gpu_index, reserved_mib, exclusive, elastic, observed_mib, peak_mib, peak_at, granted_at, released_at)`。释放后保留，作为账本。CPU / 内存记在 job 上。

### 5.4 宿主机存储

SQLite 表：`meta`、`requests`（req_id 去重，保留 24 h）、`jobs`、`runs`、`leases`、`events`（自增 id）、`profiles`（每个键保留最近 5 次完整运行的峰值）、`host_day`（每天的 GPU 秒计数器：total / leased / external / idle / idle_while_queue_empty）。

路径：

- 代码：`~/.local/share/gpu-turbo/gpu_turbo.pyz`。
- 状态：`~/.local/state/gpu-turbo/`：`state.db`、`daemon.lock`、`daemon.log`、`policy.json`、可选的 `local.json`、`wake`、`runs/<run_id>/{run.lock,started.json,exit.json,cancel}`。
- 日志：`<log_dir>/<run_id>.log`，`log_dir` 来自主机策略。终态 run 的日志与 run 目录保留 `log_retention_days`（默认 7）天后由 daemon 清理。

## 6. 资源记账

### 6.1 探测（每个 tick，按这个顺序）

1. `nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv,noheader,nounits`
2. `nvidia-smi --query-gpu=index,uuid,name,memory.total,memory.used,memory.free,utilization.gpu --format=csv,noheader,nounits`
3. 再跑一次第 1 条；每个 (pid, 卡) 的显存取两次的较小值，只出现一次的按 0
4. `nvidia-smi pmon -c 1 -s u`（每进程 GPU 利用率；取不到的记为未知）
5. `/proc/meminfo`、`/proc/stat`、相关 pid 的 `/proc/<pid>/environ` 与 `/proc/<pid>/stat`

每条命令默认超时 10 秒。设备编号或 UUID 冲突、显存读数超出容量、利用率越界、行损坏时，本轮暂停向涉事卡授予任务。整条 GPU 查询失败时保留已有 lease，暂停新的 GPU 授予。CPU 任务、认领到期和任务收尾照常进行。

### 6.2 归因

计算进程带有活跃 run 的 `GPU_TURBO_NONCE` 时，其显存归到该 run 在这张卡上的 lease。vLLM 等程序的 worker 改写进程名后，标记可能从 `/proc/<pid>/environ` 消失。对环境可读但没有标记的计算进程，沿同一 UID 的父进程查找最近的标记，并核对父子关系和进程启动时间。遇到旧标记、GTB 服务进程或无法核实的父子关系时停止。无法归到本卡 lease 的显存计作外部占用。祖先进程的标记只用于设备记账，孤儿进程的识别和发信号仍须核对进程自身的标记。

例外：本机 daemon 起的 MPS server（environ 里的 `CUDA_MPS_PIPE_DIRECTORY` 在 `mps_dir` 之下）是调度器自己的开销（每卡约 30 MiB），不算外部占用，也不从 `memory.used` 里算成未归因显存；这张卡在快照里带 `mps: true`。MPS 客户端（同样带这个 pipe 变量，但进程名不是 `nvidia-cuda-mps-server`）是任务进程，显存照常按 nonce 归因；`pmon` 把 MPS 的计算都记在 server 上、客户端一栏为 `-`，所以客户端的利用率取整卡利用率作为上限：卡闲时能判定空转，卡忙时不判定。

### 6.3 可用量与卡的分类

- `external(g)` = 外部进程显存之和 + max(0, memory.used − Σ 全部进程显存)。
- `margin(g) = vram_margin_mib`；`external(g) > clean_threshold_mib` 时再加 `foreign_headroom_mib`。
- 卡的分类（每轮计算一次）：
  - **closed**：策略禁用 / 本轮探测失败 / 有 exclusive lease / `free < 0`（超卖）/ 是别的任务的排空卡。
  - **clean**：没有 lease 且 `external <= clean_threshold_mib`。
  - **own**：有 lease 且 `external <= clean_threshold_mib`。
  - **ext**：`external > clean_threshold_mib`。
- CPU 可排核数为 `ncores − cpu_reserve − max(busy, busy_ema) − reserved_unused`。`busy` 是最近一个整机采样区间的忙核数，`busy_ema` 是平滑值。`reserved_unused` 只累计仍须保留的未用核数。可借用的未用核数记作 `elastic_unused`，已体现在可排量里。
- 主机内存的未用量为各活跃任务的 `max(0, mem_mib − observed_rss_mib)`。其中可借用的合计记作 `elastic_unused_mib`，仍需保留的合计记作 `reserved_unused_mib`。未测到有效常驻内存（RSS）时按零抵扣，并保留完整请求。
- 以 MiB 为单位，记物理内存为 T，策略系统预留为 R。所有满足条件的任务合计最多借出 `floor(T / 20)`，其余未用额度继续保留。`headroom_mib = max(floor(T / 10), R + elastic_unused_mib)`。即使全部借出额度同时被原任务用回，仍为系统保留至少 R。
- `committed_mib = Σ max(申请量, RSS)`。所有活跃任务都参加总量检查，包括按固定额度运行、启动中和失去监管的任务。按实测计费的 `managed_mib = Σ RSS + reserved_unused_mib`，与 `elastic_unused_mib` 相加等于 `committed_mib`。
- `commit_limit_mib` 取物理预算 `T − max(floor(T / 10), R)` 与可选的 `cgroup_limit_mib` 中较小值。控制端落位和节点授予使用同一预算。
- `free_mib` 取 `MemAvailable − headroom_mib − reserved_unused_mib`、`commit_limit_mib − committed_mib`、可选的 `mem_limit_mib − managed_mib` 及下述控制组余量中最小值。可排量不为正时停止新增授予，包括零内存申请。已有任务继续运行。

**控制组。** 宿主机按调度进程的 PID 读取 `/proc/<pid>/cgroup`，沿 `/sys/fs/cgroup` 可见的 v2 层级逐级检查。每级取有限的 `memory.high` 和 `memory.max` 中较小值作为 C。GTB 把系统的节流线也作为新任务排布边界，文件语义见 [Linux cgroup v2 内存控制器](https://docs.kernel.org/admin-guide/cgroup-v2.html#memory)。

父组用量已含子组。以下各项分别跨层取最小值，换算成 MiB 向下取整。

- 总额度 `cgroup_limit_mib` 取 C，约束任务承诺总量。
- 即时余量 `cgroup_free_mib` 为 `C − max(0, memory.current − 可回收缓存)`。本版节点按 `max(0, active_file + inactive_file − file_dirty − file_writeback)` 估算干净文件缓存，数据缺失时不扣。`cgroup_room_detail` 记录最紧一层的名称、上限、当前用量和扣除量。旧版 0.2.25 节点直接扣除全部 `memory.current`，单独更新客户端不会改变这项计算。
- `cgroup_growth_mib` 取 `C − anon − shmem`，包含同组其他进程对匿名内存和共享内存的占用。再减去所有活跃任务尚未用到的申请量，给后期增长留出空间。两项用量来自 `memory.stat`，缺项时用 `memory.current` 代替两者之和。

没有读到有限额度时沿用整机和策略检查。后期增长按估值预留，文件缓存未必可及时回收。进程超出申请、其他负载增长或任务迁入另一控制组仍可能导致内存压力。

### 6.4 一个任务要多少显存

普通任务显式填 `--vram 0` 时按未声明估值处理，已有队列沿用同一规则。`--fixed-vram` 要求正数。

| 情形 | 需要 | 预留 | 之后 |
|---|---|---|---|
| `--vram V` | `free >= V` | V | 普通任务默认弹性 |
| 未声明，有过实测峰值 | `free >= est`，`est = ceil(max(最近峰值) × 1.15) + 512` | est | 普通任务默认弹性 |
| 未声明，无有效历史 | `free >= 0.5 × total` | 该卡当时的全部 free | 普通任务默认弹性 |
| `--fixed-vram V` | `free >= V` | V | 本次运行全程保留 V，超额已用仍计入物理占用 |
| `--exclusive` | clean 卡 | 该卡当时的全部 free，卡关闭 | 不缩 |

- **稳定后释放余量。** 普通批任务运行至少 `settle_min_s`（默认 180 秒），每张卡的实测峰值连续 `settle_window_s`（默认 300 秒）没有增长，且本次采样仍能归属到正的显存用量时，可将高出的预留降到「本次该卡峰值与同一画像最近五次峰值的最大值 + 512 MiB」，上限为物理卡容量。交互式 `reserve/exec`、独占任务、OOM 重试、标记为 `no_shrink` 的画像和设了 `elastic: false` 的主机保留原额度。升级后正在跑的任务沿用各自已记录的峰值和时间。
- **峰值回升。** 超出预留时，自动记账的任务临时扩到 `max(ceil(实测 × 1.15), 实测 + 512 MiB)`，上限为物理卡容量。已释放过余量的弹性任务再创新高且进入 512 MiB 余量时也会这样扩容。再次稳定后可以继续释放。可排量为负时关闭共卡并发一次 `gpu.overcommit` 通知；已运行的任务继续执行。
- **一次出事即收回**：某张卡上有 run 以 `oom` 结束 → 该卡上所有瘦过身的 lease 立即恢复为整卡预留（卡关闭，直到它们结束）并取消 elastic，对应画像标记为不再瘦身。
- 已经开始共卡后，新阶段仍可能出现历史中没有的显存尖峰。已知后期有大峰值、且必须保证其额度的任务可以用 `--fixed-vram`。

### 6.5 OOM

run 非零退出且日志尾部 64 KB 命中 **CUDA 显存** OOM 特征（如 `CUDA out of memory`、`torch.OutOfMemoryError`、`CUDA_ERROR_OUT_OF_MEMORY`、`CUBLAS_STATUS_ALLOC_FAILED`；主机内存不足不算）→ `oom`。若还有重试次数，且它出事时不是独自占着一张干净卡 → 重新入队：`vram := max(本次申请量, 预留, 峰值) × 1.3`（封顶为本机非 ext 卡里 `free + used − external − margin` 的最大值，即一张卡清空后真正给得出的量）、不再 elastic、保留 `enqueued_at`；下一次不进 ext 卡，也不回出事的那张卡（除非它已经是 clean）。独占干净卡仍 OOM → 终态，不重试。

### 6.6 空转与回收

- reserve：没有活跃 run 且距 `max(granted_at, 上一个 run 结束)` 超过 `claim_ttl_s` → `expired`。
- 每进程 GPU 利用率 <3% 持续 `idle_warn_s`（900）→ `job.idle` 事件（利用率未知的进程不判定）。任务设了 `idle_timeout_s` 则到时终止（没有默认值）。orphaned 的 run 不自动终止，只响应显式 cancel。
- `time_limit_s` 到期 → 终止，状态 `timeout`。
- 终止的做法只有一种：daemon 在 run 目录写 `cancel` 文件（含原因），supervisor 轮询到后对直接子进程 SIGTERM，宽限 30 s 后 SIGKILL。走 MPS 的 run 在信号之前先结束 GPU 工作，见 §8.5“取消与结束”。

### 6.7 账本（记卡）

- 实时：`gtb status` 每卡一行：容量 / 驱动可用 / 可调度，租户（job、项目、会话、预留、实用、峰值、利用率、起始时间），外部占用（用户、pid、显存）。
- 历史：lease 表（谁、哪张卡、何时到何时、预留、峰值）+ `host_day` 计数器。`gtb report`：各项目 GPU 小时、预留 vs 峰值、排队等待时间、队列为空时的空闲 GPU 小时。

## 7. 调度内核

### 7.1 队列顺序

`share(p)` = 项目 p 在本机运行中 lease 的 `reserved / total` 之和（纯 CPU 任务按 `cpus / ncores`），含本轮已授予的。排序键：

`(−priority, 饥饿任务在前, share(project), last_grant_at(project), enqueued_at)`

工作守恒：只要有任务放得下就放。

### 7.2 一轮调度

```
pass(now):
  snap = probe()
  reconcile(snap)            # run 收尾、依赖解锁、认领到期、observed/peak、瘦身、越界、空转、host_day
  classify cards; compute free
  # 第一阶段：按顺序给每个任务它的下限
  for job in ordered(queued):
      cands = 可用卡（按 §7.3 排好序），去掉 closed 和别人的排空卡
      if len(cands) >= gpus.min and cpu/mem 放得下:
          grant(job, cands[:gpus.min])   # 事务，state='queued' 为条件；随即更新 free、卡的分类、项目份额
      else:
          记录 blocked_reason；若原因是缺 GPU，标记本轮“放不下”
  # 第二阶段：给本轮授予的区间任务（gpus.max > gpus.min）补卡
  for job in 本轮授予的区间任务（按顺序）:
      只从非保留的 clean 卡里补，直到 gpus.max 或没有卡
  # 越过与饥饿
  对每个“放不下”的任务：本轮有排在它后面的任务被授予 → 若还没有 skipped_since 则记为 now
  若本机当前没有饥饿任务：在 now − skipped_since >= starvation_after_s 的任务里取最早入队的一个，
      标为饥饿并圈定排空卡（粘性；排空卡不再可行时重选）
  为新授予的 batch 任务创建 run（与授予同一事务）并拉起 supervisor
```

多卡任务必须在同一台机器上一次给齐下限。排空卡的选法：取 `gpus.min` 张；候选是“扣掉 external 和 margin 后容量足够”的卡（整卡任务的候选还要求 `external <= clean_threshold_mib`），取受管 lease 占用最少的。凑不出就不圈卡，也不标饥饿。

### 7.3 候选卡顺序

| 任务 | 顺序 |
|---|---|
| 普通（计算型） | clean（保留名额之外）→ own（利用率低者先，其次 best-fit）→ ext（同前；需 `squeeze_foreign`）→ 保留的 clean（需等待 >= `reserve_patience_s`） |
| `light`，或队列里有被阻塞的整卡任务时 | own → ext → clean → 保留的 clean |
| `exclusive` | clean → 保留的 clean |
| 未声明显存且无画像 | clean → `free >= 0.5 × total` 的 own 卡 → 保留的 clean |
| OOM 重试 | 同普通，但跳过 ext |

保留量和加卡规则以 §9.1 为准。没有动态加卡策略时，取卡后剩余干净卡数达到 `reserve_empty` 才算未动用保留卡。等待时间从任务到达本机算起。配置了 `gpu_cap_share` 时还要满足外部占用稳定、显存预算和任务类型限制。

**共卡排序。** 空卡按设备编号选择。仅在 own 或 ext 各自内部，先比较最近 120 秒的整卡利用率平均值，越低越优先。相同时依次选择可排显存更少、设备编号更小的卡。准入仍然用当轮实际可用显存和预留记账。该排序不增加利用率门槛。

**自然换卡。** 启用动态扩卡和外部共卡时，若已持卡数和当前上限都等于基础上限，没有退卡，且可用空卡数大于零但不超过开第 1 张额外卡所需的留空数，本轮可调整 ext 内部顺序。优先让 GTB 租约较少的共卡自然释放。同数时选近期整卡利用率较高的卡，再按卡号。整卡利用率只作排序线索，不能据此判断外部进程的实际占比。

先照常计算整轮。若原方案要给该卡加任务，且有其他在用共卡，在同一快照上将该卡排在 ext 末位再算一次。仅当备选方案能避开该卡，且授予作业、顺序、CPU、内存、每项卡数、每卡容量与显存预留、饥饿排空安排均不变时，才采用备选。只提交一次决定。没有合适替代位置时仍按原规则追加。

每轮重新判断。空卡被占、可以正常扩卡或已释放持卡名额时，恢复常规选择。不设置持久排空标志，不预留目标卡，不移动或中断运行中的任务。释放后普通任务优先使用仍合格的空卡，轻量合放与整卡等待规则照旧。

调度进程按设备 UUID 复用原有探测，取最近 120 秒内各次读数的算术平均。窗口覆盖不足、卡消失或探测异常、进程集合改变、单次采样间隔超过 45 秒或单调时钟倒退时重新累计，期间立即使用当前读数。历史只驻留在调度进程内存里。状态中的 `util` 仍为当前值，`util_avg_120s` 为可用的调度均值，缺失或为空表示回退。额外只读查询不会推进窗口。调度进程启动时为未结束或正在启动的运行记录建立 SQLite 局部索引 `active_runs`，避免每次采样和派发反复扫描已结束的历史记录。首次升级需扫描一次运行表，普通查询不建索引。

0.3.7 在节点服务启动时为事件时间、任务终态事件、历次显存分配以及运行记录过期时间建立索引。支持 SQLite JSON 的环境还会索引带依赖项的任务以及历史任务的项目、会话、分组和时间。只对选中的历史结果取回完整任务及分配详情。终态事件按原有规则取最新时间，事件过期后回退到任务记录的结束或入队时间，同一时间按原插入顺序。0.3.8 起按前置任务编号查询下游。首次回填先启用两个触发器，捕获新登记的完整任务以及从空占位写入的完整记录。前置关系在提交时固定。随后只读有前置任务的旧记录，释放读事务后短事务合并去重。完成标记和关系同批提交，标记生效前沿用原查询。没有这些索引的旧库保留兼容查询。等待前置任务时只读取实际依赖的状态。

索引首次建立逐项提交，会产生一次性磁盘读写。普通查询不回填，重启复用索引。数据库仍为第 4 版，保留原有路径、清理期限和失败重试行为。已有 SQLite JSON 表达式索引的库要继续使用支持 JSON 的 SQLite。

**同轮均衡。** 排定本轮全部授予、弹性加卡和排空目标后，只在本轮新开的同型号、同容量空卡之间调整。保留每张卡首项，按首项所属项目、会话、提交组、到达时间、优先级和资源规格分组。只调整匹配首项的后续普通单卡任务，其他规格的位置保持不动。任务较多的卡向接得下的卡每次分一项，差距至多一项或无可行调整时结束。目标卡按完整预留核算。原有作业、外部共卡、预留、独占、轻量、整卡合放、重试、多卡和排空场景不参与。不会增加开卡数、改变本轮启动名单或迁移任何已运行作业。后续新到任务仍按下一轮实际可用显存决定。

### 7.4 CPU

任务实测核数取同一次运行累计 CPU 时间的增量除以采样间隔。先按运行标记汇总各进程的 `utime + stime + cutime + cstime`，再加入该次运行的 supervisor 回收子进程的时间。子进程被回收时，已采过的时间从子进程转到父进程，只计一次。supervisor 自身的 CPU 和 RSS 不计入任务。

连续两次采样至少要匹配一个 PID、启动时间和运行标记都相同的进程。子进程消失和父进程回收可能分属两次采样，累计值至少按持续存活进程的自身增量前进。遇到旧版快照、supervisor 身份变化或累计跳变超出整机能力时，按已匹配进程的自身增量计一次并重建基线。未携带标记的子进程可能要到回收时才能计入，短窗口仍会有波动。整机忙核数独立读取 /proc/stat。

纯 CPU 任务只过 CPU / 内存检查，环境里 `CUDA_VISIBLE_DEVICES=""`。GPU 任务默认 `cpus = min(8, ncores // ngpus)`，同样记账；这个默认值是**软请求**：授予时取 `min(默认值, 当前可用核数)`、下限 1，可用核数不足不会让 GPU 任务排队（CPU 可压缩，让卡闲着的代价更大；机器上别人的进程占满 CPU 是常态）。显式 `--cpus` 与纯 CPU 任务仍是硬约束；软请求同样服从饥饿任务的 CPU 保护。线程数经 `OMP_NUM_THREADS` 等环境变量下发，不绑核。

普通批任务启动满 30 秒后，同一运行的进程在连续两次采样中可识别，整机忙核数也可测时，GTB 将未用的 CPU 额度开放给其他任务。首次采样、启动期、无法确认用量、失去监管、交互式预留及 `--fixed-cpus N` 都按完整授予量记账，已计入整机负载的任务用量从预留中抵扣。禁用主机策略 `elastic` 也会保留完整额度。升级前提交的普通任务在满足相同条件时自动生效。运行中的任务仍可增加线程用量，多个任务同时忙起来时由操作系统分配 CPU 时间。

每个任务启动时都要满足完整的主机内存请求，同一轮授予也按全额扣减。普通批任务使用 `--mem` 时，运行满 30 秒、连续两次采样识别到同一进程（PID、启动时间和运行标记一致）且当前 RSS 为正，才允许按 §6.3 借出部分余额。每轮按最新用量重算，采样丢失时恢复预留。等待依赖或排队时不占用运行额度，饥饿任务的队列保护维持原规则。`--fixed-mem`、交互式 `reserve/exec`、关闭 `elastic` 和未满足采样条件的任务都保留完整额度。CPU 和内存可独立指定固定预留。旧批任务默认参与，`GPU_TURBO_MEM_MIB` 始终保留原请求值。

单项申请达到 32 GiB 或 T 的 10% 时，若已有大任务刚获授、正在启动或启动未满 30 秒，后续大任务排队，其他任务仍按剩余额度判断。系统可用内存不超过 `max(floor(T / 10), R)` 时暂停新授予。可用内存低于该值的两倍且 Linux 内存 PSI 的 `full avg10` 达到 5% 时也暂停。内核 `oom_kill` 计数增加后暂停 60 秒，再次增加会重新计时。缺少 PSI 或 OOM 计数器时其余约束仍生效，首次读取历史计数不触发暂停。

RSS 按可归属的进程相加，共享页可能多计，未携带运行标记的子进程或独立的共享内存文件可能漏计。整机 `MemAvailable` 仍反映系统内存压力。GTB 不会强制收回已借出的内存，多个任务在采样间隔内同时增长仍有 OOM 风险。后期才大量分配内存的任务可用 `--fixed-mem`。

## 8. 宿主机运行时

### 8.1 daemon

- **启动**。调度进程持有 `daemon.lock`。查询发现服务离线即报告。0.3.0 节点的普通写请求也不会拉起离线服务。显式启动和可选的定时保活见 §10。
- **调度周期**。有 `queued` 或 `starting` 时默认 2 秒，否则默认 15 秒。写请求提交后更新 `wake`，调度进程每约 0.2 秒检查一次。
- **升级**。管理员显式部署新程序后，旧调度进程在当前轮结束时退出，再启动新版本。正在运行的 supervisor 继续通过运行目录中的文件与调度进程交互。
- reconcile 对每个 starting / running 的 run：
  - `run.lock` 被持有 → 存活（有 `started.json` 则置 running）。
  - 锁空闲、有 `exit.json` → 收尾。
  - 锁空闲、有 `started.json`、无 `exit.json` → 还有带该 nonce 的进程则 orphaned，否则 lost。
  - 锁空闲、无 `started.json`、已超过 30 s → 重新拉起 supervisor（命令确定没跑过）。
- `boot_id` 变了（机器重启过）→ 所有 starting / running / orphaned 记 lost，lease 释放，队列保留。

### 8.2 supervisor（每个 run 一个进程）

拿 `run.lock`（拿不到就退出）→ `started.json` 或 `exit.json` 已存在就退出 → 设为 subreaper → 原子写 `started.json` → fork 出子进程：`setsid`，stdout / stderr 直接追加到日志文件，exec `bash -c 'cd <cwd> && <setup> && <command>'` → 每 0.5 s：`waitpid(-1, WNOHANG)` 收割、检查 `cancel` 文件 → 主子进程退出后，对剩余直接子进程 SIGTERM、宽限、SIGKILL，循环到没有子进程 → 原子写 `exit.json` → 退出。cwd 不存在等启动失败 → `failed`，原因写明。

下发的环境变量：

```
CUDA_DEVICE_ORDER=PCI_BUS_ID
CUDA_VISIBLE_DEVICES=0,2          # nvidia-smi index；CPU 任务为空串
NVIDIA_VISIBLE_DEVICES=0,2
GPU_TURBO_JOB  GPU_TURBO_RUN  GPU_TURBO_NONCE  GPU_TURBO_GROUP  GPU_TURBO_ARRAY_INDEX  GPU_TURBO_ATTEMPT
GPU_TURBO_HOST  GPU_TURBO_GPUS  GPU_TURBO_NUM_GPUS  GPU_TURBO_GPU_UUIDS
GPU_TURBO_VRAM_MIB                # 每卡预留
GPU_TURBO_VRAM_FRACTION           # 预留 / 卡容量，给 vLLM --gpu-memory-utilization 用
GPU_TURBO_CPUS  GPU_TURBO_MEM_MIB  GPU_TURBO_SCRATCH
TMUX_TMPDIR=<run 目录>            # 任务里起的 tmux server 用私有 socket，不与同账号其他人共用
OMP_NUM_THREADS / MKL_NUM_THREADS / OPENBLAS_NUM_THREADS / NUMEXPR_NUM_THREADS   # 仅当 spec 未自带
GPU_TURBO_MPS=0|1                 # 本次是否走主机的每卡 MPS（§8.5）
```

使用 MPS 时，`CUDA_VISIBLE_DEVICES` 为 GPU UUID，`GPU_TURBO_GPUS` 保留物理卡号。另有 `CUDA_MPS_PIPE_DIRECTORY` 和 `CUDA_MPS_LOG_DIRECTORY`。仅在启用 MPS 显存限制且已声明额度时设置 `CUDA_MPS_PINNED_DEVICE_MEM_LIMIT`。

### 8.3 请求与兼容性

协议 `v=1` 用标准输入传入单个 JSON 请求，标准输出返回一个 JSON 对象。下例依次为查询请求、成功响应和协议错误响应。

```jsonl
{"v": 1, "op": "events", "args": {"cursor": 40}, "client": {"version": "0.3.0"}}
{"ok": true, "result": {"events": [], "cursor": 40}}
{"ok": false, "error": {"code": "version_mismatch", "message": "…"}}
```

| op | 作用 |
|---|---|
| `hello` | 版本、程序内容哈希、策略哈希、服务状态、协议号。新节点还返回 `capabilities` |
| `status` | 完整快照（足够喂给 kernel 做模拟）+ 租户 + 队列；快照超过 5 s 就现场探测 |
| `submit` | 一批 job spec；逐个返回 accepted / duplicate / rejected(原因)。id 已存在即 duplicate。带 `after` 的任务：前驱必须在本机且不是 migrating / moved（否则 rejected，并返回前驱去向），同一事务里把前驱标为 pinned（不可搬迁） |
| `list` / `info` | 查询；moved 的任务返回去向 |
| `cancel` | 按 id / group；queued、held 直接置 cancelled，运行中的写 cancel 文件，orphaned 的按 I4 处理 |
| `exec` / `release` | 在已授予的 reserve 里新建 run（客户端给 run_id，重复即 duplicate）；释放。exec 与认领到期在事务里争同一个 `granted` 状态，只有一个生效 |
| `wait` | 长轮询（<= 50 s）：给定任务到达某状态、或游标之后有匹配事件时返回 |
| `watch` | 一次最多检查 256 个任务状态或会话事件游标，最多等 5 秒。只返回就绪条件的位置，保持既有 `wait` 接口兼容 |
| `events` | 游标之后的事件，按 session / project 过滤 |
| `logs` | 按字节 offset 读取。首段支持 `tail` 指定末尾行数，节点从文件尾按 64 KiB 分块定位，后续按返回的绝对 offset 续读。旧节点忽略该字段时由客户端截取 |
| `migrate_out` / `migrate_done` | §8.4 |
| `report` | 只读汇总资源账本 |
| `set_policy` / `shutdown` | 0.3.0 节点只在 `node admin` 入口接受。经普通 `node rpc` 调用会返回 `forbidden` |

同一控制目录下的等待进程按主机和配置分组，在 `watch/` 发布持锁的临时等待条件。每组同时只有一个进程调用 `watch`。就绪时各等待者按自己的任务或游标读取详情，迁移和退出码仍以节点为准。进程退出会释放文件锁，后续等待者可清理失效条件并接手。没有额外守护进程。

同一控制端同一目标的 SSH 及 rsync 共用文件锁限流，备用别名不增加额度。最多 2 条长轮询、4 条普通读通道和 2 条额外控制通道。写请求和元数据查询也可使用空闲读通道。等锁用时计入 SSH 调用的超时预算。新版本使用单独的复用套接字，升级时旧等待者可按原协议结束。

**只读适配器。** `controller/transport.py` 通过 SSH 发送固定的 `node/query.py`，由远端 `python3 -IBS -c` 导入已安装的节点包。适配器只允许 `hello`、`status`、`list`、`info`、`events`、`logs`、`report`、`wait`、`watch`。0.2.25 也使用此路径，失败时不会改用会启动服务的旧入口。0.3.0 节点的普通 RPC 收到查询时同样走只读处理。

适配器检查既有服务锁、数据库和 WAL 辅助文件，使用 SQLite `mode=ro` 与 `query_only` 读取已提交数据，核对数据库格式与系统启动标记。离线、初始化未完成、需要恢复或格式不符时返回错误。查询不初始化数据库、不执行重启恢复、不触碰 `wake`。普通查询不附带策略哈希，显式传入时仍会校验。

**写操作。** `hello` 的能力列表包括 `readonly`、`node_policy`、`admin`。0.3.0 及以上且声明 `node_policy` 的节点决定策略，新建实验写请求不附带本地策略哈希。部署和策略应用必须分别操作。版本不符时不会自动安装，同版内容哈希不同只提示联系管理员。哈希覆盖节点包中的内核、节点模块和入口。

**旧节点。** 0.2.25 的实验写请求沿用其支持的协议字段，`version` 为 `0.2.25`，`build_version` 记录客户端真实版本。仍用原策略哈希校验。若仅 `mem_limit_mib` 变化，客户端可按节点当前上限重新校验原请求。其他差异持续存在则报错，不向节点推策略。旧节点处理普通写操作时仍可能拉起调度进程。新客户端的管理入口需节点支持，不能假定旧版支持同样的管理命令。

### 8.4 既有跨机迁移记录

0.3.0 的普通 CLI 不再自动发起或续办迁移。旧记录可能处于 `migrating` 或 `moved`，下列协议说明保留字段的含义，供核查历史记录和测试迁移算法使用。

1. `A.migrate_out(j, to=B, successor=j2)`：以 `state='queued'` 为条件 → `migrating`，记录 `to=B` 与后继 id `j2`（controller 新生成），返回完整 spec。
2. `B.submit(spec, id=j2, prev=j)`：幂等；保留 `enqueued_at`、group、array_index、优先级。
3. `A.migrate_done(j)` → `moved(to=B, successor=j2)`。

`info` 和 `wait` 可沿已知后继查找目标任务。未确认的 `migrating` 仍需原负责人核实两端记录。刷新缓存不会替另一台工作站完成迁移，也不能据此判断目标未收到请求。

### 8.5 每卡 MPS（主机策略 `mps`，默认开）

gtb 默认让多个任务共卡，但不同进程在同一张卡上是分时运行的，小 kernel 的任务互相等。CUDA MPS 让同一张卡上的多个进程真正并发，还能给每个客户端设显存上限。0.2.13 起默认开启（不想要的主机设 `mps: false`），宿主机 daemon 给每张需要的卡起一个属于本账号的 MPS control daemon，单卡任务都接进去。

- **谁走 MPS**：主机 `mps: true`，且任务是单卡、非 `--exclusive`、没有 `--no-mps`。多卡任务不走（一个 MPS server 跨多卡、NCCL / CUDA IPC 在 MPS 下的行为尚未验证），`--exclusive` 整卡独占也不需要。CPU 任务不涉及。
- **起停**：派发时如果这张卡的 control daemon 没在应答，就在 `<mps_dir>/<UUID 前 8 位>/{pipe,log}` 下用 `nvidia-cuda-mps-control -d` 起一个（`CUDA_VISIBLE_DEVICES=<UUID>`，环境同 daemon 的服务环境，不带任务的 nonce）。它的 `PATH` 补上 control 所在目录和 `/usr/sbin`、`/usr/bin`、`/usr/local/cuda/bin`：control daemon 按 `PATH` 找 `nvidia-cuda-mps-server`，Debian 把它装在普通用户 `PATH` 之外的 `/usr/sbin`，找不到时 server 一起就以 1 退出、不留日志，所有客户端报 CUDA error 805。卡上没有未结束的 MPS run 满 `mps_idle_stop_s`（默认 600 s）后发 `quit`；`quit` 会等残留客户端退出。主机关掉 `mps` 后，空闲的 control daemon 在下一轮停掉。control daemon 独立于 daemon 存活：daemon 升级、重启后按 pipe 目录收养已在跑的那个，不重起；`gtb-admin uninstall HOST` 会让它们全部 `quit`。
- **起不来就不用**：找不到 `nvidia-cuda-mps-control` 或 `nvidia-cuda-mps-server`、启动失败或 5 s 内不应答，或者（0.2.23）这张卡需要新起 MPS server、本机驱动把 server 的共享内存放在 `/dev/shm`、而 `/dev/shm` 余量不足 64 MiB → 这次 run 改回普通方式启动（去掉 MPS 变量，`CUDA_VISIBLE_DEVICES` 换回物理编号，`GPU_TURBO_MPS=0`），并发一条 `mps.unavailable` 事件（含原因）。已经写出 `launch.json` 的 run（重新拉起 supervisor 的情形）不改启动方式。`/dev/shm` 一条的来历：UCloud 4090 的 550 驱动给每个 MPS server 在 `/dev/shm` 建一个 4 KiB 的命名区域，`/dev/shm` 写满时 server 刚起就退出，control daemon 反复重起，客户端一律报 CUDA error 805（12-14 4090x4 实测）；580、595 驱动用匿名共享内存，不受影响。驱动用哪种，从各卡 `server.log` 最后记下的那种区域判断，查不到时按命名区域处理；卡上已有 server 在服务时，新客户端直接接入，不检查。
- **显存上限。** 主机开启 `mps_mem_limit`（默认 false）、且任务填写了 `--vram` 或 `--fixed-vram` 时，GTB 设置 `CUDA_MPS_PINNED_DEVICE_MEM_LIMIT=0=<reserved_mib>M`，客户端超出即 CUDA OOM（按 §6.5 处理）。上限包括客户端自己的 CUDA context（实测约 200–500 MiB），与 nvidia-smi 按进程记的口径一致。MPS 上限在启动时定下，后续调度预留变化只影响共卡记账。
- **前提**：卡的 compute mode 是 Default（不是 Exclusive Process）；同一张卡上本账号以外的进程、别人的 MPS 不受影响，实测可以共存。
- **取消与结束（0.2.22）**：NVIDIA 不支持在 MPS 客户端还有 GPU 工作时用信号结束它，server 可能因此进入致命错误，把同卡所有客户端一起结束。3090、l40 上出现过 5 次：取消一个任务，同卡别的项目跑了 10 多小时的任务随之报 CUDA 错误退出。所以 supervisor 每次发信号前，先找出本 run 进程树里会被这个信号直接杀死的进程：SIGKILL 是全部进程；SIGTERM 是没有捕获、也没有忽略它的进程。再经该卡的 control daemon 查 `get_server_list` / `get_client_list`，对其中属于这些进程的客户端调用 `terminate_client <server> <client>`。该客户端之后的 CUDA 调用报 `cudaErrorMpsClientTerminated`，随后照常发信号；同卡其他客户端不受影响。自己处理 SIGTERM 的进程不受这一步影响，仍可在宽限期内存检查点、正常退出；宽限期满仍在的进程，在 SIGKILL 前再处理一次。每个进程只查一次，结果追加到 `runs/<rid>/terminate.json`（信号、查过的进程数、每个 server 的客户端数、已结束和失败的客户端）。查询或终止失败只记录，信号照发。supervisor 已死、用户显式 cancel 的 orphaned run 由 daemon 按同样规则处理，对象是核对过 nonce 的遗留进程。已在跑的 run 仍由启动时的 supervisor 代码管理，升级后启动的 run 才会这样结束。
- **观测**：`gtb status` 在开着 MPS 的卡和走 MPS 的 lease 后面标 `mps`；快照字段见附录 A.1。

| 主机策略 | 默认 | 含义 |
|---|---|---|
| `mps` | true | 开启每卡 MPS |
| `mps_idle_stop_s` | 600 | 卡上没有 MPS run 多久后停掉 control daemon |
| `mps_mem_limit` | false | 有 `--vram` 时按预留设 `CUDA_MPS_PINNED_DEVICE_MEM_LIMIT` |
| `mps_dir` | `<状态目录>/mps` | pipe 与日志目录的根；Unix socket 路径限 ~107 字节，过长就改短 |

## 9. controller（控制端）

### 9.1 fleet 配置 `~/.config/gpu-turbo/fleet.json`

```json
{
  "version": 1,
  "defaults": {
    "vram_margin_mib": 512, "foreign_headroom_mib": 2048, "clean_threshold_mib": 256,
    "squeeze_foreign": true, "reserve_empty": 0, "reserve_patience_s": 600,
    "starvation_after_s": 600, "elastic": true,
    "cpu_reserve": 2, "mem_reserve_mib": 8192, "slot_min_mib": 4096
  },
  "hosts": {
    "3090":   {"ssh": ["3090", "lab-3090"], "reserve_empty": 2, "scratch": "/data/me/gpu-turbo",
               "tags": ["ampere", "bf16", "24g", "bigdisk"]},
    "l40":    {"ssh": ["l40", "lab-l40"], "gpus_allowed": [0, 1, 2], "clean_threshold_mib": 1536, "scratch": "/home/me/gpu-turbo",
               "tags": ["ada", "bf16", "fp8", "48g"]},
    "4090x4": {"ssh": ["4090x4"], "scratch": "/dev/shm/gpu-turbo", "log_dir": "/dev/shm/gpu-turbo/logs",
               "tags": ["ada", "bf16", "fp8", "24g", "bigram"]},
    "4090x2": {"ssh": ["4090x2"], "scratch": "/dev/shm/gpu-turbo", "tags": ["ada", "bf16", "fp8", "24g"]},
    "v100x4": {"ssh": ["v100x4"], "scratch": "/dev/shm/gpu-turbo", "tags": ["volta", "fp16", "32g"]}
  }
}
```

`gtb fleet init` 在缺少配置时生成本机示例。使用前核对主机、SSH 别名、标签和路径。示例中的策略值只供说明，实际生效值见节点 `status.policy`。修改 `fleet.json` 或部署新包都不会覆盖节点策略。管理员可用 §10 中的命令比较并显式应用配置。

`mem_limit_mib` 默认 `null`。设置后按 §6.3 的 `managed_mib` 检查软上限，额度不足时留在队列，不结束在跑的任务。MPS 配置见 §8.5。`gtb fleet doctor` 检查连通性、协议、服务、探测工具和策略兼容性，不安装程序或修复配置。

节点管理员可在 `~/.local/state/gpu-turbo/local.json` 设置本机限制。例如 `{"gpu_cap": 6, "gpu_cap_prefer": [4, 5]}`。`gpu_cap` 限制同时持有租约的卡数，多卡任务、范围请求和饥饿腾卡都计入。超过上限时按 `gpu_cap_prefer` 的顺序、再按卡号决定保留哪些卡，其余卡不再授予新任务，等待现有任务结束。排队原因可见 `N-card cap reached` 或 `over the N-card cap, draining`。这些卡在 `status` 中标为 `capped`，`allowed` 为 false。

调度进程每轮重读 `local.json`。这些限制不参与控制端策略哈希，管理员应用 `policy.json` 不会覆盖本机限制。非法配置会令 `gpu_cap` 为 0，策略中给出 `local_error`。

0.2.24 起可在 `gpu_cap` 之上再按空卡数加卡，例如 `{"gpu_cap": 5, "gpu_cap_extra": {"keep_empty": [1, 1, 1]}}`：`gpu_cap` 变为保底张数，`keep_empty` 第 n 项是持有第 `gpu_cap`+n 张卡时要给别人留的空卡数，项数决定最多多开几张（此例最多 8 张）。可选字段及默认值：`empty_s` 600、`cpu_max` 0.85。任务长短和时限不影响能用哪些卡；0.2.24 的 `job_s` 已取消，0.2.25 起写了它按非法字段处理。规则如下。

- **立即加卡**。从 0.3.2 开始，显式配置 `empty_s: 0` 会取消空卡等待与连续加卡的 60 秒间隔。每轮根据当前允许且健康的干净卡数，逐级检查开卡后是否仍满足 `keep_empty`，同一轮可开多张。仍受 CPU、最大卡数、退卡与其他资源约束，外部共卡的稳定期独立生效。升级节点后再设为 0，回退到旧版前先改为正值，否则旧版会拒绝配置并暂停开新卡。
- **计时加卡**。当 `empty_s` 为正数时，沿用原规则。有任务放不下，且连续空了 `empty_s` 的干净卡在开完一张后仍够 `keep_empty`，整机 CPU 占用低于 `cpu_max`，没有卡正在退，距上次加卡满 60 s，才把上限加一。一次一张，只开已空满 `empty_s` 的卡。读不到的卡不算空卡。
- **退卡**：空卡数低于当前张数对应的 `keep_empty` 并持续 60 s 时，选一张卡停止授予，直到空卡够留或只剩 `gpu_cap` 张。先选没有外部进程的卡，因为退掉与别人共用的卡空不出整卡；再选“跑得最久的任务”开始得最晚的那张：任务何时结束无法预知，已经跑了很久的多半还要跑很久。不终止任务；开始退后，即使空卡数回升也退到底，只有持有的卡数已回到 `gpu_cap` 才取消。
- 状态在策略的 `gpu_cap_state` 中给出：`cap` 当前上限、`max` 最多张数、`draining`、`ready`、`empty` 和 `hold`（此刻不能加卡的原因，也附在排队原因末尾）。每次加卡、退卡写入 `daemon.log`；`meta` 表的 `gpu_cap_days` 按天累计空卡为 0 的秒数、多用的卡秒数和加退次数，保留 30 天。超过 2 分钟没有轮询时丢弃旧状态，从头计时。
- 配了 `gpu_cap_extra` 的主机不再看策略里的 `reserve_empty`，给别人留几张空卡只由 `keep_empty` 决定。`keep_empty` 可以是 0，即不留空卡。
- 字段非法时同样按 `gpu_cap: 0` 加 `local_error` 处理。0.2.23 及更早的节点不认识 `gpu_cap_extra`，会按字段非法停止开新卡，所以回滚前先把 `local.json` 改回不含它的写法。

配置了 `gpu_cap` 的节点可用 `gpu_cap_share` 允许外部共卡，例如 `{"gpu_cap": 3, "gpu_cap_share": {"ours": 0.2, "others": 0.6, "steady_s": 600}}`。三个字段都可省略，默认值即此例。下列稳定性检查适用于默认模式，启用峰值模式时改用下一节的检查。比例以整卡容量计算。无 `gpu_cap_share` 时，有卡数上限的节点只开干净卡。

- **首次进入**。只有 GTB 持卡数不足 `gpu_cap` 且无干净卡时才可新开有外部进程的卡。超过基础卡数后仅用干净卡扩容。
- **每次追加**。包括外部进程后来加入的卡。配置了 `gpu_cap_share` 时，外部占用不得超过 `others`，外部进程用量相对起点的偏差须连续 `steady_s` 不超过整卡的 5%。GTB 的合计用量按各作业 `max(预留, 实测)` 之和加新申请计算，上限为 `ours`。比例设为 1 时只受实际余量等条件约束。
- **所有节点**。只有显存需求已知、非独占的单卡任务可与外部进程共卡。可伸缩任务若选中外部卡，本轮不再扩为多卡。每张外部卡每轮至多新增一项，默认等所有在卡任务测到正显存。峰值模式的例外见[启动期共卡](#启动期共卡)。外部未归因用量超过 `clean_threshold_mib` 时暂停追加并重算稳定期。这样做也可能延迟存在启动测量误差的卡。GTB 自有卡继续允许同轮并行启动。外部显存增长不会终止在跑任务。
- **观察间断**。稳定起点在 `gpu_share_state`，采样故障、时钟倒退或间隔超过 `max(120 秒, steady_s/2)` 时重算。主机的分配、排队原因和 `status` 共用显存检查，无法追加的外部卡在可排量中不计可用显存。可在 `why` 查看等待显存采样、外部用量尚不稳定、外部比例超限等原因。
- **余量**。外部共卡总余量为 `vram_margin_mib + foreign_headroom_mib`，每卡扣一次。节点不会为此改写提交的显存数值。示例中将 `others` 和 `ours` 都设为 1，并在主机策略设置 `vram_margin_mib=512`、`foreign_headroom_mib=4608`，即可使用总留 5 GiB 的方式。

#### 启动期共卡

0.3.6 起，仅在启用外部峰值的节点，若只有一个同卡任务尚未出现有效显存读数，可以在满足以下条件时再启动一项。新授予的任务本轮没有启动凭证，不能再触发追加。两项均未测得显存时暂停。实际空闲、所有任务完整预留、外部进程峰值、整卡余量、卡数和 CPU 与主机内存检查照常生效。

- 已运行至少 30 秒的单卡批任务，当前采样能按本次运行标记确认主机内存和两次 CPU 采样。没有取消、重试、独占或 MPS。尚未出现 GPU 进程，历史实测峰值仍为零。只出现单侧读数、曾用过显存后消失、进程失联都要等有效读数。
- 已明确申报并完整保留额度。最近五次记录的最大峰值不能超过申报。固定显存可直接用此额度。普通申报还要求同项目同档案有新版记录的单卡成功实测，且申报至少高出最大峰值 10%。旧档案混有失败样本，不单独证明成功。失败或显存不足后停用这条例外，禁缩的档案也不用。
- 采样和调度从同一份现场信息判断。资格只存在于当次快照，不能凭旧预留记录跨进程复用。启动时间从实际运行回执算起，不含排队。固定预留不是硬件用量上限，申报偏低仍有风险。

#### 外部显存峰值

0.3.4 起可以在节点 `local.json` 中设置 `"gpu_cap_share": {"ours":1,"others":1,"steady_s":600,"peak":true}`。不要求设置卡数上限。与 `shadow: true` 互斥。先升级程序再改本机设置，恢复旧程序之前先还原旧设置。控制端不推送此选项。

- 以卡为单位收集满 `steady_s` 秒，之后维护每个外部进程在该卡、该窗口内的显存峰值。实际可用容量取驱动报告的已用量与空闲量之和，减去外部峰值、每个在卡作业预留与实测两者中的较大值、整卡余量。仍受当前空闲量、共卡比例、任务类型、卡数和每轮追加限制，余量只扣一次。已有在跑任务继续执行。
- **0.3.5 逐进程记账。** 按卡 UUID、进程号与可读的启动时间区分进程，使用两次 NVIDIA 进程采样中的较大值更新各自峰值。GTB 自身抵扣预留仍用较小值。不同进程的峰值相加，即使峰值不同时出现。为了覆盖未归属部分，同时保留本组外部总量的窗口峰值，按两者中的较大值计算，不重复扣除。升级前的整卡历史作为总量下限，随窗口到期或确认成员退出而清除。旧数据无法还原逐进程峰值。
- 同轮两次 GPU 查询都未见某进程、显存核对通过，且系统确认原进程已消失或编号被复用时，当轮释放其峰值。无法确认系统身份时，要求连续两轮可信的缺席记录。相同编号出现新启动时间时独立记账。确认退出后重新记录本组总量，继续保留其余进程的历史和整卡观察时间。若卡回到空卡阈值内，则直接按空卡或仅 GTB 占用处理。
- 整卡用量扣除 GTB 实测后与外部进程用量之和取大值，保留未归属部分。未归属量超过空卡阈值时禁止当轮追加，距最近可信样本超过 60 秒则丢弃这段异常历史。卡不健康、变为空卡、容量变化、节点重启、时钟倒退、采样间隔超过 120 秒或窗口变化都要重新积累。缺少可信起点时不开始计时。
- 外部新增进程时暂停追加 60 秒。进程或整卡外部用量相对各自增长基准上升超过卡容量的 5% 时更新基准并暂停 30 秒，窗口峰值下降到基准以下时下调基准。暂停期间照常记录峰值。历史峰值无法保证覆盖未来负载。
- 未设置 `peak` 的原有节点保持旧逻辑。状态和排队原因使用同一套峰值与授权额度。

#### 可选的后台比较

仅在 0.3.1 及以上节点的 `local.json` 中给 `gpu_cap_share` 增加 `"shadow": true`。升级先节点后客户端，回退前先删除该键。旧节点遇到未知字段会暂停开新卡。开启后按正常调度结果派发，观测器单独比较候选余量，不修改作业、资源或策略。关闭时不采集，重启后重新积累窗口。

`status --json` 中主机的 `share_shadow` 约每分钟刷新。每张卡取不重叠的 30 分钟窗口，剔除有 GTB 作业、无法归因、丢卡或采样间隔超过 90 秒的窗口。在同主机最近 200 个完整样本中按起始占用取距离最近的三分之一，至少 20 个。预测余量为这些窗口的峰值第 90 百分位减当前占用，向上取整至 512 MiB，最低 5 GiB。样本不足时 `margin_mib` 的相应值为空。

`legacy` 对比 60% 加总留 2.5 GiB，`fixed5` 使用总留 5 GiB。`paired5` 和 `dynamic` 仅在有预测时做同批比较。每轮按首次进入的外部卡和当时等待的申报量统计 `checks` 及其中能放下的 `fits`。同一排队任务可以被重复计数。完整窗口只按开窗时的组合统计 `seen`、`admitted` 及放行后申报值大于后续最低空闲量的 `over`。`discarded`、`unreadable` 分别计丢弃的窗口和其中申报组合数。仅反映显存条件，不包含主机内存、CPU 或竞争顺序，不能当作实际开跑率或 OOM 率。

0.2.21 起 `local.json` 还可写 `gpus_allowed`（`null` 表示全部卡，或卡号列表），在本机替换推送来的卡号集合，例如 `{"gpu_cap": 3, "gpus_allowed": null}` 表示任意 3 张、不固定卡号。推送来的值仍原样写进 `policy.json`、仍决定 policy hash，生效策略中另以 `pushed_gpus_allowed` 给出；controller 之后再推送也只改这个推送值，本地值继续生效。非法值同样按 `gpu_cap: 0` 加 `local_error` 处理，此时推送来的 `gpus_allowed` 照常生效。

### 9.2 项目档案 `.gpu-turbo.json`（仓库根）

```json
{
  "project": "demo-proj",
  "hosts": {
    "3090": {"cwd": "/data/me/demo-proj", "setup": "source /data/me/miniforge3/bin/activate llm"},
    "l40":  {"cwd": "/home/me/demo-proj", "setup": "source ~/envs/x/bin/activate"}
  },
  "sync": {"exclude": [".git", ".venv", "outputs"]}
}
```

不带 `--host` 时从项目档案中选机，按标签与资源容量筛选。退出码 126 表示没有候选机满足静态需求。暂时繁忙的节点仍可排队。项目没有档案时应指定 `--host HOST --cwd PATH`。`gtb sync` 和 `--sync` 通过 rsync 写入显式指定或档案列出的远端目录，按项目约定使用。它们不提供源码版本冻结。

### 9.3 选机、待发请求和本机缓存

**初次提交。** 控制端取可选节点的快照，用调度内核模拟分配。优先选择现在可以启动的主机，其余按容量加权排队。一个数组可能分成多个目标请求，每个请求也可能含多个作业。

**核对回执。** `~/.local/state/gpu-turbo/outbox/` 保存完整待发请求。`gtb pending` 只显示本机的请求号、操作、目标、状态、项目、作业和可重试标志，省略命令与环境。`--project PROJECT` 按请求中的项目筛选，缺少项目字段的操作可能不在筛选结果里。`undelivered` 表示尚未确认送达，节点可能已经接受。先查原任务回执和 `gtb info ID`，不要按名称重新提交。

**显式重试。** `gtb retry REQUEST` 按持久化的请求号精确匹配一条记录。可重放的是 `submit`、`exec`、`cancel`、`release` 和历史 `migrate_done`。管理请求即使来自旧版待发目录也会被拒绝。已选定目标的请求沿用原编号和原目标。逐项查看 `accepted`、`duplicate`、`rejected`，不能只看整批退出码。取消数组成员可能改变剩余请求的编号，重试前重新查看 `pending`。

**依赖。** 节点已接收的同机依赖由节点处理。多个前驱分属不同机器，或目标暂未确定时，后继可能在工作站保存为 `held`。对它执行 `retry` 才会重新核对前驱。未全部完成时继续等待，任一前驱失败则记录 `dep_failed`，全部成功才选定目标并投递。`wait ID` 和 `logs -f ID` 遇到尚未确认送达的本地任务会返回 125 并提示核对 `gtb pending`。

**部分失败。** `cancel` 有任一项未确认时返回 125，查看 JSON 中的 `ids` 和 `errors` 分别核对成功与失败项。`retry` 返回 125 时检查逐项结果。依赖或目的节点变化可能让作业继续处于 `held`，再次处理前以 `pending` 中的当前请求号为准。

**刷新。** `gtb pump` 只刷新本机快照、事件和位置索引，使用文件锁并跳过 20 秒内的重复刷新。会话等待也可以刷新观测结果。刷新不会重放待发请求、触发迁移或在后台启动补投进程。工作站的 `cache/fleet.json` 和 `sessions/<sid>.json` 可按本机观测更新。

- **会话身份**：`GPU_TURBO_SESSION` → `CODEX_THREAD_ID` → `ANTIGRAVITY_CONVERSATION_ID` → `CLAUDE_CODE_SESSION_ID` → `<agent>-<cwd 哈希>`（内层宿主优先：从 Claude Code 里派 `codex exec` 时两个变量同时存在，应记到 Codex 的会话上）。项目名：档案里的 `project` → git 顶层目录名。

### 9.4 CLI（`gtb`，全名 `gpu-turbo`）

```
gtb capabilities --json              不联系节点，报告本机命令行为
gtb status [host…] [--cached] [--json]  每卡租户表 + CPU/内存 + 队列
gtb capacity [--json]                本项目现在还能用的空槽 + 排队任务的 blocked_reason
gtb submit [opts] [--array A-B] [-f jobs.jsonl] [--after ID,…] -- <cmd>     入队后立即返回，打印 id
gtb run    [opts] -- <cmd>           submit + 等到结束 + 跟日志
gtb reserve [opts]                   预留型任务
gtb exec <job> [--detach] -- <cmd>   在已授予的预留里起命令；默认跟随到命令结束并透传退出码，--detach 立即返回
gtb wait [<id|group>…] [--for started|finished] [--timeout D]
                                     不带 id：会话级，出现任何需要 agent 处理的事就返回
gtb ps [--all] [--history [N]] [--project P] / gtb info <id> / gtb logs <id> [-f] [--tail N]
                                     ps 默认只列本项目的非终态任务；--all 列全部项目；--history 附带最近 N（默认 20）个终态任务
gtb cancel <id|group>… / gtb release <id>
gtb idle --ack                       本会话声明“没有更多可交的活”：在它下次 submit 之前不再推空槽
gtb report [--since 7d] [--by project|host|gpu]
gtb why ID                           查看请求、排队原因及另取的当前样本
gtb pending [--project PROJECT]       列出本机待发请求
gtb retry REQUEST                    处理一条原请求，可能涉及多个作业
gtb sync [host…]                     显式同步项目文件
gtb pump                             只刷新观测结果
gtb fleet init                       初始化本机配置
gtb fleet doctor [host…]             诊断节点
gtb events [--all]                   打印本会话未展示的、需要处理的事件；没有时重印最近一批；--all 含 queued / granted / started 等全部事件
gtb install [--admin] [--agent claude|codex|agy|all] [--apply]
```

资源选项包括 `-H/--host a,b`、`--gpus N|MIN-MAX`、`--vram 20G | --fixed-vram 20G`、`--exclusive`、`--light`、`--no-mps`、`--cpus N | --fixed-cpus N`、`--mem 32G | --fixed-mem 32G`、`--tag fp8`、`--priority low|normal|high`、`--name`、`--project`、`--cwd`、`--env K=V`、`--time-limit D`、`--idle-timeout D`、`--retries-oom N` 和 `--sync`。

数组里 `{i}` 展开为下标。`-f jobs.jsonl` 每行一个 JSON 对象。键用下划线形式的选项名，如 `fixed_mem`，值可按命令行写成字符串。命令放在 `command`。提交和运行时缺少命令或命令全为空白均返回 2，只有 `reserve` 创建交互预留。

常见退出码为 0 成功、2 用法错误、70 内部错误、120 取消、121 丢失、122 任务超时、123 显存不足、124 等待超时、125 通信或投递异常、126 静态资源需求无法满足。`run` 与单任务 `wait --for finished` 透传任务退出码。`retry` 返回 125 也可能表示仍在等待、未投递或部分拒绝。结合 `state`、结果与待发列表判断。

`--json` 输出一个 JSON 对象。`gtb why ID` 保留任务的 `reason` 和可用的 `reason_at`。节点可能复用近 30 秒的排队原因，因此对排队任务另取 `sample`，单独标记采样时间。样本可含整机可用内存、控制组余量、可调度量和卡数限制。时间不同的数值可能不同，取样失败时检查 `sample_error`。空槽字段见附录 A.2。

事件的呈现：默认只呈现、也只因这些事件唤醒——任务到达终态、被重排（requeued）、reserve 获批、lease 即将到期 / 已到期、`job.idle`、`gpu.overcommit`、空槽；batch 任务的 queued / granted / started / moved 只推进游标。终态用各自的词（FINISHED / FAILED / OOM / LOST / TIMEOUT / CANCELLED），失败类下一行给 `next: gtb logs <id> --tail 100`。显存建议 = 每卡最高峰值 ×1.15 + 512 MiB 向上取整到 1G；它比预留小 2G 及以上、或任务未声明显存且已有峰值时，下一行给 `hint: next time pass --vram <N>G`。没有值的字段不打印。`gtb submit` 每个任务一行（`<id>  <host 或 held/undelivered>  <state>  <name>`，数组超过 8 个时折叠），本会话没有存活的 waiter 时再加一行 `next: keep one waiter running in the background: gtb wait`。

会话级 `gtb wait` 登记进程、开始时间和心跳，已有活跃等待者时直接退出。心跳超过 90 秒视作失效。默认等 25 分钟，窗口到期返回 124，不代表任务超时。显式指定 `--notify codex` 时没有默认时限，有事件后尝试通过 `codex queue` 通知当前会话。带任务编号的 `wait` 直接跟随任务。

`gtb events` 读取本会话未展示的事件并推进本地游标，没有新事件时可重印上一批并标为 `already shown`。`--all` 包括完整历史。本会话在前台已看到的终态和自己发起的取消、释放会抑制重复提示。

例：

```
GRANTED j-3k9x2m7qab host=l40 gpus=1 CUDA_VISIBLE_DEVICES=1 vram=40000MiB claim_by=18:02:11
  next: gtb exec j-3k9x2m7qab -- <command>     (or: gtb release j-3k9x2m7qab)
FINISHED j-7a1b2c3def (train-s3) status=succeeded exit=0 host=3090 gpu=6 runtime=41m reserved=24.0G peak=17.2G
  hint: next time pass --vram 21G
FAILED j-8v22et45g6 (eval-s1) status=failed exit=17 host=4090x2 runtime=12s
  next: gtb logs j-8v22et45g6 --tail 100
IDLE for project demo-proj: v100x4 GPU0,1,2,3 31.2G · 4090x2 GPU1 23.3G · 3090 GPU1 21.5G shared — gtb submit / gtb idle --ack
```

### 9.5 事件

`{"id": 812, "ts": …, "host": "l40", "kind": "job.finished", "job": "j-…", "group": "g-…", "project": "…", "session": "…", "data": {…}}`

宿主机产生：`job.queued / job.granted / job.started / job.finished / job.requeued / job.cancelled / job.idle / job.moved / lease.expiring / lease.expired / gpu.overcommit / host.probe_failed / mps.unavailable`。“空槽”不是宿主机事件，由 controller 从各机快照合成。`mps.unavailable` 只记录（任务已经改用普通方式启动），不唤醒 agent。

## 10. 安装与管理边界

### 10.1 实验客户端

从固定目录运行 `plugins/gpu-turbo/bin/gtb install`，在 `~/.local/bin` 安装指向该目录的 `gtb` 和 `gpu-turbo`。移动或删除源目录会影响启动。启动器用隔离模式加载 Python，避免项目中同名模块影响命令。可用 `--agent` 选择平台，`--apply` 才会调用平台工具安装静态指南。三个平台均不注册钩子。旧命令 `gtb hook` 只返回 0，不读取队列、不发送提示、不阻拦会话结束。

### 10.2 管理命令

仅在维护端按需执行 `gtb install --admin`，额外安装 `gtb-admin`。每次指定一台已登记的主机。下表说明命令效果，实际操作须有节点管理授权。

| 命令 | 效果 |
|---|---|
| `gtb-admin policy HOST` | 对比当前策略和本机建议值，不应用 |
| `gtb-admin policy HOST --apply` | 显式提交该主机策略，节点本地限制继续生效 |
| `gtb-admin deploy HOST [--autostart]` | 必要时校验并原子替换程序包，重启更新的服务。不会降级或附带推送策略。仅指定 `--autostart` 才启用定时保活 |
| `gtb-admin start HOST` | 显式确保调度进程运行 |
| `gtb-admin autostart HOST on` 或 `off` | 添加或移除带 GTB 标记的开机和每 5 分钟保活记录 |
| `gtb-admin uninstall HOST [--force]` | 卸载节点程序并移除保活。默认检查活动任务，`--force` 跳过此检查 |

更新运行中的服务时，部署工具会记录替换前的调度进程标识。若中途断线，用同一版本重新执行 `gtb-admin deploy HOST`。工具会检查节点程序包和调度进程是否都已切换，确认后才清除标记。

管理命令和普通命令分开可防误操作。两者若使用同一可执行任意命令的 SSH 账号，仍拥有同样的系统权限。真正隔离需由主机限制登录账号、可执行命令及文件写权限。

## 11. 场景表（评审与验收共用）

| # | 场景 | 期望 |
|---|---|---|
| S1 | 两个会话同时向同一台机器各提交 20G，只有一张卡有 24G | 一个授予，另一个排队 |
| S2 | 授予后任务还没占上显存，外部进程抢先占了 | 受害任务 OOM → 重排并避开 ext 卡 |
| S3 | daemon 在“lease 已提交、supervisor 未起”时被杀 | 重启后补起，只起一份 |
| S3b | supervisor 已 exec 命令后被 SIGKILL，daemon 随后重启 | 不补起；进程在则 orphaned，否则 lost |
| S4 | 机器重启 | 运行中任务 lost，lease 清空，队列保留；装了 autostart 时 daemon 自行恢复 |
| S5 | 工作站离线 | 节点已接受的任务和同机依赖继续推进。工作站本地待发任务保持原状 |
| S6 | 预留已授予，等待进程死了、会话结束了 | claim_ttl 到期收回给下一个；认领与到期并发时只有一个生效 |
| S7 | 任务超出预留显存持续增长 | 临时提高自动预留，峰值稳定后弹性任务可再释放。超卖时关闭共卡并通知 |
| S7b | 瘦身后邻居进卡，随后首次 eval 尖峰 | 有任务 OOM → 重排；尖峰方的预留和同画像任务被抬高，该卡不再接新任务 |
| S8 | 整卡任务排在不断到来的小任务后面；另一个低份额项目持续提交短任务 | starvation_after 后成为饥饿任务，排空卡不被任何人回填，最终启动 |
| S9 | 项目 A 提交 100 元素数组，随后项目 B 提交 1 个；只有一个槽轮流空出 | B 在下一个空槽启动；之后 A、B 轮转 |
| S10 | 已排队任务遇到另一台主机空闲 | 刷新不搬迁 |
| S10b | 另一端查询已有 `migrating` 任务 | 不补交后继，不确认迁移 |
| S10c | 历史迁移链已有有效后继 | 沿链读取当前记录，保留原编号 |
| S11 | cancel 运行中的任务；任务里起过 tmux server 和后台子进程 | 只有该 run 的子孙被杀；同账号其他进程毫发无损 |
| S12 | 写请求的响应丢失 | 查询不补投，显式重试同节点同编号时复用原回执 |
| S13 | 节点设置卡号范围及预留规则 | 不授予禁用卡，优先级不能绕过保留规则 |
| S14 | nvidia-smi 超时；某一行是 [N/A]；一张卡掉线 | 只停受影响卡的授予；CPU 任务照常；不崩溃 |
| S15 | 多项数组只有部分节点确认接收 | 核对各请求全部成员，仅重试确认需要处理的原请求 |
| S16 | 卡空出，本项目队列为空 | 会话级等待可返回空槽信息，不自动分配新任务 |
| S16b | 有空槽，但本项目排队的任务都放不进去 | 推送带 blocked_reason |
| S17 | 未声明显存且无画像的任务 | 先占一张卡的全部可用显存，稳定后瘦身，第二个任务进同一张卡；跑完后画像生效 |
| S18 | 纯 CPU 任务 | 按核数 / 内存排队，看不到 GPU |
| S19 | --gpus 1-4，当下只有 2 张可用 | 以 2 张启动，环境变量如实反映 |
| S20 | 评测依赖训练 | 节点内自动解锁或标记依赖失败。本地 `held` 等显式重试时才推进 |
| S21 | 机器重启后任务的 cwd（在 /dev/shm）不存在 | run failed，原因写明，不重试 |

## 12. 测试策略

- **kernel**：纯函数单测 + 确定性模拟器（假时钟、脚本化的外部占用与任务行为）。带种子的随机场景断言 I2 / I5 / I9 与活性。解析器用 5 台机器的真实探测输出做 fixture。
- **节点**。在隔离的 Linux 环境中使用模拟设备、临时数据库和目录测试调度、运行、恢复和读写边界。断网验证旧节点适配器与新节点读取，不接触真实队列。
- **控制端**。覆盖断线、重复请求、部分拒绝、迁移历史、原会话通知和管理入口隔离。旧版真实集群脚本含管理与投递操作，不能作为普通查询或安装自检。

## 13. 从旧版升级

1. 确认实际调用的 `gtb` 路径与版本。检查旧版插件缓存和定时作业是否仍指向旧副本，详见 [平台说明](PLATFORMS.md)。
2. 在原工作站核对待发请求和已收到的作业号。保留这一端的待发目录，避免把它复制到其他机器。
3. 通过 `gtb fleet doctor HOST` 查询能力与状态。节点维护单独安排。安装记录或本地测试结果不能证明节点已升级。

## 14. 已知限制

- 任务用空环境 exec 子进程，同时 supervisor 又被杀：遗留进程认不出来，任务记 lost、lease 释放。它占的显存仍体现在 `memory.free` 里，不会导致超排。
- 同一台机器上另一个 unix 账号也跑 gpu-turbo：互相视为外部，授予窗口不协调。
- supervisor 被杀后 run 的退出码拿不到（记 lost）。
- 每卡 MPS（§8.5）：只覆盖单卡任务；同卡有别的任务在算时，MPS 任务的利用率按整卡计，不会被判为空转（`job.idle`、`idle_timeout_s` 只在整卡空闲时对它们生效）；显存上限只对声明了 `--vram` 的任务生效，且按启动时的预留固定；MPS 客户端崩在硬件级错误上时可能波及同卡的其他 MPS 客户端（device-side assert 实测只影响自己）；gtb 自己结束任务时先 `terminate_client` 再发信号，不再因取消波及他人（§8.5），但任务进程被 gtb 以外的人或 OOM killer 直接杀掉时仍可能波及。

## 附录 A 数据格式

### A.1 `rpc status` 的结果

下例节选一张卡和部分任务，主机内存单位为 MiB。出现 `mem.pause_reason` 时，查看系统可用内存、内存压力或近期 OOM。排队原因另见任务的 `blocked_reason`。

```json
{
  "host": "l40", "ts": 1796462400.0, "boot_id": "…", "version": "0.3.0", "daemon_alive": true,
  "policy": {"cpu_reserve": 2, "mem_reserve_mib": 8192, "clean_threshold_mib": 1536, "vram_margin_mib": 512},
  "gpus": [{
    "index": 0, "uuid": "GPU-…", "name": "NVIDIA L40",
    "total_mib": 49140, "used_mib": 18177, "free_mib": 30335, "util": 77,
    "healthy": true, "allowed": true, "class": "own", "mps": false,
    "external_mib": 777, "sched_free_mib": 27223, "drain_job": null,
    "external": [{"pid": 782350, "user": "qj", "used_mib": 536}],
    "leases": [{"job": "j-active", "run": "r-…", "project": "…", "session": "…", "name": "…",
                "reserved_mib": 20000, "observed_mib": 17400, "peak_mib": 17650, "util": 96,
                "exclusive": false, "elastic": false, "mps": false, "granted_at": 1796460000.0}]
  }],
  "cpu": {"ncores": 128, "busy": 28.0, "busy_ema": 27.3, "reserved_unused": 2.0, "elastic_unused": 12.5, "free": 96.0},
  "mem": {"total_mib": 386582, "available_mib": 137793, "free_mib": 89534, "managed_mib": 80000,
          "reserved_unused_mib": 9601, "elastic_unused_mib": 16384, "headroom_mib": 38658,
          "committed_mib": 96384, "commit_limit_mib": 347924, "large_job_mib": 32768, "large_starting": false},
  "jobs": [{"id": "j-queued", "prev": null, "state": "queued", "kind": "batch", "project": "…", "session": "…",
            "group": null, "name": "…", "priority": 50, "enqueued_at": 1796462000.0,
            "starving": false, "pinned": false, "blocked_reason": "need 40000 MiB on 1 GPU; best is GPU2 with 4198",
            "res": {"…": "同 §5.1"}, "gpus": [], "hosts": ["3090", "l40"]}]
}
```

`jobs` 只含非终态任务。结果里另有 `profiles`（画像表）和 `last_grant_at`（各项目最近一次被授予的时间），使 controller 用 `kernel.schedule(status, status, status["policy"], now)` 能复现 daemon 的决定；任务条目同时带 kernel 需要的 `profile / skipped_since / retry_gpu_uuid / after / tags / claim_ttl_s / retries_oom` 等字段。

### A.2 空槽（`gtb capacity --json`；其他命令 `--json` 输出里的 `idle` 字段）

CPU 空槽要求至少 1 个可排核且 `mem.free_mib > 0`。空槽提示只使用 60 秒内成功刷新的主机。控制端按请求发起时间处理乱序回复。失联、刷新超时或取消后可以保留任务位置用来恢复查询，旧容量不会触发空闲通知。

```json
{
  "project": "demo-proj", "ts": 1796462400.0,
  "slots": [{"host": "v100x4", "gpu": 0, "class": "clean", "free_mib": 31978, "profiled": true}],
  "cpu": [{"host": "3090", "free_cpus": 96, "free_mem_mib": 300000, "profiled": true}],
  "unprofiled_hosts": ["4090x4"],
  "queued": [{"id": "j-…", "host": "l40", "blocked_reason": "…"}],
  "signature": "…"
}
```

空槽 = 用 kernel 判定“一个声明 `slot_min_mib`（fleet 默认 4096）显存的普通单卡任务现在会被授予到这张卡”的卡（已遵守保留名额与策略）；只剩几百 MiB 的卡不算空槽。`signature` 是 `slots` 中**已建档**（`profiled: true`）的 (host, gpu) 集合的哈希；未建档机器上的变化不改变签名。项目没有档案时，以本会话提交过任务的机器为准。命令末尾的空槽提示和会话级等待使用相同的判定逻辑。

### A.3 会话文件 `sessions/<sid>.json`

```json
{"session": "…", "agent": "claude-code", "project": "demo-proj", "cwd": "/…", "last_used": 1796462400.0,
 "jobs": ["j-…"], "submitted_hosts": {"demo-proj": ["l40"]}, "cursors": {"l40": 812, "@controller": 3},
 "unread": [[{"…": "一批原始事件"}]],
 "idle_sig_reported": "…", "idle_reported_at": 0, "idle_acked": false,
 "waiter": {"pid": 4242, "kind": "wait", "started_at": 0, "heartbeat": 0}, "last_batch": []}
```

### A.4 平台接入

控制端命令是各平台的共同入口。会话标识、等待方式、旧插件缓存与历史测试见 [PLATFORMS.md](PLATFORMS.md)。
