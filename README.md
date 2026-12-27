# GPU Turbo 0.3.9

**查询不会发任务。** 即使本机有其他项目的待发请求，查看状态、日志、用量或等待作业都不会重放请求、迁移任务、部署程序、修改节点策略或拉起离线服务。工作站仍会更新本地快照、索引和会话记录。已入队任务由节点独立调度。


`gtb` 通过 SSH 向 Linux 节点提交 GPU、NPU 和 CPU 任务。每台节点只有一个调度进程，它在同一事务里分配资源、登记运行和预留额度。多个终端或 agent 可以同时提交，节点负责排队、启动、记账和回收。

[设计与接口](docs/DESIGN.md) · [平台验证记录](docs/PLATFORMS.md) · [Agent 用法](plugins/gpu-turbo/skills/gpu-turbo/SKILL.md)

## 安装

控制端和节点需要 Python 3.8 及以上版本。先在控制端配好免密 SSH 别名，再从仓库根目录运行以下命令。

```bash
plugins/gpu-turbo/bin/gtb install
gtb --version
gtb capabilities --json  # 本机行为检查，未配置 SSH 也能用
gtb fleet init
```

`install` 把 `gtb` 和 `gpu-turbo` 写入 `~/.local/bin`，两个入口都指向当前检出。确认该目录在 PATH 中，并保留这份检出。已有的其他同名脚本不会被覆盖。默认只打印插件安装命令，加 `--agent codex --apply` 才会直接安装指定插件。

## fleet 首次配置

先编辑 `~/.config/gpu-turbo/fleet.json`，只保留获准访问的主机。下面是连接已配置的 0.3.0 节点所需的最小清单。SSH 别名需指向实际运行该节点的受管账号。

```json
{"version": 1, "defaults": {}, "hosts": {"gpu1": {"ssh": ["gpu1"]}}}
```

```bash
gtb fleet doctor gpu1 --json
gtb status gpu1
gtb status gpu1 --cached   # 只读工作站最近的样本，标明时间，不连接节点
gtb pending
```

旧版 0.2.25 节点可使用新版只读查询。向旧版提交时保留原有主机策略配置，客户端仍校验除主机内存上限外的策略差异。新版节点声明 `node_policy` 能力后，由节点决定策略。运行中的旧版客户端、定时器和其他工作站需要分别核对版本。

## 提交和等待

单机任务可以直接给出主机和远端绝对路径。先确认代码、数据和运行环境都已就绪。

```bash
gtb submit -H gpu1 --cwd /data/demo --project demo --gpus 1 --vram 18G --cpus 8 --mem 32G -- python train.py
```

记下返回的任务 ID，以下用 `j-example` 代替。断线后用同一 ID 接着查。如果返回 125 并提示已写入本地待发目录，先核对原请求，暂不新建同一个实验。

```bash
gtb info j-example
gtb why j-example
gtb logs j-example --tail 100
gtb wait --json j-example
```

多机项目可在仓库根目录放置 `.gpu-turbo.json`。只登记能运行该项目的节点。每台主机可分别配置 `cwd`、`setup` 和 `env`，格式见[项目档案](plugins/gpu-turbo/skills/gpu-turbo/SKILL.md)。有档案后，省略 `-H` 由 GTB 选机。

```bash
gtb submit --array 0-15 --gpus 1 --vram 18G --mem 32G -- python train.py --idx '{i}'
gtb submit --after g-example --gpus 0 --cpus 4 --mem 8G -- python summarize.py
```

同一节点的 `--after` 由节点推进。跨机依赖保存在原工作站，须在依赖完成后按请求编号显式重试。可变工作区按需用 `gtb sync` 同步。使用冻结快照的项目继续按项目协议准备远端目录。

## 断线与补投

1. 用 `gtb pending --project demo --json` 查看原工作站的待发请求、目标和涉及的作业。它仅显示编号与范围，不打印命令或环境变量。每台工作站各自保存待发目录。
2. 用 `gtb info JOB` 对照节点上的真实状态。请求可能已送达但缺了回执。用 `gtb why JOB` 查看调度器记录的阻塞原因和另取的样本。最新余量与当时的阻塞原因可能不同。
3. 确认仍需重发时运行 `gtb retry REQUEST`。它只处理指定请求。已选定目标的请求沿用原编号。一个请求可包含一组作业，重试前核对整个列表。节点回执有保留期，过期后须先对账，尤其注意交互命令。两端分别执行 `submit` 会产生不同的作业编号。
4. `gtb pump` 只刷新快照与事件。不确定是否送达时，不要在另一台工作站重交。仅在本机等待投递的作业，`wait JOB` 和 `logs JOB -f` 会返回 125 并提示核对待发记录。

## 资源怎么填

| 资源 | 普通批任务 | 全程保留 |
| --- | --- | --- |
| 每卡显存 | `--vram 18G` 按估值启动。峰值稳定 5 分钟后，依据本次和最近五次同类峰值重新预留，另留 512 MiB | `--fixed-vram 18G` |
| CPU | `--cpus 8` 需要 8 个可排核。运行满 30 秒且采样有效后可让出未用核数 | `--fixed-cpus 8` |
| 主机内存 | `--mem 32G` 按峰值申请。运行满 30 秒且连续采样有效后，整机最多借出物理内存的 5% | `--fixed-mem 32G` |

- 未填显存或普通估值为零时，GTB 优先使用历史估值。无历史时需要至少半张卡可用，启动时预留该卡全部可排显存。需要整张干净卡时加 `--exclusive`。单卡 NVIDIA 共享任务默认使用 CUDA MPS，可用 `--no-mps` 退出。
- 主机内存按每项任务的申请与常驻内存两者取大求和。新授予须留出物理内存的 10% 或策略指定的系统预留，取较大者。达到 32 GiB 或整机容量 10% 的任务错开启动。内存压力过高、系统刚发生 OOM 或可排量不为正时暂停新增授予。
- 节点有 [cgroup v2 内存限制](https://docs.kernel.org/admin-guide/cgroup-v2.html#memory) 时，还会检查调度进程所在组及上级组的额度与当前余量。GTB 仅读取限制，不修改系统设置。
- 固定预留影响排队和记账，进程仍可超额分配。后期集中加载或大量使用共享内存时建议按峰值固定预留。外部负载仍可能造成 OOM。批任务默认最多重试两次显存 OOM，禁止重跑时传 `--retries-oom 0`。

### 与外部进程共用 GPU

0.3.1 起每次往有外部进程的 GPU 加任务都会复查。优先选择空卡和仅运行 GTB 作业的卡，轻量任务及为整卡等待腾位置时可先合放。只有显存需求明确的单卡任务可与外部进程共卡。显存归属不清时暂停追加。0.3.6 起启用峰值共卡的节点可让两项任务重叠启动，条件见[启动期共卡](docs/DESIGN.md#启动期共卡)。使用了外部卡的弹性多卡请求只授予一张卡。

0.3.3 起，同类共卡候选优先选择近 120 秒平均利用率低的卡。历史不足就用即时读数，无需等待。调度器先确定本轮能启动的作业，再在同型号、同容量的新开空卡之间分散同批同规格的普通单卡任务。保留已有任务和其他规格任务的位置，详见[选卡顺序](docs/DESIGN.md#73-候选卡顺序)。

0.3.9 起支持自然换卡。例如持有 5 张卡，扩到第 6 张后须留 1 张空卡，而现场恰好只有 1 张空卡。只要本轮原可启动的任务都能照常启动，GTB 会尽量避免给一张与外部进程共用的卡继续加任务。等这张卡上的 GTB 任务自然结束，再按当时的候选顺序分配新任务。不迁移在跑任务，不提前占空卡。

0.3.4 起可在节点启用 [外部显存峰值](docs/DESIGN.md#外部显存峰值)。0.3.5 起分别记录每个外部进程的显存峰值，确认进程离开后当轮释放其额度，其余进程保留历史。短暂的显存归属差异会暂停本轮追加，保留已经采集的峰值。

节点按整卡扣除一次安全余量。比如显存固定余量为 512 MiB、外部额外余量为 4608 MiB 时，外部共卡总留 5 GiB。任务只申报自己的需求。外部占用的比例、稳定性和可选的后台统计见[节点配置](docs/DESIGN.md#可选的后台比较)。

## 常用命令

| 目的 | 命令与说明 |
| --- | --- |
| 看资源 | `gtb status` 看租户、外部占用和队列。用 `gtb capacity` 看项目空槽 |
| 找回任务 | `gtb ps --history 20` 附带最近结束的任务。加 `--all` 看全部项目 |
| 前台跟随 | `gtb run` 使用提交参数，跟随日志并返回退出码。已有任务用 `gtb logs j-example -f` |
| 交互预留 | `gtb reserve --gpus 1 --vram 40G --mem 32G` 获批后用 `gtb exec j-example -- python demo.py`，最后 `gtb release j-example` |
| 等待与通知 | `gtb wait` 等本会话事件或新空槽，`gtb events` 查看未读，`gtb events --all` 看完整事件。暂时无需空槽提醒时用 `gtb idle --ack` |
| 取消或看账 | `gtb cancel j-example` 也接受组 ID。用 `gtb report --since 7d` 汇总用量 |

同一控制端按目标主机合并等待，最多并发 8 条 SSH 通道，其中 2 条专供控制请求。各等待进程独立取得结果。单任务 `wait` 和 `run` 保留程序退出码。GTB 状态码包括 120 取消、121 丢失、122 运行超时、123 OOM、124 等待超时、125 传输或请求失败、126 无合适主机。用法错误返回 2，内部错误返回 70。

## 管理与升级

只有授权维护端需要另装管理命令。部署每次指定一台主机，安装程序、应用策略和设置开机启动各自独立。下列命令展示单独操作，按需使用。

```bash
plugins/gpu-turbo/bin/gtb install --admin
gtb-admin deploy gpu1
gtb-admin policy gpu1          # 预览本地配置与节点现行策略
gtb-admin policy gpu1 --apply  # 明确应用已核对的配置
gtb-admin autostart gpu1 on
```

部署会启动或重启服务。新节点首次用于实验前核对主机名、工作目录和资源策略。启用节点本地卡数上限等配置见[设计说明](docs/DESIGN.md)。0.3.0 节点估算内存余量时会扣除可回收的干净文件缓存，不改系统内存限制。单独升级工作站不会改变服务端的调度算法。

普通 `gtb` 不能部署程序或写策略，普通节点请求也拒绝管理操作。具有完整 SSH shell 和同一系统账号写权限的使用者仍可直接改文件。需要强制隔离时须另行隔离系统账号、管理入口和作业执行权限。

本版插件只提供静态说明，不注册自动钩子。旧插件副本可能仍会运行，更新前请先核对实际入口及所有待发请求。

## 排错与测试

- **排队过久** 看 `gtb info` 的 `blocked_reason`。区分 CPU、主机内存、单卡显存和卡数限制。任务支持变卡数时可用 `--gpus 1-4`。
- **节点失联** 先看 `gtb fleet doctor` 和 `gtb status --json` 中每台机器的 `unreachable`、`daemon_alive`、`ts`。汇总命令返回 0 仍可能有单机失联。
- **内部错误** 保留错误行、版本和提示路径里的 traceback。服务离线时联系维护者，不用实验命令尝试修复。

仓库根目录的本地回归测试使用模拟设备，无需真实 GPU。真实集群验收脚本另见 [测试策略](docs/DESIGN.md)。

```bash
PYTHONPATH=plugins/gpu-turbo/src python3 -B -m unittest discover -s tests -t .
```

在装有 Bubblewrap（`bwrap`）且允许创建隔离环境的 Linux 上，运行 `tests/e2e/packaged.sh` 可离线验证打包后的命令。脚本用模拟 SSH 和设备分别测试新装、旧节点兼容和升级，核对作业历史及策略是否保留。仓库须包含 0.2.25 的 Git 历史。
