---
name: gpu-turbo
description: 使用 GPU Turbo 0.3.3 查询 SSH 计算节点、解释排队原因、提交和等待 GPU/CPU 实验、核查断线回执。适用于已配置的工作站。
---

# GPU Turbo 实验

先核对所在工作站的 `command -v gtb`、`gtb --version` 和项目授权。用 `gtb capabilities --json` 离线核对客户端行为。下面的只读保证适用于本版客户端。旧版入口可能附带补投、升级或策略写入。不要用新版本的说明推断旧程序行为。

## 查询

| 要回答的问题 | 命令 |
| --- | --- |
| 节点和设备状态 | `gtb status HOST --json` |
| 项目当前和近期任务 | `gtb ps --project PROJECT --history 20 --json` |
| 作业具体卡在哪里 | `gtb why JOB --json` |
| 作业状态、日志、退出码 | `gtb info JOB --json`、`gtb logs JOB --tail 100` |
| 原工作站上有哪些未确认请求 | `gtb pending --json` |

把节点记录的排队原因和新采样分开描述。节点不可达时报告观测时间和缺口。查询只更新本地观察记录，不重发任务、迁移、启动服务或修复配置。空闲资源本身不构成新增实验的授权。

## 提交和等待

优先沿用项目脚本、环境、冻结版本和验收条件。使用 SrcPin 的项目把计划的 `folder` 交给 `--cwd`，将 `launch` 数组原样放到 `--` 后。不要用工作区同步覆盖冻结目录。下面的示例仅示意资源参数，按实测值调整。

```bash
gtb submit --json -H gpu1 --project demo --cwd /data/demo --gpus 1 --vram 12G --mem 24G --retries-oom 0 -- python train.py
gtb wait --json JOB
```

- 纯 CPU 用 `--gpus 0 --cpus N`。需要全程保留额度时按需用 `--fixed-mem`、`--fixed-vram` 或 `--fixed-cpus`。调度器负责选卡。
- 保存每个编号并核对每项回执。同节点依赖由节点推进。跨节点依赖若留在本机为 `held`，须在前驱完成后由原端显式推进。
- 按作业编号等待，窗口到期时继续原等待。核对真实退出码、日志和产物。程序不会自动拦截会话、补投或迁移作业。
- 预留任务按需使用 `reserve`、`exec` 和 `release`。取消前确认目标编号与范围。

## 断线或返回 125

先在原工作站核对 `pending`、作业状态和回执。未收到回执的作业可能早已运行。确认仍需发送后，使用 `gtb retry REQUEST` 处理原请求。一个请求可能包含多个作业。核对全部成员，尤其是交互命令和回执已过期的请求。不要换机器重交。不明确时只报告待查项。

## 项目档案

指定 `-H` 和绝对路径 `--cwd` 即可使用。已有项目也可使用仓库根目录的 `.gpu-turbo.json`，例如 `{"project":"demo","hosts":{"gpu1":{"cwd":"/data/demo"}}}`。主机管理由维护者单独负责。
