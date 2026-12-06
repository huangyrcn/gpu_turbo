---
description: 本项目的队列和现在能用的空槽（gtb ps + gtb capacity）
allowed-tools: Bash(gtb ps:*), Bash(gtb capacity:*)
---
依次运行 `gtb ps`（默认只列本项目还没结束的任务；列为 ID NAME HOST STATE GPUS VRAM AGE NOTE）和 `gtb capacity`。总结三件事：本项目有哪些任务在跑、排队或受阻（受阻的原因就是 NOTE 列里的 blocked_reason；`held` 是在等别的机器上的前驱，`undelivered` 会自动补投，都不用重交，不要了可以直接 `gtb cancel`），以及现在有哪些空槽能用。如果有空槽、而队列里没有任务能用上它，就按 gpu-turbo skill 的“空槽就是待办”给出下一步：具体提交哪些剩余工作，或者说明为什么应该 `gtb idle --ack`。
