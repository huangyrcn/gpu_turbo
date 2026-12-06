---
description: 查看 GPU fleet 每张卡的租户、外部占用和队列（gtb status）
argument-hint: "[host…]"
allowed-tools: Bash(gtb status:*)
---
运行 `gtb status $ARGUMENTS`。输出里每张卡下面缩进列出受管任务（id、name、项目、预留 / 实用 / 峰值、利用率、已运行时长）和外部占用，每台机器末尾的 `QUEUE` 列出排队任务的等待时长和 blocked_reason。然后用几行话总结：哪些卡空着、哪些能共卡，本项目有哪些任务在跑、在排队以及为什么排队，有没有异常（unreachable、超卖、orphaned、机器上的代码与本地版本号相同但内容不同的提示）。出现后一种提示时告诉用户用仓库检出里的 gtb 运行 `fleet deploy`，不要自己运行。不要自己 ssh 上去查。
