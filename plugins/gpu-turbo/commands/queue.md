---
description: 本项目的队列和现在能用的空槽（gtb ps + gtb capacity）
allowed-tools: Bash(gtb ps:*), Bash(gtb capacity:*)
---
用 `gtb ps` 和 `gtb capacity` 概括本项目队列与当前可用资源。区分节点已接收的任务和仅留在工作站的请求。发现未确认请求时先对账，本次只查询。
