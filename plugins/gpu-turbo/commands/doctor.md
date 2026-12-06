---
description: 诊断 fleet：ssh、daemon、版本与策略（gtb fleet doctor）
allowed-tools: Bash(gtb fleet doctor:*)
---
运行 `gtb fleet doctor`。逐台机器列出有问题的项和它给出的修复建议；全部正常就用一句话说明。机器上的节点程序与本地版本号相同、内容不同时（开发中改了代码还没部署），gtb 不会自动覆盖：告诉用户用仓库检出里的 gtb（`~/.local/bin/gtb` 或 `<仓库>/plugins/gpu-turbo/bin/gtb`）运行 `fleet deploy [host…]`，不要自己运行。不要自己去改远端机器上的文件。
