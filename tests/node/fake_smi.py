#!/usr/bin/env python3
import json
import os
from pathlib import Path
import sys
import time

state = json.loads((Path(os.environ["GPU_TURBO_HOME"]) / "smi.json").read_text())
args = sys.argv[1:]
if args == ["--query-compute-apps=gpu_uuid,pid,used_memory", "--format=csv,noheader,nounits"]:
    print(state.get("apps", ""))
elif args == ["--query-gpu=index,uuid,name,memory.total,memory.used,memory.free,utilization.gpu",
              "--format=csv,noheader,nounits"]:
    time.sleep(state.get("delay", 0))
    for index, used in enumerate(state["used"]):
        free = "[N/A]" if index in state.get("bad", []) else 24576 - used
        util = state.get("util", [])[index] if index < len(state.get("util", [])) else 0
        print("%d, GPU-%d, test GPU, 24576, %d, %s, %d" % (index, index, used, free, util))
elif args == ["pmon", "-c", "1", "-s", "u"]:
    print(state.get("pmon", ""))
else:
    sys.exit(2)
