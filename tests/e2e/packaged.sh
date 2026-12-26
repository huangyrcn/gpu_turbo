#!/usr/bin/env bash
# Offline CLI integration test. No host credentials, real SSH or GPU required.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
legacy=c48ead1f4d8691d7ba71c9a526a08536fbb65e18
git cat-file -e "$legacy^{commit}"
for mode in native legacy; do
  git archive "$legacy" plugins/gpu-turbo/src | bwrap \
    --ro-bind / / --dev /dev --unshare-net --unshare-pid --proc /proc \
    --tmpfs /tmp --ro-bind "$PWD" /tmp/repo --chdir /tmp/repo --clearenv \
    --setenv PATH /usr/bin:/bin --setenv HOME /tmp/home --setenv LC_ALL C.UTF-8 \
    --setenv GPU_TURBO_CTL_HOME /tmp/controller --setenv TEST_MODE "$mode" \
    /bin/sh -ec 'mkdir /tmp/old; tar -C /tmp/old -xf -; exec python3 -IBS tests/e2e/packaged.py'
done
