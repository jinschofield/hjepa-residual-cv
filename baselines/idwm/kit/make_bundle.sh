#!/bin/bash
# Run on Torch (login node is fine: tar of ~30 small text files). Writes /scratch/js16012/burst_kit/burst_idwm.tar.gz with the code,
# configs, tests, kit and DESIGN.md (no data, no weights, no outputs), unpacked on Bursting with tar -C /scratch/js16012.
set -e; cd /scratch/js16012
tar czf burst_kit/burst_idwm.tar.gz --exclude=__pycache__ --exclude='*.pyc' baselines/idwm
tar tzf burst_kit/burst_idwm.tar.gz | wc -l; ls -la burst_kit/burst_idwm.tar.gz; md5sum burst_kit/burst_idwm.tar.gz
