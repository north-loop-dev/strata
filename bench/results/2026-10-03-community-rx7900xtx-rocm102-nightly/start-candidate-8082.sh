#!/bin/bash
EXP=$HOME/strata-rocm-experiments/20261003-231142
SDK="$EXP/sdk"
systemd-run --user --unit=strata-nightly-8082.service --property=Restart=on-failure \
    --setenv="HOME=$HOME" \
    --setenv="PYTHONPATH=$HOME/projects/strata-amd/build-hip/hipify" \
    --setenv="ROCM_PATH=$SDK" --setenv="HIP_PATH=$SDK" \
    --setenv="HIP_DEVICE_LIB_PATH=$SDK/amdgcn/bitcode" \
    --setenv="LD_LIBRARY_PATH=$SDK/lib:$SDK/lib64" \
    --setenv="STRATA_SELECT_WMMA=1" --setenv="HIP_VISIBLE_DEVICES=0" \
    /usr/sbin/bash -c "exec $HOME/projects/strata-amd/.venv-rocm/bin/python $HOME/projects/strata-amd/build-hip/hipify/serve/server.py --engine strata --config $EXP/serve-nightly-8082.json --port 8082 --host 127.0.0.1 >> $EXP/logs/server-nightly-8082.log 2>&1"
