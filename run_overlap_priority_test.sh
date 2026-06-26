#!/bin/bash
# Scenario D: overlap_priority_test (multi-comm trafficClass / tx_priority).
# Build first: make -C priority-test

top=/mnt/scratch/nsarkauskas
MPI=$top/hpcx-v2.50-gcc-doca_ofed-ubuntu22.04-cuda13-x86_64/ompi
NCCL=$top/nccl/build
PLUGIN=$top/ncclnet-plugin/install
CUDA=/usr/local/cuda

export LD_LIBRARY_PATH=$MPI/lib:$NCCL/lib:$PLUGIN/lib:$CUDA/lib64

ppn=1
hosts="-H sw-arch-03:1,sw-arch-04:1"
np=$(($ppn * 2))

iface=ens2001f0np0
env="-x LD_LIBRARY_PATH"
env="$env -x NCCL_IB_HCA=mlx5_0:1"
env="$env -x NCCL_IB_GID_INDEX=3 -x NCCL_IB_TC=96 -x NCCL_IB_ADAPTIVE_ROUTING=1"
env="$env -x NCCL_SOCKET_IFNAME=$iface -x GLOO_SOCKET_IFNAME=$iface"
env="$env -x OMPI_MCA_btl=tcp,self -x OMPI_MCA_btl_tcp_if_include=$iface"
env="$env -x UCX_TLS=tcp,self -x UCX_NET_DEVICES=$iface"
env="$env -x MELLANOX_VISIBLE_DEVICES=all"
env="$env -x NCCL_NET_PLUGIN=$PLUGIN/lib/libnccl-net.so"
env="$env -x NCCL_SPCX_USE_CC=1 -x NCCL_SPCX_CC_HINTS=-1,-1,-1,-1"
env="$env -x NCCL_IB_TC_AS_PRIORITY=1"
env="$env -x NCCL_DEBUG=INFO -x NCCL_DEBUG_SUBSYS=INIT,NET"

set -x
$MPI/bin/mpirun --tag-output -np $np $hosts $env \
  $top/priority-test/build/overlap_priority_test -n 10 -b 16M -t 5,96 "$@"
set +x
