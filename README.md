# priority-test

Tests for SPCX CC **tx_priority** mapping via `NCCL_IB_TC_AS_PRIORITY`.

## What it does

`overlap_priority_test` creates multiple NCCL communicators on the same ranks, each with a different `trafficClass` (`ncclCommInitRankConfig`). With `NCCL_IB_TC_AS_PRIORITY=1`, the SPCX plugin maps each comm's traffic class to the CC hint field `tx_priority`.

Collectives on all communicators run in parallel each iteration (`ncclGroupStart` / `ncclGroupEnd`).

Default traffic classes: **5** and **96** → expect `tx_priority:0x5` and `tx_priority:0x60` in CC Group logs.

## Prerequisites

- 2+ MPI ranks on RoCE-connected nodes (Spectrum-X)
- Built NCCL, SPCX ncclnet-plugin (`libnccl-net.so`), CUDA, HPC-X MPI
- `NCCL_SPCX_USE_CC=1`, host PCC running
- RoCE NIC (`mlx5_0:1`) for NCCL; management interface for MPI bootstrap

## Build

```bash
make NCCL_HOME=/path/to/nccl/build \
     MPI_HOME=/path/to/hpcx/ompi \
     CUDA_HOME=/usr/local/cuda
```

Output: `build/overlap_priority_test`

## Run

Edit paths, hosts, and interface in `run_overlap_priority_test.sh`, then:

```bash
./run_overlap_priority_test.sh
```

Pass extra test args after the script name (appended to the default `-n 10 -b 16M -t 5,96`):

```bash
./run_overlap_priority_test.sh -n 20 -b 32M -t 5,96,41
```

### Test options

| Flag | Default | Description |
|------|---------|-------------|
| `-n` | 10 | AllReduce iterations |
| `-b` | 16M | Message size in bytes |
| `-t` | 5,96 | Comma-separated `trafficClass` per communicator |

### Validate

Look for CC Group log lines with matching `tx_priority`:

```
NCCL DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,NET
grep "CC Group created" <log>
```

Success line from the test:

```
Success: parallel AllReduce on N communicators completed.
```

## Files

| File | Description |
|------|-------------|
| `overlap_priority_test.cu` | Multi-comm Scenario D test |
| `run_overlap_priority_test.sh` | Example mpirun launcher |
| `Makefile` | Build rules |

## Notes

- `NCCL_IB_TC` sets RoCE packet header tclass only; it does **not** set `tx_priority`.
- `tx_priority` comes from NCCL comm `trafficClass` or explicit `NCCL_SPCX_CC_HINTS`.
- MPI must bootstrap over TCP on the management NIC (`OMPI_MCA_btl=tcp,self`, `UCX_TLS=tcp,self`). Do not point UCX at `mlx5` or MPI may crash in UCX init.
