/*
 * Scenario D: overlap collectives across multiple NCCL communicators, each with
 * a distinct trafficClass (maps to SPCX CC tx_priority when NCCL_IB_TC_AS_PRIORITY=1).
 *
 * Requires MPI (mpirun). Each rank joins every communicator; collectives on all
 * comms are launched in parallel via ncclGroupStart/ncclGroupEnd.
 *
 * Validate tx_priority in plugin logs, e.g.:
 *   NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,NET
 *   grep "CC Group created" log
 */

#include <cuda_runtime.h>
#include <mpi.h>
#include <nccl.h>
#include <unistd.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#define MPICHECK(cmd)                                                          \
  do {                                                                         \
    int e = (cmd);                                                             \
    if (e != MPI_SUCCESS) {                                                    \
      fprintf(stderr, "MPI error %s:%d code %d\n", __FILE__, __LINE__, e);     \
      MPI_Abort(MPI_COMM_WORLD, e);                                            \
    }                                                                          \
  } while (0)

#define CUDACHECK(cmd)                                                         \
  do {                                                                         \
    cudaError_t e = (cmd);                                                     \
    if (e != cudaSuccess) {                                                    \
      fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,            \
              cudaGetErrorString(e));                                          \
      MPI_Abort(MPI_COMM_WORLD, 1);                                            \
    }                                                                          \
  } while (0)

#define NCCLCHECK(cmd)                                                         \
  do {                                                                         \
    ncclResult_t r = (cmd);                                                    \
    if (r != ncclSuccess) {                                                    \
      fprintf(stderr, "NCCL error %s:%d: %s\n", __FILE__, __LINE__,            \
              ncclGetErrorString(r));                                          \
      MPI_Abort(MPI_COMM_WORLD, 1);                                            \
    }                                                                          \
  } while (0)

static uint64_t hostHash(const char* hostname) {
  uint64_t h = 5381;
  for (int i = 0; hostname[i]; ++i) {
    h = ((h << 5) + h) + static_cast<unsigned char>(hostname[i]);
  }
  return h;
}

static int localCudaDevice(int mpiRank, int mpiSize) {
  const char* env = getenv("CUDA_VISIBLE_DEVICES");
  int nVisible = 0;
  if (env && env[0]) {
    nVisible = 1;
    for (const char* p = env; *p; ++p) {
      if (*p == ',') ++nVisible;
    }
  } else {
    CUDACHECK(cudaGetDeviceCount(&nVisible));
  }

  const char* localRankEnv = getenv("OMPI_COMM_WORLD_LOCAL_RANK");
  if (!localRankEnv) localRankEnv = getenv("MV2_COMM_WORLD_LOCAL_RANK");
  if (localRankEnv && localRankEnv[0]) {
    return atoi(localRankEnv) % nVisible;
  }

  char hostname[256];
  gethostname(hostname, sizeof(hostname));
  const uint64_t mine = hostHash(hostname);

  std::vector<uint64_t> hashes(mpiSize);
  hashes[mpiRank] = mine;
  MPICHECK(MPI_Allgather(MPI_IN_PLACE, 0, MPI_BYTE, hashes.data(),
                         sizeof(uint64_t), MPI_BYTE, MPI_COMM_WORLD));

  int localRank = 0;
  for (int r = 0; r < mpiRank; ++r) {
    if (hashes[r] == mine) ++localRank;
  }
  return localRank % nVisible;
}

static void usage(const char* prog) {
  fprintf(stderr,
          "Usage: %s [-n iters] [-b bytes] [-t tc0,tc1,...]\n"
          "  -n  AllReduce iterations per communicator (default 10)\n"
          "  -b  Message size in bytes per AllReduce (default 16M)\n"
          "  -t  Comma-separated trafficClass per communicator (default 5,96)\n"
          "  -h  Show this help\n",
          prog);
}

static std::vector<int> parseTrafficClasses(const char* arg) {
  std::vector<int> out;
  std::string s(arg);
  size_t start = 0;
  while (start < s.size()) {
    size_t comma = s.find(',', start);
    std::string tok = s.substr(start, comma == std::string::npos ? std::string::npos : comma - start);
    if (!tok.empty()) {
      char* end = nullptr;
      long v = strtol(tok.c_str(), &end, 10);
      if (end == tok.c_str() || v < 0 || v > 255) {
        fprintf(stderr, "Invalid traffic class token: %s\n", tok.c_str());
        exit(1);
      }
      out.push_back(static_cast<int>(v));
    }
    if (comma == std::string::npos) break;
    start = comma + 1;
  }
  if (out.empty()) {
    fprintf(stderr, "No traffic classes parsed from: %s\n", arg);
    exit(1);
  }
  return out;
}

static float expectedAllReduceSum(int nranks, int rank, int commIdx) {
  float sum = 0.f;
  for (int r = 0; r < nranks; ++r) {
    sum += static_cast<float>(r + 1) + 100.f * static_cast<float>(commIdx);
  }
  (void)rank;
  return sum;
}

int main(int argc, char** argv) {
  int mpiRank = 0;
  int mpiSize = 1;
  int nIters = 10;
  size_t nbytes = 16 * 1024 * 1024;
  const char* tcArg = "5,96";

  MPICHECK(MPI_Init(&argc, &argv));
  MPICHECK(MPI_Comm_rank(MPI_COMM_WORLD, &mpiRank));
  MPICHECK(MPI_Comm_size(MPI_COMM_WORLD, &mpiSize));

  int opt;
  while ((opt = getopt(argc, argv, "n:b:t:h")) != -1) {
    switch (opt) {
      case 'n':
        nIters = atoi(optarg);
        if (nIters <= 0) nIters = 10;
        break;
      case 'b':
        nbytes = static_cast<size_t>(strtoull(optarg, nullptr, 0));
        if (nbytes < sizeof(float)) nbytes = sizeof(float);
        break;
      case 't':
        tcArg = optarg;
        break;
      case 'h':
        usage(argv[0]);
        MPICHECK(MPI_Finalize());
        return 0;
      default:
        usage(argv[0]);
        MPICHECK(MPI_Finalize());
        return 1;
    }
  }

  if (mpiSize < 2) {
    if (mpiRank == 0) {
      fprintf(stderr, "Need at least 2 MPI ranks for internode/intra-job testing.\n");
    }
    MPICHECK(MPI_Finalize());
    return 1;
  }

  const std::vector<int> trafficClasses = parseTrafficClasses(tcArg);
  const int nComms = static_cast<int>(trafficClasses.size());
  const size_t count = nbytes / sizeof(float);

  const int cudaDev = localCudaDevice(mpiRank, mpiSize);
  CUDACHECK(cudaSetDevice(cudaDev));

  if (mpiRank == 0) {
    printf("overlap_priority_test: ranks=%d comms=%d count=%zu floats iters=%d device=%d\n",
           mpiSize, nComms, count, nIters, cudaDev);
    for (int c = 0; c < nComms; ++c) {
      printf("  comm %d trafficClass=%d (expect tx_priority:0x%x in CC Group logs)\n", c,
             trafficClasses[c], trafficClasses[c]);
    }
  }

  std::vector<ncclUniqueId> ids(nComms);
  std::vector<ncclComm_t> comms(nComms);
  std::vector<cudaStream_t> streams(nComms);
  std::vector<float*> send(nComms, nullptr);
  std::vector<float*> recv(nComms, nullptr);
  std::vector<float> expected(nComms);

  for (int c = 0; c < nComms; ++c) {
    if (mpiRank == 0) NCCLCHECK(ncclGetUniqueId(&ids[c]));
    MPICHECK(MPI_Bcast(&ids[c], sizeof(ids[c]), MPI_BYTE, 0, MPI_COMM_WORLD));
  }

  NCCLCHECK(ncclGroupStart());
  for (int c = 0; c < nComms; ++c) {
    ncclConfig_t config = NCCL_CONFIG_INITIALIZER;
    if (c > 0) config.splitShare = 1;
    config.trafficClass = trafficClasses[c];
    NCCLCHECK(ncclCommInitRankConfig(&comms[c], mpiSize, ids[c], mpiRank, &config));
  }
  NCCLCHECK(ncclGroupEnd());

  for (int c = 0; c < nComms; ++c) {
    CUDACHECK(cudaStreamCreate(&streams[c]));
    CUDACHECK(cudaMalloc(&send[c], nbytes));
    CUDACHECK(cudaMalloc(&recv[c], nbytes));

    const float seed = static_cast<float>(mpiRank + 1) + 100.f * static_cast<float>(c);
    std::vector<float> hostSend(count, seed);
    CUDACHECK(cudaMemcpy(send[c], hostSend.data(), nbytes, cudaMemcpyHostToDevice));
    CUDACHECK(cudaMemset(recv[c], 0, nbytes));
    expected[c] = expectedAllReduceSum(mpiSize, mpiRank, c);
  }

  MPICHECK(MPI_Barrier(MPI_COMM_WORLD));

  for (int iter = 0; iter < nIters; ++iter) {
    NCCLCHECK(ncclGroupStart());
    for (int c = 0; c < nComms; ++c) {
      NCCLCHECK(ncclAllReduce(send[c], recv[c], count, ncclFloat, ncclSum, comms[c], streams[c]));
    }
    NCCLCHECK(ncclGroupEnd());

    for (int c = 0; c < nComms; ++c) {
      CUDACHECK(cudaStreamSynchronize(streams[c]));
    }
  }

  int errors = 0;
  for (int c = 0; c < nComms; ++c) {
    std::vector<float> host(count, 0.f);
    CUDACHECK(cudaMemcpy(host.data(), recv[c], nbytes, cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < count; ++i) {
      const float got = host[i];
      const float want = expected[c];
      if (got != want) {
        if (errors < 8) {
          fprintf(stderr, "rank %d comm %d elem %zu: got %f expected %f\n", mpiRank, c, i, got,
                  want);
        }
        ++errors;
        break;
      }
    }
  }

  int totalErrors = 0;
  MPICHECK(MPI_Allreduce(&errors, &totalErrors, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD));

  NCCLCHECK(ncclGroupStart());
  for (int c = 0; c < nComms; ++c) {
    NCCLCHECK(ncclCommDestroy(comms[c]));
  }
  NCCLCHECK(ncclGroupEnd());

  for (int c = 0; c < nComms; ++c) {
    CUDACHECK(cudaFree(send[c]));
    CUDACHECK(cudaFree(recv[c]));
    CUDACHECK(cudaStreamDestroy(streams[c]));
  }

  if (mpiRank == 0) {
    if (totalErrors == 0) {
      printf("Success: parallel AllReduce on %d communicators completed.\n", nComms);
      printf("Check NCCL NET logs for CC Group tx_priority matching each trafficClass.\n");
    } else {
      printf("FAIL: %d rank-local verification errors.\n", totalErrors);
    }
  }

  MPICHECK(MPI_Finalize());
  return totalErrors == 0 ? 0 : 1;
}
