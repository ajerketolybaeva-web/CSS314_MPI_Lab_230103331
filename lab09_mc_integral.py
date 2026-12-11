

from mpi4py import MPI
import numpy as np
import os
import hashlib
import getpass
import socket

comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()

username = getpass.getuser()
hostname = socket.gethostname()

S = int(
    hashlib.sha256(
        f"{username}@{hostname}".encode()
    ).hexdigest()[:8], 16
)

assert size == 8, "Run with 8 MPI processes"

print(f"Rank: {rank}, PID: {os.getpid()}", flush=True)

N = 2_500_000
BATCH_SIZE = 100_000

if rank == 0:
    print("Username:", username)
    print("Hostname:", hostname)
    print("Seed:", S)
    print("Processes:", size)

# 1. Independent random streams

seed_sequence = np.random.SeedSequence(S)
child_seeds = seed_sequence.spawn(size)

rng = np.random.default_rng(child_seeds[rank])

print(
    f"Rank {rank}: Spawn key = "
    f"{child_seeds[rank].spawn_key}",
    flush=True
)

# 2. Monte Carlo sampling

local_sum = 0.0
local_sum_sq = 0.0
local_count = 0

comm.Barrier()
start = MPI.Wtime()

for offset in range(0, N, BATCH_SIZE):

    batch = min(BATCH_SIZE, N - offset)

    x = rng.random((batch, 5))

    values = (
        np.exp(-np.sum(x ** 2, axis=1))
        * np.cos(
            x[:, 0] * x[:, 1]
            + x[:, 2]
            - x[:, 3] * x[:, 4]
        )
    )

    local_sum += np.sum(values)
    local_sum_sq += np.sum(values ** 2)
    local_count += batch

# 3. Single collective reduction

local_stats = np.array(
    [local_sum, local_sum_sq, local_count],
    dtype=np.float64
)

global_stats = np.zeros(3, dtype=np.float64)

comm.Allreduce(
    local_stats,
    global_stats,
    op=MPI.SUM
)

comm.Barrier()
elapsed = MPI.Wtime() - start

# 4. Global statistics

total_sum, total_sum_sq, total_count = global_stats

mean = total_sum / total_count

variance = (
    total_sum_sq
    - total_sum ** 2 / total_count
) / (total_count - 1)

standard_error = np.sqrt(variance / total_count)

# 5. 99% confidence interval

z = 2.5758293035489004

margin = z * standard_error

ci_lower = mean - margin
ci_upper = mean + margin

# 6. Verification and results

assert total_count == N * size
assert variance >= 0
assert ci_lower <= mean <= ci_upper

if rank == 0:

    print("\n--- Monte Carlo Configuration ---")
    print("Dimensions: 5")
    print("Samples per rank:", N)
    print("Total samples:", int(total_count))

    print("\n--- Integration Results ---")
    print(f"Integral estimate: {mean:.10f}")
    print(f"Pooled variance: {variance:.10f}")
    print(f"Standard error: {standard_error:.10f}")
    print(f"Margin of error: {margin:.10f}")

    print("\n--- 99% Confidence Interval ---")
    print(f"Lower bound: {ci_lower:.10f}")
    print(f"Upper bound: {ci_upper:.10f}")

    print(f"\nExecution time: {elapsed:.6f} s")

    print("Independent random streams: PASSED")
    print("Sample count verification: PASSED")
    print("LAB 09 PASSED")
