'Experimental Results\n\n--- lab03.txt ---\nRank: 0, PID: 35304\nUsername: akerketolybaeva\nHostname: MacBook-Air-Akerke-3.local\nSeed: 4212823542\nRank: 1, PID: 35305\nRank: 3, PID: 35307\nRank: 2, PID: 35306\nMatrix shape: (4096, 4096)\nMatrix size: 128.0 MiB\n\n--- Non-contiguous slice test ---\nExpected error: BufferError\nMessage: dlpack: buffer is not contiguous\n\n--- Timing Results ---\nMethod                         Mean time (ms)\n---------------------------------------------\ncomm.bcast                             70.745\ncomm.Bcast                             13.914\n---------------------------------------------\nSpeedup: 5.085x\n\nNon-contiguous slice: (4096, 2048)\nContiguous: False\nRanks reporting error: 4\nCorrected buffer verification: PASSED\nLAB 03 PASSED\n'
# Analysis:
# Lowercase bcast uses Python object serialization.
# Uppercase Bcast directly communicates NumPy buffers,
# avoiding Python pickle serialization overhead.
# The slice M[:, ::2] is non-contiguous in memory.
# np.ascontiguousarray creates a contiguous buffer
# suitable for direct MPI communication.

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

print(f"Rank: {rank}, PID: {os.getpid()}", flush=True)

SHAPE = (4096, 4096)
ITERATIONS = 15
WARMUP = 2

if rank == 0:
    print("Username:", username)
    print("Hostname:", hostname)
    print("Seed:", S)

    rng = np.random.default_rng(S)
    M = rng.random(SHAPE, dtype=np.float64)

    print("Matrix shape:", M.shape)
    print("Matrix size:", M.nbytes / 1024**2, "MiB")
else:
    M = None

pickle_times = []
buffer_times = []

# 1. Lowercase bcast
for i in range(ITERATIONS + WARMUP):

    comm.Barrier()
    start = MPI.Wtime()

    received = comm.bcast(M, root=0)

    elapsed = MPI.Wtime() - start
    elapsed = comm.allreduce(elapsed, op=MPI.MAX)

    if i >= WARMUP:
        pickle_times.append(elapsed)

    del received

# 2. Uppercase Bcast
if rank != 0:
    M = np.empty(SHAPE, dtype=np.float64)

for i in range(ITERATIONS + WARMUP):

    comm.Barrier()
    start = MPI.Wtime()

    comm.Bcast(M, root=0)

    elapsed = MPI.Wtime() - start
    elapsed = comm.allreduce(elapsed, op=MPI.MAX)

    if i >= WARMUP:
        buffer_times.append(elapsed)

# 3. Non-contiguous slice
if rank == 0:
    print("\n--- Non-contiguous slice test ---")

sliced = M[:, ::2]
failed = False

try:
    comm.Bcast(sliced, root=0)

except Exception as e:
    failed = True

    if rank == 0:
        print("Expected error:", type(e).__name__)
        print("Message:", e)

failures = comm.allreduce(int(failed), op=MPI.SUM)

# 4. Corrected contiguous buffer
contiguous = np.ascontiguousarray(sliced)

comm.Bcast(contiguous, root=0)

assert contiguous.flags["C_CONTIGUOUS"]
assert np.array_equal(contiguous, sliced)

# 5. Results
if rank == 0:

    pickle_mean = np.mean(pickle_times)
    buffer_mean = np.mean(buffer_times)

    print("\n--- Timing Results ---")
    print(f"{'Method':<25}{'Mean time (ms)':>20}")
    print("-" * 45)

    print(f"{'comm.bcast':<25}{pickle_mean * 1000:>20.3f}")
    print(f"{'comm.Bcast':<25}{buffer_mean * 1000:>20.3f}")

    print("-" * 45)
    print(f"Speedup: {pickle_mean / buffer_mean:.3f}x")

    print("\nNon-contiguous slice:", sliced.shape)
    print("Contiguous:", sliced.flags["C_CONTIGUOUS"])
    print("Ranks reporting error:", failures)

    print("Corrected buffer verification: PASSED")
    print("LAB 03 PASSED")
