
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

assert size == 6, "Run with 6 MPI processes"

print(f"Rank: {rank}, PID: {os.getpid()}", flush=True)

K = 12
N = 50_000

if rank == 0:
    print("Username:", username)
    print("Hostname:", hostname)
    print("Seed:", S)
    print("Processes:", size)

# 1. Generate local random values

rng = np.random.default_rng(S + rank * 7919)

local_data = rng.random(N, dtype=np.float64)

local_top = np.ascontiguousarray(
    np.unique(local_data)[-K:][::-1]
)

# 2. Custom reduction function

def topk_merge(invec, inoutvec, datatype):

    a = np.frombuffer(invec, dtype=np.float64)
    b = np.frombuffer(inoutvec, dtype=np.float64)

    for offset in range(0, len(a), K):

        merged = np.concatenate([
            a[offset:offset + K],
            b[offset:offset + K]
        ])

        unique_values = np.unique(merged)

        top = unique_values[-K:][::-1]

        b[offset:offset + K] = -np.inf
        b[offset:offset + len(top)] = top


# 3. Register datatype and custom MPI operation

topk_dtype = MPI.DOUBLE.Create_contiguous(K)
topk_dtype.Commit()

custom_op = MPI.Op.Create(
    topk_merge,
    commute=True
)

global_top = np.empty(K, dtype=np.float64)

# 4. Distributed reduction

comm.Barrier()
start = MPI.Wtime()

comm.Reduce(
    [local_top, 1, topk_dtype],
    [global_top, 1, topk_dtype]
    if rank == 0 else None,
    op=custom_op,
    root=0
)

elapsed = MPI.Wtime() - start

# 5. Gather original values for verification

all_data = comm.gather(local_data, root=0)

max_time = comm.reduce(
    elapsed, op=MPI.MAX, root=0
)

# 6. Free MPI resources

custom_op.Free()
topk_dtype.Free()

# 7. Serial verification

if rank == 0:

    combined = np.concatenate(all_data)

    reference = np.unique(combined)[-K:][::-1]

    np.testing.assert_array_equal(
        global_top, reference
    )

    print("\n--- Configuration ---")
    print("Values per rank:", N)
    print("Total values:", len(combined))
    print("Top K:", K)

    print("\n--- Top 12 Results ---")
    print(f"{'Position':<12}{'MPI Result':<22}{'Serial Result'}")
    print("-" * 58)

    for i in range(K):
        print(
            f"{i + 1:<12}"
            f"{global_top[i]:<22.15f}"
            f"{reference[i]:.15f}"
        )

    print("\n--- Verification ---")
    print("Maximum error:", np.max(
        np.abs(global_top - reference)
    ))

    print(f"Reduction time: {max_time:.8f} s")
    print("Top-K verification: PASSED")
    print("Custom MPI operation freed")
    print("Custom datatype freed")
    print("LAB 08 PASSED")
