
"""
Structural bug fixes:

1. Element loss:
   Remainder elements must be distributed to lower ranks.

2. Buffer sizing:
   Each rank allocates counts[rank] elements.

3. Type and layout:
   All buffers must be contiguous float64 arrays,
   matching MPI.DOUBLE.
"""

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

L = 1000 + (S % 313)

# 1. Calculate counts and displacements

base = L // size
remainder = L % size

counts = [
    base + (1 if r < remainder else 0)
    for r in range(size)
]

displs = [0] * size

for i in range(1, size):
    displs[i] = displs[i - 1] + counts[i - 1]

assert sum(counts) == L

# 2. Generate global array

if rank == 0:
    print("Username:", username)
    print("Hostname:", hostname)
    print("Seed:", S)
    print("Processes:", size)
    print("Array length:", L)

    rng = np.random.default_rng(S)

    global_arr = np.ascontiguousarray(
        rng.random(L), dtype=np.float64
    )

    out_arr = np.empty(L, dtype=np.float64)

    print("\n--- Faulty Version Analysis ---")
    print("Elements lost:", remainder)

    print("\n--- Corrected Distribution ---")
    print("Counts:", counts)
    print("Displacements:", displs)

else:
    global_arr = None
    out_arr = None

# 3. Allocate correct local buffer

local_buf = np.empty(
    counts[rank], dtype=np.float64
)

# 4. Scatterv

comm.Scatterv(
    [global_arr, counts, displs, MPI.DOUBLE]
    if rank == 0 else None,
    local_buf,
    root=0
)

print(
    f"Rank {rank}: received "
    f"{local_buf.size} elements",
    flush=True
)

# 5. Local transformation

local_buf = np.ascontiguousarray(
    np.sin(local_buf) + rank,
    dtype=np.float64
)

# 6. Gatherv

comm.Gatherv(
    local_buf,
    [out_arr, counts, displs, MPI.DOUBLE]
    if rank == 0 else None,
    root=0
)

# 7. Serial verification

if rank == 0:

    reference = np.empty(L, dtype=np.float64)

    for r in range(size):

        start = displs[r]
        end = start + counts[r]

        reference[start:end] = (
            np.sin(global_arr[start:end]) + r
        )

    max_error = np.max(
        np.abs(out_arr - reference)
    )

    np.testing.assert_array_equal(
        out_arr, reference
    )

    print("\n--- Verification ---")
    print("Original length:", L)
    print("Reconstructed length:", len(out_arr))
    print("Maximum error:", max_error)
    print("Lost elements: 0")
    print("Zero-tolerance verification: PASSED")
    print(f"LAB 06 PASSED with {size} ranks")
