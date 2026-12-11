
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

assert size == 2, "Run with 2 MPI processes"

print(f"Rank: {rank}, PID: {os.getpid()}", flush=True)

ROWS = 1000
COLS = 1000

c = S % COLS

# 1. Create MPI derived datatype

dtype = MPI.DOUBLE.Create_vector(
    count=ROWS,
    blocklength=1,
    stride=COLS
)

dtype.Commit()

if rank == 0:

    print("Username:", username)
    print("Hostname:", hostname)
    print("Seed:", S)

    rng = np.random.default_rng(S)

    matrix = rng.random(
        (ROWS, COLS),
        dtype=np.float64
    )

    assert matrix.flags["C_CONTIGUOUS"]

    print("\n--- Matrix Configuration ---")
    print("Matrix shape:", matrix.shape)
    print("Selected column:", c)
    print("Matrix size:", matrix.nbytes, "bytes")
    print("Vector datatype size:", dtype.Get_size())

    # Zero-copy view with column offset
    buffer = matrix.ravel()[c:]

    assert np.shares_memory(buffer, matrix)

    start = MPI.Wtime()

    # 2. Send strided column
    comm.Send(
        [buffer, 1, dtype],
        dest=1,
        tag=10
    )

    elapsed = MPI.Wtime() - start

    # 3. Verify returned column
    returned = np.empty(ROWS, dtype=np.float64)

    comm.Recv(
        returned,
        source=1,
        tag=20
    )

    bitwise_equal = np.array_equal(
        returned.view(np.uint64),
        matrix[:, c].view(np.uint64)
    )

    assert bitwise_equal

    print("\n--- Verification ---")
    print("Elements transferred:", len(returned))
    print("Shared memory view:", True)
    print("Bit-for-bit equality:", bitwise_equal)
    print(f"Transfer time: {elapsed:.8f} s")

    print("\nFirst 5 received values:")
    print(returned[:5])

else:

    # Receive into contiguous buffer
    received = np.empty(
        ROWS, dtype=np.float64
    )

    comm.Recv(
        received,
        source=0,
        tag=10
    )

    comm.Send(
        received,
        dest=0,
        tag=20
    )

    print(
        f"Rank 1 received {received.size} elements",
        flush=True
    )

# 4. Resource cleanup

dtype.Free()

comm.Barrier()

if rank == 0:

    print("\nDerived datatype cleanup: PASSED")
    print("Zero-copy column transfer: PASSED")
    print("LAB 11 PASSED")
