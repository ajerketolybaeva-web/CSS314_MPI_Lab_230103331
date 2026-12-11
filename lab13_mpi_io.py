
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

assert size == 4, "Run with 4 MPI processes"

print(f"Rank: {rank}, PID: {os.getpid()}", flush=True)

N = 25_000
filename = f"output_{S}.bin"

if rank == 0:
    print("Username:", username)
    print("Hostname:", hostname)
    print("Seed:", S)
    print("Processes:", size)
    print("Filename:", filename)

# 1. Generate local data

local_arr = (
    S + rank * 100_000
    + np.arange(N, dtype=np.int64)
)

# 2. Calculate file offset

offset = rank * N * 8

print(
    f"Rank {rank}: elements={N}, "
    f"offset={offset} bytes",
    flush=True
)

# 3. Open shared binary file

fh = MPI.File.Open(
    comm,
    filename,
    MPI.MODE_CREATE | MPI.MODE_WRONLY
)

fh.Set_size(N * size * 8)

# 4. Configure file view

fh.Set_view(
    disp=offset,
    etype=MPI.INT64_T,
    filetype=MPI.INT64_T
)

comm.Barrier()
start = MPI.Wtime()

# 5. Collective parallel write

fh.Write_all(local_arr)

fh.Close()

elapsed = MPI.Wtime() - start

max_time = comm.reduce(
    elapsed,
    op=MPI.MAX,
    root=0
)

comm.Barrier()

# 6. Read and verify binary file

if rank == 0:

    received = np.fromfile(
        filename,
        dtype=np.int64
    )

    expected = np.concatenate([
        S + r * 100_000
        + np.arange(N, dtype=np.int64)
        for r in range(size)
    ])

    expected_size = N * size * 8
    actual_size = os.path.getsize(filename)

    assert len(received) == N * size
    assert actual_size == expected_size
    assert np.all(np.diff(received) > 0)

    np.testing.assert_array_equal(
        received,
        expected
    )

    print("\n--- File Verification ---")
    print("Elements per rank:", N)
    print("Total elements:", len(received))
    print("Expected file size:", expected_size, "bytes")
    print("Actual file size:", actual_size, "bytes")

    print("\n--- Binary Layout ---")

    for r in range(size):

        begin = r * N
        end = (r + 1) * N

        print(
            f"Rank {r}: "
            f"first={received[begin]}, "
            f"last={received[end - 1]}"
        )

    print("\n--- Performance ---")
    print(f"Write time: {max_time:.8f} s")

    throughput = actual_size / max_time / 1e6

    print(f"Throughput: {throughput:.3f} MB/s")

    print("\nFile size verification: PASSED")
    print("Data ordering: PASSED")
    print("Exact equality: PASSED")

    # 7. Cleanup

    os.remove(filename)

    assert not os.path.exists(filename)

    print("Binary file cleanup: PASSED")
    print("LAB 13 PASSED")

comm.Barrier()
