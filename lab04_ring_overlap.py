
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

if rank == 0:
    print("Username:", username)
    print("Hostname:", hostname)
    print("Seed:", S)
    print("Processes:", size)

N = 2_000_000

next_rank = (rank + 1) % size
prev_rank = (rank - 1) % size

original = np.full(
    N, (S % 97) + rank * 0.5,
    dtype=np.float64
)

rng = np.random.default_rng(S + rank)

matrix = rng.random((1500, 1500))
vector = rng.random(1500)


def local_computation():
    for _ in range(20):
        result = matrix @ vector

    return result


def run_ring(overlap):
    send_buf = original.copy()
    recv_buf = np.empty_like(send_buf)

    comm.Barrier()
    start = MPI.Wtime()

    for hop in range(size):

        requests = [
            comm.Irecv(
                recv_buf,
                source=prev_rank,
                tag=hop
            ),
            comm.Isend(
                send_buf,
                dest=next_rank,
                tag=hop
            )
        ]

        if overlap:
            local_computation()
            MPI.Request.Waitall(requests)
        else:
            MPI.Request.Waitall(requests)
            local_computation()

        send_buf, recv_buf = recv_buf, send_buf

    elapsed = MPI.Wtime() - start

    valid = np.allclose(send_buf, original)

    global_valid = comm.allreduce(
        bool(valid), op=MPI.LAND
    )

    max_time = comm.allreduce(
        elapsed, op=MPI.MAX
    )

    assert global_valid, "Ring verification failed"

    return max_time


# Warmup
local_computation()

# Benchmark
serialized_time = run_ring(overlap=False)
overlapped_time = run_ring(overlap=True)

if rank == 0:

    print("\n--- Ring Configuration ---")
    print("Ranks:", size)
    print("Array elements:", N)
    print("Array size:", original.nbytes / 1e6, "MB")
    print("Total hops:", size)

    print("\n--- Timing Results ---")
    print(f"Serialized: {serialized_time:.6f} s")
    print(f"Overlapped: {overlapped_time:.6f} s")

    speedup = serialized_time / overlapped_time

    improvement = (
        1 - overlapped_time / serialized_time
    ) * 100

    print(f"Speedup: {speedup:.3f}x")
    print(f"Time reduction: {improvement:.2f}%")

    print("\nOriginal vectors recovered: PASSED")
    print("LAB 04 PASSED")
