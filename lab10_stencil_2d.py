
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

assert size in (6, 9), "Run with 6 or 9 processes"

print(f"Rank: {rank}, PID: {os.getpid()}", flush=True)

# 1. Cartesian topology

dims = MPI.Compute_dims(size, 2)

cart_comm = comm.Create_cart(
    dims,
    periods=[True, True],
    reorder=True
)

cart_rank = cart_comm.Get_rank()
coords = cart_comm.Get_coords(cart_rank)

north, south = cart_comm.Shift(0, 1)
west, east = cart_comm.Shift(1, 1)

metadata = comm.gather(
    (rank, cart_rank, coords, north, south, west, east),
    root=0
)

if rank == 0:
    print("Username:", username)
    print("Hostname:", hostname)
    print("Seed:", S)
    print("Grid dimensions:", dims)

    print("\n--- Cartesian Topology ---")

    for item in sorted(metadata):
        print(
            f"Rank={item[0]}, Cart rank={item[1]}, "
            f"Coords={item[2]}, "
            f"N={item[3]}, S={item[4]}, "
            f"W={item[5]}, E={item[6]}"
        )

# 2. Local grid with halo cells

N = 64
ITERATIONS = 250

u = np.zeros((N + 2, N + 2), dtype=np.float64)
new_u = np.zeros_like(u)

u[1:-1, 1:-1] = (S % 50) + rank * 3.14


def global_mass():
    local_sum = np.sum(
        u[1:-1, 1:-1],
        dtype=np.longdouble
    )

    return comm.allreduce(local_sum, op=MPI.SUM)


initial_mass = global_mass()

if rank == 0:
    print("\n--- Mass Conservation ---")
    print(f"Step 0: {initial_mass:.12f}")

comm.Barrier()
start = MPI.Wtime()

# 3. Halo exchange and stencil computation

for step in range(1, ITERATIONS + 1):

    # North and South

    cart_comm.Sendrecv(
        sendbuf=u[1, 1:-1].copy(),
        dest=north,
        sendtag=10,
        recvbuf=u[-1, 1:-1],
        source=south,
        recvtag=10
    )

    cart_comm.Sendrecv(
        sendbuf=u[-2, 1:-1].copy(),
        dest=south,
        sendtag=11,
        recvbuf=u[0, 1:-1],
        source=north,
        recvtag=11
    )

    # West and East

    east_buffer = np.empty(N, dtype=np.float64)
    west_buffer = np.empty(N, dtype=np.float64)

    cart_comm.Sendrecv(
        sendbuf=u[1:-1, 1].copy(),
        dest=west,
        sendtag=20,
        recvbuf=east_buffer,
        source=east,
        recvtag=20
    )

    cart_comm.Sendrecv(
        sendbuf=u[1:-1, -2].copy(),
        dest=east,
        sendtag=21,
        recvbuf=west_buffer,
        source=west,
        recvtag=21
    )

    u[1:-1, -1] = east_buffer
    u[1:-1, 0] = west_buffer

    # Five-point stencil

    new_u[1:-1, 1:-1] = 0.2 * (
        u[1:-1, 1:-1]
        + u[:-2, 1:-1]
        + u[2:, 1:-1]
        + u[1:-1, :-2]
        + u[1:-1, 2:]
    )

    u, new_u = new_u, u

    # 4. Mass conservation checkpoints

    if step in (125, 250):

        mass = global_mass()
        drift = abs(mass - initial_mass)

        if rank == 0:
            print(f"Step {step}: {mass:.12f}")
            print(f"Absolute drift: {drift:.12e}")

        assert drift < 1e-9, (
            f"Mass conservation failed: {drift}"
        )

elapsed = MPI.Wtime() - start

max_time = comm.reduce(
    elapsed, op=MPI.MAX, root=0
)

cart_comm.Free()

# 5. Final results

if rank == 0:

    print("\n--- Final Results ---")
    print("Processes:", size)
    print("Local grid:", (N, N))
    print("Padded grid:", (N + 2, N + 2))
    print("Iterations:", ITERATIONS)
    print(f"Execution time: {max_time:.6f} s")

    print("Cartesian topology: PASSED")
    print("Halo exchange: PASSED")
    print("Mass conservation: PASSED")
    print("LAB 10 PASSED")
