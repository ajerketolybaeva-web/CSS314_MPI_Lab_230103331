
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

if rank == 0:
    print("Username:", username)
    print("Hostname:", hostname)
    print("Seed:", S)

# 1. Split communicator

color = rank % 2

sub_comm = comm.Split(
    color=color,
    key=rank
)

sub_rank = sub_comm.Get_rank()
sub_size = sub_comm.Get_size()

# 2. Shared-memory communicator

shm_comm = comm.Split_type(
    MPI.COMM_TYPE_SHARED,
    key=rank
)

shm_rank = shm_comm.Get_rank()
shm_size = shm_comm.Get_size()

# 3. Generate local vector

rng = np.random.default_rng(S + rank)

local_vector = rng.random(
    500, dtype=np.float64
)

# 4. Exclusive prefix scan

prefix = np.zeros_like(local_vector)

sub_comm.Exscan(
    local_vector,
    prefix,
    op=MPI.SUM
)

if sub_rank == 0:
    prefix.fill(0)

# 5. Calculate group totals

group_total = np.zeros_like(local_vector)

sub_comm.Reduce(
    local_vector,
    group_total,
    op=MPI.SUM,
    root=0
)

# 6. Create intercommunicator

remote_leader = 1 if color == 0 else 0

inter_comm = sub_comm.Create_intercomm(
    local_leader=0,
    peer_comm=comm,
    remote_leader=remote_leader,
    tag=100
)

# 7. Exchange totals between group leaders

if sub_rank == 0:

    remote_total = np.empty_like(group_total)

    inter_comm.Sendrecv(
        sendbuf=group_total,
        dest=0,
        sendtag=200,
        recvbuf=remote_total,
        source=0,
        recvtag=200
    )

    combined_total = group_total + remote_total

    checksum = float(np.sum(combined_total))

else:
    checksum = None

checksum = sub_comm.bcast(checksum, root=0)

# 8. Collect verification data

metadata = {
    "world_rank": rank,
    "color": color,
    "sub_rank": sub_rank,
    "shm_rank": shm_rank,
    "prefix_sum": float(np.sum(prefix)),
    "checksum": checksum
}

results = comm.gather(metadata, root=0)

all_vectors = comm.gather(
    local_vector,
    root=0
)

# 9. Verification

if rank == 0:

    reference = float(
        np.sum(np.stack(all_vectors))
    )

    print("\n--- Rank Mapping ---")

    print(
        f"{'World':<8}"
        f"{'Color':<8}"
        f"{'Sub':<8}"
        f"{'SHM':<8}"
        f"{'Checksum':<20}"
    )

    print("-" * 52)

    for item in sorted(
        results,
        key=lambda x: x["world_rank"]
    ):

        print(
            f"{item['world_rank']:<8}"
            f"{item['color']:<8}"
            f"{item['sub_rank']:<8}"
            f"{item['shm_rank']:<8}"
            f"{item['checksum']:<20.10f}"
        )

        np.testing.assert_allclose(
            item["checksum"],
            reference,
            rtol=0,
            atol=1e-9
        )

        r = item["world_rank"]

        previous = [
            all_vectors[i]
            for i in range(r)
            if i % 2 == item["color"]
        ]

        expected_prefix = (
            float(np.sum(previous))
            if previous else 0.0
        )

        np.testing.assert_allclose(
            item["prefix_sum"],
            expected_prefix,
            rtol=0,
            atol=1e-9
        )

    print("\n--- Verification ---")
    print("Even group: ranks 0, 2, 4, 6")
    print("Odd group: ranks 1, 3, 5, 7")
    print(f"Serial checksum: {reference:.10f}")

    print("Communicator split: PASSED")
    print("Exclusive prefix scan: PASSED")
    print("Inter-group exchange: PASSED")
    print("Checksum verification: PASSED")

# 10. Resource cleanup

inter_comm.Free()
sub_comm.Free()
shm_comm.Free()

comm.Barrier()

if rank == 0:
    print("Communicator cleanup: PASSED")
    print("LAB 12 PASSED")
