
from mpi4py import MPI
import os
import hashlib
import getpass
import socket
import random
import time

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

assert size == 5, "Run with 5 MPI processes"

print(f"Rank: {rank}, PID: {os.getpid()}", flush=True)

if rank == 0:
    print("Username:", username)
    print("Hostname:", hostname)
    print("Seed:", S)

rng = random.Random(S + rank)

TRIALS = 20
out_of_order = 0
total_collisions = 0

# 1. Faulty implementation

for trial in range(TRIALS):

    comm.Barrier()

    if rank == 0:
        results = {}
        arrivals = []
        phase1_received = set()
        collisions = 0

        for step in range(8):
            status = MPI.Status()

            val = comm.recv(
                source=MPI.ANY_SOURCE,
                tag=MPI.ANY_TAG,
                status=status
            )

            source = status.Get_source()
            phase = status.Get_tag()

            results[(source, step)] = val
            arrivals.append((source, phase))

            if phase == 1:
                phase1_received.add(source)

            elif len(phase1_received) < size - 1:
                collisions += 1

        if collisions > 0:
            out_of_order += 1

        total_collisions += collisions

        print(
            f"Trial {trial + 1:02d}: "
            f"arrivals={arrivals}, "
            f"collisions={collisions}"
        )

    else:
        for phase in [1, 2]:

            time.sleep(rng.uniform(0, 0.02))

            payload = S + rank * 100 + phase

            comm.send(payload, dest=0, tag=phase)

    comm.Barrier()

# 2. Corrected implementation

if rank == 0:
    print("\n--- Faulty Implementation Results ---")
    print("Total trials:", TRIALS)
    print("Out-of-order trials:", out_of_order)
    print("Total collisions:", total_collisions)
    print(f"Frequency: {out_of_order / TRIALS * 100:.2f}%")

    print("\n--- Corrected Implementation ---")

    results = {}

for phase in [1, 2]:

    if rank == 0:

        for _ in range(size - 1):

            status = MPI.Status()

            comm.probe(
                source=MPI.ANY_SOURCE,
                tag=phase,
                status=status
            )

            source = status.Get_source()

            val = comm.recv(
                source=source,
                tag=phase
            )

            results[(source, phase)] = val

            print(
                f"Phase {phase}: "
                f"worker={source}, value={val}"
            )

    else:

        time.sleep(rng.uniform(0, 0.02))

        payload = S + rank * 100 + phase

        comm.send(payload, dest=0, tag=phase)

    comm.Barrier()

# 3. Verification

if rank == 0:

    expected = {
        (worker, phase): S + worker * 100 + phase
        for worker in range(1, size)
        for phase in [1, 2]
    }

    assert results == expected

    print("\n--- Final Verification ---")

    for key, value in sorted(results.items()):
        print(
            f"Worker {key[0]}, "
            f"Phase {key[1]}: {value}"
        )

    print("Phase reconstruction: PASSED")
    print("LAB 05 PASSED")
