
from mpi4py import MPI
import os
import hashlib
import getpass
import socket
import math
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

assert size == 6, "Run with 6 MPI processes"

print(f"Rank: {rank}, PID: {os.getpid()}", flush=True)

TAG_WORK = 1
TAG_STOP = 2
TAG_RESULT = 3

NUM_TASKS = 64


# 1. Primality and factorization function

def factorize(n):

    if n % 2 == 0:
        return False, 2

    limit = math.isqrt(n)

    for divisor in range(3, limit + 1, 2):

        if n % divisor == 0:
            return False, divisor

    return True, n


comm.Barrier()

# 2. Master process

if rank == 0:

    print("Username:", username)
    print("Hostname:", hostname)
    print("Seed:", S)
    print("Processes:", size)

    tasks = [
        (t, 10**12 + (S % 10**6) + t * 9973)
        for t in range(NUM_TASKS)
    ]

    next_task = 0
    completed = 0

    results = {}

    worker_stats = {
        r: {"tasks": 0, "cpu_time": 0.0}
        for r in range(1, size)
    }

    start = MPI.Wtime()

    # Initial task distribution

    for worker in range(1, size):

        comm.send(
            tasks[next_task],
            dest=worker,
            tag=TAG_WORK
        )

        next_task += 1

    # 3. Dynamic scheduling

    while completed < NUM_TASKS:

        status = MPI.Status()

        comm.probe(
            source=MPI.ANY_SOURCE,
            tag=TAG_RESULT,
            status=status
        )

        worker = status.Get_source()

        result = comm.recv(
            source=worker,
            tag=TAG_RESULT
        )

        task_id, n, is_prime, factor, elapsed = result

        results[task_id] = (is_prime, factor)

        worker_stats[worker]["tasks"] += 1
        worker_stats[worker]["cpu_time"] += elapsed

        completed += 1

        print(
            f"Task {task_id:02d}: "
            f"worker={worker}, "
            f"N={n}, prime={is_prime}, "
            f"factor={factor}, "
            f"CPU time={elapsed:.6f}s"
        )

        # Assign next task

        if next_task < NUM_TASKS:

            comm.send(
                tasks[next_task],
                dest=worker,
                tag=TAG_WORK
            )

            next_task += 1

    # 4. Poison-pill termination

    for worker in range(1, size):

        comm.send(
            None,
            dest=worker,
            tag=TAG_STOP
        )

    comm.Barrier()
    parallel_time = MPI.Wtime() - start

    # 5. Serial baseline

    start = MPI.Wtime()

    serial_results = {
        task_id: factorize(n)
        for task_id, n in tasks
    }

    serial_time = MPI.Wtime() - start

    # 6. Verification

    assert results == serial_results
    assert len(results) == NUM_TASKS

    assert sum(
        stat["tasks"]
        for stat in worker_stats.values()
    ) == NUM_TASKS

    # 7. Load balance statistics

    print("\n--- Worker Load Balance ---")

    print(
        f"{'Worker':<10}"
        f"{'Tasks':<10}"
        f"{'CPU Time (s)':<20}"
        f"{'Utilization (%)'}"
    )

    print("-" * 60)

    for worker, stat in worker_stats.items():

        utilization = (
            stat["cpu_time"] / parallel_time * 100
        )

        print(
            f"{worker:<10}"
            f"{stat['tasks']:<10}"
            f"{stat['cpu_time']:<20.6f}"
            f"{utilization:.2f}"
        )

    speedup = serial_time / parallel_time

    efficiency = speedup / (size - 1) * 100

    prime_count = sum(
        result[0] for result in results.values()
    )

    print("\n--- Performance Results ---")
    print("Total tasks:", NUM_TASKS)
    print("Completed tasks:", completed)
    print("Worker processes:", size - 1)
    print("Prime numbers:", prime_count)
    print("Composite numbers:", NUM_TASKS - prime_count)

    print(f"Serial time: {serial_time:.6f} s")
    print(f"Parallel time: {parallel_time:.6f} s")
    print(f"Speedup: {speedup:.3f}x")
    print(f"Efficiency: {efficiency:.2f}%")

    print("\nSerial verification: PASSED")
    print("Dynamic scheduling: PASSED")
    print("Poison-pill termination: PASSED")
    print("LAB 14 PASSED")


# 8. Worker processes

else:

    while True:

        status = MPI.Status()

        task = comm.recv(
            source=0,
            tag=MPI.ANY_TAG,
            status=status
        )

        if status.Get_tag() == TAG_STOP:

            print(
                f"Worker {rank}: stopped",
                flush=True
            )

            break

        task_id, n = task

        start = time.process_time()

        is_prime, factor = factorize(n)

        elapsed = time.process_time() - start

        comm.send(
            (task_id, n, is_prime, factor, elapsed),
            dest=0,
            tag=TAG_RESULT
        )

    comm.Barrier()
