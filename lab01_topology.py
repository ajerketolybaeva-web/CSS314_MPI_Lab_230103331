
from mpi4py import MPI
import os
import socket
import getpass
import hashlib
import psutil

comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()

username = getpass.getuser()
hostname = socket.gethostname()

S = int(
    hashlib.sha256(
        f"{username}@{hostname}".encode()
    ).hexdigest()[:8],
    16
)

try:
    affinity = sorted(os.sched_getaffinity(0))
except (AttributeError, OSError):
    try:
        affinity = psutil.Process().cpu_affinity()
    except (AttributeError, NotImplementedError, OSError):
        affinity = "Unavailable on macOS"

data = {
    "rank": rank,
    "pid": os.getpid(),
    "ppid": os.getppid(),
    "processor": MPI.Get_processor_name(),
    "affinity": affinity
}

results = comm.gather(data, root=0)

if rank == 0:
    print(f"Username: {username}")
    print(f"Hostname: {hostname}")
    print(f"Seed: {S}")
    print(f"Processes: {size}")

    print("-" * 100)
    print(f"{'Rank':<8}{'PID':<10}{'PPID':<10}{'Processor':<30}{'Affinity'}")
    print("-" * 100)

    for item in sorted(results, key=lambda x: x["rank"]):
        print(
            f"{item['rank']:<8}"
            f"{item['pid']:<10}"
            f"{item['ppid']:<10}"
            f"{item['processor']:<30}"
            f"{item['affinity']}"
        )

    print("-" * 100)
