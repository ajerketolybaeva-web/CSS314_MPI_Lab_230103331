'Experimental Results\n\n--- lab01_bound.txt ---\n--------------------------------------------------------------------------\nA request was made to bind a process, but at least one node does NOT\nsupport binding processes to cpus.\n\nNode: MacBook-Air-Akerke-3\n\nPRRTE uses the "hwloc" library to perform process and memory\nbinding. This error message means that hwloc has indicated that\nprocessor binding support is not available on this machine.\n\nOn OS X, processor and memory binding is not available at all (i.e.,\nthe OS does not expose this functionality).\n\nOn Linux, lack of the functionality can mean that you are on a\nplatform where processor and memory affinity is not supported in Linux\nitself, or that hwloc was built without NUMA and/or processor affinity\nsupport. When building hwloc (which, depending on your PRRTE\ninstallation, may be embedded in PRRTE itself), it is important to\nhave the libnuma header and library files available. Different linux\ndistributions package these files under different names; look for\npackages with the word "numa" in them. You may also need a developer\nversion of the package (e.g., with "dev" or "devel" in the name) to\nobtain the relevant header files.\n\nIf you are getting this message on a non-OS X, non-Linux platform,\nthen hwloc does not support processor / memory affinity on this\nplatform. If the OS/platform does actually support processor / memory\naffinity, then you should contact the hwloc maintainers:\nhttps://github.com/open-mpi/hwloc.\n--------------------------------------------------------------------------\n\x00\n\n--- lab01_mapped.txt ---\nUsername: akerketolybaeva\nHostname: MacBook-Air-Akerke-3.local\nSeed: 4212823542\nProcesses: 6\n----------------------------------------------------------------------------------------------------\nRank    PID       PPID      Processor                     Affinity\n----------------------------------------------------------------------------------------------------\n0       35194     35192     MacBook-Air-Akerke-3.local    Unavailable on macOS\n1       35195     35192     MacBook-Air-Akerke-3.local    Unavailable on macOS\n2       35196     35192     MacBook-Air-Akerke-3.local    Unavailable on macOS\n3       35197     35192     MacBook-Air-Akerke-3.local    Unavailable on macOS\n4       35198     35192     MacBook-Air-Akerke-3.local    Unavailable on macOS\n5       35199     35192     MacBook-Air-Akerke-3.local    Unavailable on macOS\n----------------------------------------------------------------------------------------------------\n\n\n--- lab01_normal.txt ---\nUsername: akerketolybaeva\nHostname: MacBook-Air-Akerke-3.local\nSeed: 4212823542\nProcesses: 6\n----------------------------------------------------------------------------------------------------\nRank    PID       PPID      Processor                     Affinity\n----------------------------------------------------------------------------------------------------\n0       35175     35173     MacBook-Air-Akerke-3.local    Unavailable on macOS\n1       35176     35173     MacBook-Air-Akerke-3.local    Unavailable on macOS\n2       35177     35173     MacBook-Air-Akerke-3.local    Unavailable on macOS\n3       35178     35173     MacBook-Air-Akerke-3.local    Unavailable on macOS\n4       35179     35173     MacBook-Air-Akerke-3.local    Unavailable on macOS\n5       35180     35173     MacBook-Air-Akerke-3.local    Unavailable on macOS\n----------------------------------------------------------------------------------------------------\n'
# Analysis:
# MPI launches independent processes with unique PIDs.
# Parent PIDs depend on the MPI runtime launch mechanism.
# macOS does not expose Linux-style CPU affinity masks.
# Therefore, individual CPU affinity sets cannot be
# directly compared using sched_getaffinity on this system.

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
