
# MPI Parallel Computing Laboratory

Parallel and Distributed Computing laboratory assignments 
implemented in Python using mpi4py.

## Student Information

- Student: Akerke Tolybayeva
- Student ID: 230103331
- University: SDU University
- Program: Information Systems

## Technologies

- Python 3
- Open MPI
- mpi4py
- NumPy
- psutil

## Laboratory Assignments

| Lab | Topic | MPI Processes |
|---|---|---:|
| 01 | Process Identity and CPU Affinity | 6 |
| 02 | Eager Limit and Deadlock | 2 |
| 03 | Buffer Protocol Benchmark | 4 |
| 04 | Non-Blocking Ring Shift | 8 |
| 05 | Wildcard Tag Forensics | 5 |
| 06 | Scatterv and Gatherv Repair | 3, 5, 7 |
| 07 | Collective Synchronization | 4 |
| 08 | Custom Top-K Reduction | 6 |
| 09 | Monte Carlo Integration | 8 |
| 10 | 2D Halo Exchange | 6 |
| 11 | Derived Vector Datatypes | 2 |
| 12 | Communicator Splitting | 8 |
| 13 | Parallel Binary File I/O | 4 |
| 14 | Dynamic Master-Worker Task Pool | 6 |

## Installation

    brew install open-mpi
    python3 -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt

## Execution

Example:

    mpirun -np 6 python lab01_topology.py

Labs 02 and 07 use internal subprocess watchdogs:

    python lab02_eager_probe.py
    python lab07_collective_sync.py

## Reproducibility

Each laboratory uses a deterministic machine-bound seed
generated from the operating system username and hostname
using SHA-256 hashing.

## Execution Logs

Terminal outputs and experimental results are stored
in the logs/ directory.

## Environment

- macOS ARM64
- Apple Silicon MacBook Air
- Python 3.14
- Open MPI 5.0.11
