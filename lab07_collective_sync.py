
import os
import sys
import hashlib
import getpass
import socket
import subprocess
import signal

import numpy as np

username = getpass.getuser()
hostname = socket.gethostname()

S = int(
    hashlib.sha256(
        f"{username}@{hostname}".encode()
    ).hexdigest()[:8], 16
)


def worker(mode):
    from mpi4py import MPI

    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()

    assert size == 4

    print(
        f"Rank: {rank}, PID: {os.getpid()}",
        flush=True
    )

    # 1. Faulty implementation

    if mode == "broken":

        for it in range(1, 500):

            res = abs(np.sin(S + rank * it))

            if res < 0.05:

                print(
                    f"Rank {rank} exits at iteration {it}, "
                    f"residual={res:.8f}",
                    flush=True
                )

                break

            global_max = comm.allreduce(
                res, op=MPI.MAX
            )

    # 2. Corrected implementation

    else:

        converged = False

        for it in range(1, 500):

            res = abs(np.sin(S + rank * it))

            global_max = comm.allreduce(
                res, op=MPI.MAX
            )

            if rank == 0:
                print(
                    f"Iteration {it:03d}: "
                    f"global residual={global_max:.8f}"
                )

            if global_max < 0.05:
                converged = True
                break

        comm.Barrier()

        if rank == 0:

            print("\n--- Synchronization Results ---")
            print("Iterations:", it)
            print(f"Global residual: {global_max:.8f}")
            print("Converged:", converged)

            if not converged:
                print("Maximum iterations reached")

            print("All ranks terminated synchronously")
            print("LAB 07 PASSED")


def main():

    print("Username:", username, flush=True)
    print("Hostname:", hostname, flush=True)
    print("Seed:", S, flush=True)

    print("\n--- Faulty Implementation ---", flush=True)

    # Predict first divergent iteration

    for it in range(1, 500):

        residuals = [
            abs(np.sin(S + r * it))
            for r in range(4)
        ]

        exiting = [
            r for r in range(4)
            if residuals[r] < 0.05
        ]

        if exiting:

            if len(exiting) < 4:
                print("First divergence iteration:", it)
                print("Exiting ranks:", exiting)
            else:
                print("All ranks exit together at:", it)

            break

    else:
        print("No early exit within 499 iterations")

    sys.stdout.flush()

    process = subprocess.Popen(
        [
            "mpirun", "-np", "4",
            sys.executable,
            os.path.abspath(__file__),
            "broken"
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        start_new_session=True
    )

    try:
        output, _ = process.communicate(timeout=5)
        print(output)

        print("Broken execution exit code:",
              process.returncode)

    except subprocess.TimeoutExpired:

        os.killpg(process.pid, signal.SIGKILL)
        output, _ = process.communicate()

        print(output)
        print("Collective deadlock detected: TIMEOUT")

    print("\n--- Corrected Implementation ---", flush=True)

    subprocess.run(
        [
            "mpirun", "-np", "4",
            sys.executable,
            os.path.abspath(__file__),
            "fixed"
        ],
        check=True
    )


if __name__ == "__main__":

    if len(sys.argv) > 1:
        worker(sys.argv[1])
    else:
        main()
