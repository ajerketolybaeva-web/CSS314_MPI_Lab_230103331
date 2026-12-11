
import sys
import os
import hashlib
import getpass
import socket
import subprocess
import signal

username = getpass.getuser()
hostname = socket.gethostname()

S = int(
    hashlib.sha256(
        f"{username}@{hostname}".encode()
    ).hexdigest()[:8], 16
)


def worker(mode, n):
    from mpi4py import MPI
    import numpy as np

    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    peer = 1 - rank

    send_buf = np.full(n, S + rank, dtype=np.int64)
    recv_buf = np.empty(n, dtype=np.int64)

    print(f"Rank={rank}, PID={os.getpid()}", flush=True)

    comm.Barrier()

    if mode == "broken":
        comm.Send(send_buf, dest=peer, tag=10)
        comm.Recv(recv_buf, source=peer, tag=10)

    else:
        comm.Sendrecv(
            sendbuf=send_buf,
            dest=peer,
            sendtag=10,
            recvbuf=recv_buf,
            source=peer,
            recvtag=10
        )

    expected = np.full(n, S + peer, dtype=np.int64)

    actual_hash = hashlib.sha256(
        recv_buf.tobytes()
    ).hexdigest()

    expected_hash = hashlib.sha256(
        expected.tobytes()
    ).hexdigest()

    assert actual_hash == expected_hash

    print(f"Rank {rank}: checksum verified", flush=True)


def probe(n):
    process = subprocess.Popen(
        [
            "mpirun", "-np", "2",
            sys.executable, os.path.abspath(__file__),
            "broken", str(n)
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        start_new_session=True
    )

    try:
        output, _ = process.communicate(timeout=2)

        if process.returncode != 0:
            raise RuntimeError(output)

        print(output.strip())
        print(f"{n * 8} bytes: PASS")
        return True

    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        output, _ = process.communicate()

        print(output.strip())
        print(f"{n * 8} bytes: DEADLOCK/TIMEOUT")
        return False


def main():
    print("Username:", username)
    print("Hostname:", hostname)
    print("Seed:", S)

    print("\n--- Eager limit binary search ---")

    low, high = 4, 20
    boundary = None

    while low <= high:
        mid = (low + high) // 2
        n = 2 ** mid

        if probe(n):
            low = mid + 1
        else:
            boundary = n
            high = mid - 1

    print("\n--- Results ---")

    if boundary is not None:
        print("First tested deadlock:", boundary * 8, "bytes")

        if boundary > 16:
            print("Threshold refinement:")

            left = boundary // 2
            right = boundary

            while left + 1 < right:
                mid = (left + right) // 2

                if probe(mid):
                    left = mid
                else:
                    right = mid

            print("Largest successful:", left * 8, "bytes")
            print("Smallest timeout:", right * 8, "bytes")

        n = boundary
    else:
        print("No deadlock detected in tested range")
        n = 2 ** 20

    print("\n--- Sendrecv verification ---")

    subprocess.run(
        [
            "mpirun", "-np", "2",
            sys.executable, os.path.abspath(__file__),
            "fixed", str(n)
        ],
        check=True
    )

    print("LAB 02 PASSED")


if __name__ == "__main__":
    if len(sys.argv) == 3:
        worker(sys.argv[1], int(sys.argv[2]))
    else:
        main()
