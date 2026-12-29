import socket, struct, os, tempfile
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import bridge


def test():
    with tempfile.TemporaryDirectory() as d, ThreadPoolExecutor(1) as pool:
        bridge.D = Path(d)
        for tag in ["jcU0F0", "jlU0FP1", "jnU0F2"]:
            os.environ["ROBODOJO_RUN_ID"] = tag
            client = bridge.Bridge()
            client.conn, sock = socket.socketpair()
            sock.settimeout(5)
            client.conn.settimeout(5)
            with sock, client.conn:
                im = np.zeros((3, 480, 640, 3), dtype=np.uint8)
                client.obs = client.prev = {0: im, 1: im}
                client.proprio = np.arange(28, dtype="f").reshape(2, 14)
                job = pool.submit(client.call, "get_action_batch", [1, 0])
                assert struct.unpack("!I", bridge.readn(sock, 4))[0] == 2
                assert list(bridge.readn(sock, 2)) == [1, 0]
                bridge.readn(sock, 4 * im.nbytes)
                q = np.frombuffer(bridge.readn(sock, 2 * 14 * 4), dtype="f").reshape(
                    2, 14
                )
                np.testing.assert_array_equal(q, client.proprio[::-1])
                sock.sendall(np.zeros((2, 8, 14), dtype="f").tobytes())
                actions = job.result(5)
                assert len(actions) == 2 and len(actions[0]) == 8
                print("PASS", tag)


if __name__ == "__main__":
    test()
