import os, time, socket, struct
from pathlib import Path
import numpy as np
from paths import RUN as D
import hashlib

SOCK = "/tmp/rive-" + hashlib.sha256(str(D.resolve()).encode()).hexdigest()[:20]


def readn(conn, n):
    b = bytearray(n)
    v = memoryview(b)
    while len(v):
        k = conn.recv_into(v)
        if not k:
            raise EOFError
        v = v[k:]
    return b


def act(x):
    return {
        k: v.astype("f")
        for k, v in zip(
            (
                "left_arm_joint_state",
                "left_ee_joint_state",
                "right_arm_joint_state",
                "right_ee_joint_state",
            ),
            (x[:6], x[6:7], x[7:13], x[13:14]),
        )
    }


class Bridge:
    def __init__(self, **kw):
        self.smoke = os.environ.get("MODE") == "smoke"
        self.conn = None
        self.reset()

    def reset(self):
        if self.conn:
            self.conn.close()
            self.conn = None
        self.obs = {}
        self.prev = {}
        self.step = 0
        self.start = time.monotonic()

    def close(self):
        if self.conn:
            self.conn.close()

    def call(self, func_name, obs=None, **kw):
        if func_name == "reset":
            return self.reset()
        if func_name.startswith("update_obs"):
            for item in obs if isinstance(obs, list) else [obs]:
                i = item["env_idx"]
                v = item["vision"]
                if not self.obs:
                    print(
                        "CAMERAS",
                        [(k, np.shape(y["color"])) for k, y in v.items()],
                        flush=True,
                    )
                rgb = np.stack(
                    [
                        v[key]["color"]
                        for key in ("cam_head", "cam_left_wrist", "cam_right_wrist")
                    ]
                )
                assert rgb.dtype == np.uint8 and rgb.shape == (3, 480, 640, 3)
                self.prev[i] = self.obs.get(i, rgb)
                self.obs[i] = rgb
            return
        assert func_name in ("get_action", "get_action_batch")
        ids = list(obs) if obs is not None else [0]
        if self.smoke:
            if not self.step:
                np.save(D / "smoke_rgb.npy", self.obs[ids[0]])
            actions = np.zeros((len(ids), 8, 14), "f")
        else:
            if self.conn is None:
                deadline = time.monotonic() + 900
                while not Path(SOCK + "." + os.environ["ROBODOJO_RUN_ID"]).exists():
                    if time.monotonic() > deadline:
                        raise TimeoutError("policy unavailable")
                    time.sleep(1)
                self.conn = socket.socket(socket.AF_UNIX)
                self.conn.settimeout(1800)
                self.conn.connect(SOCK + "." + os.environ["ROBODOJO_RUN_ID"])
            frames = np.stack([[self.prev[i], self.obs[i]] for i in ids])
            self.conn.sendall(
                struct.pack("!I", len(ids)) + bytes(ids) + frames.tobytes()
            )
            self.conn.sendall(self.proprio[ids].astype("f").tobytes())
            actions = np.frombuffer(
                readn(self.conn, len(ids) * 8 * 14 * 4), dtype="f"
            ).reshape(len(ids), 8, 14)
            assert np.isfinite(actions).all()
            with open(D / (os.environ["ROBODOJO_RUN_ID"] + ".actions"), "ab") as log:
                np.save(log, np.array(ids))
                np.save(log, actions)
        if self.step % 80 == 0:
            print(
                "CHUNK",
                self.step,
                len(ids),
                round(time.monotonic() - self.start, 2),
                flush=True,
            )
        self.step += 8
        a = [[act(x) for x in rows] for rows in actions]
        return a if obs is not None else a[0]
