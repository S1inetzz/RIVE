import os
from paths import ROOT, DATA, RUN
from bridge import Bridge
import numpy as np
import json
import src.eval_client.main as main
import env.seed_manager.seed_manager as sm
import src.eval_client.eval_env as ee

run = os.environ["ROBODOJO_RUN_ID"]
shift = 0
cap = 1100
sm.ASSETS_PATH = str(DATA / "layouts" / "jc" / run[-1])
N = int(os.environ["EVAL_NUM"])
H = 8
original_config = main.process_config


def all_layouts(*a, **kw):
    cfg, count = original_config(*a, **kw)
    print("count", count, N)
    return cfg, N


main.process_config = all_layouts
root = RUN / run
root.mkdir(exist_ok=True)
make = main.create_eval_env


def arr(x):
    if hasattr(x, "cpu"):
        x = x.cpu()
    return np.asarray(x).reshape(-1).tolist()


def create(*args, **kw):
    e = make(*args, **kw)
    import runpy

    runpy.run_path(str(ROOT / "F-sim/render.py"))["faster"](e)
    e._stream_vision = lambda *a, **kw: None
    e.save_video = lambda *a, **kw: []
    import torch

    def episode(*args, **kw):
        rm = e.robot_manager
        arms = [
            (rm.robot_key[j], r, 0 if r.arm_name.startswith("left") else 7)
            for j, r in enumerate(rm.robot_list)
            if r.type == "target"
        ]
        dev = arms[0][0].data.joint_pos.device

        def state():
            a = torch.zeros((N, 14), device=dev)
            for key, r, h in arms:
                a[:, h : h + 6] = key.data.joint_pos[:, r.arm_joint_indices]
                low, high = r.gripper_scale
                z = (key.data.joint_pos[:, r.gripper_joint_indices[0]] - low) / (
                    high - low
                )
                a[:, h + 6] = z if r.gripper_move["sign"] == 1 else 1 - z
            return a.cpu().numpy()

        assert list(e.env_seeds) == list(range(N))
        cams = []
        ids = e.get_running_env_idx_list()
        assert sorted(ids) == list(range(N))

        def order(txt):
            if not shift:
                return txt
            prefix, tail = txt.split("order of ")
            names, suffix = tail.split(", then ")
            y = names.replace(", and ", ", ").split(", ")
            a, b, c = y[shift:] + y[:shift]
            return f"{prefix}order of {a}, {b}, and {c}, then {suffix}"

        (root / "instruction.json").write_text(
            json.dumps([order(e.gen_instruction(i)[0]) for i in range(N)])
        )
        # Evaluation only. Never send IDs or poses to Bridge.
        fp = e.reward_manager.func_parser
        labels = [
            sum([list(fp.get_label_by_prefix("cat" + str(j))[i]) for j in range(3)], [])
            for i in range(N)
        ]
        fd = open(root / "audit.jsonl", "w", buffering=1)

        def audit(t, live):
            for i in live:
                row = []
                for k in labels[i]:
                    pos = arr(fp.layout_manager.get_instance_pose(i, k)[0])
                    at = -1
                    for v in range(3):
                        args = dict(
                            env_idx=i,
                            label_A=k,
                            label_B="basket" + str(v),
                            z_threshold=0.01,
                        )
                        if (
                            fp.is_A_in_B(args) > 0.99
                            and fp.is_A_z_lower_than_B_bbox_zmax(args) > 0.99
                        ):
                            at = v
                            break
                    row.append([k, at, pos])
                print(json.dumps([t, i, row]), file=fd)

        audit(0, ids)
        for t in range(0, cap, H):
            if not ids:
                break
            obs = e.get_obs_batch(ids)
            frame = np.zeros((N, 240, 320, 3), dtype=np.uint8)
            for item in obs:
                frame[item["env_idx"]] = item["vision"]["cam_head"]["color"][::2, ::2]
            if t % 40 == 0:
                cams.append(frame)
            e.model_client.call("update_obs_batch", obs)
            e.model_client.proprio = state()
            seq = e.model_client.call("get_action_batch", ids)
            for step in range(min(H, cap - t)):
                live = e.get_running_env_idx_list()
                if not live:
                    break
                e.take_action_batch(
                    [seq[ids.index(i)][step] for i in live], env_idx_list=live
                )
            audit(min(cap, t + H), ids)
            ids = e.get_running_env_idx_list()

        np.save(root / "head.npy", cams)

    e.eval_one_episode_batch = episode
    return e


main.create_eval_env = create
ee.WsModelClient = Bridge
main._eval_batch_from_deploy = lambda name: True
main.main()
