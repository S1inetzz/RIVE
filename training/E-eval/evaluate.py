import sys, os, json, time, torch
from pathlib import Path
import numpy as np
from paths import RUN, ROOT, DATA, TMP, POLICY, WEIGHTS
from consensus import resolve, fuse
from image_edit import cv2, Image, build, keyframe, guided
from policy import Policy
from tracker import tracker
from inference_runtime import InferenceRuntime
from planner import proprio
from bridge import readn, SOCK
import socket, struct, threading, subprocess

lock = threading.Lock()
card = int(sys.argv[1])
N = 8


@torch.inference_mode()
def serve(run):
    R = RUN / run
    R.mkdir(exist_ok=True)
    path = SOCK + "." + run
    if Path(path).is_socket():
        os.unlink(path)
    sock = socket.socket(socket.AF_UNIX)
    sock.bind(path)
    sock.listen(1)
    sock.settimeout(5)
    print("READY", run, time.ctime())
    deadline = time.monotonic() + 900
    while True:
        try:
            conn, _ = sock.accept()
            conn.settimeout(600)
            break
        except socket.timeout:
            if proc.poll() is not None or time.monotonic() > deadline:
                raise RuntimeError(f"Simulation did not connect: {run}")
    mem = torch.stack([m.p.initial[None].expand(N, -1, -1) for m in models])
    startxyz = [None] * N
    identity = [None] * N
    route_batches = []
    meta = []
    clips = [[] for _ in range(N)]
    history = [False] * N
    stage = [-1] * N
    saved = [None] * N
    states = [[None] * N for _ in range(4)]
    anchors = [None] * N

    def join(items):
        if isinstance(items[0], tuple):
            return tuple(join(t) for t in zip(*items))
        return torch.cat(items)

    def cut(items, i):
        if isinstance(items, tuple):
            return tuple(cut(a, i) for a in items)
        return items[i : i + 1].clone()

    first = True
    with (
        conn,
        open(R / "steps.jsonl", "w", buffering=1) as log,
        open(R / "obs.jsonl", "w", buffering=1) as olog,
    ):
        while True:
            try:
                n = struct.unpack("!I", readn(conn, 4))[0]
            except EOFError:
                break
            ids = list(readn(conn, n))
            frames = np.frombuffer(
                readn(conn, n * 2 * 3 * 480 * 640 * 3), dtype=np.uint8
            ).reshape(n, 2, 3, 480, 640, 3)
            own = np.frombuffer(readn(conn, n * 14 * 4), dtype="f").reshape(n, 14)
            if first:
                first = False
                texts = json.loads((R / "instruction.json").read_text())
                refs = [DATA / "plans" / run[:2] / str(card)]
                plans = sum([json.load(open(f / "plans.json")) for f in refs], [])
                assert texts == sum(
                    [json.load(open(f / "instruction.json")) for f in refs], []
                )
                (R / "plans.json").write_text(json.dumps(plans))
            im = np.stack(
                [
                    [
                        cv2.resize(p, (448, 448), interpolation=cv2.INTER_AREA)
                        for p in row
                    ]
                    for row in frames[:, 1]
                ]
            )
            with lock, runtime.frame(n):
                q = torch.tensor(proprio(own), device="cuda")
                probs = (
                    torch.stack(
                        [
                            m.p.done(torch.cat([mem[j, ids, 0], q], -1))
                            .sigmoid()
                            .flatten()
                            for j, m in enumerate(models)
                        ]
                    )
                    .mean(0)
                    .tolist()
                )
                # Before accepting completion, inspect this observation under the previous instruction.
                # Reuse the preceding slot assignment; discard the probe memory so tick commits only once.
                probe = [
                    i
                    for i, b in enumerate(ids)
                    if history[b] and probs[i] > 0.60 and stage[b] + 1 < len(plans[b])
                ]
                if probe:
                    slots = [ids[j] for j in probe]
                    l, z = join([anchors[b] for b in slots])
                    curr = torch.as_tensor(im[probe], device="cuda")
                    rawobs = torch.stack(
                        [
                            runtime.tick(
                                net,
                                curr,
                                l,
                                z,
                                join([states[h][b] for b in slots]),
                                False,
                            )[0]
                            for h, net in enumerate(nets)
                        ],
                        1,
                    )
                    idx, mask = join([identity[b] for b in slots])
                    now = resolve(rawobs, idx, mask)[:, 0, :3]
                    start = join([startxyz[b] for b in slots])
                    cv = join([saved[b] for b in slots])
                    req = torch.stack(
                        [
                            m.needs(cv[h][1].float()).flatten().sigmoid()
                            for h, m in enumerate(models)
                        ]
                    ).mean(0)
                    outcome = torch.stack(
                        [
                            m.verify(start[:, 0], now, start[:, 1]).sigmoid()
                            for m in models
                        ]
                    ).mean(0)
                    weight = (1 - req + req * outcome).tolist()
                    with open(R / "verify.jsonl", "a") as vf:
                        print(
                            json.dumps(
                                [
                                    slots,
                                    [stage[b] for b in slots],
                                    [probs[i] for i in probe],
                                    req.tolist(),
                                    outcome.tolist(),
                                    weight,
                                ]
                            ),
                            file=vf,
                        )
                    for j, i in enumerate(probe):
                        probs[i] *= weight[j]
                for i, b in enumerate(ids):
                    if stage[b] < 0 or (
                        probs[i] > 0.60 and stage[b] + 1 < len(plans[b])
                    ):
                        stage[b] += 1
                        mem[:, b] = torch.stack([m.p.initial for m in models])
                        history[b] = False
                commands = [plans[b][stage[b]] for b in ids]
                acts = torch.empty(n, 8, 14, device="cuda")
                # Freeze membership before mutating history. Each slot advances exactly once per observation.
                groups = {k: [] for k in (True, False)}
                for j, b in enumerate(ids):
                    groups[not history[b]].append(j)
                assert len(set(ids)) == n and sorted(
                    groups[True] + groups[False]
                ) == list(range(n))

                orig = im.reshape(-1, 448, 448, 3)
                image224 = np.stack(
                    [
                        cv2.resize(pic, (224, 224), interpolation=cv2.INTER_AREA)
                        for pic in orig
                    ]
                )
                vl = [
                    Image.fromarray(
                        cv2.resize(pic, (392, 392), interpolation=cv2.INTER_AREA)
                    )
                    for pic in orig
                ]
                eps = (
                    torch.randn(1, 196, 64, generator=torch.Generator().manual_seed(17))
                    .cuda()
                    .bfloat16()
                )
                ws = [w for w in commands for _ in range(3)]
                parts = [
                    guided(
                        pipe, image224[t : t + 12], vl[t : t + 12], eps, ws[t : t + 12]
                    )
                    for t in range(0, n * 3, 12)
                ]
                raw, live = [torch.cat(v) for v in zip(*parts)]
                del parts
                raw = raw.reshape(n, 588, 3072)
                live = live[::3].float()
                coords = torch.empty(n, 2, 4, device="cuda")
                for fresh, ii in groups.items():
                    if not ii:
                        continue
                    slots = [ids[j] for j in ii]
                    if fresh:
                        _, visual, language = keyframe(
                            pipe,
                            None,
                            im[ii, 0],
                            [commands[j] for j in ii],
                            [torch.zeros(len(ii), 1, device="cuda")],
                            encoder=runtime.keyframe_encoder,
                        )
                        for a, b in enumerate(slots):
                            anchors[b] = (
                                language[a : a + 1].clone(),
                                raw[ii[a] : ii[a] + 1, :196].clone(),
                            )
                            history[b] = True
                    l, z = join([anchors[b] for b in slots])
                    obs = []
                    for h, net in enumerate(nets):
                        hs = [states[h][b] for b in slots]
                        assert all((x is None) == (hs[0] is None) for x in hs)
                        last = None if hs[0] is None else join(hs)
                        feat, new = runtime.tick(
                            net,
                            torch.as_tensor(im[ii], device="cuda"),
                            l,
                            z,
                            last,
                            fresh,
                        )
                        for a, b in enumerate(slots):
                            states[h][b] = cut(new, a)
                        obs.append(feat)
                    objects, _, idx, mask = fuse(obs, True)
                    updated = [a for a, b in enumerate(slots) if run.startswith("jc")]
                    if updated:
                        bank = torch.stack(obs, 1)
                        if fresh:
                            choices, _, _ = selector(
                                bank[updated], visual[updated], language[updated]
                            )
                            diff = (
                                bank[updated, :, :, :3] - choices[:, None, None]
                            ).norm(dim=-1)
                            pick = (diff + 0.005 * (1 - bank[updated, :, :, 3])).argmin(
                                -1
                            )
                            keep = diff.gather(-1, pick[..., None]).squeeze(-1) < 0.031
                            keep.scatter_(
                                1, diff.amin(2).argmin(-1, keepdim=True), True
                            )
                            idx[updated, 0] = pick
                            mask[updated, 0] = keep
                        else:
                            prev, valid = join([identity[slots[a]] for a in updated])
                            idx[updated, 0] = prev[:, 0]
                            mask[updated, 0] = valid[:, 0]
                        objects[updated] = resolve(
                            bank[updated], idx[updated], mask[updated]
                        )
                        if fresh:
                            objects[updated, 0, :3] = choices
                        for a in updated:
                            b = slots[a]
                            j = ii[a]
                            if fresh:
                                clips[b].clear()
                            clips[b].append((im[j].copy(), own[j].copy()))
                            clips[b] = clips[b][-3:]
                        ready = [a for a in updated if len(clips[slots[a]]) == 3]
                        if ready:
                            q3 = np.array(
                                [[v[1] for v in clips[slots[a]]] for a in ready]
                            )
                            arm = (
                                np.linalg.norm(
                                    q3.reshape(-1, 3, 2, 7)[..., :6], axis=-1
                                )
                                .mean(1)
                                .argmax(1)
                            )
                            tcp = fk(q3[:, -1])[0][np.arange(len(ready)), arm]
                            center = objects[ready, 0, :3].cpu().numpy()
                            eligible = (
                                np.linalg.norm(tcp - center, axis=-1) < 0.060
                            ) & (q3[np.arange(len(arm)), -1, arm * 7 + 6] > 0.45)
                            if eligible.any():
                                js = [a for a, y in zip(ready, eligible) if y]
                                inp = np.array(
                                    [[v[0] for v in clips[slots[a]]] for a in js]
                                )
                                tmp = objects[js, 0, :4].cpu().numpy()[:, None, None, :]
                                corrected, _ = wrist.preclose(tmp, inp, q3[eligible])
                                delta = np.linalg.norm(
                                    corrected[:, 0, 0, :3] - tmp[:, 0, 0, :3], axis=-1
                                )
                                objects[js, 0, :3] = torch.as_tensor(
                                    corrected[:, 0, 0, :3], device="cuda"
                                )
                                with open(R / "corrections.jsonl", "a") as wf:
                                    print(
                                        json.dumps(
                                            [[slots[a] for a in js], delta.tolist()]
                                        ),
                                        file=wf,
                                    )
                    coords[ii] = objects[:, :, :4]
                    for a, b in enumerate(slots):
                        identity[b] = cut((idx, mask), a)
                        if fresh:
                            startxyz[b] = objects[a : a + 1, :, :3].clone()
                    x = torch.cat([objects.flatten(1), live[ii]], 1)
                    outs = []
                    with torch.autocast("cuda", torch.bfloat16):
                        if fresh:
                            vals = tuple(m.goal(objects, l) for m in models)
                            for a, b in enumerate(slots):
                                saved[b] = cut(vals, a)
                        cv = join([saved[b] for b in slots])
                        for h, m in enumerate(models):
                            out, state, *_ = runtime.policy(
                                m,
                                x[None],
                                q[ii][None],
                                raw[ii][None],
                                cv[h],
                                mem[h, slots],
                            )
                            mem[h, slots] = state[0]
                            outs.append(out[0])
                    route_batches.append(
                        torch.stack(
                            [
                                torch.stack([b.last for b in m.p.blocks], 1)
                                for m in models
                            ],
                            1,
                        )
                    )
                    meta.extend([(b, stage[b], int(fresh)) for b in slots])
                    acts[ii] = torch.stack(outs).mean(0)
                print(json.dumps([ids, coords.tolist()]), file=olog)
                act = (acts * std + mu).clamp(lo, hi).cpu().numpy()
                assert np.isfinite(act).all()
            conn.sendall(act.astype("f").tobytes())
            print(json.dumps([ids, probs, commands, [stage[b] for b in ids]]), file=log)
            print(run, stage, time.ctime())
    sock.close()
    Path(path).unlink(missing_ok=True)
    scores = torch.cat(route_batches).float().cpu().numpy()
    assert scores.shape == (len(meta), 4, 3, 16, 4) and np.isfinite(scores).all()
    np.savez_compressed(R / "routing.npz", meta=np.asarray(meta), prob=scores)
    print("ROUTING", run, scores.shape, scores.mean((0, 1, 2, 3)))


torch.manual_seed(42)
torch.set_num_threads(3)
cv2.setNumThreads(1)
pipe = build()
for mod in (pipe.text_encoder, pipe.transformer, pipe.vae):
    mod.eval().requires_grad_(False)
nets = [tracker(j) for j in range(4)]
models = []
for j in range(4):
    m = Policy()
    for block in m.p.blocks:
        block.record = True
    m.load_executor(
        torch.load(POLICY / f"policy{j}.pt", map_location="cpu", weights_only=True)
    )
    models.append(m.eval().requires_grad_(False).cuda())
mu, std, lo, hi, *_ = torch.load(
    WEIGHTS / "stats.pt", map_location="cuda", weights_only=True
)

from wrist import WristRefiner
from grounding import Select
from kinematics import fk

selector = Select()
wrist = WristRefiner()
for net in wrist.models:
    net.requires_grad_(False)
runtime = InferenceRuntime(pipe, enabled=os.environ.get("RIVE_FAST", "1") != "0")
for tag, script, task, N in [
    ("jc", "sim", "classify_objects_by_language", 8),
    ("jl", "vxeval", "stack_blocks_by_language", 5),
    ("jn", "vxplaineval", "stack_blocks", 5),
]:
    run = f"{tag}U0FP{card}"
    target = RUN / run / "scores.json"
    if target.exists():
        continue
    with open(RUN / (run + ".log"), "wb") as fp:
        mode = "rv" + tag + SOCK[-10:]
        proc = subprocess.Popen(
            [
                "bash",
                str(ROOT / "F-sim/launch.sh"),
                script,
                mode,
                str(N),
                run,
                str(N),
                "0",
                str(card),
            ],
            cwd=ROOT,
            stdout=fp,
            stderr=subprocess.STDOUT,
        )
        try:
            serve(run)
            assert proc.wait(timeout=400) == 0
        finally:
            if proc.poll() is None:
                proc.terminate()
        path = (
            TMP
            / f"work/eval_result/RoboDojo/{task}/demo_policy/arx_x5/0_{mode}/{run}/_result.json"
        )
        r = json.loads(path.read_text())
        assert len(r["details"]) == N and not any(
            z.get("error") for z in r["details"].values()
        )
        target.write_bytes(path.read_bytes())
        print("CLOSED", run, r["score"], r["success_rate"], time.ctime())
print("COMPLETE", time.ctime())
