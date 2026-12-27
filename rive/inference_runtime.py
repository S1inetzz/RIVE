"""Inference-only acceleration for the fixed RIVE camera geometry.

One runtime per evaluation process. Call frame under the service lock.
Graph inputs/outputs are copied because the caller owns recurrent state.
"""

from contextlib import contextmanager
from types import SimpleNamespace
import numpy as np
from PIL import Image
import torch
from torch.utils._pytree import tree_map, tree_leaves
from transformers.feature_extraction_utils import BatchFeature
from . import tracker as tr


class Graph:
    """Capture once on a side stream. Nonmatching shapes use eager execution."""

    def __init__(self, fn):
        self.fn = fn
        self.g = None

    def __call__(self, *args):
        if self.g is None:
            parent = torch.cuda.current_stream()
            side = torch.cuda.Stream()
            side.wait_stream(parent)
            with torch.cuda.stream(side):
                self.args = tree_map(lambda x: x.clone(), args)
                for _ in range(3):
                    self.fn(*self.args)
                self.g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(self.g, stream=side):
                    self.out = self.fn(*self.args)
            parent.wait_stream(side)
        for x, y in zip(tree_leaves(self.args), tree_leaves(args), strict=True):
            if x.shape != y.shape or x.dtype != y.dtype:
                return self.fn(*args)
            x.copy_(y)
        self.g.replay()
        return tree_map(lambda x: x.clone(), self.out)


def vision_block(block, x, pe, mask):
    # Qwen2.5-VL SDPA has a dense mask. Avoid the host read of max_seqlen
    # used by the variable-length FlashAttention backend.
    from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import (
        apply_rotary_pos_emb_vision,
    )
    from transformers.integrations.sdpa_attention import sdpa_attention_forward

    a = block.attn
    q, k, v = (
        a.qkv(block.norm1(x))
        .reshape(len(x), 3, a.num_heads, -1)
        .permute(1, 0, 2, 3)
        .unbind(0)
    )
    q, k = apply_rotary_pos_emb_vision(q, k, *pe)
    out, _ = sdpa_attention_forward(
        a,
        *(t.transpose(0, 1).unsqueeze(0) for t in (q, k, v)),
        attention_mask=mask,
        dropout=0.0,
        scaling=a.scaling,
        is_causal=False,
    )
    x = x + a.proj(out.reshape(len(x), -1).contiguous())
    return x + block.mlp(block.norm2(x))


def make_visual(v, original):
    """Cache geometry, never visual features, for one or three 392px views."""
    grids = {}

    def visual(pixels, grid_thw, **kwargs):
        n = len(pixels)
        if (
            kwargs
            or n not in (784, 2352)
            or grid_thw.tolist() != [[1, 28, 28]] * (n // 784)
        ):
            return original(pixels, grid_thw, **kwargs)
        if n not in grids:
            rot = v.rot_pos_emb(grid_thw)
            wi, win = v.get_window_index(grid_thw)
            wi = wi.to(pixels.device)
            win = torch.unique_consecutive(
                torch.tensor(win, device="cuda", dtype=torch.int32)
            )
            full = torch.arange(0, n + 1, 784, device="cuda", dtype=torch.int32)
            r = rot.reshape(n // 4, 4, -1)[wi].reshape(n, -1)
            emb = torch.cat([r, r], -1)
            pe = emb.cos(), emb.sin()
            inv = wi.argsort()
            h = v.patch_embed(pixels)
            masks = [v._prepare_attention_mask(h, c) for c in (win, full)]

            def run(p):
                x = v.patch_embed(p).reshape(n // 4, 4, -1)[wi].reshape(n, -1)
                for j, blk in enumerate(v.blocks):
                    x = vision_block(
                        blk, x, pe, masks[int(j in v.fullatt_block_indexes)]
                    )
                return v.merger(x)[inv]

            grids[n] = Graph(run)
        return grids[n](pixels)

    return visual


def make_processor(proc):
    """Build the 8-bit RGB normalization table from the installed processor."""
    ip = proc.image_processor
    ramp = np.broadcast_to(
        (np.arange(392 * 392) % 256).astype("uint8").reshape(392, 392, 1), (392, 392, 3)
    ).copy()
    sample = ip(images=[Image.fromarray(ramp)], return_tensors="pt")["pixel_values"]
    lut = (
        sample.reshape(14, 14, 2, 2, 3, 2, 14, 14)[:, :, :, :, :, 0]
        .permute(0, 2, 5, 1, 3, 6, 4)
        .reshape(-1, 3)[:256]
        .contiguous()
        .cuda()
    )
    channels = torch.arange(3, device="cuda")
    checked = set()
    disabled = False

    def process(text, images, padding, return_tensors):
        nonlocal disabled
        n = len(images)
        if (
            disabled
            or any(a.size != (392, 392) or a.mode != "RGB" for a in images)
            or any(s.count("<|image_pad|>") != 1 for s in text)
        ):
            return proc(
                text=text, images=images, padding=padding, return_tensors=return_tensors
            )
        x = torch.as_tensor(np.stack([np.asarray(a) for a in images]), device="cuda")
        assert x.shape == (n, 392, 392, 3)
        p = (
            lut[x.long(), channels]
            .reshape(n, 14, 2, 14, 14, 2, 14, 3)
            .permute(0, 1, 4, 2, 5, 7, 3, 6)
        )
        p = (
            p.unsqueeze(6)
            .expand(-1, -1, -1, -1, -1, -1, 2, -1, -1)
            .reshape(n * 784, -1)
        )
        tok = proc.tokenizer(
            [s.replace("<|image_pad|>", "<|image_pad|>" * 196) for s in text],
            padding=True,
            return_tensors="pt",
        )
        out = BatchFeature(
            dict(tok, pixel_values=p, image_grid_thw=torch.tensor([[1, 28, 28]] * n))
        )
        if n not in checked:
            ref = proc(text=text, images=images, padding=True, return_tensors="pt")
            if set(out) != set(ref) or any(
                not torch.equal(ref[k].cuda(), out[k].cuda()) for k in ref
            ):
                disabled = True
                return ref
            checked.add(n)
        return out

    return process


def make_keyframe_encoder(model):
    """Stop before decoder block 25 (zero-based); guided still runs in full."""
    lm = model.language_model

    def limited(**kw):
        class Done(Exception):
            pass

        hs = [None] * 26

        def save(i):
            def hook(m, args):
                hs[i] = args[0]
                if i == 25:
                    raise Done

            return hook

        handles = [
            lm.layers[i].register_forward_pre_hook(save(i)) for i in (10, 19, 25)
        ]
        try:
            return model(**kw)
        except Done:
            pass
        finally:
            for h in handles:
                h.remove()
        assert hs[25] is not None
        return SimpleNamespace(hidden_states=hs)

    return limited


class InferenceRuntime:
    def __init__(self, pipe, enabled=True):
        self.pipe = pipe
        self.single = False
        self.keyframe_encoder = None
        self.graphs = {}
        self.detected = {}
        self.enabled = enabled
        if not enabled:
            return
        model = pipe.text_encoder.model
        v = model.visual
        if getattr(v.config, "_attn_implementation", None) != "sdpa" or not hasattr(
            v, "_prepare_attention_mask"
        ):
            self.enabled = False
            return
        self.keyframe_encoder = make_keyframe_encoder(model)
        self.processor = make_processor(pipe.processor)
        self.visual = make_visual(v, v.forward)

    @contextmanager
    def frame(self, n):
        if not self.enabled:
            yield
            return
        self.single = n == 1
        v = self.pipe.text_encoder.model.visual
        original = v.forward
        processor = self.pipe.processor

        def batched(*args, **kwargs):
            # Each forward reuses the same two cu_seqlens tensors across blocks.
            # Release both dense masks before the next batch.
            prepare = v._prepare_attention_mask
            masks = {}

            def cached(h, cu):
                if cu not in masks:
                    masks[cu] = prepare(h, cu)
                return masks[cu]

            v._prepare_attention_mask = cached
            try:
                return original(*args, **kwargs)
            finally:
                v._prepare_attention_mask = prepare

        try:
            if self.single:
                self.pipe.processor = self.processor
                v.forward = self.visual
            else:
                v.forward = batched
            yield
        finally:
            v.forward = original
            if self.single:
                self.pipe.processor = processor
            self.single = False
            self.detected.clear()

    def tick(self, model, im, l, z, mem, fresh):
        if not self.single:
            return tr.tick(model, im, l, z, mem, fresh)
        net = model[0]

        def encode(net, x):
            if net not in self.graphs:
                self.graphs[net] = Graph(lambda img: tr.enc(net, img))
            return self.graphs[net](x)

        # Probe and commit see exactly one identical image. A fresh stage
        # requires shifted detections, even if the probe skipped its retry.
        obs = self.detected.get(net)
        if obs is None or (fresh and not obs[-1].item()):
            obs = tr.detect(*model, im, fresh, encode=encode)
            self.detected[net] = obs
        key = (net, fresh, mem is None)
        if key not in self.graphs:
            if mem is None:
                self.graphs[key] = Graph(
                    lambda o, l, z: tr.update(net, o, l, z, None, fresh)
                )
            else:
                self.graphs[key] = Graph(lambda *xs: tr.update(net, *xs, fresh))
        if mem is None:
            return self.graphs[key](obs, l, z)
        # Capture the switch branch during initial warm-up, without committing state.
        switch = (net, True, False)
        if not fresh and switch not in self.graphs:
            self.graphs[switch] = Graph(lambda *xs: tr.update(net, *xs, True))
            self.graphs[switch](obs, l, z, mem)
        return self.graphs[key](obs, l, z, mem)

    def policy(self, m, *args):
        if not self.single:
            return m(*args)
        if m not in self.graphs:

            def run(*xs):
                result = m(*xs)
                return result, tuple(block.last for block in m.p.blocks)

            self.graphs[m] = Graph(run)
        result, routes = self.graphs[m](*args)
        # An intervening eager batch may have replaced the route tensors.
        for block, route in zip(m.p.blocks, routes):
            block.last = route
        return result
