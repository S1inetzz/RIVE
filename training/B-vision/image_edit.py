import time, torch, json
from PIL import Image as Image
from diffusers import (
    QwenImageEditPlusPipeline,
    QwenImageTransformer2DModel,
    AutoencoderKLQwenImage,
    FlowMatchEulerDiscreteScheduler,
)
from transformers import (
    Qwen2_5_VLForConditionalGeneration,
    Qwen2VLProcessor,
    Qwen2Tokenizer,
)
from accelerate import init_empty_weights
from safetensors import safe_open
import cv2 as cv2
import torch.nn.functional as F
from paths import MODELS, SHARDS as base

new = MODELS / "Qwen-Image-Edit-2511"
old = MODELS / "Qwen-Image-Edit"


def build(fresh=True):
    cfg = json.loads((new / "transformer/config.json").read_text())
    cfg["num_layers"] = 15
    with init_empty_weights():
        net = QwenImageTransformer2DModel.from_config(cfg)
    assert net.zero_cond_t
    from torch import nn

    net.norm_out = nn.Identity()
    net.proj_out = nn.Identity()
    needed = set(net.state_dict())
    print("needed", len(needed), time.ctime())
    if fresh:
        assert (base / "shard1").exists()
        state = {}
        for k in [1, 2]:
            with safe_open(
                str(base / ("shard1" if k == 1 else "slice2")),
                framework="pt",
                device="cpu",
            ) as f:
                for name in needed.intersection(f.keys()):
                    state[name] = f.get_tensor(name)
        assert set(state) == needed, needed - set(state)
        net.load_state_dict(state, assign=True)
        net.to("cuda")
        del state
    else:
        net.to_empty(device="cuda")
    print("net ok", time.ctime())
    kw = dict(local_files_only=True, torch_dtype=torch.bfloat16)
    enc = Qwen2_5_VLForConditionalGeneration.from_pretrained(old / "text_encoder", **kw)
    pipe = QwenImageEditPlusPipeline(
        scheduler=FlowMatchEulerDiscreteScheduler.from_pretrained(
            new / "scheduler", local_files_only=True
        ),
        vae=AutoencoderKLQwenImage.from_pretrained(old / "vae", **kw),
        text_encoder=enc,
        tokenizer=Qwen2Tokenizer.from_pretrained(
            new / "tokenizer", local_files_only=True
        ),
        processor=Qwen2VLProcessor.from_pretrained(
            new / "processor", local_files_only=True
        ),
        transformer=net,
    )
    pipe.prompt_template_encode = pipe.prompt_template_encode.replace(
        "{}", "Picture 1: <|vision_start|><|image_pad|><|vision_end|>{}"
    )
    pipe.to("cuda", torch.bfloat16)
    net.eval()
    print("pipe ok", time.ctime())
    return pipe


def keyframe(pipe, models, im, words, maps, *, encoder=None):
    ims = [Image.fromarray(p).resize((392, 392), Image.Resampling.BICUBIC) for p in im]
    texts = ["<|vision_start|><|image_pad|><|vision_end|>" + t for t in words]
    inp = pipe.processor(text=texts, images=ims, padding=True, return_tensors="pt").to(
        "cuda"
    )
    vi = inp.input_ids == 151655
    assert (vi.sum(1) == 196).all()
    mask = inp.attention_mask.bool() & (
        torch.arange(vi.size(1), device="cuda")[None, :]
        > (vi * torch.arange(vi.size(1), device="cuda")).amax(1)[:, None]
    )
    if encoder is None:
        encoder = pipe.text_encoder.model
    res = encoder(
        **inp, use_cache=False, return_dict=True, output_hidden_states=True
    )
    sp = []
    lang = []
    for a in range(len(words)):
        x = F.normalize(
            torch.stack(
                [res.hidden_states[l][a, mask[a]].float() for l in (10, 19, 25)]
            ),
            dim=-1,
        )
        lang.append(
            F.adaptive_avg_pool1d(x.transpose(1, 2), 4).transpose(1, 2).flatten(0, 1)
        )
        sp.append(
            torch.cat(
                [
                    F.normalize(res.hidden_states[l][a, vi[a]].float(), dim=-1)
                    for l in (10, 19)
                ],
                -1,
            )
        )
    return torch.cat(maps, 1).half(), torch.stack(sp).half(), torch.stack(lang).half()


def guided(pipe, arr, imgs, eps, text):
    n = len(imgs)
    inp = pipe.processor(
        text=[pipe.prompt_template_encode.format(t) for t in text],
        images=imgs,
        padding=True,
        return_tensors="pt",
    ).to("cuda")
    vi = inp.input_ids == 151655
    assert (vi.sum(1) == 196).all()
    res = pipe.text_encoder.model(
        **inp, use_cache=False, return_dict=True, output_hidden_states=True
    )
    vl = F.normalize(
        res.hidden_states[19][vi].reshape(n, 196, 3584).float(), dim=-1
    ).half()
    mask = inp.attention_mask.bool()
    tok = mask & (
        torch.arange(vi.size(1), device="cuda")[None, :]
        > (vi * torch.arange(vi.size(1), device="cuda")).amax(1)[:, None]
    )
    summary = torch.cat(
        [
            (F.normalize(res.hidden_states[l].float(), dim=-1) * tok[:, :, None]).sum(1)
            / tok.sum(1, keepdim=True)
            for l in (10, 19, 25)
        ],
        1,
    ).half()
    seq = [
        r[m][pipe.prompt_template_encode_start_idx :]
        for r, m in zip(res.last_hidden_state, mask)
    ]
    h = torch.nn.utils.rnn.pad_sequence(seq, batch_first=True)
    att = (
        torch.arange(h.size(1), device="cuda")[None, :]
        < torch.tensor([len(v) for v in seq], device="cuda")[:, None]
    ).long()
    del res
    x = torch.from_numpy(arr).cuda().permute(0, 3, 1, 2).float() / 127.5 - 1
    a = pipe._pack_latents(
        pipe._encode_vae_image(x.bfloat16().unsqueeze(2), None), n, 16, 28, 28
    )
    assert a.shape == (n, 196, 64)
    lat = torch.cat([0.9 * a + 0.1 * eps, a], 1)
    buf = []

    class Enough(Exception):
        pass

    def capture(m, args, o):
        buf.append(o[1][:, :196])
        raise Enough

    net = pipe.transformer
    hook = net.transformer_blocks[14].register_forward_hook(capture)
    try:
        net(
            hidden_states=lat,
            timestep=torch.full((n,), 0.1, device="cuda"),
            encoder_hidden_states=h,
            encoder_hidden_states_mask=att,
            img_shapes=[[(1, 14, 14), (1, 14, 14)]] * n,
            txt_seq_lens=[h.shape[1]] * n,
            return_dict=False,
        )
    except Enough:
        pass
    finally:
        hook.remove()
    assert buf[0].shape == (n, 196, 3072)
    z = F.layer_norm(buf[0].float(), (3072,)).half()
    return z, summary

