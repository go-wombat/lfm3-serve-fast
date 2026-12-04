"""Train low-rank adapters on the frozen LFM3 QAD GGUF."""

import argparse, json, random, re, math, time
import gguf, torch
import torch.nn.functional as F
from tokenizers import Tokenizer
from safetensors.torch import save_file

parser = argparse.ArgumentParser()
modes = parser.add_mutually_exclusive_group()
modes.add_argument(
    "--distill",
    action="store_true",
    help="Train rank 64 with Orca-Math and the frozen single-pass teacher",
)
modes.add_argument(
    "--hidden",
    action="store_true",
    help="Distill hidden states and learn a scalar loop input mix",
)
modes.add_argument(
    "--single",
    action="store_true",
    help="Train the same eight projections in one pass with hidden-state distillation",
)
modes.add_argument(
    "--openmath",
    metavar="JSONL",
    help="Train a single-pass adapter on verified Llama 405B solutions",
)
modes.add_argument(
    "--corrections",
    metavar="JSONL",
    help="Learn checked teacher answers and prefer them over incorrect student drafts",
)
args = parser.parse_args()
corrections = args.corrections
max_length = 768 if corrections else 256
single = args.single or bool(args.openmath or corrections)
hidden = args.hidden
distill = args.distill or hidden or args.single
if corrections:
    output, peak_lr = "corrected", 0.00004
elif args.openmath:
    output, peak_lr = "openmath", 0.00004
elif distill:
    output = "single" if single else "hidden" if hidden else "distilled"
    peak_lr = 0.00008
else:
    output, peak_lr = "loop", 0.00035
rank = 64 if distill or single else 16
torch.manual_seed(42)
rng = random.Random(42)
bf = torch.bfloat16
tok = Tokenizer.from_file("/weights/tokenizer.json")


def example(q, answer, sys=""):
    p = (
        "<|startoftext|>"
        + sys
        + "<|im_start|>user\n"
        + q
        + "<|im_end|>\n<|im_start|>assistant\n<think></think>"
    )
    enc = lambda s: tok.encode(s, add_special_tokens=False).ids
    ids = enc(p)
    return ids + enc(answer + "<|im_end|>"), len(ids)


gsm = []
train_only = []
for line in open(corrections or args.openmath or "gsm-train.jsonl"):
    r = json.loads(line)
    q = (
        r["question"]
        + "\nShow brief calculations. End with the final number after ####."
    )
    e = example(q, re.sub(r"<<.*?>>", "", r["answer"]))
    if len(e[0]) > max_length:
        continue
    if corrections:
        pair = [e]
        if r.get("rejected"):
            rejected = example(q, r["rejected"])
            if len(rejected[0]) <= max_length:
                pair.append(rejected)
        if r.get("train_only"):
            train_only.append(pair)
        else:
            gsm.append(pair)
    else:
        gsm.append(e)
arc = []
if corrections or args.openmath:
    rng.shuffle(gsm)
    valid, gsm = gsm[:48], gsm[48:]
    # Keep the original validation split when adding newly mined errors.
    if train_only:
        gsm.extend(train_only)
        rng.shuffle(gsm)
    if len(valid) != 48 or len(gsm) < 2:
        raise ValueError("Need at least 50 teacher examples within the token limit")
else:
    for name in ["easy", "arc"]:
        for item in json.load(open("train-" + name + ".json"))["rows"][5:]:
            r = item["row"]
            c = r["choices"]
            q = (
                r["question"]
                + "\n"
                + "\n".join(k + ". " + v for k, v in zip(c["label"], c["text"]))
            )
            e = example(
                q,
                r["answerKey"],
                "<|im_start|>system\nOutput only the correct option label. No reasoning or explanation.<|im_end|>\n",
            )
            if len(e[0]) <= 256:
                arc.append(e)
    rng.shuffle(gsm)
    rng.shuffle(arc)
    valid = gsm[:32] + arc[:16]
    gsm, arc = gsm[32:], arc[16:]
orca = []
if distill:
    for line in open("orca.jsonl"):
        row = json.loads(line)
        e = example(row["question"], row["answer"])
        if len(e[0]) <= 256:
            orca.append(e)
print("train", len(gsm), len(arc), len(orca))
w = {}
for t in gguf.GGUFReader("/models/model.gguf").tensors:
    shape = tuple(map(int, t.shape[::-1]))
    dst = torch.empty(shape, device="cuda", dtype=bf)
    data = t.data.reshape(shape[0], -1)
    for j in range(0, shape[0], 2048):
        z = gguf.dequantize(data[j : j + 2048], t.tensor_type)
        dst[j : j + 2048].copy_(
            torch.from_numpy(z.copy()).reshape_as(dst[j : j + 2048])
        )
    w[t.name.removesuffix(".weight")] = dst
params = {}


def pair(name, k):
    params[name + ".a"] = torch.nn.Parameter(
        torch.randn(rank, k, device="cuda") / math.sqrt(k)
    )
    params[name + ".b"] = torch.nn.Parameter(torch.zeros(2048, rank, device="cuda"))


if hidden:
    mix_logit = torch.nn.Parameter(
        torch.tensor(-1.38629436, device="cuda")
    )  # Start at 20% block input.
elif not single:
    pair("bridge", 2048)
for i in range(8, 12):
    pair(f"{i}.op", 2048)
    pair(f"{i}.ff", 7680)


def delta(x, name):
    return F.linear(F.linear(x, params[name + ".a"].to(bf)), params[name + ".b"].to(bf))


def norm(x, w):
    return F.rms_norm(x, (x.size(-1),), eps=1e-5) * w


positions = torch.arange(max_length, device="cuda")
# Native local attention includes the current token and its 255 predecessors.
distance = positions[:, None] - positions[None, :]
window = (distance >= 0) & (distance < 256)
angles = {}
for local in (True, False):
    j = torch.arange(64, device="cuda")
    freq = (10000.0 if local else 1000000.0) ** (-j.float() / 64)
    if not local:
        freq[32:] = 0
    theta = torch.outer(positions, freq)[:, None, :]
    angles[local] = theta.cos().to(bf).float(), theta.sin().to(bf).float()


def rotate(x, local):
    c, s = (v[: x.size(1)] for v in angles[local])
    a, b = x.float().chunk(2, -1)
    return torch.cat((a * c - b * s, b * c + a * s), -1).to(bf)


def forward(ids, teacher=False):
    loop = not (single or teacher)
    x = F.embedding(ids, w["token_embd"])
    for visit, i in enumerate([*range(12), *range(8, 24)] if loop else range(24)):
        if visit == 8:
            anchor = x
        if loop and visit == 12:
            if hidden:
                x = torch.lerp(x.float(), anchor.float(), mix_logit.sigmoid()).to(bf)
            else:
                x = x + delta(anchor - x, "bridge")
        adapt = not teacher and (8 <= visit < 12 if single else 12 <= visit < 16)
        scale = 0.5 if loop and 8 <= i < 12 else 1.0

        def get(k):
            return w[f"blk.{i}.{k}"]

        def proj(u, k):
            return F.linear(u, get(k))

        u = norm(x, get("attn_norm"))
        if i >= 2 and i % 2 == 0:

            def heads(k):
                return proj(u, "attn_" + k).unflatten(-1, (-1, 128))

            def qk(k):
                return rotate(
                    norm(heads(k), get("attn_" + k + "_norm")), i % 4 == 0
                ).transpose(1, 2)

            n = x.size(1)
            mask = window[:n, :n] if i % 4 == 0 and n > 256 else None
            z = F.scaled_dot_product_attention(
                qk("q"),
                qk("k"),
                heads("v").transpose(1, 2),
                attn_mask=mask,
                is_causal=mask is None,
                enable_gqa=True,
            )
            z = (
                z.transpose(1, 2) * proj(u, "attn_gate").sigmoid().unsqueeze(-1)
            ).flatten(2)
            out = proj(z, "attn_output")
        else:
            a, b, c = proj(u, "shortconv.in_proj").chunk(3, -1)
            z = b * F.conv1d(
                F.pad((a * c).transpose(1, 2), (6, 0)),
                get("shortconv.conv")[:, None, :],
                groups=2048,
            ).transpose(1, 2)
            out = proj(z, "shortconv.out_proj")
        if adapt:
            out = out + delta(z, f"{i}.op")
        x = x + norm(out, get("post_attention_norm")) * scale
        u = norm(x, get("ffn_norm"))
        z = F.silu(proj(u, "ffn_gate")) * proj(u, "ffn_up")
        out = proj(z, "ffn_down")
        if adapt:
            out = out + delta(z, f"{i}.ff")
        x = x + norm(out, get("post_ffw_norm")) * scale
        if i == 11:
            block = x
    return norm(x, w["output_norm"]), block


def inputs(batch):
    n = max(len(ids) for ids, _ in batch)
    x = torch.tensor([ids + [0] * (n - len(ids)) for ids, _ in batch], device="cuda")
    mask = torch.tensor(
        [[start <= j < len(ids) for j in range(1, n)] for ids, start in batch],
        device="cuda",
    )
    return x, mask


def correction_loss(pair):
    """Fit the verified solution. For wrong drafts add a DPO loss against frozen LFM3."""
    x, mask = inputs(pair)

    def logp(reference):
        h, _ = forward(x[:, :-1], teacher=reference)
        logits = F.linear(h[mask], w["token_embd"]).float()
        token_logp = -F.cross_entropy(logits, x[:, 1:][mask], reduction="none")
        return (
            torch.zeros_like(mask, dtype=torch.float)
            .masked_scatter(mask, token_logp)
            .sum(1)
        )

    if len(pair) == 2:
        with torch.no_grad():
            base = logp(True)
    student = logp(False)
    supervised = -student[0] / mask[0].sum()
    if len(pair) == 1:
        return supervised
    gain = student - base
    return supervised - 0.2 * F.logsigmoid(0.05 * (gain[0] - gain[1]))


def loss(batch):
    x, mask = inputs(batch)
    n = x.size(1)
    h, block = forward(x[:, :-1])
    vocab = w["token_embd"]
    ce = F.cross_entropy(F.linear(h[mask], vocab).float(), x[:, 1:][mask])
    if not distill:
        return ce
    # Sample across prompt and response to bound the full-vocabulary loss.
    positions = torch.cat(
        [
            torch.arange(
                i * (n - 1),
                i * (n - 1) + len(ids) - 1,
                max(1, len(ids) // 32),
                device="cuda",
            )
            for i, (ids, _) in enumerate(batch)
        ]
    )

    def logits(hidden):
        return F.linear(hidden.flatten(0, 1)[positions], vocab).float()

    with torch.no_grad():
        target, target_block = forward(x[:, :-1], teacher=True)
        teacher = logits(target).softmax(-1)
    kl = F.kl_div(logits(h).log_softmax(-1), teacher, reduction="batchmean")
    objective = kl + 0.15 * ce
    if hidden or single:
        # Compare directions at the block boundary and before the vocabulary head.
        def unit(t):
            return F.normalize(t.flatten(0, 1)[positions].float(), dim=-1)

        for student, reference in ((block, target_block), (h, target)):
            objective = (
                objective
                + 0.5 * (unit(student) - unit(reference)).square().sum(-1).mean()
            )
    return objective


opt = torch.optim.AdamW(params.values(), fused=True)
if hidden:
    opt.add_param_group({"params": [mix_logit], "weight_decay": 0.0})
best = float("inf")
start = time.time()
steps = 3000 if distill else 320
if args.openmath:
    steps = min(3000, len(gsm) // 2)
if corrections:
    print(
        "training questions",
        len(gsm),
        "with rejected drafts",
        sum(len(p) == 2 for p in gsm),
    )
    schedule = gsm + rng.sample(gsm, len(gsm))
    steps = len(schedule)
interval = len(gsm) if corrections else (250 if distill or single else 40)
checkpoints = set(range(0, steps + 1, interval)) | {steps}
if not corrections:
    checkpoints.add(320)
for step in range(steps + 1):
    if step:
        opt.zero_grad(set_to_none=True)
        opt.param_groups[0]["lr"] = (
            peak_lr
            * min(step / 16, 1)
            * (0.55 + 0.45 * math.cos(math.pi * step / steps))
        )
        if hidden:
            opt.param_groups[1]["lr"] = 50 * opt.param_groups[0]["lr"]
        if corrections:
            batch = schedule[step - 1]
        elif args.openmath:
            batch = gsm[2 * step - 2 : 2 * step]
        else:
            pool = arc if step % 8 == 0 else orca if distill and step % 2 else gsm
            batch = rng.sample(pool, 2 if distill else 4)
        l = correction_loss(batch) if corrections else loss(batch)
        l.backward()
        torch.nn.utils.clip_grad_norm_(
            list(params.values()) + ([mix_logit] if hidden else []),
            1.0,
            error_if_nonfinite=True,
        )
        opt.step()
        if step % 10 == 0:
            print(step, round(l.item(), 4), round(time.time() - start, 1))
    if step in checkpoints:
        with torch.no_grad():
            scores = (
                [correction_loss(pair).item() for pair in valid]
                if corrections
                else [loss(valid[j : j + 4]).item() for j in range(0, 48, 4)]
            )
        score = sum(scores) / len(scores)
        print(
            "validation",
            step,
            score,
            *(
                []
                if args.openmath or corrections
                else [sum(scores[:8]) / 8, sum(scores[8:]) / 4]
            ),
            "peak MiB",
            torch.cuda.max_memory_allocated() // 2**20,
        )
        meta = {
            "step": str(step),
            "model": "LFM3-1.7B-QAD-Q4_0",
            "loop": "none" if single else "8-11 x2 scale 0.5",
        }
        if corrections:
            meta["teacher"] = "deepseek/deepseek-v4-pro"
        if args.openmath:
            meta["teacher"] = "Llama-3.1-405B-Instruct via NVIDIA OpenMathInstruct-2"
        if hidden:
            meta["input_mix"] = str(mix_logit.sigmoid().item())
            print("input_mix", meta["input_mix"])
        if args.distill and step in (320, steps):
            save_file(
                {k: v.detach().to(bf).cpu() for k, v in params.items()},
                f"loop-{step}.safetensors",
                metadata={"step": str(step)},
            )
        if score < best:
            best = score
            save_file(
                {k: v.detach().to(bf).cpu() for k, v in params.items()},
                f"{output}.safetensors",
                metadata=meta,
            )
