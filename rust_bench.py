"""Compare single-request decode on the same captured graphs and prompt IDs."""

import json
import os
from pathlib import Path
from statistics import median

import torch


def rss():
    return (
        int(Path("/proc/self/statm").read_text().split()[1])
        * os.sysconf("SC_PAGE_SIZE")
        // 2**20
    )


@torch.inference_mode()
def compare(runner, tokenizer, eos):
    from rust_decode import RustDecode

    print("RSS MiB before loading Rust", rss(), flush=True)
    native = RustDecode()
    pattern = tokenizer.encode(
        "In the quarterly project review, the engineering team documented milestones, risks, "
        "measurements, customer feedback, and next steps for the coming release. "
        "The notes list weekly status updates, open tickets, and the owners of each action. ",
        add_special_tokens=False,
    )
    for length in (1024, 8192, 32768):
        prompt = torch.tensor(
            [(pattern * (length // len(pattern) + 1))[:length]], device="cuda"
        )
        expected = None
        for stops in (eos, ()):
            rates = [[], []]
            for rep in range(4):
                pair = []
                for k in (rep % 2, 1 - rep % 2):
                    ids, _, elapsed = runner.generate(
                        prompt, 65, 1024, stops, decoder=native if k else None
                    )
                    pair.append(ids)
                    if rep:
                        rates[k].append((len(ids) - 1) / elapsed)
                if pair[0] != pair[1] or (
                    expected is not None and not stops and pair[0] != expected
                ):
                    raise AssertionError("Token mismatch")
                if not stops:
                    expected = pair[0]
            print(
                "RESULT",
                length,
                "EOS" if stops else "fixed",
                len(pair[0]),
                *[round(median(x), 2) for x in rates],
                "exact",
                rates,
                flush=True,
            )
        if length == 1024:
            for limit, stop in [
                (1, ()),
                (65, {expected[0]}),
                (65, {next(t for t in expected if t != expected[0])}),
            ]:
                a = runner.generate(prompt, limit, 1024, stop)[0]
                b = runner.generate(prompt, limit, 1024, stop, decoder=native)[0]
                if a != b or int(runner.position.item()) != length + len(b) - 1:
                    raise AssertionError("Stop boundary mismatch")
                print("STOP", len(b), "exact", flush=True)
    print("RSS MiB after both paths", rss(), flush=True)


if __name__ == "__main__":
    from transformers import AutoTokenizer

    from engine import load_model
    from qad import Q4Linear
    from two_slot import TwoSlot

    torch.set_grad_enabled(False)
    root = Path("/weights")
    tokenizer = AutoTokenizer.from_pretrained(
        root, local_files_only=True, trust_remote_code=True
    )
    eos = json.loads((root / "generation_config.json").read_text())["eos_token_id"]
    model = load_model(root, Path("/models/model.gguf"))
    for layer in model.modules():
        if isinstance(layer, Q4Linear):
            layer.decode = True
            layer.prepare_fp8(False)
    scheduler = TwoSlot(model, 131072)
    compare(
        scheduler.runners[0], tokenizer, set(eos if isinstance(eos, list) else [eos])
    )
