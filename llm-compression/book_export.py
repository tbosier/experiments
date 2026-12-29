"""Check the actual cost and predictions of one merged BF16 weight file."""

import argparse
import copy
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, load_model, save_model

from book import book_data
from chain import snapshot, train_chunk
from compress import apply_patch
from wiki import LR, corpus, load, printscore, score


def run(out, work, prior, device):
    torch.set_num_threads(1)
    torch.manual_seed(741)
    net, params, tok = load("135M", device)
    base = snapshot(params)
    train, _, test = book_data(work / "pg2600.txt", tok, device)
    wiki = corpus(tok, "test", device)
    total = len(np.load(out / "roll-roll.npz")["loss"])
    for arm in ("roll-full", "roll-roll"):
        if arm == "roll-full":
            # Replay the ordinary run to obtain its uncompressed endpoint.
            apply_patch(params, base, load_file(prior / "rolling-8.safetensors"))
            for p in params.values():
                p.requires_grad_(True)
            opt = torch.optim.AdamW(
                params.values(),
                lr=LR,
                betas=(0.9, 0.95),
                weight_decay=0.0,
                fused=device.type == "cuda",
            )
            _, loss = train_chunk(net, params, train, opt, 0, total)
            np.testing.assert_allclose(
                loss, np.load(out / f"{arm}.npz")["loss"], atol=1e-5
            )
            del opt
            net.zero_grad(set_to_none=True)
        else:
            apply_patch(params, base, load_file(work / f"{arm}-{total}.safetensors"))
        path = work / f"{arm}-merged.safetensors"
        merged = copy.deepcopy(net).cpu().bfloat16()
        save_model(merged, path)
        # Read BF16 values into the original evaluation setup with FP32 masters.
        load_model(net, path, strict=True)
        for name, p in net.named_parameters():
            assert torch.equal(p.cpu(), merged.get_parameter(name).float())
        packed = score(net, test)
        old = score(net, wiki)
        print(arm, path.stat().st_size, flush=True)
        printscore("book", packed)
        printscore("WikiText", old)
        np.savez_compressed(
            out / f"export-{arm}.npz",
            test=packed,
            wiki=old,
            file_bytes=path.stat().st_size,
            weight_bytes=sum(p.nbytes for p in merged.parameters()),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("work", type=Path)
    p.add_argument("prior", type=Path)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = p.parse_args()
    run(args.out, args.work, args.prior, torch.device(args.device))
