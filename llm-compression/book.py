"""Does a Wikipedia adaptation save steps on an English novel?"""

import argparse
import hashlib
import json
import math
import re
import urllib.request
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

from chain import RANK, encode, snapshot, train_chunk
from compress import apply_patch
from controls import attach, fold
from wiki import BATCH, LR, WINDOW, clock, corpus, load, printscore, restore, score

SOURCE = "https://www.gutenberg.org/cache/epub/2600/pg2600.txt"
DIGEST = "ae71ccd8d4d79bb959ead5c71a17d6cbb5b40ed42b6b110d1527ea0213c8bb87"
ARMS = ("base-full", "roll-roll", "full-full", "base-roll", "roll-full", "full-roll")
CONTROLS = ("roll-reset", "roll-split", "base-direct", "roll-direct")
DIRECT_LR = 2e-4
CHUNK = 16


def book_data(path, tokenizer, device):
    if not path.exists():
        with urllib.request.urlopen(SOURCE, timeout=60) as response:
            path.write_bytes(response.read())
    t = path.read_text(encoding="utf-8")
    t = t[t.index("\nBOOK ONE:") : t.index("\nFIRST EPILOGUE:")]
    if hashlib.sha256(t.encode()).hexdigest() != DIGEST:
        raise ValueError(
            "The edition changed. Supply the archived input as pg2600.txt."
        )
    p, q = t.index("\nBOOK ELEVEN:"), t.index("\nBOOK TWELVE:")
    result = []
    for text in (t[:p], t[p:q], t[q:]):
        clean = "\n\n".join(
            " ".join(z.split()) for z in re.split(r"\n\s*\n", text.strip()) if z.strip()
        )
        ids = tokenizer.encode(clean, add_special_tokens=False).ids
        result.append(
            torch.tensor(ids[: len(ids) // WINDOW * WINDOW], device=device).view(
                -1, WINDOW
            )
        )
    return result


def check_steps(total):
    return sorted(
        {k for k in (0, 1, 2, 4, 8, *range(CHUNK, total, CHUNK), total) if k <= total}
    )


def run(out, work, prior, device, controls=False):
    out.mkdir(parents=True, exist_ok=controls)
    torch.set_num_threads(1)
    torch.manual_seed(741)
    net, params, tok = load("135M", device)
    base = snapshot(params)
    train, val, test = book_data(work / "pg2600.txt", tok, device)
    wiki = corpus(tok, "test", device)
    total = math.ceil(len(train) / BATCH)
    checks = check_steps(total)
    assert len(train) == 2041 and len(val) == 273 and len(test) == 466
    cfg = {
        "source": SOURCE,
        "digest": DIGEST,
        "model": "SmolLM2-135M",
        "arms": ARMS,
        "checks": checks,
        "windows": [len(train), len(val), len(test)],
        "window": WINDOW,
        "batch": BATCH,
        "lr": LR,
        "rank": RANK,
        "compress_every": CHUNK,
        "torch": torch.__version__,
        "device": torch.cuda.get_device_name() if device.type == "cuda" else "CPU",
    }
    if controls:
        recorded = json.loads((out / "config.json").read_text())
        assert recorded == json.loads(json.dumps(cfg))
        (out / "controls.json").write_text(
            json.dumps({"arms": CONTROLS, "direct_lr": DIRECT_LR}, indent=2) + "\n"
        )
    else:
        (out / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    starts = {}
    for name in ("base", "roll") if controls else ("base", "roll", "full"):
        if name == "base":
            restore(params, base)
        elif name == "roll":
            apply_patch(params, base, load_file(prior / "rolling-8.safetensors"))
        else:
            restore(params, load_file(work / "wiki-full.safetensors"))
        starts[name] = snapshot(params)
        if controls:
            continue
        initial = score(net, test)
        old = score(net, wiki)
        printscore("start book " + name, initial)
        printscore("start wiki " + name, old)
        np.savez_compressed(out / f"start-{name}.npz", test=initial, wiki=old)
    for arm in CONTROLS if controls else ARMS:
        name, method = arm.split("-")
        rolling = method in ("roll", "split")
        anchor = starts[name] if method == "split" else base
        restore(params, starts[name])
        for v in params.values():
            v.requires_grad_(method != "direct")
        active = params
        lr = LR
        n = 0
        opt = None
        validations = [score(net, val)]
        before = []
        elapsed = compress_s = 0.0
        times = [[0.0, 0.0]]
        history = []
        if method == "direct":
            # Optimize in the space of one rank-four patch, starting at the WikiText
            # patch when applicable. Reuse the two factors, without adding a second.
            restore(params, base)
            initial = (
                load_file(prior / "rolling-8.safetensors") if name == "roll" else None
            )
            active = attach(net, params, initial)
            lr = DIRECT_LR
        for step in checks[1:]:
            tick = clock(device)
            if opt is None:
                opt = torch.optim.AdamW(
                    active.values(),
                    lr=lr,
                    betas=(0.9, 0.95),
                    weight_decay=0.0,
                    fused=device.type == "cuda",
                )
            n, loss = train_chunk(
                net, active, train[n * BATCH : step * BATCH], opt, n, total, lr=lr
            )
            assert n == step
            history.extend(loss)
            elapsed += clock(device) - tick
            boundary = step % CHUNK == 0 or step == total
            if method == "reset" and boundary:
                opt = None
            if method == "direct" and step == total:
                tick = clock(device)
                size = fold(net, params, active, base, work / f"{arm}.safetensors")
                compress_s += clock(device) - tick
            if rolling and boundary:
                before.append(score(net, val))
                opt = None
                filename = work / f"{arm}-{step}.safetensors"
                tick = clock(device)
                size = encode(params, anchor, filename, RANK)
                apply_patch(params, anchor, load_file(filename))
                compress_s += clock(device) - tick
            times.append([elapsed, compress_s])
            validations.append(score(net, val))
            print(
                arm,
                n,
                "s",
                round(elapsed + compress_s, 2),
                "valid ppl",
                round(float(np.exp(validations[-1][:, 0].mean())), 3),
                flush=True,
            )
        if rolling:
            end = snapshot(params)
            restore(params, base)
            if method == "split":
                patch = load_file(prior / "rolling-8.safetensors")
                size += sum(x.nbytes for x in patch.values())
                apply_patch(params, base, patch)
            apply_patch(params, params, load_file(filename))
            assert all(torch.equal(v, end[k]) for k, v in params.items())
        elif method != "direct":
            size = 2 * sum(p.numel() for p in params.values())
        final = score(net, test)
        old = score(net, wiki)
        printscore(arm + " book", final)
        printscore(arm + " wiki", old)
        np.savez_compressed(
            out / f"{arm}.npz",
            validation=validations,
            before=before,
            loss=history,
            time=times,
            test=final,
            wiki=old,
            bytes=size,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("work", type=Path)
    parser.add_argument("prior", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--controls", action="store_true")
    args = parser.parse_args()
    run(args.out, args.work, args.prior, torch.device(args.device), args.controls)
