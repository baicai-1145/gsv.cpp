"""Adapt RBT3 to the punctuation actually emitted by the Chinese frontend.

Use a projected-feature checkpoint from distill_bert.py. Only the four
punctuation embeddings, LayerNorm parameters and biases are trainable.
"""
import argparse
import hashlib
import json
import random
import re
from pathlib import Path

import torch
from torch.nn import functional as F
from transformers import BertModel, BertTokenizer
from huggingface_hub import hf_hub_download

from distill_bert import ar_projection, load_encoder, sentences


def normalized(text):
    text = text.translate(str.maketrans("，。？！、；：", ",.?!,,,"))
    if 5 <= len(text) <= 46 and re.fullmatch(r"[一-龥,.?!]+", text):
        return text


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("student", type=Path)
    parser.add_argument("ar")
    parser.add_argument("out", type=Path)
    parser.add_argument("--steps", type=int, default=900)
    args = parser.parse_args()
    args.out.mkdir()
    torch.manual_seed(418)
    rng = random.Random(418)
    repo = "hfl/chinese-roberta-wwm-ext-large"
    tok = BertTokenizer.from_pretrained(str(Path(hf_hub_download(repo, "vocab.txt")).parent))
    punct = tok.convert_tokens_to_ids(list(".,?!"))
    assert punct == [119, 117, 136, 106]
    sources = ("ocnli", "cmnli", "afqmc", "tnews")

    def corpus(split):
        data = set()
        for text in sentences(split, sources):
            s = normalized(text)
            if s:
                data.add(s.rstrip(".,?!"))
        return data

    valid = corpus("validation")
    train = sorted(corpus("train") - valid)
    rng.shuffle(train)
    size = 32
    assert 0 < args.steps * size <= len(train)
    def finish(strings):
        return [s + rng.choice("......??!") for s in strings]
    held = finish(rng.sample(sorted(valid), 256))
    texts = finish(train[:args.steps * size])
    teacher = load_encoder(repo, 22).half().eval().requires_grad_(False)
    student = BertModel.from_pretrained(args.student, add_pooling_layer=False).cuda().eval()
    proj = torch.nn.Linear(768, 1024).cuda().requires_grad_(False)
    proj.load_state_dict(torch.load(args.student / "projection.pt", map_location="cpu", weights_only=True))
    ar = ar_projection(args.ar)
    for name, p in student.named_parameters():
        p.requires_grad_("LayerNorm" in name or name.endswith(".bias"))
    emb = student.get_input_embeddings()
    ids = torch.tensor(punct, device="cuda")
    rows = torch.nn.Parameter(emb.weight[ids].clone())
    opt = torch.optim.AdamW([{"params": [p for p in student.parameters() if p.requires_grad], "lr": 2e-4},
                             {"params": [rows], "lr": .001}], weight_decay=0)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps)
    scaler = torch.amp.GradScaler("cuda", init_scale=128)

    def loss(strings, ledger=None):
        batch = tok(strings, padding=True, return_tensors="pt")
        if ledger:
            for seq in batch.input_ids.tolist():
                print(hashlib.sha256(json.dumps([v for v in seq if v]).encode()).hexdigest(), file=ledger)
        batch = batch.to("cuda")
        tokens = batch.input_ids
        mask = batch.attention_mask.bool() & (tokens != 101) & (tokens != 102)
        y = teacher(**batch).last_hidden_state[mask].float()
        with torch.autocast("cuda"):
            x = emb(tokens)
            for i, key in enumerate(punct):
                x = torch.where((tokens == key).unsqueeze(-1), rows[i], x)
            h = student(inputs_embeds=x, attention_mask=batch.attention_mask).last_hidden_state
            pred = proj(h[mask]).float()
        score = F.linear(pred-y, ar).square().mean() / F.linear(y, ar).square().mean()
        return score, F.mse_loss(pred, y)

    best = float("inf")
    with (args.out / "train_ids.sha256").open("w") as ledger:
        for i in range(args.steps + 1):
            if i % 100 == 0 or i == args.steps:
                with torch.no_grad():
                    metrics = torch.stack([torch.stack(loss(held[j:j+size])) for j in range(0,len(held),size)]).mean(0)
                    print("NORMALIZED", i, *metrics.tolist(), flush=True)
                    if metrics[0].item() < best:
                        best = metrics[0].item()
                        emb.weight[ids] = rows
                        student.save_pretrained(args.out)
                        torch.save(proj.state_dict(), args.out / "projection.pt")
            if i == args.steps:
                break
            opt.zero_grad(set_to_none=True)
            score, mse = loss(texts[i*size:(i+1)*size], ledger)
            scaler.scale(score + .25*mse).backward()
            scaler.step(opt)
            scaler.update()
            scheduler.step()


if __name__ == "__main__":
    main()
