"""Fine-tune a distill_bert checkpoint through frozen v2 GPT.

Use semantic_probe's JSON with --tokens pointing at the teacher output directory,
or store its sequence including EOS in each row's tokens array. Only the loss
uses forced prefixes. Evaluate actual generation with semantic_probe.
"""
import argparse
import json
import math
import random
from pathlib import Path

import gguf
import numpy as np
import torch
import torch.nn.functional as F
from transformers import BertModel

from distill_bert import load_encoder


def ids(values):
    return torch.tensor(values, dtype=torch.long, device="cuda")


class FrozenGPT:
    """Differentiable surrogate for the v2 GGUF. Dequantized weights, no KV cache."""

    def __init__(self, path):
        reader = gguf.GGUFReader(path)
        expected = {"ar.hidden_dim": 512, "ar.head": 16, "ar.n_layer": 24,
                    "ar.vocab_size": 1025, "ar.eos": 1024, "ar.bert_dim": 1024}
        if any(reader.fields[key].contents() != value for key, value in expected.items()):
            raise ValueError("expected v2 24-layer 16-head GGUF")
        self.w = {t.name: torch.tensor(gguf.quants.dequantize(t.data, t.tensor_type),
                                       device="cuda", dtype=torch.float32)
                  for t in reader.tensors}
        pos = torch.arange(4096, device="cuda")[:, None]
        freq = torch.arange(0, 512, 2, device="cuda") * (-math.log(10000) / 512)
        angle = pos * freq.exp()
        self.pe = torch.stack([angle.sin(), angle.cos()], dim=-1).flatten(1)

    def project(self, feat):
        return F.linear(feat, self.w["ar.bert_proj"], self.w["ar.bert_proj_b"])

    def inputs(self, prompt, row, codes):
        tokens = row["tokens"]
        if not codes or not tokens or tokens[-1] != 1024 or any(
                t < 0 or t >= 1024 for t in codes + tokens[:-1]):
            raise ValueError("expected reference codes and one terminal EOS")
        for r in (prompt, row):
            if len(r["word2ph"]) + 2 != len(r["bert_ids"]) or sum(r["word2ph"]) != len(r["phones"]):
                raise ValueError("unaligned BERT and phone inputs")
        phones = ids(prompt["phones"] + row["phones"])
        reps = ids(prompt["word2ph"] + row["word2ph"])
        idx = torch.arange(len(reps), device="cuda").repeat_interleave(reps)
        audio = ids(codes + row["tokens"][:-1])
        nt, na = len(phones), len(audio)
        if len(idx) != nt or max(nt, na) > len(self.pe):
            raise ValueError("unaligned or overlong example")
        text = self.w["ar.text_emb"][phones] + self.w["ar.text_pe_alpha"] * self.pe[:nt]
        speech = self.w["ar.audio_emb"][audio] + self.w["ar.audio_pe_alpha"] * self.pe[:na]
        mask = torch.ones(nt + na, nt + na, device="cuda", dtype=torch.bool).tril()
        mask[:nt, :nt] = True
        return text, idx, speech, mask, nt + len(codes) - 1

    def logits(self, projected, inputs):
        text, idx, speech, mask, start = inputs
        x = torch.cat([text + projected[idx], speech])
        w = self.w
        for i in range(24):
            p = f"transformer.block{i}."
            qkv = F.linear(x, w[p+"qkv_w"], w[p+"qkv_b"])
            q, k, v = qkv.view(1, len(x), 3, 16, 32).permute(2, 0, 3, 1, 4)
            h = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
            h = h.transpose(1, 2).reshape(len(x), 512)
            x = F.layer_norm(x + F.linear(h, w[p+"out_w"], w[p+"out_b"]),
                             (512,), w[p+"norm1_w"], w[p+"norm1_b"])
            h = F.relu(F.linear(x, w[p+"ffn1_w"], w[p+"ffn1_b"]))
            x = F.layer_norm(x + F.linear(h, w[p+"ffn2_w"], w[p+"ffn2_b"]),
                             (512,), w[p+"norm2_w"], w[p+"norm2_b"])
        return F.linear(x[start:], w["ar.predict"]).float()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("student", type=Path)
    parser.add_argument("ar")
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--tokens", type=Path, help="directory with teacher 0.i32, 1.i32, ...")
    parser.add_argument("--fixed-reference", action="store_true",
                        help="assume a calibrated reference, train on targets only")
    parser.add_argument("--dev-size", type=int, default=8, help="hold out this many trailing targets")
    parser.add_argument("--epochs", type=int, default=14)
    args = parser.parse_args()
    args.out.mkdir()
    torch.manual_seed(42)
    rng = random.Random(42)
    gpt = FrozenGPT(args.ar)
    student = BertModel.from_pretrained(args.student, add_pooling_layer=False).cuda().eval()
    proj = torch.nn.Linear(student.config.hidden_size, 1024).cuda()
    proj.load_state_dict(torch.load(args.student / "projection.pt", weights_only=True,
                                    map_location="cpu"))
    teacher = load_encoder("hfl/chinese-roberta-wwm-ext-large", 22).half().eval().requires_grad_(False)
    data = json.loads(args.data.read_text())
    rows = data["rows"]
    if not 0 < args.dev_size < len(rows) - 1:
        raise ValueError("need a prompt, at least one training target and one development target")
    examples = []
    for i, row in enumerate(rows):
        if args.tokens:
            row["tokens"] = np.frombuffer((args.tokens / f"{i}.i32").read_bytes(), "<i4").tolist()
        x = ids([row["bert_ids"]])
        gold = teacher(x).last_hidden_state[0, 1:-1].float()
        target = gpt.project(gold)
        inputs = gpt.inputs(rows[0], row, data["codes"])
        if i == 0:
            prompt_x, prompt_target = x, target
            if args.fixed_reference:
                continue
        with torch.autocast("cuda"):
            logits = gpt.logits(torch.cat([prompt_target, target]), inputs)
        assert len(logits) == len(row["tokens"]) and logits.isfinite().all()
        examples.append((x, gold, target, inputs, logits.softmax(-1)))
    del teacher
    train, dev = examples[:-args.dev_size], examples[-args.dev_size:]
    opt = torch.optim.AdamW([{"params": student.parameters(), "lr": 8e-6},
                             {"params": proj.parameters(), "lr": 6e-5}], fused=True)
    scaler = torch.amp.GradScaler("cuda", init_scale=128)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)

    def predict(x):
        return proj(student(x).last_hidden_state[0, 1:-1]).float()

    def loss(item):
        x, gold, target, inputs, prob = item
        with torch.autocast("cuda"):
            y = predict(x)
            if not args.fixed_reference:
                prompt = predict(prompt_x)
        projected = gpt.project(y)
        prompt_proj = prompt_target if args.fixed_reference else gpt.project(prompt)
        with torch.autocast("cuda"):
            logits = gpt.logits(torch.cat([prompt_proj, projected]), inputs)
        kl = F.kl_div(logits.log_softmax(-1), prob, reduction="batchmean")
        mse = F.mse_loss(projected, target) / target.square().mean()
        ref = F.mse_loss(prompt_proj, prompt_target) / prompt_target.square().mean()
        feat = F.mse_loss(y, gold) / gold.square().mean()
        return torch.stack([kl, mse, ref, feat])

    best = math.inf
    # Once reference errors are removed the target-only KL is much smaller.
    weights = torch.tensor([1., .05, 0., .02] if args.fixed_reference else [1., .4, .4, .1],
                           device="cuda")
    for epoch in range(args.epochs + 1):
        if epoch:
            rng.shuffle(train)
            for item in train:
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss(item) @ weights).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_([*student.parameters(), *proj.parameters()], 1.)
                scaler.step(opt)
                scaler.update()
            schedule.step()
        with torch.no_grad():
            metrics = torch.stack([loss(item) for item in dev]).mean(0).tolist()
        print("DEV", epoch, "kl projected prompt feat", *[round(v, 7) for v in metrics], flush=True)
        if not all(map(math.isfinite, metrics)):
            raise ValueError("nonfinite development loss")
        if metrics[0] < best:
            best = metrics[0]
            student.save_pretrained(args.out)
            torch.save(proj.state_dict(), args.out / "projection.pt")


if __name__ == "__main__":
    main()
