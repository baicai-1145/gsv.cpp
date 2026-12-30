"""Distill the Chinese GPT-SoVITS layer-22 features on one CUDA GPU.

Requires torch, transformers, huggingface_hub, pandas and pyarrow.
Run in a new directory. Export the best checkpoint with convert_bert.py
--student student --spec attn=f16,ffn=f16.
"""
import argparse
import hashlib
import json
import math
import os
import random
from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from transformers import BertConfig, BertModel, BertTokenizer


def load_encoder(repo, layers):
    cfg = BertConfig.from_json_file(hf_hub_download(repo, "config.json"))
    assert cfg.num_hidden_layers >= layers
    cfg.num_hidden_layers = layers
    model = BertModel(cfg, add_pooling_layer=False)
    weights = torch.load(hf_hub_download(repo, "pytorch_model.bin"),
                         map_location="cpu", weights_only=True)
    model.load_state_dict({k: weights["bert." + k] for k in model.state_dict()})
    return model.cuda()


def sentences(split, sources=("afqmc", "tnews")):
    texts = set()
    for name in sources:
        path = hf_hub_download("clue/clue", f"{name}/{split}-00000-of-00001.parquet",
                               repo_type="dataset")
        df = pd.read_parquet(path)
        for col in df.columns:
            if col.startswith("sentence"):
                texts.update(s.strip() for s in df[col] if isinstance(s, str) and s.strip())
    return texts


def ar_projection(path):
    import gguf
    reader = gguf.GGUFReader(path)
    weight = next(t for t in reader.tensors if t.name == "ar.bert_proj")
    if weight.data.shape != (512, 1024) or weight.tensor_type != gguf.GGMLQuantizationType.F32:
        raise ValueError("expected F32 v2 BERT projection")
    return torch.tensor(weight.data, device="cuda")


def train():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", type=Path, help="distill_bert checkpoint")
    parser.add_argument("--ar", help="v2 GGUF for projected feature training on expanded CLUE data")
    parser.add_argument("--out", type=Path, default=Path("student"))
    args = parser.parse_args()
    if args.resume and args.resume.resolve() == args.out.resolve():
        parser.error("use a separate output directory")
    torch.manual_seed(42)
    rng = random.Random(42)
    print("GPU", torch.cuda.get_device_name(), flush=True)
    large, small = "hfl/chinese-roberta-wwm-ext-large", "hfl/rbt3"
    vocab = hf_hub_download(large, "vocab.txt")
    assert Path(vocab).read_bytes().splitlines() == Path(hf_hub_download(small, "vocab.txt")).read_bytes().splitlines()
    tok = BertTokenizer.from_pretrained(str(Path(vocab).parent))
    assert tok("你好")["input_ids"] == [101, 872, 1962, 102]
    teacher = load_encoder(large, 22).half().eval().requires_grad_(False)
    student = (BertModel.from_pretrained(args.resume, add_pooling_layer=False).cuda()
               if args.resume else load_encoder(small, 3))
    proj = torch.nn.Linear(student.config.hidden_size, teacher.config.hidden_size).cuda()
    if args.resume:
        proj.load_state_dict(torch.load(args.resume / "projection.pt", map_location="cpu", weights_only=True))
    acoustic = ar_projection(args.ar) if args.ar else None
    opt = torch.optim.AdamW([{"params": student.parameters(), "lr": 6e-5},
                             {"params": proj.parameters(), "lr": 2e-3}], fused=True)
    scaler = torch.amp.GradScaler("cuda", init_scale=1024)
    sources = ("ocnli", "cmnli", "afqmc", "tnews") if args.ar else ("afqmc", "tnews")
    valid = sentences("validation", sources)
    train_text = sorted(sentences("train", sources) - valid)
    rng.shuffle(train_text)
    if args.ar:
        # Mix bare clauses with the terminal punctuation used by the TTS frontend.
        train_text = [s + rng.choice("。。？！") if s[-1] not in "。？！?!." and rng.random() < .7
                      else s for s in train_text]
        train_text = [s for s in dict.fromkeys(train_text) if s not in valid]
    size = 32
    batches = min(len(train_text) // size, int(os.environ.get("GSV_STEPS", "3200")))
    epochs = int(os.environ.get("GSV_EPOCHS", "1"))
    assert batches > 0 and epochs > 0
    steps = batches * epochs
    if args.ar:
        args.out.mkdir(parents=True, exist_ok=True)
        with (args.out / "train_ids.sha256").open("w") as manifest:
            for i in range(0, batches * size, 1024):
                ids = tok(train_text[i:min(i+1024, batches*size)], truncation=True, max_length=64)["input_ids"]
                for row in ids:
                    print(hashlib.sha256(json.dumps(row).encode()).hexdigest(), file=manifest)
    print("DATA", len(train_text), len(valid), "steps", steps, flush=True)

    def batch(text):
        x = tok(text, padding=True, truncation=True, max_length=64, return_tensors="pt").to("cuda")
        mask = x.attention_mask.bool() & (x.input_ids != tok.cls_token_id) & (x.input_ids != tok.sep_token_id)
        with torch.no_grad():
            y = teacher(**x).last_hidden_state[mask].float()
        return x, mask, y

    def predict(x, mask):
        with torch.autocast("cuda"):
            return proj(student(**x).last_hidden_state[mask]).float()

    def projected_error(pred, gold):
        diff = F.linear(pred - gold, acoustic)
        return diff.square().mean() / F.linear(gold, acoustic).square().mean().clamp_min(1e-8)

    heldout = rng.sample(sorted(valid), 256)
    check = [batch(heldout[i:i+size]) for i in range(0, len(heldout), size)]
    best = float("inf")
    cache = {}
    order = list(range(batches))
    for step in range(steps + 1):
        if step == 0 or step == steps or step % 200 == 0:
            student.eval()
            with torch.no_grad():
                pred = torch.cat([predict(x, mask) for x, mask, _ in check])
                gold = torch.cat([y for _, _, y in check])
                mse = F.mse_loss(pred, gold).item()
                cos = F.cosine_similarity(pred, gold).mean().item()
                score = projected_error(pred, gold).item() if args.ar else mse
            print(f"VALID step={step} mse={mse:.6f} cosine={cos:.6f} "
                  f"score={score:.7f} peakMiB={torch.cuda.max_memory_allocated()/2**20:.0f}", flush=True)
            assert math.isfinite(score)
            if score < best and (step or args.resume):
                best = score
                student.save_pretrained(args.out)
                torch.save(proj.state_dict(), args.out / "projection.pt")
                (args.out / "metrics.json").write_text(json.dumps(dict(step=step, mse=mse, cosine=cos, score=score)))
            if step == steps:
                break
            student.train(not args.ar)
        rates = (2e-5, 2e-4) if args.resume else (6e-5, 2e-3)
        for group, lr in zip(opt.param_groups, rates):
            group["lr"] = lr * min((step+1)/100, 1, (steps-step)/max(1, steps*0.3))
        if step and step % batches == 0:
            rng.shuffle(order)
        i = order[step % batches]
        if i in cache:
            x, mask, target = cache[i]
            y = target.float()
        else:
            x, mask, y = batch(train_text[i*size:(i+1)*size])
            # Keep only unpadded FP16 targets, leaving room for training.
            if epochs > 1 and step < batches and torch.cuda.mem_get_info()[0] > 2 * 1024**3:
                cache[i] = (x, mask, y.half())
        opt.zero_grad(set_to_none=True)
        p = predict(x, mask)
        loss = F.mse_loss(p, y) + 0.1 * (1 - F.cosine_similarity(p, y).mean())
        if args.ar:
            loss = .4 * loss + projected_error(p, y)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        if step % 100 == 0:
            print("TRAIN", step, loss.item(), flush=True)


if __name__ == "__main__":
    train()
