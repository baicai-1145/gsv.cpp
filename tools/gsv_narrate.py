"""Chinese long-form narration with bounded batches and a separate G2P process."""
import argparse
import json
import multiprocessing
import os
import re
import subprocess
import sys
import tempfile
import time
import wave
from pathlib import Path

_SENTENCE = re.compile(r"[。！？!?…]+[”’」』）】]*")
_CLAUSE = re.compile(r"[，、；：,;:\s]+")


def segments(lines, limit):
    """Preserve paragraph order. Prefer sentence endings, then clause boundaries."""
    for raw in lines:
        text = raw.strip()
        start = 0
        while len(text) - start > limit:
            end = start + limit
            for pattern in (_SENTENCE, _CLAUSE):
                cut = max((m.end() for m in pattern.finditer(text, start, end)), default=start)
                if cut - start >= limit // 2:
                    end = cut
                    break
            else:
                if len(text) - end < limit // 3:
                    end = (start + len(text)) // 2
            chunk = text[start:end].strip()
            if chunk:
                yield chunk
            start = end
        if text[start:].strip():
            yield text[start:].strip()


def prepare(reference, lines, limit, output, g2p):
    """Write one small record per segment. Release all frontend state before loading GGUF."""
    count = han = 0
    if not reference.strip():
        raise ValueError("empty reference transcript")

    def write(text):
        row = g2p(text, "zh")
        n = len(row["phones"])
        if not n or n != sum(row["word2ph"]) or len(row["bert_ids"]) != len(row["word2ph"]) + 2:
            raise ValueError(f"G2P alignment failed at row {count}")
        if n > 256 or len(row["bert_ids"]) > 512:
            raise ValueError(f"row {count} is too long after normalization, split the text or lower --max-chars")
        output.write(json.dumps(row, separators=(",", ":")) + "\n")

    # GPT concatenates the reference and target phone sequences. Match the
    # Chinese reference boundary in GPT-SoVITS even for bare transcripts.
    reference = reference.strip()
    if reference[-1] not in "。！？；：，、…—.!?;:,~":
        reference += "。"
    write(reference)
    for text in segments(lines, limit):
        count += 1
        han += len(re.findall(r"[一-鿿]", text))
        write(text)
    if not count:
        raise ValueError("empty narration")
    return count, han


def verify_wave(path):
    with wave.open(str(path), "rb") as wav:
        frames = wav.getnframes()
        if (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) != (1, 2, 32000):
            raise ValueError("expected 32 kHz mono PCM16")
        if frames == 0 or frames % 1280 or path.stat().st_size != 44 + 2 * frames:
            raise ValueError("incomplete v2 WAV")
        return frames / wav.getframerate()


def publish(path, dest, force):
    seconds = verify_wave(path)
    if force:
        os.replace(path, dest)
    else:
        # Exclusive publication also protects against another writer finishing first.
        os.link(path, dest)
    return seconds


def frontend(args, records):
    import text_sidecar
    with args.input.open(encoding="utf-8-sig") as src, records.open("x", encoding="utf-8") as out:
        reference = args.ref_text if args.ref_text is not None else args.ref_text_file.read_text(encoding="utf-8-sig")
        count, han = prepare(reference, src, args.max_chars, out, text_sidecar.g2p)
    print(f"G2P segments={count} han={han}", flush=True)


def worker_environment(parent, *, baseline=False, filters=None, mixed_ffn=False, decoder_tail=None):
    env = parent.copy()
    for key in ("GSV_TIME_CONV", "GSV_EXACT_GEMM", "GSV_BERT_MMAP", "GSV_LOW_RAM", "GSV_VNNI"):
        env.setdefault(key, "1")
    fast = ("GSV_AR_PACK", "GSV_FAST_PREFILL", "GSV_FAST_ENCP", "GSV_KV8", "GSV_V2_CPU")
    if baseline:
        for key in (*fast, "GSV_V2_FILTERS", "GSV_ENCP_FFN", "GSV_V2_TAIL"):
            env.pop(key, None)
        return env
    for key in fast:
        env.setdefault(key, "1")
    if filters:
        env["GSV_V2_FILTERS"] = filters
    if mixed_ffn:
        env["GSV_ENCP_FFN"] = "1"
    if decoder_tail:
        env["GSV_V2_TAIL"] = str(decoder_tail.resolve())
    return env


def run(args):
    start = time.monotonic()
    if not args.engine.is_file():
        raise FileNotFoundError(f"build the gsv_narrate target first or use --engine ({args.engine})")
    if args.output.exists() and not args.force:
        raise FileExistsError(f"{args.output} exists, use --force to replace it")
    if args.decoder_tail and not args.decoder_tail.is_file():
        raise FileNotFoundError(f"shared decoder file not found: {args.decoder_tail}")
    # --force must also protect inputs opened implicitly by the worker.
    implicit = ("gsv-v2sovits.gguf", "gsv-ar-v2-q8.gguf", "gsv-dhubert.gguf",
                "gsv-hubert-f16.gguf", "gsv-bert-f16.gguf", "resampy_kaiser_best.bin")
    output = args.output.resolve()
    for path in (args.input, args.ref_wav, args.ref_text_file, args.bert_file, args.engine, args.decoder_tail,
                 Path(str(args.ref_wav) + ".sv.f32"), *(args.models / name for name in implicit)):
        if path and path.resolve() == output:
            raise ValueError("output must be different from inputs")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("OMP_NUM_THREADS", str(args.threads))
    work = args.output.parent / ".tmp"
    work.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="narrate-", dir=work) as folder:
        records, rendered = Path(folder) / "rows.jsonl", Path(folder) / "speech.wav"
        worker = multiprocessing.get_context("spawn").Process(target=frontend, args=(args, records))
        worker.start()
        worker.join()
        if worker.exitcode:
            raise RuntimeError(f"frontend exited with code {worker.exitcode}")
        frontend_done = time.monotonic()
        env = worker_environment(os.environ, baseline=args.baseline, filters=args.cpu_filters,
                                 mixed_ffn=args.mixed_ffn, decoder_tail=args.decoder_tail)
        subprocess.run([str(args.engine.resolve()), str(records), str(rendered), str(args.models),
                        str(args.bert_file.resolve()) if args.bert_file else "", str(args.ref_wav),
                        str(args.threads), str(args.batch_size), str(args.seed), str(args.retries)], env=env, check=True)
        engine_done = time.monotonic()
        seconds = publish(rendered, args.output, args.force)
    elapsed = time.monotonic() - start
    print(f"frontend={frontend_done - start:.3f}s engine={engine_done - frontend_done:.3f}s "
          f"publish={elapsed - (engine_done - start):.3f}s")
    print(f"audio={seconds:.3f}s elapsed={elapsed:.3f}s RTF={elapsed / seconds:.5f} output={args.output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    default = "gsv_narrate.exe" if os.name == "nt" else "gsv_narrate"
    parser.add_argument("--engine", type=Path, default=Path(__file__).resolve().parents[1] / "build" / default)
    parser.add_argument("--models", type=Path, required=True, help="directory with the v2 GGUF files")
    parser.add_argument("--bert-file", type=Path, help="defaults to gsv-bert-f16.gguf in --models")
    parser.add_argument("--ref-wav", type=Path, required=True)
    ref = parser.add_mutually_exclusive_group(required=True)
    ref.add_argument("--ref-text")
    ref.add_argument("--ref-text-file", type=Path)
    parser.add_argument("--input", type=Path, required=True, help="UTF-8 Chinese text, one paragraph per line")
    parser.add_argument("--output", type=Path, required=True, help="32 kHz mono PCM16 WAV")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-chars", type=int, default=96)
    parser.add_argument("--seed", type=int, default=12345, help="seed for each segment")
    parser.add_argument("--retries", type=int, default=2, help="retry suspected skipped text, early EOS or unfinished GPT output with successive seeds, 0 disables retries")
    parser.add_argument("--baseline", action="store_true", help="disable the packed AR and mixed precision decoder")
    parser.add_argument("--cpu-filters", choices=("bf16", "mixed", "q8", "q8-fast"),
                        help="cache decoder filters on supported CPUs. q8-fast additionally quantizes narrow convolutions")
    parser.add_argument("--mixed-ffn", action="store_true", help="allow BF16 arithmetic in the text encoder FFN")
    parser.add_argument("--decoder-tail", type=Path, help="experimental shared decoder GGUF for this model family")
    parser.add_argument("--force", action="store_true", help="replace an existing WAV after a successful run")
    args = parser.parse_args()
    if args.baseline and (args.cpu_filters or args.mixed_ffn or args.decoder_tail):
        parser.error("--baseline cannot be combined with accelerated decoder options")
    if args.retries < 0:
        parser.error("--retries must be non-negative")
    if args.threads < 1 or args.batch_size < 1 or not 8 <= args.max_chars <= 256 or not 0 <= args.seed < 2**64:
        parser.error("positive threads and batch size, 8..256 characters and a uint64 seed are required")
    try:
        run(args)
    except (OSError, RuntimeError, ValueError, subprocess.CalledProcessError, wave.Error, EOFError) as exc:
        sys.exit(f"gsv_narrate: {exc}")


if __name__ == "__main__":
    main()
