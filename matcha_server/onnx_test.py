"""Test a Matcha model exported to ONNX (Matcha-TTS_fork/matcha/onnx/export.py).

Uses the same phonemizer, symbol set and alignment code as the server, taken from a
voice in a server config file. Writes <name>.wav/.json/.lab to --output_dir.

Export first (from the matcha_server folder, with the venv active), e.g.:
  python -m matcha.onnx.export ~/.local/share/matcha_tts/sv_vc_female_mart2han.ckpt sv_vc_female_mart2han.onnx \\
      --n-timesteps 10 --with-durations --trim-silence \\
      --vocoder-name hifigan_univ_v1 --vocoder-checkpoint-path ~/.local/share/matcha_tts/hifigan_univ_v1

Then:
  python onnx_test.py --config config_mvp3.json --voice sv_vc_m2f --onnx sv_vc_female_mart2han.onnx \\
      --input_type mixed "så här skickar man in [[bl°and`ad]] input"

  --compare  also runs the PyTorch checkpoint on the same input: checks that durations and
             alignment match, compares speed, and writes <name>_torch.wav for listening.
             The checkpoint is taken from --torch_voice (a voice in the same config). When --voice
             is itself a PyTorch voice (no "onnx_model"), it is used directly. E.g.:
               python onnx_test.py --config config_latest.json --voice sv_vc_m2f_onnx \\
                   --onnx ~/.local/share/matcha_tts/sv_vc_female_mart2han.onnx --compare --torch_voice sv_vc_m2f "hej"
  --runs N   run inference N times; the summary shows the first run, the best and the mean,
             memory after each run, and a trend check (use e.g. --runs 20 to look for slow-downs/leaks).

Requires onnxruntime: uv pip install onnxruntime
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import soundfile as sf

import config
import tools
import alignment
import onnx_session

SAMPLE_RATE = 22050
HOP_LENGTH = 256

try:
    import psutil
    _proc = psutil.Process()
    def rss_mb():
        return _proc.memory_info().rss / 2**20
except ImportError:
    def rss_mb():
        return None

parser = argparse.ArgumentParser(description="Test a Matcha ONNX model with server config/phonemizer/alignment")
parser.add_argument("input", type=str, help="Input text")
parser.add_argument("--config", required=True, help="Server json config file (voice symbols, phonemizer, model paths)")
parser.add_argument("--voice", required=True, help="Voice name in the config file")
parser.add_argument("--onnx", default=None, help="Exported .onnx model. Default: onnx_model of --voice (looked up in model_paths)")
parser.add_argument("--input_type", default="text", choices=["text", "phonemes", "mixed"])
parser.add_argument("--speaking_rate", type=float, default=None, help="Default: from voice config")
parser.add_argument("--temperature", type=float, default=None, help="Default: from voice config")
parser.add_argument("--speaker", type=int, default=None, help="Speaker id (multi-speaker models). Default: from voice config")
parser.add_argument("--threads", type=int, default=0, help="onnxruntime intra-op threads (0 = onnxruntime default)")
parser.add_argument("--no_cache", action="store_true", help="Don't use/create the optimised graph cache (see onnx_session.py)")
parser.add_argument("--no_denoiser", action="store_true", help="Don't apply the numpy denoiser to ONNX output (vocoder in graph)")
parser.add_argument("--runs", type=int, default=1, help="Number of inference runs (fastest is reported)")
parser.add_argument("--output_dir", default="onnx_test_output")
parser.add_argument("--name", default="onnx_test", help="Base name of output files")
parser.add_argument("--compare", action="store_true", help="Also run the PyTorch checkpoint and compare")
parser.add_argument("--torch_voice", default=None,
                    help="Voice in the config with the PyTorch checkpoint to compare with (needed when --voice is an ONNX voice)")
args = parser.parse_args()


def find_voice_config(config_file, voice_name):
    with open(config_file, encoding="utf-8") as f:
        data = json.load(f)
    model_paths = list(map(tools.create_path, data["model_paths"]))
    for vc in data["voices"]:
        if vc["name"] == voice_name:
            return vc, model_paths
    sys.exit(f"No voice {voice_name} in {config_file}. Voices: {[vc['name'] for vc in data['voices']]}")


def stats(runs, key):
    ts = [r[key] for r in runs if r.get(key) is not None]
    if not ts:
        return None
    return {"first": ts[0], "best": min(ts), "mean": sum(ts) / len(ts), "all": ts}


def print_timing_table(columns, n_runs):
    """columns: list of (title, info) where info has load, load_note, runs, audio_secs, ..."""
    def secs(x):
        return "-" if x is None else f"{x:.3f} s"
    def stat(info, key, field):
        st = stats(info["runs"], key)
        return None if st is None else st[field]

    rows = [("Load model(s)", lambda i: secs(i["load"]) + (f" ({i['load_note']})" if i.get("load_note") else ""))]
    rows.append(("Synthesis, first run", lambda i: secs(stat(i, "total", "first"))))
    if n_runs > 1:
        rows.append((f"Synthesis, best of {n_runs}", lambda i: secs(stat(i, "total", "best"))))
        rows.append((f"Synthesis, mean of {n_runs}", lambda i: secs(stat(i, "total", "mean"))))
    rows += [
        ("  acoustic model (best)", lambda i: "(incl. vocoder)" if i.get("model_incl_vocoder") else secs(stat(i, "model", "best"))),
        ("  vocoder (best)", lambda i: "(in ONNX graph)" if i.get("model_incl_vocoder") else secs(stat(i, "vocoder", "best"))),
        ("  denoiser", lambda i: i["denoiser_note"] + (f", best {secs(stat(i, 'denoise', 'best'))}" if stat(i, "denoise", "best") is not None else "")),
        ("  decoder steps", lambda i: i["steps"]),
        ("Audio length", lambda i: f"{i['audio_secs']:.2f} s"),
        ("Real-time factor (best)", lambda i: f"{stat(i, 'total', 'best') / i['audio_secs']:.3f}"),
    ]
    if n_runs > 1:
        rows.append(("All runs (s)", lambda i: " ".join(f"{t:.2f}" for t in stats(i["runs"], "total")["all"])))
        rows.append(("Memory after each run (MB)", lambda i: " ".join(f"{r['rss']:.0f}" for r in i["runs"]) if i["runs"][0].get("rss") else "-"))

    w0 = max(len(r[0]) for r in rows) + 2
    cells = [[fn(info) for _, info in columns] for _, fn in rows]
    widths = [max(len(title), *(len(c[k]) for c in cells)) + 3 for k, (title, _) in enumerate(columns)]
    print("\n=== Timing" + (" (the first run includes one-off warm-up)" if n_runs > 1 else
                            " (single run: use --runs 5 for a fairer comparison)") + " ===")
    print(" " * w0 + "".join(t.ljust(w) for (t, _), w in zip(columns, widths)))
    for (label, _), row in zip(rows, cells):
        print(label.ljust(w0) + "".join(c.ljust(w) for c, w in zip(row, widths)))
    print("Real-time factor = synthesis time / audio length (below 1 is faster than real time)")
    if n_runs > 1 and columns[0][1]["runs"][0].get("rss") is not None:
        print("Memory = whole process (both engines run in the same process, ONNX first, then PyTorch)")


def print_trend(columns, n_runs):
    """Warm-up vs slow-down/leak: compare early and late runs, excluding run 1 (warm-up)"""
    if n_runs < 4:
        print("\n(Use --runs 6 or more to get a trend check: warm-up vs slow-down/leak)")
        return
    print("\n=== Trend over runs (run 1 excluded as warm-up) ===")
    for title, info in columns:
        runs = info["runs"][1:]
        half = len(runs) // 2
        early = sum(r["total"] for r in runs[:half]) / half
        late = sum(r["total"] for r in runs[-half:]) / half
        change = (late - early) / early * 100
        line = f"{title}: runs 2-{half + 1} mean {early:.3f} s, last {half} runs mean {late:.3f} s ({change:+.0f}%)"
        mem_growth = None
        if runs[0].get("rss") is not None:
            mem_growth = runs[-1]["rss"] - runs[0]["rss"]
            line += f"; memory {mem_growth:+.0f} MB from run 2 to run {n_runs}"
        print(line)
        slower = change > 10
        growing = mem_growth is not None and mem_growth > 20
        if slower and growing:
            verdict = "getting slower AND memory keeps growing -> possible leak; try more runs to confirm"
        elif growing:
            verdict = "memory still growing but speed is stable -> likely caching; run more to see if it levels off"
        elif slower:
            verdict = "getting slower without memory growth -> not a leak (check CPU load/thermal throttling)"
        elif change < -10:
            verdict = "getting faster -> still warming up"
        else:
            verdict = "stable -> no sign of a leak"
        print(f"   {verdict}")


def write_outputs(base, wav, result, write_lab):
    sf.write(base + ".wav", wav, SAMPLE_RATE, "PCM_24")
    with open(base + ".json", "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=4)
    if write_lab:
        with open(base + ".lab", "w") as f:
            for t in result["tokens"]:
                f.write(f"{t['start_time']}\t{t['end_time']}\t{t['phonemes']}\n")


def print_alignment(tokens):
    print(f"  {'start':>7} {'end':>7}  input / phonemes")
    for t in tokens:
        if "start_time" in t:
            print(f"  {t['start_time']:7.3f} {t['end_time']:7.3f}  {t.get('input', '')} / {t.get('phonemes', '')}")
        else:
            print(f"  {'-':>7} {'-':>7}  {t.get('input', '')} / {t.get('phonemes', '')}  (not aligned)")


# --- voice: phonemizer + symbols from the server config ---
voice_config, model_paths = find_voice_config(args.config, args.voice)

onnx_path = args.onnx
if onnx_path is None:
    if not voice_config.get("onnx_model"):
        sys.exit(f"Voice {args.voice} has no onnx_model in the config: give --onnx")
    onnx_path = tools.find_file(voice_config["onnx_model"], model_paths)
    if onnx_path is None:
        sys.exit(f"Couldn't find {voice_config['onnx_model']} in {model_paths}")

# PyTorch voice for --compare (checked before running anything)
torch_voice_config = None
if args.compare:
    torch_voice_name = args.torch_voice or (None if voice_config.get("onnx_model") else args.voice)
    if torch_voice_name is None:
        sys.exit(f"{args.voice} is an ONNX voice: --compare needs --torch_voice <voice with the PyTorch checkpoint>")
    torch_voice_config, _ = find_voice_config(args.config, torch_voice_name)
    if torch_voice_config.get("onnx_model"):
        sys.exit(f"--torch_voice {torch_voice_name} is an ONNX voice (has onnx_model); give a PyTorch voice")
v = config.voice_from_config(voice_config)
v.enabled = True
v.load_phonemizers(model_paths)

speaking_rate = tools.get_or_else(args.speaking_rate, v.speaking_rate)
temperature = tools.get_or_else(args.temperature, v.temperature)
speaker = tools.get_or_else(args.speaker, v.speaker)

tokens = tools.input2tokens(args.input, args.input_type)
tp = v.process_tokens(tokens)
print(f"Input phonemes: {tp['x_phones']}")

# --- ONNX inference ---
t0 = time.perf_counter()
sess, how = onnx_session.open_session(onnx_path, threads=args.threads, use_cache=not args.no_cache,
                                      cache_dir=voice_config.get("onnx_cache_dir"))
onnx_load_secs = time.perf_counter() - t0
onnx_load_note = how
print(f"ONNX model: {onnx_path} ({how})")
input_names = [i.name for i in sess.get_inputs()]
output_names = [o.name for o in sess.get_outputs()]
print(f"ONNX inputs: {input_names}  outputs: {output_names}")

inputs = {
    "x": tp["x"].cpu().numpy().astype(np.int64),
    "x_lengths": tp["x_lengths"].cpu().numpy().astype(np.int64),
    "scales": np.array([temperature, speaking_rate], dtype=np.float32),
}
if "spks" in input_names:
    if speaker is None:
        sys.exit("This is a multi-speaker model: give --speaker (or set spk in the voice config)")
    inputs["spks"] = np.array([speaker], dtype=np.int64)
elif speaker is not None:
    print(f"NB: speaker {speaker} ignored (single-speaker model)")

vocoder_in_graph = "wav" in output_names
if not vocoder_in_graph:
    # mel-only export: vocoder + denoiser in torch, as in the server (its load time counts as ONNX load time)
    import torch
    from matcha.cli import load_vocoder, to_waveform
    vocoder_name = voice_config.get("vocoder") or (torch_voice_config or {}).get("vocoder")
    if not vocoder_name:
        sys.exit("Mel-only ONNX model (exported without a vocoder): add \"vocoder\" to the voice config")
    vocoder_path = tools.find_file(vocoder_name, model_paths)
    t0 = time.perf_counter()
    vocoder, denoiser = load_vocoder(os.path.basename(vocoder_path), vocoder_path, "cpu")
    onnx_load_secs += time.perf_counter() - t0
    onnx_load_note += " + torch vocoder"

# denoiser for ONNX models with the vocoder in the graph: numpy version, as in the server
dn_bias = None
dn_note = "yes (PyTorch, in vocoder time)"
if vocoder_in_graph:
    import denoiser_np
    if voice_config.get("onnx_denoiser_bias"):
        bias_path = tools.find_file(voice_config["onnx_denoiser_bias"], model_paths)
    else:
        bias_path = str(Path(onnx_path).with_suffix(".denoiser.npy"))
    if args.no_denoiser:
        dn_note = "no (--no_denoiser)"
    elif not v.denoiser_strength or v.denoiser_strength <= 0:
        dn_note = "no (denoiser_strength 0)"
    elif bias_path and os.path.isfile(bias_path):
        dn_bias = denoiser_np.load_bias(bias_path)
        dn_note = "yes (numpy)"
        print(f"Denoiser bias: {bias_path} (strength {v.denoiser_strength})")
    else:
        dn_note = "no (no bias file)"
        print(f"WARNING: no denoiser bias file ({bias_path}): create it with "
              f"python make_denoiser_bias.py <vocoder checkpoint> {onnx_path}")

n_runs = max(args.runs, 1)
print(f"Synthesizing with ONNX ({n_runs} run{'s' if n_runs > 1 else ''})...")
onnx_runs = []
for _ in range(n_runs):
    t0 = time.perf_counter()
    outputs = dict(zip(output_names, sess.run(None, inputs)))
    t1 = time.perf_counter()
    if vocoder_in_graph:
        wav_len = int(outputs["wav_lengths"][0])
        wav = outputs["wav"][0][:wav_len]
        mel_len = wav_len // HOP_LENGTH
        t2 = t1
        if dn_bias is not None:
            wav = denoiser_np.denoise(wav, dn_bias, v.denoiser_strength)
            t2 = time.perf_counter()
        onnx_runs.append({"model": t1 - t0, "vocoder": None, "denoise": (t2 - t1) if dn_bias is not None else None,
                          "total": t2 - t0, "rss": rss_mb()})
    else:
        mel_len = int(outputs["mel_lengths"][0])
        mel = torch.from_numpy(outputs["mel"][:, :, :mel_len])
        with torch.inference_mode():
            wav = to_waveform(mel, vocoder, denoiser, v.denoiser_strength).numpy()
        t2 = time.perf_counter()
        onnx_runs.append({"model": t1 - t0, "vocoder": t2 - t1, "total": t2 - t0, "rss": rss_mb()})

timing_columns = [("ONNX", {
    "load": onnx_load_secs, "load_note": onnx_load_note, "runs": onnx_runs,
    "audio_secs": len(wav) / SAMPLE_RATE, "model_incl_vocoder": vocoder_in_graph,
    "denoiser": (not vocoder_in_graph) or dn_bias is not None, "denoiser_note": dn_note, "steps": "fixed at export",
})]

result = {
    "input": args.input,
    "input_type": args.input_type,
    "speaking_rate": speaking_rate,
    "temperature": temperature,
    "speaker_id": speaker,
    "phonemes": " ".join(w["phonemes"] for w in tp["words"]),
    "audio": args.name + ".wav",
}
onnx_aligned = None
if "durations" in outputs:
    durations = outputs["durations"][0]
    trimmed = durations[0] == 0  # without trimming, every duration is >= 1 frame
    if v.trim_silence and not trimmed:
        print("WARNING: voice config has trim_silence, but the model was exported without --trim-silence")
    elif trimmed and not v.trim_silence:
        print("NB: model was exported with --trim-silence, but the voice config doesn't use trim_silence")
    onnx_aligned = alignment.align_from_durations(tp, durations, mel_len, v.id2symbol)
    result["tokens"] = alignment.combine(tp["words"], onnx_aligned)
    print("Alignment:")
    print_alignment(result["tokens"])
else:
    print("WARNING: no 'durations' output (export with --with-durations) -- no alignment")
    result["tokens"] = tp["words"]

os.makedirs(args.output_dir, exist_ok=True)
base = os.path.join(args.output_dir, args.name)
write_outputs(base, wav, result, onnx_aligned is not None and len(onnx_aligned) == len(tp["words"]))
print(f"Wrote {base}.wav/.json" + ("/.lab" if os.path.isfile(base + ".lab") else ""))

# --- optional: compare with the PyTorch checkpoint ---
if args.compare:
    import torch
    from matcha.cli import to_waveform
    vt = config.voice_from_config(torch_voice_config)
    print(f"\nLoading PyTorch checkpoint of voice {vt.name} for comparison...")
    if list(vt.symbols) != list(v.symbols):
        sys.exit(f"Symbol sets of {v.name} and {vt.name} differ: phoneme ids wouldn't match")
    if vt.trim_silence != v.trim_silence:
        print(f"NB: trim_silence differs: {v.name}={v.trim_silence}, {vt.name}={vt.trim_silence}")
    t0 = time.perf_counter()
    vt.load_models(model_paths)
    torch_load_secs = time.perf_counter() - t0
    spks = torch.tensor([speaker]) if "spks" in input_names else None

    def torch_synth():
        with torch.inference_mode():
            return vt.matcha_model.synthesise(tp["x"], tp["x_lengths"], n_timesteps=vt.steps, temperature=temperature,
                                              spks=spks, length_scale=speaking_rate, trim_silence=vt.trim_silence)

    print(f"Synthesizing with PyTorch ({n_runs} run{'s' if n_runs > 1 else ''})...")
    torch_runs = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        out_t = torch_synth()
        t1 = time.perf_counter()
        with torch.inference_mode():
            wav_t = to_waveform(out_t["mel"], vt.matcha_vocoder, vt.matcha_denoiser, vt.denoiser_strength).numpy()
        t2 = time.perf_counter()
        torch_runs.append({"model": t1 - t0, "vocoder": t2 - t1, "total": t2 - t0, "rss": rss_mb()})
    sf.write(base + "_torch.wav", wav_t, SAMPLE_RATE, "PCM_24")
    print(f"Wrote {base}_torch.wav")

    timing_columns.append(("PyTorch", {
        "load": torch_load_secs, "load_note": "", "runs": torch_runs,
        "audio_secs": len(wav_t) / SAMPLE_RATE, "model_incl_vocoder": False,
        "denoiser": True, "denoiser_note": "yes (PyTorch, in vocoder time)", "steps": str(vt.steps),
    }))

    if "durations" in outputs:
        print("\n=== Alignment check (same phoneme durations -> same word timings) ===")
        d_t = out_t["durations"][0].numpy()
        d_o = outputs["durations"][0]
        max_diff = float(np.abs(d_t - d_o).max()) if d_t.shape == d_o.shape else None
        print(f"Phoneme durations, max difference PyTorch vs ONNX: {max_diff} frames"
              + ("  OK" if max_diff is not None and max_diff < 1e-3 else "  MISMATCH"))
        torch_aligned = alignment.align(tp, out_t, v.id2symbol)
        same = torch_aligned == onnx_aligned
        print(f"Word alignment PyTorch vs ONNX: {'identical' if same else 'DIFFERENT'}")
        if not same:
            print("  PyTorch:", torch_aligned)
            print("  ONNX:   ", onnx_aligned)

# --- timing summary ---
print_timing_table(timing_columns, n_runs)
print_trend(timing_columns, n_runs)
if len(timing_columns) == 2:
    o = stats(timing_columns[0][1]["runs"], "total")
    t = stats(timing_columns[1][1]["runs"], "total")
    field = "best" if n_runs > 1 else "first"
    label = f"best of {n_runs}" if n_runs > 1 else "single run"
    ratio = t[field] / o[field]
    if ratio >= 1:
        print(f"\n=> Synthesis ({label}): ONNX is {ratio:.2f}x as fast as PyTorch ({(1 - 1 / ratio) * 100:.0f}% less time)")
    else:
        print(f"\n=> Synthesis ({label}): PyTorch is {1 / ratio:.2f}x as fast as ONNX ({(1 - ratio) * 100:.0f}% less time)")
    lo, lt = timing_columns[0][1]["load"], timing_columns[1][1]["load"]
    print(f"=> Loading: {'ONNX' if lo < lt else 'PyTorch'} is faster ({min(lo, lt):.2f} s vs {max(lo, lt):.2f} s)")
    if timing_columns[0][1]["denoiser"] != timing_columns[1][1]["denoiser"]:
        reason = timing_columns[0][1]["denoiser_note"].removeprefix("no (").removesuffix(")")
        print(f"   NB: ONNX ran without the denoiser ({reason}), so it did slightly less work")
