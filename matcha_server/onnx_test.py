"""Compare three ways of running a Matcha voice, with the server's phonemizer, symbols and alignment:

  1) ckpt      PyTorch checkpoint + separate PyTorch vocoder
  2) onnx_mel  ONNX model without the vocoder (mel output) + separate PyTorch vocoder
  3) onnx_wav  ONNX model with the vocoder in the graph (+ numpy denoiser)

Setups 1 and 2 share one vocoder (loaded once, as in the server), so the memory figures show
what each extra voice costs in each setup. Any subset of the setups can be run.

Each setup is given as a voice in the server config (its model/onnx_model/vocoder are used),
and/or as a path that overrides the voice's model:
  --ckpt_voice / --ckpt          voice with "model" (+ "vocoder") / .ckpt file
  --onnx_mel_voice / --onnx_mel  voice with a mel-only "onnx_model" / .onnx file
  --onnx_wav_voice / --onnx_wav  voice with a vocoder-included "onnx_model" / .onnx file
  --vocoder                      vocoder file for setups 1 and 2 (default: "vocoder" of a given voice)
Phonemizer, symbols, speaking rate, temperature etc. come from the first voice given
(ckpt, then onnx_mel, then onnx_wav); all voices given must have the same symbol set.

Export the two ONNX models (from the matcha_server folder, with the venv active), e.g.:
  python -m matcha.onnx.export ~/.local/share/matcha_tts/sv_vc_female_mart2han.ckpt \\
      ~/.local/share/matcha_tts/sv_vc_female_mart2han_novocod.onnx --n-timesteps 10 --with-durations --trim-silence
  python -m matcha.onnx.export ~/.local/share/matcha_tts/sv_vc_female_mart2han.ckpt \\
      ~/.local/share/matcha_tts/sv_vc_female_mart2han_vocod.onnx --n-timesteps 10 --with-durations --trim-silence \\
      --vocoder-name hifigan_univ_v1 --vocoder-checkpoint-path ~/.local/share/matcha_tts/hifigan_univ_v1
  python make_denoiser_bias.py ~/.local/share/matcha_tts/hifigan_univ_v1 ~/.local/share/matcha_tts/sv_vc_female_mart2han_vocod.onnx

Then:
  python onnx_test.py --config config_latest.json --ckpt_voice sv_vc_m2f \\
      --onnx_mel_voice sv_vc_m2f_onnx_novocod --onnx_wav_voice sv_vc_m2f_onnx_vocod \\
      --input_type mixed --runs 5 "så här skickar man in [[bl°and`ad]] input"

  --runs N   run inference N times per setup; the summary shows the first run, the best and the
             mean, memory after each run, and a trend check (e.g. --runs 20 to look for leaks).

Writes <name>_<setup>.wav/.json/.lab to --output_dir.
Requires onnxruntime (uv pip install onnxruntime); psutil for the memory figures.
"""

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import soundfile as sf
import torch

import config
import tools
import alignment
import onnx_session
import voice as voice_mod
from matcha.cli import load_matcha, to_waveform

SAMPLE_RATE = 22050
HOP_LENGTH = 256
SETUPS = ["ckpt", "onnx_mel", "onnx_wav"]
TITLES = {"ckpt": "1) ckpt + vocoder", "onnx_mel": "2) ONNX mel + vocoder", "onnx_wav": "3) ONNX incl. vocoder"}

try:
    import psutil
    _proc = psutil.Process()
    def rss_mb():
        gc.collect()
        return _proc.memory_info().rss / 2**20
except ImportError:
    def rss_mb():
        return None

parser = argparse.ArgumentParser(description="Compare ckpt / ONNX mel-only / ONNX with vocoder for a Matcha voice")
parser.add_argument("input", type=str, help="Input text")
parser.add_argument("--config", required=True, help="Server json config file (voices, model paths)")
parser.add_argument("--ckpt_voice", default=None, help="Setup 1: voice with a PyTorch checkpoint (\"model\")")
parser.add_argument("--ckpt", default=None, help="Setup 1: .ckpt file (overrides the voice's model)")
parser.add_argument("--onnx_mel_voice", default=None, help="Setup 2: voice with a mel-only onnx_model")
parser.add_argument("--onnx_mel", default=None, help="Setup 2: mel-only .onnx file (overrides the voice's onnx_model)")
parser.add_argument("--onnx_wav_voice", default=None, help="Setup 3: voice with a vocoder-included onnx_model")
parser.add_argument("--onnx_wav", default=None, help="Setup 3: vocoder-included .onnx file (overrides the voice's onnx_model)")
parser.add_argument("--vocoder", default=None, help="Vocoder for setups 1 and 2. Default: \"vocoder\" of a given voice")
parser.add_argument("--input_type", default="text", choices=["text", "phonemes", "mixed"])
parser.add_argument("--speaking_rate", type=float, default=None, help="Default: from voice config")
parser.add_argument("--temperature", type=float, default=None, help="Default: from voice config")
parser.add_argument("--speaker", type=int, default=None, help="Speaker id (multi-speaker models). Default: from voice config")
parser.add_argument("--steps", type=int, default=None,
                    help="Decoder steps for the ckpt (default: from voice config). ONNX steps are fixed at export")
parser.add_argument("--threads", type=int, default=0, help="onnxruntime intra-op threads (0 = onnxruntime default)")
parser.add_argument("--no_cache", action="store_true", help="Don't use/create the optimised ONNX graph cache (see onnx_session.py)")
parser.add_argument("--no_denoiser", action="store_true", help="Run all setups without the denoiser")
parser.add_argument("--runs", type=int, default=1, help="Number of inference runs per setup")
parser.add_argument("--output_dir", default="onnx_test_output")
parser.add_argument("--name", default="onnx_test", help="Base name of output files")
args = parser.parse_args()


# ---------- helpers ----------

def read_config(config_file):
    with open(config_file, encoding="utf-8") as f:
        data = json.load(f)
    return data, list(map(tools.create_path, data["model_paths"]))


def find_voice_config(data, voice_name):
    for vc in data["voices"]:
        if vc["name"] == voice_name:
            return vc
    sys.exit(f"No voice {voice_name} in {args.config}. Voices: {[vc['name'] for vc in data['voices']]}")


def find(name, what):
    path = name if os.path.isfile(os.path.expanduser(name)) else tools.find_file(name, model_paths)
    if path is None:
        sys.exit(f"Couldn't find {what} {name}. Looked in {model_paths}")
    return os.path.expanduser(path)


def stats(runs, key):
    ts = [r[key] for r in runs if r.get(key) is not None]
    if not ts:
        return None
    return {"first": ts[0], "best": min(ts), "mean": sum(ts) / len(ts), "all": ts}


def secs(x):
    return "-" if x is None else f"{x:.3f} s"


def mb(x):
    return "-" if x is None else f"{x:+.0f} MB"


def print_table(columns, n_runs):
    """columns: list of (title, info)"""
    def stat(info, key, field):
        st = stats(info["runs"], key)
        return None if st is None else st[field]

    rows = [("Load model", lambda i: secs(i["load"]) + (f" ({i['load_note']})" if i.get("load_note") else ""))]
    rows.append(("Synthesis, first run", lambda i: secs(stat(i, "total", "first"))))
    if n_runs > 1:
        rows.append((f"Synthesis, best of {n_runs}", lambda i: secs(stat(i, "total", "best"))))
        rows.append((f"Synthesis, mean of {n_runs}", lambda i: secs(stat(i, "total", "mean"))))
    rows += [
        ("  acoustic model (best)", lambda i: "(incl. vocoder)" if i["vocoder_in_graph"] else secs(stat(i, "model", "best"))),
        ("  vocoder (best)", lambda i: "(in ONNX graph)" if i["vocoder_in_graph"] else secs(stat(i, "vocoder", "best"))),
        ("  denoiser", lambda i: i["denoiser_note"] + (f", best {secs(stat(i, 'denoise', 'best'))}" if stat(i, "denoise", "best") is not None else "")),
        ("  decoder steps", lambda i: i["steps"]),
        ("Audio length", lambda i: f"{i['audio_secs']:.2f} s"),
        ("Real-time factor (best)", lambda i: f"{stat(i, 'total', 'best') / i['audio_secs']:.3f}"),
    ]
    if columns[0][1]["load_rss"] is not None:
        rows.append(("Memory: loading the model", lambda i: mb(i["load_rss"])))
        rows.append(("Memory: during the runs", lambda i: mb(i["runs"][-1]["rss"] - i["rss_before_runs"])))
    if n_runs > 1:
        rows.append(("All runs (s)", lambda i: " ".join(f"{t:.2f}" for t in stats(i["runs"], "total")["all"])))
        if columns[0][1]["runs"][0].get("rss") is not None:
            rows.append(("Process memory after each run (MB)", lambda i: " ".join(f"{r['rss']:.0f}" for r in i["runs"])))

    w0 = max(len(r[0]) for r in rows) + 2
    cells = [[fn(info) for _, info in columns] for _, fn in rows]
    widths = [max(len(title), *(len(c[k]) for c in cells)) + 3 for k, (title, _) in enumerate(columns)]
    print("\n=== Timing and memory" + (" (the first run includes one-off warm-up)" if n_runs > 1 else
                                       " (single run: use --runs 5 for a fairer comparison)") + " ===")
    print(" " * w0 + "".join(t.ljust(w) for (t, _), w in zip(columns, widths)))
    for (label, _), row in zip(rows, cells):
        print(label.ljust(w0) + "".join(c.ljust(w) for c, w in zip(row, widths)))
    print("Real-time factor = synthesis time / audio length (below 1 is faster than real time)")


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


# ---------- which setups, which files ----------

cfg_data, model_paths = read_config(args.config)
voice_names = {"ckpt": args.ckpt_voice, "onnx_mel": args.onnx_mel_voice, "onnx_wav": args.onnx_wav_voice}
path_args = {"ckpt": args.ckpt, "onnx_mel": args.onnx_mel, "onnx_wav": args.onnx_wav}
voice_configs = {s: find_voice_config(cfg_data, n) for s, n in voice_names.items() if n}
setups = [s for s in SETUPS if voice_names[s] or path_args[s]]
if not setups:
    sys.exit("Nothing to compare: give at least one of --ckpt_voice/--ckpt, --onnx_mel_voice/--onnx_mel, --onnx_wav_voice/--onnx_wav")
if not voice_configs:
    sys.exit("Give at least one voice (--ckpt_voice, --onnx_mel_voice or --onnx_wav_voice) for the phonemizer and symbols")

base_config = next(voice_configs[s] for s in SETUPS if s in voice_configs)
v = config.voice_from_config(base_config)
for s, vc in voice_configs.items():
    if list(config.voice_from_config(vc).symbols) != list(v.symbols):
        sys.exit(f"Symbol sets of {base_config['name']} and {vc['name']} differ: phoneme ids wouldn't match")

model_files = {}
for s in setups:
    if path_args[s]:
        model_files[s] = find(path_args[s], f"{s} model")
    else:
        key = "model" if s == "ckpt" else "onnx_model"
        if not voice_configs[s].get(key):
            sys.exit(f"Voice {voice_names[s]} has no \"{key}\" (needed for setup {TITLES[s]})")
        model_files[s] = find(voice_configs[s][key], f"{s} model")

vocoder_file = None
if "ckpt" in setups or "onnx_mel" in setups:
    vocoder_name = args.vocoder or next((voice_configs[s].get("vocoder") for s in ["ckpt", "onnx_mel", "onnx_wav"]
                                         if s in voice_configs and voice_configs[s].get("vocoder")), None)
    if not vocoder_name:
        sys.exit("Setups 1 and 2 need a vocoder: give --vocoder or add \"vocoder\" to the voice config")
    vocoder_file = find(vocoder_name, "vocoder")

speaking_rate = tools.get_or_else(args.speaking_rate, v.speaking_rate)
temperature = tools.get_or_else(args.temperature, v.temperature)
speaker = tools.get_or_else(args.speaker, v.speaker)
steps = tools.get_or_else(args.steps, voice_configs.get("ckpt", base_config).get("steps"), v.steps)
use_denoiser = not args.no_denoiser and bool(v.denoiser_strength) and v.denoiser_strength > 0
n_runs = max(args.runs, 1)

print(f"Setups: {', '.join(TITLES[s] for s in setups)}")
for s in setups:
    print(f"  {TITLES[s]}: {model_files[s]}")
if vocoder_file:
    print(f"  shared vocoder: {vocoder_file}")

# ---------- input ----------

v.enabled = True
v.load_phonemizers(model_paths)
tp = v.process_tokens(tools.input2tokens(args.input, args.input_type))
print(f"Input phonemes: {tp['x_phones']}")

# ---------- load everything (memory measured per step) ----------

vocoder = denoiser = None
vocoder_load = vocoder_rss = None
if vocoder_file:
    r0, t0 = rss_mb(), time.perf_counter()
    vocoder, denoiser = voice_mod.get_vocoder(vocoder_file, "cpu")
    vocoder_load = time.perf_counter() - t0
    vocoder_rss = None if r0 is None else rss_mb() - r0
    print(f"Loaded shared vocoder in {vocoder_load:.2f} s" + (f" ({vocoder_rss:+.0f} MB)" if vocoder_rss is not None else ""))

models = {}
loads = {}
for s in setups:
    r0, t0 = rss_mb(), time.perf_counter()
    note = ""
    if s == "ckpt":
        models[s] = load_matcha(model_files[s], Path(model_files[s]), "cpu")
        is_multi = models[s].n_spks > 1
        note = "+ shared vocoder"
    else:
        sess, how = onnx_session.open_session(model_files[s], threads=args.threads, use_cache=not args.no_cache,
                                              cache_dir=voice_configs.get(s, base_config).get("onnx_cache_dir"))
        out_names = [o.name for o in sess.get_outputs()]
        in_names = [i.name for i in sess.get_inputs()]
        if s == "onnx_mel" and "wav" in out_names:
            sys.exit(f"{model_files[s]} has the vocoder in the graph: use it for --onnx_wav, not --onnx_mel")
        if s == "onnx_wav" and "wav" not in out_names:
            sys.exit(f"{model_files[s]} outputs mel (no vocoder in the graph): use it for --onnx_mel, not --onnx_wav")
        if "durations" not in out_names:
            print(f"WARNING: {model_files[s]} has no 'durations' output (export with --with-durations) -- no alignment")
        models[s] = (sess, in_names, out_names)
        is_multi = "spks" in in_names
        note = how + (" + shared vocoder" if s == "onnx_mel" else "")
    if is_multi and speaker is None:
        sys.exit(f"{TITLES[s]} is a multi-speaker model: give --speaker (or set spk in the voice config)")
    loads[s] = {"load": time.perf_counter() - t0, "load_note": note,
                "load_rss": None if r0 is None else rss_mb() - r0, "is_multi": is_multi}

# denoiser for setup 3: numpy version with the bias file, as in the server
dn_bias = None
dn_note_wav = "no (--no_denoiser)" if args.no_denoiser else "no (denoiser_strength 0)"
if "onnx_wav" in setups and use_denoiser:
    import denoiser_np
    vc = voice_configs.get("onnx_wav", base_config)
    if vc.get("onnx_denoiser_bias"):
        bias_path = find(vc["onnx_denoiser_bias"], "denoiser bias")
    else:
        bias_path = str(Path(model_files["onnx_wav"]).with_suffix(".denoiser.npy"))
    if os.path.isfile(bias_path):
        dn_bias = denoiser_np.load_bias(bias_path)
        dn_note_wav = "yes (numpy)"
        print(f"Denoiser bias for setup 3: {bias_path} (strength {v.denoiser_strength})")
    else:
        dn_note_wav = "no (no bias file)"
        print(f"WARNING: no denoiser bias file ({bias_path}): setup 3 runs without denoiser. Create it with "
              f"python make_denoiser_bias.py <vocoder checkpoint> {model_files['onnx_wav']}")
dn_note_torch = "yes (PyTorch, in vocoder time)" if use_denoiser else dn_note_wav


# ---------- synthesis ----------

def torch_vocode(mel):
    with torch.inference_mode():
        return to_waveform(mel, vocoder, denoiser if use_denoiser else None, v.denoiser_strength).numpy()


def run_ckpt():
    model = models["ckpt"]
    spks = torch.tensor([speaker]) if loads["ckpt"]["is_multi"] else None
    t0 = time.perf_counter()
    with torch.inference_mode():
        out = model.synthesise(tp["x"], tp["x_lengths"], n_timesteps=steps, temperature=temperature,
                               spks=spks, length_scale=speaking_rate, trim_silence=v.trim_silence)
    t1 = time.perf_counter()
    wav = torch_vocode(out["mel"])
    t2 = time.perf_counter()
    durations = out["durations"][0].numpy() if out.get("durations") is not None else None
    aligned = alignment.align(tp, out, v.id2symbol)
    return wav, durations, aligned, {"model": t1 - t0, "vocoder": t2 - t1, "total": t2 - t0}


def run_onnx(s):
    sess, in_names, out_names = models[s]
    inputs = {
        "x": tp["x"].cpu().numpy().astype(np.int64),
        "x_lengths": tp["x_lengths"].cpu().numpy().astype(np.int64),
        "scales": np.array([temperature, speaking_rate], dtype=np.float32),
    }
    if "spks" in in_names:
        inputs["spks"] = np.array([speaker], dtype=np.int64)
    t0 = time.perf_counter()
    out = dict(zip(out_names, sess.run(None, inputs)))
    t1 = time.perf_counter()
    timing = {"model": t1 - t0}
    if s == "onnx_wav":
        wav_len = int(out["wav_lengths"][0])
        wav = out["wav"][0][:wav_len]
        mel_len = wav_len // HOP_LENGTH
        t2 = t1
        if dn_bias is not None:
            wav = denoiser_np.denoise(wav, dn_bias, v.denoiser_strength)
            t2 = time.perf_counter()
            timing["denoise"] = t2 - t1
        timing["total"] = t2 - t0
    else:
        mel_len = int(out["mel_lengths"][0])
        wav = torch_vocode(torch.from_numpy(out["mel"][:, :, :mel_len]))
        t2 = time.perf_counter()
        timing.update({"vocoder": t2 - t1, "total": t2 - t0})
    durations = out["durations"][0] if "durations" in out else None
    aligned = alignment.align_from_durations(tp, durations, mel_len, v.id2symbol) if durations is not None else None
    return wav, durations, aligned, timing


os.makedirs(args.output_dir, exist_ok=True)
results = {}
columns = []
for s in setups:
    print(f"\nSynthesizing with {TITLES[s]} ({n_runs} run{'s' if n_runs > 1 else ''})...")
    rss_before = rss_mb()
    runs = []
    for _ in range(n_runs):
        wav, durations, aligned, timing = run_ckpt() if s == "ckpt" else run_onnx(s)
        timing["rss"] = rss_mb()
        runs.append(timing)
    results[s] = {"durations": durations, "aligned": aligned}

    if durations is not None and s != "ckpt":
        trimmed = durations[0] == 0  # without trimming, every duration is >= 1 frame
        if trimmed != bool(v.trim_silence):
            print(f"NB: {TITLES[s]} was exported {'with' if trimmed else 'without'} --trim-silence, "
                  f"but the voice config has trim_silence {v.trim_silence} (used for the ckpt)")

    result = {
        "setup": TITLES[s], "model": model_files[s],
        "input": args.input, "input_type": args.input_type,
        "speaking_rate": speaking_rate, "temperature": temperature, "speaker_id": speaker,
        "phonemes": " ".join(w["phonemes"] for w in tp["words"]),
        "audio": f"{args.name}_{s}.wav",
    }
    if aligned is not None:
        result["tokens"] = alignment.combine([dict(w) for w in tp["words"]], aligned)
    else:
        result["tokens"] = tp["words"]
    base = os.path.join(args.output_dir, f"{args.name}_{s}")
    write_lab = aligned is not None and len(aligned) == len(tp["words"])
    write_outputs(base, wav, result, write_lab)
    print(f"Wrote {base}.wav/.json" + ("/.lab" if write_lab else ""))
    if s == setups[0] and aligned is not None:
        print("Alignment:")
        print_alignment(result["tokens"])

    columns.append((TITLES[s], {
        **loads[s], "runs": runs, "rss_before_runs": rss_before,
        "audio_secs": len(wav) / SAMPLE_RATE, "vocoder_in_graph": s == "onnx_wav",
        "denoiser_note": dn_note_wav if s == "onnx_wav" else dn_note_torch,
        "steps": str(steps) if s == "ckpt" else "fixed at export",
    }))


# ---------- alignment check ----------

with_dur = [s for s in setups if results[s]["durations"] is not None]
if len(with_dur) > 1:
    print("\n=== Alignment check (same phoneme durations -> same word timings) ===")
    ref = with_dur[0]
    d_ref = results[ref]["durations"]
    for s in with_dur[1:]:
        d = results[s]["durations"]
        max_diff = float(np.abs(d_ref - d).max()) if d_ref.shape == d.shape else None
        same = results[ref]["aligned"] == results[s]["aligned"]
        print(f"{TITLES[s]} vs {TITLES[ref]}: phoneme durations max difference {max_diff} frames"
              + ("  OK" if max_diff is not None and max_diff < 1e-3 else "  MISMATCH")
              + f"; word alignment {'identical' if same else 'DIFFERENT'}")
        if not same:
            print(f"  {TITLES[ref]}:", results[ref]["aligned"])
            print(f"  {TITLES[s]}:", results[s]["aligned"])
print("(Audio differs between setups anyway: the decoder starts from random noise)")


# ---------- summary ----------

print_table(columns, n_runs)
if vocoder_file:
    print(f"Shared vocoder (setups 1 and 2, loaded once): {vocoder_load:.2f} s" +
          (f", {vocoder_rss:+.0f} MB" if vocoder_rss is not None else ""))
if columns[0][1]["load_rss"] is not None:
    print("Memory = growth of the whole process (all setups run in one process, in the order shown;\n"
          "         freed memory isn't always returned to the OS, so treat the figures as approximate)")
print_trend(columns, n_runs)

field = "best" if n_runs > 1 else "first"
label = f"best of {n_runs}" if n_runs > 1 else "single run"
times = {title: stats(info["runs"], "total")[field] for title, info in columns}
fastest = min(times, key=times.get)
print(f"\n=> Synthesis ({label}): fastest is {fastest} ({times[fastest]:.3f} s)")
for title, t in times.items():
    if title != fastest:
        print(f"   {title}: {t / times[fastest]:.2f}x the time")
loads_s = {title: info["load"] for title, info in columns}
print("=> Loading: " + ", ".join(f"{t} {x:.2f} s" for t, x in loads_s.items())
      + (f" (+ shared vocoder {vocoder_load:.2f} s once)" if vocoder_file else ""))
if use_denoiser and "onnx_wav" in setups and dn_bias is None:
    print("   NB: setup 3 ran without the denoiser (no bias file), so it did slightly less work")

# memory per voice: what N voices cost in each setup (N voices sharing one vocoder in setups 1 and 2)
if columns[0][1]["load_rss"] is not None:
    print("\n=> Memory per voice (loading + growth during the runs; rough estimate):")
    per_voice = {}
    for s, (title, info) in zip(setups, columns):
        per_voice[s] = info["load_rss"] + (info["runs"][-1]["rss"] - info["rss_before_runs"])
        extra = f" + {vocoder_rss:.0f} MB once for the shared vocoder" if s != "onnx_wav" and vocoder_rss is not None else ""
        print(f"   {title}: {per_voice[s]:.0f} MB per voice{extra}")
    if "onnx_mel" in per_voice and "onnx_wav" in per_voice and vocoder_rss is not None:
        for n in (2, 5, 10):
            mel_total = n * per_voice["onnx_mel"] + vocoder_rss
            wav_total = n * per_voice["onnx_wav"]
            print(f"   {n} voices: ONNX mel + shared vocoder ~{mel_total:.0f} MB, ONNX incl. vocoder ~{wav_total:.0f} MB")
