"""Load/performance test for Matcha voices: many voices loaded, 1..n simultaneous synthesize calls.

Three scenarios, each run in its own fresh Python process so the memory figures don't mix:

  1) ckpt      PyTorch checkpoints + ONE shared PyTorch vocoder
  2) onnx_mel  ONNX models without vocoder (mel output) + ONE shared PyTorch vocoder
  3) onnx_wav  ONNX models, each with its own vocoder in the graph (+ numpy denoiser)

In each scenario, --n_voices voices (default 10) are loaded step by step (--voice_steps, default
1, half and all of them, e.g. 1,5,10). At each step it runs a grid of synthesize calls and measures
throughput, latency, memory and errors:

  voices used    calls spread round-robin over all loaded voices, or all calls to ONE voice
                 (simultaneous calls on the same model)                           (--used all,one)
  concurrency    1, 2, 4, 8, 16 simultaneous calls (--concurrency 1,2,4,8,16). 16 is above the number of
                 voices (so some voices get 2 calls at once) and above the core count of most
                 servers, so queueing and CPU oversubscription show up.
  lock           "server": one global lock around inference, as matcha_server.py does now
                 (calls queue up); "none": truly parallel calls, to find thread-safety problems
                 and see whether dropping the lock would pay off             (--lock, default both)

Each concurrency level is a closed loop: c client threads, each sending its next call as soon as
the previous one returns, until --calls_per_client x c calls are done (at least --min_calls).
Every call is checked: an exception, NaN/inf audio, or an audio length different from the
single-call reference for that model and input (durations are deterministic) counts as an error.

You don't need N different models: the voice(s) given are cycled to make --n_voices voices,
named <voice>_01, <voice>_02, ... Each one is a separate, independently loaded copy of the model
(its own torch model or onnxruntime session), so it uses as much memory and behaves exactly like a
different model of the same size; only the vocoder is shared (scenarios 1 and 2), as in the server.
Copies of the same model give the same output: before the test, every voice synthesizes every
input once, and its phoneme durations and audio length are checked against the first copy of that
model (any difference is reported). --save_audio DIR writes those wavs, one per voice and input,
so you can listen. (The audio itself differs slightly between calls even for one voice: the
decoder starts from random noise.) Inputs are phonemized once before the test: the phonemizer is
not part of the timings.

Example, with the three voices from config_latest.json:
  python bench_voices.py --config config_latest.json --ckpt_voice sv_vc_m2f \\
      --onnx_mel_voice sv_vc_m2f_onnx_novocod --onnx_wav_voice sv_vc_m2f_onnx_vocod \\
      --input_type mixed --csv bench.csv "så här skickar man in [[bl°and`ad]] input" "en mening till"

  --n_voices N             number of voices to load per scenario (default 10)
  --quick                  smaller grid: 1 and N voices, concurrency 1,4,16, server lock only
  --save_audio DIR         write the check wavs: <scenario>_<voice name>_in<k>.wav
  --scenarios ckpt,onnx_mel   run only some scenarios (all list options are comma-separated)
  --threads N              onnxruntime intra-op threads per session (0 = one per core, per session)
  --torch_threads N        torch intra-op threads (default: torch's own, one per core)
  --csv FILE / --json FILE also write all results (one row per test cell) for plotting

See onnx_test.py for how to export the two kinds of ONNX model. Requires onnxruntime; psutil is
used for memory/threads/CPU info if installed (otherwise /proc on Linux).
"""

import argparse
import json
import os
import platform
import statistics
import subprocess
import sys
import tempfile
import threading
import time

SAMPLE_RATE = 22050
SETUPS = ["ckpt", "onnx_mel", "onnx_wav"]
TITLES = {"ckpt": "1) ckpt + shared vocoder", "onnx_mel": "2) ONNX mel + shared vocoder", "onnx_wav": "3) ONNX incl. vocoder"}

def str_list(choices=None):
    def parse(text):
        items = [x.strip() for x in text.split(",") if x.strip()]
        if choices:
            bad = [x for x in items if x not in choices]
            if bad:
                raise argparse.ArgumentTypeError(f"invalid value(s) {bad}, choose from {choices}")
        return items
    return parse


def int_list(text):
    try:
        return [int(x) for x in text.split(",") if x.strip()]
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected comma-separated numbers, got {text!r}")


parser = argparse.ArgumentParser(description="Load test: N Matcha voices, 1..n simultaneous calls; ckpt / ONNX mel / ONNX with vocoder")
parser.add_argument("inputs", nargs="+", help="Input text(s), used in turn by the calls")
parser.add_argument("--config", required=True, help="Server json config file (voices, model paths)")
parser.add_argument("--ckpt_voice", type=str_list(), default=[], help="Scenario 1: voice(s) with a PyTorch checkpoint (comma-separated)")
parser.add_argument("--onnx_mel_voice", type=str_list(), default=[], help="Scenario 2: voice(s) with a mel-only onnx_model (comma-separated)")
parser.add_argument("--onnx_wav_voice", type=str_list(), default=[], help="Scenario 3: voice(s) with a vocoder-included onnx_model (comma-separated)")
parser.add_argument("--vocoder", default=None, help="Vocoder for scenarios 1 and 2. Default: \"vocoder\" of a given voice")
parser.add_argument("--scenarios", type=str_list(SETUPS), default=None, help="Comma-separated, e.g. ckpt,onnx_mel. Default: every scenario with a voice")
parser.add_argument("--n_voices", type=int, default=10,
                    help="Number of voices to load per scenario (default 10). The voice(s) given are cycled: "
                         "one model can be loaded N times as N separate voices")
parser.add_argument("--voice_steps", type=int_list, default=None,
                    help="Numbers of loaded voices to run the tests at (default 1, half and all of --n_voices, e.g. 1,5,10)")
parser.add_argument("--save_audio", default=None, help="Write the check wav of every voice and input to this folder")
parser.add_argument("--concurrency", type=int_list, default=None,
                    help="Simultaneous calls to test (default 1,2,4,8,16)")
parser.add_argument("--used", type=str_list(["all", "one"]), default=["all", "one"],
                    help="Spread calls over all loaded voices and/or send them all to one voice (default all,one)")
parser.add_argument("--lock", choices=["server", "none", "both"], default="both",
                    help="Global inference lock as in matcha_server.py, none, or both (default both)")
parser.add_argument("--calls_per_client", type=int, default=2, help="Calls per client thread in each test cell (default 2)")
parser.add_argument("--min_calls", type=int, default=8, help="Minimum calls per test cell (default 8)")
parser.add_argument("--quick", action="store_true", help="Smaller grid: voice steps 1 and max, concurrency 1 4 16, server lock only")
parser.add_argument("--input_type", default="text", choices=["text", "phonemes", "mixed"])
parser.add_argument("--speaker", type=int, default=None, help="Speaker id (multi-speaker models). Default: from voice config")
parser.add_argument("--threads", type=int, default=0, help="onnxruntime intra-op threads per session (0 = onnxruntime default)")
parser.add_argument("--torch_threads", type=int, default=0, help="torch intra-op threads (0 = torch default)")
parser.add_argument("--no_cache", action="store_true", help="Don't use/create the optimised ONNX graph cache")
parser.add_argument("--no_denoiser", action="store_true", help="Run all scenarios without the denoiser")
parser.add_argument("--json", default=None, help="Write all results to this json file")
parser.add_argument("--csv", default=None, help="Write one row per test cell to this csv file")
parser.add_argument("--_worker", default=None, help=argparse.SUPPRESS)
parser.add_argument("--_out", default=None, help=argparse.SUPPRESS)
args = parser.parse_args()

if args.n_voices < 1:
    parser.error("--n_voices must be at least 1")
if args.voice_steps is None:
    args.voice_steps = [1, (args.n_voices + 1) // 2, args.n_voices]
args.voice_steps = [min(x, args.n_voices) for x in args.voice_steps if x > 0] + [args.n_voices]
if args.quick:  # smaller defaults; options given on the command line still win
    if "--voice_steps" not in " ".join(sys.argv):
        args.voice_steps = [1, args.n_voices]
    if args.concurrency is None:
        args.concurrency = [1, 4, 16]
    if "--lock" not in " ".join(sys.argv):
        args.lock = "server"
if args.concurrency is None:
    args.concurrency = [1, 2, 4, 8, 16]
VOICE_ARGS = {"ckpt": args.ckpt_voice, "onnx_mel": args.onnx_mel_voice, "onnx_wav": args.onnx_wav_voice}
VOICE_STEPS = sorted(set(s for s in args.voice_steps if s > 0))
N_VOICES = VOICE_STEPS[-1]
LOCKS = ["server", "none"] if args.lock == "both" else [args.lock]


# ---------- process helpers (no torch etc. needed) ----------

try:
    import psutil
    _proc = psutil.Process()
    def rss_mb():
        return _proc.memory_info().rss / 2**20
    def n_threads():
        return _proc.num_threads()
except ImportError:
    psutil = None
    def _status(field):
        try:
            with open("/proc/self/status") as f:
                for line in f:
                    if line.startswith(field + ":"):
                        return int(line.split()[1])
        except OSError:
            return None
    def rss_mb():
        kb = _status("VmRSS")
        return None if kb is None else kb / 1024
    def n_threads():
        return _status("Threads")


def mem_now():
    import gc
    gc.collect()
    return rss_mb()


class Sampler:
    """Samples process memory and thread count in the background; keeps the maxima"""
    def __init__(self, interval=0.05):
        self.interval = interval
        self.peak_rss = rss_mb() or 0
        self.peak_threads = n_threads() or 0
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        while not self._stop.wait(self.interval):
            self.peak_rss = max(self.peak_rss, rss_mb() or 0)
            self.peak_threads = max(self.peak_threads, n_threads() or 0)

    def __enter__(self):
        self._t.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._t.join()


def pct(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(p / 100 * (len(xs) - 1))))]


# ======================================================================
# Hardware / software specs
# ======================================================================

def _run(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception:
        return ""


def hardware_specs():
    spec = {"os": f"{platform.system()} {platform.release()}", "machine": platform.machine(),
            "hostname": platform.node(), "python": platform.python_version()}

    # CPU model and features
    cpu = None
    flags = ""
    if os.path.isfile("/proc/cpuinfo"):
        with open("/proc/cpuinfo") as f:
            for line in f:
                if cpu is None and line.lower().startswith(("model name", "hardware", "cpu model")):
                    cpu = line.split(":", 1)[1].strip()
                if not flags and line.startswith(("flags", "Features")):
                    flags = line.split(":", 1)[1]
    elif sys.platform == "darwin":
        cpu = _run(["sysctl", "-n", "machdep.cpu.brand_string"])
    spec["cpu"] = cpu or platform.processor() or "unknown"
    feats = [f for f in ["avx", "avx2", "fma", "avx512f", "avx512_vnni", "amx_tile", "neon", "asimd", "sve"] if f in flags.split()]
    if feats:
        spec["cpu_features"] = " ".join(feats)
    spec["cores_logical"] = os.cpu_count()
    if psutil:
        spec["cores_physical"] = psutil.cpu_count(logical=False)
        freq = psutil.cpu_freq()
        if freq and freq.max:
            spec["cpu_max_mhz"] = round(freq.max)
    if hasattr(os, "sched_getaffinity"):
        spec["cores_available_to_process"] = len(os.sched_getaffinity(0))

    # memory
    if psutil:
        vm = psutil.virtual_memory()
        spec["ram_total_gb"] = round(vm.total / 2**30, 1)
        spec["ram_available_gb"] = round(vm.available / 2**30, 1)
        sw = psutil.swap_memory()
        spec["swap_total_gb"] = round(sw.total / 2**30, 1)
    elif os.path.isfile("/proc/meminfo"):
        with open("/proc/meminfo") as f:
            mi = {l.split(":")[0]: int(l.split()[1]) for l in f if l.split(":")[0] in ("MemTotal", "MemAvailable", "SwapTotal")}
        spec["ram_total_gb"] = round(mi.get("MemTotal", 0) / 2**20, 1)
        spec["ram_available_gb"] = round(mi.get("MemAvailable", 0) / 2**20, 1)
        spec["swap_total_gb"] = round(mi.get("SwapTotal", 0) / 2**20, 1)
    # container memory limit (cgroup v2 / v1)
    for p in ["/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"]:
        try:
            with open(p) as f:
                v = f.read().strip()
            if v.isdigit() and int(v) < 2**60:
                spec["container_memory_limit_gb"] = round(int(v) / 2**30, 1)
            break
        except OSError:
            pass
    # CPU quota (containers)
    try:
        with open("/sys/fs/cgroup/cpu.max") as f:
            q, period = f.read().split()
        if q != "max":
            spec["container_cpu_quota"] = round(int(q) / int(period), 2)
    except (OSError, ValueError):
        pass

    # GPU, libraries
    try:
        import torch
        spec["torch"] = torch.__version__
        spec["torch_threads"] = torch.get_num_threads()
        if torch.cuda.is_available():
            spec["gpu"] = ", ".join(torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count()))
        elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            spec["gpu"] = "Apple MPS available"
    except ImportError:
        pass
    if "gpu" not in spec:
        smi = _run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"])
        spec["gpu"] = smi.replace("\n", "; ") if smi else "none found"
    spec["gpu_used_by_test"] = "no (all scenarios run on CPU)"
    try:
        import onnxruntime as ort
        spec["onnxruntime"] = ort.__version__
        spec["onnxruntime_providers"] = ", ".join(ort.get_available_providers())
    except ImportError:
        pass
    try:
        import numpy
        spec["numpy"] = numpy.__version__
    except ImportError:
        pass
    if psutil:
        spec["load_average_at_start"] = " ".join(f"{x:.2f}" for x in os.getloadavg()) if hasattr(os, "getloadavg") else "-"
    return spec


# ======================================================================
# Worker: one scenario in a fresh process
# ======================================================================

def worker(setup, out_path):
    res = {"setup": setup, "rss_start": rss_mb()}
    t0 = time.perf_counter()
    import numpy as np
    import onnxruntime  # noqa: F401  (imported here so its memory is part of the baseline)
    import torch
    import config
    import tools
    import onnx_session
    import voice as voice_mod
    from matcha.cli import load_matcha, to_waveform
    res["import_secs"] = time.perf_counter() - t0
    if args.torch_threads:
        torch.set_num_threads(args.torch_threads)
    res["torch_threads"] = torch.get_num_threads()

    with open(args.config, encoding="utf-8") as f:
        cfg = json.load(f)
    model_paths = list(map(tools.create_path, cfg["model_paths"]))
    by_name = {vc["name"]: vc for vc in cfg["voices"]}

    def find(name, what):
        p = os.path.expanduser(name)
        if os.path.isfile(p):
            return p
        p = tools.find_file(name, model_paths)
        if p is None:
            raise SystemExit(f"Couldn't find {what} {name}. Looked in {model_paths}")
        return os.path.expanduser(p)

    names = VOICE_ARGS[setup]
    for n in names:
        if n not in by_name:
            raise SystemExit(f"No voice {n} in {args.config}")
    vcs = [by_name[n] for n in names]
    key = "model" if setup == "ckpt" else "onnx_model"
    files = []
    for vc in vcs:
        if not vc.get(key):
            raise SystemExit(f"Voice {vc['name']} has no \"{key}\" (needed for scenario {TITLES[setup]})")
        files.append(find(vc[key], f"{setup} model"))

    # phonemizer, symbols and settings from the first voice; all voices must share the symbol set
    v = config.voice_from_config(vcs[0])
    for vc in vcs[1:]:
        if list(config.voice_from_config(vc).symbols) != list(v.symbols):
            raise SystemExit(f"Symbol sets of {vcs[0]['name']} and {vc['name']} differ")
    v.enabled = True
    v.load_phonemizers(model_paths)
    tps = [v.process_tokens(tools.input2tokens(text, args.input_type)) for text in args.inputs]
    speaker = tools.get_or_else(args.speaker, v.speaker)
    use_denoiser = not args.no_denoiser and bool(v.denoiser_strength) and v.denoiser_strength > 0
    res["rss_baseline"] = mem_now()  # imports + phonemizer, before any TTS model

    # shared vocoder (scenarios 1 and 2)
    vocoder = denoiser = None
    if setup != "onnx_wav":
        vname = args.vocoder or next((vc.get("vocoder") for vc in vcs if vc.get("vocoder")), None)
        if vname is None:  # e.g. a mel-only ONNX voice without "vocoder": take it from another scenario's voice
            vname = next((by_name[n]["vocoder"] for s in SETUPS for n in VOICE_ARGS[s]
                          if by_name.get(n, {}).get("vocoder")), None)
        if vname is None:
            raise SystemExit(f"Scenario {TITLES[setup]} needs a vocoder: give --vocoder or add \"vocoder\" to the voice config")
        vfile = find(vname, "vocoder")
        t0 = time.perf_counter()
        vocoder, denoiser = voice_mod.get_vocoder(vfile, "cpu")
        res["vocoder"] = vfile
        res["vocoder_load_secs"] = time.perf_counter() - t0
        res["vocoder_rss"] = mem_now() - res["rss_baseline"]

    # numpy denoiser for scenario 3: one bias per model file
    dn_bias = {}
    res["denoiser"] = "PyTorch (shared)" if use_denoiser else "off"
    if setup == "onnx_wav" and use_denoiser:
        import denoiser_np
        for vc, f in zip(vcs, files):
            bias_path = find(vc["onnx_denoiser_bias"], "denoiser bias") if vc.get("onnx_denoiser_bias") \
                else os.path.splitext(f)[0] + ".denoiser.npy"
            if os.path.isfile(bias_path):
                dn_bias[f] = denoiser_np.load_bias(bias_path)
        res["denoiser"] = "numpy" if len(dn_bias) == len(set(files)) else \
            ("numpy, some voices without (no bias file)" if dn_bias else "off (no bias file)")

    voices = []

    def load_voice(i):
        f = files[i % len(files)]
        name = f"{vcs[i % len(vcs)]['name']}_{i + 1:02d}"
        t0 = time.perf_counter()
        how = ""
        if setup == "ckpt":
            model = load_matcha(f, f, "cpu")
            vo = {"name": name, "file": f, "model": model, "multi": model.n_spks > 1}
        else:
            sess, how = onnx_session.open_session(f, threads=args.threads, use_cache=not args.no_cache,
                                                  cache_dir=vcs[i % len(vcs)].get("onnx_cache_dir"))
            out_names = [x.name for x in sess.get_outputs()]
            if setup == "onnx_mel" and "wav" in out_names:
                raise SystemExit(f"{f} has the vocoder in the graph: it belongs to --onnx_wav_voice")
            if setup == "onnx_wav" and "wav" not in out_names:
                raise SystemExit(f"{f} outputs mel (no vocoder in the graph): it belongs to --onnx_mel_voice")
            in_names = [x.name for x in sess.get_inputs()]
            vo = {"name": name, "file": f, "sess": sess, "in": in_names, "out": out_names, "multi": "spks" in in_names}
        if vo["multi"] and speaker is None:
            raise SystemExit(f"{f} is a multi-speaker model: give --speaker (or set spk in the voice config)")
        voices.append(vo)
        return time.perf_counter() - t0, how

    def synth(i, k, detail=False):
        """Synthesize input k with voice i. Returns (n_samples, finite), or with detail=True
        (n_samples, finite, wav, durations)"""
        vo, tp = voices[i], tps[k]
        if setup == "ckpt":
            spks = torch.tensor([speaker]) if vo["multi"] else None
            with torch.inference_mode():
                out = vo["model"].synthesise(tp["x"], tp["x_lengths"], n_timesteps=v.steps, temperature=v.temperature,
                                             spks=spks, length_scale=v.speaking_rate, trim_silence=v.trim_silence)
                wav = to_waveform(out["mel"], vocoder, denoiser if use_denoiser else None, v.denoiser_strength).numpy()
            dur = out.get("durations")
            dur = None if dur is None else np.asarray(dur[0])
        else:
            inputs = {"x": tp["x"].cpu().numpy().astype(np.int64),
                      "x_lengths": tp["x_lengths"].cpu().numpy().astype(np.int64),
                      "scales": np.array([v.temperature, v.speaking_rate], dtype=np.float32)}
            if vo["multi"]:
                inputs["spks"] = np.array([speaker], dtype=np.int64)
            out = dict(zip(vo["out"], vo["sess"].run(None, inputs)))
            dur = np.asarray(out["durations"][0]) if "durations" in out else None
            if setup == "onnx_wav":
                wav = out["wav"][0][:int(out["wav_lengths"][0])]
                bias = dn_bias.get(vo["file"])
                if bias is not None:
                    wav = denoiser_np.denoise(wav, bias, v.denoiser_strength)
            else:
                mel_len = int(out["mel_lengths"][0])
                with torch.inference_mode():
                    wav = to_waveform(torch.from_numpy(out["mel"][:, :, :mel_len]), vocoder,
                                      denoiser if use_denoiser else None, v.denoiser_strength).numpy()
        if detail:
            return len(wav), bool(np.isfinite(wav).all()), wav, dur
        return len(wav), bool(np.isfinite(wav).all())

    reference = {}      # (model file, input index) -> n_samples of the first copy, single call
    ref_durations = {}  # (model file, input index) -> phoneme durations of the first copy
    res["voice_check"] = []
    if args.save_audio:
        os.makedirs(args.save_audio, exist_ok=True)

    def warm_up(i):
        """First calls to a new voice, one at a time: first-request latency, and a check that this
        voice gives the same durations and audio length as the first copy of the same model"""
        times = []
        vo = voices[i]
        problems = []
        for k in range(len(tps)):
            t0 = time.perf_counter()
            n, finite, wav, dur = synth(i, k, detail=True)
            times.append(time.perf_counter() - t0)
            key = (vo["file"], k)
            ref = reference.setdefault(key, n)
            ref_dur = ref_durations.setdefault(key, dur)
            if not finite:
                problems.append(f"input {k + 1}: NaN/inf in audio")
            if n != ref:
                problems.append(f"input {k + 1}: {n} samples, first copy {ref}")
            if dur is not None and ref_dur is not None and (dur.shape != ref_dur.shape or not np.allclose(dur, ref_dur)):
                problems.append(f"input {k + 1}: phoneme durations differ from the first copy")
            if args.save_audio:
                import soundfile as sf
                sf.write(os.path.join(args.save_audio, f"{setup}_{vo['name']}_in{k + 1}.wav"), wav, SAMPLE_RATE, "PCM_24")
        res["voice_check"].append({"name": vo["name"], "file": vo["file"], "ok": not problems, "problems": problems})
        if problems:
            print(f"[{setup}] WARNING: voice {vo['name']}: " + "; ".join(problems), flush=True)
        return times

    lock = threading.Lock()

    def run_cell(n_loaded, used, lock_mode, conc):
        used_voices = list(range(n_loaded)) if used == "all" else [0]
        n_calls = max(args.min_calls, args.calls_per_client * conc)
        jobs = [(used_voices[j % len(used_voices)], j % len(tps)) for j in range(n_calls)]
        job_iter = iter(jobs)
        job_lock = threading.Lock()
        lat, wait, audio, errors = [], [], [], []
        rec_lock = threading.Lock()

        def client():
            while True:
                with job_lock:
                    job = next(job_iter, None)
                if job is None:
                    return
                i, k = job
                t0 = time.perf_counter()
                try:
                    if lock_mode == "server":
                        with lock:
                            t1 = time.perf_counter()
                            n, finite = synth(i, k)
                    else:
                        t1 = t0
                        n, finite = synth(i, k)
                    err = None
                    if not finite:
                        err = "NaN/inf in audio"
                    elif n != reference[(voices[i]["file"], k)]:
                        err = f"wrong length {n} (expected {reference[(voices[i]['file'], k)]})"
                except Exception as e:  # noqa: BLE001 -- any failure is a finding
                    err, n, t1 = f"{type(e).__name__}: {e}"[:200], 0, t0
                t2 = time.perf_counter()
                with rec_lock:
                    lat.append(t2 - t0)
                    wait.append(t1 - t0)
                    audio.append(n / SAMPLE_RATE)
                    if err:
                        errors.append(err)

        cpu0 = os.times()
        with Sampler() as smp:
            t_start = time.perf_counter()
            ths = [threading.Thread(target=client) for _ in range(conc)]
            for t in ths:
                t.start()
            for t in ths:
                t.join()
            wall = time.perf_counter() - t_start
        cpu1 = os.times()
        cpu_secs = (cpu1.user - cpu0.user) + (cpu1.system - cpu0.system)
        ok = len(lat) - len(errors)
        cell = {
            "voices_loaded": n_loaded, "voices_used": len(used_voices), "lock": lock_mode, "concurrency": conc,
            "calls": len(lat), "errors": len(errors), "error_examples": sorted(set(errors))[:5],
            "wall_secs": wall, "calls_per_sec": len(lat) / wall, "calls_per_min": len(lat) / wall * 60,
            "ok_calls_per_sec": ok / wall,
            "audio_secs_per_sec": sum(audio) / wall,
            "latency_mean": statistics.mean(lat), "latency_p50": pct(lat, 50), "latency_p90": pct(lat, 90),
            "latency_max": max(lat), "lock_wait_mean": statistics.mean(wait),
            "rtf_mean": statistics.mean(l / a for l, a in zip(lat, audio) if a > 0) if any(audio) else None,
            "cpu_utilisation": cpu_secs / wall / (os.cpu_count() or 1),  # share of all cores used
            "peak_rss": smp.peak_rss, "peak_threads": smp.peak_threads,
        }
        flag = f"  ERRORS: {cell['errors']} ({cell['error_examples'][0]})" if errors else ""
        print(f"[{setup}] loaded {n_loaded:>2} used {cell['voices_used']:>2} lock {lock_mode:<6} conc {conc:>2}: "
              f"{cell['calls_per_sec']:6.2f} calls/s, latency mean {cell['latency_mean']:.2f} s p90 {cell['latency_p90']:.2f} s, "
              f"peak {cell['peak_rss']:.0f} MB, {cell['peak_threads']} threads{flag}", flush=True)
        return cell

    # --- load step by step and run the grid at each step ---
    res["load_steps"] = []
    res["cells"] = []
    res["first_request_secs"] = []
    res["voice_load_secs"] = []
    rss_before_voices = mem_now()
    for step in VOICE_STEPS:
        while len(voices) < step:
            secs, how = load_voice(len(voices))
            res["voice_load_secs"].append(secs)
            res["first_request_secs"] += warm_up(len(voices) - 1)
            print(f"[{setup}] voice {len(voices)}/{N_VOICES} {voices[-1]['name']} ({os.path.basename(voices[-1]['file'])}) "
                  f"loaded in {secs:.2f} s {how} -- process {rss_mb():.0f} MB",
                  flush=True)
        rss = mem_now()
        res["load_steps"].append({"voices_loaded": step, "rss": rss, "voices_rss": rss - rss_before_voices,
                                  "threads": n_threads(), "load_secs_total": sum(res["voice_load_secs"])})
        for used in args.used:
            if used == "one" and step == 1 and "all" in args.used:
                continue  # same as "all" with one voice
            for lock_mode in LOCKS:
                for conc in args.concurrency:
                    res["cells"].append(run_cell(step, used, lock_mode, conc))
    res["rss_end"] = mem_now()

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)


# ======================================================================
# Parent: specs, one subprocess per scenario, report
# ======================================================================

def run_scenarios():
    setups = args.scenarios or [s for s in SETUPS if VOICE_ARGS[s]]
    missing = [s for s in setups if not VOICE_ARGS[s]]
    if missing:
        sys.exit(f"No voice given for scenario(s) {missing}: use --{missing[0]}_voice")
    if not setups:
        sys.exit("Give at least one of --ckpt_voice, --onnx_mel_voice, --onnx_wav_voice")

    specs = hardware_specs()
    print_specs(specs)
    n_cells = len(VOICE_STEPS) * len(args.used) * len(LOCKS) * len(args.concurrency)
    print(f"\nGrid per scenario: voices loaded {VOICE_STEPS} x used {args.used} x lock {LOCKS} x "
          f"concurrency {args.concurrency} (~{n_cells} test cells)")

    results = {}
    for s in setups:
        print(f"\n##### {TITLES[s]}: up to {N_VOICES} voices from {VOICE_ARGS[s]} (fresh process) #####", flush=True)
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tmp:
            out_path = tmp.name
        cmd = [sys.executable, os.path.abspath(__file__)] + sys.argv[1:] + ["--_worker", s, "--_out", out_path]
        t0 = time.perf_counter()
        proc = subprocess.run(cmd, cwd=os.path.dirname(os.path.abspath(__file__)))
        wall = time.perf_counter() - t0
        if proc.returncode != 0 or os.path.getsize(out_path) == 0:
            print(f"!!! Scenario {TITLES[s]} failed (exit code {proc.returncode}) -- skipped")
            os.remove(out_path)
            continue
        with open(out_path, encoding="utf-8") as f:
            results[s] = json.load(f)
        results[s]["wall_secs"] = wall
        os.remove(out_path)

    if not results:
        sys.exit("No scenario finished")
    print_specs(specs)
    report(results)
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump({"hardware": specs, "args": {k: v for k, v in vars(args).items() if not k.startswith("_")},
                       "results": results}, f, ensure_ascii=False, indent=2)
        print(f"\nWrote {args.json}")
    if args.csv:
        write_csv(results, specs)
        print(f"Wrote {args.csv}")


def print_specs(specs):
    print("\n=== Hardware and software ===")
    w = max(len(k) for k in specs) + 2
    for k, v in specs.items():
        print(f"  {k.replace('_', ' ').ljust(w)}{v}")


def write_csv(results, specs):
    import csv
    cols = ["scenario", "voices_loaded", "voices_used", "lock", "concurrency", "calls", "errors",
            "calls_per_sec", "calls_per_min", "ok_calls_per_sec", "audio_secs_per_sec", "latency_mean", "latency_p50",
            "latency_p90", "latency_max", "lock_wait_mean", "rtf_mean", "cpu_utilisation", "peak_rss", "peak_threads",
            "error_examples", "cpu", "cores_logical", "ram_total_gb", "hostname"]
    with open(args.csv, "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(cols)
        for s, r in results.items():
            for c in r["cells"]:
                row = {**c, "scenario": s, "error_examples": " | ".join(c["error_examples"]), **specs}
                wr.writerow([row.get(k, "") if not isinstance(row.get(k), float) else f"{row[k]:.4f}" for k in cols])


def table(header, rows):
    widths = [max(len(str(h)), *(len(str(r[i])) for r in rows)) + 2 for i, h in enumerate(header)]
    print("".join(str(h).rjust(w) if i else str(h).ljust(w) for i, (h, w) in enumerate(zip(header, widths))))
    for r in rows:
        print("".join(str(c).rjust(w) if i else str(c).ljust(w) for i, (c, w) in enumerate(zip(r, widths))))


def report(results):
    setups = list(results)
    print(f"\n=== Inputs: {len(args.inputs)}; calls per cell: max({args.min_calls}, {args.calls_per_client} x concurrency) ===")

    print("\n=== Loading and memory (process RSS, one fresh process per scenario) ===")
    rows = []
    for s in setups:
        r = results[s]
        voc = f"{r['vocoder_rss']:.0f} MB / {r['vocoder_load_secs']:.1f} s" if "vocoder_rss" in r else "(in each model)"
        for st in r["load_steps"]:
            rows.append([TITLES[s], st["voices_loaded"], f"{r['rss_baseline']:.0f}", voc, f"{st['voices_rss']:.0f}",
                         f"{st['voices_rss'] / st['voices_loaded']:.0f}", f"{st['rss']:.0f}", f"{st['load_secs_total']:.1f}",
                         st["threads"]])
    table(["scenario", "voices loaded", "baseline MB", "shared vocoder", "voices MB", "MB/voice", "process MB",
           "load s (total)", "threads"], rows)
    print("baseline = imports + phonemizer. NB: freed memory isn't always returned to the OS: figures are approximate.")
    for s in setups:
        vc = results[s]["voice_check"]
        by_file = {}
        for x in vc:
            by_file.setdefault(os.path.basename(x["file"]), []).append(x["name"])
        loaded = "; ".join(f"{', '.join(ns)} = copies of {f}" if len(ns) > 1 else f"{ns[0]} = {f}" for f, ns in by_file.items())
        bad = [x for x in vc if not x["ok"]]
        check = "all give the same durations and audio length as the first copy" if not bad else \
            f"!! {len(bad)} voice(s) differ from the first copy, e.g. {bad[0]['name']}: {bad[0]['problems'][0]}"
        print(f"{TITLES[s]}: {len(vc)} voices loaded: {loaded}\n   check: {check}")
    for s in setups:
        fr = results[s]["first_request_secs"]
        print(f"First call to each new voice, {TITLES[s]}: mean {statistics.mean(fr):.2f} s, max {max(fr):.2f} s "
              f"(includes warm-up; torch threads {results[s]['torch_threads']})")

    print("\n=== Synthesize calls: throughput and latency ===")
    rows = []
    for s in setups:
        for c in results[s]["cells"]:
            rows.append([TITLES[s], c["voices_loaded"], c["voices_used"], c["lock"], c["concurrency"], c["calls"],
                         f"{c['calls_per_sec']:.2f}", f"{c['calls_per_min']:.0f}", f"{c['audio_secs_per_sec']:.1f}",
                         f"{c['latency_mean']:.2f}", f"{c['latency_p90']:.2f}", f"{c['latency_max']:.2f}",
                         f"{c['lock_wait_mean']:.2f}", f"{c['cpu_utilisation'] * 100:.0f}%",
                         f"{c['peak_rss']:.0f}", c["peak_threads"], c["errors"] or ""])
    table(["scenario", "loaded", "used", "lock", "conc", "calls", "calls/s", "calls/min", "audio s/s", "lat mean",
           "lat p90", "lat max", "lock wait", "CPU", "peak MB", "threads", "errors"], rows)
    print("loaded/used = voices loaded / voices the calls went to; conc = simultaneous calls; audio s/s = seconds of\n"
          "audio produced per second; latency in seconds (includes waiting for the lock); CPU = share of all cores.")

    # --- findings ---
    print("\n=== Findings ===")
    for s in setups:
        cells = results[s]["cells"]
        errs = [c for c in cells if c["errors"]]
        if errs:
            print(f"!! {TITLES[s]}: errors in {len(errs)} test cell(s), e.g. loaded {errs[0]['voices_loaded']}, "
                  f"used {errs[0]['voices_used']}, lock {errs[0]['lock']}, conc {errs[0]['concurrency']}: "
                  f"{errs[0]['error_examples'][0]}")
        else:
            print(f"OK {TITLES[s]}: no errors, NaNs or wrong audio lengths in any test cell")
        top = [c for c in cells if c["voices_loaded"] == N_VOICES]
        for lock_mode in LOCKS:
            for used in sorted({c["voices_used"] for c in top}, reverse=True):
                series = sorted((c for c in top if c["lock"] == lock_mode and c["voices_used"] == used),
                                key=lambda c: c["concurrency"])
                if not series:
                    continue
                best = max(series, key=lambda c: c["ok_calls_per_sec"])
                sat = series[0]
                for prev, cur in zip(series, series[1:]):
                    if cur["ok_calls_per_sec"] < prev["ok_calls_per_sec"] * 1.1:
                        break
                    sat = cur
                else:
                    sat = series[-1]
                print(f"   {N_VOICES} loaded, {used} used, lock {lock_mode}: best {best['ok_calls_per_sec']:.2f} calls/s "
                      f"at {best['concurrency']} simultaneous; throughput stops growing (<10%) after {sat['concurrency']}; "
                      f"p90 latency {series[0]['latency_p90']:.2f} s at 1 -> {series[-1]['latency_p90']:.2f} s at "
                      f"{series[-1]['concurrency']}")
        # does loading more voices slow down calls?
        base = [c for c in cells if c["voices_loaded"] == VOICE_STEPS[0] and c["concurrency"] == 1 and c["lock"] == LOCKS[0]]
        last = [c for c in cells if c["voices_loaded"] == N_VOICES and c["concurrency"] == 1 and c["lock"] == LOCKS[0]
                and c["voices_used"] == N_VOICES]
        if base and last and N_VOICES > VOICE_STEPS[0]:
            ch = (last[0]["latency_mean"] / base[0]["latency_mean"] - 1) * 100
            print(f"   single-call latency with {VOICE_STEPS[0]} vs {N_VOICES} voices loaded: "
                  f"{base[0]['latency_mean']:.2f} s -> {last[0]['latency_mean']:.2f} s ({ch:+.0f}%)")

    # cross-scenario: throughput at the top of the grid
    if len(setups) > 1:
        print(f"\nAt {N_VOICES} voices loaded, all used, lock {LOCKS[-1]}:")
        for conc in args.concurrency:
            parts = []
            for s in setups:
                c = next((c for c in results[s]["cells"] if c["voices_loaded"] == N_VOICES and c["voices_used"] == N_VOICES
                          and c["lock"] == LOCKS[-1] and c["concurrency"] == conc), None)
                if c:
                    parts.append(f"{TITLES[s]} {c['ok_calls_per_sec']:.2f}/s")
            print(f"   {conc:>2} simultaneous: " + ", ".join(parts))
        mem = {s: results[s]["load_steps"][-1]["rss"] for s in setups}
        print("   process memory with all voices loaded: " + ", ".join(f"{TITLES[s]} {m:.0f} MB" for s, m in mem.items()))
    if args.threads == 0 and any(s != "ckpt" for s in setups):
        print("NB: with --threads 0 every ONNX session has its own pool of one thread per core (see 'threads'), and torch\n"
              "    uses one thread per core per call: parallel calls oversubscribe the CPU. Try --threads 2 --torch_threads 2.")


if args._worker:
    worker(args._worker, args._out)
else:
    run_scenarios()
