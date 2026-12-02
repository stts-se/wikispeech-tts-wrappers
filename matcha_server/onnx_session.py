"""Open onnxruntime sessions with a cached, pre-optimised graph.

Creating an InferenceSession optimises the graph, which takes several seconds for an exported
Matcha model (all decoder steps and the vocoder are in the graph). The first time a model is
loaded, the optimised graph is saved next to the model (or in cache_dir) as
  <model stem>.<host>.<key>.ortcache.onnx
and later loads open that file with graph optimisation turned off.

The key is a hash of the model's path, size and modification time, the onnxruntime version and
the machine, so a re-exported model, an onnxruntime upgrade or another computer sharing the
model folder gets a new cache file (the fully optimised graph may be specific to the hardware it
was built on). Older cache files for the same model and host are deleted. If the cache can't be
written or read, the model is loaded the normal way.
"""

import glob
import hashlib
import os
import platform
import re
import sys
import time

parentdir = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
sys.path.insert(0, parentdir)
from common import log

CACHE_SUFFIX = ".ortcache.onnx"
PROVIDERS = ["CPUExecutionProvider"]


def _host_tag():
    return re.sub(r"[^A-Za-z0-9_-]", "_", platform.node()) or "host"


def cache_path(model_path, cache_dir=None):
    import onnxruntime as ort
    st = os.stat(model_path)
    key_src = "|".join([os.path.abspath(model_path), str(st.st_size), str(st.st_mtime_ns),
                        ort.__version__, platform.machine(), platform.node()])
    key = hashlib.sha1(key_src.encode("utf-8")).hexdigest()[:12]
    stem = os.path.splitext(os.path.basename(model_path))[0]
    folder = os.path.expandvars(cache_dir) if cache_dir else os.path.dirname(os.path.abspath(model_path))
    return os.path.join(folder, f"{stem}.{_host_tag()}.{key}{CACHE_SUFFIX}")


def _options(threads, level):
    import onnxruntime as ort
    so = ort.SessionOptions()
    if threads:
        so.intra_op_num_threads = threads
    so.graph_optimization_level = level
    return so


def _remove_stale(cache):
    """Remove older cache files for the same model stem and host"""
    folder, name = os.path.split(cache)
    stem_host = name.rsplit(".", 3)[0]  # <stem>.<host>
    for f in glob.glob(os.path.join(folder, f"{glob.escape(stem_host)}.*{CACHE_SUFFIX}")):
        if f != cache:
            try:
                os.remove(f)
                log.info(f"Removed old ONNX graph cache {f}")
            except OSError as e:
                log.warning(f"Couldn't remove old ONNX graph cache {f}: {e}")


def open_session(model_path, threads=0, use_cache=True, cache_dir=None):
    """Returns (session, how), where how is 'cached', 'optimised and cached' or 'no cache'"""
    import onnxruntime as ort
    t0 = time.time()

    if use_cache:
        try:
            cache = cache_path(model_path, cache_dir)
        except OSError as e:
            log.warning(f"ONNX graph cache disabled for {model_path}: {e}")
            use_cache = False

    if use_cache and os.path.isfile(cache):
        try:
            sess = ort.InferenceSession(cache, sess_options=_options(threads, ort.GraphOptimizationLevel.ORT_DISABLE_ALL),
                                        providers=PROVIDERS)
            log.info(f"Loaded ONNX model {model_path} from graph cache {cache} in {time.time() - t0:.2f}s")
            return sess, "cached"
        except Exception as e:
            log.warning(f"Couldn't load ONNX graph cache {cache} ({e}) -- rebuilding it")
            try:
                os.remove(cache)
            except OSError:
                pass

    if use_cache:
        tmp = f"{cache}.tmp{os.getpid()}"
        sess = None
        try:
            os.makedirs(os.path.dirname(cache), exist_ok=True)
            so = _options(threads, ort.GraphOptimizationLevel.ORT_ENABLE_ALL)
            so.optimized_model_filepath = tmp
            sess = ort.InferenceSession(model_path, sess_options=so, providers=PROVIDERS)
            os.replace(tmp, cache)
            log.info(f"Loaded and optimised ONNX model {model_path} in {time.time() - t0:.2f}s, saved graph cache {cache}")
            _remove_stale(cache)
            return sess, "optimised and cached"
        except Exception as e:
            log.warning(f"Couldn't create ONNX graph cache {cache} ({e}) -- loading without cache")
            if os.path.exists(tmp):
                try:
                    os.remove(tmp)
                except OSError:
                    pass
            if sess is not None:  # the session is fine, only saving the cache failed
                return sess, "no cache"

    sess = ort.InferenceSession(model_path, sess_options=_options(threads, ort.GraphOptimizationLevel.ORT_ENABLE_ALL),
                                providers=PROVIDERS)
    log.info(f"Loaded ONNX model {model_path} (no graph cache) in {time.time() - t0:.2f}s")
    return sess, "no cache"
