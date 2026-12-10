import sys
import os
import time
#import re
from pathlib import Path
import json

# Imports from this repo
import tools
parentdir = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
sys.path.insert(0, parentdir)
from common import log

log.configure("matcha","python","debug")
log.debug("Starting Matcha imports...")
from matcha.utils.utils import intersperse
from matcha.cli import to_waveform, save_to_folder, load_matcha, load_vocoder
import torch
import numpy as np
import soundfile as sf
import alignment
log.debug("    ... Matcha imports completed")

from collections import OrderedDict
from dataclasses import dataclass, asdict

# Vocoders are shared between voices: (real path, device) -> (vocoder, denoiser).
# Voices are loaded under load_lock and inference runs under inference_lock (matcha_server.py),
# and neither the vocoder nor the denoiser keeps state between calls, so one copy is enough.
_VOCODER_CACHE = {}

def get_vocoder(vocoder_path, device):
    key = (os.path.realpath(vocoder_path), str(device))
    if key in _VOCODER_CACHE:
        log.info(f"Reusing loaded vocoder {vocoder_path} ({device})")
    else:
        # the file name must be the vocoder name (hifigan_univ_v1 or hifigan_T2_v1), as before
        _VOCODER_CACHE[key] = load_vocoder(os.path.basename(vocoder_path), vocoder_path, device)
    return _VOCODER_CACHE[key]

@dataclass
class Voice:
    name: str
    enabled: bool
    config: object

    model: str
    vocoder: str

    steps: int
    temperature: float
    denoiser_strength: float
    device: str

    speaking_rate: float
    speaker: object
    symbols: str
    trim_silence: bool
    
    phonemizers: list
    selected_phonemizer_index: int


    def __post_init__(self):
        self.SPACE_ID = self.symbols.index(" ")

        # Mappings from symbol to numeric ID and vice versa:
        self.symbol2id = {s: i for i, s in enumerate(self.symbols)}
        self.id2symbol = {i: s for i, s in enumerate(self.symbols)}

        self.loaded = False
        self.matcha_model = None
        self.matcha_vocoder = None
        self.matcha_denoiser = None
        self.onnx_session = None # set if the voice config has "onnx_model"
        self.onnx_input_names = []
        self.onnx_output_names = []
        self.onnx_denoiser_bias = None # numpy denoiser bias, for ONNX models with the vocoder in the graph
        self.onnx_denoiser_bias_path = None
        self._trim_warning_logged = False

    def __str__(self):
        dict = asdict(self)
        return f"{dict}"

    def as_json(self):
        phner = None
        if self.selected_phonemizer() is not None:
            phner = self.selected_phonemizer().name
        obj = {
            "name": self.name,
            "enabled": self.enabled,
            "loaded": self.loaded,
            "engine": "onnx" if self.onnx_session is not None else "torch",
            "onnx_denoiser_bias": self.onnx_denoiser_bias_path,
            "model": self.model,
            "vocoder": self. vocoder,
            "steps": self.steps,
            "temperature": self.temperature,
            "denoiser_strength": self.denoiser_strength,
            "device": self.device,

            "speaking_rate": self.speaking_rate,
            "speaker": self.speaker,
            "symbols": "".join(self.symbols),
            "trim_silence": self.trim_silence,

            "phonemizers": list(map(lambda p: p.as_json(), self.phonemizers)),
            "selected_phonemizer": phner
        }
        return obj

    def load(self, model_paths):
        if not self.enabled:
            log.error(f"Cannot load voice {self.name} (voice not enabled)")
            return
        self.load_phonemizers(model_paths)
        self.load_models(model_paths)
        self.loaded=True
        log.debug(f"Loaded voice {json.dumps(self.as_json(), indent=4)}")

    def load_phonemizers(self, model_paths):
        phonemizers = []
        defaultPhnIndex = 0
        batch_size = self.config.get('batch_size', 8)
        for i, phizer in enumerate(self.config['phonemizers']):
            if phizer.get('enabled', True):
                if phizer.get('default', False):
                    defaultPhnIndex = i
                if phizer['type'] == "deep_phonemizer":
                    model_path = tools.find_file(phizer['model'], model_paths)
                    if model_path is None:
                        raise Exception(f"Couldn't find model {phizer['model']} for {phizer['name']}. Looked in {model_paths}")
                    phonemizers.append(Phonemizer(phizer['name'], phizer['type'], phizer['lang'], model_path,
                                                  batch_size=phizer.get('batch_size', batch_size)))
                elif phizer['type'] == "espeak":
                    phonemizers.append(Phonemizer(phizer['name'], phizer['type'], phizer['lang']))
                else:
                    raise Exception(f"Unknown phonemizer type {phizer['type']} for {phizer['name']}")

        if len(phonemizers) == 0:
            raise Exception(f"Couldn't find phonemizer for voice '{self.config['name']}'")

        self.phonemizers=phonemizers
        self.selected_phonemizer_index=defaultPhnIndex

    def load_models(self, model_paths):
        if self.config.get('onnx_model'):
            self.load_onnx_model(model_paths)
            return
        self.model=tools.find_file(self.config['model'], model_paths)
        if self.model is None:
            raise Exception(f"Couldn't find model {self.config['model']} for voice {self.name}. Looked in {model_paths}")
        self.vocoder=tools.find_file(self.config['vocoder'], model_paths)
        if self.vocoder is None:
            raise Exception(f"Couldn't find vocoder {self.config['vocoder']} for voice {self.name}. Looked in {model_paths}")
        checkpoint_path = Path(self.model)
        self.matcha_model = load_matcha(self.model, checkpoint_path, self.device)
        self.matcha_vocoder, self.matcha_denoiser = get_vocoder(self.vocoder, self.device)


    def load_onnx_model(self, model_paths):
        """Model exported with Matcha-TTS_fork/matcha/onnx/export.py. Export with --with-durations
        to get alignment. n_timesteps and trim_silence are fixed at export (config 'steps' is not used).
        The optimised graph is cached on disk (see onnx_session.py); config 'onnx_graph_cache': false
        turns this off, and 'onnx_cache_dir' sets the folder (default: next to the model)."""
        import onnx_session
        self.model = tools.find_file(self.config['onnx_model'], model_paths)
        if self.model is None:
            raise Exception(f"Couldn't find ONNX model {self.config['onnx_model']} for voice {self.name}. Looked in {model_paths}")
        self.onnx_session, _ = onnx_session.open_session(self.model,
                                                         threads=self.config.get('onnx_threads', 0),
                                                         use_cache=self.config.get('onnx_graph_cache', True),
                                                         cache_dir=self.config.get('onnx_cache_dir'))
        self.onnx_input_names = [i.name for i in self.onnx_session.get_inputs()]
        self.onnx_output_names = [o.name for o in self.onnx_session.get_outputs()]
        log.info(f"Loaded ONNX model {self.model} for voice {self.name}: inputs {self.onnx_input_names}, outputs {self.onnx_output_names}")
        if "durations" not in self.onnx_output_names:
            log.warning(f"ONNX model for voice {self.name} has no 'durations' output (export with --with-durations) -- no alignment")

        if "wav" in self.onnx_output_names:
            self.vocoder = "(in ONNX graph)"
            # The denoiser isn't in the graph: apply it with numpy, using the vocoder bias spectrum
            # saved next to the model by matcha.onnx.export (or make_denoiser_bias.py)
            import denoiser_np
            if self.config.get('onnx_denoiser_bias'):
                bias_path = tools.find_file(self.config['onnx_denoiser_bias'], model_paths)
            else:
                bias_path = str(Path(self.model).with_suffix('.denoiser.npy'))
            if not self.denoiser_strength or self.denoiser_strength <= 0:
                log.info(f"Voice {self.name}: denoiser_strength is {self.denoiser_strength}, running without denoiser")
            elif bias_path and os.path.isfile(bias_path):
                self.onnx_denoiser_bias = denoiser_np.load_bias(bias_path)
                self.onnx_denoiser_bias_path = bias_path
                log.info(f"Voice {self.name}: using denoiser bias {bias_path} (strength {self.denoiser_strength})")
            else:
                log.warning(f"Voice {self.name}: no denoiser bias file found ({bias_path or self.config.get('onnx_denoiser_bias')}) "
                            f"-- running without denoiser. Create it with: python make_denoiser_bias.py <vocoder checkpoint> {self.model}")
        else:
            # mel-only export: vocoder + denoiser in torch
            if not self.config.get('vocoder'):
                raise Exception(f"ONNX model {self.model} for voice {self.name} outputs mel (exported without a vocoder): "
                                f"add \"vocoder\" to the voice config, or export with --vocoder-name/--vocoder-checkpoint-path")
            self.vocoder=tools.find_file(self.config['vocoder'], model_paths)
            if self.vocoder is None:
                raise Exception(f"Couldn't find vocoder {self.config['vocoder']} for voice {self.name}. Looked in {model_paths}")
            self.matcha_vocoder, self.matcha_denoiser = get_vocoder(self.vocoder, self.device)

    def validate(self, fail_on_error = True):
        if self.speaking_rate < -1.0 or self.speaking_rate > 5.0:
            msg = f"Invalid speaking rate: {self.speaking_rate} (expected -1.0 < speaking_rate < 5.0)"
            if fail_on_error:
                raise Exception(msg)
            else:
                log.error(msg)
        if self.symbols == "":
            msg = f"No symbols defined for voice {self.name}"
            if fail_on_error:
                raise Exception(msg)
            else:
                log.error(msg)

    def cleaned_text_to_sequence(self, cleaned_text):
        """Converts a string of text to a sequence of IDs corresponding to the symbols in the text.
        Args:
          text: string to convert to a sequence
        Returns:
          List of integers corresponding to the symbols in the text
        """
        result = []
        for symbol in cleaned_text:
            if symbol in self.symbol2id:
                id = self.symbol2id[symbol]
                result.append(id)
            else:
                # TODO: error handling
                log.debug(f"Symbol '{symbol}' in input string '{cleaned_text}' was not found in symbol2id map")
        return result


    def sequence_to_text(self, sequence):
        """Converts a sequence of IDs back to a string"""
        result = ""
        for symbol_id in sequence:
            s = self.id2symbol[symbol_id]
            result += s
        return result

    def selected_phonemizer(self):
        if len(self.phonemizers) > 0:
            return self.phonemizers[self.selected_phonemizer_index]
        else:
            return None

    def process_tokens(self, tokens: str):
        words = []
        to_phonemize = {} # lang -> list of indices into words

        for t in tokens:
            w = {}
            log.debug(f"t in tokens: {t}")
            if "orth" in t:
                w["orth"] = t["orth"]
            if "lang" in t:
                w["lang"] = t["lang"]
            if "g2p_method" in t:
                w["g2p_method"] = t["g2p_method"]
            if "phonemes" in t:
                w["input"] =  t["phonemes"]
                w["phonemes"] =  t["phonemes"]
            else:
                w["input"] = t["orth"]
                to_phonemize.setdefault(w.get("lang", None), []).append(len(words))
            words.append(w)

        # Phonemize all words without phonemes in one batch per language
        # (instead of one phonemizer call per word)
        if to_phonemize:
            phner = self.selected_phonemizer()
            for lang, idxs in to_phonemize.items():
                results = phner.phonemize_batch([words[i]["input"] for i in idxs], lang)
                for i, result in zip(idxs, results):
                    words[i]["phonemes"] = result
                    words[i]["g2p_method"] = phner.tpe
                log.debug(f"phonemize results ({lang}): {results}")

        phn = " ".join(w["phonemes"] for w in words)
        cleaned_text = self.cleaned_text_to_sequence(phn)

        x = torch.tensor(
            intersperse(cleaned_text, 0),
            dtype=torch.long,
            device=self.device,
        )[None]
        x_lengths = torch.tensor([x.shape[-1]], dtype=torch.long, device=self.device)
        x_phones = self.sequence_to_text(x.squeeze(0).tolist())
        return {"words": words, "x_orig": input, "x": x, "x_lengths": x_lengths, "x_phones": x_phones}

    def synthesize_all(self, inputs, input_type, output_folder, params):
        log.debug(f"voice.synthesize_all input {inputs}")
        import uuid
        uid = uuid.uuid4()
        res = []
        i = 0
        spk_id = tools.get_or_else(vars(params).get("speaker"), self.speaker)
        for input in inputs:
            i = i+1
            base_name = f"utt_{uid}_{i:03d}_spk_{spk_id:03d}" if spk_id is not None else f"utt_{uid}_{i:03d}"
            output_file = os.path.join(output_folder, base_name)
            res.append(self.synthesize(input, input_type, output_file, params))
        if len(res) > 0 and vars(params).get("save_latest", False):
            # copy the last output utterance to latest.{json,wav,...}
            tools.copy_to_latest(res[len(res)-1],output_folder)
        return res

    def synthesize(self, input, input_type, output_file, params):
        outer_start_time = time.time()
        input_tokens = tools.input2tokens(input, input_type)

        output_name = os.path.basename(output_file)
        output_name = Path(output_name).with_suffix('')
        output_folder = os.path.dirname(output_file)

        ### SYNTHESIZE
        log.debug(f"synthesize input {input}")
        tokens_processed = self.process_tokens(input_tokens)

        spk_id = tools.get_or_else(vars(params).get("speaker"), self.speaker, None)

        speaking_rate = tools.get_or_else(vars(params).get("speaking_rate"), self.speaking_rate)
        log.info(f"matcha speaking rate {speaking_rate}")
        gen_start_time = time.time()
        if self.onnx_session is not None:
            output, aligned = self._generate_onnx(tokens_processed, spk_id, speaking_rate)
        else:
            output, aligned = self._generate_torch(tokens_processed, spk_id, speaking_rate)
        log.info("voice.py::synthesize - acoustic model+vocoder - took %s seconds" % (time.time() - gen_start_time))
        log.debug(f"ALIGNED {aligned}")

        tokens = tokens_processed['words']

        tokens = alignment.combine(tokens, aligned)

        result = {
            "input": input,
            "input_type": input_type,
            "speaking_rate": speaking_rate,
            "speaker_id": spk_id,
        }
        phonemes = []
        for token in tokens:
            if "phonemes" in token:
                phonemes.append(token["phonemes"])
        if len(phonemes) > 0:
            result["phonemes"]=" ".join(phonemes)
        result["tokens"] = tokens
        result["audio"] = f"{Path(os.path.basename(output_file)).with_suffix('.wav')}"

        ## SAVE OUTPUT
        save_start_time = time.time()

        # json file
        json_output = Path(output_file).with_suffix('.json')
        with open(json_output, 'w', encoding='utf-8') as f:
            json.dump(result, f, ensure_ascii=False, indent=4)
            log.debug(f"JSON output saved: {json_output}")
        log.info("voice.py::synthesize - save json - took %s seconds" % (time.time() - save_start_time))

        ## alignment output for debugging
        # alignment_output = Path(os.path.join(output_folder,f"{output_name}_alignment_debug")).with_suffix('.json')
        # with open(alignment_output, 'w', encoding='utf-8') as f:
        #     json.dump(aligned, f, ensure_ascii=False, indent=4)
        #     log.debug(f"Alignment output saved: {alignment_output}")

        # wav file
        save_wav_file_start_time = time.time()
        if "mel" in output and vars(params).get("save_mel", False):
            location = save_to_folder(output_name, output, output_folder)
        else:
            # same as matcha.cli.save_to_folder, minus the .npy mel file
            # (also used for ONNX models with the vocoder in the graph: no mel)
            location = Path(output_folder).resolve() / f"{output_name}.wav"
            sf.write(location, output["waveform"], 22050, "PCM_24")
        log.debug(f"Waveform saved: {location}")
        log.info("voice.py::synthesize - save wav - took %s seconds" % (time.time() - save_wav_file_start_time))

        if len(tokens) == len(aligned):
            # label file
            lab_file = os.path.join(output_folder, f"{output_name}.lab")
            with open(lab_file, "w") as f:
                for token in result['tokens']:
                    f.write(f"{token['start_time']}\t{token['end_time']}\t{token['phonemes']}\n") # seconds
        else:
            log.error(f"Different number of tokens vs aligned tokens -- label file will not be created")

        log.info("voice.py::synthesize - save output - took %s seconds" % (time.time() - save_start_time))
        log.info("voice.py::synthesize - overall     - took %s seconds" % (time.time() - outer_start_time))
        return result

    def _generate_torch(self, tokens_processed, spk_id, speaking_rate):
        spk = torch.tensor([spk_id],device=self.device) if spk_id is not None else None
        matcha_start_time = time.time()
        with torch.inference_mode():
            output = self.matcha_model.synthesise(
                tokens_processed["x"],
                tokens_processed["x_lengths"],
                n_timesteps=self.steps, # TODO: pass in runtime as with speaking_rate
                temperature=self.temperature, # TODO: pass in runtime as with speaking_rate
                spks=spk,
                length_scale=speaking_rate,
                trim_silence=self.trim_silence
            )
            log.info("voice.py::synthesize - matcha.synthesize - took %s seconds" % (time.time() - matcha_start_time))
            aligned = alignment.align(tokens_processed, output, self.id2symbol)

            wav_start_time = time.time()
            output["waveform"] = to_waveform(output["mel"], self.matcha_vocoder, self.matcha_denoiser, self.denoiser_strength)
            log.info("voice.py::synthesize - to_waveform - took %s seconds" % (time.time() - wav_start_time))
        return output, aligned

    def _generate_onnx(self, tokens_processed, spk_id, speaking_rate):
        inputs = {
            "x": tokens_processed["x"].cpu().numpy().astype(np.int64),
            "x_lengths": tokens_processed["x_lengths"].cpu().numpy().astype(np.int64),
            "scales": np.array([self.temperature, speaking_rate], dtype=np.float32),
        }
        if "spks" in self.onnx_input_names:
            if spk_id is None:
                raise RuntimeError(f"Voice {self.name} is a multi-speaker model: a speaker id is required")
            inputs["spks"] = np.array([spk_id], dtype=np.int64)

        onnx_start_time = time.time()
        out = dict(zip(self.onnx_output_names, self.onnx_session.run(None, inputs)))
        log.info("voice.py::synthesize - onnx run - took %s seconds" % (time.time() - onnx_start_time))

        if "wav" in out:
            wav_len = int(out["wav_lengths"][0])
            waveform = out["wav"][0][:wav_len]
            if self.onnx_denoiser_bias is not None:
                import denoiser_np
                dn_start_time = time.time()
                waveform = denoiser_np.denoise(waveform, self.onnx_denoiser_bias, self.denoiser_strength)
                log.info("voice.py::synthesize - denoiser (numpy) - took %s seconds" % (time.time() - dn_start_time))
            output = {"waveform": waveform}
            mel_len = wav_len // alignment.HOP_LENGTH
        else:
            mel_len = int(out["mel_lengths"][0])
            mel = torch.from_numpy(out["mel"][:, :, :mel_len])
            wav_start_time = time.time()
            with torch.inference_mode():
                waveform = to_waveform(mel, self.matcha_vocoder, self.matcha_denoiser, self.denoiser_strength)
            log.info("voice.py::synthesize - to_waveform - took %s seconds" % (time.time() - wav_start_time))
            output = {"mel": mel, "waveform": waveform}

        if "durations" not in out:
            return output, []
        durations = out["durations"][0]
        # without trimming every duration is >= 1 frame, so a 0 first duration means trim_silence was exported
        if (durations[0] == 0) != bool(self.trim_silence) and not self._trim_warning_logged:
            log.warning(f"Voice {self.name}: trim_silence is {self.trim_silence} in the config, but the ONNX model was exported "
                        f"{'with' if durations[0] == 0 else 'without'} --trim-silence (it is fixed at export)")
            self._trim_warning_logged = True
        return output, alignment.align_from_durations(tokens_processed, durations, mel_len, self.id2symbol)

class Phonemizer:
    name: str
    tpe: str
    lang: str
    pher: object
    CACHE_SIZE = 10000

    def __init__(self, name, tpe, lang, path=None, batch_size=8):
        self.name = name
        self.tpe = tpe
        self.lang = lang
        self.path = path
        self.batch_size = batch_size
        self._cache = OrderedDict() # (lang, word) -> phonemes (LRU)
        try:
            if tpe == "deep_phonemizer":
                from dp.phonemizer import Phonemizer
                if path is None:
                    raise Exception(f"Deep phonemizer {name} cannot be loaded without a model path. Found None")
                if not os.path.isfile(self.path):
                    raise Exception(f"Model path for deep phonemizer {name} does not exist: {path}")
                self.pher = Phonemizer.from_checkpoint(path)
            elif tpe == "espeak":
                import phonemizer
                self.pher = phonemizer.backend.EspeakBackend(
                    language=lang,
                    preserve_punctuation=True,
                    with_stress=True,
                    language_switch="remove-flags",
                    logger=log.pylogger or None,
                )
            else:
                raise Exception(f"Unknown phonemizer type {tpe} for {self.name}")
        except RuntimeError as e:
            msg = f"Couldn't load phonetizer for voice {name}: {e}. Voice will not be loaded."
            log.error(msg)


    def as_json(self):
        obj = {
            "name": self.name,
            "type": self.tpe,
            "lang": self.lang,
            "path": self.path,
        }
        return obj

    @staticmethod
    def _special(input):
        """Fixed output for empty input and pause/punctuation tokens, else None"""
        if input == "":
            return ""
        elif input in [",", ":"]: # experiment for pausing
            return "__"
        elif input in ["..",".","_","__", "#", "##", ",", ",,", "!", "!!"]: # experiment for pausing
            return input
        return None

    def _resolve_lang(self, lang):
        if self.tpe != "deep_phonemizer" or lang is None:
            # the espeak backend is created for a fixed language
            return self.lang
        if lang not in self.pher.predictor.text_tokenizer.languages:
            log.info(f"Language {lang} is not supported by phonemizer. Using {self.lang} instead")
            return self.lang
        return lang

    def phonemize(self, input, lang=None):
        return self.phonemize_batch([input], lang)[0]

    def phonemize_batch(self, inputs, lang=None):
        """Phonemize a list of words in one call. Returns a list of the same length/order."""
        results = [None] * len(inputs)
        todo = OrderedDict() # word -> indices in inputs (unique words, kept in order)
        if any(self._special(w) is None for w in inputs):
            lang = self._resolve_lang(lang)
        for i, w in enumerate(inputs):
            special = self._special(w)
            if special is not None:
                results[i] = special
                continue
            key = (lang, w)
            if key in self._cache:
                self._cache.move_to_end(key)
                results[i] = self._cache[key]
            else:
                todo.setdefault(w, []).append(i)

        if todo:
            words = list(todo.keys())
            if self.tpe == "deep_phonemizer":
                # call phonemise_list directly: Phonemizer.__call__ (dp 0.0.19) doesn't pass batch_size on
                res = self.pher.phonemise_list(words, lang, batch_size=self.batch_size)
                phns = [''.join(phoneme_list) for phoneme_list in res.phonemes]
            else:
                phns = self.pher.phonemize(words, strip=True, njobs=1)
            if len(phns) != len(words):
                raise Exception(f"Unexpected output from phonemize input {words}: {phns}")
            for w, phn in zip(words, phns):
                phn = phn.replace(" ","_")
                self._cache[(lang, w)] = phn
                for i in todo[w]:
                    results[i] = phn
            while len(self._cache) > self.CACHE_SIZE:
                self._cache.popitem(last=False)
        return results

    def __str__(self):
        return f"(name={self.name},lang={self.lang},model={self.path})"
