import numpy as np

import os
import sys
parentdir = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
sys.path.insert(0, parentdir)
from common import log

# Constants
HOP_LENGTH = 256            # Typically 256 in most models
SAMPLE_RATE = 22050         # Depends on your setup

word_boundary = ' '
pause = ','

# combine input tokens with aligned tokens
def combine(tokens, aligned):
    if len(tokens) == len(aligned):
        res = []
        for idx, w in enumerate(tokens):
            res.append(w | aligned[idx])
        return res
    else:
        log.error("Different number of tokens vs aligned tokens -- output json file will not include aligmnent")
        log.error(f"Tokens {tokens}")
        log.error(f"Aligned tokens {aligned}")
        return tokens


def _to_numpy(t):
    """torch tensor or array-like -> numpy array"""
    if hasattr(t, "detach"):
        t = t.detach().cpu().numpy()
    return np.asarray(t)


def frames_from_attn(attn):
    """Per-phoneme (start_frame, end_frame_exclusive), or None if the phoneme has no frames.
    attn: (text_length, mel_length) alignment map from Matcha's synthesise()"""
    nz = _to_numpy(attn) > 0
    has = nz.any(axis=1)
    starts = nz.argmax(axis=1)                         # first aligned frame
    ends = nz.shape[1] - nz[:, ::-1].argmax(axis=1)    # last aligned frame + 1
    return [(int(s), int(e)) if h else None for s, e, h in zip(starts, ends, has)]


def frames_from_durations(durations, mel_length):
    """Same as frames_from_attn, but rebuilt from per-phoneme durations (e.g. the
    'durations' output of an ONNX model exported with --with-durations).
    Mirrors matcha.utils.model.generate_path: phoneme i covers the frames j with
    cumsum[i-1] <= j < cumsum[i], cut at mel_length. Durations may be fractional
    (length_scale != 1), so the frame boundaries are ceil(cumsum)."""
    # float32 like the model, so boundaries round the same way
    cum = np.cumsum(_to_numpy(durations).astype(np.float32))
    ends = np.minimum(np.ceil(cum), int(mel_length)).astype(int)
    starts = np.concatenate([[0], ends[:-1]])
    return [(int(s), int(e)) if e > s else None for s, e in zip(starts, ends)]


def _group_words(frames, phoneme_ids, id2symbol):
    acc_word = {
        'phonemes': "",
        'start_time': None,
        'end_time': None,
    }
    res = []
    for phoneme_idx, fr in enumerate(frames):
        if fr is None:
            continue
        start_frame, end_frame = fr
        start_time = start_frame * HOP_LENGTH / SAMPLE_RATE
        end_time = end_frame * HOP_LENGTH / SAMPLE_RATE

        pid = phoneme_ids[phoneme_idx]
        phoneme = id2symbol.get(pid, '?')

        if acc_word['start_time'] is None:
            acc_word['start_time'] = start_time

        if phoneme == pause and len(acc_word['phonemes']) > 0:
            res.append(acc_word)
            acc_word = {
                'phonemes': phoneme,
                'start_time': start_time,
                'end_time': end_time,
            }
        elif phoneme == word_boundary:
            acc_word['end_time'] = end_time
            res.append(acc_word)
            acc_word = {
                'phonemes': "",
                'start_time': None,
                'end_time': None,
            }
        else:
            if phoneme != '_':
                acc_word['phonemes'] += phoneme
            acc_word['end_time'] = end_time

    if len(acc_word) > 0:
        res.append(acc_word)
    return res


def align(input_processed, output, id2symbol):
    """Word alignment from the output of Matcha's synthesise() (uses output['attn'])"""
    #"attn": torch.Tensor, shape: (batch_size, 1, max_text_length, max_mel_length),
    attn = output["attn"][0][0]  # shape: (max_text_length, max_mel_length)
    phoneme_ids = _to_numpy(input_processed['x'][0]).tolist()
    return _group_words(frames_from_attn(attn), phoneme_ids, id2symbol)


def align_from_durations(input_processed, durations, mel_length, id2symbol):
    """Word alignment from per-phoneme durations, for models without an attn output (ONNX).
    durations: (max_text_length,) for one utterance; mel_length: number of mel frames
    (mel_lengths output, or wav_lengths // 256 when the vocoder is in the graph)"""
    phoneme_ids = _to_numpy(input_processed['x'][0]).tolist()
    return _group_words(frames_from_durations(durations, mel_length), phoneme_ids, id2symbol)
