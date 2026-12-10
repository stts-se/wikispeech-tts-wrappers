"""Create the denoiser bias file for an ONNX model that was exported with the vocoder in the graph
before matcha.onnx.export started saving it (newer exports write <model>.denoiser.npy themselves).

The bias is the HiFi-GAN vocoder's output spectrum for a silent mel spectrogram (see
matcha/hifigan/denoiser.py and denoiser_np.py). It depends only on the vocoder, so use the same
vocoder that was embedded in the ONNX model.

Usage (from matcha_server, venv active):
  python make_denoiser_bias.py ~/.local/share/matcha_tts/hifigan_univ_v1 ~/.local/share/matcha_tts/sv_vc_female_mart2han.onnx
writes ~/.local/share/matcha_tts/sv_vc_female_mart2han.denoiser.npy
"""

import argparse
import os
from pathlib import Path

import numpy as np
from matcha.cli import load_vocoder

parser = argparse.ArgumentParser(description="Create <model>.denoiser.npy for an ONNX model with the vocoder in the graph")
parser.add_argument("vocoder_checkpoint", help="Vocoder checkpoint, e.g. ~/.local/share/matcha_tts/hifigan_univ_v1")
parser.add_argument("onnx_model", help="The ONNX model (the bias file is written next to it)")
parser.add_argument("--vocoder_name", default=None, choices=["hifigan_univ_v1", "hifigan_T2_v1"],
                    help="Default: the vocoder checkpoint's file name")
args = parser.parse_args()

vocoder_path = os.path.expanduser(args.vocoder_checkpoint)
vocoder_name = args.vocoder_name or os.path.basename(vocoder_path)
_, denoiser = load_vocoder(vocoder_name, vocoder_path, "cpu")
out = Path(os.path.expanduser(args.onnx_model)).with_suffix(".denoiser.npy")
np.save(out, denoiser.bias_spec.squeeze().cpu().numpy())
print(f"Denoiser bias spectrum saved to {out}")
