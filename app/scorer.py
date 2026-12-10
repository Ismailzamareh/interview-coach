"""The heavy part of the live demo, in its own process: CLIP, WavLM, openSMILE and the trained models.

It receives a 15-second window (16 face crops, 4 full frames, the audio) and returns the scores.
Kept separate from the camera process so MediaPipe and PyTorch never share one process
(that combination crashed during step 6).
"""
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", message=".*key_padding_mask.*")     # harmless PyTorch notice

import numpy as np

SAMPLE_RATE = 16000
TARGETS = ["interview", "neuroticism", "extraversion"]       # neuroticism in this dataset = emotional stability (calm)
PROSODY = {                                                    # eGeMAPS measures shown to the user
    "loudness": "loudness_sma3_amean",
    "pitch_variation": "F0semitoneFrom27.5Hz_sma3nz_stddevNorm",
    "syllable_rate": "VoicedSegmentsPerSec",
    "pause_length": "MeanUnvoicedSegmentLength",
}


class Models:
    """The Ridge models of notebook 07 (without speech text), stored as plain numpy arrays."""

    def __init__(self, path):
        z = np.load(path, allow_pickle=True)
        self.z = {k: z[k] for k in z.files}
        self.names = [str(n) for n in self.z["names"]]          # face, scene, voice, prosody, all

    def predict(self, feats):
        """feats: dict face/scene/voice/prosody -> 1-D vector. Returns per target: score, per-part scores, percentile."""
        feats = dict(feats)
        feats["all"] = np.concatenate([feats[k] for k in ["face", "scene", "voice", "prosody"]])
        out = {}
        for t in TARGETS:
            parts = {}
            for n in self.names:
                m, s = self.z[f"{t}__{n}__mean"], self.z[f"{t}__{n}__scale"]
                c, b = self.z[f"{t}__{n}__coef"], float(self.z[f"{t}__{n}__intercept"])
                parts[n] = float(((feats[n] - m) / s) @ c + b)
            w, b0 = self.z[f"{t}__stack_coef"], float(self.z[f"{t}__stack_intercept"])
            score = float(np.dot(w, [parts[n] for n in self.names]) + b0)
            ref = self.z[f"{t}__ref_pred"]
            pct = float(np.searchsorted(ref, score) / len(ref) * 100)
            ref_parts = self.z[f"{t}__ref_mod_pred"]          # per-part predictions on the dataset (for colouring)
            z_parts = {n: float((parts[n] - ref_parts[:, i].mean()) / (ref_parts[:, i].std() + 1e-9))
                       for i, n in enumerate(self.names)}
            out[t] = {"score": score, "percentile": pct, "parts": parts, "z_parts": z_parts,
                      "weights": dict(zip(self.names, map(float, w)))}
        return out


def _load_encoders(device):
    """CLIP ViT-L/14 and WavLM, exactly as in step 6 (src/icoach/multimodal.py), without Whisper."""
    import torch
    from transformers import AutoFeatureExtractor, CLIPModel, CLIPProcessor, WavLMModel
    from src.icoach import multimodal as M
    enc = object.__new__(M.Encoders)                           # reuse its images() and voices() methods
    enc.torch, enc.device = torch, device
    enc.dtype = torch.float16 if device in ("cuda", "mps") else torch.float32
    enc.clip = CLIPModel.from_pretrained(M.CLIP_MODEL, torch_dtype=enc.dtype).to(device).eval()
    enc.clip_proc = CLIPProcessor.from_pretrained(M.CLIP_MODEL)
    enc.wavlm = WavLMModel.from_pretrained(M.WAVLM_MODEL).to(device).eval()
    enc.wavlm_proc = AutoFeatureExtractor.from_pretrained(M.WAVLM_MODEL)
    return enc


class FakeEncoders:
    """Random stand-ins with the right sizes: only for testing the demo without the real models."""

    def __init__(self):
        self.rng = np.random.default_rng(0)

    def images(self, imgs):
        v = self.rng.normal(size=(len(imgs), 768)).astype("float32")
        return v / np.linalg.norm(v, axis=1, keepdims=True)

    def voices(self, audios):
        return self.rng.normal(size=(len(audios), 1536)).astype("float32") * 0.1, None


def scorer_main(req_q, res_q, models_path, fake=False):
    """Loop: take a window from req_q, put the result on res_q. 'stop' ends it."""
    if fake:
        enc, smile, names = FakeEncoders(), None, None
    else:
        import opensmile                                       # before anything else heavy (see step 6)
        smile = opensmile.Smile(feature_set=opensmile.FeatureSet.eGeMAPSv02,
                                feature_level=opensmile.FeatureLevel.Functionals)
        from src.icoach.multimodal import pick_device
        enc = _load_encoders(pick_device())
        names = list(smile.feature_names)
    models = Models(models_path)
    z = models.z
    res_q.put({"ready": True})
    while True:
        job = req_q.get()
        if job == "stop":
            break
        t0 = time.time()
        faces, scenes, audio = job["faces"], job["scenes"], job["audio"]
        face = enc.images(faces).mean(0)
        scene = enc.images(scenes).mean(0)
        voice = enc.voices([audio])
        voice = (voice[0] if isinstance(voice, tuple) else voice)[0]
        if smile is not None and len(audio) >= SAMPLE_RATE // 2:
            eg = smile.process_signal(audio, SAMPLE_RATE).values[0].astype("float32")
        else:
            eg = z["egemaps_all_median"].copy()
        eg = np.where(np.isnan(eg), z["egemaps_fill"], eg)
        result = models.predict({"face": face, "scene": scene, "voice": voice, "prosody": eg})
        prosody = {}
        if names:
            for key, col in PROSODY.items():
                i = names.index(col)
                prosody[key] = {"you": float(eg[i]), "top25": float(z["egemaps_top25_median"][i]),
                                "bottom25": float(z["egemaps_bottom25_median"][i])}
        res_q.put({"result": result, "prosody": prosody, "seconds": time.time() - t0, "t": job["t"]})
