"""Step 6: audio, speech text, scene and face features for every clip.

Runs on the local machine (Terminal), because it is long and must survive interruptions:
work is saved every 500 clips and a new run continues from the last saved file.

For each clip we keep:
    egemaps     88 classic voice measures (pitch, loudness, speaking rate, pauses)   openSMILE
    wavlm       1536 numbers describing the voice (mean and std over time)        WavLM
    face_clip   768 numbers describing the face (mean of 16 face crops)           CLIP ViT-L/14
    scene_clip  768 numbers describing the whole frame: clothes, background,
                lighting (mean of 4 full frames)                                  CLIP ViT-L/14
and, in time order (for the temporal model, experiment M):
    face_seq    16 x 768   one CLIP vector per face frame
    face_mask   16         1 = a real face was found in that frame
    scene_seq   4 x 768    one CLIP vector per full frame
    wavlm_seq   16 x 768   WavLM averaged over 16 equal pieces of the clip
    text        what the person said (Whisper small.en), then one sentence embedding per clip.

Two kinds of work are split on purpose:
    * CPU workers (this file, no PyTorch): read the video, find the face, read the audio,
      compute eGeMAPS. Several clips at the same time.
    * the main process (PyTorch, on the Apple GPU "mps" or CUDA): CLIP, WavLM, text model.
"""
import math
import subprocess
from multiprocessing import get_context

import cv2
import numpy as np
import pandas as pd

from . import config as C
from . import faces as F

SAMPLE_RATE = 16000
MAX_SECONDS = 15.5
N_FACE = 16          # face crops per clip (in time order)
N_TIME = 16          # pieces of audio in time order (same number as face frames)
N_SCENE = 4          # full frames per clip
CLIP_MODEL = "openai/clip-vit-large-patch14"
WAVLM_MODEL = "microsoft/wavlm-base-plus"
TEXT_MODEL = "sentence-transformers/all-mpnet-base-v2"
ASR_MODEL = "openai/whisper-small.en"      # Whisper: speech -> English text (the Kaggle copy has no transcripts)
_smile = None


# ----------------------------------------------------------------------------- CPU part
def read_audio(path):
    """Mono 16 kHz audio as float32 numbers between -1 and 1 (ffmpeg does the decoding)."""
    cmd = ["ffmpeg", "-v", "quiet", "-i", path, "-t", str(MAX_SECONDS),
           "-ac", "1", "-ar", str(SAMPLE_RATE), "-f", "s16le", "-"]
    raw = subprocess.run(cmd, capture_output=True).stdout
    return np.frombuffer(raw, np.int16).astype(np.float32) / 32768.0


def _get_smile():
    global _smile
    if _smile is None:
        import opensmile
        _smile = opensmile.Smile(feature_set=opensmile.FeatureSet.eGeMAPSv02,
                                 feature_level=opensmile.FeatureLevel.Functionals)
    return _smile


def egemaps(audio):
    """88 standard voice measures (eGeMAPS v02, one value each for the whole clip)."""
    _get_smile()
    if len(audio) < SAMPLE_RATE // 2:                       # less than half a second of sound
        return np.full(88, np.nan, np.float32)
    return _smile.process_signal(audio, SAMPLE_RATE).values[0].astype(np.float32)


def letterbox(frame, size=224):
    """The whole frame, shrunk and padded with black to a square (nothing is cut off)."""
    h, w = frame.shape[:2]
    s = size / max(h, w)
    small = cv2.resize(frame, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    out = np.zeros((size, size, 3), np.uint8)
    y0, x0 = (size - small.shape[0]) // 2, (size - small.shape[1]) // 2
    out[y0:y0 + small.shape[0], x0:x0 + small.shape[1]] = small
    return out


def cpu_work(item):
    """Everything for one clip that does not need the GPU."""
    clip, path = item
    try:
        _get_smile()                 # load openSMILE before MediaPipe: the other order can crash
        import mediapipe as mp
        lm = F._get_landmarker()
        frames = F.read_frames(path, n=N_FACE)
        face_crops, mask = [], []
        for frame in frames:
            res = lm.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(frame)))
            if res.face_landmarks:
                pts = res.face_landmarks[0]
                face_crops.append(F._crop(frame, np.array([p.x for p in pts]), np.array([p.y for p in pts])))
                mask.append(1)
            else:
                face_crops.append(F._center_crop(frame))
                mask.append(0)
        found = sum(mask)
        step = max(len(frames) // N_SCENE, 1)
        scene = [letterbox(f) for f in frames[::step][:N_SCENE]]
        audio = read_audio(path)
        return {"clip": clip, "faces": face_crops, "scene": scene, "audio": audio,
                "egemaps": egemaps(audio), "face_found": found, "face_mask": mask, "error": ""}
    except Exception as e:                                   # one broken video must not stop the run
        return {"clip": clip, "error": str(e)}


# ----------------------------------------------------------------------------- GPU part
def pick_device():
    import torch
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():                    # Apple Silicon GPU
        return "mps"
    return "cpu"


class Encoders:
    """The pretrained models, loaded once. Each method turns a batch into numbers."""

    def __init__(self, device):
        import torch
        from transformers import AutoFeatureExtractor, CLIPModel, CLIPProcessor, WavLMModel
        self.torch, self.device = torch, device
        dtype = torch.float16 if device in ("cuda", "mps") else torch.float32
        self.clip = CLIPModel.from_pretrained(CLIP_MODEL, torch_dtype=dtype).to(device).eval()
        self.clip_proc = CLIPProcessor.from_pretrained(CLIP_MODEL)
        self.wavlm = WavLMModel.from_pretrained(WAVLM_MODEL).to(device).eval()
        self.wavlm_proc = AutoFeatureExtractor.from_pretrained(WAVLM_MODEL)
        from transformers import WhisperForConditionalGeneration, WhisperProcessor
        self.asr = WhisperForConditionalGeneration.from_pretrained(ASR_MODEL).to(device).eval()
        self.asr_proc = WhisperProcessor.from_pretrained(ASR_MODEL)
        self.dtype = dtype

    def images(self, imgs, batch=64):
        """CLIP image vectors (length 1 each, so they can be compared by direction)."""
        torch = self.torch
        out = []
        with torch.no_grad():
            for i in range(0, len(imgs), batch):
                px = self.clip_proc(images=imgs[i:i + batch], return_tensors="pt")["pixel_values"]
                emb = self.clip.get_image_features(pixel_values=px.to(self.device, self.dtype))
                emb = emb if torch.is_tensor(emb) else emb.pooler_output
                out.append(torch.nn.functional.normalize(emb.float(), dim=-1).cpu().numpy())
        return np.concatenate(out)

    def voices(self, audios, batch=8):
        """WavLM: (1) mean and std over time of the last layer -> 1536 numbers per clip;
        (2) the same layer averaged over N_TIME equal pieces -> N_TIME x 768 (time order)."""
        torch = self.torch
        out, seq = [], []
        with torch.no_grad():
            for i in range(0, len(audios), batch):
                part = [a if len(a) >= SAMPLE_RATE // 2 else np.zeros(SAMPLE_RATE, np.float32)
                        for a in audios[i:i + batch]]
                inp = self.wavlm_proc(part, sampling_rate=SAMPLE_RATE, return_tensors="pt",
                                      padding=True, return_attention_mask=True)
                hidden = self.wavlm(inp["input_values"].to(self.device),
                                    attention_mask=inp["attention_mask"].to(self.device)).last_hidden_state
                # which time steps are real sound (not padding): WavLM shortens time by a factor of 320
                lengths = (inp["attention_mask"].sum(1) // 320).clamp(min=1, max=hidden.shape[1])
                mask = (torch.arange(hidden.shape[1])[None, :] < lengths[:, None]).to(self.device)
                m = mask.unsqueeze(-1).float()
                mean = (hidden * m).sum(1) / m.sum(1)
                std = (((hidden - mean.unsqueeze(1)) ** 2 * m).sum(1) / m.sum(1)).sqrt()
                out.append(torch.cat([mean, std], dim=1).float().cpu().numpy())
                # الصوت بالترتيب الزمني: نقسم الجزء الحقيقي من كل مقطع إلى N_TIME قطع متساوية
                for b in range(hidden.shape[0]):
                    h = hidden[b, :int(lengths[b])].float()
                    edges = torch.linspace(0, h.shape[0], N_TIME + 1).long()
                    pieces = [h[edges[k]:max(edges[k + 1], edges[k] + 1)].mean(0) for k in range(N_TIME)]
                    seq.append(torch.stack(pieces).cpu().numpy().astype(np.float16))
        return np.concatenate(out), np.stack(seq)


def _transcribe(enc, audios, batch=16):
    """Whisper: what the person said, as English text (one string per clip)."""
    torch = enc.torch
    out = []
    with torch.no_grad():
        for i in range(0, len(audios), batch):
            part = [a if len(a) >= SAMPLE_RATE // 2 else np.zeros(SAMPLE_RATE, np.float32)
                    for a in audios[i:i + batch]]
            feats = enc.asr_proc(part, sampling_rate=SAMPLE_RATE, return_tensors="pt").input_features
            ids = enc.asr.generate(feats.to(enc.device), max_new_tokens=128)
            out += [t.strip() for t in enc.asr_proc.batch_decode(ids, skip_special_tokens=True)]
    return out


def run(videos: pd.DataFrame, workers=6, context="spawn", initializer=None):
    """Process all clips shard by shard; shards already saved are skipped."""
    C.ensure_dirs()
    F.model_path()                                           # MediaPipe face model, downloaded once
    videos = videos.sort_values("clip").reset_index(drop=True)
    n_shards = math.ceil(len(videos) / C.SHARD_SIZE)
    todo = [s for s in range(n_shards) if not (C.MULTIMODAL / f"{SHARD_PREFIX}{s:03d}.npz").exists()]
    if not todo:
        print("all shards already done"); return
    device = pick_device()
    print("device:", device, "| shards to do:", len(todo), "of", n_shards)
    enc = Encoders(device)
    # "spawn": fresh worker processes without PyTorch inside (workers=0 runs everything here, slowly)
    pool = get_context(context).Pool(workers, initializer=initializer) if workers > 0 else None
    mapper = (lambda items: pool.imap(cpu_work, items, chunksize=4)) if pool else (lambda items: map(cpu_work, items))
    try:
        for s in todo:
            part = videos.iloc[s * C.SHARD_SIZE:(s + 1) * C.SHARD_SIZE]
            rows = list(mapper(zip(part["clip"], part["path"])))
            ok = [r for r in rows if not r["error"]]
            errors = [(r["clip"], r["error"]) for r in rows if r["error"]]
            faces = [img for r in ok for img in r["faces"]]
            scenes = [img for r in ok for img in r["scene"]]
            n_face = [len(r["faces"]) for r in ok]
            n_scene = [len(r["scene"]) for r in ok]
            face_all, scene_all = enc.images(faces), enc.images(scenes)
            face_emb = _mean_by_clip(face_all, n_face)
            scene_emb = _mean_by_clip(scene_all, n_scene)
            voice_emb, voice_seq = enc.voices([r["audio"] for r in ok])
            texts = _transcribe(enc, [r["audio"] for r in ok])
            np.savez_compressed(
                C.MULTIMODAL / f"{SHARD_PREFIX}{s:03d}.npz",
                clip=np.array([r["clip"] for r in ok]),
                egemaps=np.stack([r["egemaps"] for r in ok]),
                wavlm=voice_emb, face_clip=face_emb, scene_clip=scene_emb,
                face_seq=_seq_by_clip(face_all, n_face, N_FACE),
                face_mask=np.array([_pad(r["face_mask"], N_FACE) for r in ok], np.int8),
                scene_seq=_seq_by_clip(scene_all, n_scene, N_SCENE),
                wavlm_seq=voice_seq,
                text=np.array(texts, dtype=str),
                face_found=np.array([r["face_found"] for r in ok]),
                audio_seconds=np.array([len(r["audio"]) / SAMPLE_RATE for r in ok]))
            print(f"shard {s + 1}/{n_shards}: {len(ok)} clips, {len(errors)} errors", flush=True)
            for e in errors[:3]:
                print("   ", e)
    finally:
        if pool:
            pool.close()


SHARD_PREFIX = "v2_shard_"     # v2 = with time order (the old shard_*.npz files had averages only)


def _pad(values, n):
    """Make a list exactly n long (very short videos can give fewer frames)."""
    values = list(values)[:n]
    return values + [0] * (n - len(values))


def _seq_by_clip(emb, counts, n):
    """Keep every frame vector in time order: (clips, n, 768); missing frames repeat the last one."""
    out, i = [], 0
    for c in counts:
        part = emb[i:i + c] if c else np.zeros((1, emb.shape[1]), emb.dtype)
        idx = np.minimum(np.arange(n), len(part) - 1)
        out.append(part[idx])
        i += c
    return np.stack(out).astype(np.float16)


def _mean_by_clip(emb, counts):
    """Average the image vectors that belong to the same clip."""
    out, i = [], 0
    for n in counts:
        out.append(emb[i:i + n].mean(0) if n else np.full(emb.shape[1], np.nan))
        i += n
    return np.stack(out)


def load_multimodal() -> pd.DataFrame:
    """All shards as one table (one row per clip; vector columns hold numpy arrays)."""
    parts = []
    for p in sorted(C.MULTIMODAL.glob(f"{SHARD_PREFIX}*.npz")):
        z = np.load(p, allow_pickle=False)
        d = {"clip": z["clip"], "face_found": z["face_found"], "audio_seconds": z["audio_seconds"],
             "text": z["text"]}
        for k in ["egemaps", "wavlm", "face_clip", "scene_clip",
                  "face_seq", "face_mask", "scene_seq", "wavlm_seq"]:
            d[k] = list(z[k])
        parts.append(pd.DataFrame(d))
    return pd.concat(parts, ignore_index=True)


# ----------------------------------------------------------------------------- text
def read_transcripts(folder) -> pd.DataFrame:
    """The dataset ships what each person said (transcription_*.pkl)."""
    from .download import _read_pickle
    rows = {}
    for pkl in sorted(folder.rglob("transcription*.pkl")):
        rows.update(_read_pickle(pkl))
    return pd.DataFrame({"clip": list(rows), "text": [str(t) for t in rows.values()]})


def text_embeddings(transcripts: pd.DataFrame):
    """Sentence-Transformers: one 768-number vector for the meaning of what was said."""
    path = C.MULTIMODAL / "text_mpnet.npz"
    if path.exists():
        print("text embeddings already done"); return
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(TEXT_MODEL, device=pick_device())
    emb = model.encode(transcripts["text"].tolist(), batch_size=64, show_progress_bar=True,
                       normalize_embeddings=True)
    np.savez_compressed(path, clip=np.array(transcripts["clip"].tolist(), dtype=str), text=emb.astype(np.float32))
    print("text embeddings:", emb.shape)
