"""Experiment N2: visual features in the style of Gan et al. (MRAC '23), run from the Terminal:

    caffeinate -i python -m src.icoach.gan_features            # 4 threads read the videos

For each clip: 16 full frames spread evenly over the clip (Gan et al. used every frame; we use 16
to keep the run to a few hours), each encoded with CLIP ViT-L/14 at 336 px as in their paper.
We keep the mean of the 16 unit-length image vectors (768 numbers). The 1,608 adjective
similarities of Gan et al. are this mean multiplied by the 1,608 text vectors, which are saved
once in gan_text.npz (adjective list: github.com/PeterGanZW/PsyCLIP, MIT licence).

Safe to stop and start again: every 1,000 clips are saved in data/multimodal/gan_shard_XXX.npz.
"""
import argparse
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from . import config as C
from . import download as D
from . import faces as F

CLIP_336 = "openai/clip-vit-large-patch14-336"
N_FRAMES = 16
SHARD = 1000
DESCRIPTORS = C.ROOT / "data" / "psyclip_1608_descriptors.txt"


def text_vectors(model, t):
    out = model.text_model(input_ids=t["input_ids"], attention_mask=t["attention_mask"])
    return model.text_projection(out.pooler_output)


def image_vectors(model, px):
    out = model.vision_model(pixel_values=px)
    return model.visual_projection(out.pooler_output)


def read_clip(item):
    clip, path = item
    try:
        return clip, F.read_frames(path, n=N_FRAMES), ""
    except Exception as e:                                   # a broken video must not stop the run
        return clip, [], str(e)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    import torch
    from transformers import CLIPModel, CLIPProcessor
    dev = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if dev != "cpu" else torch.float32
    model = CLIPModel.from_pretrained(CLIP_336, torch_dtype=dtype).to(dev).eval()
    proc = CLIPProcessor.from_pretrained(CLIP_336)
    out_dir = C.MULTIMODAL
    out_dir.mkdir(parents=True, exist_ok=True)

    # text side: one unit vector per adjective (done once)
    text_file = out_dir / "gan_text.npz"
    if not text_file.exists():
        words = [w.strip().strip("'") for w in DESCRIPTORS.read_text(encoding="utf-8").splitlines() if w.strip()]
        vecs = []
        with torch.no_grad():
            for i in range(0, len(words), 128):
                t = proc(text=words[i:i + 128], return_tensors="pt", padding=True).to(dev)
                e = text_vectors(model, t)
                vecs.append(torch.nn.functional.normalize(e.float(), dim=-1).cpu().numpy())
        np.savez(text_file, words=np.array(words), text=np.concatenate(vecs))
        print("adjectives:", len(words))

    labels = pd.read_csv(C.DATA / "labels.csv")
    videos = D.find_videos(D.download_videos())
    videos = videos[videos["clip"].isin(labels["clip"])].sort_values("clip").reset_index(drop=True)
    t0 = time.time()
    for s in range(0, len(videos), SHARD):
        f = out_dir / f"gan_shard_{s // SHARD:03d}.npz"
        if f.exists():
            continue
        part = videos.iloc[s:s + SHARD]
        clips, embs, errors = [], [], []
        # video reading in threads (OpenCV releases the GIL); CLIP runs here on the Apple GPU
        with ThreadPoolExecutor(args.workers) as pool:
            items = list(zip(part["clip"], part["path"]))
            batches = (pool.map(read_clip, items[i:i + 16]) for i in range(0, len(items), 16))  # 16 clips at a time
            for n, (clip, frames, err) in enumerate((r for b in batches for r in b), 1):
                if not frames:
                    clips.append(clip); embs.append(np.zeros(768, np.float32)); errors.append(err or "no frames")
                    continue
                with torch.no_grad():
                    px = proc(images=frames, return_tensors="pt")["pixel_values"].to(dev, dtype)
                    e = torch.nn.functional.normalize(image_vectors(model, px).float(), dim=-1)
                clips.append(clip); embs.append(e.mean(0).cpu().numpy()); errors.append("")
                if n % 100 == 0:
                    print(f"  {s + n}/{len(videos)} clips, {(time.time() - t0) / 60:.1f} min", flush=True)
        np.savez(f, clip=np.array(clips), img336=np.stack(embs), error=np.array(errors))
        done = min(s + SHARD, len(videos))
        rate = (time.time() - t0) / 60
        print(f"{f.name}: {done}/{len(videos)} clips, {rate:.0f} min so far, errors {sum(bool(x) for x in errors)}", flush=True)
    print("finished")


if __name__ == "__main__":
    main()
