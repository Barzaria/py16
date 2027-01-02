#!/usr/bin/env python3
"""CLIP semantic probe - "does this image READ AS the thing?"

The mechanical gates measure pixels (articulation, rhythm, palette).
They cannot see that an image does not read as a cat at all (cat_run
gifs of a wiggling blob, 2027-01-01).  This probe asks CLIP - the
text-image model Stable Diffusion uses to connect prompts to pixels.

Run in the ComfyUI venv (open_clip lives there):

    /mnt/1TBInstalledDrive/ComfyUI/.venv/bin/python \
        spikes/clip_describe_probe.py < request.json > out.json

stdin  {"images": ["a.png", ...], "texts": ["a cat", "a dog", ...]}
stdout {"results": [{"image": "a.png",
                     "scores": {"a cat": 0.71, ...},
                     "top": "a cat"}]}

scores are softmax probabilities over the offered texts (CLIP logit
scale 100, standard zero-shot).  All chatter goes to stderr - stdout
is pure JSON.
"""
import json
import sys


def main():
    import open_clip
    import torch
    from PIL import Image

    req = json.load(sys.stdin)
    if "items" in req:
        items = [(str(it["image"]), [str(t) for t in it["texts"]])
                 for it in req["items"]]
    else:
        items = [(str(p), [str(t) for t in req["texts"]])
                 for p in req["images"]]
    model, _, preprocess = open_clip.create_model_and_transforms(
        "ViT-B-16", pretrained="laion2b_s34b_b88k")
    model.eval()
    tokenizer = open_clip.get_tokenizer("ViT-B-16")

    with torch.no_grad():
        text_cache = {}
        results = []
        for path, texts in items:
            key = tuple(texts)
            if key not in text_cache:
                tf = model.encode_text(tokenizer(texts))
                tf = tf / tf.norm(dim=-1, keepdim=True)
                text_cache[key] = tf
            img = Image.open(path).convert("RGB")
            x = preprocess(img).unsqueeze(0)
            f = model.encode_image(x)
            f = f / f.norm(dim=-1, keepdim=True)
            logits = (100.0 * f @ text_cache[key].T).softmax(-1)[0]
            scores = {t: round(float(s), 4)
                      for t, s in zip(texts, logits)}
            top = max(scores, key=scores.get)
            results.append({"image": path, "scores": scores,
                            "top": top})
    json.dump({"results": results}, sys.stdout)


if __name__ == "__main__":
    main()
