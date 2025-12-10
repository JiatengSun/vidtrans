import argparse
from pathlib import Path
import torch
import open_clip
from PIL import Image

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--thumbs-dir", required=True,
                    help="Folder with thumbnails (jpgs from extract_and_mosaic.py or ffmpeg)")
    ap.add_argument("--model", default="ViT-L-14", help="CLIP backbone (e.g., ViT-L-14, ViT-g-14)")
    ap.add_argument("--pretrained-local", default=None,
                    help="Path to local safetensors checkpoint, or leave empty to auto-download")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--topk", type=int, default=5, help="How many labels to show per frame")
    args = ap.parse_args()

    # ------------------------
    # Load CLIP
    # ------------------------
    if args.pretrained_local:
        model, _, preprocess = open_clip.create_model_and_transforms(
            args.model, pretrained=args.pretrained_local
        )
    else:
        model, _, preprocess = open_clip.create_model_and_transforms(
            args.model, pretrained="openai"
        )
    tokenizer = open_clip.get_tokenizer(args.model)
    model = model.to(args.device).eval()

    # ------------------------
    # Define candidate labels
    # ------------------------
    candidate_texts = [
        "a living room",
        "a kitchen",
        "a bedroom",
        "a street outside",
        "a park",
        "an office",
        "two people talking",
        "a group of friends",
        "night time",
        "day time",
        "close-up face",
        "wide shot",
        "indoor scene",
        "outdoor scene"
    ]

    text_tokens = tokenizer(candidate_texts).to(args.device)
    with torch.no_grad():
        text_emb = model.encode_text(text_tokens)
        text_emb /= text_emb.norm(dim=-1, keepdim=True)

    # ------------------------
    # Process thumbnails
    # ------------------------
    thumbs = sorted(Path(args.thumbs_dir).glob("*.jpg"))
    if not thumbs:
        print(f"No thumbnails found in {args.thumbs_dir}")
        return

    for thumb in thumbs:
        img = preprocess(Image.open(thumb)).unsqueeze(0).to(args.device)
        with torch.no_grad():
            img_emb = model.encode_image(img)
            img_emb /= img_emb.norm(dim=-1, keepdim=True)
            sims = (img_emb @ text_emb.T)[0].cpu()

        topk_idx = sims.topk(args.topk).indices.tolist()
        print(f"\n=== {thumb.name} ===")
        for i in topk_idx:
            print(f"  {candidate_texts[i]} : {sims[i]:.3f}")

if __name__ == "__main__":
    main()
