import cv2
import numpy as np
import os
from tqdm import tqdm

def lsb_embed(img: np.ndarray, message_bits: np.ndarray, rate: float = 1.0) -> np.ndarray:
    """
    Embed message bits into least significant bits of an image.
    rate: fraction of available LSB positions to modify (0..1)
    """
    flat_img = img.flatten().astype(np.uint8)
    total_bits = flat_img.size
    num_embed = int(total_bits * rate)

    # only modify part of the image if rate < 1
    indices = np.arange(total_bits)
    np.random.shuffle(indices)
    indices = indices[:num_embed]

    mask = np.uint8(0xFE)
    flat_img[indices] = (flat_img[indices] & mask) | message_bits[:num_embed]
    return flat_img.reshape(img.shape)

def generate_random_message(num_bits: int, seed: int = None) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(0, 2, num_bits, dtype=np.uint8)

# ----------- CONFIG ------------
cover_dir = "data/clean"
stego_dir = "data/stego"
embedding_rate = 0.5   # fraction of pixels used for embedding
random_seed = 42       # set None for non-deterministic
# --------------------------------

os.makedirs(stego_dir, exist_ok=True)

print(f"Embedding rate: {embedding_rate*100:.1f}%")
print(f"Input folder:  {cover_dir}")
print(f"Output folder: {stego_dir}")

files = [f for f in os.listdir(cover_dir) if f.lower().endswith(('.png', '.bmp', '.jpg', '.jpeg'))]

for file in tqdm(files, desc="Embedding"):
    path = os.path.join(cover_dir, file)
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        print(f"Skipping {file} (failed to read)")
        continue

    num_bits = img.shape[0] * img.shape[1] * img.shape[2]
    message_bits = generate_random_message(num_bits, seed=random_seed)

    stego = lsb_embed(img, message_bits, rate=embedding_rate)

    out_path = os.path.join(stego_dir, os.path.splitext(file)[0] + "_stego.png")
    cv2.imwrite(out_path, stego)

print("✅ Done — all stego images saved.")

