from tkinter import Frame

import numpy as np
from PIL import Image

from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

def create_pixel_morph(
    source_path: str,
    target_path: str,
    output_gif: str = "morph.gif",
    size: int = 64,
    proximity_weight: float = 0.5,
    frames: int = 40,
):

    src_img = Image.open(source_path).convert("RGB").resize((size, size))
    tgt_img = Image.open(target_path).convert("RGB").resize((size, size))

    src_pixels = np.array(src_img, dtype=np.float32) / 255.0
    tgt_pixels = np.array(tgt_img, dtype=np.float32) / 255.0

    n_pixels = size * size
    src_colors = src_pixels.reshape((n_pixels, 3))
    tgt_colors = tgt_pixels.reshape((n_pixels, 3))

    y_coords, x_coords = np.divmod(np.arange(n_pixels), size)
    coords = np.column_stack((y_coords, x_coords)).astype(np.float32) / size

    color_cost = cdist(src_colors, tgt_colors, metric="sqeuclidean")
    dist_cost = cdist(coords, coords, metric="sqeuclidean")

    total_cost = color_cost + (proximity_weight * dist_cost)

    print("Computing optimal pixel mapping...")
    _, col_ind = linear_sum_assignment(total_cost)

    start_pos = coords
    end_pos = coords[col_ind]

    print("Generating frames...")
    gif_frames = []
    for f in range(frames):
        t = f / (frames - 1)
        ease_t = 0.5 - 0.5 * np.cos(np.pi * t)
        current_pos = (1 - ease_t) * start_pos + ease_t * end_pos

        grid_coords = np.clip(np.round(current_pos * (size - 1)), 0, size - 1).astype(int)

        canvas = np.zeros((size, size, 3), dtype=np.uint8)
        canvas[grid_coords[:, 0], grid_coords[:, 1]] = (src_colors * 255).astype(np.uint8)

        frame_img = Image.fromarray(canvas) .resize((size * 6, size * 6), Image.NEAREST)
        gif_frames.append(frame_img)

    gif_frames = [gif_frames[0]] * 10 + gif_frames + [gif_frames[-1]] * 15
    gif_frames[0].save(
        output_gif,
        save_all=True,
        append_images=gif_frames[1:],
        duration=40,
        loop=0,
    )

    print(f"Pixel morph GIF saved as {output_gif}")

if __name__ == "__main__":
    create_pixel_morph(
        source_path="veddy.jpg",
        target_path="obama.jpg",
        output_gif="obamify_result.gif",
        size=64,
        proximity_weight=0.4,
        frames=45,
    )