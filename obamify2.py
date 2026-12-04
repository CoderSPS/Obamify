import numpy as np
from PIL import Image


def create_morph(
    source_path: str,
    target_path: str,
    output_gif: str = "obamified.gif",
    size: int = 512,
    proximity_weight: float = 0.35,
    swirl_strength: float = 0.2,
    iterations: int = 40,
    frames: int = 50,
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
    rgb_w = np.sqrt(np.array([0.3, 0.59, 0.11], dtype=np.float32))
    pos_w = np.sqrt(proximity_weight)
    src_features = np.hstack((src_colors * rgb_w, coords * pos_w))
    tgt_features = np.hstack((tgt_colors * rgb_w, coords * pos_w))
    mapping = np.arange(n_pixels)
    rng = np.random.default_rng(42)

    print(f"matching the pixels")
    for _ in range(iterations):
        direction = rng.normal(size=5).astype(np.float32)
        direction /= np.linalg.norm(direction)

        src_proj = src_features[mapping] @ direction
        tgt_proj = tgt_features @ direction

        src_order = np.argsort(src_proj)
        tgt_order = np.argsort(tgt_proj)

        new_mapping = np.empty_like(mapping)
        new_mapping[tgt_order] = mapping[src_order]
        mapping = new_mapping

    inv_mapping = np.argsort(mapping)
    start_pos = coords
    end_pos = coords[inv_mapping]
    delta = end_pos - start_pos
    perp = np.column_stack((-delta[:, 1], delta[:, 0]))
    draw_order = np.argsort(np.sum(delta**2, axis=1))
    start_pos = start_pos[draw_order]
    end_pos = end_pos[draw_order]
    perp = perp[draw_order]
    ordered_rgb = (src_colors[draw_order] * 255).astype(np.uint8)

    print("Generating...")
    gif_frames = []
    for f in range(frames):
        t = f / (frames - 1)
        ease_t = 0.5 - 0.5 * np.cos(np.pi * t)
        arc = swirl_strength * np.sin(np.pi * ease_t)

        current_pos = (1 - ease_t) * start_pos + ease_t * end_pos + arc * perp
        grid_coords = np.clip(np.round(current_pos * (size - 1)), 0, size - 1).astype(int)

        canvas = np.zeros((size, size, 3), dtype=np.uint8)
        canvas[grid_coords[:, 0], grid_coords[:, 1]] = ordered_rgb

        display_size = max(512, size)
        frame_img = Image.fromarray(canvas).resize((display_size, display_size), Image.NEAREST)
        gif_frames.append(frame_img)

    gif_frames = [gif_frames[0]] * 10 + gif_frames + [gif_frames[-1]] * 15
    gif_frames[0].save(
        output_gif,
        save_all=True,
        append_images=gif_frames[1:],
        duration=40,
        loop=0,
    )

    print(f"GIF saved YAYYYYY")


if __name__ == "__main__":
    create_morph(
        source_path="OG.jpg", target_path="goal.jpg", output_gif="obamified.gif", size=512, proximity_weight=0.35, swirl_strength=0.2, iterations=40, frames=50,
    )