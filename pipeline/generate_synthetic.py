"""
Generates synthetic kitchen-scene frames for Phase 1 bootstrapping.

Produces ~200 PNG images with randomized object positions/states.
Run this if you don't have a real dataset yet:

    python pipeline/generate_synthetic.py

Output: data/frames/*.png
"""
from __future__ import annotations
import random
import sys
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

# Make sure project root is importable
sys.path.insert(0, str(Path(__file__).parent.parent))

OUT_DIR = Path(__file__).parent.parent / "data" / "frames"
W, H = 640, 480
N_FRAMES = 250
random.seed(42)


def draw_frame(
    apple_pos: tuple[int, int],
    knife_pos: tuple[int, int],
    board_pos: tuple[int, int],
    apple_cut: bool = False,
    apple_held: bool = False,
    knife_held: bool = False,
    agent_pos: tuple[int, int] = (320, 400),
) -> Image.Image:
    img = Image.new("RGB", (W, H), color=(45, 38, 28))   # dark wood background
    draw = ImageDraw.Draw(img)

    # Counter surface
    draw.rectangle([(0, H // 2), (W, H)], fill=(110, 85, 55))
    draw.rectangle([(0, H // 2 - 4), (W, H // 2)], fill=(90, 68, 42))

    # Ambient gradient stripes (simulate lighting)
    for i in range(0, W, 40):
        alpha_val = 10 + (i % 80) // 4
        draw.rectangle([(i, H // 2), (i + 20, H)], fill=(120 + alpha_val, 92 + alpha_val, 60))

    # Cutting board
    bx, by = board_pos
    draw.rectangle([(bx - 55, by - 30), (bx + 55, by + 30)], fill=(165, 130, 65), outline=(130, 100, 45), width=2)
    # Board grain lines
    for offset in range(-40, 50, 10):
        draw.line([(bx - 55, by + offset), (bx + 55, by + offset)], fill=(150, 118, 58), width=1)

    # Apple
    ax, ay = apple_pos
    apple_color = (195, 42, 42) if not apple_cut else (210, 65, 42)
    draw.ellipse([(ax - 22, ay - 20), (ax + 22, ay + 20)], fill=apple_color, outline=(160, 30, 30), width=2)
    # Apple stem
    draw.line([(ax, ay - 20), (ax, ay - 30)], fill=(80, 55, 20), width=2)
    draw.line([(ax, ay - 28), (ax + 8, ay - 22)], fill=(70, 110, 40), width=2)
    if apple_cut:
        # Cut line across the apple
        draw.line([(ax - 24, ay), (ax + 24, ay)], fill=(240, 200, 180), width=3)
        draw.ellipse([(ax - 10, ay - 8), (ax + 10, ay + 8)], fill=(240, 200, 180))
    if apple_held:
        # Highlight ring
        draw.ellipse([(ax - 26, ay - 24), (ax + 26, ay + 24)], outline=(255, 235, 80), width=2)

    # Knife
    kx, ky = knife_pos
    # Blade
    draw.polygon(
        [(kx - 40, ky), (kx + 40, ky - 5), (kx + 40, ky + 5), (kx - 40, ky + 3)],
        fill=(200, 205, 220), outline=(160, 165, 185),
    )
    # Handle
    draw.rectangle([(kx - 65, ky - 8), (kx - 38, ky + 8)], fill=(80, 55, 35), outline=(60, 40, 25), width=1)
    if knife_held:
        draw.rectangle([(kx - 68, ky - 11), (kx + 43, ky + 11)], outline=(255, 235, 80), width=2)

    # Agent cursor
    agx, agy = agent_pos
    draw.ellipse([(agx - 8, agy - 8), (agx + 8, agy + 8)], outline=(255, 235, 80), width=2)
    draw.line([(agx - 14, agy), (agx - 9, agy)], fill=(255, 235, 80), width=1)
    draw.line([(agx + 9, agy), (agx + 14, agy)], fill=(255, 235, 80), width=1)
    draw.line([(agx, agy - 14), (agx, agy - 9)], fill=(255, 235, 80), width=1)
    draw.line([(agx, agy + 9), (agx, agy + 14)], fill=(255, 235, 80), width=1)

    return img


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Region constraints (objects stay on counter: y in [H//2+20, H-30])
    y_lo, y_hi = H // 2 + 30, H - 40
    x_lo, x_hi = 60, W - 60

    count = 0
    for i in range(N_FRAMES):
        apple_cut  = i > N_FRAMES * 0.6 and random.random() < 0.5
        apple_held = not apple_cut and random.random() < 0.25
        knife_held = not apple_held and random.random() < 0.2

        apple_pos = (random.randint(x_lo, x_hi), random.randint(y_lo, y_hi))
        knife_pos = (random.randint(x_lo, x_hi), random.randint(y_lo, y_hi))
        board_pos = (random.randint(x_lo + 60, x_hi - 60), random.randint(y_lo, y_hi))
        agent_pos = (random.randint(x_lo, x_hi), random.randint(y_lo - 40, y_hi))

        img = draw_frame(
            apple_pos=apple_pos,
            knife_pos=knife_pos,
            board_pos=board_pos,
            apple_cut=apple_cut,
            apple_held=apple_held,
            knife_held=knife_held,
            agent_pos=agent_pos,
        )

        fname = OUT_DIR / f"frame_{i:04d}.png"
        img.save(fname)
        count += 1
        print(f"\r  {count}/{N_FRAMES} frames", end="", flush=True)

    print(f"\nDone. {count} frames saved to {OUT_DIR}")


if __name__ == "__main__":
    main()
