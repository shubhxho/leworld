"""
Generate action-labeled trajectory sequences for Phase 2 training.

Each trajectory:
  - starts with a random initial scene
  - applies a sequence of actions (move, grab, cut, drop)
  - renders frames at each step
  - saves a JSON manifest with (frame_path, action, next_frame_path) triplets

Output:
  data/trajs/frames/  ← PNG frames
  data/trajs/manifest.json  ← list of {z_path, action, z_next_path, frame_path}

Run:
    python pipeline/generate_trajectories.py
"""
from __future__ import annotations
import json
import random
import sys
from pathlib import Path
from dataclasses import dataclass, field, asdict

from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).parent.parent))

OUT_DIR   = Path("data/trajs")
FRAME_DIR = OUT_DIR / "frames"
W, H = 640, 480
N_TRAJS  = 60
TRAJ_LEN = 20
random.seed(99)

ACTIONS = ["move_left", "move_right", "move_up", "move_down", "grab", "drop", "cut", "wait"]
MOVE_STEP = 30   # pixels
GRAB_RADIUS = 50


@dataclass
class Obj:
    name: str
    x: float
    y: float
    held: bool = False
    cut: bool = False
    cuttable: bool = True
    color: tuple = (200, 60, 60)
    radius: int = 22


@dataclass
class Scene:
    objects: list[Obj]
    agent_x: float = W // 2
    agent_y: float = H * 0.75
    held: str | None = None

    def apply(self, action: str) -> None:
        step = MOVE_STEP
        if action == "move_left":  self.agent_x = max(20, self.agent_x - step)
        if action == "move_right": self.agent_x = min(W-20, self.agent_x + step)
        if action == "move_up":    self.agent_y = max(20, self.agent_y - step)
        if action == "move_down":  self.agent_y = min(H-20, self.agent_y + step)
        if action == "grab" and self.held is None:
            for obj in self.objects:
                if not obj.held and self._near(obj):
                    obj.held = True
                    self.held = obj.name
                    break
        if action == "drop" and self.held:
            for obj in self.objects:
                if obj.name == self.held:
                    obj.held = False
            self.held = None
        if action == "cut" and self.held == "knife":
            for obj in self.objects:
                if obj.name != "knife" and not obj.cut and obj.cuttable and self._near(obj):
                    obj.cut = True
                    break
        # Drag held object
        if self.held:
            for obj in self.objects:
                if obj.name == self.held:
                    obj.x = self.agent_x
                    obj.y = self.agent_y

    def _near(self, obj: Obj) -> bool:
        return ((self.agent_x - obj.x)**2 + (self.agent_y - obj.y)**2)**0.5 < GRAB_RADIUS

    def render(self) -> Image.Image:
        img = Image.new("RGB", (W, H), (45, 38, 28))
        draw = ImageDraw.Draw(img)
        # Counter
        draw.rectangle([(0, H//2), (W, H)], fill=(110, 85, 55))
        draw.rectangle([(0, H//2-3), (W, H//2)], fill=(90, 68, 42))
        # Cutting board
        for obj in self.objects:
            if obj.name == "cutting_board":
                draw.rectangle(
                    [(obj.x-60, obj.y-32), (obj.x+60, obj.y+32)],
                    fill=(165, 130, 65), outline=(120, 95, 40), width=2
                )
        # Apple
        for obj in self.objects:
            if obj.name == "apple":
                col = (170, 40, 40) if obj.cut else (210, 55, 55)
                draw.ellipse([(obj.x-obj.radius, obj.y-obj.radius),
                              (obj.x+obj.radius, obj.y+obj.radius)],
                             fill=col, outline=(140, 25, 25), width=2)
                if obj.cut:
                    draw.line([(obj.x-obj.radius, obj.y), (obj.x+obj.radius, obj.y)],
                              fill=(240, 200, 180), width=3)
                if obj.held:
                    draw.ellipse([(obj.x-obj.radius-4, obj.y-obj.radius-4),
                                  (obj.x+obj.radius+4, obj.y+obj.radius+4)],
                                 outline=(255,235,80), width=2)
        # Knife
        for obj in self.objects:
            if obj.name == "knife":
                draw.polygon(
                    [(obj.x-45, obj.y), (obj.x+45, obj.y-5),
                     (obj.x+45, obj.y+5), (obj.x-45, obj.y+3)],
                    fill=(200, 205, 220), outline=(160,165,185)
                )
                draw.rectangle([(obj.x-70, obj.y-9), (obj.x-43, obj.y+9)],
                                fill=(80,55,35), outline=(55,35,20))
                if obj.held:
                    draw.rectangle([(obj.x-74, obj.y-13), (obj.x+49, obj.y+13)],
                                   outline=(255,235,80), width=2)
        # Agent
        ax, ay = int(self.agent_x), int(self.agent_y)
        draw.ellipse([(ax-8, ay-8), (ax+8, ay+8)], outline=(255,235,80), width=2)
        for dx, dy in [(-14,0),(14,0),(0,-14),(0,14)]:
            inner = (ax + dx//2, ay + dy//2)
            outer = (ax + dx, ay + dy)
            draw.line([inner, outer], fill=(255,235,80), width=1)
        return img


def scene_to_state_vec(scene: Scene) -> list[float]:
    """
    Convert a Scene to a flat state vector matching WorldState.to_tensor() layout.
    Layout: [agent_x, agent_y] + per-obj[pos_x, pos_y, held, cut, on_surface] × 3
    Positions normalized to [0,1].
    """
    vec = [scene.agent_x / W, scene.agent_y / H]
    for name in ["apple", "knife", "cutting_board"]:
        obj = next((o for o in scene.objects if o.name == name), None)
        if obj:
            vec += [obj.x / W, obj.y / H, float(obj.held), float(obj.cut), float(not obj.held)]
        else:
            vec += [0.0, 0.0, 0.0, 0.0, 1.0]
    return vec   # length 17


def rand_scene() -> Scene:
    y_lo, y_hi = H//2 + 35, H - 45
    x_lo, x_hi = 80,  W - 80
    objs = [
        Obj("apple",         random.randint(x_lo, x_hi), random.randint(y_lo, y_hi),
            color=(210,55,55), radius=22),
        Obj("knife",         random.randint(x_lo, x_hi), random.randint(y_lo, y_hi),
            color=(200,205,220), radius=5, cuttable=False),
        Obj("cutting_board", random.randint(x_lo+60, x_hi-60), random.randint(y_lo, y_hi),
            color=(165,130,65), cuttable=False),
    ]
    ax = random.randint(x_lo, x_hi)
    ay = random.randint(y_lo - 40, y_hi)
    return Scene(objects=objs, agent_x=ax, agent_y=ay)


def smart_action(scene: Scene) -> str:
    """Heuristic: bias toward task-relevant actions for richer training data."""
    r = random.random()
    if scene.held is None:
        if r < 0.4:
            return random.choice(["move_left","move_right","move_up","move_down"])
        elif r < 0.7:
            return "grab"
        else:
            return random.choice(ACTIONS)
    else:
        if scene.held == "knife" and r < 0.3:
            return "cut"
        elif r < 0.2:
            return "drop"
        else:
            return random.choice(["move_left","move_right","move_up","move_down"])


def main() -> None:
    FRAME_DIR.mkdir(parents=True, exist_ok=True)

    manifest = []
    frame_id = 0

    for traj_i in range(N_TRAJS):
        scene = rand_scene()
        prev_path = None
        prev_state = None

        for step in range(TRAJ_LEN):
            action = smart_action(scene)
            state_before = scene_to_state_vec(scene)
            frame_before = scene.render()

            path = FRAME_DIR / f"t{traj_i:03d}_s{step:03d}.png"
            frame_before.save(path)
            cur_path = str(path)

            if prev_path is not None:
                manifest.append({
                    "frame":       prev_path,
                    "action":      action,
                    "next_frame":  cur_path,
                    "traj_id":     traj_i,
                    "step":        step,
                    "state":       prev_state,       # state BEFORE action
                    "next_state":  state_before,     # state AFTER prev action
                })

            scene.apply(action)
            prev_path = cur_path
            prev_state = state_before
            frame_id += 1

        print(f"\r  Traj {traj_i+1}/{N_TRAJS}", end="", flush=True)

    print(f"\nGenerated {frame_id} frames, {len(manifest)} triplets")

    with open(OUT_DIR / "manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"Manifest → {OUT_DIR}/manifest.json")


if __name__ == "__main__":
    main()
