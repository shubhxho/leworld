"""
World state: structured object tracking + latent vector z.

The structured dict is the ground truth for object identity and state.
The latent z drives visual retrieval and will drive the learned predictor in Phase 2.
Never try to decode object state from z — maintain it explicitly here.
"""
from __future__ import annotations
from collections import deque
from dataclasses import dataclass, field
import torch


@dataclass
class ObjectState:
    name: str
    pos: list[float]          # [x, y] normalized 0–1
    held: bool = False
    cut: bool = False
    on_surface: bool = True
    cuttable: bool = True


class WorldState:
    MOVE_STEP = 0.05
    GRAB_RADIUS = 0.12

    def __init__(self, z_dim: int = 256):
        self.z_dim = z_dim
        self.step = 0
        self.history: deque[tuple[torch.Tensor, list[float], str | None]] = deque(maxlen=30)

        # Latent state — starts at origin, encoder will set a real value at load
        self.z = torch.zeros(z_dim)

        # Agent position in normalized [0, 1] x [0, 1] space
        self.agent_pos: list[float] = [0.5, 0.8]
        self.held_object: str | None = None

        # Scene objects
        self.objects: dict[str, ObjectState] = {
            "apple": ObjectState(
                name="apple", pos=[0.25, 0.55], cuttable=True
            ),
            "knife": ObjectState(
                name="knife", pos=[0.65, 0.45], cuttable=False
            ),
            "cutting_board": ObjectState(
                name="cutting_board", pos=[0.50, 0.60], cuttable=False
            ),
        }

        self.last_action = "wait"
        self.last_event: str | None = None  # e.g. "grabbed apple", "cut apple"

    # ------------------------------------------------------------------
    # Core action dispatcher
    # ------------------------------------------------------------------

    def apply_action(self, action_name: str) -> None:
        # Save undo snapshot
        self.history.append((
            self.z.clone(),
            list(self.agent_pos),
            self.held_object,
        ))

        self.last_action = action_name
        self.last_event = None

        if action_name == "move_left":
            self.agent_pos[0] = max(0.0, self.agent_pos[0] - self.MOVE_STEP)
        elif action_name == "move_right":
            self.agent_pos[0] = min(1.0, self.agent_pos[0] + self.MOVE_STEP)
        elif action_name == "move_up":
            self.agent_pos[1] = max(0.0, self.agent_pos[1] - self.MOVE_STEP)
        elif action_name == "move_down":
            self.agent_pos[1] = min(1.0, self.agent_pos[1] + self.MOVE_STEP)
        elif action_name == "grab":
            self._try_grab()
        elif action_name == "drop":
            self._try_drop()
        elif action_name == "cut":
            self._try_cut()
        # "wait" → nothing

        # Drag held object with agent
        if self.held_object and self.held_object in self.objects:
            obj = self.objects[self.held_object]
            obj.pos[0] = self.agent_pos[0]
            obj.pos[1] = self.agent_pos[1]

        self.step += 1

    # ------------------------------------------------------------------
    # Object interactions
    # ------------------------------------------------------------------

    def _try_grab(self) -> None:
        if self.held_object:
            return  # already holding something
        for name, obj in self.objects.items():
            if not obj.held and self._near(obj.pos):
                obj.held = True
                obj.on_surface = False
                self.held_object = name
                self.last_event = f"grabbed {name}"
                return

    def _try_drop(self) -> None:
        if self.held_object and self.held_object in self.objects:
            name = self.held_object
            obj = self.objects[name]
            obj.held = False
            obj.on_surface = True
            self.held_object = None
            self.last_event = f"dropped {name}"

    def _try_cut(self) -> None:
        if self.held_object != "knife":
            self.last_event = "need knife to cut"
            return
        for name, obj in self.objects.items():
            if name != "knife" and obj.cuttable and not obj.cut and self._near(obj.pos):
                obj.cut = True
                self.last_event = f"cut {name}"
                return
        self.last_event = "nothing to cut nearby"

    def _near(self, pos: list[float]) -> bool:
        dx = self.agent_pos[0] - pos[0]
        dy = self.agent_pos[1] - pos[1]
        return (dx * dx + dy * dy) ** 0.5 < self.GRAB_RADIUS

    # ------------------------------------------------------------------
    # Undo
    # ------------------------------------------------------------------

    def undo(self) -> None:
        if not self.history:
            return
        z_prev, pos_prev, held_prev = self.history.pop()
        self.z = z_prev
        self.agent_pos = pos_prev
        # Restore hold state
        if self.held_object and self.held_object not in (held_prev or ""):
            if self.held_object in self.objects:
                self.objects[self.held_object].held = False
                self.objects[self.held_object].on_surface = True
        self.held_object = held_prev
        if held_prev and held_prev in self.objects:
            self.objects[held_prev].held = True
        self.step = max(0, self.step - 1)
        self.last_event = "undo"

    # ------------------------------------------------------------------
    # State tensor (for neural conditioning)
    # ------------------------------------------------------------------

    # Canonical object order must match StateEncoder.OBJ_NAMES
    OBJ_NAMES = ["apple", "knife", "cutting_board"]

    def to_tensor(self) -> torch.Tensor:
        """
        Convert structured world state → float32 tensor [STATE_DIM=17].
        Used as conditioning input to the predictor (state-aware causality).

        Layout:
          [0:2]  agent_pos (x, y)
          per object × 3:
            [+0:+2]  obj.pos
            [+2]     obj.held
            [+3]     obj.cut
            [+4]     obj.on_surface
        """
        parts: list[float] = list(self.agent_pos)
        for name in self.OBJ_NAMES:
            if name in self.objects:
                obj = self.objects[name]
                parts.extend(obj.pos)
                parts.append(float(obj.held))
                parts.append(float(obj.cut))
                parts.append(float(obj.on_surface))
            else:
                parts.extend([0.0, 0.0, 0.0, 0.0, 0.0])
        return torch.tensor(parts, dtype=torch.float32)  # [17]

    @staticmethod
    def state_dim() -> int:
        return 17  # 2 + 3*5

    # ------------------------------------------------------------------
    # Success / failure signal
    # ------------------------------------------------------------------

    @property
    def last_action_succeeded(self) -> bool:
        """True if the last action had a meaningful effect on the world."""
        if self.last_event is None:
            return False
        fail_keywords = ["need", "nothing", "already"]
        return not any(kw in (self.last_event or "") for kw in fail_keywords)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def scene_description(self) -> str:
        parts = []
        for name, obj in self.objects.items():
            tags = []
            if obj.held:    tags.append("held")
            if obj.cut:     tags.append("cut")
            if obj.on_surface and not obj.held: tags.append("on surface")
            parts.append(f"{name}[{','.join(tags) or 'free'}]")
        return " | ".join(parts)
