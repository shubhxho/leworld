"""
Action definitions and keyboard mappings.
Phase 2: replace one-hot vectors with learned embeddings.
"""
import pygame

ACTIONS: dict[str, int] = {
    "wait":       0,
    "move_left":  1,
    "move_right": 2,
    "move_up":    3,
    "move_down":  4,
    "grab":       5,
    "drop":       6,
    "cut":        7,
}

ACTION_NAMES = {v: k for k, v in ACTIONS.items()}
ACTION_DIM = len(ACTIONS)

KEYBOARD_MAP: dict[int, str] = {
    pygame.K_LEFT:  "move_left",
    pygame.K_RIGHT: "move_right",
    pygame.K_UP:    "move_up",
    pygame.K_DOWN:  "move_down",
    pygame.K_a:     "move_left",
    pygame.K_d:     "move_right",
    pygame.K_w:     "move_up",
    pygame.K_s:     "move_down",
    pygame.K_g:     "grab",
    pygame.K_f:     "drop",
    pygame.K_c:     "cut",
    pygame.K_SPACE: "wait",
}


def action_to_vector(action_name: str) -> list[float]:
    """One-hot encode an action. Phase 2: swap for learned embeddings."""
    v = [0.0] * ACTION_DIM
    v[ACTIONS[action_name]] = 1.0
    return v


def poll_keyboard() -> str | None:
    """
    Returns the action name for the first relevant key currently held,
    or None if no action key is pressed.
    """
    keys = pygame.key.get_pressed()
    for key, action in KEYBOARD_MAP.items():
        if keys[key]:
            return action
    return None
