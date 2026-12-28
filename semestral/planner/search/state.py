from dataclasses import dataclass

@dataclass(frozen=True)
class SearchState:
    s : float        # Progress along the path [m]
    phi : float      # Rotation around the hoop normal [rad]
    u : float = 0.0  # Lateral offset along local X [m]
    v : float = 0.0  # Lateral offset along local Y [m]