import numpy as np

from camhealth.data import procedural_scene, random_view


def scene(seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return random_view(procedural_scene(rng), rng)
