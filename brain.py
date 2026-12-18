"""Pure NumPy Neural Network & Neuroevolution operators for Prisoners and Guards."""

from typing import Dict, List, Optional, Tuple
import numpy as np

# 43 base inputs + 12 compact temporal-memory features.
PRISONER_BASE_OBS_SIZE = 43
PRISONER_MEMORY_OBS_SIZE = 12
PRISONER_OBS_SIZE = PRISONER_BASE_OBS_SIZE + PRISONER_MEMORY_OBS_SIZE
PRISONER_HIDDEN_SIZE = 24
PRISONER_ACT_SIZE = 5

GUARD_OBS_SIZE = 36
GUARD_HIDDEN_SIZE = 20
GUARD_ACT_SIZE = 3


class NeuralNet:
    """Compact 2-layer MLP with tanh activations built from scratch in NumPy."""

    def __init__(
        self,
        in_size: int,
        hidden_size: int,
        out_size: int,
        rng: Optional[np.random.Generator] = None,
    ):
        self.in_size = in_size
        self.hidden_size = hidden_size
        self.out_size = out_size

        r = rng if rng is not None else np.random.default_rng()
        scale1 = np.sqrt(2.0 / (in_size + hidden_size))
        scale2 = np.sqrt(2.0 / (hidden_size + out_size))
        self.w1 = (r.standard_normal((in_size, hidden_size)) * scale1).astype(np.float32)
        self.b1 = np.zeros(hidden_size, dtype=np.float32)
        self.w2 = (r.standard_normal((hidden_size, out_size)) * scale2).astype(np.float32)
        self.b2 = np.zeros(out_size, dtype=np.float32)

    def forward(self, x: np.ndarray, return_viz: bool = False):
        # Сигналы от датчиков умножаем на веса и добавляем смещения.
        h = np.tanh(x @ self.w1 + self.b1)
        out = np.tanh(h @ self.w2 + self.b2)
        if return_viz:
            return out, {
                "inputs": x,
                "hidden": h,
                "outputs": out,
                "w1": self.w1,
                "w2": self.w2,
            }
        return out

    def clone(self) -> "NeuralNet":
        net = NeuralNet.__new__(NeuralNet)
        net.in_size = self.in_size
        net.hidden_size = self.hidden_size
        net.out_size = self.out_size
        net.w1 = self.w1.copy()
        net.b1 = self.b1.copy()
        net.w2 = self.w2.copy()
        net.b2 = self.b2.copy()
        return net

    def mutate(self, sigma: float = 0.14, rate: float = 0.22, rng: Optional[np.random.Generator] = None) -> "NeuralNet":
        r = rng if rng is not None else np.random.default_rng()
        child = self.clone()
        for arr in (child.w1, child.b1, child.w2, child.b2):
            # Маска выбирает числа, которые изменятся у потомка.
            mask = r.random(arr.shape) < rate
            noise = r.normal(0.0, sigma, size=arr.shape).astype(np.float32)
            arr[mask] += noise[mask]
            # Occasional bigger jump (8% of mutated weights) to escape local optima
            jump_mask = mask & (r.random(arr.shape) < 0.08)
            if np.any(jump_mask):
                arr[jump_mask] += r.normal(0.0, sigma * 2.5, size=arr.shape).astype(np.float32)[jump_mask]
            np.clip(arr, -4.5, 4.5, out=arr)
        return child

    @staticmethod
    def crossover(a: "NeuralNet", b: "NeuralNet", rng: Optional[np.random.Generator] = None) -> "NeuralNet":
        r = rng if rng is not None else np.random.default_rng()
        child = a.clone()
        for ca, cb in ((child.w1, b.w1), (child.b1, b.b1), (child.w2, b.w2), (child.b2, b.b2)):
            mask = r.random(ca.shape) < 0.5
            ca[mask] = cb[mask]
        return child

    def pack(self) -> np.ndarray:
        return np.concatenate([self.w1.ravel(), self.b1.ravel(), self.w2.ravel(), self.b2.ravel()])

    @classmethod
    def unpack(cls, vec: np.ndarray, in_size: int, hidden_size: int, out_size: int) -> "NeuralNet":
        # Migrate older prisoner checkpoints by inferring their input width
        # from the flat genome and zero-padding only the new input rows.
        # This preserves the old policy while evolution learns temporal inputs.
        current_size = in_size * hidden_size + hidden_size + hidden_size * out_size + out_size
        if vec.size != current_size:
            old_in_size = (vec.size - hidden_size - hidden_size * out_size - out_size) // hidden_size
            if old_in_size <= 0 or old_in_size > in_size:
                raise ValueError(f"Cannot migrate genome of size {vec.size} to input size {in_size}")
            old_w1_size = old_in_size * hidden_size
            old_w1 = vec[:old_w1_size].reshape((old_in_size, hidden_size))
            new_w1 = np.zeros((in_size, hidden_size), dtype=vec.dtype)
            new_w1[:old_in_size] = old_w1
            vec = np.concatenate([new_w1.ravel(), vec[old_w1_size:]])

        net = cls.__new__(cls)
        net.in_size = in_size
        net.hidden_size = hidden_size
        net.out_size = out_size
        i1 = in_size * hidden_size
        i2 = i1 + hidden_size
        i3 = i2 + hidden_size * out_size
        net.w1 = vec[:i1].reshape((in_size, hidden_size)).copy()
        net.b1 = vec[i1:i2].copy()
        net.w2 = vec[i2:i3].reshape((hidden_size, out_size)).copy()
        net.b2 = vec[i3:].copy()
        return net


def make_prisoner_net(rng: Optional[np.random.Generator] = None) -> NeuralNet:
    return NeuralNet(PRISONER_OBS_SIZE, PRISONER_HIDDEN_SIZE, PRISONER_ACT_SIZE, rng=rng)


def make_guard_net(rng: Optional[np.random.Generator] = None) -> NeuralNet:
    return NeuralNet(GUARD_OBS_SIZE, GUARD_HIDDEN_SIZE, GUARD_ACT_SIZE, rng=rng)


def decode_prisoner_action(out: np.ndarray) -> Dict:
    dx = float(out[0])
    dy = float(out[1])
    spd_raw = float(out[2])
    if spd_raw < -0.35:
        speed_mode = 0  # sneak
    elif spd_raw > 0.35:
        speed_mode = 2  # sprint
    else:
        speed_mode = 1  # walk
    return {
        "dx": dx,
        "dy": dy,
        "speed_mode": speed_mode,
        "interact": bool(out[3] > 0.0),
        "throw_stone": bool(out[4] > 0.35),
    }


def decode_guard_action(out: np.ndarray) -> Dict:
    return {
        "dx": float(out[0]),
        "dy": float(out[1]),
        "sprint": bool(out[2] > 0.15),
    }


def evolve_population(
    pop: List[NeuralNet],
    fitness: List[float],
    elites: int = 4,
    sigma: float = 0.14,
    rate: float = 0.22,
    rng: Optional[np.random.Generator] = None,
) -> List[NeuralNet]:
    """Elitist tournament + crossover + mutation evolutionary step."""
    r = rng if rng is not None else np.random.default_rng()
    n = len(pop)
    order = np.argsort(fitness)[::-1]
    next_pop: List[NeuralNet] = [pop[idx].clone() for idx in order[:elites]]

    # Breeding pool: top 45%
    pool_size = max(4, int(n * 0.45))
    pool = [pop[idx] for idx in order[:pool_size]]
    pool_fit = np.array([fitness[idx] for idx in order[:pool_size]], dtype=np.float64)
    # Softmax-like positive selection weights
    shifted = pool_fit - pool_fit.min() + 1.0
    probs = shifted / shifted.sum()

    while len(next_pop) < n:
        if r.random() < 0.35:
            p1, p2 = r.choice(len(pool), size=2, replace=True, p=probs)
            child = NeuralNet.crossover(pool[p1], pool[p2], rng=r).mutate(sigma=sigma, rate=rate, rng=r)
        else:
            p1 = r.choice(len(pool), p=probs)
            child = pool[p1].mutate(sigma=sigma, rate=rate, rng=r)
        next_pop.append(child)

    return next_pop
