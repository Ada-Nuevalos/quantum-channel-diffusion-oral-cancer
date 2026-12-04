"""
Definition of the quantum depolarizing channel and image forward-process utilities.
`DepolarizingDiffusion` implements a channel-based forward process that corrupts clean
images according to a time parameter t. It also provides methods for computing process
statistics, including the probability of measuring |1⟩, the mean, and the variance.

SCHEDULE:
    γ̄_t = 1 - t/T   (lineal, de 1 a 0)
    Pixel encoding: θ = πv/255
    P(|1⟩|v,t) = (1 - γ̄_t·cos(θ)) / 2
    x_t = 2k/n_shots - 1,  k ~ Binomial(n_shots, P)
"""

import argparse
import numpy as np
from pathlib import Path
from scipy import stats as scipy_stats
try:
    from PIL import Image
    HAS_PIL = True
except ImportError:
    HAS_PIL = False

try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False



# --- Quantum depolarizing channel ---
class DepolarizingDiffusion:
    """
    Forward process based on the quantum depolarizing channel.
    """

    def __init__(self, T: int = 1000, n_shots: int = None):
        self.T = T
        self.n_shots = n_shots
        t_arr        = np.arange(T + 1, dtype=np.float64)
        self._gammas = 1.0 - t_arr / T
        # c is the mixing factor between consecutive steps.
        # c_t = γ̄_t / γ̄_{t-1} 
        c        = np.ones(T + 1, dtype=np.float64)
        c[1:]    = self._gammas[1:] / (self._gammas[:-1] + 1e-12) # Avoid division by zero.
        self._pt = np.clip((3.0 / 4.0) * (1.0 - c), 0.0, 0.75) # Depolarization probability.
        self._pt[0] = 0.0 # No depolarization at t=0.

    # ─────────────────────────────────────────────────────────
    # SCHEDULE AND BASIC PROPERTIES
    # ─────────────────────────────────────────────────────────

    def gamma_bar(self, t) -> np.ndarray:
        """
        Mixing factor at timestep t.
        
        γ̄_t ∈ [0, 1] controls how much information from the original state is preserved.
        """
        t_arr = np.asarray(t, dtype=np.int64).clip(0, self.T)
        return self._gammas[t_arr]


    # ─────────────────────────────────────────────────────────
    # BORN RULE AND DEPOLARIZING-PROCESS STATISTICS
    # ─────────────────────────────────────────────────────────

    def P_one(self, pixel_value, t) -> np.ndarray:
        """
        Probability of measuring |1⟩ according to the Born rule.
        
        Encodes a pixel value in [0, 255] as an angle θ = πv/255 and computes
        P(|1⟩|v,t) for the depolarized state at time t.
        """
        theta = np.pi * np.asarray(pixel_value, dtype=np.float64) / 255.0
        return np.clip((1.0 - self.gamma_bar(t) * np.cos(theta)) / 2.0,
                       0.0, 1.0)

    def mean_xt(self, pixel_value, t) -> np.ndarray:
        return 2.0 * self.P_one(pixel_value, t) - 1.0

    def variance_xt(self, pixel_value, t) -> np.ndarray:
        P = self.P_one(pixel_value, t)
        return (4.0 / self.n_shots) * P * (1.0 - P)

    def skewness_xt(self, pixel_value, t) -> np.ndarray:
        P = self.P_one(pixel_value, t)
        return (1.0 - 2.0 * P) / np.sqrt(
            self.n_shots * P * (1.0 - P) + 1e-12)

    # ─────────────────────────────────────────────────────────
    # FORWARD PROCESS
    # ─────────────────────────────────────────────────────────

    def forward(self, x0: np.ndarray, t) -> np.ndarray:
        """
        Quantum forward process: sample x_t from x_0.

        Algorithm:
        1. Map x_0 ∈ [-1,1] to pixel values in [0,255].
        2. Encode each pixel as an angle θ = πv/255.
        3. Compute P(|1⟩|v,t) using the Born rule.
        4. Sample k ~ Binomial(n_shots, P).
        5. Decode x_t = 2k/n_shots - 1 ∈ [-1,1].
        """
        if np.ndim(t) == 0 and int(t) == 0:
            return x0.copy().astype(np.float32)

        pixels = np.round((x0 + 1.0) / 2.0 * 255.0).clip(0, 255)

        if np.ndim(t) > 0:
            t_exp = np.asarray(t, dtype=np.int64)
            for _ in range(x0.ndim - 1):
                t_exp = t_exp[..., np.newaxis]
        else:
            t_exp = int(t)

        P = self.P_one(pixels, t_exp)
        k = np.random.binomial(self.n_shots, P)
        return ((2.0 * k / self.n_shots) - 1.0).astype(np.float32)

    def forward_torch(self, x0: "torch.Tensor", t) -> "torch.Tensor":
        if not HAS_TORCH:
            raise RuntimeError("PyTorch is not available.")
        device = x0.device
        t_np   = t.cpu().numpy() if isinstance(t, torch.Tensor) else t
        return torch.from_numpy(
            self.forward(x0.detach().cpu().numpy(), t_np)
        ).to(device)

    # ─────────────────────────────────────────────────────────
    # TRAINING UTILITIES
    # ─────────────────────────────────────────────────────────

    def get_training_batch(self, x0: np.ndarray) -> tuple:
        B     = x0.shape[0]
        t_vec = np.random.randint(0, self.T+1, size=B)
        x_t   = self.forward(x0, t_vec)
        return x_t, t_vec, x0.astype(np.float32)

    def get_training_batch_torch(self, x0: "torch.Tensor") -> tuple:
        """
        Create a training batch using PyTorch tensors.
        
        Convert x0 to NumPy, apply the forward process, and return PyTorch tensors.
        Returns (x_t, t, x0), used to compute:
            loss = MSE(model(x_t, t), x0)
        """
        if not HAS_TORCH:
            raise RuntimeError("PyTorch is not available.")
        device          = x0.device
        x_t_np, t_np, x0_np = self.get_training_batch(
            x0.detach().cpu().numpy()
        )
        return (
            torch.from_numpy(x_t_np).to(device),
            torch.from_numpy(t_np).long().to(device),
            torch.from_numpy(x0_np).to(device),
        )

    # ─────────────────────────────────────────────────────────
    # PRIOR (x_T): distribution at the final timestep
    # ─────────────────────────────────────────────────────────

    def sample_prior(self, shape: tuple) -> np.ndarray:
        """
        Sample from the prior x_T (the fully depolarized state).
        
        At t=T, the state is I/2 (maximally mixed).
        Sample k ~ Binomial(n_shots, 0.5) for each pixel.
        """
        k = np.random.binomial(self.n_shots, 0.5, size=shape)
        return ((2.0 * k / self.n_shots) - 1.0).astype(np.float32)

    def sample_prior_torch(self, shape: tuple,
                           device: str = "cpu") -> "torch.Tensor":
        if not HAS_TORCH:
            raise RuntimeError("PyTorch is not available.")
        return torch.from_numpy(self.sample_prior(shape)).to(device)

# ───Image loading and conversion utilities───────────────────────────────
def load_image(path: str, size: int = 256) -> np.ndarray:
    if not HAS_PIL:
        raise RuntimeError("Install Pillow with `pip install Pillow`.")
    img = (Image.open(path)
                .convert("RGB")
                .resize((size, size), Image.LANCZOS))
    return np.array(img, dtype=np.float32) / 127.5 - 1.0


def to_uint8(arr: np.ndarray) -> np.ndarray:
    if arr.ndim == 3 and arr.shape[0] in (1, 3):
        arr = arr.transpose(1, 2, 0)
    return ((arr + 1.0) * 127.5).clip(0, 255).astype(np.uint8)


def to_pil(arr: np.ndarray) -> "Image.Image":
    if not HAS_PIL:
        raise RuntimeError("Install Pillow with `pip install Pillow`.")
    return Image.fromarray(to_uint8(arr))

