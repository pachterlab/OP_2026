#!/usr/bin/env python3
"""Replace PerturbNet's TF1 VAE with a PyTorch drop-in replacement.

PerturbNet's data_vae/vae.py uses TF1 API (tf.Session, tf.placeholder,
tensorflow.distributions). TF1 does not support Python 3.10+, so we replace
the file with a minimal PyTorch VAE that exposes the same interface used by
our benchmark:

    vae = VAE(num_cells_train, x_dimension, z_dimension, learning_rate,
              inflate_size_1, inflate_size_2, dropout_rate, device)
    vae.train_np(train_data, use_validation, valid_data, n_epochs,
                 batch_size, early_stop_limit, threshold, verbose)
    vae.encode_mean(x_np)  → np.ndarray (n, z_dim)
    vae.decode(z_np)        → np.ndarray (n, x_dim)
    vae.train_loss          → list[float]
    vae.valid_loss          → list[float]
"""

import importlib.util
import pathlib
import sys

spec = importlib.util.find_spec("perturbnet")
if spec is None:
    print("[skip] perturbnet not installed", file=sys.stderr)
    raise SystemExit(0)

pkg_dir = pathlib.Path(spec.submodule_search_locations[0])
vae_path = pkg_dir / "data_vae" / "vae.py"
if not vae_path.exists():
    print(f"[skip] {vae_path} not found", file=sys.stderr)
    raise SystemExit(0)

if "torch" in vae_path.read_text():
    print(f"[skip] {vae_path} already patched (PyTorch VAE present)")
    raise SystemExit(0)

PYTORCH_VAE = '''\
"""PyTorch VAE replacing PerturbNet's TF1 vae.py (patched by patch_perturbnet_vae.py)."""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class VAE:
    """Minimal PyTorch VAE matching the interface used by perturbnet benchmarks."""

    def __init__(
        self,
        num_cells_train,  # unused in PyTorch version
        x_dimension,
        z_dimension=10,
        learning_rate=1e-3,
        inflate_size_1=64,
        inflate_size_2=128,
        dropout_rate=0.1,
        device="cpu",
        **kwargs,
    ):
        self.x_dim = x_dimension
        self.z_dim = z_dimension
        self.device = torch.device(device) if isinstance(device, str) else device

        self._enc = nn.Sequential(
            nn.Linear(x_dimension, inflate_size_1),
            nn.BatchNorm1d(inflate_size_1),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(inflate_size_1, inflate_size_2),
            nn.BatchNorm1d(inflate_size_2),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
        ).to(self.device)
        self._mu = nn.Linear(inflate_size_2, z_dimension).to(self.device)
        self._logvar = nn.Linear(inflate_size_2, z_dimension).to(self.device)

        self._dec = nn.Sequential(
            nn.Linear(z_dimension, inflate_size_2),
            nn.BatchNorm1d(inflate_size_2),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(inflate_size_2, inflate_size_1),
            nn.BatchNorm1d(inflate_size_1),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(inflate_size_1, x_dimension),
        ).to(self.device)

        self._opt = torch.optim.Adam(
            list(self._enc.parameters())
            + list(self._mu.parameters())
            + list(self._logvar.parameters())
            + list(self._dec.parameters()),
            lr=learning_rate,
        )

        self.train_loss: list[float] = []
        self.valid_loss: list[float] = []

    # ------------------------------------------------------------------
    def _forward(self, x):
        h = self._enc(x)
        mu, lv = self._mu(h), self._logvar(h)
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * lv)
        recon = self._dec(z)
        recon_loss = F.mse_loss(recon, x, reduction="sum") / x.shape[0]
        kl = -0.5 * (1 + lv - mu.pow(2) - lv.exp()).sum() / x.shape[0]
        return recon_loss + kl

    def _eval_loss(self, x_np):
        self._set_eval()
        with torch.no_grad():
            x = torch.tensor(x_np, dtype=torch.float32, device=self.device)
            return self._forward(x).item()

    def _set_train(self):
        for m in (self._enc, self._mu, self._logvar, self._dec):
            m.train()

    def _set_eval(self):
        for m in (self._enc, self._mu, self._logvar, self._dec):
            m.eval()

    # ------------------------------------------------------------------
    def encode_mean(self, x_np):
        self._set_eval()
        x = torch.tensor(x_np, dtype=torch.float32, device=self.device)
        with torch.no_grad():
            mu = self._mu(self._enc(x))
        return mu.cpu().numpy()

    def decode(self, z_np):
        self._set_eval()
        z = torch.tensor(z_np, dtype=torch.float32, device=self.device)
        with torch.no_grad():
            return self._dec(z).cpu().numpy()

    def train_np(
        self,
        train_data,
        use_validation=False,
        valid_data=None,
        n_epochs=200,
        batch_size=64,
        early_stop_limit=20,
        threshold=1e-4,
        verbose=False,
        **kwargs,
    ):
        n = len(train_data)
        best_valid = float("inf")
        patience = 0

        for _ in range(n_epochs):
            self._set_train()
            idx = np.random.permutation(n)
            epoch_loss = 0.0
            n_batches = 0
            for start in range(0, n, batch_size):
                batch = train_data[idx[start : start + batch_size]]
                x = torch.tensor(batch, dtype=torch.float32, device=self.device)
                self._opt.zero_grad()
                loss = self._forward(x)
                loss.backward()
                self._opt.step()
                epoch_loss += loss.item()
                n_batches += 1
            self.train_loss.append(epoch_loss / max(n_batches, 1))

            if use_validation and valid_data is not None and len(valid_data) > 0:
                v_loss = self._eval_loss(valid_data)
                self.valid_loss.append(v_loss)
                if v_loss < best_valid - threshold:
                    best_valid = v_loss
                    patience = 0
                else:
                    patience += 1
                    if patience >= early_stop_limit:
                        break
            else:
                self.valid_loss.append(0.0)
'''

vae_path.write_text(PYTORCH_VAE)
print(f"[patch] replaced {vae_path} with PyTorch VAE")
