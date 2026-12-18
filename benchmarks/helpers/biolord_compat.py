"""Compatibility shims for running biolord (0.0.3) on a GPU accelerator.

biolord's BiolordTrainingPlan uses manual optimization and, on the CUDA
path with scvi-tools 1.3.3 / lightning 2.6.x, its training_step returns
None instead of a loss dict. scvi's SaveCheckpoint callback's
on_train_batch_end then does `torch.isnan(loss)` on that None and raises
`TypeError: isnan(): argument 'input' must be Tensor, not NoneType`,
killing training before the first epoch completes. On CPU the same
versions work, so this only bites `--accelerator gpu`.

The callback is a pure safety monitor (it only sets a `loss_is_nan` flag
used to save a checkpoint on an exception) -- skipping it when the loss
isn't a tensor changes nothing about training correctness. Patch the
already-imported class attribute directly (mirrors this project's existing
patch_scvidr_compat.py convention).

Call `patch_biolord_gpu()` AFTER `import biolord` (which pulls in scvi).
No-op and safe to call on CPU or if the callback shape ever changes.
"""

from __future__ import annotations


def patch_biolord_gpu() -> None:
    try:
        import torch
        from scvi.train import _callbacks as _cb
    except Exception:
        return

    cls = getattr(_cb, "SaveCheckpoint", None)
    if cls is None or not hasattr(cls, "on_train_batch_end"):
        return
    if getattr(cls, "_biolord_gpu_patched", False):
        return

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        loss = outputs.get("loss") if isinstance(outputs, dict) else outputs
        if not isinstance(loss, torch.Tensor):
            return
        if torch.isnan(loss).any():
            self.loss_is_nan = True

    cls.on_train_batch_end = on_train_batch_end
    cls._biolord_gpu_patched = True
