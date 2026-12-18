#!/usr/bin/env python3
"""Patch scVIDR for scvi-tools 0.20.x compatibility.

Four changes between scvi 0.16-0.19 (scVIDR's era) and 0.20.x:

  utils.py:
    scvi.data.setup_anndata  → try/except fallback via SCVI.setup_anndata

  vidr_model.py:
    LossRecorder             → LossOutput  (renamed in 0.20)
    scvi._CONSTANTS          → scvi.REGISTRY_KEYS  (renamed in 0.20)
    LossRecorder(loss, rl, kld, kl_global=0.0)
      → LossOutput(loss=loss, reconstruction_loss=rl, kl_local=kld)

  vidr.py:
    VIDR class missing setup_anndata classmethod (now abstract in BaseModelClass)
    → add setup_anndata registering X, batch, and labels fields
"""

import pathlib
import sys

VIDR_DIR = pathlib.Path(__file__).resolve().parent.parent / "external" / "scVIDR-main" / "vidr"

if not VIDR_DIR.exists():
    print(f"[skip] {VIDR_DIR} not found", file=sys.stderr)
    raise SystemExit(0)

# ── utils.py: setup_anndata ──────────────────────────────────────────────────

utils_path = VIDR_DIR / "utils.py"
if utils_path.exists():
    text = utils_path.read_text()
    OLD = "from scvi.data import setup_anndata"
    if "_scvi_SCVI" in text:
        print(f"[skip] {utils_path.name} already patched")
    elif OLD not in text:
        print(f"[skip] {utils_path.name}: import not found")
    else:
        NEW = (
            "try:\n"
            "    from scvi.data import setup_anndata\n"
            "except ImportError:\n"
            "    # scvi >= 0.20 removed standalone setup_anndata\n"
            "    from scvi.model import SCVI as _scvi_SCVI\n"
            "    setup_anndata = _scvi_SCVI.setup_anndata"
        )
        utils_path.write_text(text.replace(OLD, NEW))
        print(f"[patch] patched {utils_path.name} (setup_anndata)")

# ── vidr_model.py: LossRecorder, _CONSTANTS ─────────────────────────────────

model_path = VIDR_DIR / "vidr_model.py"
if model_path.exists():
    text = model_path.read_text()
    changed = False

    if "LossRecorder" in text:
        text = text.replace(
            "from scvi.module.base import BaseModuleClass, LossRecorder, auto_move_data",
            "from scvi.module.base import BaseModuleClass, LossOutput, auto_move_data",
        )
        text = text.replace(
            ") -> LossRecorder:",
            ") -> LossOutput:",
        )
        text = text.replace(
            "return LossRecorder(loss, rl, kld, kl_global=0.0)",
            "return LossOutput(loss=loss, reconstruction_loss=rl, kl_local=kld)",
        )
        changed = True

    if "from scvi import _CONSTANTS" in text:
        text = text.replace(
            "from scvi import _CONSTANTS",
            "from scvi import REGISTRY_KEYS as _CONSTANTS",
        )
        changed = True

    if changed:
        model_path.write_text(text)
        print(f"[patch] patched {model_path.name} (LossRecorder→LossOutput, _CONSTANTS→REGISTRY_KEYS)")
    else:
        print(f"[skip] {model_path.name} already patched")

# ── vidr.py: add setup_anndata classmethod ───────────────────────────────────

vidr_path = VIDR_DIR / "vidr.py"
if vidr_path.exists():
    text = vidr_path.read_text()
    SKIP_MARKER = "AnnDataManager"
    INSERT_AFTER = "        self.init_params_ = self._get_init_params(locals())"
    NEW_METHOD = '''

    @classmethod
    def setup_anndata(
        cls,
        adata,
        batch_key=None,
        labels_key=None,
        **kwargs,
    ):
        """Register adata fields with scvi AnnDataManager (scvi >= 0.20 API)."""
        from scvi.data import AnnDataManager
        from scvi.data.fields import CategoricalObsField, LayerField
        from scvi import REGISTRY_KEYS
        setup_method_args = cls._get_setup_method_args(**locals())
        anndata_fields = [
            LayerField(REGISTRY_KEYS.X_KEY, None, is_count_data=False),
            CategoricalObsField(REGISTRY_KEYS.BATCH_KEY, batch_key),
            CategoricalObsField(REGISTRY_KEYS.LABELS_KEY, labels_key),
        ]
        adata_manager = AnnDataManager(
            fields=anndata_fields, setup_method_args=setup_method_args
        )
        adata_manager.register_fields(adata, **kwargs)
        cls.register_manager(adata_manager)'''
    if SKIP_MARKER in text:
        print(f"[skip] {vidr_path.name} already patched")
    elif INSERT_AFTER not in text:
        print(f"[skip] {vidr_path.name}: insertion point not found")
    else:
        text = text.replace(INSERT_AFTER, INSERT_AFTER + NEW_METHOD)
        vidr_path.write_text(text)
        print(f"[patch] patched {vidr_path.name} (added setup_anndata classmethod)")
