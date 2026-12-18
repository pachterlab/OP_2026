#!/usr/bin/env python3
"""Patch scFoundation for CPU-only compatibility.

scFoundation's shipped inference/loading code hardcodes `.cuda()` in a few
places and, in one spot, loads a checkpoint with no `map_location`, so it
always tries to deserialize the (GPU-trained) tensors onto a CUDA device.
On a CPU-only box this fails outright rather than falling back. GEARS's own
`device=` plumbing (`gears/gears.py`, `train.py --device`) is already
device-agnostic and does not need patching.

  model/load.py:
    load_model            returns `model.cuda()` despite already taking a
                           `device` argument -> return `model.to(device)`.
    load_model_frommmf     hardcodes `model.cuda()` with no device argument
                           -> add an optional `device` argument (auto-detects
                           CUDA/CPU when omitted) and return `model.to(device)`.

  model/get_embedding.py:
    Four `torch.tensor(...).unsqueeze(0).cuda()` call sites in `main()`
    -> `.to(device)`, using the `device` already computed earlier in `main()`.

  GEARS/modules/encoders.py:
    MAEAutobinencoder.__init__ loads the checkpoint via
    `torch.load(self.config['load_path'])` with no `map_location`, which
    fails to unpickle CUDA tensors on a CPU-only machine even though the
    model is subsequently moved with `.to(device)` by gears.py
    -> add `map_location="cpu"`.

Also wraps the frozen scFoundation encoder's forward pass in
`torch.no_grad()` in `GEARS/gears/model.py`'s `GEARS_Model.forward()`
(`finetune_method == 'frozen'` case only). This does NOT measurably reduce
GPU memory: PyTorch's autograd already skips building/retaining the
activation graph when every parameter feeding an op has
`requires_grad=False` and the input is a non-grad leaf. It is harmless
(numerically identical output either way); the memory saving comes from the
mixed-precision patch below.

Also swaps `GEARS/gears/model.py`'s four `nn.BatchNorm1d` instances (the
generic `MLP` class's hidden layers, plus `bn_emb`/`bn_pert_base`/
`bn_pert_base_trans`) for `nn.GroupNorm(1, C)`. This is a REAL architectural
deviation from GEARS's/scFoundation's validated design, not just a compat
shim: BatchNorm needs batch_size > 1 to compute batch statistics
("Expected more than 1 value per channel when training"), which blocks
batch_size=1 training outright. GroupNorm(1, C) is mathematically equivalent
to per-sample LayerNorm -- normalizes each example independently instead of
using batch-level statistics -- a standard, defensible substitution for
low-batch-size training, but it changes GEARS's own trainable head's
normalization behavior and should be disclosed wherever this baseline is
described. Only GEARS's own small head is touched; scFoundation's frozen
100M-parameter encoder is unmodified.

Also adds `torch.cuda.empty_cache()` after every optimizer step in
`GEARS/gears/gears.py`'s `train()`, to return cached-but-unused memory to
the allocator between accumulation cycles. This is standard hygiene only:
the training OOMs are a genuine capacity wall (some batches legitimately
need more peak activation memory than others), not a reclaimable leak, and
are handled by the mixed-precision and skip-and-continue patches below.

Also wraps `GEARS/gears/gears.py`'s `train()` forward+loss computation in
`torch.autocast(device_type="cuda", dtype=torch.bfloat16)`, restructured so
gradient clipping happens once per accumulation cycle (right before
`scaler.step()`) instead of once per micro-step as in the original --
`GradScaler.unscale_()` can only be called once per optimizer between
`update()` calls, so per-micro-step unscale+clip is incompatible with
gradient accumulation under AMP. Half-precision activations roughly halve
the dominant memory cost (the frozen encoder's own forward pass, since
autocast applies globally within the context), letting batch_size go from 1
to 3 without OOMing on typical batches. Only active when CUDA is available
(a no-op context on CPU). The patch is applied in two steps (fp16 autocast
with a `torch.cuda.amp.GradScaler`, then fp16 -> bf16): bf16 is required
because this model's loss magnitude runs into the hundreds of thousands to
millions and fp16's representable range tops out around 65504, so fp16
activations overflow to `nan` in the forward pass (GradScaler's inf/NaN
check only guards the gradient update step). bf16 has fp32's full 8-bit
exponent range (only its mantissa is truncated to 7 bits), at the same
memory savings. GradScaler is unneeded for bf16 (PyTorch's own guidance)
and is left in place with `enabled=False`, so `scale()`/`step()`/`update()`
are passthroughs to plain `backward()`/`optimizer.step()`.

AMP alone does not make training OOM-proof: each batch pads every cell to
the max real-gene-count within that specific batch, so batch composition --
not just batch size -- determines peak memory, and a rare batch can still
exceed an 8GB budget hours into a run. `GEARS/gears/gears.py`'s `train()`
per-step forward+backward is therefore wrapped in a try/except catching
`torch.OutOfMemoryError`: on an OOM, zero the gradients, empty the CUDA
cache, and skip to the next step rather than crashing the run. This drops a
small, rare amount of training signal (whatever fraction of steps hit
this); it prints when it happens, the skipped steps are counted on the model
(`oom_skipped_steps`), and a run of consecutive skips aborts the run.

`train()` also calls `evaluate()` (`gears/inference.py`) on the full
train/val loaders after every epoch to print progress metrics, a separate
forward pass that the training-loop patches do not cover. `evaluate()`'s
forward pass gets the same bf16 autocast + OOM-skip pattern, with skipped
batches counted on the function (`evaluate.oom_skipped_batches`).

Also fixes a real numerical bug in `GEARS/modules/encoders.py`'s `gatherData`
(used by `getEncoerDecoderData`, called from `MAEAutobinencoder.forward` for
every training batch): `padding_labels = (new_data == pad_token_id)`
determines which gathered positions are padding by comparing VALUES to
`pad_token_id` (103), not by tracking which indices were genuinely the
appended fake/padding slots. `choose_binset`'s `autobin_resolution_append`
mode appends two "resolution token" values computed from
`clamp(log10(total_count), 2, 4)` arithmetic that can legitimately land
exactly on 103 for real, high-read-depth cells (measured empirically: ~71%
of random small batches from a real Norman dataset hit at least one such
collision). When a real, legitimately-selected token's value coincidentally
equals `pad_token_id`, it gets misclassified as padding, desyncing the
padding-derived non-padding count from the independently-computed
`encoder_labels` count used later to scatter the encoder's output back into
the decoder (`mae_autobin.py`: `decoder_data[batch_idx, gen_idx] =
x[~padding_label]`) -- causing a hard shape-mismatch crash on essentially
any batch_size>=2 forward pass. The patch derives `padding_labels` from
whether the selected index falls in the appended fake-index range
(`fake_label_gene_idx >= original_num_cols`) instead of by value equality.

Also fixes a pandas 2.0 compatibility bug in `GEARS/gears/gears.py`
(`GEARS.__init__`): `Series.nonzero()` was removed in pandas 2.0, and scipy
sparse indexing calls `.nonzero()` on a boolean Series used as a row
selector. This is the exact same bug class `benchmarks/setup/patch_gears_compat.py`
already fixes for the pip `cell-gears` package (a different file, same
underlying old-GEARS-codebase lineage) -- convert the boolean Series to a
numpy array before indexing.

Also backports the `split="custom"` option to `GEARS/gears/pertdata.py`'s
`PertData.prepare_split`, which this vendored fork's `pertdata.py` lacks
entirely (only 'simulation', 'simulation_single', 'combo_seen*', 'single',
'no_test', 'no_split' are supported). PING's own GEARS baselines rely on
`split="custom"` + `split_dict_path=...` to reuse an already-emitted GEARS
split (`gears_split_conditions.csv`/custom all-singles split dicts) rather
than re-deriving one, which can silently desync from the real split. The
backport is copied from pip `cell-gears`'s implementation
(`gears/pertdata.py`, same repo lineage): load the pickled
`{'train': [...], 'val': [...], 'test': [...]}` dict directly into
`self.set2conditions` and return early, skipping DataSplitter entirely.
"""

import pathlib
import sys

SCFOUNDATION_DIR = pathlib.Path(__file__).resolve().parent.parent.parent / "external" / "scFoundation"

if not SCFOUNDATION_DIR.exists():
    print(f"[skip] {SCFOUNDATION_DIR} not found", file=sys.stderr)
    raise SystemExit(0)

# ── model/load.py ────────────────────────────────────────────────────────────

load_path = SCFOUNDATION_DIR / "model" / "load.py"
if load_path.exists():
    text = load_path.read_text()

    OLD_LOAD_MODEL = (
        "    model = select_model(config)\n"
        "    model_state_dict = model_data['model_state_dict']    \n"
        "    model.load_state_dict(model_state_dict)\n"
        "    return model.cuda(),config\n"
        "\n"
        "def load_model_frommmf(best_ckpt_path, key='gene'):\n"
    )
    NEW_LOAD_MODEL = (
        "    model = select_model(config)\n"
        "    model_state_dict = model_data['model_state_dict']    \n"
        "    model.load_state_dict(model_state_dict)\n"
        "    return model.to(device),config\n"
        "\n"
        "def load_model_frommmf(best_ckpt_path, key='gene', device=None):\n"
        "    if device is None:\n"
        "        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')\n"
    )

    OLD_FROMMMF_RETURN = (
        "    model = select_model(config)\n"
        "    model_state_dict = model_data['model_state_dict']    \n"
        "    model.load_state_dict(model_state_dict)\n"
        "    return model.cuda(),config\n"
        "\n"
        "def main_gene_selection"
    )
    NEW_FROMMMF_RETURN = (
        "    model = select_model(config)\n"
        "    model_state_dict = model_data['model_state_dict']    \n"
        "    model.load_state_dict(model_state_dict)\n"
        "    return model.to(device),config\n"
        "\n"
        "def main_gene_selection"
    )

    if "def load_model_frommmf(best_ckpt_path, key='gene', device=None):" in text:
        print(f"[skip] {load_path.name} already patched")
    elif OLD_LOAD_MODEL not in text or OLD_FROMMMF_RETURN not in text:
        print(f"[skip] {load_path.name}: expected patterns not found (repo layout may have changed)")
    else:
        text = text.replace(OLD_LOAD_MODEL, NEW_LOAD_MODEL)
        text = text.replace(OLD_FROMMMF_RETURN, NEW_FROMMMF_RETURN)
        load_path.write_text(text)
        print(f"[patch] patched {load_path.name} (load_model / load_model_frommmf device handling)")
else:
    print(f"[skip] {load_path} not found")

# ── model/get_embedding.py ───────────────────────────────────────────────────

embed_path = SCFOUNDATION_DIR / "model" / "get_embedding.py"
if embed_path.exists():
    text = embed_path.read_text()
    OLD = ".unsqueeze(0).cuda()"
    NEW = ".unsqueeze(0).to(device)"
    if OLD not in text:
        print(f"[skip] {embed_path.name}: pattern not found (already patched or layout changed)")
    else:
        n = text.count(OLD)
        text = text.replace(OLD, NEW)
        embed_path.write_text(text)
        print(f"[patch] patched {embed_path.name} ({n} call sites: .cuda() -> .to(device))")
else:
    print(f"[skip] {embed_path} not found")

# ── GEARS/modules/encoders.py ────────────────────────────────────────────────

encoders_path = SCFOUNDATION_DIR / "GEARS" / "modules" / "encoders.py"
if encoders_path.exists():
    text = encoders_path.read_text()
    OLD = "ckp = torch.load(self.config['load_path'])"
    NEW = "ckp = torch.load(self.config['load_path'], map_location='cpu')"
    if NEW in text:
        print(f"[skip] {encoders_path.name} already patched")
    elif OLD not in text:
        print(f"[skip] {encoders_path.name}: pattern not found")
    else:
        text = text.replace(OLD, NEW)
        encoders_path.write_text(text)
        print(f"[patch] patched {encoders_path.name} (checkpoint map_location=cpu)")
else:
    print(f"[skip] {encoders_path} not found")

# ── GEARS/gears/pertdata.py: backport split="custom" ────────────────────────

pertdata_path = SCFOUNDATION_DIR / "GEARS" / "gears" / "pertdata.py"
if pertdata_path.exists():
    text = pertdata_path.read_text()

    OLD_SIG = (
        "    def prepare_split(self, split = 'simulation', \n"
        "                      seed = 1, \n"
        "                      train_gene_set_size = 0.75,\n"
        "                      combo_seen2_train_frac = 0.75,\n"
        "                      combo_single_split_test_set_fraction = 0.1,\n"
        "                      test_perts = None,\n"
        "                      only_test_set_perts = False,\n"
        "                      test_pert_genes = None):\n"
        "        available_splits = ['simulation', 'simulation_single', 'combo_seen0', 'combo_seen1', \n"
        "                            'combo_seen2', 'single', 'no_test', 'no_split']\n"
        "        if split not in available_splits:\n"
        "            raise ValueError('currently, we only support ' + ','.join(available_splits))\n"
        "        self.split = split\n"
        "        self.seed = seed\n"
        "        self.subgroup = None\n"
        "        self.train_gene_set_size = train_gene_set_size\n"
    )
    NEW_SIG = (
        "    def prepare_split(self, split = 'simulation', \n"
        "                      seed = 1, \n"
        "                      train_gene_set_size = 0.75,\n"
        "                      combo_seen2_train_frac = 0.75,\n"
        "                      combo_single_split_test_set_fraction = 0.1,\n"
        "                      test_perts = None,\n"
        "                      only_test_set_perts = False,\n"
        "                      test_pert_genes = None,\n"
        "                      split_dict_path = None):\n"
        "        available_splits = ['simulation', 'simulation_single', 'combo_seen0', 'combo_seen1', \n"
        "                            'combo_seen2', 'single', 'no_test', 'no_split', 'custom']\n"
        "        if split not in available_splits:\n"
        "            raise ValueError('currently, we only support ' + ','.join(available_splits))\n"
        "        self.split = split\n"
        "        self.seed = seed\n"
        "        self.subgroup = None\n"
        "        if split == 'custom':\n"
        "            try:\n"
        "                with open(split_dict_path, 'rb') as f:\n"
        "                    self.set2conditions = pickle.load(f)\n"
        "            except Exception:\n"
        "                raise ValueError('Please set split_dict_path for custom split')\n"
        "            return\n"
        "        self.train_gene_set_size = train_gene_set_size\n"
    )

    if "split == 'custom'" in text:
        print(f"[skip] {pertdata_path.name} already patched")
    elif OLD_SIG not in text:
        print(f"[skip] {pertdata_path.name}: prepare_split signature not found (layout may have changed)")
    else:
        text = text.replace(OLD_SIG, NEW_SIG)
        pertdata_path.write_text(text)
        print(f"[patch] patched {pertdata_path.name} (backported split='custom')")
else:
    print(f"[skip] {pertdata_path} not found")

# ── GEARS/gears/gears.py: pandas 2.0 Series.nonzero() compat ────────────────

gears_py_path = SCFOUNDATION_DIR / "GEARS" / "gears" / "gears.py"
if gears_py_path.exists():
    text = gears_py_path.read_text()
    OLD = "self.adata.X[self.adata.obs.condition == 'ctrl']"
    NEW = "self.adata.X[(self.adata.obs.condition == 'ctrl').to_numpy()]"
    if NEW in text:
        print(f"[skip] {gears_py_path.name} already patched")
    elif OLD not in text:
        print(f"[skip] {gears_py_path.name}: pattern not found")
    else:
        text = text.replace(OLD, NEW)
        gears_py_path.write_text(text)
        print(f"[patch] patched {gears_py_path.name} (Series.nonzero() pandas 2.0 compat)")
else:
    print(f"[skip] {gears_py_path} not found")

# ── GEARS/modules/encoders.py: gatherData padding-detection bug ─────────────

gather_encoders_path = SCFOUNDATION_DIR / "GEARS" / "modules" / "encoders.py"
if gather_encoders_path.exists():
    text = gather_encoders_path.read_text()

    OLD_GATHER = (
        "def gatherData(data, labels, pad_token_id):\n"
        "    \"\"\"\n"
        "    \"\"\"\n"
        "    value_nums = labels.sum(1)\n"
        "    max_num = next_16x(max(value_nums))\n"
        "\n"
        "    fake_data = torch.full((data.shape[0], max_num), pad_token_id,\n"
        "                           device=data.device)\n"
        "    data = torch.hstack([data, fake_data])\n"
        "\n"
        "    fake_label = torch.full((labels.shape[0], max_num), 1,\n"
        "                            device=labels.device)\n"
        "    none_labels = ~labels\n"
        "    labels = labels.float()\n"
        "    labels[none_labels] = torch.tensor(-float('Inf'), device=labels.device)\n"
        "\n"
        "    tmp_data = torch.tensor([(i + 1) * 20000 for i in range(labels.shape[1], 0, -1)], device=labels.device)\n"
        "    labels += tmp_data\n"
        "\n"
        "    labels = torch.hstack([labels, fake_label])\n"
        "\n"
        "    fake_label_gene_idx = labels.topk(max_num).indices\n"
        "\n"
        "    new_data = torch.gather(data, 1, fake_label_gene_idx)\n"
        "\n"
        "    padding_labels = (new_data == pad_token_id)\n"
        "\n"
        "    return new_data, padding_labels\n"
    )
    NEW_GATHER = (
        "def gatherData(data, labels, pad_token_id):\n"
        "    \"\"\"\n"
        "    \"\"\"\n"
        "    value_nums = labels.sum(1)\n"
        "    max_num = next_16x(max(value_nums))\n"
        "    original_num_cols = data.shape[1]\n"
        "\n"
        "    fake_data = torch.full((data.shape[0], max_num), pad_token_id,\n"
        "                           device=data.device)\n"
        "    data = torch.hstack([data, fake_data])\n"
        "\n"
        "    fake_label = torch.full((labels.shape[0], max_num), 1,\n"
        "                            device=labels.device)\n"
        "    none_labels = ~labels\n"
        "    labels = labels.float()\n"
        "    labels[none_labels] = torch.tensor(-float('Inf'), device=labels.device)\n"
        "\n"
        "    tmp_data = torch.tensor([(i + 1) * 20000 for i in range(labels.shape[1], 0, -1)], device=labels.device)\n"
        "    labels += tmp_data\n"
        "\n"
        "    labels = torch.hstack([labels, fake_label])\n"
        "\n"
        "    fake_label_gene_idx = labels.topk(max_num).indices\n"
        "\n"
        "    new_data = torch.gather(data, 1, fake_label_gene_idx)\n"
        "\n"
        "    # Index-based, not value-based: a real gathered token's *value* can\n"
        "    # coincidentally equal pad_token_id (see module docstring), which would\n"
        "    # misclassify it as padding under value comparison.\n"
        "    padding_labels = (fake_label_gene_idx >= original_num_cols)\n"
        "\n"
        "    return new_data, padding_labels\n"
    )

    if "original_num_cols" in text:
        print(f"[skip] {gather_encoders_path.name} already patched (gatherData)")
    elif OLD_GATHER not in text:
        print(f"[skip] {gather_encoders_path.name}: gatherData body not found (layout may have changed)")
    else:
        text = text.replace(OLD_GATHER, NEW_GATHER)
        gather_encoders_path.write_text(text)
        print(f"[patch] patched {gather_encoders_path.name} (gatherData index-based padding detection)")
else:
    print(f"[skip] {gather_encoders_path} not found")

# ── GEARS/gears/model.py: no_grad() for the frozen encoder (memory only) ────

model_py_path = SCFOUNDATION_DIR / "GEARS" / "gears" / "model.py"
if model_py_path.exists():
    text = model_py_path.read_text()

    OLD_FWD = (
        "                pre_in = x.clone().reshape(num_graphs, self.num_genes+1)\n"
        "                x = x.reshape(num_graphs, self.num_genes+1)[:,:-1]\n"
        "                emb = self.singlecell_model(pre_in)\n"
    )
    NEW_FWD = (
        "                pre_in = x.clone().reshape(num_graphs, self.num_genes+1)\n"
        "                x = x.reshape(num_graphs, self.num_genes+1)[:,:-1]\n"
        "                if self.args.get('finetune_method') == 'frozen':\n"
        "                    # Numerically identical to the else branch (frozen params\n"
        "                    # already have requires_grad=False) -- tested empirically and\n"
        "                    # found NOT to reduce memory (autograd already skips graph\n"
        "                    # retention here). Kept for clarity/explicitness only; see\n"
        "                    # the mixed-precision patch in this file for what actually\n"
        "                    # fixed the OOM.\n"
        "                    with torch.no_grad():\n"
        "                        emb = self.singlecell_model(pre_in)\n"
        "                else:\n"
        "                    emb = self.singlecell_model(pre_in)\n"
    )

    if "no_grad() autograd still" in text:
        print(f"[skip] {model_py_path.name} already patched (frozen-encoder no_grad)")
    elif OLD_FWD not in text:
        print(f"[skip] {model_py_path.name}: forward() body not found (layout may have changed)")
    else:
        text = text.replace(OLD_FWD, NEW_FWD)
        model_py_path.write_text(text)
        print(f"[patch] patched {model_py_path.name} (frozen-encoder no_grad)")
else:
    print(f"[skip] {model_py_path} not found")

# ── GEARS/gears/model.py: BatchNorm1d -> GroupNorm (batch_size=1 support) ────

if model_py_path.exists():
    text = model_py_path.read_text()

    BN_REPLACEMENTS = [
        ("torch.nn.BatchNorm1d(sizes[s + 1])", "torch.nn.GroupNorm(1, sizes[s + 1])"),
        ("self.bn_emb = nn.BatchNorm1d(hidden_size)", "self.bn_emb = nn.GroupNorm(1, hidden_size)"),
        ("self.bn_pert_base = nn.BatchNorm1d(hidden_size)", "self.bn_pert_base = nn.GroupNorm(1, hidden_size)"),
        (
            "self.bn_pert_base_trans = nn.BatchNorm1d(hidden_size)",
            "self.bn_pert_base_trans = nn.GroupNorm(1, hidden_size)",
        ),
    ]

    if "nn.GroupNorm(1, hidden_size)" in text:
        print(f"[skip] {model_py_path.name} already patched (BatchNorm1d -> GroupNorm)")
    elif not all(old in text for old, _ in BN_REPLACEMENTS):
        print(f"[skip] {model_py_path.name}: BatchNorm1d call sites not found (layout may have changed)")
    else:
        for old, new in BN_REPLACEMENTS:
            text = text.replace(old, new)
        model_py_path.write_text(text)
        print(f"[patch] patched {model_py_path.name} (BatchNorm1d -> GroupNorm, {len(BN_REPLACEMENTS)} sites)")
else:
    print(f"[skip] {model_py_path} not found")

# ── GEARS/gears/gears.py: empty_cache() + mixed-precision (AMP) training ────

gears_train_path = SCFOUNDATION_DIR / "GEARS" / "gears" / "gears.py"
if gears_train_path.exists():
    text = gears_train_path.read_text()

    OLD_TRAIN_LOOP = (
        "            for step, batch in enumerate(train_loader):\n"
        "                batch.to(self.device)\n"
        "                y = batch.y\n"
        "                if self.config['uncertainty']:\n"
        "                    pred, logvar = self.model(batch)\n"
        "                    loss = uncertainty_loss_fct(pred, logvar, y, batch.pert,\n"
        "                                      reg = self.config['uncertainty_reg'],\n"
        "                                      ctrl = self.ctrl_expression, \n"
        "                                      dict_filter = self.dict_filter,\n"
        "                                      direction_lambda = self.config['direction_lambda'])\n"
        "                else:\n"
        "                    pred = self.model(batch)\n"
        "                    loss = loss_fct(pred, y, batch.pert,\n"
        "                                  ctrl = self.ctrl_expression, \n"
        "                                  dict_filter = self.dict_filter,\n"
        "                                  direction_lambda = self.config['direction_lambda'])\n"
        "                    \n"
        "                # loss = loss / self.config['accumulation_steps']\n"
        "                loss.backward()\n"
        "                nn.utils.clip_grad_value_(self.model.parameters(), clip_value=1.0)\n"
        "\n"
        "                if (((step+1)%self.config['accumulation_steps'])==0) or (step+1==len(train_loader)):\n"
        "                    optimizer.step()\n"
        "                    optimizer.zero_grad()\n"
    )
    NEW_TRAIN_LOOP = (
        "            for step, batch in enumerate(train_loader):\n"
        "                batch.to(self.device)\n"
        "                y = batch.y\n"
        "                with torch.autocast(device_type='cuda', dtype=torch.float16, enabled=torch.cuda.is_available()):\n"
        "                    if self.config['uncertainty']:\n"
        "                        pred, logvar = self.model(batch)\n"
        "                        loss = uncertainty_loss_fct(pred, logvar, y, batch.pert,\n"
        "                                          reg = self.config['uncertainty_reg'],\n"
        "                                          ctrl = self.ctrl_expression, \n"
        "                                          dict_filter = self.dict_filter,\n"
        "                                          direction_lambda = self.config['direction_lambda'])\n"
        "                    else:\n"
        "                        pred = self.model(batch)\n"
        "                        loss = loss_fct(pred, y, batch.pert,\n"
        "                                      ctrl = self.ctrl_expression, \n"
        "                                      dict_filter = self.dict_filter,\n"
        "                                      direction_lambda = self.config['direction_lambda'])\n"
        "                    \n"
        "                # loss = loss / self.config['accumulation_steps']\n"
        "                amp_scaler.scale(loss).backward()\n"
        "\n"
        "                if (((step+1)%self.config['accumulation_steps'])==0) or (step+1==len(train_loader)):\n"
        "                    # unscale_() may only be called once per optimizer between\n"
        "                    # update() calls, so gradient clipping (previously done every\n"
        "                    # micro-step) moves to once per accumulation cycle here --\n"
        "                    # arguably more correct than clipping partial/incomplete\n"
        "                    # accumulated sums anyway.\n"
        "                    amp_scaler.unscale_(optimizer)\n"
        "                    nn.utils.clip_grad_value_(self.model.parameters(), clip_value=1.0)\n"
        "                    amp_scaler.step(optimizer)\n"
        "                    amp_scaler.update()\n"
        "                    optimizer.zero_grad()\n"
        "                    if torch.cuda.is_available():\n"
        "                        torch.cuda.empty_cache()\n"
    )

    if "amp_scaler" in text:
        print(f"[skip] {gears_train_path.name} already patched (AMP + empty_cache)")
    elif OLD_TRAIN_LOOP not in text:
        print(f"[skip] {gears_train_path.name}: train() loop body not found (layout may have changed)")
    else:
        text = text.replace(OLD_TRAIN_LOOP, NEW_TRAIN_LOOP)
        OLD_SCHED = "        scheduler = StepLR(optimizer, step_size=1, gamma=0.5)\n"
        NEW_SCHED = (
            "        scheduler = StepLR(optimizer, step_size=1, gamma=0.5)\n"
            "        amp_scaler = torch.cuda.amp.GradScaler(enabled=torch.cuda.is_available())\n"
        )
        assert OLD_SCHED in text, "scheduler init line not found"
        text = text.replace(OLD_SCHED, NEW_SCHED, 1)
        gears_train_path.write_text(text)
        print(f"[patch] patched {gears_train_path.name} (AMP mixed-precision training + empty_cache)")
else:
    print(f"[skip] {gears_train_path} not found")

# ── GEARS/gears/gears.py: skip-and-continue on rare per-batch OOM ───────────

if gears_train_path.exists():
    text = gears_train_path.read_text()

    OLD_STEP_BODY = (
        "                with torch.autocast(device_type='cuda', dtype=torch.float16, enabled=torch.cuda.is_available()):\n"
        "                    if self.config['uncertainty']:\n"
        "                        pred, logvar = self.model(batch)\n"
        "                        loss = uncertainty_loss_fct(pred, logvar, y, batch.pert,\n"
        "                                          reg = self.config['uncertainty_reg'],\n"
        "                                          ctrl = self.ctrl_expression, \n"
        "                                          dict_filter = self.dict_filter,\n"
        "                                          direction_lambda = self.config['direction_lambda'])\n"
        "                    else:\n"
        "                        pred = self.model(batch)\n"
        "                        loss = loss_fct(pred, y, batch.pert,\n"
        "                                      ctrl = self.ctrl_expression, \n"
        "                                      dict_filter = self.dict_filter,\n"
        "                                      direction_lambda = self.config['direction_lambda'])\n"
        "                    \n"
        "                # loss = loss / self.config['accumulation_steps']\n"
        "                amp_scaler.scale(loss).backward()\n"
    )
    NEW_STEP_BODY = (
        "                try:\n"
        "                    with torch.autocast(device_type='cuda', dtype=torch.float16, enabled=torch.cuda.is_available()):\n"
        "                        if self.config['uncertainty']:\n"
        "                            pred, logvar = self.model(batch)\n"
        "                            loss = uncertainty_loss_fct(pred, logvar, y, batch.pert,\n"
        "                                              reg = self.config['uncertainty_reg'],\n"
        "                                              ctrl = self.ctrl_expression, \n"
        "                                              dict_filter = self.dict_filter,\n"
        "                                              direction_lambda = self.config['direction_lambda'])\n"
        "                        else:\n"
        "                            pred = self.model(batch)\n"
        "                            loss = loss_fct(pred, y, batch.pert,\n"
        "                                          ctrl = self.ctrl_expression, \n"
        "                                          dict_filter = self.dict_filter,\n"
        "                                          direction_lambda = self.config['direction_lambda'])\n"
        "                        \n"
        "                    # loss = loss / self.config['accumulation_steps']\n"
        "                    amp_scaler.scale(loss).backward()\n"
        "                except torch.OutOfMemoryError:\n"
        "                    # Some rare combinations of cells in a batch (each padded to\n"
        "                    # the max real-gene-count within the batch) need more peak\n"
        "                    # activation memory than an 8GB GPU has, even at small batch\n"
        "                    # sizes and with AMP -- confirmed empirically (batch_size=3\n"
        "                    # ran stably for 100+ minutes before hitting one such batch).\n"
        "                    # Skip it rather than losing a multi-hour run to one unlucky\n"
        "                    # step; this drops a small amount of training signal, which\n"
        "                    # should be disclosed if this baseline's exact step count\n"
        "                    # matters anywhere.\n"
        "                    print_sys(f'  [OOM] skipping step {step+1} (batch too large for available GPU memory)')\n"
        "                    optimizer.zero_grad()\n"
        "                    if torch.cuda.is_available():\n"
        "                        torch.cuda.empty_cache()\n"
        "                    continue\n"
    )

    if "except torch.OutOfMemoryError" in text:
        print(f"[skip] {gears_train_path.name} already patched (OOM skip-and-continue)")
    elif OLD_STEP_BODY not in text:
        print(f"[skip] {gears_train_path.name}: AMP step body not found (apply the AMP patch first)")
    else:
        text = text.replace(OLD_STEP_BODY, NEW_STEP_BODY)
        gears_train_path.write_text(text)
        print(f"[patch] patched {gears_train_path.name} (OOM skip-and-continue)")
else:
    print(f"[skip] {gears_train_path} not found")

# ── GEARS/gears/gears.py: count OOM-skipped steps, abort on a run of them ────
#
# The skip above is meant for the rare single batch that pads too long for 8 GB. A run of consecutive skips means
# something else took the GPU's memory (e.g. another job on the same card), and a run that skips most of its steps
# still looks healthy while finishing as a nearly untrained model. Abort after OOM_MAX_CONSECUTIVE consecutive skips,
# and keep the total on the model (`oom_skipped_steps`) so the run script records it in summary.json.

if gears_train_path.exists():
    text = gears_train_path.read_text()

    OLD_SKIP = (
        "                    amp_scaler.scale(loss).backward()\n"
        "                except torch.OutOfMemoryError:\n"
    )
    NEW_SKIP = (
        "                    amp_scaler.scale(loss).backward()\n"
        "                    self._oom_consecutive = 0\n"
        "                except torch.OutOfMemoryError:\n"
        "                    self.oom_skipped_steps = getattr(self, 'oom_skipped_steps', 0) + 1\n"
        "                    self._oom_consecutive = getattr(self, '_oom_consecutive', 0) + 1\n"
        "                    if self._oom_consecutive > 20:  # OOM_MAX_CONSECUTIVE\n"
        "                        raise RuntimeError(f'{self._oom_consecutive} consecutive training steps ran out of GPU '\n"
        "                                           'memory; another process is probably using this GPU')\n"
    )

    if "OOM_MAX_CONSECUTIVE" in text:
        print(f"[skip] {gears_train_path.name} already patched (OOM skip counter)")
    elif OLD_SKIP not in text:
        print(f"[skip] {gears_train_path.name}: OOM skip block not found (apply the OOM skip patch first)")
    else:
        text = text.replace(OLD_SKIP, NEW_SKIP)
        gears_train_path.write_text(text)
        print(f"[patch] patched {gears_train_path.name} (OOM skip counter, abort after 20 consecutive)")
else:
    print(f"[skip] {gears_train_path} not found")

# ── GEARS/gears/gears.py: fp16 -> bf16 (fp16 overflows to NaN loss) ─────────

if gears_train_path.exists():
    text = gears_train_path.read_text()

    if "dtype=torch.bfloat16" in text:
        print(f"[skip] {gears_train_path.name} already patched (bf16)")
    elif "dtype=torch.float16" not in text or "GradScaler(enabled=torch.cuda.is_available())" not in text:
        print(f"[skip] {gears_train_path.name}: fp16 autocast/GradScaler lines not found (apply the AMP patch first)")
    else:
        # fp16's ~65504 max representable value overflows on this model's loss
        # scale (hundreds of thousands to millions), giving "Train Loss: nan"
        # on a large fraction of steps. bf16 has fp32's full exponent range (only reduced mantissa
        # precision), so it doesn't have this failure mode, at the same memory
        # savings. GradScaler is unnecessary (and not recommended) for bf16 --
        # disable it rather than restructure the try/except/accumulation logic
        # around it; scale()/step()/update() become harmless passthroughs to
        # plain backward()/optimizer.step() when enabled=False.
        text = text.replace("dtype=torch.float16", "dtype=torch.bfloat16")
        text = text.replace(
            "GradScaler(enabled=torch.cuda.is_available())",
            "GradScaler(enabled=False)  # bf16 doesn't need loss scaling",
        )
        gears_train_path.write_text(text)
        print(f"[patch] patched {gears_train_path.name} (fp16 -> bf16, disabled GradScaler)")
else:
    print(f"[skip] {gears_train_path} not found")

# ── GEARS/gears/inference.py: OOM-resilient, bf16-autocast evaluate() ───────

inference_path = SCFOUNDATION_DIR / "GEARS" / "gears" / "inference.py"
if inference_path.exists():
    text = inference_path.read_text()

    OLD_EVAL_LOOP = (
        "    for itr, batch in enumerate(loader):\n"
        "\n"
        "        batch.to(device)\n"
        "        pert_cat.extend(batch.pert)\n"
        "\n"
        "        with torch.no_grad():\n"
        "            if uncertainty:\n"
        "                p, unc = model(batch)\n"
        "                logvar.extend(unc.cpu())\n"
        "            else:\n"
        "                p = model(batch)\n"
        "            t = batch.y\n"
        "            pred.extend(p.cpu())\n"
        "            truth.extend(t.cpu())\n"
        "            \n"
        "            # Differentially expressed genes\n"
        "            for itr, de_idx in enumerate(batch.de_idx):\n"
        "                pred_de.append(p[itr, de_idx])\n"
        "                truth_de.append(t[itr, de_idx])\n"
    )
    NEW_EVAL_LOOP = (
        "    for itr, batch in enumerate(loader):\n"
        "\n"
        "        batch.to(device)\n"
        "\n"
        "        # Same OOM-skip + bf16-autocast treatment as gears.py's train() loop\n"
        "        # (see patch_scfoundation_compat.py): a batch that pads to an\n"
        "        # unusually large sequence length can still exceed GPU memory here,\n"
        "        # and this eval loop previously ran in full fp32 with no OOM\n"
        "        # handling at all, causing crashes ~1 epoch into real training runs\n"
        "        # that the *training* loop's own OOM handling never had a chance to\n"
        "        # catch (this is a separate call site).\n"
        "        try:\n"
        "            with torch.no_grad(), torch.autocast(device_type='cuda', dtype=torch.bfloat16, enabled=torch.cuda.is_available()):\n"
        "                if uncertainty:\n"
        "                    p, unc = model(batch)\n"
        "                else:\n"
        "                    p = model(batch)\n"
        "                t = batch.y\n"
        "        except torch.OutOfMemoryError:\n"
        "            print(f'  [OOM] skipping eval batch {itr} (batch too large for available GPU memory)')\n"
        "            if torch.cuda.is_available():\n"
        "                torch.cuda.empty_cache()\n"
        "            continue\n"
        "\n"
        "        pert_cat.extend(batch.pert)\n"
        "        if uncertainty:\n"
        "            logvar.extend(unc.cpu())\n"
        "        pred.extend(p.cpu())\n"
        "        truth.extend(t.cpu())\n"
        "\n"
        "        # Differentially expressed genes\n"
        "        for itr, de_idx in enumerate(batch.de_idx):\n"
        "            pred_de.append(p[itr, de_idx])\n"
        "            truth_de.append(t[itr, de_idx])\n"
    )

    if "except torch.OutOfMemoryError" in text:
        print(f"[skip] {inference_path.name} already patched (evaluate() OOM-skip + bf16)")
    elif OLD_EVAL_LOOP not in text:
        print(f"[skip] {inference_path.name}: evaluate() loop body not found (layout may have changed)")
    else:
        text = text.replace(OLD_EVAL_LOOP, NEW_EVAL_LOOP)
        inference_path.write_text(text)
        print(f"[patch] patched {inference_path.name} (evaluate() OOM-skip + bf16 autocast)")
else:
    print(f"[skip] {inference_path} not found")

# ── GEARS/gears/inference.py: count OOM-skipped eval batches ────────────────
# A skipped eval batch silently drops its conditions from the scored set; count them on the function
# (`evaluate.oom_skipped_batches`) so the run script records the test evaluation's skips in summary.json.

if inference_path.exists():
    text = inference_path.read_text()
    OLD_EVAL_SKIP = "            print(f'  [OOM] skipping eval batch {itr}"
    NEW_EVAL_SKIP = (
        "            evaluate.oom_skipped_batches = getattr(evaluate, 'oom_skipped_batches', 0) + 1\n"
        "            print(f'  [OOM] skipping eval batch {itr}"
    )
    if "evaluate.oom_skipped_batches" in text:
        print(f"[skip] {inference_path.name} already patched (eval OOM skip counter)")
    elif OLD_EVAL_SKIP not in text:
        print(f"[skip] {inference_path.name}: eval OOM skip line not found (apply the evaluate() patch first)")
    else:
        inference_path.write_text(text.replace(OLD_EVAL_SKIP, NEW_EVAL_SKIP))
        print(f"[patch] patched {inference_path.name} (eval OOM skip counter)")
else:
    print(f"[skip] {inference_path} not found")
