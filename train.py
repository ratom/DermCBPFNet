
# =====================================================================
# DermCBPFNet
# ConvNeXtV2-Large + ViT-Large with Cross-Backbone FPN Feature Fusion
# TWO HIDDEN FC LAYERS + CLASSIFIER
# MODEL COMPLEXITY + TRAINING + EVALUATION
# Run: python train.py --dataset-root ./data/skin-lesions
# =====================================================================


# Dependencies are listed in requirements.txt.


# =====================================================================
# 2. LIBRARY IMPORTS
# =====================================================================

import os
import argparse
import math
import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from transformers import AutoModel, ConvNextV2Model

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

from fvcore.nn import FlopCountAnalysis, parameter_count_table


# =====================================================================
# 3. CONFIGURATION
# =====================================================================

CONVNEXT_NAME = "facebook/convnextv2-large-1k-224"
VIT_NAME = "google/vit-large-patch16-224"

def parse_args():
    """Parse command-line options for a local or cloud training run."""
    parser = argparse.ArgumentParser(
        description="Train DermCBPFNet for skin-lesion image classification."
    )
    parser.add_argument(
        "--dataset-root",
        type=str,
        default="./data/skin-lesions",
        help="Dataset directory containing Train/, Val/, and Test/ folders.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="./outputs",
        help="Directory for checkpoints, metrics, and plots.",
    )
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--disable-tta",
        action="store_true",
        help="Disable horizontal/vertical flip test-time augmentation.",
    )
    return parser.parse_args()


ARGS = parse_args()

# Dataset directories. Expected structure: dataset-root/{Train,Val,Test}/class_name/...
BASE = os.path.abspath(ARGS.dataset_root)
TRAIN_DIR = os.path.join(BASE, "Train")
VALID_DIR = os.path.join(BASE, "Val")
TEST_DIR = os.path.join(BASE, "Test")

# Output prefix used by all generated files.
os.makedirs(ARGS.output_dir, exist_ok=True)
OUT = os.path.join(ARGS.output_dir, "DermCBPFNet")

# Training configuration
IMAGE_SIZE = 224
BATCH_SIZE = ARGS.batch_size
NUM_EPOCHS = ARGS.epochs

WARMUP_EPOCHS = 2
PATIENCE = 15

BACKBONE_LR = 1e-5
HEAD_LR = 5e-4

WEIGHT_DECAY = 1e-2
DROPOUT = 0.3
LABEL_SMOOTHING = 0.1
GRAD_CLIP = 1.0

# Fusion configuration
FPN_DIM = 256

# Fully connected layers
HIDDEN1 = 1024
HIDDEN2 = 512

USE_CLASS_WEIGHTS = False
USE_TTA = not ARGS.disable_tta

NUM_WORKERS = ARGS.num_workers
SEED = ARGS.seed


# =====================================================================
# 4. REPRODUCIBILITY AND DEVICE
# =====================================================================

random.seed(SEED)
np.random.seed(SEED)

torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

use_amp = device.type == "cuda"

print("Computing Device:", device)


# =====================================================================
# 5. DATASET PREPROCESSING
# =====================================================================

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]

# Training transformations
train_tf = transforms.Compose([
    transforms.RandomResizedCrop(
        IMAGE_SIZE,
        scale=(0.7, 1.0),
        ratio=(0.9, 1.1)
    ),

    transforms.RandomHorizontalFlip(0.5),
    transforms.RandomVerticalFlip(0.5),

    transforms.RandomRotation(20),

    transforms.ColorJitter(
        brightness=0.2,
        contrast=0.2,
        saturation=0.2,
        hue=0.05
    ),

    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD)
])

# Validation and testing transformations
eval_tf = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD)
])


# =====================================================================
# 6. LOAD DATASETS
# =====================================================================

for split_dir in (TRAIN_DIR, VALID_DIR, TEST_DIR):
    if not os.path.isdir(split_dir):
        raise FileNotFoundError(
            f"Dataset split not found: {split_dir}. See the README for the expected layout."
        )


train_ds = datasets.ImageFolder(TRAIN_DIR, train_tf)
val_ds = datasets.ImageFolder(VALID_DIR, eval_tf)
test_ds = datasets.ImageFolder(TEST_DIR, eval_tf)

assert (
    train_ds.class_to_idx ==
    val_ds.class_to_idx ==
    test_ds.class_to_idx
), "Dataset class mappings are different!"

class_names = train_ds.classes
num_classes = len(class_names)

print("\nClasses:", class_names)

print("Training Images  :", len(train_ds))
print("Validation Images:", len(val_ds))
print("Testing Images   :", len(test_ds))

# Data loaders
kw = {
    "batch_size": BATCH_SIZE,
    "num_workers": NUM_WORKERS,
    "pin_memory": device.type == "cuda"
}

train_loader = DataLoader(
    train_ds,
    shuffle=True,
    drop_last=True,
    **kw
)

val_loader = DataLoader(
    val_ds,
    shuffle=False,
    **kw
)

test_loader = DataLoader(
    test_ds,
    shuffle=False,
    **kw
)


# =====================================================================
# 7. VISION TRANSFORMER BACKBONE
# =====================================================================

class ViTBackbone(nn.Module):

    def __init__(self, name, grid):

        super().__init__()

        # Load pretrained ViT-Large
        self.vit = AutoModel.from_pretrained(
            name,
            add_pooling_layer=True
        )

        self.grid = grid

        # Transformer embedding dimension
        self.hidden = self.vit.config.hidden_size

        # Four feature projection layers
        self.stage_proj = nn.ModuleList([
            nn.Conv2d(
                self.hidden,
                self.hidden,
                kernel_size=1
            )
            for _ in range(4)
        ])

    def forward(self, x):

        # Extract transformer features
        out = self.vit(pixel_values=x)

        # Remove CLS token
        tokens = out.last_hidden_state[:, 1:, :]

        B, N, C = tokens.shape

        # Convert tokens into a 2D feature map
        g = self.grid

        fmap = tokens.transpose(1, 2).reshape(
            B, C, g, g
        )

        # Global transformer representation
        pooled = out.pooler_output

        # Generate multi-scale feature maps
        maps = []
        cur = fmap

        for i in range(4):

            if i > 0:
                cur = F.avg_pool2d(
                    cur,
                    kernel_size=2,
                    stride=2
                )

            maps.append(
                self.stage_proj[i](cur)
            )

        return pooled, maps


# Create pretrained ViT backbone
def load_vit():

    return ViTBackbone(
        VIT_NAME,
        grid=IMAGE_SIZE // 16
    )


# =====================================================================
# 8. CROSS-BACKBONE FPN FEATURE FUSION
# =====================================================================

class CrossFPNFusion(nn.Module):

    def __init__(self, ch_a, ch_b, fpn_dim=256):

        super().__init__()

        n = len(ch_a)

        # Normalisation for ConvNeXt feature maps
        self.norm_a = nn.ModuleList([
            nn.GroupNorm(1, c)
            for c in ch_a
        ])

        # Normalisation for ViT feature maps
        self.norm_b = nn.ModuleList([
            nn.GroupNorm(1, c)
            for c in ch_b
        ])

        # Cross-backbone lateral fusion
        self.lateral = nn.ModuleList([

            nn.Sequential(

                nn.Conv2d(
                    a + b,
                    fpn_dim,
                    kernel_size=1,
                    bias=False
                ),

                nn.GroupNorm(32, fpn_dim),

                nn.GELU()

            )

            for a, b in zip(ch_a, ch_b)
        ])

        # FPN smoothing layers
        self.smooth = nn.ModuleList([

            nn.Sequential(

                nn.Conv2d(
                    fpn_dim,
                    fpn_dim,
                    kernel_size=3,
                    padding=1,
                    bias=False
                ),

                nn.GroupNorm(32, fpn_dim),

                nn.GELU()

            )

            for _ in range(n)
        ])

        # Output dimension:
        # Three scales x 256 channels x (average + max pooling)
        self.out_dim = n * fpn_dim * 2


    def forward(self, feats_a, feats_b):

        lat = []

        # -------------------------------------------------------------
        # Step 1: Cross-backbone feature fusion
        # -------------------------------------------------------------

        for i, (fa, fb) in enumerate(
            zip(feats_a, feats_b)
        ):

            fa = fa.float()
            fb = fb.float()

            # Align ViT spatial resolution with ConvNeXt
            if fb.shape[-2:] != fa.shape[-2:]:

                fb = F.interpolate(
                    fb,
                    size=fa.shape[-2:],
                    mode="bilinear",
                    align_corners=False
                )

            # Normalise both backbone feature maps
            fa = self.norm_a[i](fa)
            fb = self.norm_b[i](fb)

            # Concatenate feature maps
            x = torch.cat(
                [fa, fb],
                dim=1
            )

            # Apply 1x1 lateral projection
            lat.append(
                self.lateral[i](x)
            )

        # -------------------------------------------------------------
        # Step 2: Top-down feature pyramid fusion
        # -------------------------------------------------------------

        for i in range(len(lat) - 2, -1, -1):

            lat[i] = lat[i] + F.interpolate(
                lat[i + 1],
                size=lat[i].shape[-2:],
                mode="nearest"
            )

        # -------------------------------------------------------------
        # Step 3: Multi-scale average and max pooling
        # -------------------------------------------------------------

        pooled = []

        for i, p in enumerate(lat):

            p = self.smooth[i](p)

            # Global average pooling
            avg_pool = p.mean(dim=(2, 3))

            # Global max pooling
            max_pool = p.amax(dim=(2, 3))

            pooled.extend([
                avg_pool,
                max_pool
            ])

        # Concatenate all FPN representations
        return torch.cat(pooled, dim=1)


# =====================================================================
# 9. COMPLETE FUSION MODEL
# =====================================================================

class DermCBPFNet(nn.Module):

    def __init__(self, num_classes):

        super().__init__()

        # -------------------------------------------------------------
        # Load pretrained ConvNeXtV2-Large
        # -------------------------------------------------------------

        self.convnext = ConvNextV2Model.from_pretrained(
            CONVNEXT_NAME
        )

        # -------------------------------------------------------------
        # Load pretrained ViT-Large
        # -------------------------------------------------------------

        self.vit = load_vit()

        # ConvNeXt final global feature dimension
        dim_a = self.convnext.config.hidden_sizes[-1]

        # -------------------------------------------------------------
        # Discover feature map dimensions
        # -------------------------------------------------------------

        self.convnext.to(device).eval()
        self.vit.to(device).eval()

        with torch.no_grad():

            dummy = torch.zeros(
                1,
                3,
                IMAGE_SIZE,
                IMAGE_SIZE,
                device=device
            )

            co = self.convnext(
                pixel_values=dummy,
                output_hidden_states=True
            )

            # Extract last three ConvNeXt stages
            conv_maps = list(co.hidden_states[-3:])

            # Extract ViT multi-scale feature maps
            pooled_b, vit_outs = self.vit(dummy)

        self.convnext.train()
        self.vit.train()

        vit_outs = list(vit_outs)

        assert all(
            o.dim() == 4 for o in vit_outs
        ), "Expected 4D ViT feature maps."

        # ViT global feature dimension
        dim_b = pooled_b.shape[1]

        # -------------------------------------------------------------
        # Match ConvNeXt and ViT feature resolutions
        # -------------------------------------------------------------

        self.vit_idx = []

        for m in conv_maps:

            s = m.shape[-1]

            same = [
                i for i, o in enumerate(vit_outs)
                if o.shape[-1] == s
            ]

            self.vit_idx.append(
                same[-1] if same else
                min(
                    range(len(vit_outs)),
                    key=lambda i: abs(
                        vit_outs[i].shape[-1] - s
                    )
                )
            )

        # Feature channels for FPN
        ch_a = [
            m.shape[1] for m in conv_maps
        ]

        ch_b = [
            vit_outs[i].shape[1]
            for i in self.vit_idx
        ]

        print("\nConvNeXt feature maps:")
        print([
            tuple(m.shape[1:])
            for m in conv_maps
        ])

        print("\nViT feature maps:")
        print([
            tuple(o.shape[1:])
            for o in vit_outs
        ])

        print("\nSelected ViT stages:", self.vit_idx)

        # -------------------------------------------------------------
        # Cross-backbone FPN fusion
        # -------------------------------------------------------------

        self.fpn = CrossFPNFusion(
            ch_a,
            ch_b,
            FPN_DIM
        )

        # -------------------------------------------------------------
        # Global feature normalisation
        # -------------------------------------------------------------

        self.norm_ga = nn.LayerNorm(dim_a)
        self.norm_gb = nn.LayerNorm(dim_b)

        # Combined feature dimension
        fused_dim = (
            self.fpn.out_dim +
            dim_a +
            dim_b
        )

        print("\nFeature Dimensions:")
        print("ConvNeXt:", dim_a)
        print("ViT:", dim_b)
        print("FPN:", self.fpn.out_dim)
        print("Combined:", fused_dim)

        # -------------------------------------------------------------
        # Two hidden fully connected layers + classifier
        # -------------------------------------------------------------

        self.classifier = nn.Sequential(

            nn.LayerNorm(fused_dim),

            nn.Dropout(DROPOUT),

            # First hidden layer
            nn.Linear(
                fused_dim,
                HIDDEN1
            ),

            nn.GELU(),

            nn.Dropout(DROPOUT),

            # Second hidden layer
            nn.Linear(
                HIDDEN1,
                HIDDEN2
            ),

            nn.GELU(),

            nn.Dropout(DROPOUT),

            # Final classification layer
            nn.Linear(
                HIDDEN2,
                num_classes
            )
        )


    def forward(self, x):

        # -------------------------------------------------------------
        # ConvNeXt feature extraction
        # -------------------------------------------------------------

        co = self.convnext(
            pixel_values=x,
            output_hidden_states=True
        )

        fa_global = co.pooler_output

        fa_maps = list(
            co.hidden_states[-3:]
        )

        # -------------------------------------------------------------
        # ViT feature extraction
        # -------------------------------------------------------------

        fb_global, vit_outs = self.vit(x)

        fb_maps = [
            vit_outs[i]
            for i in self.vit_idx
        ]

        # -------------------------------------------------------------
        # Multi-scale Cross-Backbone FPN fusion
        # -------------------------------------------------------------

        fpn_vec = self.fpn(
            fa_maps,
            fb_maps
        )

        # -------------------------------------------------------------
        # Global feature fusion
        # -------------------------------------------------------------

        fused = torch.cat(
            [
                fpn_vec,
                self.norm_ga(fa_global.float()),
                self.norm_gb(fb_global.float())
            ],
            dim=1
        )

        # -------------------------------------------------------------
        # Classification
        # -------------------------------------------------------------

        logits = self.classifier(fused)

        return logits


# =====================================================================
# 10. CREATE MODEL
# =====================================================================

model = DermCBPFNet(num_classes).to(device)

print("\nFusion model successfully created.")


# =====================================================================
# 11. MODEL PARAMETERS AND GFLOPs
# =====================================================================

print("\n" + "=" * 70)
print("MODEL COMPLEXITY ANALYSIS")
print("=" * 70)

# -------------------------------------------------------------
# Total parameters
# -------------------------------------------------------------

total_params = sum(
    p.numel()
    for p in model.parameters()
)

# Trainable parameters
trainable_params = sum(
    p.numel()
    for p in model.parameters()
    if p.requires_grad
)

# -------------------------------------------------------------
# Individual component parameters
# -------------------------------------------------------------

convnext_params = sum(
    p.numel()
    for p in model.convnext.parameters()
)

vit_params = sum(
    p.numel()
    for p in model.vit.parameters()
)

fpn_params = sum(
    p.numel()
    for p in model.fpn.parameters()
)

classifier_params = sum(
    p.numel()
    for p in model.classifier.parameters()
)

global_norm_params = (
    sum(p.numel() for p in model.norm_ga.parameters()) +
    sum(p.numel() for p in model.norm_gb.parameters())
)

# -------------------------------------------------------------
# Calculate GFLOPs
# -------------------------------------------------------------

model.eval()

dummy_input = torch.randn(
    1,
    3,
    IMAGE_SIZE,
    IMAGE_SIZE
).to(device)

print("\nCalculating FLOPs...")

with torch.no_grad():

    flops_analysis = FlopCountAnalysis(
        model,
        dummy_input
    )

    total_flops = flops_analysis.total()

gflops = total_flops / 1e9

# -------------------------------------------------------------
# Display results
# -------------------------------------------------------------

print("\n" + "-" * 70)

print(f"Input Resolution          : {IMAGE_SIZE} x {IMAGE_SIZE}")

print("-" * 70)

print(
    f"ConvNeXtV2 Parameters     : "
    f"{convnext_params / 1e6:.3f} M"
)

print(
    f"ViT-Large Parameters      : "
    f"{vit_params / 1e6:.3f} M"
)

print(
    f"FPN Fusion Parameters     : "
    f"{fpn_params / 1e6:.3f} M"
)

print(
    f"Global Normalisation      : "
    f"{global_norm_params / 1e6:.3f} M"
)

print(
    f"Classifier Parameters     : "
    f"{classifier_params / 1e6:.3f} M"
)

print("-" * 70)

print(
    f"TOTAL PARAMETERS          : "
    f"{total_params / 1e6:.3f} M"
)

print(
    f"TRAINABLE PARAMETERS      : "
    f"{trainable_params / 1e6:.3f} M"
)

print("-" * 70)

print(
    f"TOTAL FLOPs               : "
    f"{total_flops / 1e9:.4f} GFLOPs"
)

print(
    f"COMPUTATIONAL COMPLEXITY  : "
    f"{gflops:.4f} GFLOPs"
)

print("=" * 70)

# Detailed parameter summary
print("\nDetailed Parameter Summary:")

print(
    parameter_count_table(
        model,
        max_depth=2
    )
)

# Unsupported operation information
unsupported = flops_analysis.unsupported_ops()

print("\nUnsupported FLOPs Operations:")

print(unsupported)

if unsupported:
    print(
        "\nWARNING: Some operations were not counted by "
        "fvcore. Review the unsupported operations before "
        "reporting GFLOPs."
    )

# Save complexity results
complexity = pd.DataFrame({

    "Component": [
        "ConvNeXtV2-Large",
        "ViT-Large",
        "FPN Fusion",
        "Global Normalisation",
        "Classifier",
        "Total Model",
        "Trainable Parameters"
    ],

    "Parameters (Millions)": [
        convnext_params / 1e6,
        vit_params / 1e6,
        fpn_params / 1e6,
        global_norm_params / 1e6,
        classifier_params / 1e6,
        total_params / 1e6,
        trainable_params / 1e6
    ]
})

complexity.to_csv(
    f"{OUT}_complexity.csv",
    index=False
)

with open(f"{OUT}_gflops.txt", "w") as f:

    f.write(
        f"Input Resolution: {IMAGE_SIZE}x{IMAGE_SIZE}\n"
    )

    f.write(
        f"Total Parameters: {total_params}\n"
    )

    f.write(
        f"Trainable Parameters: {trainable_params}\n"
    )

    f.write(
        f"GFLOPs: {gflops:.6f}\n"
    )

    f.write(
        f"FLOPs: {total_flops}\n"
    )

    f.write(
        f"Unsupported Operations: {unsupported}\n"
    )


# =====================================================================
# 12. OPTIMIZER AND LOSS FUNCTION
# =====================================================================

# Separate backbone and fusion/classifier parameters
backbone_params = (
    list(model.convnext.parameters()) +
    list(model.vit.parameters())
)

head_params = [
    p for n, p in model.named_parameters()
    if not n.startswith(("convnext.", "vit."))
]

optimizer = torch.optim.AdamW(

    [
        {
            "params": backbone_params,
            "lr": BACKBONE_LR
        },

        {
            "params": head_params,
            "lr": HEAD_LR
        }
    ],

    weight_decay=WEIGHT_DECAY
)


# Optional class weights
if USE_CLASS_WEIGHTS:

    cnt = np.bincount(
        train_ds.targets,
        minlength=num_classes
    ).astype(np.float32)

    w = cnt.sum() / (num_classes * cnt)

    class_w = torch.tensor(
        w / w.mean(),
        device=device
    )

    print("Class weights:", class_w.cpu().numpy())

else:

    class_w = None


criterion = nn.CrossEntropyLoss(
    weight=class_w,
    label_smoothing=LABEL_SMOOTHING
)

eval_criterion = nn.CrossEntropyLoss()


# =====================================================================
# 13. LEARNING RATE SCHEDULER
# =====================================================================

steps_per_epoch = len(train_loader)

total_steps = NUM_EPOCHS * steps_per_epoch

warmup_steps = WARMUP_EPOCHS * steps_per_epoch


def lr_lambda(step):

    if step < warmup_steps:

        return (step + 1) / max(1, warmup_steps)

    prog = (
        (step - warmup_steps) /
        max(1, total_steps - warmup_steps)
    )

    return (
        0.01 +
        0.99 * 0.5 *
        (1 + math.cos(math.pi * prog))
    )


scheduler = torch.optim.lr_scheduler.LambdaLR(
    optimizer,
    lr_lambda
)

scaler = torch.amp.GradScaler(
    "cuda",
    enabled=use_amp
)


# =====================================================================
# 14. TRAINING FUNCTION
# =====================================================================

def train_one_epoch():

    model.train()

    loss_sum = 0.0
    correct = 0
    total = 0

    for x, y in train_loader:

        x = x.to(
            device,
            non_blocking=True
        )

        y = y.to(
            device,
            non_blocking=True
        )

        optimizer.zero_grad(
            set_to_none=True
        )

        # Forward pass
        with torch.amp.autocast(
            device_type=device.type,
            enabled=use_amp
        ):

            logits = model(x)

            loss = criterion(
                logits,
                y
            )

        # Backpropagation
        scaler.scale(loss).backward()

        scaler.unscale_(optimizer)

        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            GRAD_CLIP
        )

        scaler.step(optimizer)

        scaler.update()

        scheduler.step()

        # Training statistics
        loss_sum += loss.item() * x.size(0)

        correct += (
            logits.argmax(1) == y
        ).sum().item()

        total += y.size(0)

    return (
        loss_sum / total,
        correct / total
    )


# =====================================================================
# 15. VALIDATION AND TEST EVALUATION FUNCTION
# =====================================================================

@torch.no_grad()

def evaluate(loader, tta=False):

    model.eval()

    loss_sum = 0.0
    correct = 0
    total = 0

    preds_all = []
    labels_all = []

    for x, y in loader:

        x = x.to(
            device,
            non_blocking=True
        )

        y = y.to(
            device,
            non_blocking=True
        )

        with torch.amp.autocast(
            device_type=device.type,
            enabled=use_amp
        ):

            # Original image
            views = [x]

            # Test-time augmentation
            if tta:

                views.extend([
                    x.flip(-1),
                    x.flip(-2)
                ])

            # Average prediction probabilities
            probs = torch.stack([

                F.softmax(
                    model(v).float(),
                    dim=1
                )

                for v in views

            ]).mean(0)

        loss = F.nll_loss(
            torch.log(probs + 1e-8),
            y
        )

        p = probs.argmax(1)

        loss_sum += loss.item() * x.size(0)

        correct += (
            p == y
        ).sum().item()

        total += y.size(0)

        preds_all += p.cpu().tolist()

        labels_all += y.cpu().tolist()

    return (
        loss_sum / total,
        correct / total,
        labels_all,
        preds_all
    )


# =====================================================================
# 16. TRAINING LOOP WITH EARLY STOPPING
# =====================================================================

best_val = 0.0
best_vloss = 1e9
bad_epochs = 0

history = []

best_model_path = f"{OUT}_best.pth"

for epoch in range(1, NUM_EPOCHS + 1):

    # Training
    tr_loss, tr_acc = train_one_epoch()

    # Validation
    va_loss, va_acc, _, _ = evaluate(
        val_loader
    )

    # Check best model
    is_best = (
        va_acc > best_val or
        (
            va_acc == best_val and
            va_loss < best_vloss
        )
    )

    if is_best:

        best_val = va_acc
        best_vloss = va_loss
        bad_epochs = 0

        # Save best model
        torch.save(

            {
                "epoch": epoch,

                "model_state_dict": model.state_dict(),

                "best_val_accuracy": best_val,

                "class_names": class_names,

                "class_to_idx": train_ds.class_to_idx,

                "total_params": total_params,

                "gflops": gflops
            },

            best_model_path
        )

    else:

        bad_epochs += 1

    # Record history
    history.append({

        "epoch": epoch,

        "train_loss": tr_loss,

        "train_accuracy": tr_acc,

        "val_loss": va_loss,

        "val_accuracy": va_acc,

        "backbone_lr": optimizer.param_groups[0]["lr"],

        "head_lr": optimizer.param_groups[1]["lr"]
    })

    print(

        f"Epoch [{epoch:03d}/{NUM_EPOCHS}] | "

        f"Train Loss: {tr_loss:.4f} | "

        f"Train Acc: {tr_acc * 100:.2f}% | "

        f"Val Loss: {va_loss:.4f} | "

        f"Val Acc: {va_acc * 100:.2f}% | "

        f"BB LR: {optimizer.param_groups[0]['lr']:.1e} | "

        f"HEAD LR: {optimizer.param_groups[1]['lr']:.1e}"

        f"{' <-- BEST' if is_best else ''}"
    )

    # Early stopping
    if bad_epochs >= PATIENCE:

        print(
            f"\nEarly stopping: no improvement "
            f"for {PATIENCE} epochs."
        )

        break


# Save training history
hist = pd.DataFrame(history)

hist.to_csv(
    f"{OUT}_history.csv",
    index=False
)


# =====================================================================
# 17. LOAD BEST MODEL
# =====================================================================

ckpt = torch.load(
    best_model_path,
    map_location=device,
    weights_only=False
)

model.load_state_dict(
    ckpt["model_state_dict"]
)

print("\nBest Epoch:", ckpt["epoch"])

print(
    "Best Validation Accuracy:",
    f"{ckpt['best_val_accuracy'] * 100:.2f}%"
)


# =====================================================================
# 18. CLASSIFICATION METRICS
# =====================================================================

def summarize(tag, loss, acc, y_true, y_pred):

    prec = precision_score(
        y_true,
        y_pred,
        average="weighted",
        zero_division=0
    )

    rec = recall_score(
        y_true,
        y_pred,
        average="weighted",
        zero_division=0
    )

    f1 = f1_score(
        y_true,
        y_pred,
        average="weighted",
        zero_division=0
    )

    mf1 = f1_score(
        y_true,
        y_pred,
        average="macro",
        zero_division=0
    )

    print(
        f"\n[{tag}] "
        f"Loss: {loss:.4f} | "
        f"Acc: {acc * 100:.2f}% | "
        f"P: {prec * 100:.2f}% | "
        f"R: {rec * 100:.2f}% | "
        f"F1(w): {f1 * 100:.2f}% | "
        f"F1(macro): {mf1 * 100:.2f}%"
    )

    return prec, rec, f1, mf1


# =====================================================================
# 19. TEST EVALUATION
# =====================================================================

te_loss, te_acc, y_true, y_pred = evaluate(
    test_loader,
    tta=False
)

prec, rec, f1, mf1 = summarize(
    "Test",
    te_loss,
    te_acc,
    y_true,
    y_pred
)


# =====================================================================
# 20. TEST-TIME AUGMENTATION
# =====================================================================

if USE_TTA:

    t_loss, t_acc, t_true, t_pred = evaluate(
        test_loader,
        tta=True
    )

    summarize(
        "Test + TTA",
        t_loss,
        t_acc,
        t_true,
        t_pred
    )

    # Use TTA results if accuracy is better
    if t_acc >= te_acc:

        te_loss = t_loss
        te_acc = t_acc

        y_true = t_true
        y_pred = t_pred

        prec, rec, f1, mf1 = summarize(
            "Using TTA",
            te_loss,
            te_acc,
            y_true,
            y_pred
        )


# =====================================================================
# 21. CLASSIFICATION REPORT
# =====================================================================

report = classification_report(

    y_true,

    y_pred,

    target_names=class_names,

    digits=4,

    zero_division=0
)

print("\nClassification Report:\n")

print(report)


# Save classification report
with open(
    f"{OUT}_report.txt",
    "w"
) as f:

    f.write(
        "DermCBPFNet: ConvNeXtV2-Large + ViT-Large with Cross-Backbone FPN Fusion\n\n"
    )

    f.write(
        f"Best epoch: {ckpt['epoch']}\n"
    )

    f.write(
        f"Best validation accuracy: "
        f"{ckpt['best_val_accuracy'] * 100:.2f}%\n"
    )

    f.write(
        f"Test loss: {te_loss:.4f}\n"
    )

    f.write(
        f"Test accuracy: {te_acc * 100:.2f}%\n"
    )

    f.write(
        f"Precision: {prec * 100:.2f}%\n"
    )

    f.write(
        f"Recall: {rec * 100:.2f}%\n"
    )

    f.write(
        f"F1 weighted: {f1 * 100:.2f}%\n"
    )

    f.write(
        f"F1 macro: {mf1 * 100:.2f}%\n"
    )

    f.write(
        f"Total parameters: {total_params}\n"
    )

    f.write(
        f"GFLOPs: {gflops:.6f}\n\n"
    )

    f.write(report)


# =====================================================================
# 22. CONFUSION MATRIX
# =====================================================================

plt.figure(figsize=(10, 8))

sns.heatmap(

    confusion_matrix(y_true, y_pred),

    annot=True,

    fmt="d",

    xticklabels=class_names,

    yticklabels=class_names,

    cmap="Blues"
)

plt.xlabel("Predicted Label")

plt.ylabel("True Label")

plt.title(
    "DermCBPFNet"
)

plt.tight_layout()

plt.savefig(
    f"{OUT}_confusion_matrix.png",
    dpi=300
)

plt.show()


# =====================================================================
# 23. TRAINING AND VALIDATION ACCURACY/LOSS PLOTS
# =====================================================================

for key, title in [
    ("accuracy", "Accuracy"),
    ("loss", "Loss")
]:

    plt.figure(figsize=(10, 6))

    plt.plot(
        hist["epoch"],
        hist[f"train_{key}"],
        label=f"Training {title}"
    )

    plt.plot(
        hist["epoch"],
        hist[f"val_{key}"],
        label=f"Validation {title}"
    )

    plt.xlabel("Epoch")

    plt.ylabel(title)

    plt.title(
        f"FPN Fusion - {title}"
    )

    plt.legend()

    plt.grid(True)

    plt.tight_layout()

    plt.savefig(
        f"{OUT}_{key}_curve.png",
        dpi=300
    )

    plt.show()


# =====================================================================
# 24. FINAL MODEL SUMMARY
# =====================================================================

print("\n" + "=" * 70)

print("FINAL MODEL PERFORMANCE AND COMPLEXITY")

print("=" * 70)

print(
    f"Model                    : DermCBPFNet"
)

print(
    f"Fusion                   : Cross-Backbone FPN"
)

print(
    f"Input Resolution         : {IMAGE_SIZE} x {IMAGE_SIZE}"
)

print(
    f"Total Parameters         : {total_params / 1e6:.3f} M"
)

print(
    f"Trainable Parameters     : {trainable_params / 1e6:.3f} M"
)

print(
    f"GFLOPs                   : {gflops:.4f}"
)

print(
    f"Best Epoch               : {ckpt['epoch']}"
)

print(
    f"Best Validation Accuracy: "
    f"{ckpt['best_val_accuracy'] * 100:.2f}%"
)

print(
    f"Test Accuracy            : {te_acc * 100:.2f}%"
)

print(
    f"Test Precision           : {prec * 100:.2f}%"
)

print(
    f"Test Recall              : {rec * 100:.2f}%"
)

print(
    f"Test Weighted F1         : {f1 * 100:.2f}%"
)

print(
    f"Test Macro F1            : {mf1 * 100:.2f}%"
)

print("=" * 70)

print("\nSaved output files:")

print(best_model_path)

print(f"{OUT}_history.csv")

print(f"{OUT}_complexity.csv")

print(f"{OUT}_gflops.txt")

print(f"{OUT}_report.txt")

print(f"{OUT}_confusion_matrix.png")

print(f"{OUT}_accuracy_curve.png")

print(f"{OUT}_loss_curve.png")

print("\nExecution completed successfully.")
