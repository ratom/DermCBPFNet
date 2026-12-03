# DermCBPFNet

PyTorch implementation of **DermCBPFNet**, a skin-lesion image classification model that combines pretrained ConvNeXtV2-Large and ViT-Large backbones through a Cross-Backbone Feature Pyramid (CBPF) module.

## Model architecture

DermCBPFNet consists of four main components:

1. **ConvNeXtV2-Large backbone**: extracts hierarchical convolutional feature maps and a global pooled representation.
2. **ViT-Large backbone**: extracts patch-token representations. The CLS token is removed when constructing spatial feature maps, while the pooled CLS representation is retained for global feature fusion.
3. **Cross-Backbone Feature Pyramid (CBPF)**: aligns selected ViT feature maps with the last three ConvNeXt feature maps, projects and fuses the paired features, and applies top-down additive feature fusion. Each pyramid level is smoothed using a 3×3 convolution, GroupNorm and GELU. Global average and max pooling are concatenated across the three levels.
4. **Classifier**: concatenates the CBPF representation with the global ConvNeXt and ViT representations, followed by LayerNorm, dropout and two fully connected hidden layers before producing class logits.

For a 224×224 input, the intended fused representation is 4096-dimensional: 1536 ConvNeXt global features + 1024 ViT global features + 1536 CBPF features.

The implementation uses nearest-neighbour interpolation in the top-down FPN pathway. ViT feature maps are selected by matching their spatial resolutions to the three ConvNeXt feature maps. The 14×14 ViT map is reused for the 28×28 and 14×14 fusion levels, with interpolation during fusion.

## Repository contents

```text
DermCBPFNet/
├── train.py
├── README.md
└── requirements.txt
```

## Requirements

- Python 3.10 or 3.11 recommended.
- PyTorch and torchvision compatible with your CPU/CUDA environment.
- A CUDA-capable GPU is strongly recommended because the model uses two large pretrained backbones.

Install PyTorch and torchvision using the command recommended by the [official PyTorch installation selector](https://pytorch.org/get-started/locally/). Then install the remaining dependencies:

```bash
pip install -r requirements.txt
```

The pretrained backbones are downloaded from Hugging Face during the first run. Internet access and sufficient storage are required.

## Dataset structure

Organise the dataset using the following directory structure. Each class must have its own subdirectory, as expected by `torchvision.datasets.ImageFolder`.

```text
data/
└── skin-lesions/
    ├── Train/
    │   ├── class_1/
    │   └── class_2/
    ├── Val/
    │   ├── class_1/
    │   └── class_2/
    └── Test/
        ├── class_1/
        └── class_2/
```

Class names and their ordering must be consistent across the `Train`, `Val` and `Test` directories. The script checks the class directories before training.

Do not upload private, restricted or licensed datasets to a public repository. Keep the dataset outside the GitHub repository.

## Training

Run the following command from the repository directory:

```bash
python train.py --dataset-root ./data/skin-lesions --output-dir ./outputs
```

Optional arguments:

```bash
python train.py \
  --dataset-root ./data/skin-lesions \
  --output-dir ./outputs \
  --epochs 60 \
  --batch-size 8 \
  --num-workers 2 \
  --seed 42
```

Disable test-time augmentation (TTA) with:

```bash
python train.py --dataset-root ./data/skin-lesions --disable-tta
```

The default configuration uses 224×224 images, 60 epochs, AdamW, separate learning rates for the backbones and fusion/classification head, warm-up followed by cosine learning-rate decay, label smoothing, gradient clipping and early stopping based on validation accuracy.

## Outputs

The output directory stores the best checkpoint, training history, model complexity information, FLOPs estimate, classification report, confusion matrix and training/validation curves. Output files use the `DermCBPFNet` prefix.

## Reproducibility

The default random seed is 42. The checkpoint stores the selected epoch, class names, class mapping and model complexity information. Record the Python, PyTorch, torchvision, Transformers, CUDA and GPU versions when reporting experimental results.

## Citation

If you use DermCBPFNet in academic work, cite the associated paper or preprint when available. Bibliographic details have not been provided here.

## License

No license has been specified. Add a license if and when you decide how the code may be reused.
