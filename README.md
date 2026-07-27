# StyleCanvas — Fast Neural Style Transfer

StyleCanvas is a PyTorch implementation of fast neural style transfer inspired by **Johnson et al. (2016)**. A feed-forward transformation network learns to stylize images in a single forward pass while a frozen VGG-16 network provides perceptual content and style supervision.

![Final results](results/stylecanvas_results_grid.png)

## Highlights

- PyTorch transformation network with **5 residual blocks** and instance normalization
- Pretrained **VGG-16** feature extractor for perceptual supervision
- Content loss, Gram-matrix style loss, and total-variation regularization
- Two controlled experiments to study the effect of style-loss weighting
- Final model: **1,679,235 trainable parameters**
- Measured **14.20 ms/image** average inference latency and **~70.42 FPS** on an NVIDIA Tesla T4

## Research question

How can a lightweight feed-forward network transfer the appearance of a reference painting while preserving the structure of unseen content images, and how does the style-loss weight affect that trade-off?

## Architecture

```text
Content image
    ↓
9×9 convolution
    ↓
Downsampling convolutions
    ↓
5 residual blocks
    ↓
Upsampling convolutions
    ↓
Stylized image

Content / generated / style images
    ↓
Frozen VGG-16
    ↓
Perceptual features
    ├── Content loss
    └── Style loss from Gram matrices
```

## Experiment design

| Experiment | Style weight | Epochs | Observation |
|---|---:|---:|---|
| 1 | `1e10` | 20 | Strong stylization but major content degradation |
| 2 | `1e8` | 50 | Better structure preservation with visible style transfer |

Reducing the style weight by two orders of magnitude produced a substantially better balance between content preservation and stylistic transfer.

### Experiment 1

![Experiment 1](results/comparison_experiment1.png)

### Experiment 2

![Experiment 2](results/comparison_experiment2.png)

## Final configuration

| Parameter | Value |
|---|---:|
| Epochs | 50 |
| Learning rate | 0.0005 |
| Content weight | 100,000 |
| Style weight | 100,000,000 |
| Total-variation weight | 0.000001 |
| Training images | 5 |
| Residual blocks | 5 |

## Performance

Measured on an NVIDIA Tesla T4 using 256×256 images.

| Metric | Result |
|---|---:|
| Parameters | 1,679,235 |
| Training time | 27.14 s |
| Average inference latency | 14.20 ms |
| Inference standard deviation | 4.74 ms |
| Approximate throughput | 70.42 FPS |

## Training behavior

The final experiment showed a clear downward training-loss trend across 50 epochs.

![Experiment 2 training curve](results/experiment2_training_curve.png)

## Repository structure

```text
StyleCanvas-Fast-Neural-Style-Transfer/
├── README.md
├── requirements.txt
├── LICENSE
├── notebooks/
│   └── StyleCanvas_Fast_Neural_Style_Transfer.ipynb
├── models/
│   ├── stylecanvas_experiment2.pth
│   └── stylecanvas_transformer_experiment1.pth
├── results/
├── metrics/
├── style/
└── examples/
    ├── content/
    └── stylized/
```

## Run in Google Colab

Open `notebooks/StyleCanvas_Fast_Neural_Style_Transfer.ipynb`, enable a GPU runtime, and execute the cells in order.

For local installation:

```bash
git clone https://github.com/EricRathod/StyleCanvas-Fast-Neural-Style-Transfer.git
cd StyleCanvas-Fast-Neural-Style-Transfer
pip install -r requirements.txt
```

## Core methods

- Convolutional encoder-decoder architecture
- Residual learning
- Instance normalization
- Transfer learning with VGG-16
- Perceptual content loss
- Gram-matrix style representation
- Total-variation regularization
- GPU inference benchmarking

## Limitations

This is a research/portfolio experiment trained on a deliberately small five-image content set. The reported latency demonstrates runtime performance of the trained network on the stated hardware; it should not be interpreted as evidence of production-scale generalization.

## Reference

Johnson, J., Alahi, A., & Fei-Fei, L. (2016). *Perceptual Losses for Real-Time Style Transfer and Super-Resolution*. ECCV.

## Author

**Eric Rathod**
