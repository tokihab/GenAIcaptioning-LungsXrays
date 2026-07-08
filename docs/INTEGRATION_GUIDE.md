# Medical X-Ray Captioning - Integration Guide

This guide explains how to use the implemented models with Google Colab (for training), KaggleHub (for data), and Google Drive (for model persistence).

## Overview

The project consists of three main components:
1. **`model_scratch.py`** - Custom CNN encoder-decoder (built from scratch)
2. **`model_pretrained.py`** - Transfer learning encoder-decoder (ResNet50V2/DenseNet121)
3. **`app_gui.py`** - Tkinter desktop application for inference

## Shared Utilities

**`data_utilities.py`** - Shared data loading and preprocessing functions
- Dataset download from KaggleHub
- Text cleaning and tokenization
- Train/validation split
- Image preprocessing functions (scratch and pretrained)

This module eliminates code duplication across notebooks.

## Training Notebooks (Google Colab)

The training workflow is split into three separate notebooks for clarity:

1. **`train_scratch_model.ipynb`** - Complete training pipeline for scratch model
   - Uses `data_utilities.py` for data loading
   - Scratch model training (299x299, [-1,1] normalization)
   - Model saving

2. **`train_pretrained_model.ipynb`** - Complete training pipeline for pretrained model
   - Uses `data_utilities.py` for data loading
   - Pretrained model training (224x224, ImageNet preprocessing)
   - Model saving

3. **`evaluation_utilities.ipynb`** - Shared evaluation and visualization
   - Uses `data_utilities.py` for data loading
   - BLEU score calculation
   - Sample prediction visualization
   - Attention map visualization
   - Model statistics

## Workflow Summary

### Training Phase (Google Colab + GPU)

#### Option 1: Train Scratch Model

1. **Open `train_scratch_model.ipynb` in Google Colab**
   - Enable GPU runtime (Runtime → Change runtime type → GPU)
   - Install dependencies: `kagglehub`, `tensorflow-gpu`

2. **Upload Model Files**
   - Upload `model_scratch.py` and `data_utilities.py` to Colab

3. **Run Training**
   - Dataset automatically downloaded via KaggleHub
   - Data preprocessing (299x299, [-1,1] normalization)
   - Model training (20 epochs)
   - Checkpoints saved every 5 epochs

4. **Model Saved**
   - Location: `/content/drive/MyDrive/medical_captioning_models/scratch_model/`
   - Files: `encoder_weights.weights.h5`, `decoder_weights.weights.h5`, `tokenizer.pickle`

#### Option 2: Train Pretrained Model

1. **Open `train_pretrained_model.ipynb` in Google Colab**
   - Enable GPU runtime
   - Install dependencies

2. **Upload Model Files**
   - Upload `model_pretrained.py`, `model_scratch.py` (for decoder), and `data_utilities.py`

3. **Run Training**
   - Dataset automatically downloaded via KaggleHub
   - Data preprocessing (224x224, ImageNet preprocessing)
   - Model training (20 epochs, lower learning rate)
   - Checkpoints saved every 5 epochs

4. **Model Saved**
   - Location: `/content/drive/MyDrive/medical_captioning_models/pretrained_model/`
   - Files: `encoder_weights.weights.h5`, `decoder_weights.weights.h5`, `tokenizer.pickle`

#### Evaluation (After Training)

1. **Open `evaluation_utilities.ipynb` in Google Colab**
   - Upload model files (`model_scratch.py` and/or `model_pretrained.py`)
   - Upload `data_utilities.py` for shared data loading
   - Configure model type and checkpoint path
   - Run evaluation cells to get BLEU scores and visualizations

### Inference Phase (Local Desktop)

1. **Download Models from Google Drive**
   - Download the model checkpoint directory to local machine
   - Place in `checkpoints-models/` directory:
     ```
     checkpoints-models/
     ├── scratch_model/
     │   ├── encoder_weights.weights.h5
     │   ├── decoder_weights.weights.h5
     │   └── tokenizer.pickle
     └── pretrained_model/
         ├── encoder_weights.weights.h5
         ├── decoder_weights.weights.h5
         └── tokenizer.pickle
     ```

2. **Run GUI Application**
   ```bash
   python app_gui.py
   ```

3. **Using the GUI**
   - Select model type (Scratch or Pretrained)
   - Click "Load Model Weights" → Select checkpoint directory
   - Upload X-ray image
   - Click "Generate Report"
   - View generated medical report

## File Structure

```
Captions/
├── model_scratch.py              # Custom CNN encoder-decoder
├── model_pretrained.py           # Transfer learning encoder-decoder
├── app_gui.py                    # Tkinter GUI application
├── data_utilities.py             # Shared data loading & preprocessing
├── train_scratch_model.ipynb     # Scratch model training notebook
├── train_pretrained_model.ipynb  # Pretrained model training notebook
├── evaluation_utilities.ipynb    # Shared evaluation & visualization
├── INTEGRATION_GUIDE.md         # This file
├── checkpoints-models/           # Saved model weights
│   ├── Scratch-Attempt(1)s-Model/  # Existing checkpoint (compatible)
│   │   ├── encoder_weights.weights.h5
│   │   ├── decoder_weights.weights.h5
│   │   └── tokenizer.pickle
│   ├── scratch_model/           # New scratch model checkpoint
│   └── pretrained_model/        # New pretrained model checkpoint
└── referrence-notebooks/         # Reference implementations
```

## Model Architecture Details

### Scratch Model (`model_scratch.py`)
- **Encoder**: Custom CNN with 4 Conv2D blocks (32→64→128→256 filters)
- **Attention**: Bahdanau (Additive) Attention
- **Decoder**: LSTM/GRU with attention integration
- **Input Size**: 299×299 pixels
- **Output**: Features shape `[batch, 4, 256]` (4 spatial locations, 256-dim embeddings)

### Pretrained Model (`model_pretrained.py`)
- **Encoder**: ResNet50V2 or DenseNet121 (ImageNet weights)
- **Feature Extraction**: Intermediate convolutional layer (preserves spatial info)
- **Attention**: Same Bahdanau Attention (for fair comparison)
- **Decoder**: Same LSTM/GRU decoder (for fair comparison)
- **Input Size**: 224×224 pixels
- **Output**: Features shape `[batch, spatial_features, 256]` (varies by backbone)

## Tensor Shape Flow (For Defense Presentation)

### Scratch Model Forward Pass:
```
Input Image: [batch, 299, 299, 3]
  ↓ Conv2D Block 1
[batch, 149, 149, 32]
  ↓ MaxPool
[batch, 74, 74, 32]
  ↓ Conv2D Block 2
[batch, 37, 37, 64]
  ↓ MaxPool
[batch, 18, 18, 64]
  ↓ Conv2D Block 3
[batch, 9, 9, 128]
  ↓ MaxPool
[batch, 4, 4, 128]
  ↓ Conv2D Block 4
[batch, 2, 2, 256]
  ↓ Reshape
[batch, 4, 256]  ← Encoder Output
  ↓ Attention Mechanism
Context Vector: [batch, 256]
  ↓ Decoder (LSTM)
Predictions: [batch, vocab_size]
```

### Pretrained Model Forward Pass:
```
Input Image: [batch, 224, 224, 3]
  ↓ ResNet50V2 Backbone
[batch, 14, 14, 1024]  (conv4_block6_out)
  ↓ Reshape
[batch, 196, 1024]
  ↓ Dense Projection
[batch, 196, 256]  ← Encoder Output
  ↓ Attention Mechanism
Context Vector: [batch, 256]
  ↓ Decoder (LSTM)
Predictions: [batch, vocab_size]
```

## Key Differences for Defense

1. **Encoder Architecture**:
   - **Scratch**: Custom CNN (4 blocks, ~4 spatial features)
   - **Pretrained**: ResNet50V2 (196 spatial features from conv4_block6_out)

2. **Spatial Resolution**:
   - **Scratch**: Lower spatial resolution (2×2 = 4 locations)
   - **Pretrained**: Higher spatial resolution (14×14 = 196 locations)

3. **Feature Richness**:
   - **Scratch**: Learned from scratch on medical data
   - **Pretrained**: Leverages ImageNet features (transfer learning)

4. **Training Efficiency**:
   - **Scratch**: Requires more epochs, learns all features
   - **Pretrained**: Faster convergence, fine-tuning option

## Compatibility with Existing Checkpoints

The GUI (`app_gui.py`) is designed to work with:
- **New checkpoints**: `encoder_weights.weights.h5`, `decoder_weights.weights.h5`, `tokenizer.pickle`
- **Existing checkpoints**: `checkpoints-models/Scratch-Attempt(1)s-Model/` (compatible structure)

## Troubleshooting

### Model Loading Issues
- **Error**: "Tokenizer file not found"
  - Solution: Ensure `tokenizer.pickle` or `tokenizer.pkl` exists in checkpoint directory

- **Error**: "Encoder/decoder weights not found"
  - Solution: Check file names match expected patterns (see `app_gui.py` load logic)

### Shape Mismatch Errors
- **Error**: "Input shape mismatch"
  - Solution: Ensure input image is resized to correct size (299 for scratch, 224 for pretrained)

### GPU Memory Issues (Colab)
- **Solution**: Reduce batch size or use mixed precision training
- **Solution**: Use gradient checkpointing for large models

## Evaluation and Verification

Before testing in the GUI, use the evaluation cells in the Colab notebook to verify model performance:

1. **BLEU Scores**: Quantitative metrics (BLEU-1 through BLEU-4)
2. **Visualization**: Side-by-side comparison of predictions vs ground truth
3. **Attention Maps**: Visualize what the model focuses on for each word
4. **Model Statistics**: Parameter counts and architecture summary

The evaluation section (Section 9) in `train_colab_template.ipynb` includes:
- `evaluate_image()`: Generate captions for single images
- `calculate_bleu_scores()`: Compute BLEU metrics on validation set
- `visualize_predictions()`: Display 9 sample predictions with similarity scores
- `visualize_attention()`: Show attention heatmaps over images
- `print_model_summary()`: Display model architecture statistics

## Next Steps

1. **Train Scratch Model**: Use `train_scratch_model.ipynb` in Colab
2. **Train Pretrained Model**: Use `train_pretrained_model.ipynb` in Colab
3. **Evaluate Models**: Use `evaluation_utilities.ipynb` to verify performance
4. **Download Models**: Download trained weights to local `checkpoints-models/` directory
5. **Test GUI**: Run `app_gui.py` locally to test both models
6. **Compare Results**: Use evaluation metrics for defense presentation

## Notebook Workflow Summary

```
┌─────────────────────────────────────┐
│ data_utilities.py (Shared)          │
│ - download_dataset_kagglehub()      │
│ - load_and_preprocess_data()         │
│ - get_image_preprocessing_fn()       │
└─────────────────────────────────────┘
              │
              ├──────────────────────┐
              │                      │
              ↓                      ↓
┌─────────────────────────┐  ┌─────────────────────────┐
│ train_scratch_model.ipynb│  │train_pretrained_model.ipynb│
│ - Import data_utilities │  │ - Import data_utilities │
│ - Preprocessing (299x299)│  │ - Preprocessing (224x224)│
│ - Scratch model training │  │ - Pretrained training   │
│ - Save weights          │  │ - Save weights          │
└─────────────────────────┘  └─────────────────────────┘
              │                      │
              └──────────┬───────────┘
                         ↓
        ┌─────────────────────────────────────┐
        │ evaluation_utilities.ipynb            │
        │ - Import data_utilities               │
        │ - Load trained model                  │
        │ - Calculate BLEU scores              │
        │ - Visualize predictions              │
        │ - Attention maps                      │
        │ - Model statistics                    │
        └─────────────────────────────────────┘
                         ↓
        ┌─────────────────────────────────────┐
        │ app_gui.py (Local)                  │
        │ - Load weights                      │
        │ - Test inference                    │
        │ - Compare models                    │
        └─────────────────────────────────────┘
```

## References

- Dataset: [IU X-Ray Dataset on Kaggle](https://www.kaggle.com/datasets/raddar/chest-xrays-indiana-university)
- Architecture: Bahdanau Attention (Bahdanau et al., 2015)
- Backbone: ResNet50V2 (He et al., 2016), DenseNet121 (Huang et al., 2017)

