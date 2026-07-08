# Code Documentation

This file contains all comments, docstrings, and documentation extracted from the codebase.

## Table of Contents

1. [Model Architecture Documentation](#model-architecture-documentation)
2. [Tensor Shape Annotations](#tensor-shape-annotations)
3. [Function Documentation](#function-documentation)
4. [Notebook Documentation](#notebook-documentation)

---

## Model Architecture Documentation

### model_scratch.py

#### Module Overview
Custom CNN Encoder-Decoder Model for Medical X-Ray Image Captioning

This module implements a custom-built CNN encoder with Bahdanau (Additive) Attention and RNN decoder. The encoder is built from scratch using Conv2D layers (NO pretrained weights).

**Architecture:**
- CNN_Encoder: Custom CNN stack (Conv2D → BatchNorm → LeakyReLU → MaxPool)
- BahdanauAttention: Additive attention mechanism
- RNN_Decoder: GRU/LSTM decoder with attention integration

**Author:** Lead TensorFlow Engineer  
**Framework:** TensorFlow 2.x / Keras

#### CNN_Encoder Class

Custom CNN Encoder built from scratch (NO pretrained layers).

Demonstrates deep understanding of CNN feature extraction layers. Uses Model Subclassing API for maximum control over architecture.

**Architecture:**
```
Input [batch, 299, 299, 3]
→ Conv2D Block 1 (32 filters) → [batch, 149, 149, 32]
→ Conv2D Block 2 (64 filters) → [batch, 74, 74, 64]
→ Conv2D Block 3 (128 filters) → [batch, 37, 37, 128]
→ Conv2D Block 4 (256 filters) → [batch, 18, 18, 256]
→ Reshape → [batch, 18*18, 256] = [batch, 324, 256]
→ Dense projection → [batch, 324, embedding_dim]
```

**Args:**
- `embedding_dim` (int): Dimension of the embedding space (default: 256)

**Block Details:**
- Block 1: 32 filters, kernel 3x3, stride 2
  - Input: [batch, 299, 299, 3] → Output: [batch, 149, 149, 32]
  - After MaxPool: [batch, 74, 74, 32]
- Block 2: 64 filters
  - Input: [batch, 74, 74, 32] → Output: [batch, 37, 37, 64]
  - After MaxPool: [batch, 18, 18, 64]
- Block 3: 128 filters
  - Input: [batch, 18, 18, 64] → Output: [batch, 9, 9, 128]
  - After MaxPool: [batch, 4, 4, 128]
- Block 4: 256 filters
  - Input: [batch, 4, 4, 128] → Output: [batch, 2, 2, 256]
  - No pooling here to preserve spatial dimensions for attention

**Reshape:**
- Reshape to [batch, spatial_features, channels] for attention mechanism
- Final spatial size: 2x2 = 4 spatial locations
- Shape: [batch, 2, 2, 256] → [batch, 4, 256]

**Projection:**
- Project to embedding dimension
- Input: [batch, 4, 256] → Output: [batch, 4, embedding_dim]

#### CNN_Encoder.call() Method

Forward pass through the custom CNN encoder.

**Args:**
- `x`: Input image tensor [batch_size, height, width, channels]
- `training`: Boolean flag for training mode (affects BatchNorm)

**Returns:**
- `features`: Encoded features [batch_size, spatial_features, embedding_dim]

**Tensor Flow:**
- Input shape: [batch_size, 299, 299, 3]
- Block 1: [batch, 149, 149, 32] → [batch, 74, 74, 32]
- Block 2: [batch, 37, 37, 64] → [batch, 18, 18, 64]
- Block 3: [batch, 9, 9, 128] → [batch, 4, 4, 128]
- Block 4: [batch, 2, 2, 256]
- Reshape: [batch, 2, 2, 256] → [batch, 4, 256]
- Projection: [batch, 4, 256] → [batch, 4, embedding_dim]

#### BahdanauAttention Class

Bahdanau (Additive) Attention Mechanism.

Implements the additive attention mechanism proposed by Bahdanau et al. (2015). This attention mechanism computes alignment scores using a feed-forward network with a single hidden layer.

**Architecture:**
```
features: [batch, num_features, embed_dim]
hidden: [batch, units]
→ Compute alignment scores → [batch, num_features, 1]
→ Apply softmax → attention_weights [batch, num_features]
→ Weighted sum → context_vector [batch, embed_dim]
```

**Args:**
- `units` (int): Number of units in the attention mechanism (typically matches decoder units)

**Layers:**
- W1: Projects features to attention space
  - Input: [batch, num_features, embed_dim] → Output: [batch, num_features, units]
- W2: Projects hidden state to attention space
  - Input: [batch, units] → Output: [batch, units]
- V: Projects to scalar score
  - Input: [batch, num_features, units] → Output: [batch, num_features, 1]

#### BahdanauAttention.call() Method

Compute attention context vector and weights.

**Args:**
- `features`: Encoder features [batch_size, num_features, embed_dim]
- `hidden`: Decoder hidden state [batch_size, units]

**Returns:**
- `context_vector`: Weighted feature vector [batch_size, embed_dim]
- `attention_weights`: Attention distribution [batch_size, num_features]

**Tensor Flow:**
- features shape: [batch, num_features, embed_dim]
- hidden shape: [batch, units]
- Expand hidden: [batch, units] → [batch, 1, units]
- Compute alignment scores:
  - W1(features): [batch, num_features, embed_dim] → [batch, num_features, units]
  - W2(hidden): [batch, 1, units] → [batch, 1, units]
  - Broadcast addition: [batch, num_features, units] + [batch, 1, units] = [batch, num_features, units]
  - score shape: [batch, num_features, units]
- Project to scalar: [batch, num_features, units] → [batch, num_features, 1]
- attention_weights shape: [batch, num_features, 1]
- Apply softmax: [batch, num_features, 1] → [batch, num_features, 1]
- Compute context: attention_weights [batch, num_features, 1] * features [batch, num_features, embed_dim]
- context_vector shape: [batch, num_features, embed_dim]
- Sum over spatial: [batch, num_features, embed_dim] → [batch, embed_dim]
- Squeeze: [batch, num_features, 1] → [batch, num_features]

#### RNN_Decoder Class

RNN Decoder with Bahdanau Attention for sequence generation.

**Architecture:**
```
Input token: [batch, 1] (integer token ID)
→ Embedding: [batch, 1, embed_dim]
→ Concatenate with context: [batch, 1, embed_dim + embed_dim] = [batch, 1, 2*embed_dim]
→ GRU/LSTM: [batch, 1, units]
→ Dense layers: [batch, vocab_size]
```

**Args:**
- `embedding_dim` (int): Dimension of word embeddings (default: 256)
- `units` (int): Number of units in RNN cell (default: 512)
- `vocab_size` (int): Size of vocabulary (including special tokens)
- `rnn_type` (str): 'gru' or 'lstm' (default: 'lstm')

**Layers:**
- Word embedding layer: Input [batch, 1] (token indices) → Output [batch, 1, embedding_dim]
- Attention mechanism: BahdanauAttention
- RNN layer: GRU or LSTM with return_sequences=True, return_state=True
- Fully connected layers:
  - fc1: Input [batch, 1, units] → Output [batch, units]
  - fc2: Input [batch, units] → Output [batch, vocab_size]

#### RNN_Decoder.call() Method

Forward pass through the decoder with attention.

**Args:**
- `x`: Input token [batch_size, 1] (integer token ID)
- `features`: Encoder features [batch_size, num_features, embed_dim]
- `hidden`: Hidden state [batch_size, units]
- `carry`: Cell state for LSTM [batch_size, units] (None for GRU)
- `training`: Boolean flag for training mode

**Returns:**
- `predictions`: Logits over vocabulary [batch_size, vocab_size]
- `hidden`: Updated hidden state [batch_size, units]
- `carry`: Updated cell state [batch_size, units] (for LSTM) or None (for GRU)
- `attention_weights`: Attention distribution [batch_size, num_features]

**Tensor Flow:**
- x shape: [batch, 1] (token indices)
- features shape: [batch, num_features, embed_dim]
- hidden shape: [batch, units]
- Step 1: Compute attention
  - context_vector: [batch, embed_dim]
  - attention_weights: [batch, num_features]
- Step 2: Embed input token
  - x: [batch, 1] → [batch, 1, embedding_dim]
- Step 3: Concatenate context with embedded token
  - Expand context: [batch, embed_dim] → [batch, 1, embed_dim]
  - Concatenate: [batch, 1, embed_dim] + [batch, 1, embed_dim] = [batch, 1, 2*embed_dim]
- Step 4: Pass through RNN
  - LSTM: x [batch, 1, 2*embed_dim], initial_state=[hidden, carry]
    - Output: output [batch, 1, units], state_h [batch, units], state_c [batch, units]
  - GRU: x [batch, 1, 2*embed_dim], initial_state=hidden
    - Output: output [batch, 1, units], state [batch, units]
- Step 5: Project to vocabulary
  - output: [batch, 1, units] → [batch, units] (after fc1)
  - Reshape: [batch, 1, units] → [batch, units]
  - Final projection: [batch, units] → [batch, vocab_size]

#### RNN_Decoder.reset_state() Method

Reset RNN hidden and cell states to zeros.

**Args:**
- `batch_size`: Batch size for state initialization

**Returns:**
- List containing [hidden_state, cell_state] for LSTM or [hidden_state] for GRU

---

### model_pretrained.py

#### Module Overview
Transfer Learning Encoder-Decoder Model for Medical X-Ray Image Captioning

This module implements a high-performance model using Transfer Learning with ResNet50V2 or DenseNet121 as the encoder backbone. Demonstrates industry-standard adaptation of pretrained models for medical imaging tasks.

**Architecture:**
- CNN_Encoder_Pretrained: ResNet50V2/DenseNet121 backbone with feature extraction
- BahdanauAttention: Reused from scratch model for fair comparison
- RNN_Decoder: Same decoder structure as scratch model

**Author:** Lead TensorFlow Engineer  
**Framework:** TensorFlow 2.x / Keras

#### CNN_Encoder_Pretrained Class

Transfer Learning Encoder using ResNet50V2 or DenseNet121.

Extracts features from intermediate convolutional layers (not final classification) and reshapes them to be compatible with the attention mechanism. This approach preserves spatial information crucial for attention-based captioning.

**Architecture (ResNet50V2 example):**
```
Input [batch, 224, 224, 3]
→ ResNet50V2 backbone (up to conv4_block6_out)
→ Feature map: [batch, 14, 14, 1024] (example)
→ Reshape: [batch, 14*14, 1024] = [batch, 196, 1024]
→ Dense projection: [batch, 196, attention_dim]
```

**Args:**
- `embedding_dim` (int): Dimension of the embedding space (default: 256)
- `backbone` (str): 'resnet50v2' or 'densenet121' (default: 'resnet50v2')
- `fine_tune` (bool): If True, unfreeze backbone layers for fine-tuning (default: False)
- `input_shape` (tuple): Input image shape (default: (224, 224, 3))

**ResNet50V2 Details:**
- ResNet50V2 with ImageNet weights
- Input: [batch, 224, 224, 3]
- Output at conv4_block6_out: [batch, 14, 14, 1024] (for 224x224 input)
- Expected feature dimensions:
  - For 224x224 input: [batch, 14, 14, 1024]
  - For 299x299 input: [batch, 19, 19, 1024]

**DenseNet121 Details:**
- DenseNet121 with ImageNet weights
- Input: [batch, 224, 224, 3]
- Output at conv4_block (last dense block): [batch, 7, 7, 1024] (for 224x224 input)

**Fine-tuning:**
- If `fine_tune=False`: Freeze all backbone layers (transfer learning mode)
- If `fine_tune=True`: Unfreeze top layers
  - ResNet50V2: Unfreeze conv5 blocks (last 3 blocks)
  - DenseNet121: Unfreeze last dense block

**Feature Extraction:**
- Create a model that outputs features from intermediate layer
- This allows extraction of spatial feature maps instead of global pooled features
- For ResNet50V2: Extract from conv4_block6_out layer
- For DenseNet121: Use backbone output directly (already before global pooling)

**Reshape:**
- Reshape layer to convert spatial feature maps to sequence format
- Input: [batch, height, width, channels]
- Output: [batch, height*width, channels]
- Exact dimensions depend on input size and backbone

**Projection:**
- Dense layer to project features to embedding dimension
- Input: [batch, spatial_features, feature_channels]
- Output: [batch, spatial_features, embedding_dim]

#### CNN_Encoder_Pretrained.call() Method

Forward pass through the pretrained encoder.

**Args:**
- `x`: Input image tensor [batch_size, height, width, channels]
- `training`: Boolean flag for training mode (affects BatchNorm in backbone)

**Returns:**
- `features`: Encoded features [batch_size, spatial_features, embedding_dim]

**Tensor Flow:**
- Input shape: [batch_size, height, width, 3]
- For ResNet50V2/DenseNet121, typically [batch, 224, 224, 3] or [batch, 299, 299, 3]
- Extract features from intermediate layer:
  - ResNet50V2 (224x224): [batch, 14, 14, 1024]
  - ResNet50V2 (299x299): [batch, 19, 19, 1024]
  - DenseNet121 (224x224): [batch, 7, 7, 1024]
- features shape: [batch, height, width, feature_channels]
- Get spatial dimensions dynamically
- Reshape to sequence: [batch, height, width, channels] → [batch, height*width, channels]
  - Example: [batch, 14, 14, 1024] → [batch, 196, 1024]
- Project to embedding: [batch, spatial_features, feature_channels] → [batch, spatial_features, embedding_dim]
  - Example: [batch, 196, 1024] → [batch, 196, 256]

#### CNN_Encoder_Pretrained.get_feature_shape() Method

Compute the output feature shape for a given input shape. Useful for understanding tensor dimensions during defense presentation.

**Args:**
- `input_shape`: Tuple (height, width, channels)

**Returns:**
- Tuple (batch, spatial_features, embedding_dim) - example output shape

---

### app_gui.py

#### Module Overview
Desktop GUI Application for Medical X-Ray Image Captioning

A Tkinter-based desktop application that allows users to:
- Switch between Scratch Model and Pretrained Model
- Load model weights from saved checkpoints
- Upload X-ray images and generate medical reports
- View side-by-side comparison (image left, report right)

**Author:** Lead TensorFlow Engineer  
**Framework:** TensorFlow 2.x / Keras, Tkinter

#### MedicalCaptioningGUI Class

Main GUI application for medical X-ray captioning.

**Features:**
- Model selection (Scratch vs Pretrained)
- Weight loading from checkpoints
- Image upload and preprocessing
- Greedy search inference
- Side-by-side display

**Model State:**
- `current_model_type`: 'scratch' or 'pretrained'
- `encoder`: Encoder model instance
- `decoder`: Decoder model instance
- `tokenizer`: Tokenizer instance
- `model_loaded`: Boolean flag

**Hyperparameters:**
- `EMBEDDING_DIM`: 256
- `UNITS`: 512
- `VOCAB_SIZE`: Determined from tokenizer
- `INPUT_SIZE`: 299 (scratch) or 224 (pretrained)

#### MedicalCaptioningGUI.preprocess_image() Method

Preprocess image for model inference.

**Args:**
- `image_path`: Path to image file

**Returns:**
- Preprocessed image tensor [1, height, width, 3]

**Process:**
1. Read image file
2. Decode image (handle both PNG and JPEG)
3. Convert to float32 and normalize to [0, 1]
4. Resize to model input size
5. Normalize:
   - Pretrained: Use ImageNet preprocessing
   - Scratch: Normalize to [-1, 1]
6. Add batch dimension: [height, width, 3] → [1, height, width, 3]

#### MedicalCaptioningGUI.generate_report() Method

Generate medical report using greedy search inference.

**Process:**
1. Encode image: [1, height, width, 3] → [1, spatial_features, embedding_dim]
2. Initialize decoder state
3. Get start token
4. Greedy search loop (max 60 tokens):
   - Decode one step:
     - Input: dec_input [1, 1], features [1, spatial_features, embed_dim], hidden [1, units]
     - Output: predictions [1, vocab_size], hidden [1, units], carry [1, units], attn_weights [1, spatial_features]
   - Get predicted token (greedy: argmax)
   - Convert to word
   - Stop on end token
   - Skip special tokens in output
   - Update decoder input for next step
5. Format and display report

---

### data_utilities.py

#### Module Overview
Shared Data Loading and Preprocessing Utilities for Medical X-Ray Captioning

This module provides reusable functions for:
- Downloading dataset from KaggleHub
- Loading and preprocessing medical reports
- Text cleaning and tokenization
- Train/validation split

Can be imported by training notebooks and evaluation notebooks.

#### download_dataset_kagglehub() Function

Download dataset from KaggleHub if not already present.

**Args:**
- `data_dir`: Target directory for dataset (default: '/content/images')

**Returns:**
- `str`: Path to dataset directory

**Process:**
1. Check if dataset already exists
2. If not, download from KaggleHub
3. Copy to target directory
4. Verify dataset structure

#### clean_text() Function

Clean medical report text.

**Removes:**
- Special characters (x-xxxx, xxxx)
- Non-alphanumeric characters
- Extra whitespace

**Args:**
- `text`: Raw text string

**Returns:**
- `str`: Cleaned text string

#### load_and_preprocess_data() Function

Load and preprocess medical X-ray dataset.

**This function:**
1. Loads CSV files (indiana_projections.csv, indiana_reports.csv)
2. Cleans and processes captions
3. Creates image-caption pairs
4. Splits into train/validation sets
5. Tokenizes captions
6. Converts to padded sequences

**Args:**
- `data_dir`: Directory containing dataset (default: '/content/images')
- `test_size`: Validation split ratio (default: 0.2)
- `random_state`: Random seed for reproducibility (default: 42)
- `max_len`: Maximum caption length for padding (default: 60)

**Returns:**
- `tuple`: (train_pairs, val_pairs, tokenizer, train_seqs, val_seqs, vocab_size)
  - `train_pairs`: List of (image_path, caption) tuples for training
  - `val_pairs`: List of (image_path, caption) tuples for validation
  - `tokenizer`: Fitted Keras Tokenizer
  - `train_seqs`: Padded training sequences [num_samples, max_len]
  - `val_seqs`: Padded validation sequences [num_samples, max_len]
  - `vocab_size`: Vocabulary size (including special tokens)

**Process:**
- Skip very short captions (less than 3 words)
- Create pairs with `<start>` and `<end>` tokens
- Use Keras Tokenizer with `<unk>` token
- Pad sequences to max_len

#### get_image_preprocessing_fn() Function

Get image preprocessing function for specific model type.

**Args:**
- `img_size`: Target image size (299 for scratch, 224 for pretrained)
- `model_type`: 'scratch' or 'pretrained' (default: 'scratch')

**Returns:**
- `function`: Image preprocessing function compatible with tf.data.Dataset.map()

**Scratch Model Preprocessing:**
- Load and decode image (handles both PNG and JPEG)
- Convert to float32
- Resize to img_size x img_size
- Normalize to [-1, 1]

**Pretrained Model Preprocessing:**
- Load and decode image (handles both PNG and JPEG)
- Convert to float32
- Resize to img_size x img_size
- Use ImageNet preprocessing (resnet_v2.preprocess_input)

---

## Notebook Documentation

### train_scratch_model.ipynb

#### Overview
Medical X-Ray Captioning - Scratch Model Training

This notebook trains the **Custom CNN Encoder** model (built from scratch) on Google Colab with GPU acceleration.

**Model Architecture:**
- **Encoder**: Custom CNN with 4 Conv2D blocks (32→64→128→256 filters)
- **Attention**: Bahdanau (Additive) Attention
- **Decoder**: LSTM/GRU with attention integration
- **Input Size**: 299×299 pixels
- **Normalization**: [-1, 1] range

**Workflow:**
1. Install dependencies
2. Mount Google Drive
3. Upload model files
4. Download dataset (KaggleHub)
5. Preprocess data
6. Create data pipeline
7. Train model
8. Save model weights

**Files to Upload:**
- `model_scratch.py`
- `data_utilities.py`

**Data Pipeline:**
- Batch size: 32
- Image size: 299x299
- Normalization: [-1, 1]
- Shuffle: 1000 samples
- Prefetch: AUTOTUNE

**Training:**
- Epochs: 20
- Optimizer: Adam (learning_rate=1e-4)
- Loss: SparseCategoricalCrossentropy with masking
- Checkpoint saving: Every 5 epochs

**Model Saving:**
- Encoder weights: `encoder_weights.weights.h5`
- Decoder weights: `decoder_weights.weights.h5`
- Tokenizer: `tokenizer.pickle`

### train_pretrained_model.ipynb

#### Overview
Medical X-Ray Captioning - Pretrained Model Training

This notebook trains the **Transfer Learning Encoder** model (ResNet50V2/DenseNet121) on Google Colab with GPU acceleration.

**Model Architecture:**
- **Encoder**: ResNet50V2 or DenseNet121 (ImageNet pretrained) + Dense projection
- **Attention**: Bahdanau (Additive) Attention
- **Decoder**: LSTM/GRU with attention integration (same as scratch for fair comparison)
- **Input Size**: 224×224 pixels
- **Normalization**: ImageNet preprocessing

**Workflow:**
1. Install dependencies
2. Mount Google Drive
3. Upload model files
4. Download dataset (KaggleHub)
5. Preprocess data
6. Create data pipeline
7. Train model
8. Save model weights

**Files to Upload:**
- `model_pretrained.py`
- `model_scratch.py` (for decoder)
- `data_utilities.py`

**Data Pipeline:**
- Batch size: 32
- Image size: 224x224
- Normalization: ImageNet preprocessing
- Shuffle: 1000 samples
- Prefetch: AUTOTUNE

**Training:**
- Epochs: 20 (may need fewer since backbone is pretrained)
- Optimizer: Adam (learning_rate=5e-5) - Lower LR than scratch
- Loss: SparseCategoricalCrossentropy with masking
- Fine-tuning: Controlled by `FINE_TUNE` flag
- Checkpoint saving: Every 5 epochs

**Model Saving:**
- Encoder weights: `encoder_weights.weights.h5`
- Decoder weights: `decoder_weights.weights.h5`
- Tokenizer: `tokenizer.pickle`

### evaluation_utilities.ipynb

#### Overview
Medical X-Ray Captioning - Evaluation & Visualization Utilities

This notebook provides shared utilities for evaluating and visualizing trained models (both Scratch and Pretrained).

**Features:**
- **Evaluation Functions**: BLEU score calculation, single image evaluation
- **Visualization**: Sample predictions, attention maps
- **Model Statistics**: Parameter counts, architecture summary

**Usage:**
1. Load trained model (from `train_scratch_model.ipynb` or `train_pretrained_model.ipynb`)
2. Load validation data
3. Run evaluation cells
4. Visualize results

**Compatible Models:**
- ✅ Scratch Model (299x299, [-1,1] normalization)
- ✅ Pretrained Model (224x224, ImageNet preprocessing)

**Files to Upload:**
- `model_scratch.py` and/or `model_pretrained.py`
- `data_utilities.py`

**Configuration:**
- `MODEL_TYPE`: 'scratch' or 'pretrained'
- `IMG_SIZE`: 299 for scratch, 224 for pretrained
- `CHECKPOINT_DIR`: Path to model checkpoint directory

**Evaluation Functions:**
- `evaluate_image()`: Generate caption for single image using greedy search
- `calculate_bleu_scores()`: Calculate BLEU-1, BLEU-2, BLEU-3, BLEU-4 scores
- `visualize_predictions()`: Visualize model predictions vs ground truth
- `visualize_attention()`: Visualize attention weights over the image
- `print_model_summary()`: Print model architecture summary and parameter counts

**Attention Visualization:**
- Reshapes attention weights to spatial dimensions
- For scratch model: 2x2 = 4 features
- For pretrained: varies (e.g., 14x14 = 196 for ResNet50V2)
- Upsamples attention map to image size for visualization
- Shows attention heatmap overlaid on image for each word

---

## Tensor Shape Annotations

### Encoder Flow (Scratch Model)

```
Input Image: [batch, 299, 299, 3]
↓
Conv2D Block 1: [batch, 149, 149, 32]
↓
MaxPool: [batch, 74, 74, 32]
↓
Conv2D Block 2: [batch, 37, 37, 64]
↓
MaxPool: [batch, 18, 18, 64]
↓
Conv2D Block 3: [batch, 9, 9, 128]
↓
MaxPool: [batch, 4, 4, 128]
↓
Conv2D Block 4: [batch, 2, 2, 256]
↓
Reshape: [batch, 4, 256]
↓
Dense Projection: [batch, 4, embedding_dim]
```

### Encoder Flow (Pretrained Model - ResNet50V2)

```
Input Image: [batch, 224, 224, 3]
↓
ResNet50V2 Backbone: [batch, 14, 14, 1024]
↓
Reshape: [batch, 196, 1024]
↓
Dense Projection: [batch, 196, embedding_dim]
```

### Attention Mechanism Flow

```
Features: [batch, num_features, embed_dim]
Hidden: [batch, units]
↓
W1(features): [batch, num_features, units]
W2(hidden): [batch, 1, units]
↓
Add & Tanh: [batch, num_features, units]
↓
V(score): [batch, num_features, 1]
↓
Softmax: [batch, num_features, 1]
↓
Weighted Sum: [batch, num_features, embed_dim]
↓
Reduce Sum: [batch, embed_dim]
```

### Decoder Flow

```
Input Token: [batch, 1]
↓
Embedding: [batch, 1, embed_dim]
↓
Attention Context: [batch, embed_dim] → [batch, 1, embed_dim]
↓
Concatenate: [batch, 1, 2*embed_dim]
↓
RNN (LSTM/GRU): [batch, 1, units]
↓
FC1: [batch, units]
↓
FC2: [batch, vocab_size]
```

### Inference Flow (Greedy Search)

```
Image: [1, height, width, 3]
↓
Encoder: [1, spatial_features, embed_dim]
↓
Initialize: hidden [1, units], carry [1, units]
↓
For each step:
  Token: [1, 1]
  ↓
  Decoder: predictions [1, vocab_size]
  ↓
  Argmax: predicted_id (scalar)
  ↓
  Convert to word
  ↓
  Stop if <end>
```

---

## Function Documentation

### Model Functions

#### CNN_Encoder.__init__()
Initialize custom CNN encoder with specified embedding dimension.

#### CNN_Encoder.call()
Forward pass through encoder. Returns encoded features.

#### BahdanauAttention.__init__()
Initialize attention mechanism with specified units.

#### BahdanauAttention.call()
Compute attention context vector and weights from features and hidden state.

#### RNN_Decoder.__init__()
Initialize RNN decoder with embedding dimension, units, vocab size, and RNN type.

#### RNN_Decoder.call()
Forward pass through decoder with attention. Returns predictions, hidden state, carry state, and attention weights.

#### RNN_Decoder.reset_state()
Reset RNN hidden and cell states to zeros for given batch size.

#### CNN_Encoder_Pretrained.__init__()
Initialize pretrained encoder with backbone, embedding dimension, fine-tuning flag, and input shape.

#### CNN_Encoder_Pretrained.call()
Forward pass through pretrained encoder. Returns encoded features.

#### CNN_Encoder_Pretrained.get_feature_shape()
Compute output feature shape for given input shape.

### GUI Functions

#### MedicalCaptioningGUI.__init__()
Initialize GUI application with root window.

#### MedicalCaptioningGUI.setup_ui()
Initialize user interface components.

#### MedicalCaptioningGUI.on_model_selection_change()
Handle model type selection change.

#### MedicalCaptioningGUI.load_model_weights()
Load model weights from checkpoint directory.

#### MedicalCaptioningGUI.upload_image()
Upload and display X-ray image.

#### MedicalCaptioningGUI.preprocess_image()
Preprocess image for model inference.

#### MedicalCaptioningGUI.generate_report()
Generate medical report using greedy search inference.

### Data Utility Functions

#### download_dataset_kagglehub()
Download dataset from KaggleHub if not already present.

#### clean_text()
Clean medical report text by removing special characters and normalizing.

#### load_and_preprocess_data()
Load and preprocess medical X-ray dataset with train/val split and tokenization.

#### get_image_preprocessing_fn()
Get image preprocessing function for specific model type.

---

## Notes

- All tensor shapes are documented at each transformation step
- Shape annotations use format: [batch, height, width, channels] or [batch, sequence, features]
- Comments explain the purpose of each layer and transformation
- Model architecture is designed for fair comparison between scratch and pretrained approaches
- Same decoder and attention mechanism used for both models ensures fair comparison

