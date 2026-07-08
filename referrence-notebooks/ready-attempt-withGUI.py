# %% [markdown]
# # **Setup & Libraries**

# %%
!pip install kagglehub nltk gradio --quiet

import os
import re
import shutil
from glob import glob

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import cv2

import tensorflow as tf
from tensorflow.keras import layers

import kagglehub


# %% [markdown]
# # **Download Dataset**

# %%
DATA_DIR = "/content/images"

if os.path.exists(DATA_DIR):
    print("Dataset already exists.")
else:
    print("Downloading dataset...")
    path = kagglehub.dataset_download("raddar/chest-xrays-indiana-university")
    shutil.copytree(path, DATA_DIR)
    print("Dataset downloaded successfully.")


# %% [markdown]
# **Load Images**

# %%
IMAGES_DIR = "/content/images/images/images_normalized"
image_paths = glob(IMAGES_DIR + "/*.png")

plt.figure(figsize=(15, 8))
for i in range(min(6, len(image_paths))):
    img = cv2.imread(image_paths[i])
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    plt.subplot(2, 3, i + 1)
    plt.imshow(img)
    plt.title(image_paths[i].split('/')[-1], fontsize=9)
    plt.axis("off")

plt.tight_layout()
plt.show()

# %% [markdown]
# ## **PreProcessing Phase**

# %% [markdown]
# **Load CSV Files**

# %%
projections = pd.read_csv("/content/images/indiana_projections.csv")
reports = pd.read_csv("/content/images/indiana_reports.csv")

master = pd.merge(projections, reports, on="uid")
master = master[["filename", "impression"]]

master.head()


# %% [markdown]
# **Text Cleaning**

# %%
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"x-xxxx|xxxx", "", text)
    text = re.sub(r"[^a-z0-9\s]", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()

master["impression"] = master["impression"].fillna("")
master["impression"] = master["impression"].apply(clean_text)


# %% [markdown]
# **Image-Caption Pairs**

# %%
pairs = []

for _, row in master.iterrows():
    caption = row["impression"]
    if caption == "":
        continue

    caption = "<start> " + caption + " <end>"
    img_path = os.path.join(IMAGES_DIR, row["filename"])

    if os.path.exists(img_path):
        pairs.append((img_path, caption))

print("Valid pairs:", len(pairs))


# %% [markdown]
# **Text Vectorization**

# %%
MAX_LEN = 60
MAX_TOKENS = 10000

vectorizer = layers.TextVectorization(
    max_tokens=MAX_TOKENS,
    output_mode="int",
    output_sequence_length=MAX_LEN + 1
)

captions = [c for _, c in pairs]
vectorizer.adapt(captions)

vocab = vectorizer.get_vocabulary()
word_to_index = {w: i for i, w in enumerate(vocab)}


START_TOKEN = word_to_index["start"]
END_TOKEN   = word_to_index["end"]

print("Start token:", START_TOKEN)
print("End token:", END_TOKEN)

# %% [markdown]
# **Image Loader**

# %%
IMG_SIZE = (224, 224)

def load_image(path):
    img = tf.io.read_file(path)
    img = tf.image.decode_png(img, channels=3)
    img = tf.image.resize(img, IMG_SIZE)
    img = tf.keras.applications.resnet50.preprocess_input(img)
    return img

# %% [markdown]
# **Dataset Pipeline**

# %%
BATCH_SIZE = 16
AUTOTUNE = tf.data.AUTOTUNE

paths = [p for p, _ in pairs]
texts = [t for _, t in pairs]

def map_fn(img_path, caption):
    img = load_image(img_path)
    caption = vectorizer(caption)
    return img, caption

dataset = tf.data.Dataset.from_tensor_slices((paths, texts))
dataset = dataset.map(map_fn, num_parallel_calls=AUTOTUNE)
dataset = dataset.shuffle(1000).batch(BATCH_SIZE).prefetch(AUTOTUNE)


# %% [markdown]
# **CNN Encoder**

# %%
base_model = tf.keras.applications.ResNet50(
    include_top=False,
    weights="imagenet"
)


base_model.trainable = True
for layer in base_model.layers[:120]:
    layer.trainable = False

encoder = tf.keras.Sequential([
    base_model,
    layers.GlobalAveragePooling2D(),
    layers.Dense(512, activation="relu")
])


# %% [markdown]
# **Transformer Decoder**

# %%
class TransformerDecoder(layers.Layer):
    def __init__(self, vocab_size, embed_dim=256, num_heads=4, ff_dim=512):
        super().__init__()
        self.embedding = layers.Embedding(vocab_size, embed_dim)
        self.attn1 = layers.MultiHeadAttention(num_heads, embed_dim)
        self.attn2 = layers.MultiHeadAttention(num_heads, embed_dim)
        self.ffn = tf.keras.Sequential([
            layers.Dense(ff_dim, activation="relu"),
            layers.Dense(embed_dim)
        ])
        self.norm1 = layers.LayerNormalization()
        self.norm2 = layers.LayerNormalization()
        self.norm3 = layers.LayerNormalization()
        self.out = layers.Dense(vocab_size)

    def call(self, x, enc_output, training=False):
        x = self.embedding(x)

        causal_mask = tf.linalg.band_part(
            tf.ones((x.shape[1], x.shape[1])), -1, 0
        )

        attn1 = self.attn1(x, x, attention_mask=causal_mask)
        x = self.norm1(x + attn1)

        attn2 = self.attn2(x, enc_output[:, None, :])
        x = self.norm2(x + attn2)

        ffn = self.ffn(x)
        x = self.norm3(x + ffn)

        return self.out(x)


# %% [markdown]
# # **Model**

# %% [markdown]
# **Build Full Model**

# %%
VOCAB_SIZE = len(vocab)


image_input = tf.keras.Input(shape=(224, 224, 3), name="image_input")

caption_input = tf.keras.Input(shape=(MAX_LEN,), name="caption_input")


image_features = encoder(image_input)


decoder = TransformerDecoder(VOCAB_SIZE)
outputs = decoder(caption_input, image_features)


model = tf.keras.Model(
    inputs=[image_input, caption_input],
    outputs=outputs
)

model.summary()


# %% [markdown]
# **Loss Masking**

# %%
loss_object = tf.keras.losses.SparseCategoricalCrossentropy(
    from_logits=True,
    reduction="none"
)

def masked_loss(real, pred):
    """
    real: (batch, seq_len)
    pred: (batch, seq_len, vocab)
    """
    loss = loss_object(real, pred)


    mask = tf.cast(tf.not_equal(real, 0), dtype=loss.dtype)
    loss *= mask

    return tf.reduce_sum(loss) / tf.reduce_sum(mask)


# %% [markdown]
# **Split Input / Target**

# %%
def split_input_target(img, caption):
    """
    caption: (BATCH, MAX_LEN + 1)
    """
    decoder_input = caption[:, :-1]
    decoder_target = caption[:, 1:]
    return img, decoder_input, decoder_target


# %% [markdown]
# **optimizer**

# %%
optimizer = tf.keras.optimizers.Adam(learning_rate=1e-4)

# %% [markdown]
# **Training Step**

# %%
@tf.function
def train_step(img, dec_input, dec_target):
    with tf.GradientTape() as tape:
        predictions = model([img, dec_input], training=True)
        loss = masked_loss(dec_target, predictions)

    gradients = tape.gradient(loss, model.trainable_variables)
    optimizer.apply_gradients(zip(gradients, model.trainable_variables))

    return loss


# %% [markdown]
# **Dataset Preparation(Dataset Final Form)**

# %%
AUTOTUNE = tf.data.AUTOTUNE

dataset_tf = dataset.map(
    lambda img, cap: split_input_target(img, cap),
    num_parallel_calls=AUTOTUNE
).prefetch(AUTOTUNE)


# %% [markdown]
# **Training Loop**

# %%
EPOCHS = 20
patience = 5
best_loss = float("inf")
wait = 0

for epoch in range(EPOCHS):
    total_loss = 0
    steps = 0

    for img, dec_in, dec_tar in dataset_tf:
        batch_loss = train_step(img, dec_in, dec_tar)
        total_loss += batch_loss
        steps += 1

    epoch_loss = total_loss / steps
    print(f"Epoch {epoch+1}/{EPOCHS} - Loss: {epoch_loss:.4f}")


    if epoch_loss < best_loss:
        best_loss = epoch_loss
        wait = 0
        print("Loss improved, continue training")
    else:
        wait += 1
        print(f"No improvement for {wait}/{patience} epochs")
        if wait >= patience:
            print("Early stopping triggered")
            break


# %%
model.save('my_model.h5')

# %% [markdown]
# # **BLEU Score**

# %%
import evaluate

bleu = evaluate.load("bleu")

predictions = []
references = []

for img, true_caption in val_dataset:
    pred_caption = generate_caption(img)   # الدالة بتاعتك
    predictions.append(pred_caption)
    references.append([true_caption])

bleu_score = bleu.compute(predictions=predictions,
                          references=references)

print("BLEU score:", bleu_score)


# %% [markdown]
# # **Save Model**

# %%

import pickle


model.save('deep_learning_model.h5')


with open('tokenizer_deep.pkl', 'wb') as f:
    pickle.dump(tokenizer, f)

print("✅ Files saved: 'deep_learning_model.h5' and 'tokenizer_deep.pkl'")

# %% [markdown]
# # **GUI & Load Model**

# %%
# --- Cell 2: Independent GUI for Prediction ---
import tensorflow as tf
import numpy as np
import pickle
import gradio as gr
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
from PIL import Image
import os

# 1. Load Pre-trained Components
try:
    # Use load_model to read the saved .h5 file
    loaded_model = load_model('deep_learning_model.h5')
    with open('tokenizer_deep.pkl', 'rb') as f:
        loaded_tokenizer = pickle.load(f)
    print("✅ Model and Tokenizer loaded successfully!")
except Exception as e:
    print(f"❌ Error: Files not found. Run Cell 1 first. \n{e}")

# Settings
max_length = 34

# 2. Feature Extractor (InceptionV3)
feature_extractor = tf.keras.applications.InceptionV3(weights='imagenet', include_top=False, pooling='avg')

def generate_caption(img_path):
    # Preprocess Image
    img = Image.open(img_path).convert('RGB')
    img = img.resize((299, 299))
    img = np.array(img) / 255.0
    img = np.expand_dims(img, axis=0)

    # Extract Features
    features = feature_extractor.predict(img, verbose=0)

    # Generate Text
    in_text = 'startseq'
    for i in range(max_length):
        sequence = loaded_tokenizer.texts_to_sequences([in_text])[0]
        sequence = pad_sequences([sequence], maxlen=max_length)
        yhat = loaded_model.predict([features, sequence], verbose=0)
        yhat = np.argmax(yhat)

        word = None
        for w, index in loaded_tokenizer.word_index.items():
            if index == yhat:
                word = w
                break

        if word is None or word == 'endseq':
            break
        in_text += ' ' + word

    return in_text.replace('startseq', '').strip()

# 3. Gradio Function
def predict_ui(input_img):
    temp_path = "temp_prediction.jpg"
    input_img.save(temp_path)
    result = generate_caption(temp_path)
    if os.path.exists(temp_path):
        os.remove(temp_path)
    return result

# Launch UI
demo = gr.Interface(
    fn=predict_ui,
    inputs=gr.Image(type="pil", label="Upload X-Ray"),
    outputs=gr.Textbox(label="Generated Description"),
    title="X-Ray Captioning GUI",
    description="Upload an image to get a caption from your trained model."
)

demo.launch(debug=True)


