# %% [markdown]
# # Chest X-Ray Image Captioning
# 
# Cleaned & Modular Notebook

# %% [markdown]
# ## 1. Install & Imports

# %%

!pip install kagglehub nltk gradio --quiet

import os
import shutil
from glob import glob
import re
import cv2
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import layers
import kagglehub


# %% [markdown]
# ## 2. Download Dataset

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
# ## 3. Load & Visualize Images

# %%

IMAGES_DIR = "/content/images/images/images_normalized"
image_paths = glob(IMAGES_DIR + "/*.png")

plt.figure(figsize=(15, 8))
for i in range(min(6, len(image_paths))):
    img = cv2.imread(image_paths[i])
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    plt.subplot(2, 3, i + 1)
    plt.imshow(img)
    plt.title(os.path.basename(image_paths[i]), fontsize=9)
    plt.axis("off")
plt.tight_layout()
plt.show()


# %% [markdown]
# ## 4. Load Reports & Clean Text

# %%

projections = pd.read_csv("/content/images/indiana_projections.csv")
reports = pd.read_csv("/content/images/indiana_reports.csv")

master = pd.merge(projections, reports, on="uid")[["filename", "impression"]]

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"x-xxxx|xxxx", "", text)
    text = re.sub(r"[^a-z0-9\s]", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()

master["impression"] = master["impression"].fillna("").apply(clean_text)


# %% [markdown]
# ## 5. Image-Caption Pairs

# %%

pairs = []
for _, row in master.iterrows():
    caption = row["impression"]
    if len(caption.split()) < 3:
        continue
    img_path = os.path.join(IMAGES_DIR, row["filename"])
    if os.path.exists(img_path):
        pairs.append((img_path, f"startseq {caption} endseq"))

print("Total pairs:", len(pairs))


# %% [markdown]
# ## 6. Text Vectorization

# %%

MAX_LEN = 40
MAX_TOKENS = 5000

vectorizer = layers.TextVectorization(
    max_tokens=MAX_TOKENS,
    output_sequence_length=MAX_LEN
)
vectorizer.adapt([c for _, c in pairs])

vocab = vectorizer.get_vocabulary()
print("Vocab size:", len(vocab))


# %% [markdown]
# ## 7. Dataset Pipeline

# %%

img_paths = [p for p, _ in pairs]
captions = [c for _, c in pairs]

def process_data(img_path, cap):
    img = tf.io.read_file(img_path)
    img = tf.image.decode_png(img, channels=3)
    img = tf.image.resize(img, (224, 224)) / 255.0

    cap = vectorizer(cap)
    return (img, cap[:-1]), cap[1:]

dataset = tf.data.Dataset.from_tensor_slices((img_paths, captions))
dataset = dataset.map(process_data).shuffle(1000).batch(32).prefetch(tf.data.AUTOTUNE)


# %% [markdown]
# ## 8. Model Definition

# %%

class CNN_Encoder(tf.keras.Model):
    def __init__(self, embed_dim=256):
        super().__init__()
        self.conv1 = layers.Conv2D(32, 3, strides=2, activation='relu', padding='same')
        self.bn1 = layers.BatchNormalization()
        self.conv2 = layers.Conv2D(64, 3, strides=2, activation='relu', padding='same')
        self.global_pool = layers.GlobalAveragePooling2D()
        self.fc = layers.Dense(embed_dim, activation='relu')

    def call(self, x):
        x = self.bn1(self.conv1(x))
        x = self.global_pool(self.conv2(x))
        return self.fc(x)


class SimpleDecoder(layers.Layer):
    def __init__(self, vocab_size, embed_dim=256, num_heads=2):
        super().__init__()
        self.embedding = layers.Embedding(vocab_size, embed_dim, mask_zero=True)
        self.attention = layers.MultiHeadAttention(num_heads=num_heads, key_dim=embed_dim)
        self.layernorm = layers.LayerNormalization()
        self.out = layers.Dense(vocab_size)

    def call(self, x, enc_output):
        x = self.embedding(x)
        enc_output = tf.expand_dims(enc_output, 1)
        attn_out = self.attention(query=x, value=enc_output, key=enc_output)
        x = self.layernorm(x + attn_out)
        return self.out(x)


# %% [markdown]
# ## 9. Compile & Train

# %%

image_input = layers.Input(shape=(224, 224, 3))
caption_input = layers.Input(shape=(None,))

features = CNN_Encoder()(image_input)
outputs = SimpleDecoder(len(vocab))(caption_input, features)

model = tf.keras.Model([image_input, caption_input], outputs)
model.compile(
    optimizer='adam',
    loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True)
)

model.summary()
model.fit(dataset, epochs=20)


# %%
# حفظ الموديل بصيغة h5
model.save('chest_xray_model.h5')

# حفظ التوكنايزر عشان نقدر نحول الكلمات لأرقام والعكس
import pickle
with open('vectorizer.pkl', 'wb') as f:
    pickle.dump(vectorizer, f)

# %%
import pickle
# استخراج الكلمات من الـ Vectorizer
vocab = vectorizer.get_vocabulary()
# حفظها في ملف
with open('tokenizer.pkl', 'wb') as f:
    pickle.dump(vocab, f)
print("✅ تم حفظ القاموس بنجاح، تأكد من وجود ملف tokenizer.pkl على الشمال")

# %%
import tensorflow as tf
import numpy as np
import pickle
import gradio as gr
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
from PIL import Image
import os

# --- 1. تعريف الطبقات (نفس اللي في الـ Notebook بتاعك) ---
@tf.keras.utils.register_keras_serializable()
class CNN_Encoder(tf.keras.Model):
    def __init__(self, embed_dim=256, **kwargs):
        super().__init__(**kwargs)
        self.conv1 = tf.keras.layers.Conv2D(32, 3, strides=2, activation='relu', padding='same')
        self.bn1 = tf.keras.layers.BatchNormalization()
        self.conv2 = tf.keras.layers.Conv2D(64, 3, strides=2, activation='relu', padding='same')
        self.global_pool = tf.keras.layers.GlobalAveragePooling2D()
        self.fc = tf.keras.layers.Dense(embed_dim, activation='relu')

    def call(self, x):
        x = self.bn1(self.conv1(x))
        x = self.global_pool(self.conv2(x))
        return self.fc(x)

@tf.keras.utils.register_keras_serializable()
class SimpleDecoder(tf.keras.layers.Layer):
    def __init__(self, vocab_size=5000, embed_dim=256, num_heads=2, **kwargs):
        super().__init__(**kwargs)
        self.vocab_size = vocab_size
        self.embedding = tf.keras.layers.Embedding(vocab_size, embed_dim, mask_zero=True)
        self.attention = tf.keras.layers.MultiHeadAttention(num_heads=num_heads, key_dim=embed_dim)
        self.layernorm = tf.keras.layers.LayerNormalization()
        self.out = tf.keras.layers.Dense(vocab_size)

    def call(self, x, enc_output):
        x = self.embedding(x)
        enc_output = tf.expand_dims(enc_output, 1)
        attn_out = self.attention(query=x, value=enc_output, key=enc_output)
        x = self.layernorm(x + attn_out)
        return self.out(x)

# --- 2. تحميل الموديل والقاموس ---
model = None
index_to_word = {}
word_to_index = {}

try:
    custom_objects = {'CNN_Encoder': CNN_Encoder, 'SimpleDecoder': SimpleDecoder}
    model = load_model('chest_xray_model.h5', custom_objects=custom_objects)

    with open('tokenizer.pkl', 'rb') as f:
        vocab = pickle.load(f)

    index_to_word = {i: word for i, word in enumerate(vocab)}
    word_to_index = {word: i for i, word in enumerate(vocab)}
    print("✅ Success: Model and Vocab Loaded!")
except Exception as e:
    print(f"❌ Error: {e}")

# --- 3. دالة توليد الوصف مع ضبط المقاس تلقائياً ---
def generate_caption(img_path):
    # ضبط المقاس تلقائياً لـ 224x224 مهما كان مقاس الصورة الأصلي
    img = Image.open(img_path).convert('RGB').resize((224, 224))
    img = np.array(img) / 255.0
    img = np.expand_dims(img, axis=0)

    in_text = 'startseq'
    max_len = 40

    for i in range(max_len):
        sequence = [word_to_index.get(w, 0) for w in in_text.split()]
        sequence = pad_sequences([sequence], maxlen=max_len, padding='post')

        yhat = model.predict([img, sequence], verbose=0)
        # استخراج الكلمة التالية بناءً على مخرجات الموديل
        yhat_idx = np.argmax(yhat[0, i if i < yhat.shape[1] else -1, :])

        word = index_to_word.get(yhat_idx, None)
        if word is None or word == 'endseq' or word == '':
            break
        in_text += ' ' + word

    return in_text.replace('startseq', '').strip()

# --- 4. واجهة Gradio ---
def predict_ui(img):
    temp_file = "input_resized.jpg"
    img.save(temp_file)
    result = generate_caption(temp_file)
    return result

demo = gr.Interface(
    fn=predict_ui,
    inputs=gr.Image(type="pil", label="ارفع أي صورة أشعة (بأي مقاس)"),
    outputs=gr.Textbox(label="الوصف التلقائي"),
    title="نظام وصف الأشعة الصدرية",
    description="الكود سيقوم بتغيير مقاس الصورة تلقائياً ليتناسب مع الموديل (224x224)."
)

demo.launch(share=True)


