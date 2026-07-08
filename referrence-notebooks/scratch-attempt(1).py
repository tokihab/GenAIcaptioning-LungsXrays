# %%
import kagglehub
import shutil
import os

target_folder = '/content/images'

# CHECK IF DATA EXISTS
if os.path.exists(target_folder):
    print(f"Data found in {target_folder}. Skipping download.")

else:

    print("Data missing. Downloading with KaggleHub...")

    # Download to cache
    path = kagglehub.dataset_download("raddar/chest-xrays-indiana-university")
    print(f"Downloaded to cache: {path}")

    # Move to target folder
    print(f"Moving files to {target_folder}...")
    shutil.copytree(path, target_folder)
    print("Images are ready.")

if os.path.exists(target_folder):
    print(f"Folders found inside: {os.listdir(target_folder)}")

# %%
from glob import glob

images_folder = '/content/images/images/images_normalized'
images = glob(images_folder + "/*.png")
len(images)

# %%
import matplotlib.pyplot as plt
import cv2

for i in range(5):
    plt.figure()
    image = cv2.imread(images[i])
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    plt.imshow(image)

# %%
import pandas as pd

projections = pd.read_csv("/content/images/indiana_projections.csv")
reports = pd.read_csv("/content/images/indiana_reports.csv")

master = pd.merge(projections, reports, on='uid')
master.head()

# %%
import re

master['impression'] = master['impression'].fillna('')
master['filename'] = master['filename'].fillna('')

# Initialize dictionary
data = {}

for i in range(len(master)):
    filename = master.loc[i, 'filename']
    caption = master.loc[i, 'impression']

    if pd.isna(caption):
        caption = ""
    else:
        caption = str(caption)

    if filename not in data:
        data[filename] = []

    if re.match(r'^\d+\.', caption):
        # Only split if there is a second part after the dot
        parts = caption.split('. ')
        if len(parts) > 1:
            data[filename].append(parts[1])
        else:
            # If split fails, keep the whole thing
            data[filename].append(caption)
    else:
        # If no regex match, append or concatenate
        if data[filename]:
            # If entry exists, append to the last string
            data[filename][-1] += " " + caption
        else:
            data[filename].append(caption)

print(f"Parsed {len(data)} unique files.")

# %%
def clean_text_combined(text):
    text = str(text).lower()
    text = text.replace('x-xxxx', '')
    text = re.sub(r'\bxxxx\b', '', text)
    text = text.replace('comparison', '').replace('indication', '').replace('findings', '')
    text = re.sub(r'[^a-z0-9\s]', '', text)
    words = text.split()
    valid_words = [w for w in words if len(w) >= 2]
    return " ".join(valid_words)

def process_data_dictionary(data_dict):
    clean_dict = {}
    for key, value_list in data_dict.items():
        full_text = " ".join(value_list)
        cleaned_text = clean_text_combined(full_text)
        if len(cleaned_text) > 0:
            clean_dict[key] = [cleaned_text]
    return clean_dict

data0 = process_data_dictionary(data)
print(f"Cleaned data size: {len(data0)}")

# %%
def build_vocabulary(data_dict):
    all_vocab = set()
    for key in data_dict.keys():
        for caption in data_dict[key]:
            all_vocab.update(caption.split())
    return all_vocab

vocabulary_data = build_vocabulary(data0)
print(f"Vocabulary Size: {len(vocabulary_data)} unique words")

def save_dict_to_txt(data_dict, filename):
    lines = []
    for key, value_list in data_dict.items():
        for desc in value_list:
            lines.append(key + ' ' + desc)

    text_content = '\n'.join(lines)
    with open(filename, 'w') as f:
        f.write(text_content)
    print(f"Saved text file: {filename}")

save_dict_to_txt(data0, 'captions.txt')

# %%
import random

def visualize_column_view(data_dict, image_dir, n=5):
    samples = random.sample(list(data_dict.keys()), n)

    fig, axes = plt.subplots(nrows=n, ncols=2, figsize=(12, 3 * n))

    if n == 1:
        axes = [axes]

    for i, fname in enumerate(samples):
        img_path = os.path.join(images_folder, fname)

        if os.path.exists(img_path):
            image = cv2.imread(img_path)
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            axes[i][0].imshow(image)
        else:
            axes[i][0].text(0.5, 0.5, "Image not found", ha="center")

        axes[i][0].axis("off")
        axes[i][0].set_title(fname, fontsize=9)

        caption = data_dict[fname][0]
        axes[i][1].text(
            0.01, 0.5,
            caption,
            wrap=True,
            fontsize=11,
            verticalalignment="center"
        )
        axes[i][1].axis("off")

    plt.tight_layout()
    plt.show()

visualize_column_view(data0, images_folder, n=5)

# %%
from sklearn.model_selection import train_test_split

rows = []
for filename, captions in data0.items():

    # We add <start> and <end> tokens HERE for LSTM
    clean_cap = captions[0]
    rows.append({
        'filename': filename,
        'caption': f"<start> {clean_cap} <end>",
        'filepath': f"images_normalized/{filename}"
    })

master0 = pd.DataFrame(rows)

train_df, val_df = train_test_split(master0, test_size=0.2, random_state=42)
master0['split'] = 'train'
master0.loc[val_df.index, 'split'] = 'val'

master0.to_csv('master0.csv', index=False)
print(master0.head())

# %%
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

captions = master0['caption'].tolist()

default_filters = '!' + '"#$%&()*+,-./:;=?@[\]^_`{|}~\t\n'
tokenizer = Tokenizer(oov_token='<unk>', filters=default_filters)
tokenizer.fit_on_texts(captions)

vocab_size = len(tokenizer.word_index) + 1

# %%
# 1. Convert text to number sequences
train_seqs = tokenizer.texts_to_sequences(train_df['caption'])
val_seqs = tokenizer.texts_to_sequences(val_df['caption'])

# 2. Pad them so they are all the same length (Max 60 based on your filter)
cap_vector_train = pad_sequences(train_seqs, padding='post', maxlen=60)
cap_vector_val = pad_sequences(val_seqs, padding='post', maxlen=60)

print(f"Train vectors shape: {cap_vector_train.shape}")
print(f"Sample vector: {cap_vector_train[0]}")

# %%
import tensorflow as tf

BATCH_SIZE = 64
BUFFER_SIZE = 1000

IMG_WIDTH = 299
IMG_HEIGHT = 299

def load_image(image_path):
    filename = tf.strings.split(image_path, sep='/')[-1]
    full_path = tf.strings.join([images_folder, filename], separator='/')

    img = tf.io.read_file(full_path)
    img = tf.image.decode_jpeg(img, channels=3)
    img = tf.image.convert_image_dtype(img, tf.float32)
    img = tf.image.resize(img, (IMG_WIDTH, IMG_HEIGHT))
    return img

num_steps = len(train_df) // BATCH_SIZE

dataset = tf.data.Dataset.from_tensor_slices((train_df['filepath'].values, cap_vector_train))

dataset = dataset.map(lambda item1, item2: (load_image(item1), item2),
                      num_parallel_calls=tf.data.AUTOTUNE)

dataset = dataset.shuffle(BUFFER_SIZE).batch(BATCH_SIZE)
dataset = dataset.cache()
dataset = dataset.prefetch(buffer_size=tf.data.AUTOTUNE)

print("Data Pipeline Created")

# %%
class CNN_Encoder(tf.keras.Model):
    def __init__(self, embedding_dim):
        super(CNN_Encoder, self).__init__()
        self.resnet = tf.keras.applications.ResNet101V2(
            include_top=False,
            weights='imagenet'
        )
        self.resnet.trainable = False
        self.fc = tf.keras.layers.Dense(embedding_dim)

    def call(self, x):
        x = self.resnet(x)
        x = tf.reshape(x, (x.shape[0], -1, x.shape[3]))
        x = self.fc(x)
        return x

# %%
class BahdanauAttention(tf.keras.Model):
    def __init__(self, units):
        super(BahdanauAttention, self).__init__()
        self.W1 = tf.keras.layers.Dense(units)
        self.W2 = tf.keras.layers.Dense(units)
        self.V = tf.keras.layers.Dense(1)

    def call(self, features, hidden):
        hidden_with_time_axis = tf.expand_dims(hidden, 1)
        score = tf.nn.tanh(self.W1(features) + self.W2(hidden_with_time_axis))

        attention_weights = tf.nn.softmax(self.V(score), axis=1)

        context_vector = attention_weights * features
        context_vector = tf.reduce_sum(context_vector, axis=1)

        return context_vector, attention_weights

# %%
class RNN_Decoder(tf.keras.Model):
    def __init__(self, embedding_dim, units, vocab_size):
        super(RNN_Decoder, self).__init__()
        self.units = units
        self.embedding = tf.keras.layers.Embedding(vocab_size, embedding_dim)

        self.lstm = tf.keras.layers.LSTM(self.units,
                                         return_sequences=True,
                                         return_state=True,
                                         recurrent_initializer='glorot_uniform')

        self.fc1 = tf.keras.layers.Dense(self.units)
        self.fc2 = tf.keras.layers.Dense(vocab_size)

        self.attention = BahdanauAttention(self.units)

    def call(self, x, features, hidden, carry):
        context_vector, attention_weights = self.attention(features, hidden)

        x = self.embedding(x)

        x = tf.concat([tf.expand_dims(context_vector, 1), x], axis=-1)

        output, state_h, state_c = self.lstm(x, initial_state=[hidden, carry])

        x = self.fc1(output)
        x = tf.reshape(x, (-1, x.shape[2]))
        x = self.fc2(x)

        return x, state_h, state_c, attention_weights

    def reset_state(self, batch_size):
        return [tf.zeros((batch_size, self.units)), tf.zeros((batch_size, self.units))]

# %%
EMBEDDING_DIM = 256
UNITS = 512
VOCAB_SIZE = len(tokenizer.word_index) + 1
EPOCHS = 15

encoder = CNN_Encoder(EMBEDDING_DIM)
decoder = RNN_Decoder(EMBEDDING_DIM, UNITS, VOCAB_SIZE)

optimizer = tf.keras.optimizers.Adam()
loss_object = tf.keras.losses.SparseCategoricalCrossentropy(
    from_logits=True, reduction='none')

# %%
def loss_function(real, pred):
    mask = tf.math.logical_not(tf.math.equal(real, 0))
    loss_ = loss_object(real, pred)

    mask = tf.cast(mask, dtype=loss_.dtype)
    loss_ *= mask

    return tf.reduce_mean(loss_)

# %%
checkpoint_path = "./checkpoints/train"
ckpt = tf.train.Checkpoint(encoder=encoder,
                           decoder=decoder,
                           optimizer=optimizer)
ckpt_manager = tf.train.CheckpointManager(ckpt, checkpoint_path, max_to_keep=5)

# %%
@tf.function
def train_step(img_tensor, target):
    loss = 0

    hidden = decoder.reset_state(batch_size=target.shape[0])[0]
    cell_state = decoder.reset_state(batch_size=target.shape[0])[1]

    start_index = tokenizer.word_index['<start>']
    dec_input = tf.expand_dims([start_index] * target.shape[0], 1)

    with tf.GradientTape() as tape:

        features = encoder(img_tensor)

        for i in range(1, target.shape[1]):
            predictions, hidden, cell_state, _ = decoder(dec_input, features, hidden, cell_state)

            loss += loss_function(target[:, i], predictions)

            dec_input = tf.expand_dims(target[:, i], 1)

    total_loss = (loss / int(target.shape[1]))

    trainable_variables = encoder.trainable_variables + decoder.trainable_variables
    gradients = tape.gradient(loss, trainable_variables)
    optimizer.apply_gradients(zip(gradients, trainable_variables))

    return total_loss

# %%
import time

loss_plot = []

for epoch in range(EPOCHS):
    start = time.time()
    total_loss = 0

    for (batch, (img_tensor, target)) in enumerate(dataset):
        batch_loss = train_step(img_tensor, target)
        total_loss += batch_loss

        if batch % 100 == 0:
            print(f'Epoch {epoch+1} Batch {batch} Loss {batch_loss.numpy():.4f}')

    loss_plot.append(total_loss / num_steps)

    print(f'Epoch {epoch+1} Loss {total_loss/num_steps:.4f}')
    print(f'Time taken for 1 epoch: {time.time() - start:.2f} sec\n')

    ckpt_manager.save()

print("Training Finished")

# %%
def load_image(image_path):
    filename = tf.strings.split(image_path, sep='/')[-1]
    full_path = tf.strings.join([images_folder, filename], separator='/')

    img = tf.io.read_file(full_path)
    img = tf.image.decode_jpeg(img, channels=3)
    img = tf.image.convert_image_dtype(img, tf.float32)
    img = tf.image.resize(img, (IMG_WIDTH, IMG_HEIGHT))
    return img

# %%
import numpy as np
from PIL import Image

def evaluate(image_path):
    attention_plot = np.zeros((60, 100))

    img = load_image(image_path)
    img = tf.expand_dims(img, 0)
    features = encoder(img)

    hidden = decoder.reset_state(batch_size=1)[0]
    cell_state = decoder.reset_state(batch_size=1)[1]
    dec_input = tf.expand_dims([tokenizer.word_index['<start>']], 0)

    result = []

    for i in range(60):
        predictions, hidden, cell_state, attention_weights = decoder(dec_input, features, hidden, cell_state)

        attention_plot[i] = tf.reshape(attention_weights, (-1, )).numpy()

        predicted_id = tf.argmax(predictions[0]).numpy()

        if predicted_id in tokenizer.index_word:
            predicted_word = tokenizer.index_word[predicted_id]
        else:
            predicted_word = '<unk>'

        if predicted_word == '<end>':
            return result, attention_plot

        result.append(predicted_word)

        dec_input = tf.expand_dims([predicted_id], 0)

    return result, attention_plot

# %%
from nltk.translate.bleu_score import corpus_bleu
from tqdm import tqdm

actual, predicted = [], []
test_set = val_df.sample(100)

for index, row in tqdm(test_set.iterrows(), total=test_set.shape[0]):
    # 1. Generate Prediction
    image_path = row['filepath']
    pred_seq, _ = evaluate(image_path)

    # 2. Process Prediction (Remove <end>)
    pred_caption = [w for w in pred_seq if w != '<end>']

    # 3. Process Real Caption (Remove <start>, <end>, and split to list)
    real_caption = row['caption'].split()
    real_caption = [w for w in real_caption if w not in ['<start>', '<end>']]

    actual.append([real_caption])
    predicted.append(pred_caption)

print(f"BLEU-1: {corpus_bleu(actual, predicted, weights=(1.0, 0, 0, 0)):.4f} (Unigram matches)")
print(f"BLEU-2: {corpus_bleu(actual, predicted, weights=(0.5, 0.5, 0, 0)):.4f} (Bigram matches)")
print(f"BLEU-3: {corpus_bleu(actual, predicted, weights=(0.33, 0.33, 0.33, 0)):.4f}")
print(f"BLEU-4: {corpus_bleu(actual, predicted, weights=(0.25, 0.25, 0.25, 0.25)):.4f} (Perfect sentence structure)")

# %%
import matplotlib.pyplot as plt
from difflib import SequenceMatcher

def similar(a, b):
    return SequenceMatcher(None, a, b).ratio()

num_images = 9
rows = 3
cols = 3
fig, axes = plt.subplots(rows, cols, figsize=(20, 20))
axes = axes.flatten()

samples = val_df.sample(num_images)

for i, (index, row) in enumerate(samples.iterrows()):
    pred_seq, _ = evaluate(row['filepath'])
    pred_caption = ' '.join(pred_seq).replace('<end>', '')
    real_caption = row['caption'].replace('<start>', '').replace('<end>', '')
    img = load_image(row['filepath'])
    img = (img + 1) / 2.0
    axes[i].imshow(img)
    axes[i].axis('off')
    similarity_score = similar(real_caption, pred_caption)

    if similarity_score > 0.4:
        title_color = 'green'
    elif similarity_score > 0.2:
        title_color = 'blue'
    else:
        title_color = 'red'

    axes[i].set_title(f"REAL: {real_caption[:40]}...\nPRED: {pred_caption[:40]}...\n(Match: {similarity_score:.2f})",
                      color=title_color, fontsize=12, loc='left')

plt.tight_layout()
plt.show()


