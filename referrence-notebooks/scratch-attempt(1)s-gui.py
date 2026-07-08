# %%
!pip install --upgrade gradio

# %%
import tensorflow as tf
import numpy as np
import pickle
import os
import gradio as gr
from google.colab import drive

# Mount Google Drive
drive.mount('/content/drive')

# Path to your saved model folder
MODEL_PATH = '/content/drive/MyDrive/ChestXray_Model'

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

class CNN_Encoder(tf.keras.Model):
    def __init__(self, embedding_dim):
        super(CNN_Encoder, self).__init__()
        self.resnet = tf.keras.applications.ResNet101V2(include_top=False, weights='imagenet')
        self.resnet.trainable = False
        self.fc = tf.keras.layers.Dense(embedding_dim)

    def call(self, x):
        x = self.resnet(x)
        x = tf.reshape(x, (x.shape[0], -1, x.shape[3]))
        x = self.fc(x)
        return x

class RNN_Decoder(tf.keras.Model):
    def __init__(self, embedding_dim, units, vocab_size):
        super(RNN_Decoder, self).__init__()
        self.units = units
        self.embedding = tf.keras.layers.Embedding(vocab_size, embedding_dim)
        self.lstm = tf.keras.layers.LSTM(self.units, return_sequences=True, return_state=True)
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
with open(os.path.join(MODEL_PATH, 'tokenizer.pickle'), 'rb') as handle:
    tokenizer = pickle.load(handle)

EMBEDDING_DIM = 256
UNITS = 512
VOCAB_SIZE = len(tokenizer.word_index) + 1

# %%
encoder = CNN_Encoder(EMBEDDING_DIM)
decoder = RNN_Decoder(EMBEDDING_DIM, UNITS, VOCAB_SIZE)

# Run dummy data to build model layers before loading weights
dummy_img = tf.zeros((1, 299, 299, 3))
dummy_features = encoder(dummy_img)
dummy_hidden = decoder.reset_state(batch_size=1)
decoder(tf.expand_dims([tokenizer.word_index['<start>']], 0), dummy_features, dummy_hidden[0], dummy_hidden[1])

# Load weights
encoder.load_weights(os.path.join(MODEL_PATH, 'encoder_weights.weights.h5'))
decoder.load_weights(os.path.join(MODEL_PATH, 'decoder_weights.weights.h5'))
print("Model loaded successfully.")

# %%
def generate_caption(image):
    if image is None: return "No image provided"

    # Preprocess image
    img = tf.convert_to_tensor(image, dtype=tf.float32)
    img = tf.image.resize(img, (299, 299))
    img = tf.keras.applications.resnet_v2.preprocess_input(img)
    img = tf.expand_dims(img, 0)

    # Encode
    features = encoder(img)

    # Decode
    hidden = decoder.reset_state(batch_size=1)[0]
    cell_state = decoder.reset_state(batch_size=1)[1]
    dec_input = tf.expand_dims([tokenizer.word_index['<start>']], 0)

    result = []
    for i in range(60):
        predictions, hidden, cell_state, _ = decoder(dec_input, features, hidden, cell_state)
        predicted_id = tf.argmax(predictions[0]).numpy()

        if predicted_id in tokenizer.index_word:
            word = tokenizer.index_word[predicted_id]
        else:
            word = '<unk>'

        if word == '<end>':
            return " ".join(result)

        result.append(word)
        dec_input = tf.expand_dims([predicted_id], 0)

    return " ".join(result)

# %%
interface = gr.Interface(
    fn=generate_caption,
    inputs=gr.Image(type="numpy", label="Upload X-Ray"),
    outputs=gr.Textbox(label="Report"),
    title="Chest X-Ray Captioning",
)

interface.launch(share=True)


