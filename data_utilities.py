import pandas as pd
import re
import os
import tensorflow as tf
from sklearn.model_selection import train_test_split
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

def download_dataset_kagglehub(data_dir='/content/images'):

    import kagglehub
    import shutil
    
    if os.path.exists(data_dir):
        print(f"Dataset already exists at {data_dir}")
        return data_dir
    else:
        print("Downloading dataset from KaggleHub...")
        path = kagglehub.dataset_download("raddar/chest-xrays-indiana-university")
        print(f"Downloaded to cache: {path}")
        
        # Copy to target directory
        shutil.copytree(path, data_dir)
        print(f"Dataset copied to {data_dir}")
        
        # Verify dataset structure
        if os.path.exists(data_dir):
            print(f"\nDataset structure:")
            for item in os.listdir(data_dir):
                print(f"  - {item}")
        
        return data_dir


def clean_text(text):

    text = str(text).lower()
    text = re.sub(r'x-xxxx|xxxx', '', text)
    text = re.sub(r'[^a-z0-9\s]', '', text)
    text = re.sub(r'\s+', ' ', text)
    return text.strip()


def load_and_preprocess_data(data_dir='/content/images', test_size=0.2, random_state=42, max_len=60):

    # Load metadata
    projections_path = os.path.join(data_dir, "indiana_projections.csv")
    reports_path = os.path.join(data_dir, "indiana_reports.csv")
    
    if not os.path.exists(projections_path):
        raise FileNotFoundError(f"Projections file not found: {projections_path}")
    if not os.path.exists(reports_path):
        raise FileNotFoundError(f"Reports file not found: {reports_path}")
    
    projections = pd.read_csv(projections_path)
    reports = pd.read_csv(reports_path)
    master = pd.merge(projections, reports, on='uid')
    
    print(f"Loaded {len(master)} records from CSV files")
    
    # Process captions
    master['impression'] = master['impression'].fillna('').apply(clean_text)
    
    # Create image-caption pairs
    IMAGES_DIR = os.path.join(data_dir, 'images/images_normalized')
    pairs = []
    
    for _, row in master.iterrows():
        caption = row['impression']
        # Skip very short captions (less than 3 words)
        if len(caption.split()) < 3:
            continue
        
        img_path = os.path.join(IMAGES_DIR, row['filename'])
        if os.path.exists(img_path):
            pairs.append((img_path, f"<start> {caption} <end>"))
    
    print(f"Total valid image-caption pairs: {len(pairs)}")
    
    # Split train/val
    train_pairs, val_pairs = train_test_split(
        pairs, 
        test_size=test_size, 
        random_state=random_state
    )
    print(f"Train pairs: {len(train_pairs)}, Val pairs: {len(val_pairs)}")
    
    # Tokenization
    captions = [cap for _, cap in pairs]
    tokenizer = Tokenizer(oov_token='<unk>', filters='')
    tokenizer.fit_on_texts(captions)
    vocab_size = len(tokenizer.word_index) + 1
    print(f"Vocabulary size: {vocab_size}")
    
    # Convert to sequences
    train_seqs = tokenizer.texts_to_sequences([cap for _, cap in train_pairs])
    val_seqs = tokenizer.texts_to_sequences([cap for _, cap in val_pairs])
    
    # Pad sequences
    train_seqs = pad_sequences(train_seqs, padding='post', maxlen=max_len)
    val_seqs = pad_sequences(val_seqs, padding='post', maxlen=max_len)
    
    print(f"Train sequences shape: {train_seqs.shape}")
    print(f"Val sequences shape: {val_seqs.shape}")
    
    return train_pairs, val_pairs, tokenizer, train_seqs, val_seqs, vocab_size


def get_image_preprocessing_fn(img_size=299, model_type='scratch', augment=True):

    data_augmentation = tf.keras.Sequential([
        tf.keras.layers.RandomFlip("horizontal"),
        tf.keras.layers.RandomRotation(0.05), # Rotate slightly (+/- 5%)
        tf.keras.layers.RandomContrast(0.1),
    ])
    
    def load_image_scratch(image_path):
        """Load and preprocess image for scratch model (299x299, [-1,1] normalization)."""
        img = tf.io.read_file(image_path)
        # Decode image (decode_image handles both PNG and JPEG automatically)
        img = tf.image.decode_image(img, channels=3, expand_animations=False)
        img = tf.image.convert_image_dtype(img, tf.float32)
        img = tf.image.resize(img, (img_size, img_size))

        if augment:
            img = data_augmentation(img, training=True)

        # Normalize to [-1, 1] for scratch model
        img = (img * 2.0) - 1.0
        return img
    
    def load_image_pretrained(image_path):
        """Load and preprocess image for pretrained model (224x224, ImageNet preprocessing)."""
        img = tf.io.read_file(image_path)
        # Decode image (decode_image handles both PNG and JPEG automatically)
        img = tf.image.decode_image(img, channels=3, expand_animations=False)
        img = tf.image.convert_image_dtype(img, tf.float32)
        img = tf.image.resize(img, (img_size, img_size))

        if augment:
            img = data_augmentation(img, training=True)

        # Use ImageNet preprocessing for pretrained models
        img = tf.keras.applications.resnet_v2.preprocess_input(img * 255.0)
        return img
    
    if model_type == 'scratch':
        return load_image_scratch
    elif model_type == 'pretrained':
        return load_image_pretrained
    else:
        raise ValueError(f"Unknown model_type: {model_type}. Use 'scratch' or 'pretrained'")


# Example usage (for testing)
if __name__ == "__main__":
    print("Testing data utilities...")
    
    # Test dataset download (will skip if already exists)
    data_dir = download_dataset_kagglehub()
    
    # Test data loading
    train_pairs, val_pairs, tokenizer, train_seqs, val_seqs, vocab_size = load_and_preprocess_data(
        data_dir=data_dir
    )
    
    print(f"\n✅ Data utilities test completed!")
    print(f"   Train pairs: {len(train_pairs)}")
    print(f"   Val pairs: {len(val_pairs)}")
    print(f"   Vocab size: {vocab_size}")

