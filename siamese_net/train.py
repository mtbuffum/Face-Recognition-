import os
import cv2
import numpy as np
from sklearn.datasets import fetch_lfw_people
from collections import defaultdict
from tqdm import tqdm
import tensorflow as tf
from tensorflow.keras.layers import Layer

class L2Normalization(Layer):
    def call(self, x):
        return tf.math.l2_normalize(x, axis=1)

# Constants
IMG_SIZE = (100, 100)
USER_DATA_DIR = "data"

def load_lfw_data():
    # Load LFW dataset with RGB images
    lfw = fetch_lfw_people(color=True, resize=1.0, funneled=True, download_if_missing=True)
    
    # lfw.images is (n_samples, height, width, 3) in RGB
    data = defaultdict(list)
    for img, name in zip(lfw.images, lfw.target_names[lfw.target]):
        img_resized = cv2.resize(img, IMG_SIZE)
        img_norm = img_resized / 255.0
        data[name].append(img_norm.astype(np.float32))
    return data

def load_user_data(user_data_dir=USER_DATA_DIR):
    data = defaultdict(list)
    for person_name in os.listdir(user_data_dir):
        person_path = os.path.join(user_data_dir, person_name)
        if not os.path.isdir(person_path):
            continue

        for img_file in os.listdir(person_path):
            if not img_file.endswith(".jpg"):
                continue
            img_path = os.path.join(person_path, img_file)
            img = cv2.imread(img_path)
            if img is None:
                continue
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img_resized = cv2.resize(img_rgb, IMG_SIZE)
            img_norm = img_resized / 255.0
            data[person_name].append(img_norm.astype(np.float32))
    return data

def merge_datasets(lfw_data, user_data):
    merged = defaultdict(list)
    for name in lfw_data:
        merged[name].extend(lfw_data[name])
    for name in user_data:
        merged[name].extend(user_data[name])
    return merged


import random
import numpy as np

def generate_triplets(data_dict, num_triplets=1000):
    triplets = []
    all_people = list(data_dict.keys())

    for _ in range(num_triplets):
        # Pick a random person with at least 2 images
        person = random.choice(all_people)
        while len(data_dict[person]) < 2:
            person = random.choice(all_people)

        anchor_img, positive_img = random.sample(data_dict[person], 2)

        # Pick a different person as the negative
        negative_person = random.choice(all_people)
        while negative_person == person:
            negative_person = random.choice(all_people)

        negative_img = random.choice(data_dict[negative_person])

        triplets.append((anchor_img, positive_img, negative_img))

    return triplets



# 1. Shared CNN encoder
import tensorflow as tf
from tensorflow.keras import layers, Model

def build_encoder(input_shape=(100, 100, 3), embedding_dim=128):
    inputs = layers.Input(shape=input_shape)

    x = layers.Conv2D(32, (3, 3), activation='relu')(inputs)
    x = layers.MaxPooling2D()(x)

    x = layers.Conv2D(64, (3, 3), activation='relu')(x)
    x = layers.MaxPooling2D()(x)

    x = layers.Conv2D(128, (3, 3), activation='relu')(x)
    x = layers.GlobalAveragePooling2D()(x)

    x = layers.Dense(embedding_dim)(x)

    # ✅ No normalization or Lambda layer — output is raw embedding
    outputs = x

    return Model(inputs, outputs, name="Encoder")



# 2. Siamese Model
from tensorflow.keras import layers, Model

def build_siamese_model(encoder):
    input_anchor = layers.Input(name="anchor", shape=(100, 100, 3))
    input_positive = layers.Input(name="positive", shape=(100, 100, 3))
    input_negative = layers.Input(name="negative", shape=(100, 100, 3))

    emb_anchor = encoder(input_anchor)
    emb_positive = encoder(input_positive)
    emb_negative = encoder(input_negative)

    # ✅ Stack embeddings into a single tensor of shape (batch, 3, 128)
    outputs = layers.Lambda(lambda x: tf.stack(x, axis=1))(
        [emb_anchor, emb_positive, emb_negative]
    )

    return Model(
        inputs=[input_anchor, input_positive, input_negative],
        outputs=outputs,
        name="SiameseModel"
    )



# Instantiate
encoder = build_encoder()
siamese_model = build_siamese_model(encoder)

# Print summary
siamese_model.summary()

import tensorflow as tf

class TripletLoss(tf.keras.losses.Loss):
    def __init__(self, margin=0.5, **kwargs):
        super().__init__(**kwargs)
        self.margin = margin

    def call(self, y_true, y_pred):
        # y_pred is a list of 3 tensors: [anchor, positive, negative]
        anchor, positive, negative = tf.unstack(y_pred, num=3, axis=1)


        # Compute squared L2 distances
        pos_dist = tf.reduce_sum(tf.square(anchor - positive), axis=1)
        neg_dist = tf.reduce_sum(tf.square(anchor - negative), axis=1)

        # Triplet loss formula
        loss = tf.maximum(pos_dist - neg_dist + self.margin, 0.0)

        return tf.reduce_mean(loss)

def create_triplet_dataset(triplets, batch_size=32, shuffle=True):
    anchors = np.array([t[0] for t in triplets])
    positives = np.array([t[1] for t in triplets])
    negatives = np.array([t[2] for t in triplets])

    # 👇 Pack inputs into a dictionary for the model
    inputs = {
        "anchor": anchors,
        "positive": positives,
        "negative": negatives,
    }

    # y_dummy is unused — just needed for model.fit signature
    y_dummy = np.zeros(len(triplets))

    dataset = tf.data.Dataset.from_tensor_slices((inputs, y_dummy))

    if shuffle:
        dataset = dataset.shuffle(buffer_size=len(triplets))

    dataset = dataset.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    return dataset



if __name__ == "__main__":
    print("Loading and preprocessing LFW dataset...")
    lfw_data = load_lfw_data()

    print("Loading and preprocessing custom user images...")
    user_data = load_user_data()

    print("Merging datasets...")
    full_data = merge_datasets(lfw_data, user_data)

    print(f"Loaded {len(full_data)} people in total.")
    # 🧪 Generate triplets
    triplets = generate_triplets(full_data, num_triplets=5000)

    # 📦 Build dataset
    train_ds = create_triplet_dataset(triplets, batch_size=32)

    # ⚙️ Compile model with triplet loss
    loss_fn = TripletLoss(margin=0.5)
    siamese_model.compile(optimizer='adam', loss=loss_fn)

    # 🚀 Train
    siamese_model.fit(train_ds, epochs=10)
    # 💾 Save the encoder only (not the whole Siamese model)
    encoder.save("face_encoder.keras")
    print("✅ Encoder saved as 'face_encoder.keras'")
