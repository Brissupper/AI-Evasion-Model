# Paste all code: imports, data loading, preprocessing, IsolationForest, GAN build/train, evaluation
# Example structure:
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder, IsolationForest
from sklearn.metrics import classification_report
import tensorflow as tf
from tensorflow.keras import layers
import matplotlib.pyplot as plt

# Data loading and preprocessing
df = pd.read_csv('kddcup.data_10_percent.csv', header=None)
columns = [list of columns]  # From earlier
df.columns = columns
normal_df = df[df['label'] == 'normal.'].drop('label', axis=1)
le = LabelEncoder()
for col in ['protocol_type', 'service', 'flag']:
    normal_df[col] = le.fit_transform(normal_df[col].astype(str))
scaler = StandardScaler()
scaled_data = scaler.fit_transform(normal_df)

# Anomaly model
model = IsolationForest(contamination=0.1, random_state=42, n_estimators=100)
model.fit(scaled_data)
predictions = model.predict(scaled_data)
anomaly_scores = model.decision_function(scaled_data)

# GAN (simplified for script)
latent_dim = 20
def build_generator(latent_dim):
    model = tf.keras.Sequential([
        layers.Dense(256, activation='relu', input_dim=latent_dim),
        layers.BatchNormalization(),
        layers.Dense(128, activation='relu'),
        layers.Dense(64, activation='relu'),
        layers.Dense(scaled_data.shape[1], activation='tanh')
    ])
    return model

def build_discriminator():
    model = tf.keras.Sequential([
        layers.Dense(64, activation='relu', input_dim=scaled_data.shape[1]),
        layers.Dropout(0.3),
        layers.Dense(32, activation='relu'),
        layers.Dense(1, activation='sigmoid')
    ])
    return model

generator = build_generator(latent_dim)
discriminator = build_discriminator()
discriminator.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
discriminator.trainable = False
gan = tf.keras.Sequential([generator, discriminator])
gan.compile(optimizer='adam', loss='binary_crossentropy')

# Train GAN (short for demo)
def train_gan(epochs=500, batch_size=32):
    for epoch in range(epochs):
        real_indices = np.random.randint(0, scaled_data.shape[0], batch_size)
        real_data = scaled_data[real_indices]
        noise = np.random.normal(0, 1, (batch_size, latent_dim))
        fake_data = generator.predict(noise, verbose=0)
        real_labels = np.ones((batch_size, 1))
        fake_labels = np.zeros((batch_size, 1))
        d_loss_real = discriminator.train_on_batch(real_data, real_labels)
        d_loss_fake = discriminator.train_on_batch(fake_data, fake_labels)
        d_loss = 0.5 * np.add(d_loss_real, d_loss_fake)
        noise = np.random.normal(0, 1, (batch_size, latent_dim))
        g_loss = gan.train_on_batch(noise, real_labels)
        if epoch % 100 == 0:
            print(f"Epoch {epoch}: D Loss={d_loss[0]:.4f}, G Loss={g_loss:.4f}")

train_gan(epochs=500, batch_size=32)

# Generate and evaluate
num_samples = 100
noise = np.random.normal(0, 1, (num_samples, latent_dim))
evasive_samples = generator.predict(noise, verbose=0)
evasive_scores = model.decision_function(evasive_samples)
evasive_predictions = model.predict(evasive_samples)
print(f"Evasive Normal Rate: {(evasive_predictions == 1).sum() / num_samples * 100:.2f}%")

# Evaluation
real_preds = model.predict(scaled_data[:1000])
print(classification_report(np.ones(1000), (real_preds + 1) // 2))

# Plots (comment out for script)
plt.hist(anomaly_scores[:num_samples])
plt.title('Anomaly Scores')
plt.show()
