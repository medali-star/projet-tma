import numpy as np
import librosa
import librosa.display
import soundfile as sf
import matplotlib.pyplot as plt
import os

audio_path = librosa.ex('trumpet')
signal, sr = librosa.load(audio_path, sr=None)

sf.write("original.wav", signal, sr)

n_fft = 2048
hop_length = 512

stft = librosa.stft(signal, n_fft=n_fft, hop_length=hop_length)
magnitude = np.abs(stft)
phase = np.angle(stft)

def frequency_masking(mag, masking_factor=0.25):
    masked_mag = mag.copy()
    for t in range(mag.shape[1]):
        frame = mag[:, t]
        max_val = np.max(frame)
        threshold = masking_factor * max_val
        for f in range(len(frame)):
            if frame[f] < threshold:
                masked_mag[f, t] = 0
    return masked_mag

masked_magnitude = frequency_masking(magnitude)

def quantize(mag, levels=32):
    max_val = np.max(mag)
    if max_val == 0:
        return mag
    mag_norm = mag / max_val
    mag_quant = np.round(mag_norm * levels) / levels
    return mag_quant * max_val

quantized_magnitude = quantize(masked_magnitude)

compressed_stft = quantized_magnitude * np.exp(1j * phase)
reconstructed_signal = librosa.istft(compressed_stft, hop_length=hop_length)

sf.write("compressed.wav", reconstructed_signal, sr)

original_size = os.path.getsize("original.wav")
compressed_size = os.path.getsize("compressed.wav")

print("Taille originale :", original_size, "bytes")
print("Taille compressée :", compressed_size, "bytes")
print("Ratio :", original_size / compressed_size)

plt.figure(figsize=(10,4))
librosa.display.specshow(
    librosa.amplitude_to_db(magnitude, ref=np.max),
    sr=sr, hop_length=hop_length,
    y_axis='log', x_axis='time'
)
plt.title("Spectrogramme Original")
plt.colorbar()
plt.show()

plt.figure(figsize=(10,4))
librosa.display.specshow(
    librosa.amplitude_to_db(quantized_magnitude, ref=np.max),
    sr=sr, hop_length=hop_length,
    y_axis='log', x_axis='time'
)
plt.title("Spectrogramme Compressé")
plt.colorbar()
plt.show()