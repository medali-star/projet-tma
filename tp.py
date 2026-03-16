import numpy as np
import matplotlib.pyplot as plt
#Q1 TP1
f0 = 10          # fréquence (Hz)
A = 1            # amplitude
phi = 0          # phase
fs = 100         # fréquence d'échantillonnage (Hz)
T = 1            # durée (seconde)

# Vecteur temps
t = np.arange(0, T, 1/fs)

# Signal
x = A * np.sin(2 * np.pi * f0 * t + phi)

# Tracé
plt.figure()
plt.plot(t, x)
plt.title("Signal sinusoïdal")
plt.xlabel("Temps (s)")
plt.ylabel("Amplitude")
plt.grid()
plt.show()
#1.2
bruit = np.random.normal(0, 0.3, len(t))  # moyenne 0, écart-type 0.3

# Signal bruité
y = x + bruit

# Tracé
plt.figure()
plt.plot(t, x, label="Signal pur")
plt.plot(t, y, label="Signal bruité", alpha=0.7)
plt.legend()
plt.title("Signal pur vs Signal bruité")
plt.xlabel("Temps (s)")
plt.ylabel("Amplitude")
plt.grid()
plt.show()
# 1.3
N = 100
rect = np.zeros(N)
rect[20:41] = 1   # entre n=20 et n=40 inclus

plt.figure()
plt.stem(rect)
plt.title("Signal Porte (Rect)")
plt.show()
conv_result = np.convolve(rect, rect)

plt.figure()
plt.plot(conv_result)
plt.title("Convolution Rect * Rect")
plt.grid()
plt.show()
#2 TP2
#2.1.1
fs = 44100
T = 1
t = np.arange(0, T, 1/fs)

f1 = 440   # La3
f2 = 880   # La4

signal = np.sin(2*np.pi*f1*t) + np.sin(2*np.pi*f2*t)
#2.1.2
fft_signal = np.fft.fft(signal)
freq = np.fft.fftfreq(len(signal), 1/fs)

# Module FFT
plt.figure()
plt.plot(freq[:len(freq)//2], np.abs(fft_signal[:len(freq)//2]))
plt.title("Spectre du signal")
plt.xlabel("Fréquence (Hz)")
plt.ylabel("Amplitude")
plt.grid()
plt.show()
#2.2
#2.2.1
f_bruit = 5000
bruit_hf = 0.3 * np.sin(2*np.pi*f_bruit*t)

signal_bruite = signal + bruit_hf
#2.2.2
fft_bruite = np.fft.fft(signal_bruite)

plt.figure()
plt.plot(freq[:len(freq)//2], np.abs(fft_bruite[:len(freq)//2]))
plt.title("Spectre avec bruit 5000 Hz")
plt.xlabel("Fréquence (Hz)")
plt.ylabel("Amplitude")
plt.grid()
plt.show()
#2.2.3
fft_filtre = fft_bruite.copy()

# Suppression des fréquences > 2000 Hz
fft_filtre[np.abs(freq) > 2000] = 0

# Signal reconstruit
signal_filtre = np.fft.ifft(fft_filtre)
#2.2.5
plt.figure()
plt.plot(t[:1000], signal_bruite[:1000], label="Signal bruité")
plt.plot(t[:1000], signal_filtre[:1000].real, label="Signal filtré")
plt.legend()
plt.title("Comparaison après filtrage")
plt.show()