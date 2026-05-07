"""
	Utilizing the Fast Fourier Transform
	to convert an audio file's sound data
	from the time domain to the frequency domain

	This script performs the audio cleaning
	but also visualizes it.
"""

import numpy as np
import librosa
import matplotlib.pyplot as plt
import soundfile as sf
import scipy.fftpack as fft
#	median filter to make a smooth filter mask 
from scipy.signal import medfilt

#	Load Audio
#	y - audio_td_data - the audio time domain amplitude/sample data 
#	sr - sample rate
#	sr=None means get the samplerate from the file
audio_td_data, sample_rate = librosa.load("./_test_audios/noisy_audio.wav", sr=None)

#	s_full == data in frequency domain
s_full, phase = librosa.magphase(librosa.stft(audio_td_data))

"""
	The logic assumes that the first few milliseconds contains
	no speech data, just noise.

	It takes this noise data and uses it to remove the noise
	from the rest of the recording
"""
#	this takes the first 0.1 seconds of data
noise_power = np.mean(s_full[:, :int(sample_rate*0.1)], axis=1)

#	remove the noise

#	first make the mask
#	it creates an array of bool 0s and 1s
#	that specify if the value at each index position
#	has a value greater than noise_power

#	The mask will be used to multiply `s_full` later
#	to get those values with values above the noise value
mask = s_full > noise_power[:, None]


#	make smoother with medfilt
#	requires that the types be float
mask = mask.astype(float)
mask = medfilt(mask, kernel_size=(1, 5))

#	Get clean audio in frequency domain
s_clean = s_full * mask


##	Turn back to audio with inverse stft

audio_td_clean = librosa.istft(s_clean * phase)
sf.write("./_output_audios/clean_audio.wav", audio_td_clean, sample_rate)


"""Visualizing the Difference between both Audios"""
n = len(audio_td_data)
yf = fft.fft(audio_td_data)
yf_clean = fft.fft(audio_td_clean)
xf = np.linspace(0.0, sample_rate/2.0, n//2)


difference = np.abs(yf[ : n//2]) - np.abs(yf_clean[:n//2])

plt.figure(figsize=(16, 9))

plt.subplot(3, 1, 1)
plt.plot(xf, 2.0 / n * np.abs(yf[ : n//2]))
plt.title("FFT of Original Audio")
plt.xlabel("Frequency (Hz)")
plt.ylabel("Amplitude")
plt.grid()

plt.subplot(3, 1, 2)
plt.plot(xf, 2.0 / n * np.abs(yf_clean[:n //2]))
plt.title("FFT of Cleaned Audio")
plt.xlabel("Frequency (Hz)")
plt.ylabel("Amplitude")
plt.grid()

plt.subplot(3, 1, 3)
plt.plot(xf, 2.0 / n * difference, color="red")
plt.title("Difference Between Original and Cleaned Audio")
plt.xlabel("Frequency (Hz)")
plt.ylabel("Amplitude")
plt.grid()

plt.show()