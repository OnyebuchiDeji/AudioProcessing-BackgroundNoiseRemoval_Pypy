"""
	Utilizing the Fast Fourier Transform
	to convert an audio file's sound data
	from the time domain to the frequency domain

	This allows one to analyze what periodic functions
	make up the signal and allows one to filter
	out certain frequencies appropriately.

	This reduces the background noise but retains
	the speech.

	It doesn't just simply use Fourier Transform to remove certain
	frequencies; it uses an advanced approach to
	prevent removing the actual speech

	Note, Librosa is going to be used to perfrom the
	STFT (Short-time Fourier Transform)

	The inverse STFT will turn the filtered frequency domain
	information back to time domain form to get back
	the filtered audio file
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