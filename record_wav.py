import sounddevice as sd
from scipy.io.wavfile import write

sample_rate = 22050
duration = 8

print("Recording started... Speak now!")

audio = sd.rec(
    int(duration * sample_rate),
    samplerate=sample_rate,
    channels=1,
    dtype="float32"
)

sd.wait()

write("audio/test.wav", sample_rate, audio)

print("Recording saved as audio/test.wav")