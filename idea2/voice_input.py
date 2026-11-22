import sounddevice as sd
from voice_input import Recorder, transcribe

print("Nói câu bất kỳ trong 5 giây...")
rec = Recorder()
rec.start()
sd.sleep(5000)
audio = rec.stop()

print("TEXT:", transcribe(audio))