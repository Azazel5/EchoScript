import numpy as np
import sounddevice as sd
import whisper

SAMPLE_RATE = 16000
CHUNK_SECONDS = 4
CHUNK_SAMPLES = SAMPLE_RATE * CHUNK_SECONDS

model = whisper.load_model("base")
print("Whisper base model loaded. Listening...\n")

def transcribe_chunk(audio: np.ndarray):
    audio = audio.flatten().astype(np.float32)
    audio = whisper.pad_or_trim(audio)
    mel = whisper.log_mel_spectrogram(audio).to(model.device)
    _, probs = model.detect_language(mel)
    lang = max(probs, key=probs.get)
    options = whisper.DecodingOptions(fp16=False, language=lang)
    result = whisper.decode(model, mel, options)
    text = result.text.strip()
    if text:
        print(f"[{lang}] {text}")

with sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="float32") as stream:
    try:
        while True:
            audio, _ = stream.read(CHUNK_SAMPLES)
            transcribe_chunk(audio)
    except KeyboardInterrupt:
        print("\nStopped.")
