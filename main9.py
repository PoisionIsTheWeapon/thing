import threading
import sys
import time
import pyaudio
import numpy as np
import matplotlib.pyplot as plt
import wave
import speech_recognition as sr
from speech_recognition import AudioData
import requests

from config import HF_API_KEY

stop_event = threading.Event()
MODEL = "facebook/bart-large-cnn"

def wait_for_enter():
    input("\n🎤 Press Enter to stop recording...\n")
    stop_event.set()

def spinner():
    chars = '|/-\\'
    i = 0
    while not stop_event.is_set():
        sys.stdout.write(f'\r🔴 Recording... {chars[i % 4]}')
        sys.stdout.flush()
        i += 1
        time.sleep(0.1)
    print("\r✅ Recording complete!          ")

def record_audio():
    p = pyaudio.PyAudio()
    stream = p.open(format=pyaudio.paInt16, channels=1, rate=16000,
                    input=True, frames_per_buffer=1024)
    frames = []

    threading.Thread(target=wait_for_enter, daemon=True).start()
    threading.Thread(target=spinner, daemon=True).start()

    while not stop_event.is_set():
        frames.append(stream.read(1024))

    stream.stop_stream()
    stream.close()
    width = p.get_sample_size(pyaudio.paInt16)
    p.terminate()
    return b''.join(frames), 16000, width

def save_audio(data, rate, width, filename="recording.wav"):
    with wave.open(filename, 'wb') as wf:
        wf.setnchannels(1)
        wf.setsampwidth(width)
        wf.setframerate(rate)
        wf.writeframes(data)

def transcribe(data, rate, width):
    recognizer = sr.Recognizer()
    audio = AudioData(data, rate, width)
    try:
        text = recognizer.recognize_google(audio)
        print(f"\n📝 Transcription:\n{text}")
        return text
    except:
        print("❌ Transcription failed")
        return None

def query(payload):
    headers = {"Authorization": f"Bearer {HF_API_KEY}"}
    url = f"https://api-inference.huggingface.co/models/{MODEL}"

    for _ in range(3):
        res = requests.post(url, headers=headers, json=payload).json()
        if isinstance(res, dict) and "error" in res:
            if "loading" in res["error"].lower():
                time.sleep(3)
                continue
        return res
    return None

def summarize(text):
    payload = {
        "inputs": text,
        "parameters": {"min_length": 50, "max_length": 150}
    }
    result = query(payload)

    if isinstance(result, list) and "summary_text" in result[0]:
        summary = result[0]["summary_text"]
        print(f"\n✨ Summary:\n{summary}")
    else:
        print("❌ Summarization failed")

def plot_waveform(data, rate):
    samples = np.frombuffer(data, dtype=np.int16)
    time_axis = np.linspace(0, len(samples) / rate, len(samples))
    plt.figure()
    plt.plot(time_axis, samples)
    plt.title("Waveform")
    plt.xlabel("Time")
    plt.ylabel("Amplitude")
    plt.show()

def main():
    print("\n🎙️ My Voice, My Words\n")
    audio_data, rate, width = record_audio()
    save_audio(audio_data, rate, width)

    text = transcribe(audio_data, rate, width)
    if text:
        summarize(text)

    plot_waveform(audio_data, rate)

if __name__ == "__main__":
    main()