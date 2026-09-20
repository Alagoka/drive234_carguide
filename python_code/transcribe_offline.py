import whisper, json, os, time, subprocess
import static_ffmpeg
import wave
import numpy as np

# Load static ffmpeg and get its exact exe path
static_ffmpeg.add_paths()

import static_ffmpeg.run as sf_run
FFMPEG_EXE = sf_run.get_or_fetch_platform_executables_else_raise()[0]
print(f"Static ffmpeg exe: {FFMPEG_EXE}")

BASE_DIR = r"C:\Users\user\drive234ai_project"
AUDIO_DIR = os.path.join(BASE_DIR, "data", "audio")
TRANSCRIPT_DIR = os.path.join(BASE_DIR, "data", "transcripts")
SELECTED_FILE = os.path.join(BASE_DIR, "data", "raw", "selected_videos.json")
TEMP_WAV = os.path.join(BASE_DIR, "temp_audio.wav")

os.makedirs(TRANSCRIPT_DIR, exist_ok=True)

with open(SELECTED_FILE, "r", encoding="utf-8") as f:
    videos = json.load(f)

print("Loading Whisper model...")
model = whisper.load_model("base")
print("Whisper ready.")

def already_transcribed(video_id):
    return os.path.exists(os.path.join(TRANSCRIPT_DIR, f"{video_id}.json"))

def find_audio_file(video_id, channel):
    for ext in ["mp3", "m4a", "webm", "opus", "ogg", "wav"]:
        path = os.path.abspath(os.path.join(AUDIO_DIR, channel, f"{video_id}.{ext}"))
        if os.path.exists(path):
            return path
    return None

def convert_to_wav(input_path):
    if os.path.exists(TEMP_WAV):
        os.remove(TEMP_WAV)
    cmd = [
        FFMPEG_EXE,
        "-i", input_path,
        "-ar", "16000",
        "-ac", "1",
        "-c:a", "pcm_s16le",  # Explicitly ensure 16-bit PCM for the wave module
        "-f", "wav",
        TEMP_WAV,
        "-y",
        "-loglevel", "error"
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"Conversion failed: {result.stderr}")
    if not os.path.exists(TEMP_WAV):
        raise RuntimeError("WAV file not created")
    return TEMP_WAV

def transcribe_wav(wav_path):
    # Bypass Whisper's internal FFmpeg by reading the WAV array natively
    with wave.open(wav_path, 'rb') as wf:
        frames = wf.readframes(wf.getnframes())
        # Convert bytes to a float32 array in the range [-1.0, 1.0] (Whisper's format)
        audio_np = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0

    # Pass the numpy array directly to the model
    result = model.transcribe(audio_np, language="en", fp16=False, verbose=False)
    return result["text"]

def save_transcript(video, text):
    output = {
        "id": video["id"],
        "title": video["title"],
        "channel": video["channel"],
        "url": video["url"],
        "date": video["date"],
        "transcript": text,
        "word_count": len(text.split())
    }
    with open(os.path.join(TRANSCRIPT_DIR, f"{video['id']}.json"), "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

def delete_audio(path):
    try:
        os.remove(path)
        print("  audio deleted")
    except:
        pass

print("Testing conversion on first audio file...")
test_path = None
for v in videos:
    test_path = find_audio_file(v["id"], v["channel"])
    if test_path:
        break

if not test_path:
    print("No audio files found. Run download_audio.py first.")
    exit()

try:
    print(f"  Input : {test_path}")
    wav = convert_to_wav(test_path)
    size = os.path.getsize(wav)
    print(f"  Output: {wav}")
    print(f"  Size  : {size} bytes")
    print("  Conversion PASSED - now testing Whisper on WAV...")
    text = transcribe_wav(wav)
    print(f"  Whisper PASSED - got {len(text.split())} words")
    print("  Full test PASSED - ready to transcribe all 60 videos")
except Exception as e:
    print(f"  FAILED: {e}")
    exit()

total = len(videos)
successful = skipped = 0
missing = []
failed = []

already_done = sum(1 for v in videos if already_transcribed(v["id"]))
print(f"\nTotal: {total} | Already done: {already_done} | Remaining: {total - already_done}")
print("Do not close this window. Takes 4-6 hours.")
print("=" * 60)

for i, video in enumerate(videos, 1):
    video_id = video["id"]
    title = video["title"][:55]
    channel = video["channel"]
    print(f"\n[{i}/{total}] {channel} | {title}")

    if already_transcribed(video_id):
        print("  skipped - already done")
        skipped += 1
        continue

    audio_path = find_audio_file(video_id, channel)
    if not audio_path:
        print("  no audio file - skipping")
        missing.append(video)
        continue

    print(f"  audio: {os.path.basename(audio_path)}")

    try:
        print("  converting to WAV...")
        wav_path = convert_to_wav(audio_path)
        print("  transcribing...")
        start = time.time()
        text = transcribe_wav(wav_path)
        elapsed = round(time.time() - start, 1)
        save_transcript(video, text)
        delete_audio(audio_path)
        print(f"  done in {elapsed}s | {len(text.split())} words")
        successful += 1
    except Exception as e:
        print(f"  FAILED: {e}")
        failed.append({"id": video_id, "title": title, "channel": channel, "error": str(e)})

if os.path.exists(TEMP_WAV):
    os.remove(TEMP_WAV)

print("\n" + "=" * 60)
print(f"COMPLETE - Success:{successful} Skipped:{skipped} Missing:{len(missing)} Failed:{len(failed)}")

if missing:
    with open(os.path.join(BASE_DIR, "data", "raw", "missing_audio.json"), "w") as f:
        json.dump(missing, f, indent=2)
    print("Run download_audio.py to get missing files.")

if failed:
    with open(os.path.join(BASE_DIR, "data", "raw", "failed_transcriptions.json"), "w") as f:
        json.dump(failed, f, indent=2)
    for v in failed:
        print(f"  FAILED: {v['title']} | {v['error']}")

if successful > 0:
    print(f"Transcripts saved to: {TRANSCRIPT_DIR}")
    print("Next step: python chunk_and_embed.py")