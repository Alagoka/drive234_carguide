import yt_dlp
import json
import os
import time
import static_ffmpeg

# ── ACTIVATE FFMPEG ──────────────────────────────────────────────────────
static_ffmpeg.add_paths()
print("ffmpeg activated via static_ffmpeg")

# ── CONFIG ───────────────────────────────────────────────────────────────
AUDIO_DIR     = os.path.join("data", "audio")
SELECTED_FILE = os.path.join("data", "raw", "selected_videos.json")

os.makedirs(AUDIO_DIR, exist_ok=True)

# Load selected videos
with open(SELECTED_FILE, "r", encoding="utf-8") as f:
    videos = json.load(f)

# ── HELPERS ──────────────────────────────────────────────────────────────
def already_downloaded(video_id, channel):
    path = os.path.join(AUDIO_DIR, channel, f"{video_id}.mp3")
    return os.path.exists(path)

def download_audio(video_id, channel):
    url = f"https://www.youtube.com/watch?v={video_id}"
    channel_audio_dir = os.path.join(AUDIO_DIR, channel)
    os.makedirs(channel_audio_dir, exist_ok=True)

    ydl_opts = {
        'format': 'bestaudio/best',
        'postprocessors': [{
            'key': 'FFmpegExtractAudio',
            'preferredcodec': 'mp3',
            'preferredquality': '96',
        }],
        'outtmpl': os.path.join(channel_audio_dir, f"{video_id}.%(ext)s"),
        'quiet': True,
        'no_warnings': True,
        'retries': 5,                # Retry 5 times if connection drops
        'fragment_retries': 5,       # Retry fragments too
        'ignoreerrors': False,
    }

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        ydl.download([url])

    return os.path.join(channel_audio_dir, f"{video_id}.mp3")

# ── MAIN LOOP ────────────────────────────────────────────────────────────
total      = len(videos)
successful = 0
skipped    = 0
failed     = []

print(f"Starting download of {total} audio files...")
print(f"Estimated size: 400-600MB total")
print(f"Do not close this window.\n")
print("=" * 60)

for i, video in enumerate(videos, 1):
    video_id = video["id"]
    title    = video["title"][:55]
    channel  = video["channel"]

    print(f"\n[{i}/{total}] {channel} | {title}")

    # Resume — skip already downloaded
    if already_downloaded(video_id, channel):
        print(f"  ⏭ Already downloaded — skipping")
        skipped += 1
        continue

    try:
        print(f"  ⬇ Downloading...")
        start = time.time()
        download_audio(video_id, channel)
        elapsed = round(time.time() - start, 1)

        # Confirm file exists and get size
        path = os.path.join(AUDIO_DIR, channel, f"{video_id}.mp3")
        if os.path.exists(path):
            size_mb = round(os.path.getsize(path) / (1024 * 1024), 1)
            print(f"  ✅ Done in {elapsed}s | {size_mb}MB")
            successful += 1
        else:
            print(f"  ❌ File not found after download")
            failed.append({
                "id": video_id,
                "title": title,
                "channel": channel,
                "error": "File missing after download"
            })

    except KeyboardInterrupt:
        print("\n\nStopped by user. Run script again to resume.")
        break

    except Exception as e:
        print(f"  ❌ FAILED: {e}")
        failed.append({
            "id": video_id,
            "title": title,
            "channel": channel,
            "error": str(e)
        })
        # Wait 5 seconds before trying next video
        time.sleep(5)
        continue

# ── FINAL REPORT ─────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("DOWNLOAD SESSION COMPLETE")
print(f"  Successful : {successful}")
print(f"  Skipped    : {skipped} (already downloaded)")
print(f"  Failed     : {len(failed)}")

if failed:
    print("\nFailed videos:")
    for v in failed:
        print(f"  - [{v['channel']}] {v['title']}")
        print(f"    Error: {v['error']}")
    with open(os.path.join("data", "raw", "failed_downloads.json"), "w") as f:
        json.dump(failed, f, indent=2)
    print("\nFailed list saved to data/raw/failed_downloads.json")

print("\nAll audio saved to: data/audio/")
print("Next step: run python transcribe_offline.py")
print("Done!")