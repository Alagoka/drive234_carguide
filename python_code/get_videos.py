import yt_dlp
import json
import os

CHANNELS = [
    {
        "name": "234Drive",
        "url": "https://www.youtube.com/@234Drive/videos"
    },
    {
        "name": "WatiNigeria",
        "url": "https://www.youtube.com/@watinigeria/videos"
    }
]

def get_video_list(channel_name, channel_url):
    print(f"\nFetching videos from {channel_name}...")

    ydl_opts = {
        'extract_flat': 'in_playlist',
        'skip_download': True,
        'quiet': False,
        'ignoreerrors': True,
        'playlistend': 200,        # Cap at 200 videos max
        'extractor_args': {
            'youtube': {
                'skip': ['authcheck']
            }
        }
    }

    videos = []
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(channel_url, download=False)
        
        if not info:
            print(f"  ERROR: Could not fetch {channel_name}")
            return []

        entries = info.get('entries', [])
        
        for entry in entries:
            if not entry:
                continue
            video_id = entry.get('id') or entry.get('url', '').split('v=')[-1]
            title = entry.get('title', 'Unknown')
            
            # Skip non-video entries
            if not video_id or title == 'Unknown' or '[Private' in title:
                continue

            videos.append({
                "id": video_id,
                "title": title,
                "date": entry.get("upload_date", "unknown"),
                "duration_secs": entry.get("duration", 0),
                "channel": channel_name,
                "url": f"https://www.youtube.com/watch?v={video_id}"
            })

    print(f"  Found {len(videos)} videos from {channel_name}")
    return videos


# Run for both channels
all_videos = []

for channel in CHANNELS:
    videos = get_video_list(channel["name"], channel["url"])
    all_videos.extend(videos)

# Save full list
output_path = os.path.join("data", "raw", "video_list.json")
with open(output_path, "w", encoding="utf-8") as f:
    json.dump(all_videos, f, indent=2, ensure_ascii=False)

# Print summary
print(f"\n=== SUMMARY ===")
print(f"Total videos found: {len(all_videos)}")

by_channel = {}
for v in all_videos:
    ch = v["channel"]
    by_channel[ch] = by_channel.get(ch, 0) + 1

for channel, count in by_channel.items():
    print(f"  {channel}: {count} videos")

# Show first 5 titles per channel so we can confirm quality
print(f"\n=== SAMPLE TITLES ===")
for channel_name in by_channel.keys():
    print(f"\n{channel_name}:")
    channel_videos = [v for v in all_videos if v['channel'] == channel_name]
    for v in channel_videos[:5]:
        print(f"  - {v['title'][:70]}")

print(f"\nSaved to: {output_path}")
print("Done!")