import json
import os

# Load the full video list
with open("data/raw/video_list.json", "r", encoding="utf-8") as f:
    all_videos = json.load(f)

# Keywords that indicate highly relevant content for Nigerian car buyers
HIGH_VALUE_KEYWORDS = [
    # Buying advice
    "buy", "buying", "best car", "cars to buy", "recommend", "which car",
    "under", "million", "budget", "affordable", "cheap", "value",
    "tokunbo", "foreign used", "nigerian used", "naira",

    # Maintenance and repair
    "maintain", "maintenance", "repair", "fix", "service", "oil",
    "problem", "fault", "issue", "fail", "avoid", "warning",

    # Car types Nigerians commonly buy
    "toyota", "honda", "lexus", "mercedes", "hyundai", "kia",
    "corolla", "camry", "accord", "elantra", "rav4", "venza",
    "highlander", "prado", "patrol", "sienna",

    # Nigerian-specific content
    "nigeria", "nigerian", "lagos", "abuja", "road", "fuel",
    "cost", "price", "expensive", "alternative", "dealer",
    "owner", "ownership", "review", "test drive",

    # Practical content
    "efficient", "practical", "reliable", "durable", "strong",
    "problem", "hide", "truth", "honest", "real", "actual"
]

LOW_VALUE_KEYWORDS = [
    # Content not useful for our AI
    "celebrity", "artiste", "music", "upgrade", "luxury", "supercar",
    "rolls royce", "lamborghini", "ferrari", "bentley", "maybach",
    "richest", "billionaire", "mansion", "lifestyle", "vlog",
    "challenge", "prank", "reaction", "exposed", "beef"
]

def score_video(video):
    title = video["title"].lower()
    score = 0

    for kw in HIGH_VALUE_KEYWORDS:
        if kw in title:
            score += 1

    for kw in LOW_VALUE_KEYWORDS:
        if kw in title:
            score -= 2

    return score

# Separate by channel
drive234_videos = [v for v in all_videos if v["channel"] == "234Drive"]
wati_videos = [v for v in all_videos if v["channel"] == "WatiNigeria"]

# Score and sort 234Drive videos
drive234_scored = sorted(drive234_videos, key=score_video, reverse=True)

# Take top 50 from 234Drive, all 10 from WatiNigeria
selected_234 = drive234_scored[:50]
selected_wati = wati_videos  # All 10

selected_videos = selected_234 + selected_wati

# Save filtered list
output_path = os.path.join("data", "raw", "selected_videos.json")
with open(output_path, "w", encoding="utf-8") as f:
    json.dump(selected_videos, f, indent=2, ensure_ascii=False)

# Print results
print("=== FILTERED VIDEO LIST ===")
print(f"234Drive selected: {len(selected_234)} videos")
print(f"WatiNigeria selected: {len(selected_wati)} videos")
print(f"Total to transcribe: {len(selected_videos)} videos")

print(f"\n--- TOP 20 from 234Drive (by relevance score) ---")
for v in selected_234[:20]:
    print(f"  [{score_video(v):+d}] {v['title'][:65]}")

print(f"\n--- ALL WatiNigeria videos ---")
for v in selected_wati:
    print(f"  {v['title'][:65]}")

print(f"\nSaved to: {output_path}")
print("Done!")