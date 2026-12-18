"""
sample_data_generator.py
Generates a realistic TikTok-style binary classification dataset.
Run: python sample_data_generator.py
"""

import numpy as np
import pandas as pd

RNG = np.random.default_rng(42)
N = 5000

# ── Target ──────────────────────────────────────────────────────────────────
claim_status = RNG.choice(["claim", "opinion"], size=N, p=[0.50, 0.50])
is_claim = claim_status == "claim"

# ── Video ID ─────────────────────────────────────────────────────────────────
video_id = RNG.integers(1_000_000, 9_999_999, size=N)

# ── Video duration (seconds) ─────────────────────────────────────────────────
video_duration_sec = RNG.integers(5, 61, size=N)

# ── Engagement counts (claims tend to get more views) ────────────────────────
base_views = np.where(is_claim,
                      RNG.integers(50_000, 1_000_000, size=N),
                      RNG.integers(1_000,  200_000,   size=N))
video_view_count     = base_views
video_like_count     = (base_views * RNG.uniform(0.03, 0.15, size=N)).astype(int)
video_share_count    = (base_views * RNG.uniform(0.01, 0.08, size=N)).astype(int)
video_download_count = (base_views * RNG.uniform(0.005, 0.05, size=N)).astype(int)
video_comment_count  = (base_views * RNG.uniform(0.002, 0.03, size=N)).astype(int)

# ── Author attributes ─────────────────────────────────────────────────────────
verified_status = RNG.choice(
    ["verified", "not verified"], size=N,
    p=[0.30, 0.70]
)
author_ban_status = RNG.choice(
    ["active", "under review", "banned"], size=N,
    p=[0.60, 0.25, 0.15]
)

# ── Transcription text ────────────────────────────────────────────────────────
claim_phrases = [
    "Studies show that ", "Research confirms ", "Scientists discovered ",
    "Data proves that ", "Experts found that ", "According to recent studies ",
    "New evidence shows ", "Clinical trials revealed ",
]
opinion_phrases = [
    "I think that ", "In my opinion ", "I believe that ",
    "It seems to me that ", "Personally I feel ", "My view is that ",
    "I would argue that ", "From my perspective ",
]
filler_words = [
    "this product is amazing and you should try it",
    "social media has changed how we communicate",
    "the economy affects everyone differently",
    "technology continues to evolve rapidly",
    "healthy habits lead to better outcomes",
    "community support makes a real difference",
    "environmental policies need urgent attention",
    "small businesses are the backbone of society",
    "education funding should be a top priority",
    "mental health awareness is growing worldwide",
]

texts = []
for i in range(N):
    if is_claim[i]:
        prefix = claim_phrases[int(RNG.integers(0, len(claim_phrases)))]
    else:
        prefix = opinion_phrases[int(RNG.integers(0, len(opinion_phrases)))]
    body = filler_words[int(RNG.integers(0, len(filler_words)))]
    # Add some variable-length padding so text_length varies
    extra = " ".join(
        RNG.choice(
            ["really", "very", "quite", "somewhat", "definitely", "absolutely"],
            size=int(RNG.integers(0, 8))
        )
    )
    texts.append(f"{prefix}{body} {extra}".strip())

# ── Introduce ~2 % missing values in a few columns ────────────────────────────
def inject_nulls(arr, frac=0.02):
    mask = RNG.random(size=len(arr)) < frac
    result = arr.astype(object)
    result[mask] = np.nan
    return result

video_view_count_s = inject_nulls(video_view_count.astype(float))

# ── Assemble DataFrame ────────────────────────────────────────────────────────
df = pd.DataFrame({
    "#":                        np.arange(1, N + 1),
    "claim_status":             claim_status,
    "video_id":                 video_id,
    "video_duration_sec":       video_duration_sec,
    "video_view_count":         video_view_count_s,
    "video_like_count":         video_like_count,
    "video_share_count":        video_share_count,
    "video_download_count":     video_download_count,
    "video_comment_count":      video_comment_count,
    "verified_status":          verified_status,
    "author_ban_status":        author_ban_status,
    "video_transcription_text": texts,
})

out_path = "tiktok_dataset.csv"
df.to_csv(out_path, index=False)
print(f"Saved {N} rows to '{out_path}'")
print(df["claim_status"].value_counts())
print(df.head())
