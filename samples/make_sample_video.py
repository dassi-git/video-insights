"""Builds a 20-second test video with four distinct scenes (no real footage needed)."""
import sys

import cv2
import numpy as np

W, H, FPS = 640, 360, 24
out_path = sys.argv[1] if len(sys.argv) > 1 else "samples/sample.webm"
writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"VP80"), FPS, (W, H))  # WebM/VP8 plays in every browser
font = cv2.FONT_HERSHEY_SIMPLEX


def frames(seconds):
    return range(int(seconds * FPS))


# Scene 1 (0-5s): title card
for i in frames(5):
    img = np.full((H, W, 3), (60, 30, 10), np.uint8)
    cv2.putText(img, "WELCOME", (170, 170), font, 2.2, (255, 255, 255), 5)
    cv2.putText(img, "Video Insights demo", (185, 220), font, 0.8, (200, 200, 200), 2)
    writer.write(img)

# Scene 2 (5-10s): a red ball rolling across green grass under a blue sky
for i in frames(5):
    img = np.zeros((H, W, 3), np.uint8)
    img[:240] = (235, 190, 120)
    img[240:] = (40, 160, 40)
    cv2.circle(img, (560, 60), 35, (0, 220, 255), -1)  # sun
    x = 40 + i * (W - 80) // (5 * FPS)
    cv2.circle(img, (x, 215), 25, (0, 0, 220), -1)  # ball
    writer.write(img)

# Scene 3 (10-15s): a traffic light changing from red to green
for i in frames(5):
    img = np.full((H, W, 3), (40, 40, 40), np.uint8)
    cv2.rectangle(img, (270, 40), (370, 320), (20, 20, 20), -1)
    on = 0 if i < FPS * 2 else (1 if i < FPS * 3 else 2)
    lights = [(0, 0, 255), (0, 200, 255), (0, 200, 0)]
    for k, color in enumerate(lights):
        c = color if k == on else tuple(v // 5 for v in color)
        cv2.circle(img, (320, 90 + k * 90), 35, c, -1)
    writer.write(img)

# Scene 4 (15-20s): a sale sign with a countdown
for i in frames(5):
    img = np.full((H, W, 3), (230, 240, 250), np.uint8)
    cv2.rectangle(img, (120, 70), (520, 290), (30, 30, 200), -1)
    cv2.putText(img, "SALE 50% OFF", (150, 170), font, 1.6, (255, 255, 255), 4)
    left = 5 - i // FPS
    cv2.putText(img, f"Ends in {left}", (230, 240), font, 1.1, (255, 255, 255), 3)
    writer.write(img)

writer.release()
print(f"Wrote {out_path}")
