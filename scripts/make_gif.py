"""Converts docs/demo.webm into docs/demo.gif for the README (Pillow, no ffmpeg needed)."""
import cv2
from PIL import Image

SRC, DST, FPS_OUT, WIDTH = "docs/demo.webm", "docs/demo.gif", 6, 800

cap = cv2.VideoCapture(SRC)
step = max(1, round((cap.get(cv2.CAP_PROP_FPS) or 25) / FPS_OUT))
frames, i = [], 0
while True:
    ok, f = cap.read()
    if not ok:
        break
    if i % step == 0:
        h, w = f.shape[:2]
        f = cv2.resize(f, (WIDTH, int(h * WIDTH / w)), interpolation=cv2.INTER_AREA)
        frames.append(Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)).quantize(colors=128))
    i += 1
frames[0].save(DST, save_all=True, append_images=frames[1:], duration=int(1000 / FPS_OUT), loop=0, optimize=True)
print(f"Saved {DST} ({len(frames)} frames)")
