"""Builds samples/shelf.png: a store shelf with one empty slot and a price tag, for trying image analysis."""

from pathlib import Path

import cv2
import numpy as np

COLORS = [(40, 40, 200), (40, 160, 40), (200, 120, 30), (30, 200, 220)]  # BGR: red, green, blue, yellow


def main() -> None:
    image = np.full((720, 1080, 3), (225, 225, 230), np.uint8)
    for row in range(3):
        y = 220 + row * 220
        cv2.rectangle(image, (60, y), (1020, y + 18), (90, 70, 50), -1)  # the shelf board
        for slot in range(6):
            if row == 1 and slot == 3:
                continue  # the empty slot
            x = 90 + slot * 155
            cv2.rectangle(image, (x, y - 150), (x + 110, y), COLORS[(row + slot) % 4], -1)
            cv2.putText(image, "MILK" if row == 0 else "RICE" if row == 1 else "TEA",
                        (x + 12, y - 70), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
    cv2.rectangle(image, (560, 455), (700, 500), (255, 255, 255), -1)  # price tag under the empty slot
    cv2.putText(image, "SALE 30%", (568, 487), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 200), 2)
    out = Path(__file__).parent / "shelf.png"
    cv2.imencode(".png", image)[1].tofile(str(out))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
