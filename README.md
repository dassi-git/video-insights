# Video Insights

Turns a video into a structured report: a summary, scenes with time ranges, the main objects and when they first appear, key moments, and text visible on screen. Also analyzes a single image: what it shows, the objects in it, its text, and insights someone could act on.

![Demo: uploading a video and getting the report](docs/demo.gif)

## How it works

1. **Sampling (OpenCV):** one frame is read every N seconds.
2. **Two kinds of change detection** on each sampled frame, compared with the previous one:
   - **New scene:** a hue-saturation color histogram; when the Bhattacharyya distance passes a threshold, a new scene starts.
   - **Change inside a scene:** the share of pixels whose brightness changed (on a small, blurred grayscale copy, so compression noise does not count). This catches what a histogram misses: something moving or a light switching on keeps the same colors.
3. **Frame selection:** the first and last frame of every scene, plus the frames where something changed inside a scene (largest changes first), up to a set number, resized to 768px. Quiet frames are skipped, so the request stays small while the model can still tell *when* each change happened.
4. **Analysis (OpenAI vision model):** the key frames are sent in order, each labeled with its timestamp. The response is constrained to a Pydantic schema (structured outputs), so the result is always valid JSON in the same shape.
5. **Output:** a JSON report from the command line, or a Gradio web page with the key frames and the report.

```
video ──► OpenCV sampling ──► scene + change detection ──► key frames ──► GPT ──► JSON report
```

## Images

The **Image** tab (or `python cli.py photo.jpg`) analyzes one image. The image is loaded with OpenCV (with `np.fromfile` + `imdecode`, so paths with non-English characters work on Windows), resized to 1536px and sent once at high detail, so the model can read small text. The report has a summary, objects with a count and a position, the text in the image, and **insights**: the model is asked to compare similar things (rows, groups, repeated items) and point out where the pattern breaks, such as an empty spot on a shelf.

![The Image tab: a shelf with one empty slot](docs/image_demo.png)

**Known limitation:** counts from the vision model are not always exact. In the screenshot above it counts 5 tea boxes instead of 6, and on other runs it has miscounted other rows. Use the counts as an estimate; exact counting would need a dedicated detection model.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt
```

Credentials: copy `.env.example` to `.env` and put your `OPENAI_API_KEY` there (`.env` is ignored by git). The model defaults to `gpt-4o`; set `OPENAI_MODEL` to use another vision model.

## Usage

```bash
python app.py                                   # web interface at http://127.0.0.1:7860
python cli.py my_video.mp4 --out report.json    # command line
python cli.py my_video.mp4 --every 2 --max-frames 10 --language English
python cli.py photo.jpg --language English      # a single image
```

## Example output

```json
{
  "summary": "...",
  "scenes": [{"start_seconds": 0.0, "end_seconds": 4.0, "description": "..."}],
  "objects": [{"name": "...", "first_seen_seconds": 1.0}],
  "key_moments": [{"seconds": 4.0, "what_happens": "..."}],
  "text_on_screen": ["..."]
}
```

## Tests

```bash
pytest
```

The tests build synthetic videos (colored scenes, and a light that flashes inside a scene) and a synthetic image in a folder with a Hebrew name, and check sampling, scene and change detection, frame selection, image loading and the requests sent to the model. The API call is replaced with a fake client, so the tests need no key or network.

## Samples and demo recording

```bash
python samples/make_sample_video.py   # builds samples/sample.webm: 4 scenes, 20 seconds
python samples/make_sample_image.py   # builds samples/shelf.png: a shelf with one empty slot
pip install playwright && playwright install chromium
python scripts/record_demo.py         # drives the web page and records docs/demo.webm
python scripts/make_gif.py            # turns the recording into docs/demo.gif
python scripts/screenshot_image.py    # analyzes the shelf in the Image tab, saves docs/image_demo.png
```

## Project layout

| File | Purpose |
|---|---|
| `video_insights/frames.py` | Frame sampling, scene and change detection, frame selection |
| `video_insights/analyze.py` | Video report schema and the call to the OpenAI API |
| `video_insights/image.py` | Image loading, image report schema and analysis |
| `cli.py` | Command-line entry point |
| `app.py` | Gradio web interface |
| `tests/test_pipeline.py`, `tests/test_image.py` | Tests on a synthetic video and image |
| `samples/make_sample_video.py`, `samples/make_sample_image.py` | Build a test video and image with OpenCV |
| `scripts/record_demo.py`, `scripts/make_gif.py` | Record the demo with Playwright and convert it to a GIF |
| `scripts/screenshot_image.py` | Screenshot of the Image tab with Playwright |
