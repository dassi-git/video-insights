# Video Insights

Turns a video into a structured report: a summary, scenes with time ranges, the main objects and when they first appear, key moments, and text visible on screen.

![Demo: uploading a video and getting the report](docs/demo.gif)

## How it works

1. **Sampling (OpenCV):** one frame is read every N seconds.
2. **Scene detection:** each sampled frame gets a hue-saturation color histogram. When the Bhattacharyya distance to the previous frame passes a threshold, a new scene starts.
3. **Key frames:** only the first and last frame of each scene are kept (so the model can see what changed inside the scene), capped at a set number and resized to 768px, so the request stays small without losing what changes.
4. **Analysis (OpenAI vision model):** the key frames are sent in order, each labeled with its timestamp. The response is constrained to a Pydantic schema (structured outputs), so the result is always valid JSON in the same shape.
5. **Output:** a JSON report from the command line, or a Gradio web page with the key frames and the report.

```
video ──► OpenCV sampling ──► histogram scene detection ──► key frames ──► GPT ──► JSON report
```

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

The tests build a synthetic video with three colored scenes and check sampling, scene detection, frame selection and the request sent to the model. The API call is replaced with a fake client, so the tests need no key or network.

## Sample video and demo recording

```bash
python samples/make_sample_video.py   # builds samples/sample.webm: 4 scenes, 20 seconds
pip install playwright && playwright install chromium
python scripts/record_demo.py         # drives the web page and records docs/demo.webm
python scripts/make_gif.py            # turns the recording into docs/demo.gif
```

## Project layout

| File | Purpose |
|---|---|
| `video_insights/frames.py` | Frame sampling, histogram scene detection, frame selection |
| `video_insights/analyze.py` | Report schema and the call to the OpenAI API |
| `cli.py` | Command-line entry point |
| `app.py` | Gradio web interface |
| `tests/test_pipeline.py` | Tests on a synthetic video |
| `samples/make_sample_video.py` | Builds a test video with OpenCV |
| `scripts/record_demo.py`, `scripts/make_gif.py` | Record the demo with Playwright and convert it to a GIF |
