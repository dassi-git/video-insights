"""Command line: python cli.py video.mp4|photo.jpg [--every 1] [--max-frames 20] [--language Hebrew] [--detect]"""

import argparse
import os
import sys

import openai
import truststore
from dotenv import load_dotenv

# Use the Windows certificate store, so HTTPS works behind filters that add their own certificate.
truststore.inject_into_ssl()
load_dotenv()  # reads OPENAI_API_KEY (and OPENAI_MODEL) from .env, if the file exists

from video_insights import IMAGE_EXTENSIONS, analyze_image, analyze_video, count_by_name
from video_insights.analyze import AnalysisRefused


def main() -> int:
    parser = argparse.ArgumentParser(description="Extract insights from a video or an image as JSON")
    parser.add_argument("path", help="a video, or an image (.jpg, .png, .webp, .bmp)")
    parser.add_argument("--every", type=float, default=1.0, help="seconds between sampled frames")
    parser.add_argument("--max-frames", type=int, default=20)
    parser.add_argument("--language", default="Hebrew")
    parser.add_argument("--out", help="write the JSON report to this file")
    parser.add_argument("--detect", action="store_true", help="images: count objects with a local YOLO detector first")
    args = parser.parse_args()

    try:
        if os.path.splitext(args.path)[1].lower() in IMAGE_EXTENSIONS:
            report, _, detections = analyze_image(args.path, args.language, use_detector=args.detect)
            sent = "the image"
            if args.detect:
                counts = count_by_name(detections)
                print("Detector counts: " + (", ".join(f"{k}: {v}" for k, v in counts.items()) or "nothing detected"), file=sys.stderr)
        else:
            report, frames = analyze_video(args.path, args.every, args.max_frames, args.language)
            sent = f"{len(frames)} frames"
    except ImportError:
        print("Error: --detect needs ultralytics: pip install ultralytics", file=sys.stderr)
        return 1
    except (ValueError, AnalysisRefused, RuntimeError) as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1
    except openai.AuthenticationError:
        print("Error: the API key was rejected. Check OPENAI_API_KEY.", file=sys.stderr)
        return 1
    except openai.APIConnectionError:
        print("Error: network problem while calling the API.", file=sys.stderr)
        return 1
    except openai.APIStatusError as e:
        print(f"API error ({e.status_code}): {e.message}", file=sys.stderr)
        return 1
    except openai.OpenAIError as e:  # e.g. OPENAI_API_KEY is not set
        print(f"Error: {e}", file=sys.stderr)
        return 1

    output = report.model_dump_json(indent=2)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(output)
        print(f"Sent {sent}; report saved to {args.out}")
    else:
        sys.stdout.reconfigure(encoding="utf-8")
        print(output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
