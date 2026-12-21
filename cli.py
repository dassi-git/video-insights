"""Command line: python cli.py video.mp4 [--every 1] [--max-frames 20] [--language Hebrew]"""

import argparse
import sys

import openai
import truststore
from dotenv import load_dotenv

# Use the Windows certificate store, so HTTPS works behind filters that add their own certificate.
truststore.inject_into_ssl()
load_dotenv()  # reads OPENAI_API_KEY (and OPENAI_MODEL) from .env, if the file exists

from video_insights import analyze_video
from video_insights.analyze import AnalysisRefused


def main() -> int:
    parser = argparse.ArgumentParser(description="Extract insights from a video as JSON")
    parser.add_argument("video")
    parser.add_argument("--every", type=float, default=1.0, help="seconds between sampled frames")
    parser.add_argument("--max-frames", type=int, default=20)
    parser.add_argument("--language", default="Hebrew")
    parser.add_argument("--out", help="write the JSON report to this file")
    args = parser.parse_args()

    try:
        report, frames = analyze_video(args.video, args.every, args.max_frames, args.language)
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
        print(f"Sent {len(frames)} frames; report saved to {args.out}")
    else:
        sys.stdout.reconfigure(encoding="utf-8")
        print(output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
