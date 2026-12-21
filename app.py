"""Web interface: upload a video or an image and get a structured report."""

import cv2
import gradio as gr
import truststore
from dotenv import load_dotenv

# Use the Windows certificate store, so HTTPS works behind filters that add their own certificate.
truststore.inject_into_ssl()
load_dotenv()  # reads OPENAI_API_KEY (and OPENAI_MODEL) from .env, if the file exists

from video_insights import analyze_image, analyze_video, count_by_name, draw_detections


def run(video_path, every_seconds, max_frames, language):
    if not video_path:
        raise gr.Error("Please upload a video")
    try:
        report, frames = analyze_video(video_path, every_seconds, int(max_frames), language)
    except Exception as e:  # shown to the user in the page
        raise gr.Error(str(e))
    gallery = [
        (cv2.cvtColor(f.image, cv2.COLOR_BGR2RGB), f"{f.timestamp:.1f}s")
        for f in frames
    ]
    return report.summary, gallery, report.model_dump()


def run_image(image_path, language, use_detector):
    if not image_path:
        raise gr.Error("Please upload an image")
    try:
        report, image, detections = analyze_image(image_path, language, use_detector=use_detector)
    except ImportError:
        raise gr.Error("The detector needs ultralytics: pip install ultralytics")
    except Exception as e:  # shown to the user in the page
        raise gr.Error(str(e))
    insights = "\n".join(f"• {item}" for item in report.insights)
    if use_detector:
        counts = ", ".join(f"{name}: {n}" for name, n in count_by_name(detections).items()) or "nothing detected"
        boxes = cv2.cvtColor(draw_detections(image, detections), cv2.COLOR_BGR2RGB)
    else:
        counts, boxes = "", None
    return report.summary, insights, counts, boxes, report.model_dump()


with gr.Blocks(title="Video Insights") as demo:
    gr.Markdown("# Video Insights\nUpload a short video or an image and get a structured report of what it shows.")
    with gr.Tab("Video"):
        with gr.Row():
            with gr.Column():
                video = gr.Video(label="Video")
                every = gr.Slider(0.5, 5, value=1, step=0.5, label="Seconds between sampled frames")
                max_frames = gr.Slider(4, 40, value=20, step=1, label="Max frames sent to the model")
                language = gr.Dropdown(["Hebrew", "English"], value="Hebrew", label="Report language")
                button = gr.Button("Analyze", variant="primary")
            with gr.Column():
                summary = gr.Textbox(label="Summary", lines=4)
                gallery = gr.Gallery(label="Key frames (scene starts, scene ends and changes)", columns=4)
                report = gr.JSON(label="Full report")
        button.click(run, [video, every, max_frames, language], [summary, gallery, report])
    with gr.Tab("Image"):
        with gr.Row():
            with gr.Column():
                image = gr.Image(label="Image", type="filepath", format="png")  # png: no lossy re-encoding of the upload
                image_language = gr.Dropdown(["Hebrew", "English"], value="Hebrew", label="Report language")
                use_detector = gr.Checkbox(value=True, label="Count objects with a local YOLO detector")
                image_button = gr.Button("Analyze image", variant="primary")
            with gr.Column():
                image_summary = gr.Textbox(label="Summary", lines=3)
                image_insights = gr.Textbox(label="Insights", lines=4)
                image_counts = gr.Textbox(label="Detector counts", lines=1)
                image_boxes = gr.Image(label="Detected objects")
                image_report = gr.JSON(label="Full report")
        image_button.click(
            run_image,
            [image, image_language, use_detector],
            [image_summary, image_insights, image_counts, image_boxes, image_report],
        )

if __name__ == "__main__":
    demo.launch()
