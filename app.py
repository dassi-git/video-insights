"""Web interface: upload a video, see the key frames and the report."""

import cv2
import gradio as gr
import truststore
from dotenv import load_dotenv

# Use the Windows certificate store, so HTTPS works behind filters that add their own certificate.
truststore.inject_into_ssl()
load_dotenv()  # reads OPENAI_API_KEY (and OPENAI_MODEL) from .env, if the file exists

from video_insights import analyze_video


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


with gr.Blocks(title="Video Insights") as demo:
    gr.Markdown("# Video Insights\nUpload a short video and get a structured report of what happens in it.")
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

if __name__ == "__main__":
    demo.launch()
