"""Gradio web demo: upload an image, adjust confidence, see boxes and counts.

Run:  python demo.py   ->  http://localhost:7860
"""

import gradio as gr

from vision.detector import annotate, detect, summarize


def run(image, conf):
    if image is None:
        return None, {}, ""
    dets, ms = detect(image, conf=conf)
    return annotate(image, dets), summarize(dets), f"{len(dets)} objects in {ms:.0f} ms"


with gr.Blocks(title="YOLOv8 Object Detection") as demo:
    gr.Markdown("# 🎯 YOLOv8 Object Detection\nUpload a photo. Detects 80 object classes on CPU.")
    with gr.Row():
        with gr.Column():
            inp = gr.Image(type="pil", label="Image")
            conf = gr.Slider(0.05, 0.95, value=0.25, step=0.05, label="Confidence threshold")
            btn = gr.Button("Detect", variant="primary")
        with gr.Column():
            out = gr.Image(label="Detections")
            counts = gr.JSON(label="Counts")
            info = gr.Markdown()
    btn.click(run, [inp, conf], [out, counts, info])
    conf.release(run, [inp, conf], [out, counts, info])

if __name__ == "__main__":
    demo.launch()
