import torch
import torch.nn as nn
import numpy as np
from PIL import Image
import gradio as gr

# ── Vocabulary (same as your notebook) ──────────────────────────────
CHARS     = '0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz'
BLANK_IDX = 0
IDX2CHAR  = {i + 1: c for i, c in enumerate(CHARS)}
NUM_CLASSES = len(CHARS) + 1  # 63

def decode_ctc(indices):
    result, prev = [], None
    for idx in indices:
        idx = int(idx)
        if idx != prev and idx != BLANK_IDX:
            result.append(IDX2CHAR.get(idx, '?'))
        prev = idx
    return ''.join(result)

# ── Model (same as your notebook) ───────────────────────────────────
class BidirectionalLSTM(nn.Module):
    def __init__(self, in_size, hidden, out_size):
        super().__init__()
        self.lstm   = nn.LSTM(in_size, hidden, bidirectional=True, batch_first=False)
        self.linear = nn.Linear(hidden * 2, out_size)
    def forward(self, x):
        out, _ = self.lstm(x)
        T, B, H = out.shape
        out = self.linear(out.view(T * B, H))
        return out.view(T, B, -1)

class CRNN(nn.Module):
    def __init__(self, num_classes=NUM_CLASSES, hidden=256):
        super().__init__()
        def cbn(ic, oc, k=3, s=1, p=1):
            return nn.Sequential(
                nn.Conv2d(ic, oc, k, s, p, bias=False),
                nn.BatchNorm2d(oc),
                nn.ReLU(inplace=True),
            )
        self.cnn = nn.Sequential(
            cbn(1,   64),  nn.MaxPool2d(2, 2),
            cbn(64,  128), nn.MaxPool2d(2, 2),
            cbn(128, 256), cbn(256, 256),
            nn.MaxPool2d((2,1),(2,1)),
            cbn(256, 512), cbn(512, 512),
            nn.MaxPool2d((2,1),(2,1)),
            nn.Conv2d(512, 512, 2, bias=False),
            nn.BatchNorm2d(512), nn.ReLU(inplace=True),
        )
        self.rnn = nn.Sequential(
            BidirectionalLSTM(512,    hidden, hidden),
            BidirectionalLSTM(hidden, hidden, num_classes),
        )
    def forward(self, x):
        f = self.cnn(x)
        f = f.squeeze(2).permute(2, 0, 1)
        return self.rnn(f)

# ── Load model ───────────────────────────────────────────────────────
DEVICE = torch.device('cpu')
model  = CRNN(num_classes=NUM_CLASSES).to(DEVICE)
ckpt   = torch.load('checkpoints/best_crnn.pth', map_location=DEVICE)
model.load_state_dict(ckpt['model_state'])
model.eval()
print(f"✅ Model loaded — Epoch {ckpt['epoch']}, Accuracy {ckpt['accuracy']*100:.2f}%")

# ── Predict function ─────────────────────────────────────────────────
def predict(image):
    img = Image.fromarray(image).convert('L').resize((32, 32))
    tensor = torch.tensor(np.array(img) / 255.0, dtype=torch.float32)
    tensor = tensor.unsqueeze(0).unsqueeze(0)  # (1,1,32,32)
    with torch.no_grad():
        logits  = model(tensor.to(DEVICE))
        indices = logits.softmax(2).argmax(2).squeeze(1).cpu()
        text    = decode_ctc(indices)
        conf    = float(logits.softmax(2).max(2).values.mean()) * 100
    return f"{text}  (confidence: {conf:.1f}%)"

# ── Gradio UI ─────────────────────────────────────────────────────────
demo = gr.Interface(
    fn=predict,
    inputs=gr.Image(label="Upload handwritten image"),
    outputs=gr.Textbox(label="Recognized Text"),
    title="CRNN Handwriting OCR",
    description="Upload a clear image of a handwritten character or word."
)

demo.launch()
```

---

### Step 3 — Create `requirements.txt`
```
torch
torchvision
gradio
pillow
numpy