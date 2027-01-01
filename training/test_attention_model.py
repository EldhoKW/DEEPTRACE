import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent))
import torch
from models.multimodal_attention import MultimodalAttention

DEVICE = torch.device("cpu")

print("Loading attention model...")

model = MultimodalAttention(pretrained=False).to(DEVICE)
model.eval()

print("Creating sample inputs...")

video = torch.randn(1, 20, 3, 224, 224)
audio = torch.randn(1, 1, 128, 626)

print("Testing model...")

with torch.no_grad():
    output = model(video, audio)

print("Output shape:", output.shape)
print("Model test successful!")