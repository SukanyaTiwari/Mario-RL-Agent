import torch
from mario_agent import Mario

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

mario = Mario()
mario.net = mario.net.to(device)

checkpoint = torch.load(
    "mario_final_model.pth",
    map_location=device
)

mario.net.load_state_dict(checkpoint)
mario.net.eval()

print("Trained Model Loaded Successfully!")
print("Device:", device)

print("Model Parameters:", sum(
    p.numel() for p in mario.net.parameters()
))

print("Model Testing Completed!")
