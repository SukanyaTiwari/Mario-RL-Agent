
import torch
import torch.nn as nn
import copy

class MarioNet(nn.Module):

    def __init__(self, input_dim, output_dim):
        super(MarioNet, self).__init__()

        # Online Network
        self.online = nn.Sequential(

            nn.Conv2d(
                in_channels=input_dim[0],
                out_channels=32,
                kernel_size=8,
                stride=4
            ),
            nn.ReLU(),

            nn.Conv2d(
                in_channels=32,
                out_channels=64,
                kernel_size=4,
                stride=2
            ),
            nn.ReLU(),

            nn.Conv2d(
                in_channels=64,
                out_channels=64,
                kernel_size=3,
                stride=1
            ),
            nn.ReLU(),

            nn.Flatten(),

            nn.Linear(3136, 512),
            nn.ReLU(),

            nn.Linear(512, output_dim)
        )

        # Target Network
        self.target = copy.deepcopy(self.online)

        # Freeze target network
        for param in self.target.parameters():
            param.requires_grad = False

    def forward(self, input, model):

        if model == "online":
            return self.online(input)

        elif model == "target":
            return self.target(input)

        else:
            raise ValueError("Model must be online or target")

# Testing the neural network
if __name__ == "__main__":

    input_dim = (4, 84, 84)
    output_dim = 7

    mario = MarioNet(input_dim, output_dim)

    dummy_input = torch.randn(1, 4, 84, 84)

    output = mario(dummy_input, "online")

    print("Mario Neural Network Created Successfully!")
    print("Input Shape:", dummy_input.shape)
    print("Output Shape:", output.shape)

    print("Total Parameters:",
          sum(p.numel() for p in mario.parameters()))

    print("Neural Network Testing Completed!")
    