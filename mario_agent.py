
import torch
import numpy as np
import random

from mario_network import MarioNet
from gym_super_mario_bros.actions import SIMPLE_MOVEMENT

class Mario:

    def __init__(self, state_dim=(4, 84, 84)):
        self.state_dim = state_dim
        self.action_dim = len(SIMPLE_MOVEMENT)

        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        self.net = MarioNet(
            self.state_dim,
            self.action_dim
        ).to(self.device)

        # Exploration settings
        self.exploration_rate = 1.0
        self.exploration_rate_decay = 0.999999
        self.exploration_rate_min = 0.1

        print("Mario Agent initialized!")
        print("Device:", self.device)
        print("Available actions:", self.action_dim)

    def act(self, state):

        # Convert observation to NumPy array
        state = np.array(state)

        # Convert (4, 84, 84, 1) to (4, 84, 84)
        if state.ndim == 4 and state.shape[-1] == 1:
            state = np.squeeze(state, axis=-1)

        # Convert to PyTorch tensor
        state = torch.tensor(
            state,
            dtype=torch.float32,
            device=self.device
        ) / 255.0

        # Add batch dimension
        state = state.unsqueeze(0)

        # Epsilon-greedy action selection
        if random.random() < self.exploration_rate:
            action = random.randrange(self.action_dim)

        else:
            with torch.no_grad():
                action_values = self.net(state, "online")
                action = int(action_values.argmax(dim=1).item())

        # Reduce exploration rate
        self.exploration_rate = max(
            self.exploration_rate_min,
            self.exploration_rate * self.exploration_rate_decay
        )

        return action

# Test Mario Agent
if __name__ == "__main__":

    mario = Mario()

    dummy_state = np.zeros(
        (4, 84, 84, 1),
        dtype=np.uint8
    )

    action = mario.act(dummy_state)

    print("Selected Action:", action)
    print("Exploration Rate:", mario.exploration_rate)
    print("Mario Agent Test Completed!")
    