
import random
import numpy as np
import torch
from collections import deque


class ReplayBuffer:

    def __init__(self, capacity=100000):
        self.memory = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):

        state = np.asarray(state)
        next_state = np.asarray(next_state)

        # Remove grayscale channel dimension
        if state.ndim == 4 and state.shape[-1] == 1:
            state = np.squeeze(state, axis=-1)

        if next_state.ndim == 4 and next_state.shape[-1] == 1:
            next_state = np.squeeze(next_state, axis=-1)

        self.memory.append((
            state.astype(np.uint8).copy(),
            int(action),
            float(reward),
            next_state.astype(np.uint8).copy(),
            bool(done)
        ))

    def sample(self, batch_size, device):

        batch = random.sample(self.memory, batch_size)

        states, actions, rewards, next_states, dones = zip(*batch)

        states = torch.tensor(
            np.stack(states),
            dtype=torch.float32,
            device=device
        ) / 255.0

        next_states = torch.tensor(
            np.stack(next_states),
            dtype=torch.float32,
            device=device
        ) / 255.0

        actions = torch.tensor(
            actions, dtype=torch.long, device=device
        )

        rewards = torch.tensor(
            rewards, dtype=torch.float32, device=device
        )

        dones = torch.tensor(
            dones, dtype=torch.float32, device=device
        )

        return states, actions, rewards, next_states, dones

    def __len__(self):
        return len(self.memory)


# Testing Replay Buffer
if __name__ == "__main__":

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    memory = ReplayBuffer(capacity=1000)

    for i in range(100):

        state = np.zeros((4, 84, 84, 1), dtype=np.uint8)
        next_state = np.ones((4, 84, 84, 1), dtype=np.uint8)

        memory.push(
            state,
            action=2,
            reward=1.0,
            next_state=next_state,
            done=False
        )

    states, actions, rewards, next_states, dones = memory.sample(
        batch_size=32,
        device=device
    )

    print("Replay Buffer Created Successfully!")
    print("Memory Size:", len(memory))
    print("States Shape:", states.shape)
    print("Actions Shape:", actions.shape)
    print("Rewards Shape:", rewards.shape)
    print("Next States Shape:", next_states.shape)
    print("Dones Shape:", dones.shape)
