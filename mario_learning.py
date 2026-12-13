
import torch
import torch.nn as nn
import torch.optim as optim


class DDQN:

    def __init__(self, mario, learning_rate=0.00025, gamma=0.9):

        self.mario = mario
        self.gamma = gamma

        self.optimizer = optim.Adam(
            self.mario.net.online.parameters(),
            lr=learning_rate
        )

        self.loss_fn = nn.SmoothL1Loss()

    # Calculate current Q values
    def td_estimate(self, states, actions):

        current_Q = self.mario.net(states, model="online")

        current_Q = current_Q.gather(
            1, actions.unsqueeze(1)
        ).squeeze(1)

        return current_Q

    # Calculate Double DQN target values
    @torch.no_grad()
    def td_target(self, rewards, next_states, dones):

        # Online network selects the best action
        best_actions = self.mario.net(
            next_states, model="online"
        ).argmax(dim=1)

        # Target network evaluates that action
        next_Q = self.mario.net(
            next_states, model="target"
        ).gather(
            1, best_actions.unsqueeze(1)
        ).squeeze(1)

        return rewards + self.gamma * next_Q * (1 - dones)

    # Update online network
    def update(self, states, actions, rewards, next_states, dones):

        current_Q = self.td_estimate(states, actions)

        target_Q = self.td_target(
            rewards, next_states, dones
        )

        loss = self.loss_fn(current_Q, target_Q)

        self.optimizer.zero_grad()
        loss.backward()

        self.optimizer.step()

        return loss.item()

    # Synchronize target network
    def sync_target(self):

        self.mario.net.target.load_state_dict(
            self.mario.net.online.state_dict()
        )


if __name__ == "__main__":

    print("DDQN Learning Module Created Successfully!")
