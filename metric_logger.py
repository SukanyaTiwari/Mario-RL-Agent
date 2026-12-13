
import time
import numpy as np
import matplotlib.pyplot as plt


class MetricLogger:

    def __init__(self):

        self.ep_rewards = []
        self.ep_losses = []
        self.ep_qs = []

        self.reward_history = []
        self.loss_history = []
        self.epsilon_history = []

        self.init_time = time.time()

    def log_step(self, reward, loss, q):

        self.ep_rewards.append(reward)

        if loss is not None:
            self.ep_losses.append(loss)

        if q is not None:
            self.ep_qs.append(q)

    def log_episode(self):

        total_reward = sum(self.ep_rewards)

        avg_loss = (
            np.mean(self.ep_losses)
            if self.ep_losses else 0
        )

        self.reward_history.append(total_reward)
        self.loss_history.append(avg_loss)

        self.ep_rewards = []
        self.ep_losses = []
        self.ep_qs = []

        return total_reward

    def record(self, episode, epsilon):

        self.epsilon_history.append(epsilon)

        print(
            f"Episode: {episode} | "
            f"Epsilon: {epsilon:.4f} | "
            f"Time: {time.time() - self.init_time:.2f}s"
        )

    def plot(self):

        episodes = range(1, len(self.reward_history) + 1)

        plt.figure()
        plt.plot(episodes, self.reward_history)
        plt.xlabel("Episode")
        plt.ylabel("Total Reward")
        plt.title("Mario Training Rewards")
        plt.savefig("reward_graph.png")
        plt.close()

        plt.figure()
        plt.plot(episodes, self.loss_history)
        plt.xlabel("Episode")
        plt.ylabel("Average Loss")
        plt.title("Training Loss")
        plt.savefig("loss_graph.png")
        plt.close()

        plt.figure()
        plt.plot(episodes, self.epsilon_history)
        plt.xlabel("Episode")
        plt.ylabel("Exploration Rate")
        plt.title("Epsilon Decay")
        plt.savefig("epsilon_graph.png")
        plt.close()

        print("Training graphs saved successfully!")


if __name__ == "__main__":

    logger = MetricLogger()

    logger.log_step(1, 0.5, 2.0)
    logger.log_step(2, 0.3, 2.5)

    logger.log_episode()
    logger.record(1, 0.99)

    logger.plot()

    print("Metric Logger Test Completed!")
