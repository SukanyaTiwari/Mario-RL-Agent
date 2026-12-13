
import torch

from preprocessing import make_env
from mario_agent import Mario
from mario_memory import ReplayBuffer
from mario_learning import DDQN
from metric_logger import MetricLogger


# Training configuration
EPISODES = 100
BATCH_SIZE = 32
MEMORY_SIZE = 100000
LEARN_EVERY = 3
SYNC_EVERY = 1000

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


def train():

    print("Starting Mario DDQN Training...")
    print("Device:", device)

    env = make_env()

    mario = Mario()
    mario.net = mario.net.to(device)

    memory = ReplayBuffer(capacity=MEMORY_SIZE)

    learner = DDQN(mario)

    logger = MetricLogger()

    step_count = 0

    try:

        for episode in range(1, EPISODES + 1):

            reset_result = env.reset()

            state = (
                reset_result[0]
                if isinstance(reset_result, tuple)
                else reset_result
            )

            total_reward = 0
            done = False

            while not done:

                action = mario.act(state)

                next_state, reward, done, info = env.step(action)

                memory.push(
                    state,
                    action,
                    reward,
                    next_state,
                    done
                )

                state = next_state
                total_reward += reward

                step_count += 1

                loss = None

                if (
                    len(memory) >= BATCH_SIZE
                    and step_count % LEARN_EVERY == 0
                ):

                    states, actions, rewards, next_states, dones = memory.sample(
                        BATCH_SIZE, device
                    )

                    loss = learner.update(
                        states,
                        actions,
                        rewards,
                        next_states,
                        dones
                    )

                if step_count % SYNC_EVERY == 0:
                    learner.sync_target()

                logger.log_step(reward, loss, None)

            # Episode completed
            logger.log_episode()

            logger.record(
                episode,
                mario.exploration_rate
            )

            print("Episode Reward:", total_reward)
            print("Memory Size:", len(memory))
            print("-" * 40)

            # Update graphs every 10 episodes
            if episode % 10 == 0:
                logger.plot()

            # Save model every 50 episodes
            if episode % 50 == 0:

                torch.save(
                    mario.net.state_dict(),
                    f"mario_model_{episode}.pth"
                )

                print("Model Saved!")

    except KeyboardInterrupt:

        print("\nTraining stopped by user.")

    finally:

        env.close()

        torch.save(
            mario.net.state_dict(),
            "mario_final_model.pth"
        )

        logger.plot()

        print("Training finished!")
        print("Final model saved.")


if __name__ == "__main__":
    train()
