
import gym
import gym_super_mario_bros
from gym.wrappers import GrayScaleObservation, ResizeObservation
from nes_py.wrappers import JoypadSpace
from gym_super_mario_bros.actions import SIMPLE_MOVEMENT

from gym.wrappers import FrameStack



class SkipFrame(gym.Wrapper):

    def __init__(self, env, skip):
        super().__init__(env)
        self._skip = skip

    def step(self, action):

        total_reward = 0.0

        for _ in range(self._skip):

            obs, reward, done, info = self.env.step(action)

            total_reward += reward

            if done:
                break

        return obs, total_reward, done, info


def make_env():
    env = gym_super_mario_bros.make(
        "SuperMarioBros-v0",
        disable_env_checker=True
    )

    env = JoypadSpace(env, SIMPLE_MOVEMENT)
    env = SkipFrame(env, skip=4)
    env = GrayScaleObservation(env)
    env = ResizeObservation(env, shape=84)
    env = FrameStack(env, num_stack=4)

    return env

if __name__ == "__main__":
    print("Starting preprocessing test...")

    env = make_env()
    result = env.reset()

    obs = result[0] if isinstance(result, tuple) else result

    print("Preprocessing successful!")
    print("Observation shape:", obs.shape)

    env.close()
    print("Preprocessing test completed!")