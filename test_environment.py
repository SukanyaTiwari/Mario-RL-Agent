
import gym
import gym_super_mario_bros

env = gym_super_mario_bros.make(
    "SuperMarioBros-v0",
    apply_api_compatibility=True,
    render_mode="human"
)

print("Mario Environment Started!")

result = env.reset()
obs = result[0] if isinstance(result, tuple) else result

print("Observation shape:", obs.shape)

for i in range(500):
    action = env.action_space.sample()
    result = env.step(action)

    if len(result) == 5:
        obs, reward, terminated, truncated, info = result
        done = terminated or truncated
    else:
        obs, reward, done, info = result

    if done:
        result = env.reset()
        obs = result[0] if isinstance(result, tuple) else result

env.close()
print("Game testing completed!")
