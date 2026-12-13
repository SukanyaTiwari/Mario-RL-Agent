import torch
from preprocessing import make_env
from mario_agent import Mario

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

env = make_env()

mario = Mario()
mario.net = mario.net.to(device)

checkpoint = torch.load(
    "mario_final_model.pth",
    map_location=device
)

mario.net.load_state_dict(checkpoint)
mario.net.eval()

# Disable random exploration
mario.exploration_rate = 0

state = env.reset()
if isinstance(state, tuple):
    state = state[0]

done = False
total_reward = 0

print("Mario is playing automatically!")

try:
    while not done:
        action = mario.act(state)

        next_state, reward, done, info = env.step(action)

        state = next_state
        total_reward += reward

        env.render()

    print("Game Finished!")
    print("Total Reward:", total_reward)

finally:
    env.close()
    