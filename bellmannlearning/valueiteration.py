#!/usr/bin/env python
# coding: utf-8

# In[2]:


import sys
print(sys.version)


# In[2]:


#bellmann training value iteration
import gymnasium as gym
from collections import defaultdict,Counter
class Agent():

    def __init__(self):

        self.env = gym.make('FrozenLake-v1',is_slippery=True)
        self.state,_ = self.env.reset()
        self.rewards = {}
        self.transits = defaultdict(Counter)
        self.V = [0.0]*16

    def remember(self, state, action, reward, next_state):
        self.rewards[(state, action, next_state)] = reward
        self.transits[(state, action)][next_state] += 1


    def action_value(self,state,action):

        counts = self.transits[(state, action)]
        total = sum(counts.values())
        value = 0.0

        for next_state, count in counts.items():
            chance = count / total
            reward = self.rewards[(state, action, next_state)]
            value += chance * (reward + gamma * self.V[next_state])

        return value

    def choose_action(self,state):

        scores = []

        for action in range(4):
             scores.append(self.action_value(state, action))

        return scores.index(max(scores))

    def update_value(self):

        for state in range(16):
            scores = []

            for action in range(4):
                scores.append(self.action_value(state,action))

            self.V[state] = max(scores)


    def play_random(self):

        for i in range(100):
            action = self.env.action_space.sample()
            next_state, reward, done, truncated, _ = self.env.step(action)
            self.remember(self.state, action, reward, next_state)

            if done or truncated:
                self.state, _ = self.env.reset()
            else:
                self.state = next_state




# In[3]:


import json


agent = Agent()
test_env = gym.make('FrozenLake-v1', is_slippery=True)
round_no = 0
gamma = 0.9
test_game = 30
while True:
    round_no += 1

    # 1. collect experience and learn
    agent.play_random()
    agent.update_value()

    # 2. test on 30 games
    total = 0

    for i in range(test_game):
        state, _ = test_env.reset()

        while True:
            action = agent.choose_action(state)
            next_state, reward, done, truncated, _ = test_env.step(action)
            agent.remember(state, action, reward, next_state)
            total += reward
            state = next_state

            if done or truncated:
                break

    # 3. check the score
    score = total / test_game
    print(round_no, round(score, 2))

    if score > 0.8:
        print("Solved!")
        break

policy = []
for state in range(16):
    policy.append(agent.choose_action(state))

with open('policy.json', 'w') as f:
    json.dump(policy, f)

print("Policy saved!")


# In[4]:


import json
import gymnasium as gym
from moviepy.video.io.ImageSequenceClip import ImageSequenceClip

with open('policy.json') as f:
    policy = json.load(f)

env = gym.make('FrozenLake-v1', is_slippery=True, render_mode='rgb_array')

best_frames = None

for game in range(100):
    state, _ = env.reset()
    frames = [env.render()]          # first picture

    while True:
        action = policy[state]
        state, reward, done, truncated, _ = env.step(action)
        frames.append(env.render())  # one picture per step

        if done or truncated:
            break

    # keep this game only if it won, and is shorter than the best so far
    if reward == 1:
        if best_frames is None or len(frames) < len(best_frames):
            best_frames = frames

env.close()

if best_frames is None:
    print("No win found, run again")
else:
    print("Best game:", len(best_frames) - 1, "steps")
    best_frames = best_frames + [best_frames[-1]] * 8   # stay on the goal for 2 seconds
    video = ImageSequenceClip(best_frames, fps=4)
    video.write_videofile('best_game.mp4')


# In[ ]:


get_ipython().system('python -m nbconvert --to script valueiteration.ipynb')


# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[19]:





# In[20]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:




