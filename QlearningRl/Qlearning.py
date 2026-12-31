#!/usr/bin/env python
# coding: utf-8

# In[6]:


# Qlearning implementation 

import gymnasium as gym
from collections import defaultdict
from torch.utils.tensorboard import SummaryWriter
env_name = "FrozenLake-v1"
gamma = 0.9
alpha = 0.2


class Agent:

    def __init__(self):

        self.env = gym.make(env_name)
        self.state,_ = self.env.reset()
        self.values = defaultdict(float) # Q table: (state, action) → value

    def choose_action(self,state):

        scores = []

        for action in range(4):
            scores.append(self.values[(state,action)])

        return scores.index(max(scores))


    def update_value(self,state,action,reward,next_state):

        scores = []

        for next_action in range(4):

            scores.append(self.values[(next_state,next_action)])

        best_next = max(scores)
        target = reward + gamma * best_next
        old = self.values[(state,action)]

        self.values[(state,action)] = (1-alpha) * old + alpha * target

    def play_random_episode(self):

        while True:

            action = self.env.action_space.sample()
            next_state,reward,terminated,truncated,_ = self.env.step(action)
            self.update_value(self.state,action,reward,next_state)

            if terminated or truncated:
                self.state,_ = self.env.reset()
                break
            else :
                self.state = next_state




# In[3]:


agent = Agent()

agent.values[(14, 0)] = 0.39
agent.values[(14, 1)] = 0.62
agent.values[(14, 2)] = 0.58
agent.values[(14, 3)] = 0.51

print(agent.choose_action(14))


# In[8]:


if __name__ == '__main__':

    test_game = 30
    round_no = 0
    test_env = gym.make(env_name)
    agent = Agent()
    writer = SummaryWriter(comment="-q-learning")

    while True:
        round_no +=1
        agent.play_random_episode()

        # 2. test on 30 games
        total = 0

        for i in range(test_game):
            state, _ = test_env.reset()

            while True:
                action = agent.choose_action(state)
                next_state, reward, done, truncated, _ = test_env.step(action)
                total += reward
                state = next_state

                if done or truncated:
                    break

        # 3. check the score
        score = total / test_game
        writer.add_scalar("score", score, round_no)
        print(round_no, round(score, 2))

        if score > 0.8:
            print("Solved!")
            break

    writer.close()


# In[ ]:




