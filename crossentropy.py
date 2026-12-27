#!/usr/bin/env python
# coding: utf-8

# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[1]:


import torch
import torch.nn as nn
import gymnasium as gym
import numpy as np

obs_size = 4
hidden_size = 128
n_action = 2

class NeuralNet(nn.Module):

    def __init__(self,obs_size,hidden_size,n_action):
        super().__init__()
        self.obs_size = obs_size
        self.hidden_size = hidden_size
        self.n_action = n_action

        self.network = nn.Sequential(
            nn.Linear(self.obs_size,self.hidden_size),
            nn.ReLU(),
            nn.Linear(self.hidden_size,self.n_action)
        )

    def forward(self,x):
        return self.network(x)

def choose_action(net,obs):

    obs_t = torch.tensor(obs,dtype=torch.float32)

    with torch.no_grad():
        scores = net(obs_t)
        prob = torch.softmax(scores,dim=0)
    return torch.multinomial(prob, 1).item()


def play_game(env,net):

    states = []
    actions = []
    total_reward = 0.0

    obs,_ = env.reset()

    while True:

        action = choose_action(net,obs)
        states.append(obs)
        actions.append(action)
        obs,reward,terminated,truncated,_ = env.step(action)
        total_reward += float(reward)
        if terminated or truncated:
            break
    return total_reward,states,actions

def keep_best(games, percentile):
    rewards = [game[0] for game in games]
    cutoff = np.percentile(rewards, percentile)

    best_states = []
    best_actions = []

    for total_reward, states, actions in games:
        if total_reward >= cutoff:
            best_states.extend(states)
            best_actions.extend(actions)

    x = torch.tensor(np.array(best_states), dtype=torch.float32)
    y = torch.tensor(best_actions, dtype=torch.long)
    return x, y, cutoff, np.mean(rewards)


def train_step(net, optimizer, loss_fn, x, y):
    scores = net(x)
    loss = loss_fn(scores, y)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    return loss.item()







# In[3]:


obs = [0.02, 0.15, -0.05, -0.10]
net = NeuralNet(obs_size,hidden_size,n_action)
print(net)
print(net.obs_size)

print(choose_action(net,obs))


# In[4]:


#train part

env = gym.make("CartPole-v1")
net = NeuralNet(obs_size, hidden_size, n_action)
loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(net.parameters(), lr=0.01)
mean_list = []
cutoff_list = []
loss_list = []
for i in range(200):
    games = [play_game(env, net) for _ in range(20)]     # play
    x, y, cutoff, mean_reward = keep_best(games, 70)     # keep
    loss = train_step(net, optimizer, loss_fn, x, y)     # copy
    mean_list.append(mean_reward)
    cutoff_list.append(cutoff)
    loss_list.append(loss)
    print(f"round {i+1}: reward_mean={mean_reward:.1f}  cutoff={cutoff:.1f}  loss={loss:.3f}")

    if mean_reward > 475:
        print("Solved!")
        break
torch.save(net.state_dict(),'cartpole.pt')
print('Model Saved')
env.close()


# In[5]:


import matplotlib.pyplot as plt
rounds = range(1, len(mean_list) + 1)

plt.figure(figsize=(10, 4))

plt.subplot(1, 2, 1)                 # left graph
plt.plot(rounds, mean_list, label="mean reward")
plt.plot(rounds, cutoff_list, "--", label="cutoff")
plt.axhline(475, color="gray", linestyle=":", label="solved (475)")
plt.xlabel("round")
plt.ylabel("reward")
plt.legend()

plt.subplot(1, 2, 2)                 # right graph
plt.plot(rounds, loss_list, color="red")
plt.xlabel("round")
plt.ylabel("loss")

plt.tight_layout()
plt.savefig("training.png")          # save as a picture
plt.show()                           # open the window


# In[8]:


from IPython.display import Video

trained_net = NeuralNet(obs_size,hidden_size,n_action)
trained_net.load_state_dict(torch.load("cartpole.pt"))

#game with camera on it

video_env = gym.make("CartPole-v1",render_mode="rgb_array")
video_env = gym.wrappers.RecordVideo(video_env,video_folder="cartvideo",name_prefix="trained")
total_reward, _, _ = play_game(video_env, net)
video_env.close()
print("video reward:", total_reward)

# 4. show it
Video("video/trained-episode-0.mp4", embed=True)


# In[6]:





# In[ ]:





# In[ ]:





# In[ ]:




