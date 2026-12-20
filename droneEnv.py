#!/usr/bin/env python
# coding: utf-8

# In[43]:


#custom envirnonment for RL using Gymnasium library
import gymnasium as gym
from gymnasium import spaces
import numpy as np
class DroneLandEnv(gym.Env):

    def __init__(self,size=10,max_steps=100,unsafe_prob = 0.5):

        self.size = size
        self.max_steps = max_steps
        self.action_space = spaces.Discrete(6)
        self.unsafe_prob = unsafe_prob
        self.observational_space = spaces.Box(
            low=0,
            high=size - 1,
            shape=(size * size + 6,),
            dtype=np.float32,
        )

    def get_observation(self):

        map_part = self.map.flatten()
        drone_part = np.array(self.drone_pos)
        dest_part = np.array(self.drone_dest)

        obs = np.concatenate([map_part,drone_part,dest_part])
        return obs.astype(np.float32)


    def reset(self,seed=None,options=None):
        super().reset(seed=42)

        #random map

        random_numbers  = self.np_random.random((self.size,self.size))
        self.map = (random_numbers >= self.unsafe_prob).astype(np.float32)

        # drone position and destination

        rows = int(self.np_random.integers(0,self.size))
        cols  = int(self.np_random.integers(0,self.size))

        self.drone_pos = (rows,cols)

        #drone destination

        self.drone_dest = self.drone_pos

        while self.drone_dest == self.drone_pos:
            rows = int(self.np_random.integers(0,self.size))
            cols  = int(self.np_random.integers(0,self.size))
            self.drone_dest = (rows,cols)

         # start the clock
        self.steps = 0

        obs = self.get_observation()
        info = {}
        return obs, info


    def step(self,action):

        reward = -0.1
        terminated = False
        truncated = False

        self.steps +=1

        # current drone position
        row, col = self.drone_pos

        # TODO 9: move
        if action == 0:
            row -= 1
        if action == 1:
            row += 1
        if action == 2:
            col += 1
        if action == 3:
            col -= 1

        # stay inside the map
        row = max(0, min(row, self.size - 1))
        col = max(0, min(col, self.size - 1))

        self.drone_pos = (row, col)

        # TODO 10: land
        if action == 4:
            terminated = True

            if self.map[row, col] == 1:
                distance = abs(row - self.dest_pos[0]) + abs(col - self.dest_pos[1])

                if distance == 0:
                    reward = 10.0
                else:
                    reward = 10.0 - 0.5 * distance
            else:
                reward = -10.0

        # TODO 11: time limit
        if self.steps >= self.max_steps and not terminated:
            truncated = True

        obs = self.get_observation()
        info = {}

        return obs, reward, terminated, truncated, info

    def render():
        pass
        













# In[44]:


env = DroneLandEnv()
env.reset(seed=42)
print(env.map)
print(env.drone_pos)
print(env.drone_dest)


# In[45]:


obs,_ =env.reset()
print(obs)


# In[46]:


choice = np.random.randint(0,6)
total = 0
obs,r,te,tr,info = env.step(choice)
total += r
print(total)


# In[47]:


names = {0: "N", 1: "S", 2: "E", 3: "W", 4: "LAND"}

env.reset(seed=42)
total = 0
for a in [1, 3, 3, 3, 4]:          # S, W, W, W, LAND
    obs, r, te, tr, info = env.step(a)
    total = total + r
    print(names[a], env.drone_pos, r, te, tr)
print("total", round(total, 2))


# In[ ]:




