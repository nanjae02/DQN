import torch.nn as nn
import torch.nn.functional as F
import random
from collections import namedtuple, deque

# Replay memory
Transition = namedtuple('Transition', ('s', 'a', 'r', 's_', 'done'))

class ReplayMemory(object):
    def __init__(self, capacity):
        self.memory = deque([], maxlen=capacity)

    def push(self, *args):
        """transition 저장"""
        self.memory.append(Transition(*args))

    def sample(self, batch_size):
        return random.sample(self.memory, batch_size)

    def __len__(self):
        return len(self.memory)


# 신경망 (입출력 크기 변경 유연성 유지)
class DQN(nn.Module):
    def __init__(self, n_observations, n_actions):
        super(DQN, self).__init__()
    
        self.layer1 = nn.Linear(n_observations, 128)
        self.layer2 = nn.Linear(128 , 256)
        self.layer3 = nn.Linear(256 , 128)
        self.layer4 = nn.Linear(128, n_actions)

    def forward(self, x):
        x = F.relu(self.layer1(x))
        x = F.relu(self.layer2(x))
        x = F.relu(self.layer3(x))
        return self.layer4(x) 