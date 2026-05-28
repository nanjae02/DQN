import matplotlib.pyplot as plt
plt.rcParams['font.family'] ='Malgun Gothic'
plt.rcParams['axes.unicode_minus'] =False
import sys  
import io
sys.stdout = io.TextIOWrapper(sys.stdout.detach(), encoding='utf-8')
sys.stderr = io.TextIOWrapper(sys.stderr.detach(), encoding='utf-8')

import torch
import torch.nn as nn
import torch.optim as optim
import random
import torch.nn.functional as F

from Env import JsspEnv
from DQN import DQN, ReplayMemory, Transition 
from data import machine, time
import numpy as np

device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
env = JsspEnv(machine, time)

# 행동 공간을 '4'로 고정 (FIFO, SPT, LPT, MWKR)
n_actions = 4

# Policy Net과 Target Net 두 개 생성
policy_net = DQN(env.observation_space.shape[0], n_actions).to(device)
target_net = DQN(env.observation_space.shape[0], n_actions).to(device)

target_net.load_state_dict(policy_net.state_dict()) # 가중치 복사
target_net.eval() # Target Net은 학습하지 않음

memory = ReplayMemory(10000)
optimizer = optim.Adam(policy_net.parameters(), lr= 0.00025)



# 하이퍼파라미터
episodes = 2000
batch_size = 32
gamma = 0.99
min_gamma = 0.8
gamma_decay = 0.99
target_update = 10
steps_done = 0

# Epsilon
eps = 0.9
eps_end = 0.05
eps_decay =  0.95
eps_update = 10


# 그래프 출력 리스트
history_rewards = []
history_makespans = []
history_loss = []
best_makespan = float('inf')

for e in range(episodes):
    state, _ = env.reset()
    state = torch.tensor(state, dtype=torch.float32).unsqueeze(0).to(device)
    done = False
    
    ep_reward = 0 
    ep_loss = 0.0 
    update_count = 0
    
    while not done:
        steps_done += 1

        #  Epsilon-Greedy로 '규칙(Rule)' 선택 (0, 1, 2, 3 중 하나)
        if random.random() > eps:
            with torch.no_grad():
                rule_action = policy_net(state).max(1)[1].view(1, 1) # 모델이 고른 규칙
    
        else:
            rule_action = torch.tensor([[random.randrange(n_actions)]], device=device, dtype=torch.long) # 무작위 규칙
            

        # 환경에는 job_id를 넣어서 상호작용
        next_state, reward, terminated, truncated, info = env.step(rule_action)
        
        # 텐서 변환
        next_state_ = torch.tensor(next_state, dtype=torch.float32).unsqueeze(0).to(device)
        Reward = torch.tensor([reward], dtype=torch.float32).to(device)
        done_flag = terminated or truncated
        done_tensor = torch.tensor([float(done_flag)], dtype=torch.float32).to(device)
        
        # 리플레이 메모리에 rule_action 저장
        memory.push(state, rule_action, Reward, next_state_, done_tensor)
        
        state = next_state_
        ep_reward += reward
        
        if done_flag:
            done = True
            current_makespan = info["makespan"]
            history_rewards.append(ep_reward)
            history_makespans.append(current_makespan) 

            if update_count > 0:
                history_loss.append(ep_loss / update_count)
            else:
                history_loss.append(0.0)
                
            if current_makespan < best_makespan:
                best_makespan = current_makespan
                torch.save(policy_net.state_dict(), "best_dqn.pth")
                print(f"=== BEST Makespan 갱신 : {best_makespan} ===\n")
        
        # === 신경망 학습  ===  
        if len(memory) > batch_size:
            transitions = memory.sample(batch_size)
            batch = Transition(*zip(*transitions))
            
            state_batch = torch.cat(batch.s)
            action_batch = torch.cat(batch.a) # 여기에 rule_action이 모임
            reward_batch = torch.cat(batch.r)
            next_state_batch = torch.cat(batch.s_)
            done_batch = torch.cat(batch.done)
            
            state_action_values = policy_net(state_batch).gather(1, action_batch)
            
            with torch.no_grad():
                next_state_values = target_net(next_state_batch).max(1)[0]
                expected_state_action_values = reward_batch + (gamma * next_state_values * (1 - done_batch))
            
            loss = nn.HuberLoss()(state_action_values, expected_state_action_values.unsqueeze(1))
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_value_(policy_net.parameters(), 100)
            optimizer.step()
            
            ep_loss += loss.item()
            update_count += 1


    # 에피소드 종료 후 Epsilon, Gamma 업데이트
    if e % eps_update == 0: 
        eps = max(eps_end, eps * eps_decay)
        gamma = max(min_gamma, gamma * gamma_decay) 

    if e % target_update == 0:
        target_net.load_state_dict(policy_net.state_dict())
        
    print(f"Episode: {e}/{episodes} | Reward: {ep_reward:.1f} | Makespan: {info['makespan']} | Epsilon: {eps:.3f}", flush=True)

print("학습 종료")
print(f"최종 최소 Makespan: {best_makespan}")


# =================== 그래프 =======================
def moving_average(data, window_size=50):
    if len(data) < window_size:
        return data
    return np.convolve(data, np.ones(window_size)/window_size, mode='valid')

window = 50 # 50 에피소드 평균선

# 1. 누적 보상 그래프
plt.figure(figsize=(6, 4))
plt.plot(history_rewards, label='Raw Reward', color='blue', alpha=0.2) # 원본은 연하게
if len(history_rewards) >= window:
    plt.plot(range(window-1, len(history_rewards)), moving_average(history_rewards, window), label='Trend (MA)', color='blue', linewidth=2)
plt.title(f'찾은 best값 : {best_makespan}', fontsize=15, fontweight='bold')
plt.xlabel('에피소드 (Episode)', fontsize=15, fontweight='bold')
plt.ylabel('총 보상', fontsize=15, fontweight='bold')
plt.grid(True)
plt.legend()
plt.show()

# 2. Makespan 그래프
plt.figure(figsize=(6, 4))
plt.plot(history_makespans, label='Raw Makespan', color='red', alpha=0.2)
if len(history_makespans) >= window:
    plt.plot(range(window-1, len(history_makespans)), moving_average(history_makespans, window), label='Trend (MA)', color='red', linewidth=2)
plt.title('학습 진행에 따른 Makespan', fontsize=15, fontweight='bold')
plt.xlabel('에피소드 (Episode)', fontsize=15, fontweight='bold')
plt.ylabel('Makespan', fontsize=15, fontweight='bold')
plt.grid(True)
plt.legend()
plt.show()

# 3. 평균 Loss 그래프
plt.figure(figsize=(6, 4))
plt.plot(history_loss, label='Raw Loss', color='green', alpha=0.2)
if len(history_loss) >= window:
    plt.plot(range(window-1, len(history_loss)), moving_average(history_loss, window), label='Trend (MA)', color='green', linewidth=2)
plt.title('학습 진행에 따른 평균 Loss', fontsize=15, fontweight='bold')
plt.xlabel('Episode', fontsize=15, fontweight='bold')
plt.ylabel('Huber Loss', fontsize=15, fontweight='bold')
plt.grid(True)
plt.legend()
plt.show()