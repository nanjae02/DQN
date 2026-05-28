import numpy as np
import gymnasium as gym
from gymnasium import spaces

class JsspEnv(gym.Env):
    def __init__(self, machine, time):
        super(JsspEnv, self).__init__()
        self.machine = np.array(machine)
        self.time = np.array(time)
        
        self.job_size = len(machine)
        self.num_steps = len(machine)
        self.num_machines = len(np.unique(self.machine))
        
        self.max_possible_time = np.sum(self.time)
        self.max_proc_time = np.max(self.time)
        self.initial_mean_rpt = np.mean([np.sum(self.time[i]) for i in range(self.job_size)])
        
        # 상태 공간: 5차원
        obs_dim = 5 
        self.observation_space = spaces.Box(low=0.0, high=1.0, shape=(obs_dim,), dtype=np.float32)
        
        # 행동 공간을 작업 개수가 아닌 4개의 규칙(Rule)으로 변경
        self.action_space = spaces.Discrete(4)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.job_step = np.zeros(self.job_size, dtype=int)  
        self.machine_free_time = np.zeros(self.num_machines) 
        self.job_free_time = np.zeros(self.job_size)        
        self.machine_working_time = np.zeros(self.num_machines)
        self.makespan = 0
        
        return self.s_vector(), {}

    def step(self, rule_action): 
        """
        rule_action: DQN이 선택한 디스패칭 규칙 번호 (0: FIFO, 1: SPT, 2: LPT, 3: MWKR)
        """
        # 1. 현재 투입 가능한(완료되지 않은) 작업(Job) 목록 추출
        valid_jobs = [j for j in range(self.job_size) if self.job_step[j] < self.num_steps]

        # [논리 수정] 만약 남은 작업이 없다면 에피소드 강제 종료 (비정상 호출 방지)
        if not valid_jobs:
            return self.s_vector(), 0.0, True, False, {"makespan": self.makespan}

        # 2. 선택된 규칙(rule_action)에 따라 실제 투입할 작업(selected_job) 결정
        if rule_action == 0:   # FIFO
            selected_job = min(valid_jobs, key=lambda j: self.job_free_time[j])

        elif rule_action == 1: # SPT
            selected_job = min(valid_jobs, key=lambda j: self.time[j][self.job_step[j]])

        elif rule_action == 2: # LPT
            selected_job = max(valid_jobs, key=lambda j: self.time[j][self.job_step[j]])
            
        elif rule_action == 3: # MWKR
            selected_job = max(valid_jobs, key=lambda j: sum(self.time[j][self.job_step[j]:]))

        else:
            raise ValueError("잘못된 규칙 번호가 입력되었습니다.")

        # 3. 이하 로직은 선택된 'selected_job'을 바탕으로 스케줄링 타임라인 계산 (기존과 동일)
        step_idx = self.job_step[selected_job]
        target_machine = self.machine[selected_job][step_idx] 
        duration = self.time[selected_job][step_idx] 

        old_machine_time = self.machine_free_time[target_machine] 
        start_time = max(old_machine_time, self.job_free_time[selected_job])
        end_time = start_time + duration
        old_makespan = self.makespan

        # 상태 업데이트
        self.machine_free_time[target_machine] = end_time
        self.job_free_time[selected_job] = end_time
        self.job_step[selected_job] += 1
        
        self.machine_working_time[target_machine] += duration
        self.makespan = max(self.machine_free_time)

        # 4. 보상 계산 
        idle_time = start_time - old_machine_time
        makespan_increase = self.makespan - old_makespan
        reward = - (idle_time + makespan_increase) / self.max_proc_time

        # 종료 조건 판단
        terminated = bool(np.all(self.job_step >= self.num_steps)) 
        if terminated:
            reward += 1.0 

        return self.s_vector(), float(reward), terminated, False, {"makespan": self.makespan}

    def s_vector(self): 
        # (이전 답변의 5차원 상태 계산 코드와 동일하므로 생략하지 않고 모두 적어두었습니다만, 
        #  길이를 위해 핵심 변환 로직만 유지했습니다.)
        current_time = self.makespan
        
        if current_time == 0:
            u_ave, u_std = 0.0, 0.0
        else:
            utilizations = self.machine_working_time / current_time
            u_ave, u_std = np.mean(utilizations), np.std(utilizations)
            
        remaining_times = np.array([np.sum(self.time[i][self.job_step[i]:]) for i in range(self.job_size)])
        rpt_ave = np.mean(remaining_times) / self.initial_mean_rpt
        rpt_std = np.std(remaining_times) / self.initial_mean_rpt
        
        completion_rate = np.sum(self.job_step) / (self.job_size * self.num_steps)
        
        return np.array([u_ave, u_std, rpt_ave, rpt_std, completion_rate], dtype=np.float32)