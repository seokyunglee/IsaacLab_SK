# mdp/rewards.py

from __future__ import annotations

import torch
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

def calculate_regret_reward(env: ManagerBasedRLEnv) -> torch.Tensor:
    """
    최적의 서버 선택 대비 현재 선택으로 인해 발생하는 시간 손실(후회)을 계산하여
    음수 보상(페널티)으로 제공합니다.
    """
    # 1. 관측값에서 r, q 값 추출
    #    env.obs_buf는 (num_envs, 8) 크기의 텐서이며, ObservationsCfg에서 계산된 값입니다.
    r_values = env.obs_buf[:, 0:3]
    q_values = env.obs_buf[:, 3:6]

    # 2. 에이전트가 선택한 행동(action) 가져오기
    #    env.action_manager.action은 (num_envs, 1) 크기의 텐서입니다.
    #    .squeeze(-1)을 통해 마지막 차원을 제거하여 인덱싱에 사용하기 쉽게 만듭니다.
    action = env.action_manager.action.squeeze(-1)

    # 3. 보상 수식에 필요한 p_k (예상 완료 시간) 계산
    #    (이 값은 실제 시뮬레이션의 Job 처리 시간에 맞춰 조정해야 합니다)
    processing_time_per_job = 180.0  # Job 하나당 처리 시간 (초)
    # p_k = r + (q + 1) * 처리 시간  (새로운 Job이 큐에 막 추가된 상황을 가정)
    p_k = r_values + (q_values + 1) * processing_time_per_job

    # 4. 가장 빨리 끝낼 수 있는 서버의 예상 시간(min_p_k)과
    #    에이전트가 실제로 선택한 서버의 예상 시간(chosen_p_k)을 계산합니다.
    min_p_k, _ = torch.min(p_k, dim=1)

    #    torch.gather를 사용해 각 환경(row)에서 action이 지정하는 인덱스의 값을 뽑아냅니다.
    chosen_p_k = torch.gather(p_k, 1, action.unsqueeze(-1)).squeeze(-1)

    # 5. 최종 보상 계산: rt = min(p_k) - p_at
    #    최적의 선택을 하면 0, 차선의 선택을 하면 음수(-) 값이 나옵니다.
    reward = min_p_k - chosen_p_k

    return reward