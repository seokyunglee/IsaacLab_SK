# mdp/terminations.py

from __future__ import annotations

import torch
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

def check_all_jobs_completed(env: ManagerBasedRLEnv) -> torch.Tensor:
    """
    완료된 Job의 개수가 목표치(20개)에 도달했는지 확인합니다.
    """
    # 나중에 메인 env 클래스에 추가할 'completed_jobs_count' 변수를 사용합니다.
    # 목표 Job 개수 또한 env 설정에서 가져오는 것이 좋습니다.
    target_jobs = 20
    
    # 완료된 Job 개수가 목표치 이상이면 True를 반환합니다.
    dones = env.completed_jobs_count >= target_jobs
    
    return dones

def time_out(env: ManagerBasedRLEnv) -> torch.Tensor:
    """
    에피소드 최대 허용 시간(episode_length_s)을 초과했는지 확인합니다.
    이것은 Isaac Lab에서 기본으로 제공하는 기능과 연결됩니다.
    """
    # env.episode_length_buf는 각 환경이 시작된 후 얼마나 지났는지를 나타냅니다.
    # env.max_episode_length는 episode_length_s 설정값입니다.
    dones = env.episode_length_buf >= env.max_episode_length
    return dones