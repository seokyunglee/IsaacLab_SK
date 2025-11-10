# mdp/observations.py

from __future__ import annotations

import torch
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

def get_all_states(env: ManagerBasedRLEnv) -> torch.Tensor:
    """
    3개 서버의 상태(r, q)와 전역 상태(c, t)를 포함하는 8차원 관측 벡터를 계산합니다.
    """
    # 1. 서버 프리즘에서 r, q 값 읽기
    #    env.scene["server_1"] 와 같은 방식으로 씬에 정의된 프리즘에 접근합니다.
    #    .data.custom_data["attribute_name"] 를 통해 커스텀 속성을 읽습니다.
    server1_rem_time = env.scene["scene"]["Server1"].data.custom_data["remaining_time"]
    server2_rem_time = env.scene["scene"]["Server2"].data.custom_data["remaining_time"]
    server3_rem_time = env.scene["scene"]["Server3"].data.custom_data["remaining_time"]

    # 'queue'는 문자열 배열이므로, 길이를 세어서 큐의 크기를 구합니다.
    server1_q_len = env.scene["scene"]["Server1"].data.custom_data["queue"].shape[1]
    server2_q_len = env.scene["scene"]["Server2"].data.custom_data["queue"].shape[1]
    server3_q_len = env.scene["scene"]["Server3"].data.custom_data["queue"].shape[1]

    # 2. 메인 환경 클래스에 저장된 카운터 및 시간 값 가져오기
    #    이 변수들은 나중에 메인 env 클래스에 torch.Tensor 형태로 추가해야 합니다.
    completed_jobs_count = env.completed_jobs_count
    simulation_time = env.sim_time

    # 3. 모든 값을 하나의 (num_envs, 8) 크기의 텐서로 합치기
    #    torch.stack을 사용하여 각 텐서를 열(column)로 쌓습니다.
    obs_tensor = torch.stack(
        [
            server1_rem_time,
            server2_rem_time,
            server3_rem_time,
            server1_q_len.to(torch.float32), # 타입 일치를 위해 float으로 변환
            server2_q_len.to(torch.float32),
            server3_q_len.to(torch.float32),
            completed_jobs_count,
            simulation_time,
        ],
        dim=1,
    )

    return obs_tensor