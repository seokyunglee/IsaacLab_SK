# mdp/resets.py

from __future__ import annotations
import torch
from typing import TYPE_CHECKING

# 씬을 직접 조작하기 위해 omni.kit.commands를 import 합니다.
import omni.kit.commands
from pxr import Usd

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

def reset_to_initial_state(env: ManagerBasedRLEnv, env_ids: torch.Tensor):
    """
    지정된 ID의 환경들을 깨끗한 초기 상태로 되돌립니다.
    이전 에피소드에서 생성된 모든 'Job' 프리즘을 삭제합니다.
    """
    
    # 1. 서버 프리즘들의 속성을 '청사진' 값으로 덮어쓰기
    # ---------------------------------------------------------
    for i in range(1, 4):
        server = env.scene[f"server_{i}"]
        initial_time = env.initial_server_states[f"server_{i}"]["remaining_time"]
        server.data.custom_data["remaining_time"][env_ids] = initial_time

    # 2. 메인 환경 클래스에 정의된 카운터 변수 초기화
    # ----------------------------------------------------
    if hasattr(env, "completed_jobs_count"):
        env.completed_jobs_count[env_ids] = 0

    # 3. 이전 에피소드에서 동적으로 생성된 'Job' 프리즘들 삭제
    # ---------------------------------------------------------
    # 'env_ids'에 리셋이 필요한 환경이 하나라도 있을 경우에만 실행합니다.
    if len(env_ids) > 0:
        # 현재 Usd Stage(메모리 위의 씬)에 접근합니다.
        stage: Usd.Stage = env.sim.stage

        # 삭제할 프리즘들의 경로를 담을 리스트를 생성합니다.
        prims_to_delete = []

        # '/World' 경로 아래의 모든 프리즘을 순회하면서
        for prim in stage.GetPrimAtPath("/World").GetAllChildren():
            # 이름이 'Job'으로 시작하는 프리즘을 찾습니다.
            if prim.GetName().startswith("Job"):
                prims_to_delete.append(str(prim.GetPath()))

        # 삭제할 프리즘이 하나라도 있다면, DeletePrims 명령을 실행합니다.
        if len(prims_to_delete) > 0:
            omni.kit.commands.execute(
                "DeletePrims",
                paths=prims_to_delete,
            )