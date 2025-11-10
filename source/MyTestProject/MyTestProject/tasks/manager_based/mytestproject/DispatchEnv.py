# dispatch_env.py

from __future__ import annotations

import torch

from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.envs.manager_based_rl_env_cfg import ManagerBasedRLEnvCfg

class DispatchEnv(ManagerBasedRLEnv):
    """
    디스패칭 문제를 위한 메인 RL 환경 클래스입니다.
    모든 상태 변수를 관리하고, 시뮬레이션 로직을 통합하는 허브 역할을 합니다.
    """

    def __init__(self, cfg: ManagerBasedRLEnvCfg):
        # ManagerBasedRLEnv의 기본 초기화 과정을 먼저 수행합니다.
        super().__init__(cfg)

        # -- mdp/resets.py 에서 사용할 '청사진' 변수 생성 --
        # 시뮬레이션 시작 시, 서버들의 초기 상태를 사진 찍어 저장합니다.
        self.initial_server_states = dict()
        for i in range(1, 4):
            server_name = f"server_{i}"
            # 0번 환경의 초기값을 모든 환경의 청사진으로 사용합니다.
            initial_time = self.scene[server_name].data.custom_data["remaining_time"][0].clone()
            self.initial_server_states[server_name] = {"remaining_time": initial_time}

        # -- mdp 파일들에서 공통으로 사용할 변수 생성 --
        # 완료된 Job의 개수를 저장할 텐서를 생성합니다. (512개 환경 모두 0으로 시작)
        self.completed_jobs_count = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)
        self.job_counters = torch.zeros(self.num_envs, device=self.device)
        self.newly_created_job_paths = ["" for _ in range(self.num_envs)]#경로 저장용 str

    def _reset_idx(self, env_ids: torch.Tensor):
        """리셋이 필요한 환경들의 타이머와 카운터를 초기화합니다."""
        super()._reset_idx(env_ids)
        if len(env_ids) > 0:
            self.job_creation_timer[env_ids] = 0.0
            self.jobs_created_count[env_ids] = 0

    def _step_impl(self, actions: torch.Tensor):
        """매 시뮬레이션 스텝마다 실행되는 메인 로직입니다."""
        # -- Job 생성 로직 --
        # 1. 아직 20개 미만으로 생성된 환경들만 추려냅니다.
        envs_to_check = self.jobs_created_count < 20
        
        # 2. 해당 환경들의 타이머를 1스텝만큼 증가시킵니다.
        self.job_creation_timer[envs_to_check] += self.dt
        
        # 3. 타이머가 60초를 넘긴 환경들을 찾습니다.
        envs_to_create_job = (self.job_creation_timer >= 60.0) & envs_to_check
        
        # 4. Job을 생성하고 타이머를 리셋합니다.
        if torch.any(envs_to_create_job):
            # Job을 생성해야 하는 환경들의 인덱스를 가져옵니다.
            indices = torch.where(envs_to_create_job)[0]
            self._create_new_jobs(indices)
            
            # 카운터를 1 증가시키고 타이머를 0으로 리셋합니다.
            self.jobs_created_count[indices] += 1
            self.job_creation_timer[indices] = 0.0

        # -- 나머지 로직 --
        # 기본 스텝 로직을 실행하여 관측, 보상 등을 계산합니다.
        return super()._step_impl(actions)
    
    def _create_new_jobs(self, env_ids: torch.Tensor):
        """지정된 환경들에 새로운 Job 프리즘을 생성합니다."""
        for env_index in env_ids:
            job_count = self.jobs_created_count[env_index].item()
            # 병렬 환경에서는 프리즘 경로가 겹치지 않도록 env_index를 추가해야 합니다.
            job_path = f"/World/Env{env_index}/Job{job_count}"
            self.newly_created_job_paths[env_index] = job_path # 경로 임시 저장

            omni.kit.commands.execute("CreateMeshPrimWithDefaultXform", prim_type="Cube", prim_path=job_path)