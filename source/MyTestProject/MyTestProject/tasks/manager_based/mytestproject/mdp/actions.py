# mdp/actions.py
import torch
from isaaclab.managers import ActionTerm

from pxr import Sdf
from isaaclab.envs import ManagerBasedRLEnv
import gymnasium.spaces as spaces
import numpy as np
'''
def apply_server_choice(env: ManagerBasedRLEnv, action: torch.Tensor):
    """환경이 방금 생성한 Job에 에이전트의 결정(route)을 적용합니다."""
    for env_index, server_id_tensor in enumerate(action):
        #  env_index에 해당하는 환경이 이번 스텝에 Job을 생성했는지 확인합니다.
        job_path = env.newly_created_job_paths[env_index]
        if job_path: # Job이 생성되었다면 경로가 저장되어 있을 것
            job_prim = env.sim.stage.GetPrimAtPath(job_path)
            if job_prim:
                server_id = server_id_tensor.item()
                route_attr = job_prim.CreateAttribute("route", Sdf.ValueTypeNames.String)
                route_attr.Set(str(server_id + 1))
            
            # 속성을 적용했으니 임시 경로를 다시 비웁니다.
            env.newly_created_job_paths[env_index] = ""
'''
def apply_server_choice(env: ManagerBasedRLEnv, choice: torch.Tensor):
    """
    환경이 방금 생성한 Job에 에이전트의 route(서버 선택)를 적용.
    choice: (num_envs,) int64 (0/1/2)
    env.newly_created_job_paths: 각 env별 방금 생성된 job USD 경로 문자열이나 빈 문자열("").
    """
    if choice.dtype != torch.long:
        choice = choice.to(torch.long)

    # env에 필요한 필드가 없을 수도 있으므로 안전하게 꺼냄
    job_paths = getattr(env, "newly_created_job_paths", None)
    if job_paths is None:
        return

    num_envs = choice.shape[0]
    for env_index in range(num_envs):
        path = job_paths[env_index]
        if not path:
            continue

        prim = env.sim.stage.GetPrimAtPath(path)
        if not (prim and prim.IsValid()):
            # 무효 prim이면 경로 초기화만 하고 계속
            job_paths[env_index] = ""
            continue

        server_id = int(choice[env_index].item())
        # USD 속성 "route": 문자열 "1".."3" 로 저장 (네 기존 로직 유지: 0-based → +1)
        route_attr = prim.CreateAttribute("route", Sdf.ValueTypeNames.String)
        route_attr.Set(str(server_id + 1))

        # 1회용 경로 초기화
        job_paths[env_index] = ""
def _quantize_choice(actions: torch.Tensor, num_choices: int = 3) -> torch.Tensor:
    """
    Box(float32) 행동을 이산 인덱스(0..num_choices-1)로 변환.
    입력 shape: (num_envs, term_dim)
      - term_dim == 1: [-1,1] 구간을 3개 버킷 → 0/1/2
      - term_dim == 3: argmax → 0/1/2
    """
    if actions.ndim != 2:
        raise ValueError(f"[DispatchAction] actions must be 2D, got {actions.shape}")

    if actions.shape[1] == 1:
        # [-1,1] → {0,1,2} 버킷팅
        idx = ((actions[:, 0].clamp(-1.0, 1.0) + 1.0) * 1.5).round()
        idx = idx.clamp(0, num_choices - 1)
        return idx.to(torch.long)  # int64
    elif actions.shape[1] == 3:
        return torch.argmax(actions, dim=1).to(torch.long)  # int64
    else:
        raise ValueError(f"[DispatchAction] Unsupported term_dim={actions.shape[1]} (expected 1 or 3)")
    
# --------- 필수 추상 메서드 구현 ---------
class DispatchAction(ActionTerm):
    """
    Manager-based ActionTerm 구현:
      - cfg.space(dict 또는 spaces.Box)를 받아 term 차원 계산
      - process_actions: Box(float32) → 이산 인덱스(0/1/2)
      - apply_actions:  env에 선택 적용
      - raw_actions / processed_actions: 상태 반환
    """
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        # cfg.space가 dict면 여기서 실제 Box로 변환(Hydra-safe)
        sp = getattr(cfg, "space", None)
        if isinstance(sp, dict):
            dtype = np.float32 if "32" in str(sp.get("dtype", "float32")).lower() else np.float64
            low = float(sp.get("low", -1.0))
            high = float(sp.get("high", 1.0))
            shape = tuple(sp.get("shape", [1]))
            cfg.space = spaces.Box(low=low, high=high, shape=shape, dtype=dtype)

        # term 차원(= 이 텀에 할당된 행동 벡터 길이)
        if hasattr(cfg, "space") and isinstance(cfg.space, spaces.Box):
            self._term_dim = int(np.prod(cfg.space.shape))
        else:
            self._term_dim = 1  # fallback

        self._num_choices = 3
        self._raw = None              
        self._processed = None        

   
    @property
    def action_dim(self) -> int:
        return self._term_dim

    # --- 필수: process_actions ---
    def process_actions(self, actions: torch.Tensor) -> None:
        self._raw = actions
        self._processed = _quantize_choice(actions, num_choices=self._num_choices)

    # --- 필수: apply_actions ---
    def apply_actions(self) -> None:
        if self._processed is not None:
            apply_server_choice(self._env, self._processed)

    # --- 필수: raw_actions / processed_actions ---
    @property
    def raw_actions(self) -> torch.Tensor:
        return self._raw

    @property
    def processed_actions(self) -> torch.Tensor:
        return self._processed