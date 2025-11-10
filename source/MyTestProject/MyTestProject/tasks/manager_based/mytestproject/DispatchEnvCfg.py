import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import EventTermCfg as EventTerm 
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.managers import ActionTermCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.utils import configclass
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.assets import XFormPrimCfg

import numpy as np
from . import mdp 
import gymnasium.spaces as spaces


@configclass
class DispatchSceneCfg(InteractiveSceneCfg):
    """Configuration for the dispatching scene."""

    scene = AssetBaseCfg(
        prim_path="/World",
        # 실제 씬을 생성하는 방법을 'spawn' 안에 지정합니다.
        spawn=sim_utils.UsdFileCfg(
            usd_path="C:/MyTestProject/source/TEST.usda"
        )
    )
    server_1 = XFormPrimCfg(prim_path="/World/Server1", spawn=None)
    server_2 = XFormPrimCfg(prim_path="/World/Server2", spawn=None)
    server_3 = XFormPrimCfg(prim_path="/World/Server3", spawn=None)
    

##
# MDP 
##

@configclass
class ObservationsCfg:
    @configclass
    class Policy(ObsGroup):           # ✅ 그룹
        all_states = ObsTerm(func= mdp.get_all_states)  # ✅ 텀(여러 개 가능)

        def __post_init__(self):
            self.concatenate_terms = True  # 텀들을 한 벡터로 합칠 때

    policy: Policy = Policy()        # ✅ 그룹 인스턴스를 배치


@configclass
class ActionsCfg:
    server_choice: ActionTermCfg = ActionTermCfg(
        class_type=mdp.actions.DispatchAction,   # ✅ 어떤 텀을 쓸지만 명시
        asset_name="scene",          # ✅ 어디에 적용할지(엔티티 이름)
    )

@configclass
class RewardsCfg:
    """Reward terms for the MDP."""
    #  단일 보상 함수: 후회(regret) 기반 보상
    regret = RewTerm(func=mdp.calculate_regret_reward, weight=1.0)

@configclass
class TerminationsCfg:
    """Termination terms for the MDP."""
    #  단일 종료 조건: 20개 Job 완료
    all_jobs_complete = DoneTerm(func=mdp.check_all_jobs_completed)

    # 시간 초과 (안전장치)
    time_out = DoneTerm(func=mdp.time_out, time_out=True)

@configclass
class EventCfg: #  이 클래스를 새로 추가합니다.
    """에피소드가 리셋될 때 호출될 이벤트들을 정의합니다."""
    # 'on_reset'은 리셋될 때마다 이 함수를 실행하라는 의미입니다.
    reset_all_states = EventTerm(
        func=mdp.reset_to_initial_state, 
        mode="on_reset"
    )

##
# Environment configuration
##

@configclass
class DispatchEnvCfg(ManagerBasedRLEnvCfg):
    """RL-based environment for the dispatching problem."""
    # 씬 설정
    scene: DispatchSceneCfg = DispatchSceneCfg(num_envs=512, env_spacing=2.0)
    # 기본 MDP 설정
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    events: EventCfg = EventCfg()

    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    
    def __post_init__(self):
        """Post-initialization."""
        # 에피소드 길이 (초 단위)
        self.episode_length_s = 4000.0
        # RL 에이전트의 의사결정 주기
        self.decimation = 1
        # 뷰어 설정
        self.viewer.eye = (15.0, 15.0, 10.0)
        self.viewer.lookat = (0.0, 0.0, 0.0)