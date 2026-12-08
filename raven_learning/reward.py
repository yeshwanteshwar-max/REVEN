"""Configurable navigation reward; hard safety violations dominate."""
from dataclasses import dataclass
from typing import Any

@dataclass(frozen=True)
class RewardWeights:
    progress: float=1.0; collision: float=100.0; obstacle_proximity: float=2.0; leave_drivable_area: float=50.0
    unnecessary_stop: float=.5; path_deviation: float=2.0; steering_oscillation: float=1.0; acceleration: float=.5
    jerk: float=.5; localization_uncertainty: float=1.0; unsafe_action: float=100.0; human_intervention: float=100.0; goal_reached: float=10.0
    @classmethod
    def from_mapping(cls,value:dict[str,Any]):
        weights=cls(**{k:float(v) for k,v in value.items()})
        if any(getattr(weights,n)<0 for n in weights.__dataclass_fields__): raise ValueError("reward weights must be non-negative")
        return weights

def calculate_reward(metrics:dict[str,float|bool],weights:RewardWeights)->float:
    costs=("obstacle_proximity","path_deviation","steering_oscillation","acceleration","jerk","localization_uncertainty")
    reward=weights.progress*float(metrics.get("progress_m",0))+weights.goal_reached*bool(metrics.get("goal_reached",False))
    reward-=sum(getattr(weights,k)*max(0.,float(metrics.get(k,0))) for k in costs)
    reward-=weights.collision*bool(metrics.get("collision",False))+weights.leave_drivable_area*bool(metrics.get("left_drivable_area",False))
    reward-=weights.unnecessary_stop*bool(metrics.get("unnecessary_stop",False))+weights.unsafe_action*bool(metrics.get("unsafe_action",False))+weights.human_intervention*bool(metrics.get("human_intervention",False))
    return float(reward)
