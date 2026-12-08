"""Versioned policy lifecycle with explicit promotion and rollback."""
from dataclasses import dataclass,field
from enum import Enum
from typing import Any

class PolicyState(str,Enum):
    ACTIVE="ACTIVE"; CANDIDATE="CANDIDATE"; EVALUATING="EVALUATING"; APPROVED="APPROVED"; REJECTED="REJECTED"; ROLLED_BACK="ROLLED_BACK"

@dataclass
class PolicyRecord:
    version:str
    artifact:str
    state:PolicyState
    metrics:dict[str,Any]=field(default_factory=dict)
    rejection_reasons:list[str]=field(default_factory=list)

class PolicyManager:
    def __init__(self,baseline_version:str,baseline_artifact:str):
        self.active_version=baseline_version; self.records={baseline_version:PolicyRecord(baseline_version,baseline_artifact,PolicyState.ACTIVE)}; self.previous_active=None
    def register_candidate(self,version:str,artifact:str):
        if version in self.records: raise ValueError(f"Policy version already exists: {version}")
        self.records[version]=PolicyRecord(version,artifact,PolicyState.CANDIDATE)
    def evaluate(self,version:str,candidate:dict[str,float],baseline:dict[str,float],criteria:dict[str,float])->PolicyRecord:
        rec=self._record(version)
        if rec.state not in {PolicyState.CANDIDATE,PolicyState.EVALUATING}: raise ValueError("only a candidate can be evaluated")
        rec.state=PolicyState.EVALUATING; rec.metrics=dict(candidate); reasons=[]
        for key in ("emergency_stop_test_passed","dropout_test_passed","collision_test_passed"):
            if not bool(candidate.get(key,False)): reasons.append(f"{key}_failed")
        if candidate.get("collision_rate",float("inf"))>baseline.get("collision_rate",0): reasons.append("collision_rate_regressed")
        if candidate.get("success_rate",0)<baseline.get("success_rate",0): reasons.append("success_rate_regressed")
        if candidate.get("success_rate",0)<criteria.get("minimum_success_rate",0): reasons.append("success_rate_below_minimum")
        if candidate.get("mean_path_deviation_m",float("inf"))>criteria.get("maximum_path_deviation_m",float("inf")): reasons.append("path_deviation_above_limit")
        if candidate.get("goal_completion_rate",0)<criteria.get("minimum_goal_completion_rate",0): reasons.append("goal_completion_below_minimum")
        rec.rejection_reasons=reasons; rec.state=PolicyState.REJECTED if reasons else PolicyState.APPROVED; return rec
    def promote(self,version:str,*,explicit_approval:bool=False):
        rec=self._record(version)
        if rec.state!=PolicyState.APPROVED or not explicit_approval: raise PermissionError("promotion requires a passing evaluation and explicit approval")
        self.previous_active=self.active_version; self.records[self.active_version].state=PolicyState.ROLLED_BACK; rec.state=PolicyState.ACTIVE; self.active_version=version
    def rollback(self)->str:
        if self.previous_active is None: raise RuntimeError("No previous active policy is available")
        self.records[self.active_version].state=PolicyState.ROLLED_BACK; self.records[self.previous_active].state=PolicyState.ACTIVE
        self.active_version,self.previous_active=self.previous_active,None; return self.active_version
    def _record(self,version:str)->PolicyRecord:
        try: return self.records[version]
        except KeyError as exc: raise KeyError(f"Unknown policy version: {version}") from exc
