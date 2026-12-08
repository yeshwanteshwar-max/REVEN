import json
import pytest
from raven_learning.error_detector import ErrorDetector
from raven_learning.error_detector import ErrorEvent
from raven_learning.correction_engine import CorrectionEngine, WORKFLOW
from raven_learning.experience_store import ExperienceStore
from raven_learning.policy_manager import PolicyManager, PolicyState
from raven_learning.reward import RewardWeights, calculate_reward


def test_error_detector_requires_independent_evidence_for_cross_sensor_claims():
    events=ErrorDetector().detect({"model_version":"seg-b0","system_state":{"mode":"sim"},"diagnostic_events":[
        {"error_type":"EKF_INCONSISTENCY","confidence":.9,"measurements":{"nis":22}},
        {"error_type":"IMU_ERROR","confidence":.8,"measurements":{"timeout":True}},
        {"error_type":"SLAM_DRIFT","confidence":.7,"confirmed_by":["sim_ground_truth"]},
    ]})
    assert [e.error_type for e in events]==["IMU_ERROR","SLAM_DRIFT"]
    assert events[1].confirmed_by==("sim_ground_truth",)


def test_reward_makes_collision_and_unsafe_action_costly():
    weights=RewardWeights.from_mapping({"collision":1000,"progress":1,"unsafe_action":1000})
    assert calculate_reward({"progress_m":1,"collision":True},weights)<0
    assert calculate_reward({"progress_m":1,"unsafe_action":True},weights)<0
    assert calculate_reward({"progress_m":1,"goal_reached":True},weights)>1


def test_experience_store_persists_episode_steps_errors_and_evaluation(tmp_path):
    store=ExperienceStore(tmp_path/"experience.sqlite")
    episode=store.begin_episode("fixture-sim",{"seed":17},"baseline-1")
    store.record_transition(episode,0,{"x":0},{"v":.1},.1,{"x":.1})
    event_id=store.record_error({"timestamp":"2026-01-01T00:00:00Z","error_type":"PATH_DEVIATION","severity":"warning"},episode)
    store.finish_episode(episode,"success",{"distance_m":1})
    store.record_evaluation("baseline-1","fixture-sim",{"success_rate":1.0},True)
    assert store.counts()=={"episodes":1,"transitions":1,"error_events":1,"evaluations":1}
    assert json.loads(store._db.execute("SELECT payload FROM error_events WHERE event_id=?",(event_id,)).fetchone()[0])["error_type"]=="PATH_DEVIATION"
    store.close()


def test_policy_requires_validation_explicit_approval_and_can_rollback():
    manager=PolicyManager("base","base.zip"); manager.register_candidate("candidate","candidate.zip")
    metrics={"emergency_stop_test_passed":True,"dropout_test_passed":True,"collision_test_passed":True,"collision_rate":0.0,"success_rate":.9,"goal_completion_rate":.9,"mean_path_deviation_m":.2}
    base={"collision_rate":.01,"success_rate":.8}
    record=manager.evaluate("candidate",metrics,base,{"minimum_success_rate":.85,"maximum_path_deviation_m":.5,"minimum_goal_completion_rate":.85})
    assert record.state==PolicyState.APPROVED
    with pytest.raises(PermissionError): manager.promote("candidate")
    manager.promote("candidate",explicit_approval=True)
    assert manager.active_version=="candidate"
    assert manager.rollback()=="base"


def test_policy_rejects_safety_regression():
    manager=PolicyManager("base","base.zip"); manager.register_candidate("bad","bad.zip")
    candidate={"emergency_stop_test_passed":False,"dropout_test_passed":True,"collision_test_passed":False,"collision_rate":.2,"success_rate":.9,"goal_completion_rate":.9,"mean_path_deviation_m":.1}
    rec=manager.evaluate("bad",candidate,{"collision_rate":.0,"success_rate":.8},{})
    assert rec.state==PolicyState.REJECTED
    assert {"emergency_stop_test_passed_failed","collision_rate_regressed"}<=set(rec.rejection_reasons)


def test_correction_workflow_never_deploys_and_validates_navigation_candidates():
    event=ErrorEvent("2026-01-01T00:00:00Z","PATH_DEVIATION","warning",{}, {},"p1",{"cross_track_m":.8},.9)
    result=CorrectionEngine().run(event,safety_check=lambda _action:True,
        validate_in_simulation=lambda _action:{"passed":True,"candidate_version":"p2"},
        compare_with_baseline=lambda _result:True)
    assert [step["stage"] for step in result["trace"]]==list(WORKFLOW)
    assert result["accepted"] and result["deployment"]=="not_deployed"
    assert result["trace"][-1]["status"]=="awaiting_policy_manager_and_explicit_approval"
