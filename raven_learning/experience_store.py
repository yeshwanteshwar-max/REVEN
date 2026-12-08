"""SQLite experience/event store using JSON payloads and explicit policy versions."""
import json
import sqlite3
import uuid
from pathlib import Path
from typing import Any

class ExperienceStore:
    def __init__(self,path:str|Path):
        self.path=str(path); Path(self.path).parent.mkdir(parents=True,exist_ok=True); self._db=sqlite3.connect(self.path)
        self._db.execute("PRAGMA foreign_keys=ON")
        self._db.executescript("CREATE TABLE IF NOT EXISTS episodes (episode_id TEXT PRIMARY KEY, environment TEXT NOT NULL, initial_conditions TEXT NOT NULL, policy_version TEXT, outcome TEXT, final_metrics TEXT); CREATE TABLE IF NOT EXISTS transitions (transition_id INTEGER PRIMARY KEY, episode_id TEXT NOT NULL REFERENCES episodes(episode_id), step_index INTEGER NOT NULL, state TEXT NOT NULL, action TEXT NOT NULL, reward REAL NOT NULL, next_state TEXT NOT NULL, error_event_ids TEXT NOT NULL, intervention TEXT, UNIQUE(episode_id, step_index)); CREATE TABLE IF NOT EXISTS error_events (event_id TEXT PRIMARY KEY, episode_id TEXT REFERENCES episodes(episode_id), timestamp TEXT NOT NULL, error_type TEXT NOT NULL, severity TEXT NOT NULL, payload TEXT NOT NULL); CREATE TABLE IF NOT EXISTS evaluations (evaluation_id INTEGER PRIMARY KEY, policy_version TEXT NOT NULL, environment TEXT NOT NULL, metrics TEXT NOT NULL, passed INTEGER NOT NULL);")
        self._db.commit()
    def begin_episode(self,environment:str,initial_conditions:dict[str,Any],policy_version:str|None)->str:
        episode_id=str(uuid.uuid4())
        with self._db: self._db.execute("INSERT INTO episodes VALUES (?,?,?, ?,NULL,NULL)",(episode_id,environment,_json(initial_conditions),policy_version))
        return episode_id
    def record_transition(self,episode_id:str,step_index:int,state:dict[str,Any],action:dict[str,Any],reward:float,next_state:dict[str,Any],error_event_ids:list[str]|None=None,intervention:str|None=None):
        with self._db: self._db.execute("INSERT INTO transitions(episode_id,step_index,state,action,reward,next_state,error_event_ids,intervention) VALUES (?,?,?,?,?,?,?,?)",(episode_id,int(step_index),_json(state),_json(action),float(reward),_json(next_state),_json(error_event_ids or []),intervention))
    def record_error(self,event:dict[str,Any],episode_id:str|None=None)->str:
        event_id=str(uuid.uuid4())
        with self._db: self._db.execute("INSERT INTO error_events VALUES (?,?,?,?,?,?)",(event_id,episode_id,str(event["timestamp"]),str(event["error_type"]),str(event["severity"]),_json(event)))
        return event_id
    def finish_episode(self,episode_id:str,outcome:str,final_metrics:dict[str,Any]):
        with self._db:
            result=self._db.execute("UPDATE episodes SET outcome=?,final_metrics=? WHERE episode_id=?",(outcome,_json(final_metrics),episode_id))
            if result.rowcount!=1: raise KeyError(f"Unknown episode_id: {episode_id}")
    def record_evaluation(self,policy_version:str,environment:str,metrics:dict[str,Any],passed:bool):
        with self._db: self._db.execute("INSERT INTO evaluations(policy_version,environment,metrics,passed) VALUES (?,?,?,?)",(policy_version,environment,_json(metrics),int(passed)))
    def counts(self)->dict[str,int]: return {t:self._db.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] for t in ("episodes","transitions","error_events","evaluations")}
    def close(self): self._db.close()

def _json(value:Any)->str: return json.dumps(value,sort_keys=True,allow_nan=False)
