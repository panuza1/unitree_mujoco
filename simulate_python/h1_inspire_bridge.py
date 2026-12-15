"""DDS bridge for fixed-base H1/H1-2 + Inspire simulation.

All body signals are mapped by the robot's documented DDS slots to named
MuJoCo joints; hand channel order follows Inspire IDs (right 0-5, left 6-11).
"""
import threading
import numpy as np
import mujoco
from unitree_sdk2py.core.channel import ChannelPublisher, ChannelSubscriber
from unitree_sdk2py.utils.crc import CRC
from unitree_sdk2py.idl.unitree_go.msg.dds_ import LowCmd_ as GoCmd, LowState_ as GoState, MotorCmds_, MotorStates_
from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_ as HgCmd, LowState_ as HgState
from unitree_sdk2py.idl.default import unitree_go_msg_dds__LowState_, unitree_hg_msg_dds__LowState_, unitree_go_msg_dds__MotorCmd_, unitree_go_msg_dds__MotorState_

HAND_RANGES=np.array([[0,1.7]]*4+[[0,.5],[-.1,1.3]]+[[0,1.7]]*4+[[0,.5],[-.1,1.3]],dtype=float)
H1_NAMES=["right_hip_roll_joint","right_hip_pitch_joint","right_knee_joint","left_hip_roll_joint","left_hip_pitch_joint","left_knee_joint","torso_joint","left_hip_yaw_joint","right_hip_yaw_joint",None,"left_ankle_joint","right_ankle_joint","right_shoulder_pitch_joint","right_shoulder_roll_joint","right_shoulder_yaw_joint","right_elbow_joint","left_shoulder_pitch_joint","left_shoulder_roll_joint","left_shoulder_yaw_joint","left_elbow_joint"]
HG_NAMES=["left_hip_yaw_joint","left_hip_roll_joint","left_hip_pitch_joint","left_knee_joint","left_ankle_pitch_joint","left_ankle_roll_joint","right_hip_yaw_joint","right_hip_roll_joint","right_hip_pitch_joint","right_knee_joint","right_ankle_pitch_joint","right_ankle_roll_joint","torso_joint","left_shoulder_pitch_joint","left_shoulder_roll_joint","left_shoulder_yaw_joint","left_elbow_joint","left_wrist_roll_joint","left_wrist_pitch_joint","left_wrist_yaw_joint","right_shoulder_pitch_joint","right_shoulder_roll_joint","right_shoulder_yaw_joint","right_elbow_joint","right_wrist_roll_joint","right_wrist_pitch_joint","right_wrist_yaw_joint"]+[None]*8

class H1InspireBridge:
 def __init__(self,model,data,lock,robot):
  self.model,self.data,self.data_lock,self.robot=model,data,lock,robot; self.lock=threading.Lock(); self.crc=CRC()
  self.names=H1_NAMES if robot=='H1' else HG_NAMES; self.count=len(self.names); self.hg=robot=='H1_2'
  self.body_q=np.full(self.count,-1,dtype=int); self.body_v=self.body_q.copy(); self.body_act=self.body_q.copy()
  for i,n in enumerate(self.names):
   if n is None: continue
   jid=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_JOINT,n)
   if jid<0: continue
   self.body_q[i]=model.jnt_qposadr[jid]; self.body_v[i]=model.jnt_dofadr[jid]
   self.body_act[i]=next((a for a in range(model.nu) if model.actuator_trnid[a,0]==jid),-1)
  self.hand_act=np.arange(model.nu-12,model.nu); self.hand_q=np.array([model.jnt_qposadr[model.actuator_trnid[a,0]] for a in self.hand_act])
  self.target=np.zeros(self.count); self.dtarget=self.target.copy(); self.tau=self.target.copy(); self.kp=np.full(self.count,60.); self.kd=np.full(self.count,1.5)
  self.hand_target=data.qpos[self.hand_q].copy()
  if self.hg:
   self.state=unitree_hg_msg_dds__LowState_(); cmdtype,statetype=HgCmd,HgState
  else:
   self.state=unitree_go_msg_dds__LowState_(); cmdtype,statetype=GoCmd,GoState
  self.pub=ChannelPublisher('rt/lowstate',statetype); self.pub.Init()
  self.hand_state=MotorStates_(); self.hand_state.states=[unitree_go_msg_dds__MotorState_() for _ in range(12)]
  self.hand_pub=ChannelPublisher('rt/inspire/state',MotorStates_); self.hand_pub.Init()
  self.sub=ChannelSubscriber('rt/lowcmd',cmdtype); self.sub.Init(self.on_cmd,10)
  self.hand_sub=ChannelSubscriber('rt/inspire/cmd',MotorCmds_); self.hand_sub.Init(self.on_hand,10)
  self.stop_event=threading.Event(); self.lowstate_publish_count=0; self.hand_publish_count=0
  self.lowstate_thread=threading.Thread(target=self._publish_loop,args=(self.publish,.004,'lowstate_publish_count'),name='h1_lowstate',daemon=True)
  self.hand_thread=threading.Thread(target=self._publish_loop,args=(self.publish_hand,.01,'hand_publish_count'),name='h1_handstate',daemon=True)
  self.lowstate_thread.start();self.hand_thread.start()
 def _publish_loop(self, publish, interval, counter):
  while not self.stop_event.is_set():
   try:
    publish();setattr(self,counter,getattr(self,counter)+1)
   except Exception as exc:
    print(f"[H1InspireBridge] {publish.__name__} failed: {exc}")
   self.stop_event.wait(interval)
 def on_cmd(self,msg):
  with self.lock:
   for i in range(min(self.count,len(msg.motor_cmd))):
    c=msg.motor_cmd[i]; self.target[i]=c.q; self.dtarget[i]=c.dq; self.tau[i]=c.tau; self.kp[i]=c.kp; self.kd[i]=c.kd
 def on_hand(self,msg):
  if len(msg.cmds)!=12:return
  with self.lock:
   self.hand_target[:]=[hi-float(np.clip(c.q,0,1))*(hi-lo) for c,(lo,hi) in zip(msg.cmds,HAND_RANGES)]
 def update_ctrl(self):
  with self.lock:
   q=np.zeros(self.count);dq=np.zeros(self.count);valid=self.body_q>=0
   q[valid]=self.data.qpos[self.body_q[valid]];dq[valid]=self.data.qvel[self.body_v[valid]]
   for i,a in enumerate(self.body_act):
    if a>=0:self.data.ctrl[a]=self.tau[i]+self.kp[i]*(self.target[i]-q[i])+self.kd[i]*(self.dtarget[i]-dq[i])
   self.data.ctrl[self.hand_act]=self.hand_target
 def publish(self):
  with self.data_lock:
   q=np.zeros(self.count);dq=np.zeros(self.count); valid=self.body_q>=0
   q[valid]=self.data.qpos[self.body_q[valid]];dq[valid]=self.data.qvel[self.body_v[valid]]
  for i in range(self.count): self.state.motor_state[i].q=float(q[i]);self.state.motor_state[i].dq=float(dq[i])
  if self.hg:self.state.mode_machine=1
  else:self.state.tick+=1;self.state.crc=self.crc.Crc(self.state)
  self.pub.Write(self.state)
 def publish_hand(self):
  with self.data_lock:q=self.data.qpos[self.hand_q].copy()
  for i,(lo,hi) in enumerate(HAND_RANGES):
   self.hand_state.states[i].q=float(np.clip((hi-q[i])/(hi-lo),0,1));self.hand_state.states[i].lost=0
  self.hand_pub.Write(self.hand_state)
 def close(self):
  self.stop_event.set()
  self.lowstate_thread.join(1.);self.hand_thread.join(1.)
  self.sub.Close();self.hand_sub.Close();self.pub.Close();self.hand_pub.Close()
