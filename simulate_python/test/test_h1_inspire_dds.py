"""Loopback DDS integration: command each arm, receive hand state for 12 IDs."""
import subprocess, sys, threading, time, unittest
from pathlib import Path
from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelPublisher, ChannelSubscriber
from unitree_sdk2py.idl.unitree_go.msg.dds_ import LowCmd_ as GoCmd, LowState_ as GoState, MotorCmds_, MotorCmd_, MotorStates_
from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_ as HgCmd, LowState_ as HgState
from unitree_sdk2py.idl.default import unitree_go_msg_dds__LowCmd_, unitree_hg_msg_dds__LowCmd_
ROOT=Path(__file__).resolve().parents[2]

class H1InspireDDSTest(unittest.TestCase):
 @classmethod
 def setUpClass(cls): ChannelFactoryInitialize(1,"lo")
 def test_arm_command_and_all_hand_state_channels(self):
  for robot in ("H1","H1_2"):
   with self.subTest(robot=robot):
    proc=subprocess.Popen([sys.executable,str(ROOT/"simulate_python/h1_inspire_sim.py"),"--robot",robot,"--headless"],cwd=ROOT,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    try:
     time.sleep(1.5);states=[];hands=[];state_event=threading.Event();hand_event=threading.Event()
     state_type=GoState if robot=="H1" else HgState
     state_sub=ChannelSubscriber("rt/lowstate",state_type);state_sub.Init(lambda m:(states.append(m),state_event.set()),10)
     hand_sub=ChannelSubscriber("rt/inspire/state",MotorStates_);hand_sub.Init(lambda m:(hands.append(m),hand_event.set()),10)
     cmd_type=GoCmd if robot=="H1" else HgCmd
     cmd_pub=ChannelPublisher("rt/lowcmd",cmd_type);cmd_pub.Init()
     hand_pub=ChannelPublisher("rt/inspire/cmd",MotorCmds_);hand_pub.Init()
     self.assertTrue(state_event.wait(3),"missing rt/lowstate")
     self.assertTrue(hand_event.wait(3),"missing rt/inspire/state")
     cmd=unitree_go_msg_dds__LowCmd_() if robot=="H1" else unitree_hg_msg_dds__LowCmd_()
     arm_slot=12 if robot=="H1" else 20
     cmd.motor_cmd[arm_slot].q=.3;cmd.motor_cmd[arm_slot].kp=100;cmd.motor_cmd[arm_slot].kd=2
     if robot=="H1_2":cmd.mode_machine=1
     cmd_pub.Write(cmd)
     hand_pub.Write(MotorCmds_(cmds=[MotorCmd_(mode=1,q=0.0 if i==0 else 1.0,dq=0.,tau=0.,kp=1.,kd=.05,reserve=[0,0,0]) for i in range(12)]))
     deadline=time.monotonic()+3
     while time.monotonic()<deadline and (not states or not hands or len(states[-1].motor_state)<=arm_slot or not hands[-1].states or states[-1].motor_state[arm_slot].q<.05 or hands[-1].states[0].q>.8):time.sleep(.02)
     self.assertGreater(states[-1].motor_state[arm_slot].q,.05,"arm DDS command did not affect joint")
     self.assertEqual(len(hands[-1].states),12)
     self.assertLess(hands[-1].states[0].q,.8,"right pinky Inspire DDS channel did not respond")
     self.assertGreater(hands[-1].states[6].q,.8,"left pinky Inspire DDS channel mapping is incorrect")
    finally:
     proc.terminate();proc.wait(timeout=5)

if __name__=="__main__":unittest.main()
