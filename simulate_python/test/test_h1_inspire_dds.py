"""Loopback DDS integration: command each arm, receive hand state for 12 IDs."""
import json, socket, subprocess, sys, threading, time, unittest
from pathlib import Path
from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelPublisher, ChannelSubscriber
from unitree_sdk2py.idl.unitree_go.msg.dds_ import LowCmd_ as GoCmd, LowState_ as GoState, MotorCmds_, MotorCmd_, MotorStates_
from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_ as HgCmd, LowState_ as HgState
from unitree_sdk2py.idl.default import unitree_go_msg_dds__LowCmd_, unitree_hg_msg_dds__LowCmd_
ROOT=Path(__file__).resolve().parents[2]
XR_TELEOP=ROOT.parent/"xr_teleoperate"
sys.path.insert(0,str(XR_TELEOP))
from teleop.utils.vrtrix_glove import open_glove_socket, receive_latest_glove_sample, vrtrix_bends_to_inspire_dfx

class H1InspireDDSTest(unittest.TestCase):
 @classmethod
 def setUpClass(cls): ChannelFactoryInitialize(1,"lo")
 def test_arm_command_and_all_hand_state_channels(self):
  for robot in ("H1","H1_2"):
   with self.subTest(robot=robot):
    proc=subprocess.Popen([sys.executable,str(ROOT/"simulate_python/h1_inspire_sim.py"),"--robot",robot,"--headless"],cwd=ROOT,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    try:
     states=[];hands=[];state_event=threading.Event();hand_event=threading.Event()
     state_type=GoState if robot=="H1" else HgState
     state_sub=ChannelSubscriber("rt/lowstate",state_type);state_sub.Init(lambda m:(states.append(m),state_event.set()),10)
     hand_sub=ChannelSubscriber("rt/inspire/state",MotorStates_);hand_sub.Init(lambda m:(hands.append(m),hand_event.set()),10)
     cmd_type=GoCmd if robot=="H1" else HgCmd
     cmd_pub=ChannelPublisher("rt/lowcmd",cmd_type);cmd_pub.Init()
     hand_pub=ChannelPublisher("rt/inspire/cmd",MotorCmds_);hand_pub.Init()
     receiver=open_glove_socket(5005);sender=socket.socket(socket.AF_INET,socket.SOCK_DGRAM)
     self.assertTrue(state_event.wait(3),"missing rt/lowstate")
     self.assertTrue(hand_event.wait(3),"missing rt/inspire/state")
     # Check sustained traffic, rather than accepting a single startup sample.
     time.sleep(.5)
     self.assertGreaterEqual(len(states),20,"rt/lowstate publication interrupted")
     self.assertGreaterEqual(len(hands),20,"rt/inspire/state publication interrupted")
     self.assertEqual(len(states[-1].motor_state),20 if robot=="H1" else 35)
     self.assertEqual(len(hands[-1].states),12)
     self.assertTrue(all(int(m.lost)==0 for m in hands[-1].states),"simulator reports lost Inspire feedback")
     cmd=unitree_go_msg_dds__LowCmd_() if robot=="H1" else unitree_hg_msg_dds__LowCmd_()
     arm_slot=12 if robot=="H1" else 20
     cmd.motor_cmd[arm_slot].q=.3;cmd.motor_cmd[arm_slot].kp=100;cmd.motor_cmd[arm_slot].kd=2
     if robot=="H1_2":cmd.mode_machine=1
     # Exercise the same existing UDP parser and finger mapping while arm IK
     # output is sent on the independent body DDS channel.
     packet={"hand":"right","timestamp":time.time(),"thumb":0.0,"index":.25,
             "middle":.5,"ring":.75,"pinky":1.0}
     sender.sendto(json.dumps(packet).encode(),receiver.getsockname())
     sample=updated_at=None;deadline=time.monotonic()+1
     while sample is None and time.monotonic()<deadline:
      sample,updated_at=receive_latest_glove_sample(receiver,updated_at,sample);time.sleep(.005)
     self.assertIsNotNone(sample,"VRTRIX UDP sample was not received")
     hand, bends=sample;self.assertEqual(hand,"right")
     hand_targets=vrtrix_bends_to_inspire_dfx(bends)+[1.0]*6
     cmd_pub.Write(cmd)
     hand_pub.Write(MotorCmds_(cmds=[MotorCmd_(mode=1,q=q,dq=0.,tau=0.,kp=1.,kd=.05,reserve=[0,0,0]) for q in hand_targets]))
     deadline=time.monotonic()+3
     while time.monotonic()<deadline and (not states or not hands or len(states[-1].motor_state)<=arm_slot or not hands[-1].states or states[-1].motor_state[arm_slot].q<.05 or hands[-1].states[0].q>.8):time.sleep(.02)
     self.assertGreater(states[-1].motor_state[arm_slot].q,.05,"arm DDS command did not affect joint")
     self.assertEqual(len(hands[-1].states),12)
     self.assertLess(hands[-1].states[0].q,.8,"right pinky Inspire DDS channel did not respond")
     self.assertGreater(hands[-1].states[6].q,.8,"left pinky Inspire DDS channel mapping is incorrect")
     # The production H1 controller must consume this stream continuously.
     from teleop.robot_control.robot_arm import H1_ArmController,H1_2_ArmController
     arm_class=H1_ArmController if robot=="H1" else H1_2_ArmController
     arm=arm_class(simulation_mode=True)
     try:
      time.sleep(.6)
      self.assertTrue(arm.publish_thread.is_alive(),f"{robot} controller stopped on fresh simulator lowstate")
      self.assertTrue(arm._fresh_valid_state(),f"{robot} controller lowstate freshness check failed")
     finally:arm.stop()
    finally:
     try:state_sub.Close();hand_sub.Close()
     except Exception:pass
     try:sender.close();receiver.close()
     except Exception:pass
     proc.terminate();proc.wait(timeout=5)

if __name__=="__main__":unittest.main()
