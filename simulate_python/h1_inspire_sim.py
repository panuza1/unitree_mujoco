"""Fixed-base H1/H1-2 + Inspire simulation and DDS bridge."""
import argparse, threading, time
from pathlib import Path
import mujoco
import mujoco.viewer
from unitree_sdk2py.core.channel import ChannelFactoryInitialize
from h1_inspire_bridge import H1InspireBridge

ROOT=Path(__file__).resolve().parents[1]
SCENES={"H1":ROOT/"unitree_robots/h1/scene_inspire_fixed.xml",
        "H1_2":ROOT/"unitree_robots/h1_2/scene_inspire_fixed.xml"}

def main():
 p=argparse.ArgumentParser();p.add_argument("--robot",choices=SCENES,required=True);p.add_argument("--interface",default="lo");p.add_argument("--domain",type=int,default=1);p.add_argument("--headless",action="store_true");p.add_argument("--steps",type=int,default=0,help="exit after this many physics steps (headless checks)");a=p.parse_args()
 model=mujoco.MjModel.from_xml_path(str(SCENES[a.robot]));data=mujoco.MjData(model);model.opt.timestep=.002;lock=threading.Lock();stop=threading.Event()
 viewer=None if a.headless else mujoco.viewer.launch_passive(model,data)
 ChannelFactoryInitialize(a.domain,a.interface);bridge=H1InspireBridge(model,data,lock,a.robot);print(f"{a.robot} DDS bridge: domain={a.domain} interface={a.interface}; rt/lowcmd, rt/lowstate, rt/inspire/cmd, rt/inspire/state")
 steps=0; next_viewer_sync=time.monotonic()
 try:
  while not stop.is_set() and (viewer is None or viewer.is_running()):
   start=time.perf_counter()
   with lock:bridge.update_ctrl();mujoco.mj_step(model,data)
   if viewer and time.monotonic()>=next_viewer_sync:
    with lock:viewer.sync()
    next_viewer_sync=time.monotonic()+.02
   steps+=1
   if a.steps and steps>=a.steps:break
   remain=model.opt.timestep-(time.perf_counter()-start)
   if remain>0:time.sleep(remain)
 except KeyboardInterrupt:pass
 finally:bridge.close();stop.set();viewer.close() if viewer else None
if __name__=='__main__':main()
