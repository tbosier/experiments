"""An articulated free-base quadruped. Positions and rotations use SI units."""


def xml(load=0.0):
    legs = []
    actuators = []
    for label, x, y, sign in (
        ("FL", 0.215, 0.108, 1),
        ("FR", 0.215, -0.108, -1),
        ("HL", -0.215, 0.108, 1),
        ("HR", -0.215, -0.108, -1),
    ):
        off = 0.060 * sign
        legs.append(f"""
      <body name="{label}_hip" pos="{x} {y} 0">
        <joint name="{label}_roll" axis="1 0 0" range="-.7 .7"/>
        <geom type="capsule" fromto="0 0 0 0 {off} 0" size=".026" mass=".23" class="inside"/>
        <body name="{label}_thigh" pos="0 {off} 0">
          <joint name="{label}_pitch" axis="0 1 0" range="-1.0 1.6"/>
          <geom type="capsule" fromto="0 0 0 0 0 -.205" size=".022" mass=".46" class="inside"/>
          <body name="{label}_shin" pos="0 0 -.205">
            <joint name="{label}_knee" axis="0 1 0" range="-2.55 -.15"/>
            <geom type="capsule" fromto="0 0 0 0 0 -.205" size=".016" mass=".22" class="inside"/>
            <geom name="{label}_pad" type="sphere" pos="0 0 -.205" size=".031" mass=".045"/>
          </body>
        </body>
      </body>""")
        for j in ("roll", "pitch", "knee"):
            actuators.append(
                f'<motor name="{label}_{j}" joint="{label}_{j}" ctrllimited="true" ctrlrange="-24 24"/>'
            )
    return f"""<mujoco model="Trail">
  <compiler angle="radian" autolimits="true"/>
  <option solver="Newton" timestep=".005" iterations="14" ls_iterations="32" tolerance=".0001" cone="pyramidal" jacobian="dense" integrator="Euler"/>
  <default>
    <joint limited="true" armature=".012" damping=".22" />
    <geom contype="2" conaffinity="1" condim="3" solref=".012 1" friction=".9 .005 .0001"/>
    <default class="inside"><geom contype="0" conaffinity="0"/></default>
  </default>
  <worldbody>
    <geom name="floor" type="plane" size="0 0 .05" contype="1" conaffinity="2"/>
    <body name="trunk" pos="0 0 .398">
      <freejoint/>
      <geom type="box" size=".25 .105 .062" mass="{6.2 + load}"/>
      {"".join(legs)}
    </body>
  </worldbody>
  <actuator>{"".join(actuators)}</actuator>
</mujoco>"""


def configure():
    import torch
    import warp as wp

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    wp.config.quiet = True
    wp.init()
    wp.set_device("cuda:0")
    torch.cuda.set_stream(torch.cuda.Stream())
    wp.set_stream(wp.stream_from_torch(torch.cuda.current_stream()))
