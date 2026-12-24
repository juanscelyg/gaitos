# Copyright 2026 Juan S. Cely G.
# Licensed under the Apache License, Version 2.0 (see LICENSE)
"""Run an exported policy in gaitos (MuJoCo or Gazebo backend) and measure how well it follows commands.

    python3 -m gaitos_rl.sim2sim runs/go2_flat/export/go2_policy.yaml [--sim gazebo] [--hold 6]
    python3 -m gaitos_rl.sim2sim runs/r1_flat/export/r1_policy.yaml [--sim gazebo]

Uses the system Python with the gaitos workspace sourced (rclpy), not the training venv. It
launches `gaitos_mujoco sim.launch.py` (or `gaitos_gazebo`, headless, with --sim gazebo: another
physics engine the policy never saw) with the exported parameter file, so the policy runs in
the real gaitos stack: the PolicyController plugin, the C++ observation, the PD of the backend
and the full robot model with all its contacts (the training model only had the feet against
the floor). Sequence: stand_up -> locomotion_rl -> each command of
--commands held --hold seconds of simulated time. For each command it reports the mean body
velocity of the second half of the hold (from the ground truth of the simulator) against the
command, and the run fails if the base falls below --min-height, tilts over --max-tilt or the
node leaves locomotion_rl (a safety transition).
"""
import argparse
import math
import os
import signal
import subprocess
import sys
import time

# Per robot, within the commands each spec trains on: commands and the lowest base height
DEFAULTS = {
    'go2': ('0.5,0,0;1.0,0,0;0,0.4,0;0,0,0.8;-0.4,0,0;0.6,0,0.5;0,0,0', 0.15),
    'r1': ('0.3,0,0;0.6,0,0;0,0.2,0;0,0,0.6;-0.3,0,0;0.4,0,0.4;0,0,0', 0.45),
}


def parse_commands(text):
    out = []
    for c in text.split(';'):
        v = [float(x) for x in c.split(',')]
        if len(v) != 3:
            raise ValueError(f'command {c}: vx,vy,wz')
        out.append(v)
    return out


def tilt(q):
    """Angle between the base z axis and the world z axis"""
    x, y = q.x, q.y
    return math.acos(max(-1.0, min(1.0, 1.0 - 2.0 * (x * x + y * y))))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('params', help='the exported <robot>_policy.yaml')
    parser.add_argument('--robot', help='default: <robot> of the <robot>_policy.yaml name')
    parser.add_argument('--sim', choices=('mujoco', 'gazebo'), default='mujoco',
                        help='gaitos_mujoco or gaitos_gazebo (headless)')
    parser.add_argument('--model', default='', help='model variant of the simulator (e.g. dex3)')
    parser.add_argument('--commands', help='vx,vy,wz;vx,vy,wz;... (default: per robot)')
    parser.add_argument('--hold', type=float, default=6.0, help='seconds per command (sim time)')
    parser.add_argument('--mode', default='locomotion_rl')
    parser.add_argument('--min-height', type=float, help='[m] default: 0.15 Go2, 0.45 R1')
    parser.add_argument('--max-tilt', type=float, default=0.8)
    parser.add_argument('--real-time-factor', type=float, default=1.0)
    parser.add_argument('--no-launch', action='store_true', help='gaitos is already running')
    args = parser.parse_args()
    if not args.robot:
        name = os.path.basename(args.params)
        if not name.endswith('_policy.yaml'):
            parser.error('--robot: the params file is not <robot>_policy.yaml')
        args.robot = name[:-len('_policy.yaml')]
    if not args.model:     # the model the policy was trained on (export of a spec with `model`)
        with open(args.params) as f:
            for line in f:
                if line.startswith('# gaitos_rl model:'):
                    args.model = line.split(':', 1)[1].strip()
    commands_default, height_default = DEFAULTS.get(args.robot, DEFAULTS['go2'])
    args.commands = args.commands or commands_default
    args.min_height = height_default if args.min_height is None else args.min_height

    import rclpy
    from gaitos_msgs.srv import SetMode
    from geometry_msgs.msg import Twist
    from nav_msgs.msg import Odometry
    from rclpy.parameter import Parameter
    from std_msgs.msg import String

    commands = parse_commands(args.commands)
    ns = f'/{args.robot}'
    launch = None
    if not args.no_launch:
        cmd = ['ros2', 'launch', f'gaitos_{args.sim}', 'sim.launch.py', f'robot:={args.robot}',
               f'params:={os.path.abspath(args.params)}', 'robot_state_publisher:=false']
        if args.sim == 'mujoco':
            cmd.append(f'real_time_factor:={args.real_time_factor}')
        else:
            cmd.append('headless:=true')
        if args.model:
            cmd.append(f'model:={args.model}')
        log = open(os.path.join(os.path.dirname(os.path.abspath(args.params)), 'sim2sim_launch.log'), 'w')
        launch = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)

    rclpy.init()
    node = rclpy.create_node('gaitos_rl_sim2sim', parameter_overrides=[
        Parameter('use_sim_time', Parameter.Type.BOOL, True)])
    state = {'odom': None, 'mode': None, 'modes': []}

    def on_odom(m):
        state['odom'] = m

    def on_mode(m):
        state['mode'] = m.data
        state['modes'].append(m.data)

    from rclpy.qos import DurabilityPolicy, QoSProfile
    node.create_subscription(Odometry, f'{ns}/ground_truth', on_odom, 10)
    node.create_subscription(String, f'{ns}/mode', on_mode,
                             QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
    twist_pub = node.create_publisher(Twist, f'{ns}/cmd_vel', 10)
    set_mode = node.create_client(SetMode, f'{ns}/set_mode')

    def now():
        return node.get_clock().now().nanoseconds * 1e-9

    def spin_for(seconds, each=None):
        """Spin `seconds` of simulated time; each() after every callback batch"""
        t0 = now()
        while now() - t0 < seconds:
            rclpy.spin_once(node, timeout_sec=0.05)
            if each:
                each()

    def request(mode):
        future = set_mode.call_async(SetMode.Request(mode=mode))
        rclpy.spin_until_future_complete(node, future, timeout_sec=10.0)
        r = future.result()
        if r is None or not r.success:
            raise RuntimeError(f'set_mode {mode}: {r.message if r else "no answer"}')

    def stop(code):
        twist_pub.publish(Twist())
        node.destroy_node()
        rclpy.try_shutdown()
        if launch:
            os.killpg(launch.pid, signal.SIGINT)
            try:
                launch.wait(15)
            except subprocess.TimeoutExpired:
                os.killpg(launch.pid, signal.SIGKILL)
        sys.exit(code)

    try:
        deadline = time.time() + 120
        while not (set_mode.service_is_ready() and state['odom'] is not None and now() > 0):
            if time.time() > deadline or (launch and launch.poll() is not None):
                raise RuntimeError('gaitos did not come up (see sim2sim_launch.log next to the params)')
            rclpy.spin_once(node, timeout_sec=0.1)
        request('stand_up')
        spin_for(2.5)
        request(args.mode)
        spin_for(1.0)

        worst = {'height': float('inf'), 'tilt': 0.0}
        failure = []

        def watch():
            o = state['odom']
            worst['height'] = min(worst['height'], o.pose.pose.position.z)
            worst['tilt'] = max(worst['tilt'], tilt(o.pose.pose.orientation))
            if not failure:
                if o.pose.pose.position.z < args.min_height:
                    failure.append(f'base at {o.pose.pose.position.z:.2f} m')
                elif tilt(o.pose.pose.orientation) > args.max_tilt:
                    failure.append(f'tilt {tilt(o.pose.pose.orientation):.2f} rad')
                elif state['mode'] != args.mode:
                    failure.append(f'mode changed to {state["mode"]}')

        print(f'{"orden vx vy wz":>22} | {"medido vx vy wz":>22} | error')
        rows = []
        for c in commands:
            msg = Twist()
            msg.linear.x, msg.linear.y, msg.angular.z = c
            samples = []

            def each():
                twist_pub.publish(msg)
                watch()
                o = state['odom'].twist.twist
                samples.append((now(), o.linear.x, o.linear.y, o.angular.z))
            t0 = now()
            spin_for(args.hold, each)
            half = [s[1:] for s in samples if s[0] - t0 >= args.hold / 2]
            mean = [sum(v[i] for v in half) / max(1, len(half)) for i in range(3)]
            err = math.sqrt(sum((m - x) ** 2 for m, x in zip(mean, c)))
            rows.append((c, mean, err))
            print(f'{c[0]:6.2f} {c[1]:6.2f} {c[2]:6.2f}   | {mean[0]:6.2f} {mean[1]:6.2f} {mean[2]:6.2f}   | {err:.2f}',
                  flush=True)
            if failure:
                break
        print(f'altura mínima {worst["height"]:.3f} m, inclinación máxima {worst["tilt"]:.2f} rad')
        if failure:
            print(f'FALLO: {failure[0]}')
            stop(1)
        print(f'OK: {len(rows)} órdenes, error medio {sum(r[2] for r in rows) / len(rows):.2f}')
        stop(0)
    except (RuntimeError, KeyboardInterrupt) as e:
        print(f'FALLO: {e}')
        stop(2)


if __name__ == '__main__':
    main()
