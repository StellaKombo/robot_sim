"""Existing trial workers with a fixed-duration observation monitor for pose holds.

The controller and physics workers are reused without numerical modifications.
Only the fixed-pose trial's observer uses a common horizon instead of terminating
when one controller has remained inside an error tolerance for long enough.
"""

import argparse
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from KCF_MPC.scripts import visual_recovery_trial as trial
from utils.kcf_reference import PlanarReference


class FixedDurationMonitor(trial.TrajectoryMonitor):
    def __init__(self,scenario,settings,duration,*,smoke=False):
        self.cfg=scenario
        self.smoke=smoke
        self.duration=float(duration)
        self.path=PlanarReference(settings)
        self.last_t=-1.0
        self.distance=self.heading=0.0
        self.target_pose=self.reference(0.0)
        self.samples=0
        self.position_squared_error=self.heading_squared_error=0.0

    def snapshot(self):
        state=super().snapshot()
        startup_end=self.path.startup['hold_seconds']+self.path._startup_duration
        state.update(phase='regulating',holding_target_seconds=max(0.,self.duration-startup_end),
            continuous_holding_seconds=max(0.,self.last_t-startup_end))
        return state


original_monitor=trial.trial_monitor


def monitor(plan):
    if plan['mpc']['reference_mode']=='fixed':
        return FixedDurationMonitor(plan['scenario'],plan['mpc'],
            plan['scenario']['maximum_duration_seconds'],smoke=plan['smoke'])
    return original_monitor(plan)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--child',choices=('controller','simulator','synchronous'),required=True)
    parser.add_argument('--run-directory',type=Path,required=True)
    args=parser.parse_args()
    trial.trial_monitor=monitor
    plan=trial.read_json(args.run_directory/'trial_plan.json')
    {'controller':trial.controller_child,'simulator':trial.simulator_child,
     'synchronous':trial.synchronous_simulator_child}[args.child](args.run_directory,plan)
