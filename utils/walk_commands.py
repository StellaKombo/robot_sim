"""Reproducible walking excitation and spatial feedback in effective twist units."""

import json
import numpy as np

LIMITS = np.array([.5, .5, 1.], np.float32)
BEHAVIORS = ('stand', 'forward', 'backward', 'left', 'right', 'curve_left',
             'curve_right', 'pivot_left', 'pivot_right')
PAIRS = [(a, b) for a in range(9) for b in range(9) if a != b]
PROFILES = ('standing', 'steady', 'speed_changes', 'curves', 'pivots', 'start_stop',
            'rapid_restart', 'mode_transitions', 'slalom', 'multisine', 'smooth_waypoints',
            'threshold_crossings', 'figure_eight', 'ovals', 'waypoint_tracking',
            'sharp_turns', 'lateral', 'reversals')


def validate_commands(values):
    values = np.asarray(values)
    if values.ndim != 3 or values.shape[-1] != 3 or not np.isfinite(values).all():
        raise ValueError('Expected finite (batch, queries, 3) walking commands')
    if (abs(values) > LIMITS+1e-7).any():
        raise ValueError('Walking command exceeds the collection envelope')
    return values


def behavior(values):
    x, y, w = np.moveaxis(np.asarray(values), -1, 0)
    result = np.where(x >= 0, 1, 2)
    result = np.where(abs(w) > .05, np.where(w > 0, 5, 6), result)
    result = np.where(abs(y) > .05, np.where(y > 0, 3, 4), result)
    result = np.where((abs(x) < .05) & (abs(y) < .05), np.where(w > 0, 7, 8), result)
    return np.where(np.linalg.norm(values, axis=-1) < .1, 0, result).astype(np.int8)


def path_signal(kind, queries, dt, rng, *, closed=False):
    """A complete geometric loop; optional time warp starts/ends at zero speed."""
    duration = queries*dt
    u = np.arange(queries)*dt/duration
    if closed:
        theta = 2*np.pi*(10*u**3-15*u**4+6*u**5)
        rate = 2*np.pi*(30*u**2-60*u**3+30*u**4)/duration
    else:
        period = rng.uniform(42., 50.)
        theta, rate = 2*np.pi*np.arange(queries)*dt/period, np.full(queries, 2*np.pi/period)
    a, b = (2., 1.) if kind == 'figure_eight' else (2., 1.3)
    if kind == 'figure_eight':
        dx, dy = a*np.cos(theta), 2*b*np.cos(2*theta)
        ddx, ddy = -a*np.sin(theta), -4*b*np.sin(2*theta)
    else:
        dx, dy = -a*np.sin(theta), b*np.cos(theta)
        ddx, ddy = -a*np.cos(theta), -b*np.sin(theta)
    speed2 = dx*dx+dy*dy
    result = np.stack([np.sqrt(speed2)*rate, np.zeros(queries),
                       (dx*ddy-dy*ddx)/speed2*rate], axis=-1).astype(np.float32)
    if (abs(result) > LIMITS).any(): raise ValueError('Path exceeds the walking envelope')
    return result


def integrate(commands, dt=.02):
    yaw = np.cumsum(commands[..., 2], axis=1)*dt
    yaw = np.concatenate([np.zeros_like(yaw[:, :1]), yaw[:, :-1]], axis=1)
    c, s = np.cos(yaw), np.sin(yaw)
    velocity = np.stack([c*commands[..., 0]-s*commands[..., 1],
                         s*commands[..., 0]+c*commands[..., 1]], axis=-1)
    xy = np.cumsum(velocity, axis=1)*dt
    xy = np.concatenate([np.zeros_like(xy[:, :1]), xy[:, :-1]], axis=1)
    return np.concatenate([xy, yaw[..., None]], axis=-1).astype(np.float32)


def make_program(batch, queries, *, seed, offset=0, feedback=False):
    if queries < 3000: raise ValueError('Walking episodes need at least 60 seconds')
    ids = np.arange(offset, offset+batch)
    commands = np.zeros((batch, queries, 3), np.float32)
    labels, parameters = [], []
    for row, identity in enumerate(ids):
        rng = np.random.default_rng(np.random.SeedSequence([seed, int(identity)]))
        profile = ('figure_eight_feedback' if identity % 2 == 0 else 'ovals_feedback') if feedback else PROFILES[identity % len(PROFILES)]
        cursor, end = int(rng.integers(60, 100)), queries-150
        details = dict(profile=profile, initial_stand_queries=cursor, final_stand_queries=150)

        def twist(mode):
            speed, yaw = rng.uniform(.12, .5), rng.uniform(.15, 1.)
            return np.asarray([(0, 0, 0), (speed, 0, 0), (-speed, 0, 0),
                (0, speed, 0), (0, -speed, 0), (speed, 0, min(yaw, .7)),
                (speed, 0, -min(yaw, .7)), (0, 0, yaw), (0, 0, -yaw)][mode], np.float32)

        def hold(value, duration):
            nonlocal cursor
            stop = min(end, cursor+max(1, round(duration/.02)))
            commands[row, cursor:stop] = value
            cursor = stop

        if profile == 'standing': pass
        elif profile == 'steady': hold(twist(1+(identity//len(PROFILES)) % 8), 60.)
        elif profile in ('figure_eight', 'ovals', 'figure_eight_feedback', 'ovals_feedback'):
            commands[row, cursor:end] = path_signal(profile.replace('_feedback', ''), end-cursor, .02, rng, closed=feedback)
        elif profile == 'waypoint_tracking':
            steps = rng.uniform(1.5, 4., (32, 1))
            angles = rng.uniform(-np.pi, np.pi, 32)
            targets = np.cumsum(steps*np.stack([np.cos(angles), np.sin(angles)], -1), axis=0)
            details['waypoints_initial_frame_m'] = targets.tolist()
        elif profile in ('multisine', 'slalom', 'threshold_crossings'):
            t = np.arange(end-cursor)*.02
            if profile == 'threshold_crossings':
                values = np.stack([.1+.075*np.sin(2*np.pi*.16*t), np.zeros(len(t)), np.zeros(len(t))], -1)
            elif profile == 'slalom':
                values = np.stack([.3+.15*np.sin(2*np.pi*.11*t), np.zeros(len(t)), .6*np.sin(2*np.pi*.09*t)], -1)
            else:
                phase = rng.uniform(-np.pi, np.pi, 3)
                values = sum(np.sin(2*np.pi*f*t[:, None]+phase+i)*LIMITS[None]*amplitude
                             for i, (f, amplitude) in enumerate(zip([.037, .113, .271], [.45, .25, .15])))
            commands[row, cursor:end] = values
        elif profile == 'smooth_waypoints':
            previous = np.zeros(3, np.float32)
            while cursor < end:
                target = rng.uniform(-1., 1., 3)*LIMITS*.8
                count = min(end-cursor, int(rng.integers(50, 201)))
                u = np.linspace(0, 1, count)[:, None]
                commands[row, cursor:cursor+count] = previous+(target-previous)*(3*u*u-2*u*u*u)
                cursor += count; previous = target
        else:
            pair = PAIRS[(identity//len(PROFILES)) % len(PAIRS)]
            while cursor < end:
                if profile == 'mode_transitions': modes = pair
                elif profile == 'speed_changes': modes = (int(rng.choice([1, 2])),)*2
                elif profile == 'curves': modes = (5, 6)
                elif profile == 'pivots': modes = (7, 0, 8, 0)
                elif profile == 'sharp_turns': modes = (1, 0, int(rng.choice([7, 8])), 0)
                elif profile == 'lateral': modes = (3, 4)
                elif profile == 'reversals': modes = (1, 2, 3, 4, 7, 8)
                else: modes = (int(rng.integers(1, 9)), 0)
                for mode in modes:
                    seconds = rng.uniform(.06, .5) if profile == 'rapid_restart' and mode == 0 else rng.uniform(1.5, 4.)
                    hold(twist(mode), seconds)
        labels.append(profile)
        parameters.append(json.dumps(details, sort_keys=True))
    validate_commands(commands)
    return dict(commands=commands, episode_ids=ids, profile_labels=np.asarray(labels),
                profile_parameters=np.asarray(parameters), initial_phase=(ids//len(PROFILES)) % 30,
                local_reference=integrate(commands), feedback=feedback)


class SpatialTracker:
    def __init__(self, program, q, dt=.02):
        self.program, self.dt = program, dt
        self.rows = np.arange(len(q)) if program['feedback'] else np.flatnonzero(program['profile_labels'] == 'waypoint_tracking')
        self.previous = np.zeros((len(q), 3), np.float32)
        self.index = np.zeros(len(q), int); self.pause = np.zeros(len(q), int)
        self.params = [json.loads(value) for value in program['profile_parameters']]
        self.yaw0 = 2*np.arctan2(q[:, 6], q[:, 3])
        c, s = np.cos(self.yaw0), np.sin(self.yaw0)
        self.rotation = np.stack([c, -s, s, c], -1).reshape(-1, 2, 2)
        self.origin = q[:, :2].copy()
        self.reference = program['local_reference'].copy()
        self.reference[..., :2] = np.einsum('bij,bkj->bki', self.rotation, self.reference[..., :2])+q[:, None, :2]
        self.reference[..., 2] += self.yaw0[:, None]
        self.targets = {r: np.asarray(self.params[r]['waypoints_initial_frame_m'])@self.rotation[r].T+q[r, :2]
                        for r in self.rows if not program['feedback']}

    def update(self, command, q, k):
        target = np.zeros((len(q), 2), np.float32)
        valid = np.zeros(len(q), bool); reached = np.zeros(len(q), bool)
        for row in self.rows:
            active = self.params[row]['initial_stand_queries'] <= k < self.program['commands'].shape[1]-150
            goal = self.reference[row, k, :2] if self.program['feedback'] else self.targets[row][self.index[row] % len(self.targets[row])]
            target[row], valid[row] = goal, active
            if not active: continue
            delta = goal-q[row, :2]
            if not self.program['feedback'] and np.linalg.norm(delta) < .25:
                self.index[row] += 1; self.pause[row] = 25; reached[row] = True
            if self.pause[row] > 0:
                self.pause[row] -= 1; command[row] = 0; self.previous[row] = 0
                continue
            qw, qx, qy, qz = q[row, 3:7]
            yaw = np.arctan2(2*(qw*qz+qx*qy), 1-2*(qy*qy+qz*qz))
            c, s = np.cos(yaw), np.sin(yaw)
            ex, ey = c*delta[0]+s*delta[1], -s*delta[0]+c*delta[1]
            desired = self.reference[row, k, 2] if self.program['feedback'] else np.arctan2(delta[1], delta[0])
            error = np.arctan2(np.sin(desired-yaw), np.cos(desired-yaw))
            if self.program['feedback']:
                feed = self.program['commands'][row, k]
                value = np.array([feed[0]*np.cos(error)+.8*ex, .8*ey,
                                  feed[2]+1.8*np.sin(error)])
            elif abs(error) > .5:
                value = np.array([0., 0., np.clip(1.8*error, -1., 1.)])
            else:
                value = np.array([np.clip(.7*np.linalg.norm(delta), .12, .45), 0., 1.5*error])
            value = np.clip(value, -LIMITS, LIMITS)
            slew = np.array([.8, .8, 1.5])*self.dt
            value = np.clip(value, self.previous[row]-slew, self.previous[row]+slew)
            command[row] = value; self.previous[row] = value
        return command, target, valid, reached
