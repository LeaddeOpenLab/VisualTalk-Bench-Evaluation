"""Original coverage_aware_jerk_v2: mean absolute coordinate third difference."""
from statistics import mean
from presentation_bench.common.data import number, result


def validate_motion(motion):
    number(motion['fps'], 'fps', 0.000001)
    positions = motion['positions']
    valid = motion.get('valid')
    if valid is not None and (len(valid) != len(positions) or any(type(v) is not bool for v in valid)):
        raise ValueError('motion.valid must contain one boolean per frame')
    if not positions or not positions[0]:
        raise ValueError('motion must have frames and joints')
    joints = len(positions[0])
    for frame in positions:
        if len(frame) != joints:
            raise ValueError('motion joint count must be constant')
        for point in frame:
            if len(point) != 3:
                raise ValueError('motion coordinates must be xyz')
            for value in point:
                number(value, 'motion coordinate')


def score_sample(sample):
    motion = sample["observations"].get("motion")
    if motion:
        validate_motion(motion)
    if not motion or len(motion["positions"]) < 4:
        return result(unit="position_unit/s^3", direction="lower", reason="need at least four pose frames")
    frames, fps = motion["positions"], motion["fps"]
    values = []; valid_windows = 0
    valid = motion.get('valid', [True] * len(frames))
    for index, (a, b, c, d) in enumerate(zip(frames, frames[1:], frames[2:], frames[3:])):
        if not all(valid[index:index+4]):
            continue
        valid_windows += 1
        for joint in range(len(a)):
            for axis in range(3):
                values.append(abs(d[joint][axis] - 3*c[joint][axis] + 3*b[joint][axis] - a[joint][axis]) * fps**3)
    windows = len(frames)-3; observed = mean(values) if values else None
    return result(observed if valid_windows==windows else None, n=len(values),
                  unit=f"{motion.get('position_unit', 'unspecified')}/s^3", direction="lower",
                  reason='incomplete pose windows; observed_value is partial, not full-video Jerk' if valid_windows<windows else None,
                  details={'protocol_version':'coverage_aware_jerk_v2',
                           'valid_frames':sum(valid), 'total_frames':len(frames),
                           'valid_frame_fraction':sum(valid)/len(frames),
                           'valid_windows':valid_windows, 'total_windows':windows,
                           'window_coverage':valid_windows/windows, 'observed_value':observed,
                           'fps':fps, 'model_sha256':motion.get('model_sha256'),
                           'min_visibility':motion.get('min_visibility'),
                           'joints':motion.get('joints'), 'joint_count':len(frames[0]),
                           'coordinate_system':motion.get('coordinate_system','unspecified'),
                           'resampling':motion.get('resampling','unspecified'),
                           'method':'mean_absolute_coordinate_third_difference',
                           'limitation':'Low Jerk alone does not establish natural motion; a frozen pose also has zero Jerk.'})

