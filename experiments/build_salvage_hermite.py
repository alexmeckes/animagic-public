"""Build periodic Hermite slopes in the target engine's native bone space."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline


def build(source: Path, output: Path):
    clip = json.loads(source.read_text())
    for track in clip['tracks']:
        times = np.asarray(track['times'], dtype=float)
        values = np.asarray(track['values'], dtype=float)
        if len(times) < 2 or np.any(np.diff(times) <= 0):
            raise ValueError('Expected at least two strictly ordered keys')
        if values.shape[1] == 4:
            for i in range(1, len(values)):
                if values[i] @ values[i - 1] < 0:
                    values[i] *= -1
        if not np.allclose(values[0], values[-1], atol=1e-5, rtol=0):
            raise ValueError(f"Nonclosing track: {track['bone']}")
        if abs(times[0]) > 1e-6 or abs(times[-1] - clip['duration']) > 1e-5:
            raise ValueError('Expected explicit start and closure keys')
        times[-1] = clip['duration']
        values[-1] = values[0]
        track['times'] = times.tolist()
        track['values'] = values.tolist()
        track['slopes'] = CubicSpline(times, values, axis=0, bc_type='periodic')(times, 1).tolist()
    clip['interpolation'] = 'periodic component Hermite; normalized quaternion result'
    output.write_text(json.dumps(clip, separators=(',', ':')) + '\n')


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('source', type=Path); p.add_argument('output', type=Path)
    args = p.parse_args(); build(args.source, args.output)
