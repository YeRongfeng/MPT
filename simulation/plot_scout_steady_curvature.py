"""Inspect actual constant-command arcs against their measured circle fits."""
import argparse
import json

import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trials')
    parser.add_argument('output')
    args = parser.parse_args()
    payload = json.load(open(args.trials))
    figure, axes = plt.subplots(3, 2, figsize=(10, 12))
    for ax, row in zip(axes.ravel(), payload['trials']):
        points = np.array([[s['x'], s['y']] for s in row['samples']])
        t = np.array([s['t'] for s in row['samples']])
        selected = t >= payload['scope']['steady_begin_s']
        ax.plot(points[~selected, 0], points[~selected, 1], color='gray', label='warm-up')
        ax.plot(points[selected, 0], points[selected, 1], color='#2266aa', label='measured steady window')
        fit = row['steady_circle']['circle']
        center = np.asarray(fit['center_xy_m'])
        phase = np.unwrap(np.arctan2(points[selected, 1]-center[1], points[selected, 0]-center[0]))
        theta = np.linspace(phase[0], phase[-1], 200)
        curve = center+fit['radius_m']*np.column_stack([np.cos(theta), np.sin(theta)])
        ax.plot(curve[:, 0], curve[:, 1], '--', color='#cc5533', label='global circle fit')
        ax.set_title(f"v_cmd={row['command_v_mps']:.3f}, w_cmd={row['command_omega_radps']:.3f}\n"
                     f"v_actual={fit['geometric_speed_mps']:.3f}, R_fit={fit['radius_m']:.3f} m")
        ax.set_aspect('equal', adjustable='datalim')
        ax.set(xlabel='world x (m)', ylabel='world y (m)')
        ax.grid(alpha=.25)
    axes[0, 0].legend(fontsize=7)
    figure.suptitle('Flat ground; constant inputs; no path-following controller')
    figure.tight_layout()
    figure.savefig(args.output, dpi=140)
    plt.close(figure)


if __name__ == '__main__':
    main()
