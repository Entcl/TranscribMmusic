# -*- coding: utf-8 -*-
"""verify7.py - does the hybrid really keep v3b's life and take v5's pitches?

Measures the same quantities used in the original analysis, on v3b, v5 and v7,
so the three can be compared directly.
"""
# --- project layout (this file lives in research/<stage>/) ---
import os as _os

_HERE = _os.path.dirname(_os.path.abspath(__file__))
_PROJ = _os.path.dirname(_os.path.dirname(_HERE))
_DATA = _os.path.join(_PROJ, "data")

import sys
import wave

import numpy as np

sys.path.insert(0, _PROJ)
import mido

ONE = _DATA
FILES = [('v3b', ONE + r'\1m34-2m03transcription_rhythm_v3b.mid'),
         ('v5', ONE + r'\1m34-2m03transcription_rhythm_v5.mid'),
         ('v7', ONE + r'\1m34-2m03transcription_hybrid_v7.mid')]
P, T0 = 0.24192, 0.2373
MEL_TOP_MIN = 67
NAMES = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']


def pn(p):
    return f'{NAMES[int(p) % 12]}{int(p) // 12 - 1}'


def notes_of(path):
    m = mido.MidiFile(path)
    t = 0.0
    op = {}
    out = []
    for msg in m:
        t += msg.time
        if msg.type == 'note_on' and msg.velocity > 0:
            op.setdefault((msg.channel, msg.note), []).append((t, msg.velocity))
        elif msg.type == 'note_off' or (msg.type == 'note_on' and msg.velocity == 0):
            q = op.get((msg.channel, msg.note))
            if q:
                ton, vel = q.pop(0)
                out.append((ton, t, msg.note, vel))
    return sorted(out)


def split(notes):
    groups = {}
    for on, off, p, v in notes:
        groups.setdefault(round(on, 4), []).append((on, off, p, v))
    mel, bass = [], []
    for on in sorted(groups):
        g = sorted(groups[on], key=lambda z: z[2])
        if g[-1][2] >= MEL_TOP_MIN:
            bass.extend(g[:-1])
            mel.append(g[-1])
        else:
            bass.extend(g)
    return sorted(mel), sorted(bass)


def stats(mel, bass):
    on = np.array([x[0] for x in mel])
    dur = np.array([x[1] - x[0] for x in mel])
    pit = np.array([x[2] for x in mel])
    vel = np.array([x[3] for x in mel])
    gaps = []
    for i in range(len(mel) - 1):
        gaps.append((on[i + 1] - mel[i][1]) * 1000)
    gaps = np.array(gaps)

    def phase(t):
        s = (t - T0) / P
        return (s - np.round(s)) * P * 1000

    ph_m = phase(on)
    ph_b = phase(np.array([x[0] for x in bass]))
    iv = np.abs(np.diff(pit))
    turns = sum(1 for i in range(1, len(pit) - 1)
                if np.sign(pit[i] - pit[i - 1]) != np.sign(pit[i + 1] - pit[i]))
    cover = sum(x[1] - x[0] for x in mel) / (on[-1] + dur[-1] - on[0])
    return {
        'n': len(mel), 'n_bass': len(bass),
        'dur_mean': dur.mean() * 1000, 'dur_sd': dur.std() * 1000,
        'dur_cv': dur.std() / dur.mean(),
        'n_distinct': len(set(np.round(dur, 3))),
        'n_long': int((dur >= 0.6).sum()),
        'max_dur': dur.max() * 1000,
        'ph_m': np.median(ph_m), 'ph_m_sd': ph_m.std(),
        'ph_b': np.median(ph_b), 'ph_b_sd': ph_b.std(),
        'ph_in10': 100 * (np.abs(ph_m) <= 10).mean(),
        'legato': int((gaps < 5).sum()), 'gaps_n': len(gaps),
        'gap_med': np.median(gaps), 'gap_clean': int(((gaps >= 15) & (gaps <= 30)).sum()),
        'iv_mean': iv.mean(), 'steps': int((iv <= 2).sum()), 'leaps': int((iv >= 5).sum()),
        'max_leap': iv.max(), 'turns': turns,
        'pitch_mean': pit.mean(), 'cover': 100 * cover,
        'vel_sd': vel.std(),
        'rel_mb': None,
    }


def rel_offset(mel, bass):
    pairs = []
    for on, off, p, v in mel:
        best = None
        for bo, bf, bp, bv in bass:
            d = on - bo
            if abs(d) < 0.120:
                if best is None or abs(d) < abs(best):
                    best = d
        if best is not None:
            pairs.append(best * 1000)
    if not pairs:
        return None, None, 0
    a = np.array(pairs)
    return float(np.median(a)), float(a.std()), len(a)


def main():
    res = {}
    for tag, path in FILES:
        notes = notes_of(path)
        mel, bass = split(notes)
        st = stats(mel, bass)
        st['rel_mb'], st['rel_sd'], st['rel_n'] = rel_offset(mel, bass)
        res[tag] = st
        pcs = {}
        for x in mel:
            pcs[x[2] % 12] = pcs.get(x[2] % 12, 0) + 1
        st['pcs'] = ' '.join(f'{NAMES[k]}{v}' for k, v in sorted(pcs.items()))

    hdr = f"{'metric':<22} {'v3b':>10} {'v5':>10} {'v7':>10}"
    print(hdr)
    print('-' * len(hdr))
    keys = [('melody notes', 'n', '{:d}'), ('bass notes', 'n_bass', '{:d}'),
            ('duration mean ms', 'dur_mean', '{:.0f}'),
            ('duration sd ms', 'dur_sd', '{:.0f}'),
            ('duration CV', 'dur_cv', '{:.2f}'),
            ('distinct durations', 'n_distinct', '{:d}'),
            ('notes >=600ms', 'n_long', '{:d}'),
            ('longest note ms', 'max_dur', '{:.0f}'),
            ('melody phase ms', 'ph_m', '{:+.1f}'),
            ('melody phase sd', 'ph_m_sd', '{:.1f}'),
            ('within 10ms %', 'ph_in10', '{:.0f}'),
            ('bass phase ms', 'ph_b', '{:+.1f}'),
            ('bass phase sd', 'ph_b_sd', '{:.1f}'),
            ('legato gaps', 'legato', '{:d}'),
            ('clean breaks 15-30', 'gap_clean', '{:d}'),
            ('median gap ms', 'gap_med', '{:+.0f}'),
            ('mean interval st', 'iv_mean', '{:.2f}'),
            ('steps <=2 st', 'steps', '{:d}'),
            ('leaps >=5 st', 'leaps', '{:d}'),
            ('largest leap st', 'max_leap', '{:.0f}'),
            ('melodic turns', 'turns', '{:d}'),
            ('mean pitch', 'pitch_mean', '{:.2f}'),
            ('coverage %', 'cover', '{:.0f}'),
            ('velocity sd', 'vel_sd', '{:.1f}'),
            ('mel-bass offset ms', 'rel_mb', '{:+.1f}'),
            ('mel-bass sd ms', 'rel_sd', '{:.1f}')]
    for label, k, fmt in keys:
        row = f'{label:<22}'
        for tag in ('v3b', 'v5', 'v7'):
            v = res[tag][k]
            row += f' {(fmt.format(v) if v is not None else "-"):>10}'
        print(row)
    print(f"\n{'pitch classes':<22}")
    for tag in ('v3b', 'v5', 'v7'):
        print(f'  {tag}: {res[tag]["pcs"]}')

    # direct v3b vs v7 identity check on everything except pitch
    a = notes_of(FILES[0][1])
    c = notes_of(FILES[2][1])
    same_t = sum(1 for x, y in zip(a, c) if abs(x[0] - y[0]) < 1e-6
                 and abs(x[1] - y[1]) < 1e-6)
    same_v = sum(1 for x, y in zip(a, c) if x[3] == y[3])
    diff = [(x[0], x[2], y[2]) for x, y in zip(a, c) if x[2] != y[2]]
    print(f'\nv3b vs v7: {len(a)} vs {len(c)} notes; identical timing {same_t}; '
          f'identical velocity {same_v}; pitches differing {len(diff)}')
    for t, p, q in diff:
        print(f'   at {t:.4f}s  {pn(p)} -> {pn(q)}')


if __name__ == '__main__':
    main()
