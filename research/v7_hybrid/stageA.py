# -*- coding: utf-8 -*-
"""stageA.py - MIDI-level comparison of the v3b and v5 melody layers.

Everything here is measured, not assumed:
  * which notes differ between the two melody lines
  * rhythmic regularity (grid deviation, IOI spread)
  * note-length variety and legato overlap
  * whether the melody locks to the bass onsets
"""
# --- project layout (this file lives in research/<stage>/) ---
import os as _os

_HERE = _os.path.dirname(_os.path.abspath(__file__))
_PROJ = _os.path.dirname(_os.path.dirname(_HERE))
_DATA = _os.path.join(_PROJ, "data")

import mido

NAMES = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']
ONE = _DATA
V3B = ONE + r'\1m34-2m03transcription_rhythm_v3b.mid'
V5 = ONE + r'\1m34-2m03transcription_rhythm_v5.mid'
MEL_TOP_MIN = 67
P = 0.24192
T0 = 0.2373


def pn(p):
    return f'{NAMES[p % 12]}{p // 12 - 1}'


def notes_of(path):
    m = mido.MidiFile(path)
    t = 0.0
    op = {}
    out = []
    for msg in m:
        t += msg.time
        if msg.type == 'note_on' and msg.velocity > 0:
            op.setdefault(msg.note, []).append((t, msg.velocity))
        elif msg.type == 'note_off' or (msg.type == 'note_on' and msg.velocity == 0):
            q = op.get(msg.note)
            if q:
                on, v = q.pop(0)
                out.append((on, t, msg.note, v))
    return sorted(out)


def split(path):
    groups = {}
    for on, off, p, v in notes_of(path):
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


def stats(name, mel):
    ps = [x[2] for x in mel]
    ons = [x[0] for x in mel]
    durs = [x[1] - x[0] for x in mel]
    ioi = [ons[i + 1] - ons[i] for i in range(len(ons) - 1)]
    ivs = [ps[i + 1] - ps[i] for i in range(len(ps) - 1)]
    aiv = [abs(x) for x in ivs]

    # grid deviation: distance of every onset to the nearest 0.24192 grid line
    dev = []
    for t in ons:
        k = round((t - T0) / P)
        dev.append(abs(t - (T0 + k * P)))

    mean = sum(durs) / len(durs)
    var = sum((d - mean) ** 2 for d in durs) / len(durs)
    cv = (var ** 0.5) / mean

    # legato: does a note still sound when the next one starts?
    legato = sum(1 for i in range(len(mel) - 1) if mel[i][1] > mel[i + 1][0] + 0.001)

    print(f'===== {name} =====')
    print(f'  notes                 {len(mel)}')
    print(f'  duration mean / sd    {mean * 1000:.0f} ms / {var ** 0.5 * 1000:.0f} ms'
          f'   (CV {cv:.2f})')
    print(f'  duration range        {min(durs) * 1000:.0f} .. {max(durs) * 1000:.0f} ms')
    print(f'  distinct durations    {len(set(round(d, 3) for d in durs))}')
    print(f'  legato overlaps       {legato}/{len(mel) - 1}')
    print(f'  onset grid dev  mean  {sum(dev) / len(dev) * 1000:.1f} ms'
          f'   max {max(dev) * 1000:.1f} ms')
    print(f'  IOI  mean / CV        {sum(ioi) / len(ioi) * 1000:.0f} ms'
          f' / {((sum((x - sum(ioi) / len(ioi)) ** 2 for x in ioi) / len(ioi)) ** 0.5) / (sum(ioi) / len(ioi)):.2f}')
    print(f'  mean |interval|       {sum(aiv) / len(aiv):.2f} semitones')
    print(f'  steps <=2             {sum(1 for x in aiv if x <= 2)}/{len(aiv)}')
    print(f'  leaps >=5             {sum(1 for x in aiv if x >= 5)}/{len(aiv)}')
    print(f'  largest leap          {max(aiv)}')
    print(f'  same pitch repeats    {sum(1 for x in aiv if x == 0)}')
    print()
    return dict(mel=mel, ps=ps, ons=ons, durs=durs, dev=dev)


def main():
    m3, b3 = split(V3B)
    m5, b5 = split(V5)
    s3 = stats('v3b melody', m3)
    s5 = stats('v5  melody', m5)

    print('===== melody-bass lock (onset coincidence) =====')
    for nm, mel, bass in (('v3b', m3, b3), ('v5', m5, b3)):
        bon = [x[0] for x in bass]
        near = []
        for t in [x[0] for x in mel]:
            d = min(abs(t - bt) for bt in bon)
            near.append(d)
        close = sum(1 for d in near if d <= 0.012)
        print(f'  {nm}: {close}/{len(near)} melody onsets within 12 ms of a bass'
              f' onset; median gap {sorted(near)[len(near) // 2] * 1000:.0f} ms;'
              f' mean {sum(near) / len(near) * 1000:.0f} ms')
    print()

    print('===== note-by-note diff (nearest onset within 150 ms) =====')
    print(f"{'v3b t':>8} {'pitch':>5} {'v5 t':>8} {'pitch':>5}  {'dt ms':>7}  change")
    used = set()
    diffs = []
    for on3, off3, p3, _ in m3:
        best = None
        for i, (on5, off5, p5, _) in enumerate(m5):
            if i in used:
                continue
            d = abs(on5 - on3)
            if best is None or d < best[0]:
                best = (d, i)
        if best and best[0] <= 0.150:
            d, i = best
            used.add(i)
            on5, off5, p5, _ = m5[i]
            if p5 != p3:
                diffs.append((on3, p3, on5, p5, d))
                print(f'{on3:8.3f} {pn(p3):>5} {on5:8.3f} {pn(p5):>5}'
                      f'  {(on5 - on3) * 1000:+7.0f}  {pn(p3)} -> {pn(p5)}')
    print(f'\n  pitch changes: {len(diffs)}')
    extra = [m5[i] for i in range(len(m5)) if i not in used]
    print(f'  v5 notes with no v3b partner: {len(extra)}')
    for on5, off5, p5, _ in extra:
        print(f'    {on5:8.3f}  {pn(p5)}')


if __name__ == '__main__':
    main()
