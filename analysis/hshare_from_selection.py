"""ensemble_weights.json에서 make_final.py의 H 총량·모양 비중을 다시 계산해 출력한다.
총량은 E1~E4·pool·pool01·c3·bday, 모양은 E1~E4의 H 가중 평균이다."""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PATH = ROOT / 'modules/individual_prediction/fixed_weights/ensemble_weights.json'


def main():
    path = PATH
    d = json.loads(path.read_text(encoding='utf-8'))
    sets = {k: d['selection'][k] for k in ('E1', 'E2', 'E3', 'E4')}
    sets.update({k: d['ens600']['selection'][k] for k in ('F1', 'F2', 'F3', 'F4')})
    sets.update({k: d[f'{k}_selection'] for k in ('pool', 'pool01', 'c3', 'bday')})
    lv = {k: float(v['level_weights'].get('H', 0.)) for k, v in sets.items()}
    sh = {k: float(v['shape_weights'].get('H', 0.)) for k, v in sets.items()}
    print(f'[hshare] {path.relative_to(ROOT)}')
    for k in sets:
        print(f'[hshare]   {k:7s} H 총량 가중 {lv[k]:.3f} · H 모양 가중 {sh[k]:.3f}')
    wl = np.mean([lv[k] for k in ('E1', 'E2', 'E3', 'E4', 'pool', 'pool01', 'c3', 'bday')])
    ws = np.mean([sh[k] for k in ('E1', 'E2', 'E3', 'E4')])
    fam_l = {'ens': np.mean([lv[k] for k in ('E1', 'E2', 'E3', 'E4')]), 'ens600': np.mean([lv[k] for k in ('F1', 'F2', 'F3', 'F4')]),
             'pool': lv['pool'], 'pool01': lv['pool01'], 'c3': lv['c3'], 'bday': lv['bday']}
    fam_s = {'ens': np.mean([sh[k] for k in ('E1', 'E2', 'E3', 'E4')]), 'ens600': np.mean([sh[k] for k in ('F1', 'F2', 'F3', 'F4')]), 'pool': sh['pool'], 'pool01': sh['pool01']}
    print(f'[hshare] wl = 여덟 벌 (E1~E4·pool·pool01·c3·bday) H 총량 가중 평균 = {wl:.4f} → make_final.py 의 H_WL 0.451')
    print(f'[hshare] ws = 네 벌 (E1~E4) H 모양 가중 평균 = {ws:.4f} → make_final.py 의 H_WS 0.376')
    print(f'[hshare] 견줄 값: 여섯 계열 같은 비중 총량 {np.mean(list(fam_l.values())):.4f} · 네 계열 같은 비중 모양 {np.mean(list(fam_s.values())):.4f}')


if __name__ == '__main__':
    main()
