#!/usr/bin/env python3
"""Phase 52M: Summarize sweep results into markdown table."""
import json, os, sys, glob

ROOT = os.environ.get('ORBIT_WARS_ROOT', '/mnt/data1/orbit_wars')
EVAL_DIR = f'{ROOT}/results/phase52m_sweep/evals'
OUT_FILE = f'{ROOT}/results/phase52m_sweep/summary.md'

COLS = [
    ('run', 'Run'),
    ('total', 'Total'),
    ('epochs', 'Epochs'),
    ('lr', 'LR'),
    ('early', 'Early%'),
    ('mid', 'Mid%'),
    ('no_hotfix_random_wr', 'no-HF rand WR'),
    ('no_hotfix_active_wr', 'no-HF act WR'),
    ('no_hotfix_draw', 'no-HF draw%'),
    ('capture_sufficient', 'Cap Suff%'),
    ('insufficient', 'Insuff%'),
    ('hotfix_random_wr', 'HF rand WR'),
    ('hotfix_active_wr', 'HF act WR'),
    ('avg_lc', 'avg LC'),
    ('p40', 'owns@40'),
    ('multi_src', 'multi%'),
    ('invalid', 'inv%'),
    ('budget', 'budV%'),
]

def load_all():
    results = []
    for fp in sorted(glob.glob(f'{EVAL_DIR}/*.json')):
        with open(fp) as f:
            data = json.load(f)
        tag = data['run_tag']
        # Parse tag: e.g. "A_baseline" or "s200000_e10_er0p4_mr0p4_er40_lr3e4"
        parts = tag.split('_')
        r = {'run': tag, 'tag': tag}
        r_results = data.get('results', {})

        # Extract metrics
        no_hf_r = r_results.get('no_hotfix_random', {})
        no_hf_a = r_results.get('no_hotfix_active_random', {})
        hf_r = r_results.get('hotfix_random', {})
        hf_a = r_results.get('hotfix_active_random', {})

        r['no_hotfix_random_wr'] = no_hf_r.get('wr', 0)
        r['no_hotfix_active_wr'] = no_hf_a.get('wr', 0)
        r['no_hotfix_draw'] = no_hf_r.get('draw_rate', 0)
        r['capture_sufficient'] = no_hf_r.get('capture_sufficient', 0)
        r['insufficient'] = no_hf_r.get('insufficient_ships', 0)
        r['hotfix_random_wr'] = hf_r.get('wr', 0)
        r['hotfix_active_wr'] = hf_a.get('wr', 0)
        r['avg_lc'] = no_hf_r.get('avg_lc', 0)
        r['p40'] = no_hf_r.get('planets_40', 0)
        r['multi_src'] = no_hf_r.get('multi_src', 0)
        r['invalid'] = no_hf_r.get('invalid_rate', 0)
        r['budget'] = no_hf_r.get('budget_violation', 0)
        r['send_1_5'] = no_hf_r.get('send_1_5_rate', 0)

        # Defaults
        r.setdefault('total', '?'); r.setdefault('epochs', '?')
        r.setdefault('lr', '?'); r.setdefault('early', '?'); r.setdefault('mid', '?')

        results.append(r)

    # Sort by: no-hotfix WR desc, capture_sufficient desc, draw asc
    results.sort(key=lambda x: (
        -x['no_hotfix_random_wr'],
        -x['capture_sufficient'],
        x['no_hotfix_draw'],
        -x['hotfix_random_wr'],
    ))
    return results


def main():
    os.makedirs(os.path.dirname(OUT_FILE), exist_ok=True)
    results = load_all()

    with open(OUT_FILE, 'w') as f:
        f.write('# Phase 52M Sweep Summary\n\n')

        # Table
        headers = [c[1] for c in COLS]
        f.write('| ' + ' | '.join(headers) + ' |\n')
        f.write('|' + '|'.join(['---'] * len(headers)) + '|\n')

        for r in results:
            vals = []
            for key, _ in COLS:
                v = r.get(key, '-')
                if isinstance(v, float):
                    if key in ('invalid', 'budget'):
                        vals.append(f'{v:.3f}')
                    else:
                        vals.append(f'{v:.1f}')
                else:
                    vals.append(str(v))
            f.write('| ' + ' | '.join(vals) + ' |\n')

        f.write('\n')

        # Best no-hotfix
        if results:
            best_no_hf = max(results, key=lambda x: (x['no_hotfix_random_wr'], x['capture_sufficient']))
            f.write('## Best No-Hotfix Checkpoint\n\n')
            f.write(f'- **Run**: `{best_no_hf["run"]}`\n')
            f.write(f'- **WR vs random**: {best_no_hf["no_hotfix_random_wr"]:.1f}%\n')
            f.write(f'- **Capture sufficient**: {best_no_hf["capture_sufficient"]:.1f}%\n')
            f.write(f'- **Draw rate**: {best_no_hf["no_hotfix_draw"]:.1f}%\n')
            f.write(f'- **Send 1-5 ship**: {best_no_hf.get("send_1_5", 0):.0f}%\n')
            f.write(f'- **Planets at step 40**: {best_no_hf["p40"]:.1f}\n\n')

            best_hf = max(results, key=lambda x: (x['hotfix_random_wr'], x['hotfix_active_wr']))
            f.write('## Best Hotfix Checkpoint\n\n')
            f.write(f'- **Run**: `{best_hf["run"]}`\n')
            f.write(f'- **WR vs random**: {best_hf["hotfix_random_wr"]:.1f}%\n')
            f.write(f'- **WR vs active_random**: {best_hf["hotfix_active_wr"]:.1f}%\n')
            f.write(f'- **Avg launches**: {best_hf["avg_lc"]:.1f}\n')

    print(f'Summary written to {OUT_FILE}')

    # Print to stdout too
    print('\n=== Best No-Hotfix ===')
    if results:
        best = max(results, key=lambda x: (x['no_hotfix_random_wr'], x['capture_sufficient']))
        print(f"  {best['run']}: WR={best['no_hotfix_random_wr']:.1f}% cap_suff={best['capture_sufficient']:.1f}% draw={best['no_hotfix_draw']:.1f}%")

    print('\n=== Best Hotfix ===')
    if results:
        best = max(results, key=lambda x: (x['hotfix_random_wr'], x['hotfix_active_wr']))
        print(f"  {best['run']}: WR_rand={best['hotfix_random_wr']:.1f}% WR_act={best['hotfix_active_wr']:.1f}%")


if __name__ == '__main__':
    main()
