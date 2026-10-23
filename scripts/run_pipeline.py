"""Run the MobUpps assignment workflow from a single command.

Usage:
    python -m scripts.run_pipeline --data-dir data --output-dir reports
    python -m scripts.run_pipeline --skip-eda --user-id u_000000

The evaluation script independently builds its train/test splits from raw data.
The signal export is for inspection and inference; it is not reused as test data.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run(module: str, *args: str) -> None:
    command = [sys.executable, '-m', module, *args]
    print(f'\n>>> {" ".join(command)}', flush=True)
    subprocess.run(command, cwd=ROOT, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=Path('data'))
    parser.add_argument('--output-dir', type=Path, default=Path('reports'))
    parser.add_argument('--user-id', type=str, default=None)
    parser.add_argument('--n', type=int, default=10)
    parser.add_argument('--skip-eda', action='store_true')
    parser.add_argument('--skip-evaluation', action='store_true')
    args = parser.parse_args()

    data_dir = args.data_dir.resolve()
    output_dir = args.output_dir.resolve()
    missing = [name for name in ('users.csv', 'apps.csv', 'interactions.csv')
               if not (data_dir / name).is_file()]
    if missing:
        parser.error(f'Missing files in {data_dir}: {", ".join(missing)}')

    if not args.skip_eda:
        run('scripts.eda', '--data-dir', str(data_dir),
            '--output-dir', str(output_dir / 'eda'))

    run('scripts.build_signals', '--data-dir', str(data_dir),
        '--output-dir', str(output_dir / 'signals'))

    model_args = ['--data-dir', str(data_dir),
                  '--signals', str(output_dir / 'signals' / 'positive_user_app.csv'),
                  '--n', str(args.n)]
    if args.user_id:
        model_args.extend(['--user-id', args.user_id])
    run('scripts.run_model', *model_args)

    if not args.skip_evaluation:
        run('scripts.evaluate_models', '--data-dir', str(data_dir),
            '--output-dir', str(output_dir / 'evaluation'))

    print('\nPipeline completed. Outputs:', output_dir, flush=True)


if __name__ == '__main__':
    main()
