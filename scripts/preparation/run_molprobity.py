"""Run local Phenix validation explicitly, preserving inputs and run evidence."""
import argparse
from datetime import datetime
from zoneinfo import ZoneInfo
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time


def sha256(path):
    """Compute the hexadecimal SHA-256 digest of a file on disk.

    Args:
        path: Input `path` value.
    """
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    """Execute the command-line workflow entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phenix-root', type=Path, required=True)
    parser.add_argument('--phenix-version', required=True)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--details', action='store_true', help='Also save residue-level rotamer and all-atom clash JSON.')
    parser.add_argument('--keep-hydrogens', action='store_true', help='Keep input hydrogens and evaluate nuclear X-H distances instead of regenerating with Reduce.')
    args = parser.parse_args()
    root, model, output = (p.resolve() for p in (args.phenix_root, args.model, args.output_dir))
    executable = root / 'bin' / 'phenix.molprobity'
    for path in (model, executable):
        if not path.is_file():
            parser.error(f'Missing file: {path}')
    output.mkdir(parents=True, exist_ok=False)
    command = [
        str(executable),
        str(model),
        f"molprobity.keep_hydrogens={'True' if args.keep_hydrogens else 'False'}",
        'pdb_interpretation.flip_symmetric_amino_acids=False',
        'output.coot=False',
        'output.probe_dots=False',
        'output.prefix=molprobity',
    ]
    if args.keep_hydrogens:
        command.append('pdb_interpretation.use_neutron_distances=True')
    env = os.environ.copy()
    env.update(PHENIX=str(root), PHENIX_PREFIX=str(root), PHENIX_VERSION=args.phenix_version)
    env['PATH'] = os.pathsep.join([str(root/'phenix_bin'), str(root/'bin'), env.get('PATH', '')])
    hydrogen_policy = (
        'Retain prepared nuclear hydrogens (keep_hydrogens=True, use_neutron_distances=True, nuclear=True); input unchanged.'
        if args.keep_hydrogens
        else 'Request regenerated hydrogens for clash analysis; input unchanged.'
    )
    manifest = {'schema_version': 1, 'status': 'running',
                'started_at': datetime.now(ZoneInfo('Asia/Tokyo')).isoformat(),
                'input': str(model), 'input_sha256': sha256(model),
                'executable': str(executable), 'dispatcher_sha256': sha256(executable),
                'phenix_version': args.phenix_version, 'command': command, 'cwd': str(output),
                'keep_hydrogens': bool(args.keep_hydrogens),
                'hydrogen_policy': hydrogen_policy,
                'scope': 'Model-only validation; no diffraction data or R-factor calculation requested.'}
    manifest_path = output/'run.json'
    manifest_path.write_text(json.dumps(manifest, indent=2)+'\n')
    start = time.monotonic()
    try:
        with (output/'molprobity.log').open('x') as log:
            result = subprocess.run(command, cwd=output, env=env, stdout=log, stderr=subprocess.STDOUT)
        manifest.update(returncode=result.returncode,
                        status='completed' if result.returncode == 0 else 'failed')
        if args.details and result.returncode == 0:
            manifest['detail_runs'] = []
            clash_opts = (
                ['keep_hydrogens=True', 'do_flips=False', 'nuclear=True']
                if args.keep_hydrogens
                else ['keep_hydrogens=False', 'do_flips=False', 'nuclear=False']
            )
            for tool, options in [
                ('phenix.rotalyze', ['outliers_only=False']),
                ('phenix.clashscore', clash_opts),
            ]:
                label = tool.split('.')[-1]
                detail_command = [str(root/'bin'/tool), str(model), *options,
                                  '--json', '--json-filename', label+'.json']
                with (output/(label+'.log')).open('x') as log:
                    detail = subprocess.run(detail_command, cwd=output, env=env,
                                            stdout=log, stderr=subprocess.STDOUT)
                manifest['detail_runs'].append({'command': detail_command, 'returncode': detail.returncode})
                if detail.returncode != 0:
                    manifest.update(status='failed', returncode=detail.returncode)
                    break
            if manifest['status'] != 'failed' and not args.keep_hydrogens:
                audit_script = Path(__file__).resolve().with_name('audit_reduce_hydrogens.py')
                audit_command = [
                    str(root/'bin'/'phenix.python'),
                    str(audit_script),
                    '--model', str(model),
                    '--output', str(output/'hydrogen_audit.json'),
                ]
                with (output/'hydrogen_audit.log').open('x') as log:
                    audit_proc = subprocess.run(audit_command, cwd=output, env=env,
                                                stdout=log, stderr=subprocess.STDOUT)
                manifest['detail_runs'].append({'command': audit_command, 'returncode': audit_proc.returncode})
                if audit_proc.returncode != 0:
                    manifest.update(status='failed', returncode=audit_proc.returncode)
    except Exception as error:
        manifest.update(status='failed', error=type(error).__name__)
        raise
    finally:
        manifest['elapsed_seconds'] = time.monotonic()-start
        manifest['input_unchanged'] = sha256(model) == manifest['input_sha256']
        manifest['outputs'] = {p.name: sha256(p) for p in output.iterdir()
                               if p.is_file() and p != manifest_path}
        manifest_path.write_text(json.dumps(manifest, indent=2)+'\n')
    print(json.dumps({'status':manifest['status'], 'returncode':manifest['returncode'],
                      'output_dir':str(output), 'input_unchanged':manifest['input_unchanged']}))
    raise SystemExit(manifest['returncode'])


if __name__ == '__main__':
    main()
