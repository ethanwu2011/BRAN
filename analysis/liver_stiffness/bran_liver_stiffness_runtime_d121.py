"""Run helpers for the D121 liver stiffness study (code hashing, failure records, lock)."""

from contextlib import contextmanager
import ast
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
LOCK = Path('/private/tmp/bran_retinal_extraction_v1.lock')
CONTRACT = ROOT / 'BRAN_CLINICAL_DISCOVERY_2026-10-06/D121_LIVER_STIFFNESS_CONTRACT.txt'
CONTRACT_SHA256 = '165f655f2802a75ea4857259688098ce7643a841c56ab597b7422cb06313ca4f'
ERROR = 'bran_d121_lifecycle_invalid'


def require(condition):
    if not bool(condition):
        raise ValueError(ERROR) from None


def regular(path):
    path = Path(path)
    require(path.is_file() and not path.is_symlink() and path.stat().st_nlink == 1)


def sha(path):
    regular(path)
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def read_json(path):
    regular(path)
    require(Path(path).stat().st_size <= 8_000_000)

    def unique(pairs):
        out = {}
        for key, value in pairs:
            require(key not in out)
            out[key] = value
        return out

    with Path(path).open(encoding='utf-8') as stream:
        result = json.load(stream, object_pairs_hook=unique,
                           parse_constant=lambda _: require(False))
    require(type(result) is dict)
    return result


def same_json(left, right):
    """Compare two values as JSON, so True and 1 count as different, unlike Python equality."""
    try:
        return json.dumps(left, sort_keys=True, allow_nan=False) == json.dumps(
            right, sort_keys=True, allow_nan=False)
    except (ValueError, TypeError):
        return False


def write_json(path, value):
    path = Path(path)
    require(type(value) is dict and path.parent.is_dir()
            and not path.parent.is_symlink() and not path.exists()
            and not path.is_symlink())
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, 'w', encoding='utf-8') as stream:
        json.dump(value, stream, sort_keys=True, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())


def make_output(path):
    path = Path(path)
    require(path.parent.is_dir() and not path.parent.is_symlink()
            and not path.exists() and not path.is_symlink())
    path.mkdir(mode=0o700)


def progress(out, phase):
    require(phase in {'authentication', 'first_projection', 'second_projection',
                      'first_inference', 'second_inference', 'private_replay',
                      'post_authentication', 'completed'})
    pending = Path(out) / 'progress.next.json'
    write_json(pending, {'phase': phase, 'patient_content_emitted': False})
    os.replace(pending, Path(out) / 'progress.json')


def code_closure(seeds):
    """Hash the listed local Python files and their local imports without importing them."""
    pending = [Path(name) for name in seeds]
    found = {}
    while pending:
        name = pending.pop()
        require(not name.is_absolute() and '..' not in name.parts)
        key = name.as_posix()
        if key in found:
            continue
        path = ROOT / name
        regular(path)
        require(path.resolve().is_relative_to(ROOT.resolve()))
        source = path.read_text(encoding='utf-8')
        found[key] = sha(path)
        for node in ast.walk(ast.parse(source, filename=key)):
            if isinstance(node, ast.Import):
                modules = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                modules = [node.module]
            else:
                continue
            for module in modules:
                relative = Path(*module.split('.')).with_suffix('.py')
                if (ROOT / relative).is_file():
                    pending.append(relative)
    return dict(sorted(found.items()))


def admission(path, stage, code):
    require(sha(CONTRACT) == CONTRACT_SHA256)
    value = read_json(path)
    require(set(value) == {'stage', 'contract_sha256', 'code_sha256',
                           'main_review', 'independent_review', 'synthetic_tests_passed'}
            and value['stage'] == stage
            and value['contract_sha256'] == CONTRACT_SHA256
            and value['code_sha256'] == code
            and value['main_review'] is True
            and value['independent_review'] is True
            and value['synthetic_tests_passed'] is True)
    return sha(path)


def failure(out, phase, error):
    """Save a failure record with code locations only. Exception messages, source records and local variables are never saved."""
    sites = []
    trace = error.__traceback__
    while trace is not None:
        path = Path(trace.tb_frame.f_code.co_filename)
        if path.is_absolute() and path.is_relative_to(ROOT) and path.suffix == '.py':
            sites.append({'file': path.relative_to(ROOT).as_posix(),
                          'line': int(trace.tb_lineno)})
        trace = trace.tb_next
    allowed = {'ValueError', 'TypeError', 'KeyError', 'OSError', 'RuntimeError',
               'PermissionError', 'FileNotFoundError', 'MemoryError', 'IndexError',
               'AssertionError', 'ImportError', 'AttributeError', 'OverflowError'}
    category = type(error).__name__
    if not (Path(out) / 'completed.json').exists() and not (Path(out) / 'failure.json').exists():
        write_json(Path(out) / 'failure.json', {
            'status': 'technical_failure', 'phase': phase,
            'error_class': category if category in allowed else 'other',
            'code_sites': sites[-5:], 'patient_content_emitted': False})


@contextmanager
def quiet_lock():
    """Take the BRAN heavy-job lock, cap numerical threads at two and silence output at the descriptor level."""
    import fcntl
    from threadpoolctl import threadpool_limits
    for name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS',
                 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        os.environ[name] = '2'
    with LOCK.open('a+b') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError('d121_lock_busy') from None
        sys.stdout.flush()
        sys.stderr.flush()
        saved = (os.dup(1), os.dup(2))
        try:
            with open(os.devnull, 'w') as null, threadpool_limits(limits=2):
                os.dup2(null.fileno(), 1)
                os.dup2(null.fileno(), 2)
                try:
                    yield
                finally:
                    sys.stdout.flush()
                    sys.stderr.flush()
        finally:
            os.dup2(saved[0], 1)
            os.dup2(saved[1], 2)
            os.close(saved[0])
            os.close(saved[1])


def cli(operation):
    try:
        with quiet_lock():
            result = operation()
        print(json.dumps(result, sort_keys=True, allow_nan=False))
        return 0
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception as error:
        busy = type(error) is ValueError and error.args == ('d121_lock_busy',)
        print(json.dumps({'status': 'busy_no_execution' if busy else 'technical_failure',
                          'patient_content_emitted': False}, sort_keys=True))
        return 2 if busy else 1
