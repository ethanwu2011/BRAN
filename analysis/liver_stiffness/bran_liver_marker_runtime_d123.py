"""Run helpers for the D123 liver-marker question (code hashing, failure records, lock)."""

from contextlib import contextmanager
import ast
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
LOCK = Path('/private/tmp/bran_retinal_extraction_v1.lock')
CONTRACT = ROOT / 'BRAN_CLINICAL_DISCOVERY_2026-10-06/D123_LIVER_MARKER_INTERPRETATION_CONTRACT.txt'
CONTRACT_SHA256 = 'd57bb389dbfbc8d74617852edf99a7cf3324ef1ba165084bf656ce54b29bf319'
ERROR = 'bran_d123_liver_marker_lifecycle_invalid'
_ALLOWED_EXCEPTIONS = (ValueError, TypeError, KeyError, OSError, RuntimeError,
                       PermissionError, FileNotFoundError, MemoryError, IndexError,
                       AssertionError, ImportError, AttributeError, OverflowError)


def require(condition):
    if not bool(condition):
        raise ValueError(ERROR) from None


def regular(path):
    path = Path(path)
    require(path.is_file() and not path.is_symlink() and path.stat().st_nlink == 1)


def sha(path):
    regular(path)
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def sha_stream(stream):
    digest = hashlib.sha256()
    for block in iter(lambda: stream.read(1 << 20), b''):
        digest.update(block)
    return digest.hexdigest()


def read_json(path):
    regular(path)
    require(Path(path).stat().st_size <= 8_000_000)

    def unique(pairs):
        result = {}
        for key, value in pairs:
            require(key not in result)
            result[key] = value
        return result

    with Path(path).open(encoding='utf-8') as stream:
        result = json.load(stream, object_pairs_hook=unique,
                           parse_constant=lambda _value: require(False))
    require(type(result) is dict)
    return result


def same_json(left, right):
    try:
        return json.dumps(left, sort_keys=True, allow_nan=False) == json.dumps(
            right, sort_keys=True, allow_nan=False)
    except (TypeError, ValueError):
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


def verify_output(path, names):
    path = Path(path)
    require(path.is_dir() and not path.is_symlink()
            and path.stat().st_mode & 0o777 == 0o700
            and {item.name for item in path.iterdir()} == set(names))
    for name in names:
        item = path / name
        regular(item)
        require(item.stat().st_mode & 0o777 == 0o600)


def progress(out, phase):
    require(phase in {
        'authentication', 'first_projection', 'second_projection',
        'private_replay', 'post_authentication', 'first_inference',
        'second_inference', 'completed',
    })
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
        require(path.resolve().is_relative_to(ROOT))
        text = path.read_text(encoding='utf-8')
        found[key] = sha(path)
        for node in ast.walk(ast.parse(text, filename=key)):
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
    require(set(value) == {
        'stage', 'contract_sha256', 'code_sha256', 'main_review',
        'independent_review', 'synthetic_tests_passed',
    } and value['stage'] == stage
       and value['contract_sha256'] == CONTRACT_SHA256
       and value['code_sha256'] == code
       and value['main_review'] is True
       and value['independent_review'] is True
       and value['synthetic_tests_passed'] is True)
    return sha(path)


def failure(out, phase, error, code_paths):
    """Save a failure record with a few code locations and the exception class, never its message."""
    sites = []
    trace = error.__traceback__
    while trace is not None:
        path = Path(trace.tb_frame.f_code.co_filename)
        if (path.is_absolute() and path.resolve().is_relative_to(ROOT)
                and path.suffix == '.py'):
            relative = path.resolve().relative_to(ROOT).as_posix()
            if relative in code_paths:
                sites.append({'file': relative,
                              'function': trace.tb_frame.f_code.co_name,
                              'line': int(trace.tb_lineno)})
        trace = trace.tb_next
    category = next((cls.__name__ for cls in _ALLOWED_EXCEPTIONS
                     if type(error) is cls), 'other')
    out = Path(out)
    if not (out / 'completed.json').exists() and not (out / 'failure.json').exists():
        write_json(out / 'failure.json', {
            'status': 'technical_failure', 'phase': phase,
            'error_class': category, 'code_sites': sites[-12:],
            'patient_content_emitted': False,
        })


@contextmanager
def quiet_lock():
    """Take the BRAN heavy-job lock, cap numerical threads and silence output at the descriptor level."""
    import fcntl
    from threadpoolctl import threadpool_limits
    for name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS',
                 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        os.environ[name] = '2'
    with LOCK.open('a+b') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError('d123_liver_marker_lock_busy') from None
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
        busy = type(error) is ValueError and error.args == ('d123_liver_marker_lock_busy',)
        print(json.dumps({
            'status': 'busy_no_execution' if busy else 'technical_failure',
            'patient_content_emitted': False,
        }, sort_keys=True))
        return 2 if busy else 1
