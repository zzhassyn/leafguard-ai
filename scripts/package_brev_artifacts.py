"""Package only the submission and artifacts, refusing raw data and links."""
from pathlib import Path
import os
import tarfile
import tempfile


def package_artifacts(root: str | Path = '.', output: str = 'brev_v4_artifacts.tar.gz') -> Path:
    root = Path(root).resolve()
    artifacts = root / 'artifacts'
    submission = root / 'predictions.csv'
    if not artifacts.is_dir() or not submission.is_file():
        raise ValueError('predictions.csv and artifacts/ are required.')
    paths = [submission, *sorted(artifacts.rglob('*'))]
    forbidden = {'data', 'data_synth', 'train.csv', 'test.csv', 'assets.csv', 'test_labels_sandbox.csv'}
    for path in paths:
        relative = path.relative_to(root)
        if path.is_symlink() or not path.resolve().is_relative_to(root):
            raise ValueError(f'Refusing linked artifact: {relative}')
        if any(part.lower() in forbidden for part in relative.parts):
            raise ValueError(f'Refusing raw data in archive: {relative}')
    destination = root / output
    if not destination.resolve().is_relative_to(root) or destination.resolve().is_relative_to(artifacts):
        raise ValueError('Archive output must stay in the project and outside artifacts/.')
    fd, temporary = tempfile.mkstemp(suffix='.tar.gz', dir=root)
    os.close(fd)
    try:
        with tarfile.open(temporary, 'w:gz') as archive:
            for path in paths:
                if path.is_file():
                    archive.add(path, arcname=path.relative_to(root).as_posix(), recursive=False)
        with tarfile.open(temporary) as archive:
            assert all(member.name == 'predictions.csv' or member.name.startswith('artifacts/') for member in archive)
        os.replace(temporary, destination)
    finally:
        Path(temporary).unlink(missing_ok=True)
    return destination


if __name__ == '__main__':
    print(package_artifacts())
