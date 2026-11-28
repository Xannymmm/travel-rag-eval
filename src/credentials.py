"""Read an explicitly named macOS Keychain item without logging secrets."""
import subprocess
import sys


def keychain_password(service, account):
    if sys.platform != 'darwin':
        raise RuntimeError('Keychain requires macOS')
    if not all(isinstance(x, str) and x.strip() for x in (service, account)):
        raise ValueError('Service and account are required')
    try:
        result = subprocess.run(
            ['/usr/bin/security', 'find-generic-password', '-s', service,
             '-a', account, '-w'], capture_output=True, timeout=60, check=False)
    except (OSError, subprocess.TimeoutExpired):
        raise RuntimeError('Keychain read failed') from None
    if result.returncode != 0 or not result.stdout.strip():
        raise RuntimeError('Keychain item missing, locked, or access denied')
    return result.stdout.decode('utf-8').rstrip('\r\n')
