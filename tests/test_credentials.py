import subprocess
import unittest
from unittest.mock import patch
from src.credentials import keychain_password

class CredentialsTests(unittest.TestCase):
    @patch('src.credentials.sys.platform', 'darwin')
    @patch('src.credentials.subprocess.run')
    def test_exact_item_and_captured_output(self, run):
        run.return_value = subprocess.CompletedProcess([], 0, b'fixture-only\n', b'')
        self.assertEqual(keychain_password('test-service', 'test-account'), 'fixture-only')
        args, kwargs = run.call_args
        self.assertEqual(args[0], ['/usr/bin/security', 'find-generic-password',
                                  '-s', 'test-service', '-a', 'test-account', '-w'])
        self.assertTrue(kwargs['capture_output'])

    @patch('src.credentials.sys.platform', 'darwin')
    @patch('src.credentials.subprocess.run')
    def test_denial_does_not_leak(self, run):
        run.return_value = subprocess.CompletedProcess([], 1, b'', b'secret-sentinel')
        with self.assertRaises(RuntimeError) as ctx:
            keychain_password('test-service', 'test-account')
        self.assertNotIn('secret-sentinel', str(ctx.exception))

    @patch('src.credentials.sys.platform', 'darwin')
    @patch('src.credentials.subprocess.run', side_effect=subprocess.TimeoutExpired('security', 60))
    def test_timeout_sanitized(self, run):
        with self.assertRaisesRegex(RuntimeError, 'Keychain read failed'):
            keychain_password('test-service', 'test-account')
