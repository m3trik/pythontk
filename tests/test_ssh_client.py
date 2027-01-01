import os
import tempfile
import threading
import time
import socket
import sys
import unittest
from unittest.mock import MagicMock, patch

# Adjust path for pythontk import if running standalone
try:
    import pythontk.net_utils  # noqa: F401
except ImportError:
    pass

from pythontk.net_utils.ssh_client import SSHClient, paramiko


class TestSSHClientPackage(unittest.TestCase):
    def test_it_says_whether_the_package_it_needs_is_here(self):
        with patch("pythontk.net_utils.ssh_client.paramiko", None):
            with patch.dict(sys.modules, {SSHClient.PACKAGE: None}):
                self.assertFalse(SSHClient.available())
                with self.assertRaisesRegex(ImportError, SSHClient.PACKAGE):
                    SSHClient("test.host")
            # Installed while the application runs (a panel's offer): found with no restart.
            with patch.dict(sys.modules, {SSHClient.PACKAGE: MagicMock()}):
                self.assertTrue(SSHClient.available())
        self.assertEqual(SSHClient.available(), paramiko is not None)

    @unittest.skipIf(paramiko is None, "paramiko not installed")
    def test_each_connection_is_no_news_in_a_host_that_prints_every_record(self):
        """An application whose root logger shows INFO showed two lines for each file channel opened."""
        import logging

        said = logging.getLogger("paramiko")
        with patch.object(said, "level", logging.NOTSET):
            SSHClient("test.host")
            self.assertEqual(said.level, logging.WARNING)
        with patch.object(said, "level", logging.DEBUG):  # someone's own choice stands
            SSHClient("test.host")
            self.assertEqual(said.level, logging.DEBUG)


@unittest.skipIf(paramiko is None, "paramiko not installed")
class TestSSHClientStreamTimeout(unittest.TestCase):
    """Regression: execute(..., stream/use_pty, timeout=…) dropped the timeout on
    the transport path, so a never-exiting command (e.g. `tail -f`) pumped
    forever instead of honoring the documented timeout."""

    def _make_client_with_never_exiting_channel(self, mock_ssh_cls):
        """Wire up an SSHClient whose channel produces no output and never
        reports an exit status — the `tail -f` failure shape."""
        mock_client = mock_ssh_cls.return_value
        channel = MagicMock()
        transport = mock_client.get_transport.return_value
        transport.active = True
        transport.open_session.return_value = channel

        channel.recv_ready.return_value = False
        channel.recv_stderr_ready.return_value = False
        channel.exit_status_ready.return_value = False  # never exits
        channel.recv_exit_status.return_value = 0

        client = SSHClient("test.host")
        client._connected = True
        return client, channel

    @patch("pythontk.net_utils.ssh_client.paramiko.SSHClient")
    def test_stream_timeout_raises_and_closes_channel(self, mock_ssh_cls):
        client, channel = self._make_client_with_never_exiting_channel(mock_ssh_cls)

        start = time.time()
        with self.assertRaises(socket.timeout):
            client.execute("tail -f /var/log/app.log", stream=True, timeout=0.1)
        elapsed = time.time() - start

        # Bounded runtime: must return well before a hang, near the deadline.
        self.assertLess(elapsed, 5.0)
        channel.close.assert_called_once()

    @patch("pythontk.net_utils.ssh_client.paramiko.SSHClient")
    def test_pty_capture_timeout_raises(self, mock_ssh_cls):
        """The non-stream PTY-capture path is also bounded by the deadline."""
        client, channel = self._make_client_with_never_exiting_channel(mock_ssh_cls)

        with self.assertRaises(socket.timeout):
            client.execute("cat /dev/urandom", use_pty=True, timeout=0.1)
        channel.close.assert_called_once()

    @patch("pythontk.net_utils.ssh_client.paramiko.SSHClient")
    def test_stream_without_timeout_still_completes(self, mock_ssh_cls):
        """No timeout given: a command that exits promptly returns normally
        (guards against the deadline check firing when timeout is None)."""
        mock_client = mock_ssh_cls.return_value
        channel = MagicMock()
        transport = mock_client.get_transport.return_value
        transport.active = True
        transport.open_session.return_value = channel

        channel.recv_ready.return_value = False
        channel.recv_stderr_ready.return_value = False
        channel.exit_status_ready.return_value = True  # exits immediately
        channel.recv_exit_status.return_value = 0

        client = SSHClient("test.host")
        client._connected = True

        code = client.execute("true", stream=True)
        self.assertEqual(code, 0)
        channel.close.assert_not_called()

        # A command that reads its input finds it at its end: left open, it waited for ever.
        channel.shutdown_write.assert_called_once()
        self.assertEqual(client.execute("true"), ("", "", 0))
        self.assertEqual(channel.shutdown_write.call_count, 2)

    @patch("pythontk.net_utils.ssh_client.paramiko.SSHClient")
    def test_a_dropped_connection_is_said_and_made_anew(self, mock_ssh_cls):
        """A dropped one answered -1 as if the command had, and every call after it failed."""
        client, channel = self._make_client_with_never_exiting_channel(mock_ssh_cls)
        transport = client.client.get_transport.return_value
        channel.exit_status_ready.return_value = True
        channel.recv_exit_status.return_value = -1
        self.assertEqual(client.execute("killed by a signal", stream=True), -1)

        transport.is_active.side_effect = [True, False]
        with self.assertRaisesRegex(ConnectionError, "dropped before the command ended"):
            client.execute("sleep 60", stream=True)

        transport.is_active.side_effect = None
        transport.is_active.return_value = False
        client.client.connect.assert_not_called()
        with client.sftp():
            client.client.connect.assert_called_once()

        client.client.open_sftp.side_effect = paramiko.SSHException("no session")
        with self.assertRaisesRegex(ConnectionError, "no session"):
            with client.sftp():
                pass


@unittest.skipIf(paramiko is None, "paramiko not installed")
class TestSSHClientHostKey(unittest.TestCase):
    """A host is held to the key this user's OpenSSH saved for it.

    No saved key was ever read, so a machine answering in a known server's
    place was trusted and handed the password. Fixed: 2026-12-23
    """

    @classmethod
    def setUpClass(cls):
        cls.key, cls.other = (paramiko.ECDSAKey.generate() for _ in range(2))

    def setUp(self):
        """A real server on this machine, and a home with no key of its own."""
        home = tempfile.TemporaryDirectory()
        self.addCleanup(home.cleanup)
        self.known = os.path.join(home.name, ".ssh", "known_hosts")
        os.mkdir(os.path.dirname(self.known))
        env = patch.dict(os.environ, HOME=home.name, USERPROFILE=home.name)
        env.start()
        self.addCleanup(env.stop)

        self.passwords = passwords = []

        class Server(paramiko.ServerInterface):
            def check_auth_password(self, username, password):
                passwords.append(password)
                return paramiko.AUTH_SUCCESSFUL

        listener = socket.create_server(("127.0.0.1", 0))
        self.addCleanup(listener.close)
        self.port = listener.getsockname()[1]

        def serve():
            transport = paramiko.Transport(listener.accept()[0])
            self.addCleanup(transport.close)
            transport.add_server_key(self.key)
            try:
                transport.start_server(server=Server())
            except (paramiko.SSHException, EOFError):
                pass  # the client hung up on the key, as it should

        threading.Thread(target=serve, daemon=True).start()

    def _client(self, saved=None):
        if saved is not None:
            with open(self.known, "w") as f:
                f.write(
                    f"[127.0.0.1]:{self.port} {saved.get_name()} {saved.get_base64()}\n"
                )
        client = SSHClient("127.0.0.1", user="someone", password="secret", port=self.port)
        self.addCleanup(client.disconnect)
        return client

    def test_a_changed_key_is_refused_before_the_password_is_sent(self):
        with self.assertRaisesRegex(ConnectionError, "host key"):
            self._client(saved=self.other).connect()
        self.assertEqual(self.passwords, [])

    def test_the_saved_key_connects(self):
        self._client(saved=self.key).connect()
        self.assertEqual(self.passwords, ["secret"])

    def test_a_host_never_seen_still_connects(self):
        self._client().connect()
        self.assertEqual(self.passwords, ["secret"])


@unittest.skipIf(paramiko is None, "paramiko not installed")
class TestSSHClientCapture(unittest.TestCase):
    """What a command wrote, both its outputs, however much of each."""

    def setUp(self):
        """A real server on this machine. Its command is what it writes: errors, an answer, and the seconds before the
        answer's second half, which follows the exit code; ``open`` leaves its outputs so."""
        listener = socket.create_server(("127.0.0.1", 0))
        self.addCleanup(listener.close)

        class Server(paramiko.ServerInterface):
            def check_auth_password(self, username, password):
                return paramiko.AUTH_SUCCESSFUL

            def check_channel_request(self, kind, chanid):
                return paramiko.OPEN_SUCCEEDED

            def check_channel_exec_request(self, channel, command):
                def answer():
                    try:
                        errors, wait, *left = command.split()
                        channel.sendall_stderr(b"e" * int(errors))
                        channel.sendall(b"the ")
                        channel.send_exit_status(3)
                        time.sleep(float(wait))
                        channel.sendall(b"answer")
                        if not left:
                            channel.close()
                    except OSError:
                        pass  # the client gave up

                threading.Thread(target=answer, daemon=True).start()
                return True

        def serve():
            transport = paramiko.Transport(listener.accept()[0])
            self.addCleanup(transport.close)
            transport.add_server_key(paramiko.ECDSAKey.generate())
            transport.start_server(server=Server())

        threading.Thread(target=serve, daemon=True).start()
        home = tempfile.TemporaryDirectory()
        self.addCleanup(home.cleanup)
        env = patch.dict(os.environ, HOME=home.name, USERPROFILE=home.name)
        env.start()
        self.addCleanup(env.stop)
        self.client = SSHClient("127.0.0.1", user="someone", password="secret", port=listener.getsockname()[1])
        self.addCleanup(self.client.disconnect)

    def test_errors_past_what_the_connection_holds_do_not_block_the_command(self):
        """The errors were read only once the answer had ended: past the 2 MB a connection holds unread, the command
        waited for the client and the client for the command. Fixed: 2026-12-26"""
        said, much = [], 3 * 1024 * 1024
        run = threading.Thread(target=lambda: said.append(self.client.execute("%d 0" % much)), daemon=True)
        run.start()
        run.join(20)
        self.assertTrue(said, "still waiting")
        out, err, code = said[0]
        self.assertEqual((out, len(err), code), ("the answer", much, 3))

    def test_what_arrives_after_the_exit_code_is_read_too(self):
        """Windows' SSH server may tell the exit code first: reading stopped there, and a long answer came cut short.
        Fixed: 2026-12-26"""
        self.assertEqual(self.client.execute("2 0.5"), ("the answer", "ee", 3))
        said = []
        self.assertEqual(self.client.execute("0 0.5", stream=True, on_output=said.append), 3)
        self.assertEqual("".join(said), "the answer")

    def test_one_that_leaves_its_outputs_open_is_not_waited_for(self):
        """A program it started may hold them for as long as it runs."""
        with patch.object(SSHClient, "_LINGER", 0.4, create=True):
            self.assertEqual(self.client.execute("0 0 open"), ("the answer", "", 3))


if __name__ == "__main__":
    unittest.main()
