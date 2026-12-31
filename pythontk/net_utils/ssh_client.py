import codecs
import contextlib
import logging
import sys
import time
import socket
from typing import Callable, Optional, Tuple, Union

from .credentials import Credentials

try:
    import paramiko
except ImportError:
    paramiko = None  # type: ignore[assignment]


class SSHClient:
    """
    A unified SSH Client wrapper around Paramiko that handles:
    1. Secure credential retrieval (OS Store).
    2. Connection logic/policies.
    3. Command execution with streaming or captured output.
    4. PTY allocation for correct buffering on some servers.
    """

    #: The optional package it needs, as ``pip`` names it.
    PACKAGE = "paramiko"

    #: Seconds of silence after its exit code that end a command whose outputs a program it started still holds open.
    _LINGER = 5.0

    @staticmethod
    def available() -> bool:
        """Whether :attr:`PACKAGE` is importable in this Python, one installed since it was last asked included: no
        connection is made without it."""
        global paramiko
        if paramiko is None:
            try:
                import paramiko
            except ImportError:
                return False
        return True

    def __init__(
        self,
        host: str,
        user: str = None,
        password: str = None,
        use_secure_store: bool = False,
        port: int = 22,
        credential_target: str = None,
    ):
        """
        Args:
            host (str): Hostname or IP address.
            user (str, optional): SSH Username.
            password (str, optional): SSH Password. If None, keys or secure store will be tried.
            use_secure_store (bool): If True, attempt to fetch password from OS manager using `host` (or `credential_target`) as the target name.
            port (int): SSH port.
            credential_target (str, optional): Specific target name to look up in credential manager if different from host.
        """
        self.host = host
        self.port = port
        self.user = user
        self.password = password
        self.use_secure_store = use_secure_store
        self.credential_target = credential_target

        if not self.available():
            raise ImportError(
                f"{self.PACKAGE} is required for SSH functionality. "
                f"Install it with: pip install {self.PACKAGE}"
            )
        said = logging.getLogger(self.PACKAGE)
        if said.level == logging.NOTSET:
            # Each file channel opened and closed is a record of its own, which an application whose root logger
            # shows INFO prints.
            said.setLevel(logging.WARNING)
        self.client = paramiko.SSHClient()
        # The keys this user's OpenSSH saved: a host answering with another is
        # refused before the password is sent. One never seen still connects.
        self.client.load_system_host_keys()
        self.client.set_missing_host_key_policy(paramiko.AutoAddPolicy())

        self._connected = False

    def __enter__(self):
        self.connect()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.disconnect()

    @property
    def _alive(self) -> bool:
        """Whether the connection made still stands: one can drop with no word here."""
        transport = self.client.get_transport() if self._connected else None
        return transport is not None and bool(transport.is_active())

    @contextlib.contextmanager
    def _reached(self):
        """What paramiko raises over a dropped connection, raised as :meth:`connect` raises it."""
        try:
            yield
        except (paramiko.SSHException, EOFError) as e:
            if isinstance(e, EOFError) and self._alive:
                raise
            raise ConnectionError(f"{self.host} could not be asked over its connection: {e or type(e).__name__}") from e

    def connect(self):
        """Establish the SSH connection (nothing where it stands; one that dropped is made anew).

        Raises:
            PermissionError: The host refused the user's keys and password.
            ConnectionError: The host was not reached, or it answered with a
                host key other than the one saved in ``~/.ssh/known_hosts``.
        """
        if self._alive:
            return
        if self._connected:
            self.disconnect()

        password = self.password

        # Attempt secure lookup if configured and no password provided
        if not password and self.use_secure_store:
            target = self.credential_target or self.host
            stored_pass = Credentials.get_password(target)
            if stored_pass:
                password = stored_pass
            else:
                # Could optionally check for self.user in the store if we wanted complex logic,
                # but 'target=host' is the standard integration point.
                pass

        try:
            # Paramiko connect handles:
            # 1. pkey (not passed here, but paramiko looks for ~/.ssh/id_rsa by default if look_for_keys=True)
            # 2. password (passed explicitly)
            # 3. agent keys
            self.client.connect(
                hostname=self.host,
                port=self.port,
                username=self.user,
                password=password,
                look_for_keys=True,
                allow_agent=True,
                timeout=10,
            )
            # A command silent for minutes (a render) is not cut off as idle.
            self.client.get_transport().set_keepalive(30)
            self._connected = True
        except paramiko.AuthenticationException:
            raise PermissionError(f"Authentication failed for {self.user}@{self.host}")
        except paramiko.BadHostKeyException as e:
            raise ConnectionError(
                f"{self.host} answered with another host key than the one saved in "
                "~/.ssh/known_hosts, so nothing was sent to it. If the machine was "
                f"set up anew, forget the old key: ssh-keygen -R {e.hostname}"
            ) from e
        except socket.error as e:
            raise ConnectionError(f"Could not connect to {self.host}:{self.port}. {e}")

    def disconnect(self):
        """Close the connection."""
        if self.client:
            self.client.close()
        self._connected = False

    def execute(
        self,
        command: str,
        stream: bool = False,
        use_pty: bool = False,
        timeout: float = None,
        on_output: Optional[Callable[[str], None]] = None,
        should_stop: Optional[Callable[[], bool]] = None,
    ) -> Union[Tuple[str, str, int], int]:
        """
        Execute a command on the remote server. It has nothing to read: its input is at its end from the start
        (with `use_pty`, open and empty).

        Args:
            command (str): Shell command to run.
            stream (bool): If True, output is printed to sys.stdout/stderr in real-time. Returns exit_code.
                           If False, returns (stdout, stderr, exit_code).
            use_pty (bool): Request a pseudo-terminal. Required for some commands to buffer correctly (e.g. windows hosts).
            timeout (float): Seconds the command may take: past them the connection to it closes and `socket.timeout` is raised.
            on_output (callable): With `stream`, called with each piece of output (stdout's and stderr's) in place of printing it.
            should_stop (callable): With `stream`, asked a few times a second while the command runs; once true, the
                connection to it closes and InterruptedError is raised. The host may leave the command running.

        Returns:
            Tuple[str, str, int] | int: If stream=False, returns (stdout_str, stderr_str, exit_code).
                                        If stream=True, returns exit_code. One of -1: a signal ended it.

        Raises:
            ConnectionError: The connection dropped before the command ended. The host may have left it running.
        """
        self.connect()
        return self._execute_transport(command, stream, use_pty, timeout, on_output, should_stop)

    def _exit_code(self, channel) -> int:
        """The exit code the host gave for *channel*'s command. Raises ConnectionError where it could give none."""
        code = channel.recv_exit_status()
        if code == -1 and not self._alive:
            raise ConnectionError(f"The connection to {self.host} dropped before the command ended")
        return code

    def _execute_transport(
        self,
        command: str,
        stream: bool,
        use_pty: bool,
        timeout: float = None,
        on_output: Optional[Callable[[str], None]] = None,
        should_stop: Optional[Callable[[], bool]] = None,
    ):
        """
        Run the command on a channel of its own and read both its outputs as they come: they share what the connection
        holds unread, so one read only after the other would leave the command waiting to write it.
        """
        transport = self.client.get_transport()
        if not transport or not transport.active:
            raise ConnectionError("SSH Transport is not active.")

        with self._reached():
            channel = transport.open_session()

            if use_pty:
                channel.get_pty()

            channel.exec_command(command)
            if not use_pty:
                channel.shutdown_write()

        def show(sink, text):
            if on_output is not None:
                on_output(text)
            else:
                sink.write(text)
                sink.flush()

        captured_stdout = []
        captured_stderr = []  # PTY merges stderr into stdout usually, but we'll try capture separate if possible

        # Incremental decoders: a multi-byte character can straddle a 4096-byte
        # chunk boundary, and decoding each chunk independently would turn it
        # into replacement characters.
        stdout_decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        stderr_decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")

        deadline = (time.time() + timeout) if timeout is not None else None
        ask_at = 0.0

        heard = time.monotonic()
        while True:
            # A command that never exits on its own (e.g. `tail -f`) would pump
            # forever; enforce the documented timeout as a hard deadline. Checked
            # every iteration so a continuously-streaming command is bounded too.
            if deadline is not None and time.time() > deadline:
                channel.close()
                raise socket.timeout(f"Command timed out after {timeout}s")

            if should_stop is not None and time.monotonic() >= ask_at:
                if should_stop():
                    channel.close()
                    raise InterruptedError("Command stopped by its caller")
                ask_at = time.monotonic() + 0.25

            # Asked before the reading: what arrived ahead of the end is read then. A host may tell the exit code
            # ahead of the last output (Windows' does), so the outputs' own end is what counts.
            ended = channel.exit_status_ready()
            whole = ended and (channel.eof_received or channel.closed)

            # Reading logic
            pumped = False
            if channel.recv_ready():
                data = stdout_decoder.decode(channel.recv(4096))
                if stream:
                    show(sys.stdout, data)
                else:
                    captured_stdout.append(data)
                pumped = True

            if channel.recv_stderr_ready():
                data = stderr_decoder.decode(channel.recv_stderr(4096))
                if stream:
                    show(sys.stderr, data)
                else:
                    captured_stderr.append(data)
                pumped = True

            if pumped or not ended:
                heard = time.monotonic()
            if not pumped:
                if whole or (ended and time.monotonic() - heard > self._LINGER):
                    break
                time.sleep(0.05)

        # Flush any bytes still buffered in the decoders (a trailing
        # incomplete sequence renders as a replacement character).
        for decoder, sink, out in (
            (stdout_decoder, sys.stdout, captured_stdout),
            (stderr_decoder, sys.stderr, captured_stderr),
        ):
            tail = decoder.decode(b"", final=True)
            if tail:
                if stream:
                    show(sink, tail)
                else:
                    out.append(tail)

        exit_code = self._exit_code(channel)

        if not stream:
            return (
                "".join(captured_stdout).strip(),
                "".join(captured_stderr).strip(),
                exit_code,
            )
        return exit_code

    @contextlib.contextmanager
    def sftp(self):
        """The host's files (paramiko's `SFTPClient`), closed on leaving the block. Raises ConnectionError where the
        connection drops meanwhile."""
        self.connect()
        with self._reached():
            sftp = self.client.open_sftp()
            try:
                yield sftp
            finally:
                sftp.close()

    def upload_file(self, local_path: str, remote_path: str):
        """Upload a file via SFTP."""
        with self.sftp() as sftp:
            sftp.put(local_path, remote_path)

    def download_file(self, remote_path: str, local_path: str):
        """Download a file via SFTP."""
        with self.sftp() as sftp:
            sftp.get(remote_path, local_path)
