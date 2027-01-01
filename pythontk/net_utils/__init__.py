# coding=utf-8
"""SSH, credentials, a JSON-RPC pair for driving a running app, URL reads (a shared Google Sheet as CSV), the
live WebXR preview.

- ``NetUtils``: ports, the local address, a Remote Desktop connection.
- ``Credentials``: the OS credential store, environment variables as the headless fallback.
- ``SSHClient``: commands and file transfer over optional Paramiko, signed in from ``Credentials``.
- ``RemoteWorkspace``: a folder on another machine that jobs run in: send what changed, run, fetch.
- ``RemoteFile``: an ``http(s)`` URL read as a local file is (a shared Google Sheet as CSV).
- ``ShareTunnel``: a local port at a public HTTPS link.
- :mod:`.preview`: the live WebXR preview's server, delivery strategy and bridge.
- :mod:`.rpc`: both halves of the plugin-hosted JSON-RPC protocol.
"""
