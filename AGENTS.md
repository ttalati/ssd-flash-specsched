# Agent environment notes

## Reusing the tmux SSH agent for GitHub

When a Git operation fails with `Permission denied (publickey)`, the Codex
command process may not have inherited the `SSH_AUTH_SOCK` environment variable
from the user's tmux shell. Check for a socket before changing SSH or Git
configuration:

```bash
if [ -n "${SSH_AUTH_SOCK:-}" ] && [ -S "$SSH_AUTH_SOCK" ]; then
  echo "SSH agent socket is set"
else
  echo "SSH agent socket is missing"
fi
```

If it is missing, look for the tmux user's agent socket, commonly under
`/tmp/ssh-*/agent.*` or `/run/user/*/`. For example:

```bash
find /tmp /run/user -maxdepth 3 -type s -name 'agent.*' -print 2>/dev/null
```

Select the socket belonging to the current user/session. Verify that the agent
has identities without printing their fingerprints:

```bash
SSH_AUTH_SOCK="/path/to/agent.socket" ssh-add -l >/dev/null 2>&1
```

If the sandbox reports `Operation not permitted` when connecting to the socket,
request the required elevated command access and retry the check. Do not copy,
read, or export private key material. Once the socket responds, pass it to the
Git command that needs authentication:

```bash
SSH_AUTH_SOCK="/path/to/agent.socket" git push origin <branch>
```

The socket path can change when the agent or tmux session restarts. Prefer
passing the current socket to the specific command over writing a stale path
into shell startup files or repository configuration. If the agent reports no
identities or the socket is unreachable even with the required access, ask the
user to check `ssh-add -l` in their tmux terminal and retry after the agent is
available.
