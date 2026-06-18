# Heliosnet Ground Operations Manual

## Anomaly response workflow

When a satellite is flagged anomalous, operators follow a four-step loop:
characterise the telemetry, classify the anomaly type, consult the matching
playbook, and propose a remediation command. No command is sent to a spacecraft
until a human operator approves it.

## Severity levels

- **SEV-3 (advisory):** off-nominal but within safe margins. Monitor only.
- **SEV-2 (action):** a subsystem is degrading. A corrective command is planned
  and queued for operator approval.
- **SEV-1 (critical):** a fault threatens the vehicle. Escalate immediately and
  prepare a safing command.

## Command authorisation

Every command emitted by ground operations carries an operator approval. The
mission-ops copilot may *plan* a command and assemble its justification, but the
approval gate is mandatory: an unapproved command is never transmitted. Command
authentication and the signed uplink path are owned by the security layer, not
by ground operations.

## Standard remediation commands

- `monitor` — no change; continue observing at the current cadence.
- `reset_adcs` — restart the attitude determination and control subsystem.
- `failover_downlink` — switch to the backup downlink channel and ground station.
- `enter_safe_mode` — load-shed non-essential payloads and point to a power-safe
  attitude; used for thermal or power emergencies.
