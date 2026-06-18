# Playbook: Comms Dropout

## Symptoms

Signal-to-noise ratio (`snr_db`) falls sharply, downlink throughput
(`downlink_mbps`) collapses, and packet loss (`packet_loss_pct`) spikes. Power,
thermal, and attitude channels stay nominal, indicating the bus is healthy and
the problem is in the communications path.

## Likely cause

A degraded downlink: ground-station fade, antenna pointing error, or a
transponder fault on the affected channel.

## Diagnosis steps

1. Pull `snr_db`, `downlink_mbps`, and `packet_loss_pct` and confirm a
   simultaneous SNR drop with rising loss.
2. Verify attitude is nominal, ruling out a pointing-induced link loss.
3. If packet loss exceeds the SEV-2 action threshold of 20 percent, the link is
   not usable for commanding on this channel.

## Recommended remediation

If packet loss exceeds the action threshold, plan **`failover_downlink`** to
switch to the backup channel and an alternate ground station. This is a SEV-2
action and requires operator approval. If degradation is mild, **`monitor`**
across the next contact and confirm recovery.
