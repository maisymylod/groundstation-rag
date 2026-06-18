# Playbook: Attitude Drift

## Symptoms

Attitude error (`attitude_error_deg`) climbs steadily away from the setpoint and
the gyro rate (`gyro_rate_dps`) shows a sustained non-zero bias. Link and thermal
channels remain nominal. The drift is gradual, not a step change.

## Likely cause

A bias in the attitude determination and control subsystem (ADCS): a drifting
gyro or a stale star-tracker solution feeding the control loop.

## Diagnosis steps

1. Pull `attitude_error_deg` and `gyro_rate_dps` for the satellite and confirm a
   monotonic trend rather than transient noise.
2. Confirm power and thermal are nominal, ruling out a power-induced ADCS reset.
3. Check whether the drift exceeds the SEV-2 action threshold of 0.5 deg.

## Recommended remediation

If attitude error exceeds the action threshold, plan **`reset_adcs`** to restart
the attitude control subsystem and re-acquire a fresh attitude solution. This is
a SEV-2 action and requires operator approval before transmission. If error is
within margins, **`monitor`** and re-evaluate on the next pass.
