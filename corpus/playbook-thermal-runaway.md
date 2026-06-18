# Playbook: Thermal Runaway

## Symptoms

Battery temperature (`temp_battery_c`) climbs rapidly and accelerates, payload
temperature (`temp_payload_c`) follows, and bus current (`bus_current_a`) rises
as the system draws more power. Left unchecked the trend is exponential, not
linear.

## Likely cause

A thermal control failure or a shorting cell driving a self-reinforcing heat and
current loop. This is the most dangerous of the common anomalies because it
threatens the vehicle.

## Diagnosis steps

1. Pull `temp_battery_c`, `temp_payload_c`, and `bus_current_a` and confirm an
   accelerating rise rather than an orbital thermal cycle.
2. Treat any sustained acceleration above the SEV-1 critical threshold of 35 C
   battery temperature as vehicle-threatening.
3. Do not wait for a full diagnosis if the trend is accelerating.

## Recommended remediation

For an accelerating thermal trend above the critical threshold, plan
**`enter_safe_mode`** to load-shed non-essential payloads and point to a
power-safe attitude, halting the heat-and-current loop. This is a SEV-1 action;
escalate immediately and obtain operator approval on priority. Early, mild
warming with no acceleration may be held at **`monitor`** with increased cadence.
