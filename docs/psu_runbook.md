# Power Supply (PSU) Runbook

## Overview
Rack and blade servers ship with two hot-pluggable power supplies in a redundant configuration. With both PSUs healthy, either one can carry the full load. The management processor (iLO) reports PSU status, input power and redundancy state, and raises an event when either changes.

## Symptoms
Typical log messages include "Power Supply 2 failed", "PSU1 FAULT: input power lost" and "power supply redundancy lost". The front health LED turns amber, and the server keeps running on the remaining supply. If the second PSU also fails, the server powers off immediately with no graceful shutdown.

## Diagnosis
1. Check the PSU status LED on the rear of the unit. Green means OK; amber or off means a fault or no input power.
2. Confirm the AC input: verify the power cord, the PDU outlet and the circuit breaker. Many "PSU failed" alerts are actually loss of input power.
3. Review the iLO event log for repeated failures on the same bay, which suggests a bad PSU rather than a power-feed problem.
4. Confirm the two PSUs are the same model and wattage. Mixed PSUs are not supported and can trigger redundancy warnings.

## Replacement procedure
1. Confirm the remaining PSU is healthy before you touch the failed unit. Never remove the only working PSU.
2. Disconnect the power cord from the failed PSU.
3. Press the release latch and pull the PSU out of the bay. It is hot-pluggable, so the server stays online.
4. Insert the replacement PSU until it clicks into place, then reconnect the power cord.
5. Wait about 30 seconds and confirm the LED is green and the iLO reports "redundancy restored".

## Prevention
Connect each PSU to a separate PDU fed from a different power circuit, so a single circuit failure cannot take down both supplies.
