# Firmware Management

## Why baselines matter
Firmware runs below the operating system in the BIOS/UEFI, the management processor, storage controllers, NICs and drives. Running different firmware versions across a fleet causes hard-to-debug inconsistencies and can leave known vulnerabilities unpatched. Define a firmware baseline: a tested set of versions that every server of a given model should run.

## Applying a baseline
Apply baselines through a server profile template rather than updating servers one by one. The template references the baseline, and every server profile created from it inherits the same firmware. Compliance views then show which servers have drifted from the baseline.

Schedule updates in a maintenance window. Some components update online, but many require a reboot to activate.

## Checking compliance
Compare each server's installed versions with the latest approved baseline. A server below the baseline should be scheduled for an update. Do not jump to a version that has not been tested and approved for the baseline, even if it is newer.

## Failed updates
If a firmware flash fails with a signature verification error, the image is corrupted or has been tampered with. Servers only accept firmware signed by the vendor, which protects against malicious images. Do not retry with the same file. Download the image again from the official source and verify its checksum.

If an update is interrupted by a power loss, the component may fall back to a recovery or backup image. Check the component status in the iLO before retrying.

## Rollback
Keep the previous baseline available. If a new firmware version causes problems, roll back to the previous approved version and report the issue to the vendor.
