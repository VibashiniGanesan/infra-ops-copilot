# Memory (DIMM) Error Handling

## Correctable errors
ECC memory detects and corrects single-bit errors automatically, so the server keeps running and no data is lost. A few correctable errors are normal over a server's lifetime. When the count for one DIMM crosses the firmware threshold within a time window, the iLO logs "Correctable Memory Error threshold exceeded" and identifies the processor and DIMM slot.

Crossing the threshold means the DIMM is degrading. Treat it as medium severity: schedule a replacement at the next maintenance window. Do not ignore it, because degrading DIMMs often progress to uncorrectable errors.

## Uncorrectable errors
An uncorrectable error is a multi-bit error that ECC cannot fix. To prevent silent data corruption, the system halts or reboots immediately. The iLO logs "Uncorrectable Memory Error" with the processor and DIMM slot. This is critical severity.

Before powering the server back on, replace the reported DIMM. Running a server after an uncorrectable error risks repeated crashes and corrupted data.

## Replacement procedure
1. Power off the server and disconnect all power cords. DIMMs are not hot-pluggable.
2. Wear an anti-static wrist strap.
3. Locate the slot using the label on the inside of the access panel (for example Processor 1, DIMM 3).
4. Open the slot latches, remove the DIMM, and insert a replacement of the same type, speed and capacity.
5. Power on and confirm in the iLO that the full memory capacity is detected and no new errors appear.

## Population rules
Install DIMMs in the slot order defined for the platform and keep both processors balanced. Unbalanced memory population reduces performance and can trigger POST warnings.
