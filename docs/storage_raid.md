# Storage and RAID

## Predictive drive failure
Drives report SMART health data to the storage controller. A "predictive failure" alert means SMART indicators (such as reallocated sectors) have crossed a threshold: the drive still works but is likely to fail soon. Replace it proactively during business hours. Drives in hot-plug bays can be replaced while the server is running, as long as the array has redundancy.

## Degraded logical drives
In a RAID 1, 5 or 6 array, a failed drive puts the logical drive into "Degraded" status. Data is still available, but redundancy is reduced. A RAID 5 array with one failed drive has no fault tolerance left: a second drive failure loses all data on the array. Replace the failed drive as soon as possible.

After the replacement, the controller automatically rebuilds data onto the new drive. Performance is reduced during the rebuild, and large drives can take many hours. Do not remove any other drive until the rebuild completes and the logical drive shows "OK".

## Controller cache battery
The storage controller uses a battery- or capacitor-backed cache to make write-back caching safe during a power loss. If the battery charge is low or the battery has failed, the controller switches to write-through mode to protect data. Writes become noticeably slower. Replace the battery or energy pack if the warning persists after a full charge cycle.

## POST error 1792
POST error 1792 means the drive array reports an invalid configuration, often after drives were moved between bays or servers. Do not create a new array, because that can erase data. Return the drives to their original bays, or import the existing configuration from the controller utility.
