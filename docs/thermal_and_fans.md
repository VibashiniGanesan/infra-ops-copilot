# Thermal Management and Fans

## How cooling works
Servers use redundant, hot-pluggable fan modules. The iLO continuously reads temperature sensors (CPU, memory, ambient inlet, power supplies) and adjusts fan speed automatically. Higher temperatures mean faster, louder fans.

## Fan failures
"Fan 3 speed critical" means a fan is spinning well below its required RPM, usually because of a failing motor or an obstruction. With redundant fans the server keeps running, but the remaining fans spin faster and temperatures rise. Fan modules are hot-pluggable: remove the failed module and insert the replacement without powering down. A "Fan removed" event followed by "Fan inserted, status OK" is the normal sequence during a replacement.

## Temperature thresholds
Each sensor has two thresholds.
- Caution: the component is hotter than recommended. The iLO logs a warning and raises fan speed. Investigate promptly.
- Critical: the component is at risk of damage. The server performs an automatic shutdown to protect the hardware.

A thermal shutdown is critical severity. Do not simply power the server back on, because it will overheat again.

## Troubleshooting high temperatures
1. Check for failed or missing fans in the iLO.
2. Check the inlet (ambient) temperature. Most servers are designed for inlet air of up to about 35C; hotter rooms cause widespread warnings.
3. Make sure blanking panels fill empty drive bays and rack spaces. Gaps let hot air recirculate.
4. Check that cables or objects are not blocking the airflow at the front or rear.
5. If a single CPU is hot while others are normal, the heatsink or thermal paste may need attention.
