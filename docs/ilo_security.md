# Management Processor (iLO) Security

## What the iLO is
The iLO is a management processor (BMC) built into the server. It provides out-of-band management: administrators can power the server on and off, open a remote console, mount virtual media and read hardware logs even when the operating system is down or the server is powered off. Because it controls the hardware directly, a compromised iLO is a serious risk.

## Network isolation
Connect the iLO's dedicated management port to an isolated management network, never to the production or public network. Restrict access with firewall rules so only management stations and appliances can reach it.

## Accounts and authentication
- Change the default administrator password immediately.
- Create individual named accounts instead of sharing one admin login, so actions are traceable.
- Prefer directory authentication (LDAP or Active Directory) and enable two-factor authentication where available.
- Give each account the minimum privileges it needs.

## Login failures
Repeated login failures from the same IP address may indicate a brute-force attack. Review the iLO security log, identify the source address, and block it at the firewall if it is not a known management station. Check whether the targeted account is locked out, and investigate any successful login that follows a burst of failures.

## Event log
The iLO keeps an event log of hardware and security events. An "Event log cleared" entry should always be investigated: clearing logs can hide evidence of an attack. Forward iLO logs to a central syslog or SIEM system so they are preserved even if the local log is cleared.

## Firmware
Keep the iLO firmware current. Security fixes for the management processor are released regularly, and older versions may have known vulnerabilities.
