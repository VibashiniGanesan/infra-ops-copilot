# FIPS 140-3 Mode

## What FIPS 140-3 is
FIPS 140-3 is a US and Canadian government standard for cryptographic modules, the hardware or software components that perform encryption, hashing and key management. NIST runs the Cryptographic Module Validation Program (CMVP). Accredited laboratories test a module, and NIST issues a validation certificate. FIPS 140-3 replaced FIPS 140-2 and aligns with the international standard ISO/IEC 19790.

US federal agencies and many regulated industries must use FIPS-validated cryptography.

## What FIPS mode changes
Enabling FIPS mode on an appliance restricts it to its validated cryptographic module and approved algorithms only:
- Weak or non-approved algorithms are disabled, including MD5 hashing, RC4 and DES/3DES.
- TLS versions older than 1.2 are disabled.
- Only approved key sizes are allowed, for example RSA keys of at least 2048 bits.
- The cryptographic module runs self-tests at startup. If a self-test fails, the module refuses to operate.

## Enabling FIPS mode
1. Back up the appliance configuration.
2. Check integrations first: external systems connecting with old TLS versions or weak ciphers will stop working.
3. Enable FIPS mode from the security settings. The appliance restarts and usually resets certain security settings and certificates.
4. Regenerate or re-import certificates using approved key types and sizes.
5. Verify that all integrations reconnect successfully.

## Common issues
Clients that only support TLS 1.0 or 1.1 can no longer connect. Certificates signed with SHA-1 or using small RSA keys are rejected. Plan these updates before enabling FIPS mode in production.
