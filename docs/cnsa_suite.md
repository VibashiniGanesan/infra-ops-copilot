# CNSA Suite Requirements

## What CNSA is
The Commercial National Security Algorithm (CNSA) Suite is the set of algorithms the US National Security Agency requires for protecting national security systems, including classified data. CNSA is stricter than FIPS: a product can be FIPS-compliant without meeting CNSA. CNSA mode is often enabled on top of FIPS mode.

## CNSA 1.0 algorithms
- Encryption: AES with 256-bit keys. AES-128 is not permitted.
- Hashing: SHA-384. SHA-256 is not sufficient.
- Digital signatures: ECDSA using curve P-384, or RSA with keys of 3072 bits or larger.
- Key exchange: ECDH using curve P-384, or Diffie-Hellman or RSA with 3072-bit or larger keys.

## CNSA 2.0 and post-quantum
CNSA 2.0 adds quantum-resistant algorithms to protect against future quantum computers, such as ML-KEM for key establishment and ML-DSA for signatures, along with hash-based signatures for firmware and software signing. NSA has published a multi-year transition timeline, and firmware signing is among the first areas expected to move.

## Impact on management appliances
Enabling CNSA mode restricts TLS cipher suites to those using AES-256-GCM, SHA-384 and P-384 key exchange. Certificates must use P-384 ECDSA or RSA 3072+ keys. Clients and integrations that cannot negotiate these suites will fail to connect, so test every integration before enabling CNSA mode.

## Quick reference
| Question | Answer |
|---|---|
| Is AES-128 allowed? | No. AES-256 is required. |
| Is SHA-256 allowed? | No. SHA-384 is required. |
| Is RSA 2048 allowed? | No. RSA 3072 or larger is required. |
| Is ECDSA P-256 allowed? | No. P-384 is required. |
