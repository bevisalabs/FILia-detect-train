"""Stego extraction prototype: attribute -> extract -> characterise -> show (eval only).

See docs/STEGO-EXTRACTION.md. Nothing here guesses passwords: only keyless formats (jsteg),
the Steghide seed space (header always; content when unencrypted) and the tools' documented
built-in defaults (empty passphrase, OutGuess "Default key", F5 "abc123") are tried.
"""
