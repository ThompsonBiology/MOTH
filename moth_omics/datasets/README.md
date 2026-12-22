# Frozen external datasets

Each subdirectory is one public dataset, named by its accession, holding the raw
payloads exactly as the service returned them plus a `SOURCE.json` recording a
SHA-256 for each file and the UTC time of capture.

Nothing here is edited by hand. Capture a dataset with:

```bash
python -m moth_omics.cli --capture-dataset ST004767 --analysis AN008060
python -m moth_omics.cli --check-dataset ST004767        # verify afterwards
python scripts/verify_release.py --write-manifest        # refresh the archive manifest
```

Why these are the default source rather than a fallback: a depositor can revise
a study after publication, and the service serves the current version at a
stable accession. A run that fetches live a year from now can therefore produce
different numbers from the ones in the paper, succeed, and say nothing. Reading
the snapshot reproduces what was published; `prefer="live"` re-fetches and
reports any difference instead of adopting it silently.
