# Example target

`target_frequencies.example.json` is an illustrative amino-acid composition target,
not a real specification from any project.

The file must contain **only** the twenty canonical residues as single-letter keys, with
non-negative frequencies summing to 1.0. No comment or metadata keys: every key in the
file is read as a residue target.

Replace it with your own profile. Real targets are excluded from version control by
`.gitignore` (`target_frequencies*.json`).
