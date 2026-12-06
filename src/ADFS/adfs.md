# ADFS design notes

ADFS exists because the three ATIMOS models answer different questions about
the same surface. Value comes from correlation: a boulder field (ATICM) with
an olivine signature (AMIMM) and a fresh impact feature (AGSOM) is a very
different mission picture than three isolated classifications.

## Fusion pipeline

```text
ATICM findings ─┐
AMIMM findings ─┼─> normalize to Finding records ─> spatial association
AGSOM findings ─┘        (records.py)              (fusion.py)
                                                        │
                                                        v
                                              AUDP (audp.py)
```

## Association strategy (v0.1)

Findings cluster when their `SpatialRegion`s overlap or share a `region_id`.
Single-linkage clustering keeps implementation simple; it can chain
neighbouring regions into one association, which is acceptable for v0.1 but
should be revisited (e.g. HDBSCAN over region centroids) once real
coordinates exist.

## Provenance rules

- `raw_output` carries each module's untouched payload.
- `processing_provenance` in the AUDP lists contributing modules, finding
  ids, and the ADFS format version.
- Associations store member finding ids, not copies — the AUDP remains
  fully traceable to module checkpoints.

## Known gaps

- No coordinate-frame transformation (assumes consistent `body_fixed`).
- No temporal alignment logic beyond carrying `observed_at` through.
- No conflict resolution policy when modules disagree; `label_agreement`
  is reported, not adjudicated.
- No persistence layer; AUDPs are JSON artifacts.
