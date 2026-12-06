## Summary
- Closes #<issue-number>

## Checklist
- [ ] Only finalized observations up to week `t-1` (or Pink Sheet `M-2` / `M-1` release rule) enter origin `t`.
- [ ] Training folds respect the overlapping-target embargo (`s <= t - 4 weeks`).
- [ ] `python3 -m unittest discover -s tests -v` passes locally.
- [ ] Assigned 1 teammate reviewer before merging to `main`.
