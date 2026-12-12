# Annotation sessions

Switching datasets hides the previous marker group and restores any tags for the selected prefix. This works even without reference overlays. Annotations remain in memory until the explorer is destroyed. Export before closing. Keep the dataset assigned to each prefix unchanged during a session.

The inspector drops replies after closing, changing selection or switching datasets. Manual tags carry no measured orientation. Local export marks the identity transform as untrusted, uses invariant decimals, and creates a unique file per class and export. An interrupted multi-file export may leave partial results. Tags remain available for retry.

Run `python3 benchmarks/viewer/check_sessions.py` with .NET 8. The test extracts the viewer methods and uses an in-process fake for delayed replies, temporary files and lightweight scene objects. It covers A–B–A switches, selection changes, rapid exports, decimal-comma culture and a rejected path. Verify actual marker placement and UI behavior in Unity.
