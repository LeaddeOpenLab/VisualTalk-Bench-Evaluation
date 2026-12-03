# SyncNet native timeline patch

The lip-sync evaluator uses `--native_timeline` to preserve audio/video timing through preprocessing. This flag is supplied by `syncnet-native-timeline.patch`.

The patch was extracted against the existing upstream checkout:

```text
repository: https://github.com/joonson/syncnet_python.git
commit: 907c0b579c2e2d83f0eae1b2ac9e720cde4e5623
modified file: run_pipeline.py
```

From the evaluation repository root, after obtaining that upstream revision:

```bash
git -C third_party/syncnet checkout 907c0b579c2e2d83f0eae1b2ac9e720cde4e5623
git -C third_party/syncnet apply --check ../../patches/syncnet-native-timeline.patch
git -C third_party/syncnet apply ../../patches/syncnet-native-timeline.patch
```

Follow the upstream setup to obtain `data/syncnet_v2.model` and `detectors/s3fd/weights/sfd_face.pth`. The evaluator also uses that revision's device-aware `SyncNetInstance` interface. Downloaded code and weights are not bundled here. The original upstream notice is retained in `SYNCNET_LICENSE.md` for the patch context.

