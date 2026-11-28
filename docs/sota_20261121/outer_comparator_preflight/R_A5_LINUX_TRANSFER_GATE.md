# R_A5 portable Linux transfer gate

The P-only bundle is staged at `/workspace/r_a5_bundle` and passed the final
`p_rgb_linux_path_map_v1` verification. The receipt covers 6,404,481,237 bytes:
1,685 prepared RGB shards and 1,697 selected label-free DINO shards. It contains
no credentials, private source paths, exterior targets, or H/V observations.

The CPU smoke decoded one real T2 row and one real T3 row from the portable
source. RGB and DINO tensor shapes were correct, CUDA remained uninitialized,
and no target values were reported. Exact receipt, tree, code-bundle and tensor
hashes are recorded in `R_A5_LINUX_TRANSFER_GATE.json`.

The one-time RGB tar was built during a clean GARL shard boundary, then uploaded
from the system disk while GARL resumed. After the bundle receipt and CPU smoke
passed, both the local and remote redundant tar were deleted. The original
sources and verified bundle were not deleted or modified.

This is a technical portability/input-integrity gate, not an accuracy claim.
The pilot checkpoint remains measurement-only and non-resumable.
